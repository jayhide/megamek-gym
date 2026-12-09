"""Calibrate the lane count and per-lane torch thread cap for one machine.

`tune_envs.py` sizes a *single* lane (num_envs); this tool sizes the
*machine*: how many concurrent `train_queue.py` lanes, each with how many
torch intra-op threads, give the highest aggregate steps/sec. Each arm of the
grid runs K identical short real training runs through `train_queue.py
--parallel K` (so lane launch, logging and the thread cap work exactly as in
production), then reads every lane's steady-state SPS from its log
(`[update N/M ... rollout=Xs train=Ys ...]`, first `--warmup` updates
discarded) and sums them. System CPU is sampled with psutil while the arm
runs. Arms run one after another on an otherwise idle machine.

The answer is machine-specific and never a config field: apply it as
`--parallel K` (LANES in the box's `.env`) and, when the derived cap is not
the best one, `MEGAMEK_TORCH_THREADS=T` in the environment the queue runner
starts with (compose.yaml or the shell; see `megamek_gym/resources.py`).

Usage (workstation):
    poetry run python tune_lanes.py --config configs/default.yaml --grid 2x4,2x8,3x2

Usage (remote box, inside the container, alongside the idle inbox daemon):
    docker compose run --rm -d queue python tune_lanes.py \\
        --config configs/reply_desert_on_s1.yaml --grid 4x4,4x2,6x2,6x4,8x2,8x4

Grid syntax: `LANESxTHREADS`, comma-separated; THREADS may be `auto` for the
queue runner's derived cap (half the logical CPUs divided by the lane count).
Calibration run dirs are deleted afterward (`--keep-runs` keeps them); the
report is written to runs/calibration/lanes_<ts>.json. Reading: the lanes of
an arm finish within seconds of each other, so per-lane SPS is measured under
full contention except for the last update or two.
"""

import argparse
import copy
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import psutil
import yaml

from megamek_gym import resources
from tune_envs import parse_train_output, steady_sps, read_sys_metrics

CALIBRATION_DIR = Path("runs") / "calibration"
EXP_NAME = "calibrate-lanes"
CPU_SAMPLE_SECONDS = 5.0


# ---------------------------------------------------------------------------
# Grid
# ---------------------------------------------------------------------------

def parse_grid(spec, cpu_count=None):
    """`"4x4,6x2,8xauto"` -> [{"lanes": 4, "threads": 4, "threads_spec": "4"}, ...].

    `auto` resolves to the queue runner's derived cap for that lane count so
    the report always shows the concrete thread number that ran."""
    arms = []
    for item in str(spec).split(","):
        item = item.strip().lower()
        if not item:
            continue
        if "x" not in item:
            raise ValueError(f"grid arm {item!r} must be LANESxTHREADS (e.g. 4x4 or 6xauto)")
        lanes_s, threads_s = item.split("x", 1)
        try:
            lanes = int(lanes_s)
        except ValueError:
            raise ValueError(f"grid arm {item!r}: lane count must be an integer")
        if lanes < 1:
            raise ValueError(f"grid arm {item!r}: lane count must be >= 1")
        if threads_s == "auto":
            threads = resources.lane_torch_threads(lanes, cpu_count)
        else:
            try:
                threads = int(threads_s)
            except ValueError:
                raise ValueError(f"grid arm {item!r}: threads must be an integer or 'auto'")
            if threads < 1:
                raise ValueError(f"grid arm {item!r}: threads must be >= 1")
        arms.append({"lanes": lanes, "threads": threads, "threads_spec": threads_s})
    if not arms:
        raise ValueError("empty grid")
    return arms


def arm_label(arm):
    return f"{arm['lanes']}x{arm['threads']}"


# ---------------------------------------------------------------------------
# Derived config / queue file
# ---------------------------------------------------------------------------

def derive_config(base, updates, num_envs=None, num_steps=None):
    """Calibration copy of a training config: same workload, short budget.

    Only size/bookkeeping fields change; everything that shapes the per-step
    cost (units, board, reply channels, CNN) is the base config's."""
    cfg = copy.deepcopy(base)
    if num_envs is not None:
        cfg["num_envs"] = int(num_envs)
    if num_steps is not None:
        cfg["num_steps"] = int(num_steps)
    n_envs = int(cfg.get("num_envs", 38))
    n_steps = int(cfg.get("num_steps", 128))
    cfg["exp_name"] = EXP_NAME
    cfg["cuda"] = False
    cfg["total_timesteps"] = n_envs * n_steps * int(updates)
    cfg["save_interval"] = 10 ** 6  # no mid-run checkpoints
    return cfg


def write_arm_files(arm_dir, cfg, lanes):
    """Write the derived config and a K-entry queue file into `arm_dir`."""
    arm_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = arm_dir / "config.yaml"
    with open(cfg_path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    queue = {"runs": [{"name": f"lane-{i}", "config": str(cfg_path)} for i in range(lanes)]}
    queue_path = arm_dir / "queue.yaml"
    with open(queue_path, "w") as f:
        yaml.safe_dump(queue, f, sort_keys=False)
    return cfg_path, queue_path


# ---------------------------------------------------------------------------
# Measurement
# ---------------------------------------------------------------------------

class CpuSampler:
    """Background psutil sampler of system-wide CPU utilization."""

    def __init__(self, interval=CPU_SAMPLE_SECONDS):
        self.interval = interval
        self.samples = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        psutil.cpu_percent(None)  # prime
        while not self._stop.wait(self.interval):
            self.samples.append(psutil.cpu_percent(None))

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join(timeout=self.interval + 1)

    def summary(self):
        if not self.samples:
            return {}
        half = self.samples[len(self.samples) // 2:]
        return {"cpu_pct_mean": round(sum(self.samples) / len(self.samples), 1),
                "cpu_pct_second_half": round(sum(half) / len(half), 1),
                "cpu_pct_max": round(max(self.samples), 1),
                "cpu_samples": len(self.samples)}


def summarize_lanes(lane_outputs, batch_size, warmup):
    """Per-lane steady SPS from each lane's log text; aggregate = their sum.

    `lane_outputs` maps lane name -> stdout text. Lanes with no measurable
    updates are reported under `failed_lanes` and excluded from the sum."""
    per_lane, failed, run_dirs, warnings = {}, [], {}, []
    for name, text in sorted(lane_outputs.items()):
        parsed = parse_train_output(text)
        sps = steady_sps(parsed["updates"], batch_size, warmup)
        if sps is None:
            failed.append(name)
        else:
            per_lane[name] = round(sps, 1)
        if parsed["run_dir"]:
            run_dirs[name] = parsed["run_dir"]
        warnings.extend(f"{name}: {w}" for w in parsed["resource_warnings"])
    values = list(per_lane.values())
    return {
        "per_lane_sps": per_lane,
        "aggregate_sps": round(sum(values), 1) if values else None,
        "lane_sps_min": round(min(values), 1) if values else None,
        "lane_sps_max": round(max(values), 1) if values else None,
        "lanes_measured": len(values),
        "failed_lanes": failed,
        "run_dirs": run_dirs,
        "resource_warnings": warnings,
    }


def recorded_torch_threads(run_dir):
    """The torch thread count the trainer recorded in run.json, if any."""
    path = Path(run_dir) / "run.json"
    if not path.exists():
        return None
    try:
        with open(path) as f:
            record = json.load(f)
    except (OSError, ValueError):
        return None
    return (record.get("resources") or {}).get("torch_threads")


def queue_outcome(queue_dir):
    """(all_success, detail) from the queue runner's state file."""
    state_path = Path(queue_dir) / "queue_state.yaml"
    if not state_path.exists():
        return False, "no queue_state.yaml"
    with open(state_path) as f:
        state = yaml.safe_load(f) or {}
    completed = state.get("completed", [])
    bad = [e for e in completed if e.get("status") != "success"]
    if bad:
        return False, "; ".join(f"{e.get('name')}: {e.get('status')}" for e in bad)
    return True, f"{len(completed)} lanes succeeded"


def run_arm(arm, cfg, work_dir, args):
    """Run one grid arm through train_queue.py and measure it."""
    label = arm_label(arm)
    arm_dir = work_dir / f"arm_{label}"
    cfg_path, queue_path = write_arm_files(arm_dir, cfg, arm["lanes"])
    queue_dir = arm_dir / "queue"
    env = {**os.environ, resources.ENV_VAR: str(arm["threads"])}
    cmd = [sys.executable, str(Path(__file__).resolve().parent / "train_queue.py"),
           str(queue_path),
           "--parallel", str(arm["lanes"]), "--queue-dir", str(queue_dir),
           "--status-interval", "0"]
    result = {"lanes": arm["lanes"], "threads": arm["threads"], "label": label,
              "error": None, "aggregate_sps": None}
    print(f"\n=== arm {label}: {arm['lanes']} lanes x {arm['threads']} torch threads ===",
          flush=True)
    started = time.time()
    with CpuSampler(args.cpu_sample_seconds) as sampler:
        try:
            proc = subprocess.run(cmd, env=env, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True,
                                  timeout=args.arm_timeout)
            if proc.returncode != 0:
                tail = " / ".join(proc.stdout.strip().splitlines()[-3:]) or "no output"
                result["error"] = f"train_queue exit {proc.returncode}: {tail[:300]}"
        except subprocess.TimeoutExpired as exc:
            result["error"] = f"timeout after {args.arm_timeout}s"
            print(f"  {result['error']}; output tail: "
                  f"{(exc.stdout or b'')[-300:] if exc.stdout else ''}", flush=True)
    result["wall_s"] = round(time.time() - started, 1)
    result.update(sampler.summary())

    ok, detail = queue_outcome(queue_dir)
    if not ok and result["error"] is None:
        result["error"] = f"queue not fully successful: {detail}"

    logs_dir = queue_dir / "logs"
    lane_outputs = {p.stem: p.read_text(errors="replace")
                    for p in sorted(logs_dir.glob("*.log"))} if logs_dir.is_dir() else {}
    batch = int(cfg["num_envs"]) * int(cfg["num_steps"])
    result.update(summarize_lanes(lane_outputs, batch, args.warmup))
    if result["error"] is None and result["lanes_measured"] != arm["lanes"]:
        result["error"] = (f"measured {result['lanes_measured']}/{arm['lanes']} lanes; "
                           f"failed: {result['failed_lanes']}")

    cores, rss, observed_threads = [], [], set()
    for name, run_dir in result["run_dirs"].items():
        if Path(run_dir).is_dir():
            try:
                m = read_sys_metrics(run_dir, args.warmup)
                if "tree_cpu_cores_mean" in m:
                    cores.append(m["tree_cpu_cores_mean"])
                if "tree_rss_mb_max" in m:
                    rss.append(m["tree_rss_mb_max"])
            except Exception as exc:  # best-effort
                print(f"  (could not read sys/ metrics of {run_dir}: {exc})")
            observed = recorded_torch_threads(run_dir)
            if observed is not None:
                observed_threads.add(observed)
            if not args.keep_runs:
                shutil.rmtree(run_dir, ignore_errors=True)
    if cores:
        result["lane_cpu_cores_mean"] = round(sum(cores) / len(cores), 2)
    if rss:
        result["lane_rss_mb_max"] = round(max(rss), 1)
    if observed_threads:
        result["torch_threads_observed"] = sorted(observed_threads)
        if observed_threads != {arm["threads"]} and result["error"] is None:
            result["error"] = (f"lanes ran with torch threads {sorted(observed_threads)}, "
                               f"not {arm['threads']} (is MEGAMEK_TORCH_THREADS pre-set?)")
    if not args.keep_runs:
        result.pop("run_dirs", None)

    if result["error"]:
        print(f"  FAILED: {result['error']}", flush=True)
    else:
        print(f"  aggregate {result['aggregate_sps']} SPS "
              f"(per lane {result['lane_sps_min']}-{result['lane_sps_max']}), "
              f"system CPU {result.get('cpu_pct_second_half', '?')}%, "
              f"wall {result['wall_s']}s", flush=True)
    return result


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def best_arm(results):
    measured = [r for r in results if r.get("aggregate_sps") and not r.get("error")]
    if not measured:
        return None
    return max(measured, key=lambda r: r["aggregate_sps"])


def print_table(results, n_cpus):
    best = best_arm(results)
    print(f"\n{'arm':>8} {'lanes':>5} {'thr':>4} {'agg SPS':>8} {'lane SPS':>14} "
          f"{'cores/lane':>10} {'sys CPU%':>8} {'RSS/lane':>9} {'wall':>7}")
    for r in results:
        if r.get("error"):
            print(f"{r['label']:>8} {r['lanes']:>5} {r['threads']:>4} {'FAILED':>8}  {r['error'][:60]}")
            continue
        mark = " <- best" if best is r else ""
        lane = f"{r['lane_sps_min']:.0f}-{r['lane_sps_max']:.0f}"
        cores = r.get("lane_cpu_cores_mean", "—")
        cpu = r.get("cpu_pct_second_half", "—")
        rss = f"{r['lane_rss_mb_max'] / 1024:.1f}G" if r.get("lane_rss_mb_max") else "—"
        print(f"{r['label']:>8} {r['lanes']:>5} {r['threads']:>4} {r['aggregate_sps']:>8.0f} "
              f"{lane:>14} {str(cores):>10} {str(cpu):>8} {rss:>9} {r['wall_s']:>6.0f}s{mark}")
    print(f"\n{n_cpus} logical CPUs. Aggregate SPS = sum of per-lane steady-state SPS.")
    if best:
        print(f"Best: {best['lanes']} lanes x {best['threads']} torch threads "
              f"({best['aggregate_sps']:.0f} SPS aggregate). Apply as --parallel {best['lanes']}"
              + (f" with MEGAMEK_TORCH_THREADS={best['threads']}"
                 if best["threads"] != resources.lane_torch_threads(best["lanes"], n_cpus)
                 else " (derived thread cap already matches)."))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True,
                   help="Training config YAML giving the workload (units, board, channels)")
    p.add_argument("--grid", required=True,
                   help="Comma-separated LANESxTHREADS arms, e.g. 4x4,4x2,6x2,8xauto")
    p.add_argument("--updates", type=int, default=12,
                   help="PPO updates per lane (default 12)")
    p.add_argument("--warmup", type=int, default=2,
                   help="Updates discarded from the start of each lane (default 2)")
    p.add_argument("--num-envs", type=int, default=None,
                   help="Override the config's num_envs for the calibration runs")
    p.add_argument("--num-steps", type=int, default=None,
                   help="Override the config's num_steps for the calibration runs")
    p.add_argument("--arm-timeout", type=float, default=3 * 3600,
                   help="Seconds before an arm is killed (default 3 h)")
    p.add_argument("--cpu-sample-seconds", type=float, default=CPU_SAMPLE_SECONDS,
                   help=argparse.SUPPRESS)
    p.add_argument("--keep-runs", action="store_true",
                   help="Keep the calibration run dirs (deleted by default)")
    p.add_argument("--out", type=str, default=None,
                   help="Report JSON path (default runs/calibration/lanes_<ts>.json)")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.updates <= args.warmup:
        print(f"Error: --updates ({args.updates}) must exceed --warmup ({args.warmup})")
        sys.exit(1)
    n_cpus = os.cpu_count() or 1
    try:
        arms = parse_grid(args.grid, n_cpus)
    except ValueError as exc:
        print(f"Error: {exc}")
        sys.exit(1)
    with open(args.config) as f:
        base = yaml.safe_load(f) or {}
    cfg = derive_config(base, args.updates, args.num_envs, args.num_steps)

    stamp = time.strftime("%Y%m%d_%H%M%S")
    work_dir = CALIBRATION_DIR / f"lanes_{stamp}"
    work_dir.mkdir(parents=True, exist_ok=True)
    out_path = Path(args.out) if args.out else CALIBRATION_DIR / f"lanes_{stamp}.json"

    print(f"Lane calibration: {len(arms)} arms {[arm_label(a) for a in arms]}, "
          f"{args.updates} updates x {cfg['num_envs']} envs x {cfg['num_steps']} steps per lane, "
          f"warmup {args.warmup}, {n_cpus} logical CPUs, "
          f"workload {args.config}, work dir {work_dir}")
    report = {
        "config": args.config, "updates": args.updates, "warmup": args.warmup,
        "num_envs": cfg["num_envs"], "num_steps": cfg["num_steps"],
        "cpu_count": n_cpus, "hostname": os.environ.get("BOX_HOSTNAME") or os.uname().nodename,
        "started": stamp, "results": [],
    }
    for arm in arms:
        report["results"].append(run_arm(arm, cfg, work_dir, args))
        with open(out_path, "w") as f:  # partial report after every arm
            json.dump(report, f, indent=2)

    best = best_arm(report["results"])
    report["best"] = {"lanes": best["lanes"], "threads": best["threads"],
                      "aggregate_sps": best["aggregate_sps"]} if best else None
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print_table(report["results"], n_cpus)
    print(f"\nReport: {out_path}")
    if not args.keep_runs:
        shutil.rmtree(work_dir, ignore_errors=True)
    return report


if __name__ == "__main__":
    main()
