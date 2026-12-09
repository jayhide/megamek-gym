"""Calibrate num_envs for maximum training throughput on this machine.

Runs short *real* train_ppo.py sessions at each candidate num_envs — same
policy inference, wrappers, and backend as actual training, so the numbers
are trustworthy (tools/bench/bench_sim.py's random-action SPS overestimates by 3-4x).
Steady-state SPS is computed from per-update rollout/train timing with the
first update discarded as warmup (env reset, CUDA init). Resource usage
comes from the sys/ telemetry each run logs to TensorBoard.

The recommendation is the smallest candidate within --tolerance of the best
SPS, skipping any candidate that triggered a resource warning (low RAM,
swap growth, VRAM pressure). Prefer the smaller count: equal throughput
with more headroom.

Usage:
    poetry run python tune_envs.py --config configs/default.yaml
    poetry run python tune_envs.py --env-counts 8,12,16,20 --updates 3 --num-steps 128

Calibration run dirs are deleted afterward (--keep-runs to keep); a JSON
report is written to runs/calibration/. Apply the result by setting
`num_envs` in your config YAML — this tool never modifies configs.

Java backend note: pass --megamek-dir and expect slower candidates (JVM
startup is included in the timeout, not in the SPS measurement).
"""

import argparse
import dataclasses
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import psutil

from megamek_gym.config import MegaMekConfig

_UPDATE_RE = re.compile(
    r"\[update (\d+)/\d+.*?rollout=([\d.]+)s train=([\d.]+)s episodes=(\d+)")
_RUN_DIR_RE = re.compile(r"Run directory:\s+(runs/\S+)")
_RESOURCE_WARNING_KEYWORDS = ("RAM low", "Swap", "VRAM")


def parse_train_output(text):
    """Extract per-update timing, the run directory, and resource warnings
    from train_ppo.py stdout."""
    updates = [
        {"update": int(m.group(1)), "rollout_s": float(m.group(2)),
         "train_s": float(m.group(3)), "episodes": int(m.group(4))}
        for m in _UPDATE_RE.finditer(text)
    ]
    run_dir_match = _RUN_DIR_RE.search(text)
    warnings = [
        line.strip() for line in text.splitlines()
        if "WARNING:" in line
        and any(k in line for k in _RESOURCE_WARNING_KEYWORDS)
    ]
    return {
        "updates": updates,
        "run_dir": run_dir_match.group(1) if run_dir_match else None,
        "resource_warnings": warnings,
    }


def steady_sps(updates, batch_size, warmup=1):
    """Steady-state steps/sec from per-update timing, discarding the first
    `warmup` updates. Falls back to all updates if too few remain."""
    measured = updates[warmup:] or updates
    if not measured:
        return None
    total_s = sum(u["rollout_s"] + u["train_s"] for u in measured)
    if total_s <= 0:
        return None
    return batch_size * len(measured) / total_s


def read_sys_metrics(run_dir, warmup=1):
    """Summarize the sys/ telemetry scalars from a run's TensorBoard events."""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    ea = EventAccumulator(str(run_dir))
    ea.Reload()
    tags = ea.Tags()["scalars"]

    def vals(tag, skip_warmup=False):
        if tag not in tags:
            return []
        values = [e.value for e in ea.Scalars(tag)]
        if skip_warmup and len(values) > warmup:
            values = values[warmup:]
        return values

    metrics = {}
    cores = vals("sys/tree_cpu_cores", skip_warmup=True)
    if cores:
        metrics["tree_cpu_cores_mean"] = round(sum(cores) / len(cores), 2)
    rss = vals("sys/tree_rss_mb")
    if rss:
        metrics["tree_rss_mb_max"] = round(max(rss), 1)
    ram = vals("sys/ram_available_mb")
    if ram:
        metrics["ram_available_mb_min"] = round(min(ram), 1)
    vram = vals("sys/vram_used_mb")
    if vram:
        metrics["vram_used_mb_max"] = round(max(vram), 1)
    return metrics


def recommend(results, tolerance=0.05):
    """Smallest clean candidate within `tolerance` of the best SPS.

    Candidates with resource warnings are excluded (they exceeded capacity)
    unless every measured candidate warned.
    """
    measured = [r for r in results if r.get("sps")]
    if not measured:
        return None
    clean = [r for r in measured if not r.get("resource_warnings")]
    pool = clean or measured
    best_sps = max(r["sps"] for r in pool)
    for r in sorted(pool, key=lambda r: r["n_envs"]):
        if r["sps"] >= (1 - tolerance) * best_sps:
            return r
    return None


def run_candidate(n_envs, num_steps, updates, args):
    """Run one short training session and return its measurements."""
    cmd = [
        sys.executable, str(Path(__file__).resolve().parent / "train_ppo.py"),
        "--exp-name", "calibrate",
        "--num-envs", str(n_envs),
        "--num-steps", str(num_steps),
        "--total-timesteps", str(n_envs * num_steps * updates),
        "--seed", str(args.seed),
    ]
    if args.config:
        cmd += ["--config", args.config]
    if args.megamek_dir:
        cmd += ["--megamek-dir", args.megamek_dir]
    if args.cuda is not None:
        cmd += ["--cuda", args.cuda]

    result = {"n_envs": n_envs, "sps": None, "resource_warnings": [], "error": None}
    deadline = time.time() + args.candidate_timeout
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True)
    lines = []
    try:
        for line in proc.stdout:
            lines.append(line)
            if "[update" in line or "WARNING:" in line:
                print(f"    {line.rstrip()}", flush=True)
            if time.time() > deadline:
                proc.kill()
                result["error"] = f"timeout after {args.candidate_timeout}s"
                break
        proc.wait(timeout=60)
    except KeyboardInterrupt:
        proc.kill()
        proc.wait()
        raise
    output = "".join(lines)

    if result["error"] is None and proc.returncode != 0:
        result["error"] = f"exit code {proc.returncode}: {output.strip().splitlines()[-1][:200] if output.strip() else 'no output'}"

    parsed = parse_train_output(output)
    result["updates_measured"] = len(parsed["updates"])
    result["resource_warnings"] = parsed["resource_warnings"]
    if result["error"] is None:
        result["sps"] = steady_sps(parsed["updates"], n_envs * num_steps, args.warmup)
        if result["sps"] is None:
            # Exit 0 but nothing measurable — surface the output tail instead
            # of an ambiguous sps=None "success".
            tail = " / ".join(output.strip().splitlines()[-3:]) or "no output"
            result["error"] = (
                f"no update timings parsed from train output "
                f"({result['updates_measured']} update lines); tail: {tail[:300]}"
            )

    run_dir = parsed["run_dir"]
    if run_dir and Path(run_dir).is_dir():
        try:
            result.update(read_sys_metrics(run_dir, args.warmup))
        except Exception as exc:  # telemetry summary is best-effort
            print(f"    (could not read sys/ metrics: {exc})")
        if not args.keep_runs:
            shutil.rmtree(run_dir, ignore_errors=True)
        else:
            result["run_dir"] = run_dir
    return result


def default_env_counts():
    n_cores = os.cpu_count() or 8
    candidates = [4, 6, 8, 12, 16, 20, 24, 32]
    return [c for c in candidates if c <= n_cores * 3 // 2] or [n_cores]


def print_table(results, n_cores):
    print(f"\n{'Envs':>5} {'SPS':>8} {'SPS/env':>8} {'CPU cores':>10} "
          f"{'RSS max MB':>11} {'RAM min MB':>11}  Notes")
    print("-" * 75)
    for r in results:
        if r["sps"] is None:
            note = r.get("error") or "no measurement"
            print(f"{r['n_envs']:>5} {'—':>8} {'—':>8} {'—':>10} {'—':>11} {'—':>11}  FAILED: {note}")
            continue
        cores = r.get("tree_cpu_cores_mean")
        note = f"{len(r['resource_warnings'])} resource warning(s)" if r["resource_warnings"] else ""
        print(f"{r['n_envs']:>5} {r['sps']:>8.0f} {r['sps'] / r['n_envs']:>8.1f} "
              f"{f'{cores:.1f}/{n_cores}' if cores is not None else '—':>10} "
              f"{r.get('tree_rss_mb_max', float('nan')):>11.0f} "
              f"{r.get('ram_available_mb_min', float('nan')):>11.0f}  {note}")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Calibrate num_envs for maximum training throughput")
    parser.add_argument("--config", type=str, default=None,
                        help="Config YAML passed through to train_ppo.py")
    parser.add_argument("--megamek-dir", type=str, default=None,
                        help="Passed through to train_ppo.py (Java backend)")
    parser.add_argument("--env-counts", type=str, default=None,
                        help="Comma-separated candidates (default: derived from core count)")
    parser.add_argument("--updates", type=int, default=4,
                        help="Updates per candidate (first --warmup discarded)")
    parser.add_argument("--warmup", type=int, default=1,
                        help="Leading updates to discard from the SPS measurement")
    parser.add_argument("--num-steps", type=int, default=None,
                        help="Rollout length override (default: config value; "
                             "smaller = faster sweep, same per-step cost)")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--cuda", type=str, default=None, choices=["True", "False"],
                        help="Passed through to train_ppo.py")
    parser.add_argument("--tolerance", type=float, default=0.05,
                        help="Recommend smallest candidate within this fraction of best SPS")
    parser.add_argument("--candidate-timeout", type=int, default=900,
                        help="Seconds before a candidate is killed and marked failed")
    parser.add_argument("--keep-runs", action="store_true",
                        help="Keep calibration run dirs instead of deleting them")
    args = parser.parse_args(argv)

    cfg = MegaMekConfig.load(args.config) if args.config else MegaMekConfig()
    num_steps = args.num_steps or cfg.num_steps
    env_counts = ([int(x) for x in args.env_counts.split(",")]
                  if args.env_counts else default_env_counts())
    n_cores = os.cpu_count() or 1

    print(f"Calibrating num_envs on {n_cores} cores, "
          f"{psutil.virtual_memory().total / 2**30:.0f} GB RAM")
    print(f"  backend={cfg.backend} num_steps={num_steps} "
          f"updates={args.updates} (warmup={args.warmup}) candidates={env_counts}\n")

    results = []
    for n_envs in env_counts:
        print(f"  --- {n_envs} envs "
              f"({n_envs * num_steps * args.updates:,} timesteps) ---")
        result = run_candidate(n_envs, num_steps, args.updates, args)
        results.append(result)
        if result["sps"]:
            print(f"    => {result['sps']:.0f} SPS steady-state\n")
        else:
            print(f"    => FAILED: {result.get('error')}\n")

    print_table(results, n_cores)

    rec = recommend(results, args.tolerance)
    report = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "machine": {"cpu_cores": n_cores,
                    "ram_total_mb": round(psutil.virtual_memory().total / 2**20)},
        "config": args.config,
        "backend": cfg.backend,
        "num_steps": num_steps,
        "updates": args.updates,
        "warmup": args.warmup,
        "tolerance": args.tolerance,
        "results": results,
        "recommended_num_envs": rec["n_envs"] if rec else None,
    }
    report_dir = Path("runs/calibration")
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / f"calibration_{time.strftime('%Y%m%d_%H%M%S')}.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")

    if rec:
        print(f"\nRecommendation: num_envs: {rec['n_envs']} "
              f"({rec['sps']:.0f} SPS; smallest within {args.tolerance:.0%} of best)")
        print(f"  Apply it in your config YAML — e.g. add `num_envs: {rec['n_envs']}` "
              f"to {args.config or 'configs/default.yaml'}")
    else:
        print("\nNo recommendation — all candidates failed.")
    print(f"  Report: {report_path}")
    return report


if __name__ == "__main__":
    main()
