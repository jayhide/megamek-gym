"""Training queue runner (sequential or parallel lanes).

Runs multiple train_ppo.py sessions with error recovery so a single bad run
doesn't kill the whole batch. With --parallel K, up to K runs execute
concurrently ("lanes") and the next queued run launches whenever a lane
frees up — one training run only uses a fraction of the machine (see
docs/training.md "Throughput Calibration"), so lanes scale sweep throughput
near-linearly.

Usage:
    poetry run python train_queue.py sweep.yaml
    poetry run python train_queue.py sweep.yaml --parallel 2
    poetry run python train_queue.py sweep.yaml --dry-run
    poetry run python train_queue.py --resume runs/queue__*/queue_state.yaml

--resume launches runs that never started, and also retries failed/aborted
ones: if a failed run's directory has a checkpoints/latest.pt (written on
graceful abort and periodically during training), it relaunches with
train_ppo.py --resume so training continues from that checkpoint in the
original run dir; otherwise it restarts from scratch. Successful runs are
never rerun.

Queue YAML format:
    runs:
      - name: "lr-high"              # optional display label
        config: configs/lr_high.yaml  # required: complete training config
      - config: configs/lr_low.yaml   # name defaults to config stem
"""

import argparse
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import yaml

from megamek_gym import run_records

POLL_SECONDS = 1.0            # lane poll interval
# Minimum gap between launches: train_ppo run dirs are named with 1-second
# timestamp resolution, so simultaneous launches of the same config+seed
# would collide on the run directory.
LAUNCH_STAGGER_SECONDS = 2.0
STATUS_INTERVAL_SECONDS = 30.0  # default --status-interval for parallel lanes


def fmt_time(seconds):
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Run a queue of training sessions")
    parser.add_argument("queue_file", type=str, nargs="?", default=None,
                        help="Path to queue YAML file")
    parser.add_argument("--parallel", type=int, default=None,
                        help="Max concurrent training runs (lanes). Default: 1, "
                             "or the value stored in queue_state.yaml on --resume. "
                             "Machine-specific knob — deliberately not a config field.")
    parser.add_argument("--status-interval", type=float, default=STATUS_INTERVAL_SECONDS,
                        help="Seconds between per-lane progress lines when --parallel > 1 "
                             "(tailed from each lane's log; 0 disables)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print commands without executing")
    parser.add_argument("--resume", type=str, default=None,
                        help="Path to queue_state.yaml from an interrupted queue. "
                             "Launches never-started runs and retries failed ones "
                             "(resuming from their checkpoints/latest.pt when present)")
    return parser.parse_args(argv)


def load_queue(path):
    with open(path) as f:
        queue = yaml.safe_load(f)

    if not isinstance(queue, dict) or "runs" not in queue:
        print(f"Error: {path} must contain a 'runs' list")
        sys.exit(1)

    runs = queue["runs"]
    if not isinstance(runs, list) or len(runs) == 0:
        print(f"Error: {path} 'runs' must be a non-empty list")
        sys.exit(1)

    # Validate and normalize
    for i, run in enumerate(runs):
        if "config" not in run:
            print(f"Error: run {i} missing 'config' field")
            sys.exit(1)
        if not os.path.exists(run["config"]):
            print(f"Error: config not found: {run['config']}")
            sys.exit(1)
        if "name" not in run:
            run["name"] = Path(run["config"]).stem

    return runs


def load_state(path):
    with open(path) as f:
        return yaml.safe_load(f)


def save_state(path, state):
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "w") as f:
        yaml.dump(state, f, default_flow_style=False, sort_keys=False)
    os.replace(tmp, path)


def find_run_dir_by_record(queue_dir, index):
    """Find the run dir whose run.json records this queue entry (deterministic)."""
    queue_dir = str(queue_dir)
    for record in run_records.iter_records():
        q = record.get("queue")
        if q and q.get("queue_dir") == queue_dir and q.get("index") == index:
            return record["run_dir"]
    return None


def find_run_dir(exp_name, start_time):
    """Find the run directory created by train_ppo.py after start_time.

    mtime-based fallback for runs without a run.json queue record."""
    runs_dir = Path("runs")
    if not runs_dir.exists():
        return None
    candidates = []
    for d in runs_dir.iterdir():
        if d.is_dir() and d.name.startswith(exp_name + "__"):
            if d.stat().st_mtime >= start_time:
                candidates.append(d)
    if candidates:
        return str(max(candidates, key=lambda d: d.stat().st_mtime))
    return None


def get_exp_name(config_path):
    """Read exp_name from a config YAML."""
    try:
        with open(config_path) as f:
            cfg = yaml.safe_load(f)
        return cfg.get("exp_name", Path(config_path).stem)
    except Exception:
        return Path(config_path).stem


def load_run_stats(run_dir):
    """Load game stats from a run's record (fast) or its checkpoint (fallback)."""
    if not run_dir:
        return None
    record = run_records.load_record(run_dir)
    if record and record.get("metrics"):
        m = record["metrics"]
        return {
            "total_games": m.get("total_games", 0),
            "total_wins": m.get("total_wins", 0),
            "total_losses": m.get("total_losses", 0),
            "total_draws": m.get("total_draws", 0),
            "total_crashes": m.get("total_crashes", 0),
            "total_early_terms": m.get("total_early_terms", 0),
            "rolling_win_pct": m.get("rolling_win_pct"),
        }
    ckpt_path = Path(run_dir) / "checkpoints" / "latest.pt"
    if not ckpt_path.exists():
        return None
    try:
        import torch  # deferred: keeps queue startup light on the common path

        ckpt = torch.load(ckpt_path, weights_only=False, map_location="cpu")
        rolling = ckpt.get("rolling_outcomes", [])
        rolling_wr = sum(rolling) / len(rolling) * 100 if len(rolling) >= 10 else None
        return {
            "total_games": ckpt.get("total_games", 0),
            "total_wins": ckpt.get("total_wins", 0),
            "total_losses": ckpt.get("total_losses", 0),
            "total_draws": ckpt.get("total_draws", 0),
            "total_crashes": ckpt.get("total_crashes", 0),
            "total_early_terms": ckpt.get("total_early_terms", 0),
            "rolling_win_pct": rolling_wr,
        }
    except Exception:
        return None


def fmt_stats(stats):
    """Format stats dict into a readable string."""
    if not stats:
        return ""
    g = stats["total_games"]
    w, l, d = stats["total_wins"], stats["total_losses"], stats["total_draws"]
    c, e = stats["total_crashes"], stats["total_early_terms"]
    wr = w / g * 100 if g > 0 else 0
    rwr = stats.get("rolling_win_pct")
    rwr_str = f", rolling {rwr:.1f}%" if rwr is not None else ""
    return f"{g:,} games (W:{w} L:{l} D:{d} C:{c} E:{e} — {wr:.1f}% win rate{rwr_str})"


def build_cmd(run, resume_from=None):
    """Command line for one training run (also the test seam)."""
    cmd = ["poetry", "run", "python", "train_ppo.py", "--config", run["config"]]
    if resume_from:
        cmd += ["--resume", str(resume_from)]
    return cmd


def resume_checkpoint(entry):
    """Checkpoint a previously-failed queue entry can resume from, if any.

    train_ppo.py --resume restores full training state (model, optimizer,
    global_step, game tallies) and continues in the original run directory."""
    run_dir = entry.get("run_dir")
    if not run_dir:
        return None
    ckpt = Path(run_dir) / "checkpoints" / "latest.pt"
    return str(ckpt) if ckpt.exists() else None


def validate_ports(runs, parallel):
    """With parallel lanes, any two runs may overlap in time, so java-backend
    configs must occupy disjoint port ranges [rl_port, rl_port + num_envs).

    Config YAML is the source of truth for ports — the queue never injects
    --port-base; it refuses ambiguous queues instead."""
    if parallel <= 1:
        return
    ranges = []
    for run in runs:
        try:
            with open(run["config"]) as f:
                cfg = yaml.safe_load(f) or {}
        except Exception:
            continue
        if cfg.get("backend", "sim") == "sim":
            continue
        base = cfg.get("rl_port", 9999)
        ranges.append((run["name"], run["config"], base, base + cfg.get("num_envs", 8)))
    for i in range(len(ranges)):
        for j in range(i + 1, len(ranges)):
            a, b = ranges[i], ranges[j]
            if a[2] < b[3] and b[2] < a[3]:
                print(f"Error: java-backend port ranges overlap with --parallel {parallel}:")
                print(f"  {a[0]} ({a[1]}): ports {a[2]}-{a[3] - 1}")
                print(f"  {b[0]} ({b[1]}): ports {b[2]}-{b[3] - 1}")
                print("  Give each java config a disjoint rl_port (stride >= num_envs).")
                sys.exit(1)


def launch_run(run, index, total, queue_dir, parallel, resume_from=None):
    """Launch one training subprocess; returns its lane dict."""
    env = {**os.environ,
           "MEGAMEK_QUEUE_DIR": str(queue_dir),
           "MEGAMEK_QUEUE_NAME": run["name"],
           "MEGAMEK_QUEUE_INDEX": str(index)}
    log_path = None
    log_file = None
    if parallel > 1:
        logs_dir = queue_dir / "logs"
        logs_dir.mkdir(exist_ok=True)
        log_path = logs_dir / f"{index:02d}_{run['name']}.log"
        log_file = open(log_path, "a" if resume_from else "w")

    print(f"[{index + 1}/{total}] {run['name']} ({run['config']})")
    if resume_from:
        print(f"  Resuming from {resume_from}")
    print(f"  Started: {time.strftime('%Y-%m-%d %H:%M:%S')}"
          + (f" | log: {log_path}" if log_path else ""))

    # start_new_session detaches the child from our process group so a
    # terminal Ctrl+C reaches only the queue, enabling the graceful drain.
    proc = subprocess.Popen(build_cmd(run, resume_from), env=env,
                            start_new_session=True,
                            stdout=log_file, stderr=log_file)
    return {"index": index, "run": run, "exp_name": get_exp_name(run["config"]),
            "proc": proc, "start_time": time.time(), "resume_from": resume_from,
            "log_path": log_path, "log_file": log_file,
            "log_offset": 0, "last_update_line": None}


def complete_lane(lane, exit_code, queue_dir, parallel):
    """Build the queue_state entry for a finished lane and print its outcome."""
    if lane["log_file"]:
        lane["log_file"].close()
    duration = time.time() - lane["start_time"]
    success = exit_code == 0
    index = lane["index"]
    run_dir = find_run_dir_by_record(queue_dir, index)
    if run_dir is None and success and parallel == 1:
        # mtime fallback can mis-attribute dirs between concurrent lanes
        run_dir = find_run_dir(lane["exp_name"], lane["start_time"])
    stats = load_run_stats(run_dir)

    status_str = "SUCCESS" if success else f"FAILED (exit code {exit_code})"
    print(f"[{index + 1}] {lane['run']['name']}: {status_str} in {fmt_time(duration)}")
    if run_dir:
        print(f"  Run dir: {run_dir}")
    if stats:
        print(f"  {fmt_stats(stats)}")
    print()

    entry = {
        "index": index,
        "name": lane["run"]["name"],
        "config": lane["run"]["config"],
        "status": "success" if success else "failed",
        "exit_code": exit_code,
        "duration_seconds": round(duration, 1),
        "run_dir": run_dir,
        "stats": stats,
    }
    if lane["log_path"]:
        entry["log_file"] = str(lane["log_path"])
    if lane.get("resume_from"):
        entry["resumed_from"] = lane["resume_from"]
    return entry


def poll_lane_progress(lane):
    """Read new log bytes since the last poll and remember the latest
    '[update ...]' line. Incremental + sticky: a rollout emits tens of KB
    of per-episode lines between update lines, so a fixed-size tail would
    intermittently miss them."""
    if not lane["log_path"]:
        return
    try:
        with open(lane["log_path"], "rb") as f:
            f.seek(lane["log_offset"])
            chunk = f.read()
    except OSError:
        return
    if not chunk:
        return
    end = chunk.rfind(b"\n") + 1  # re-read any trailing partial line next poll
    lane["log_offset"] += end
    for line in chunk[:end].decode(errors="replace").splitlines():
        if line.startswith("[update "):
            lane["last_update_line"] = line.strip()


def _trim_update_line(line):
    """Keep the glanceable prefix: '[update N/M | pct | ETA hh:mm:ss] SPS=X'."""
    return line.split(" | pg=")[0]


def print_lane_status(lanes):
    print(f"  --- status {time.strftime('%H:%M:%S')} ---")
    for lane in sorted(lanes, key=lambda l: l["index"]):
        poll_lane_progress(lane)
        line = lane["last_update_line"]
        desc = _trim_update_line(line) if line else "(starting — no updates yet)"
        print(f"  [{lane['index'] + 1}] {lane['run']['name']}: {desc}")


def _signal_lane(lane, sig):
    try:
        os.killpg(lane["proc"].pid, sig)  # pgid == pid via start_new_session
    except ProcessLookupError:
        pass


_interrupt_count = 0


def main(argv=None):
    global _interrupt_count
    _interrupt_count = 0
    args = parse_args(argv)

    if args.resume:
        state = load_state(args.resume)
        queue_dir = Path(args.resume).parent
        runs = load_queue(state["queue_file"])
        completed = state.get("completed", [])
        parallel = args.parallel or state.get("parallel") or 1
        succeeded_before = sum(1 for e in completed if e["status"] == "success")
        print(f"Resuming queue from {args.resume} "
              f"({succeeded_before}/{len(runs)} succeeded)")
    else:
        if not args.queue_file:
            print("Error: queue_file is required (or use --resume)")
            sys.exit(1)
        runs = load_queue(args.queue_file)
        parallel = args.parallel or 1
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        queue_dir = Path(f"runs/queue__{timestamp}")
        queue_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(args.queue_file, queue_dir / "queue.yaml")
        state = {
            "queue_file": args.queue_file,
            "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "completed": [],
        }
        completed = []
    state["parallel"] = parallel

    if parallel < 1:
        print(f"Error: --parallel must be >= 1 (got {parallel})")
        sys.exit(1)

    state_path = queue_dir / "queue_state.yaml"
    total_runs = len(runs)
    # Only successful entries are done. Failed/aborted entries go back into
    # pending: relaunched with --resume from their run's latest.pt when one
    # exists (continuing in the original run dir), from scratch otherwise.
    by_index = {e["index"]: e for e in completed}
    done = {i for i, e in by_index.items() if e["status"] == "success"}
    resume_ckpts = {i: resume_checkpoint(e) for i, e in by_index.items()
                    if e["status"] != "success"}
    pending = [i for i in range(total_runs) if i not in done]
    if resume_ckpts:
        resumable = sum(1 for c in resume_ckpts.values() if c)
        print(f"Retrying {len(resume_ckpts)} failed run(s) "
              f"({resumable} resumable from checkpoint)")

    validate_ports(runs, parallel)

    lane_desc = f", {parallel} parallel lanes" if parallel > 1 else ""
    print(f"\n=== Training Queue: {total_runs} runs{lane_desc} ===")
    if parallel > 1 and not args.dry_run:
        print(f"  Lane output: {queue_dir}/logs/ (follow live: tail -f {queue_dir}/logs/*.log)")
        if args.status_interval > 0:
            print(f"  Progress lines every {args.status_interval:.0f}s (--status-interval)")
    print()

    if args.dry_run:
        for i, run in enumerate(runs):
            if i in done:
                status = "DONE"
            elif resume_ckpts.get(i):
                status = "RESUME"
            elif i in resume_ckpts:
                status = "RETRY"
            else:
                status = "PENDING"
            print(f"[{i + 1}/{total_runs}] {run['name']} ({status})")
            print(f"  {' '.join(build_cmd(run, resume_ckpts.get(i)))}")
        return

    # Signal handling: 1st Ctrl+C drains (in-flight runs continue), 2nd aborts
    # them gracefully (SIGINT -> train_ppo finalizes run.json), 3rd force-kills.
    # The handler only counts + prints; all process actions live in the loop.
    def handle_signal(sig, frame):
        global _interrupt_count
        _interrupt_count += 1
        if _interrupt_count == 1:
            print("\nInterrupted -- draining: no new runs will launch; "
                  "in-flight runs continue. Ctrl+C again to abort them.")
        elif _interrupt_count == 2:
            print("\nAborting in-flight runs gracefully. Ctrl+C again to force kill.")
        else:
            print("\nForce killing in-flight runs.")

    prev_handlers = {sig: signal.signal(sig, handle_signal)
                     for sig in (signal.SIGINT, signal.SIGTERM)}

    queue_start = time.time()
    results = list(completed)  # carry forward completed results

    def record_result(entry):
        """Add a result, replacing any prior entry for the same index (a
        retried run's outcome supersedes its old failed entry)."""
        results[:] = [r for r in results if r.get("index") != entry["index"]]
        results.append(entry)
        state["completed"] = results
        save_state(state_path, state)

    lanes = []
    last_launch = float("-inf")
    last_status = time.monotonic()
    signaled_stage = 0

    try:
        while lanes or (pending and _interrupt_count == 0):
            # Reap finished lanes
            for lane in list(lanes):
                rc = lane["proc"].poll()
                if rc is None:
                    continue
                record_result(complete_lane(lane, rc, queue_dir, parallel))
                lanes.remove(lane)

            # Interrupt escalation (act once per stage)
            if _interrupt_count >= 2 and signaled_stage < 2:
                for lane in lanes:
                    _signal_lane(lane, signal.SIGINT)
                signaled_stage = 2
            if _interrupt_count >= 3 and signaled_stage < 3:
                for lane in lanes:
                    _signal_lane(lane, signal.SIGKILL)
                signaled_stage = 3

            # Launch next pending run (one per tick, enforcing the stagger)
            if (pending and _interrupt_count == 0 and len(lanes) < parallel
                    and time.monotonic() - last_launch >= LAUNCH_STAGGER_SECONDS):
                i = pending.pop(0)
                try:
                    lanes.append(launch_run(runs[i], i, total_runs, queue_dir,
                                            parallel, resume_ckpts.get(i)))
                    last_launch = time.monotonic()
                except Exception as e:
                    print(f"  Error launching {runs[i]['name']}: {e}")
                    record_result({
                        "index": i,
                        "name": runs[i]["name"],
                        "config": runs[i]["config"],
                        "status": "failed",
                        "exit_code": -1,
                        "duration_seconds": 0.0,
                        # keep the old run_dir so a later --resume can still
                        # find this run's checkpoint
                        "run_dir": by_index.get(i, {}).get("run_dir"),
                        "stats": None,
                    })

            # Periodic per-lane progress (K>1 only; K=1 inherits child stdio)
            if (parallel > 1 and lanes and args.status_interval > 0
                    and time.monotonic() - last_status >= args.status_interval):
                print_lane_status(lanes)
                last_status = time.monotonic()

            if lanes or (pending and _interrupt_count == 0):
                time.sleep(POLL_SECONDS)
    finally:
        for sig, handler in prev_handlers.items():
            signal.signal(sig, handler)

    if pending and _interrupt_count > 0:
        print(f"\nStopping queue ({len(pending)} run(s) skipped after interrupt).")

    # Summary
    total_time = time.time() - queue_start
    results.sort(key=lambda r: r.get("index", 0))  # completion order -> queue order
    succeeded = sum(1 for r in results if r["status"] == "success")
    failed = sum(1 for r in results if r["status"] == "failed")

    # Load stats for resumed results that don't have them yet
    for r in results:
        if "stats" not in r and r.get("run_dir"):
            r["stats"] = load_run_stats(r["run_dir"])

    has_stats = any(r.get("stats") for r in results)

    print("=== Queue Summary ===")
    name_width = max(len(r["name"]) for r in results) if results else 10
    if has_stats:
        print(f"  {'Run':<{name_width}}  Status    Duration   Win Rate  Roll50  Games      W/L/D/C              Config")
        for r in results:
            status = "SUCCESS" if r["status"] == "success" else "FAILED"
            dur = fmt_time(r["duration_seconds"])
            s = r.get("stats")
            if s and s["total_games"] > 0:
                wr = s["total_wins"] / s["total_games"] * 100
                wr_str = f"{wr:>5.1f}%"
                rwr = s.get("rolling_win_pct")
                rwr_str = f"{rwr:>5.1f}%" if rwr is not None else "    —"
                games_str = f"{s['total_games']:>6,}"
                wldc = f"{s['total_wins']}/{s['total_losses']}/{s['total_draws']}/{s['total_crashes']}"
            else:
                wr_str = "    —"
                rwr_str = "    —"
                games_str = "     —"
                wldc = "—"
            print(f"  {r['name']:<{name_width}}  {status:<9} {dur}   {wr_str}  {rwr_str}  {games_str}  {wldc:<20} {r['config']}")
    else:
        print(f"  {'Run':<{name_width}}  Status    Duration   Config")
        for r in results:
            status = "SUCCESS" if r["status"] == "success" else "FAILED"
            dur = fmt_time(r["duration_seconds"])
            print(f"  {r['name']:<{name_width}}  {status:<9} {dur}  {r['config']}")

    print()
    completed_count = len(results)
    skipped = total_runs - completed_count
    parts = [f"{succeeded}/{total_runs} succeeded"]
    if failed:
        parts.append(f"{failed} failed")
    if skipped:
        parts.append(f"{skipped} skipped")
    print(f"  {', '.join(parts)}")
    print(f"  Total wall time: {fmt_time(total_time)}")
    print(f"  State: {state_path}")


if __name__ == "__main__":
    main()
