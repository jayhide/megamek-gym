"""Sequential training queue runner.

Runs multiple train_ppo.py sessions one after another, with error recovery
so a single bad run doesn't kill the whole batch.

Usage:
    poetry run python train_queue.py sweep.yaml
    poetry run python train_queue.py sweep.yaml --dry-run
    poetry run python train_queue.py --resume runs/queue__*/queue_state.yaml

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

import torch
import yaml

from megamek_gym import run_records


def fmt_time(seconds):
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def parse_args():
    parser = argparse.ArgumentParser(description="Run a queue of training sessions")
    parser.add_argument("queue_file", type=str, nargs="?", default=None,
                        help="Path to queue YAML file")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print commands without executing")
    parser.add_argument("--resume", type=str, default=None,
                        help="Path to queue_state.yaml from an interrupted queue")
    return parser.parse_args()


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
    with open(path, "w") as f:
        yaml.dump(state, f, default_flow_style=False, sort_keys=False)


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


_stop_after_current = False


def main():
    global _stop_after_current
    args = parse_args()

    if args.resume:
        state = load_state(args.resume)
        queue_dir = Path(args.resume).parent
        runs = load_queue(state["queue_file"])
        completed = state.get("completed", [])
        print(f"Resuming queue from {args.resume} ({len(completed)}/{len(runs)} completed)")
    else:
        if not args.queue_file:
            print("Error: queue_file is required (or use --resume)")
            sys.exit(1)
        runs = load_queue(args.queue_file)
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

    state_path = queue_dir / "queue_state.yaml"
    total_runs = len(runs)
    start_idx = len(completed)

    print(f"\n=== Training Queue: {total_runs} runs ===\n")

    if args.dry_run:
        for i, run in enumerate(runs):
            status = "DONE" if i < start_idx else "PENDING"
            cmd = ["poetry", "run", "python", "train_ppo.py", "--config", run["config"]]
            print(f"[{i+1}/{total_runs}] {run['name']} ({status})")
            print(f"  {' '.join(cmd)}")
        return

    # Signal handling: first Ctrl+C stops after current run, second kills
    def handle_signal(sig, frame):
        global _stop_after_current
        if _stop_after_current:
            print("\nForce quit.")
            sys.exit(1)
        _stop_after_current = True
        print("\nInterrupted -- will stop after current run finishes.")
        print("Press Ctrl+C again to force quit.")

    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)

    queue_start = time.time()
    results = list(completed)  # carry forward completed results

    for i in range(start_idx, total_runs):
        if _stop_after_current:
            print(f"\nStopping queue (interrupted before run {i+1}).")
            break

        run = runs[i]
        cmd = ["poetry", "run", "python", "train_ppo.py", "--config", run["config"]]
        exp_name = get_exp_name(run["config"])

        print(f"[{i+1}/{total_runs}] {run['name']} ({run['config']})")
        print(f"  Started: {time.strftime('%Y-%m-%d %H:%M:%S')}")

        run_start = time.time()
        try:
            env = {**os.environ,
                   "MEGAMEK_QUEUE_DIR": str(queue_dir),
                   "MEGAMEK_QUEUE_NAME": run["name"],
                   "MEGAMEK_QUEUE_INDEX": str(i)}
            result = subprocess.run(cmd, env=env)
            exit_code = result.returncode
        except Exception as e:
            print(f"  Error launching: {e}")
            exit_code = -1

        duration = time.time() - run_start
        success = exit_code == 0
        run_dir = find_run_dir_by_record(queue_dir, i)
        if run_dir is None and success:
            run_dir = find_run_dir(exp_name, run_start)

        stats = load_run_stats(run_dir)

        status_str = "SUCCESS" if success else f"FAILED (exit code {exit_code})"
        print(f"  {status_str} in {fmt_time(duration)}")
        if run_dir:
            print(f"  Run dir: {run_dir}")
        if stats:
            print(f"  {fmt_stats(stats)}")
        print()

        entry = {
            "index": i,
            "name": run["name"],
            "config": run["config"],
            "status": "success" if success else "failed",
            "exit_code": exit_code,
            "duration_seconds": round(duration, 1),
            "run_dir": run_dir,
            "stats": stats,
        }
        results.append(entry)
        state["completed"] = results
        save_state(state_path, state)

    # Summary
    total_time = time.time() - queue_start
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
