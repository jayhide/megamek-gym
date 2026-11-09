#!/usr/bin/env python
"""Pull training results from a remote box's runs/ into the local runs/.

    poetry run python sync_runs.py pull box:megamek-gym/runs            # everything that matters
    poetry run python sync_runs.py pull box:megamek-gym/runs --only 'reply_*' --dry-run
    poetry run python sync_runs.py pull box:megamek-gym/runs --all-checkpoints --only exp__1__20261101_120000

SOURCE is an rsync source: `host:path` (ssh alias from ~/.ssh/config) or a
local directory. Only the files the local tooling reads are transferred —
run.json, config.yaml, TensorBoard events, checkpoints/latest.pt, evals/,
oracle/*.json, plus queue dirs (queue.yaml, queue_state.yaml, queue.log,
inbox_source.yaml, logs/) and the inbox daemon state — so experiments.py,
tb_summary.py and eval.py work on the local copy unchanged. Periodic
step_*.pt checkpoints (~9 MB each, 25 per run) stay on the box unless
--all-checkpoints is given. Nothing is ever deleted locally.
"""
import argparse
import subprocess
import sys

# Patterns are rsync filter rules without a leading slash: they match at any
# depth, so one list covers run dirs, queue dirs and the inbox.
RESULT_PATTERNS = [
    "run.json", "config.yaml", "events.out.tfevents.*",
    "checkpoints/latest.pt", "evals/**", "oracle/*.json",
    "queue.yaml", "queue_state.yaml", "queue.log", "inbox_source.yaml", "logs/*.log",
    "daemon.yaml", "daemon.log", "done/*.yaml", "failed/*.yaml",
    "calibration/*.json", "calibration/*.log",  # tune_envs.py / tune_lanes.py reports
    "BOX_ALERT.txt",  # written by the box's mdadm hook on RAID events (docs/remote-compute.md)
]
ALL_CHECKPOINTS_PATTERN = "checkpoints/*.pt"


def build_rsync_cmd(source, dest, *, only=(), all_checkpoints=False, dry_run=False,
                    verbose=False):
    """rsync argv for pulling results from `source` into `dest`."""
    # --safe-links: a symlink on the box that points outside the synced tree is
    # skipped rather than reproduced here, where later appends would follow it.
    cmd = ["rsync", "-az", "--safe-links", "--partial", "--prune-empty-dirs", "--stats"]
    if dry_run:
        cmd.append("--dry-run")
    if verbose or dry_run:
        cmd.append("--itemize-changes")
    # Top-level selection first: rsync takes the first matching rule, so
    # include the wanted run dirs, exclude every other top-level dir, then
    # fall through to the per-file rules below.
    for name in only:
        cmd.append(f"--include=/{name}/")
    if only:
        cmd.append("--exclude=/*/")
    # Calibration reports are files directly under runs/calibration/; the
    # tune_lanes.py work dirs beneath it hold derived configs and queue state
    # that would otherwise match the per-file rules.
    cmd.append("--exclude=/calibration/*/")
    # Calibration *runs* (tune_envs.py / tune_lanes.py) are deleted on the
    # remote when their sweep ends; a copy pulled mid-sweep would linger here
    # as a stalled run forever.
    cmd.append("--exclude=/calibrate__*/")
    cmd.append("--exclude=/calibrate-lanes__*/")
    cmd.append("--include=*/")
    patterns = list(RESULT_PATTERNS)
    if all_checkpoints:
        patterns.append(ALL_CHECKPOINTS_PATTERN)
    cmd += [f"--include={p}" for p in patterns]
    cmd.append("--exclude=*")
    cmd += [source.rstrip("/") + "/", dest.rstrip("/") + "/"]
    return cmd


def pull(args):
    cmd = build_rsync_cmd(args.source, args.dest, only=args.only,
                          all_checkpoints=args.all_checkpoints, dry_run=args.dry_run,
                          verbose=args.verbose)
    if args.verbose or args.dry_run:
        print(" ".join(cmd), flush=True)
    result = subprocess.run(cmd, text=True, capture_output=True)
    if result.returncode != 0:
        sys.stderr.write(result.stderr)
        print(f"rsync failed (exit {result.returncode})")
        return result.returncode
    lines = result.stdout.splitlines()
    items = [l for l in lines if l[:1] in ">c<." and len(l) > 11 and l[11:12] == " "]
    stats = [l for l in lines if l.startswith(("Number of regular files transferred",
                                               "Total transferred file size"))]
    if args.verbose or args.dry_run:
        for l in items:
            print("  " + l)
    label = "would transfer" if args.dry_run else "transferred"
    print(f"{label}: " + "; ".join(s.strip() for s in stats) + f"  -> {args.dest}/")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pull", help="rsync results from SOURCE into --dest")
    p.add_argument("source", help="rsync source: host:path/to/runs or a local directory")
    p.add_argument("--dest", default="runs", help="local runs directory (default: runs)")
    p.add_argument("--only", nargs="*", default=[], metavar="RUN",
                   help="run/queue directory names (globs ok) to pull; default all")
    p.add_argument("--all-checkpoints", action="store_true",
                   help="also pull periodic checkpoints/step_*.pt (default: latest.pt only)")
    p.add_argument("--dry-run", action="store_true", help="list what would transfer")
    p.add_argument("--verbose", "-v", action="store_true")
    p.set_defaults(func=pull)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
