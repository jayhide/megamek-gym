#!/usr/bin/env python3
"""Experiment tracking CLI over runs/<run>/run.json records.

Fast queries over the per-run records written by train_ppo.py — no
TensorBoard event files are read (use tb_summary.py for time-series
analysis; `compare --tb` delegates to it).

Usage:
    poetry run python experiments.py                        # list all runs
    poetry run python experiments.py list --exp cnn --status completed
    poetry run python experiments.py show <run>
    poetry run python experiments.py compare --last 5       # setup + results of latest 5
    poetry run python experiments.py md 'cnn-1v2*' --eval   # paste-ready markdown table
    poetry run python experiments.py note <run> "promising; rerun with lower LR"
    poetry run python experiments.py tag <run> +good --rm stale
    poetry run python experiments.py backfill --dry-run     # one-time: record pre-tracking runs
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import yaml

from megamek_gym import run_records
from megamek_gym.run_records import IMPORTANT_CONFIG_KEYS, config_diff

RUNS_ROOT = "runs"

COMMANDS = ("list", "show", "compare", "md", "note", "tag", "backfill")


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------

def fmt_steps(n):
    if n is None:
        return "—"
    if n >= 1_000_000:
        return f"{n / 1e6:.1f}M"
    if n >= 1_000:
        return f"{n / 1e3:.0f}k"
    return str(n)


def fmt_pct(v):
    return f"{v:.1f}%" if v is not None else "—"


def fmt_int(v):
    return f"{v:,}" if v is not None else "—"


def fmt_hms(seconds):
    if seconds is None:
        return "—"
    h, rem = divmod(int(seconds), 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def fmt_git(record):
    g = (record.get("git") or {}).get("megamek_gym")
    if not g or not g.get("commit"):
        return "—"
    return g["commit"][:7] + ("*" if g.get("dirty") else "")


def print_table(headers, rows):
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(str(cell)))
    print("  " + "  ".join(h.ljust(widths[i]) for i, h in enumerate(headers)))
    for row in rows:
        print("  " + "  ".join(str(c).ljust(widths[i]) for i, c in enumerate(row)))


# ---------------------------------------------------------------------------
# Record loading / resolution
# ---------------------------------------------------------------------------

def effective_status(record):
    if not record.get("status"):
        return "untracked"
    return run_records.infer_status(record)


def load_all_records(runs_root=RUNS_ROOT):
    """One record per run dir; untracked dirs (config.yaml, no run.json) get a stub."""
    records = []
    for d in run_records.iter_run_dirs(runs_root):
        record = run_records.load_record(d)
        if record is None:
            record = {"run_name": d.name, "status": None, "metrics": None,
                      "progress": {}, "tags": [], "notes": ""}
        record["run_dir"] = str(d)
        records.append(record)
    return records


def record_sort_key(record):
    return record.get("created_at") or record.get("run_name") or ""


def resolve_runs(patterns, runs_root=RUNS_ROOT):
    """Resolve run names/paths/globs/prefixes to run directories."""
    root = Path(runs_root)
    resolved = []
    for pattern in patterns:
        p = Path(pattern)
        if p.is_dir():
            resolved.append(p)
            continue
        if (root / pattern).is_dir():
            resolved.append(root / pattern)
            continue
        matches = sorted(d for d in root.glob(pattern) if d.is_dir())
        if matches:
            resolved.extend(matches)
            continue
        prefixed = [d for d in run_records.iter_run_dirs(root)
                    if d.name.startswith(pattern)]
        if prefixed:
            resolved.extend(prefixed)
            continue
        print(f"WARNING: no run matches '{pattern}'", file=sys.stderr)
    seen, out = set(), []
    for d in resolved:
        key = str(Path(d).resolve())
        if key not in seen:
            seen.add(key)
            out.append(Path(d))
    return out


def select_run_dirs(args, runs_root=RUNS_ROOT):
    """Run dirs from positional patterns or --last N (most recent by created_at)."""
    if getattr(args, "last", None):
        records = sorted(load_all_records(runs_root), key=record_sort_key, reverse=True)
        return [Path(r["run_dir"]) for r in records[:args.last]]
    if not args.runs:
        print("ERROR: provide run names/globs or --last N", file=sys.stderr)
        return []
    return resolve_runs(args.runs, runs_root)


def load_config_raw(run_dir):
    path = Path(run_dir) / "config.yaml"
    if not path.exists():
        return {}
    try:
        with open(path) as f:
            return yaml.safe_load(f) or {}
    except Exception as e:
        print(f"WARNING: failed to read {path}: {e}", file=sys.stderr)
        return {}


# ---------------------------------------------------------------------------
# list
# ---------------------------------------------------------------------------

def cmd_list(args):
    records = load_all_records(args.runs_root)

    if args.fix_status:
        for record in records:
            if record.get("status") == "running" and effective_status(record) == "crashed?":
                run_records.update_record(
                    record["run_dir"], status="crashed",
                    ended_at=record.get("updated_at"),
                    error="inferred: process not alive (experiments.py --fix-status)")
                record["status"] = "crashed"
                print(f"marked crashed: {record['run_name']}")

    def keep(record):
        if args.exp and args.exp not in (record.get("exp_name") or record["run_name"]):
            return False
        if args.status:
            status = effective_status(record)
            if not status.startswith(args.status):
                return False
        if args.since and (record.get("created_at") or "")[:10] < args.since:
            return False
        if args.tag and args.tag not in (record.get("tags") or []):
            return False
        return True

    records = [r for r in records if keep(r)]

    def sort_key(record):
        m = record.get("metrics") or {}
        p = record.get("progress") or {}
        return {
            "started": record_sort_key(record),
            "steps": p.get("global_step") or 0,
            "win_rate": m.get("win_rate") if m.get("win_rate") is not None else -1,
            "games": m.get("total_games") or 0,
        }[args.sort]

    records.sort(key=sort_key, reverse=True)
    if args.limit:
        records = records[:args.limit]

    if args.json:
        for record in records:
            record["effective_status"] = effective_status(record)
        print(json.dumps(records, indent=2))
        return 0

    if not records:
        print("No runs found.")
        return 0

    rows = []
    for record in records:
        m = record.get("metrics") or {}
        p = record.get("progress") or {}
        rows.append([
            record["run_name"],
            effective_status(record),
            fmt_steps(p.get("global_step")),
            fmt_int(m.get("total_games")),
            fmt_pct(m.get("win_rate")),
            fmt_pct(m.get("rolling_win_pct")),
            fmt_hms(m.get("elapsed_seconds")),
            fmt_git(record),
            ",".join(record.get("tags") or []),
        ])
    print_table(["RUN", "STATUS", "STEPS", "GAMES", "WIN%", "ROLL50", "DUR", "GIT", "TAGS"],
                rows)
    return 0


# ---------------------------------------------------------------------------
# show
# ---------------------------------------------------------------------------

def cmd_show(args):
    dirs = resolve_runs(args.runs, args.runs_root)
    if not dirs:
        return 1
    for run_dir in dirs:
        record = run_records.load_record(run_dir)
        print(f"=== {run_dir.name} ===")
        if record is None:
            print("  (no run.json — untracked run; run `experiments.py backfill`)\n")
            continue

        m = record.get("metrics") or {}
        p = record.get("progress") or {}
        print(f"  Status:   {effective_status(record)}"
              + (f" ({record['error'].splitlines()[-1]})" if record.get("error") else ""))
        print(f"  Created:  {record.get('created_at')}   Ended: {record.get('ended_at') or '—'}")
        print(f"  Steps:    {fmt_steps(p.get('global_step'))} / {fmt_steps(p.get('total_timesteps'))}"
              f"   Last checkpoint: {p.get('last_checkpoint') or '—'}")
        print(f"  Games:    {fmt_int(m.get('total_games'))} "
              f"(W:{m.get('total_wins', '—')} L:{m.get('total_losses', '—')} "
              f"D:{m.get('total_draws', '—')} C:{m.get('total_crashes', '—')} "
              f"E:{m.get('total_early_terms', '—')}) — {fmt_pct(m.get('win_rate'))} win rate, "
              f"rolling {fmt_pct(m.get('rolling_win_pct'))}")
        print(f"  Duration: {fmt_hms(m.get('elapsed_seconds'))}   SPS: {m.get('sps', '—')}")
        git = record.get("git") or {}
        for repo in ("megamek_gym", "megamek"):
            g = git.get(repo)
            if g:
                print(f"  Git {repo}: {g['commit'][:12]}{'*' if g.get('dirty') else ''} ({g.get('branch')})")
        if record.get("command"):
            print(f"  Command:  {' '.join(record['command'])}")
        if record.get("cli_overrides"):
            print(f"  CLI overrides: {record['cli_overrides']}")
        if record.get("queue"):
            q = record["queue"]
            print(f"  Queue:    {q.get('queue_dir')} (run '{q.get('name')}', index {q.get('index')})")
        if record.get("resume"):
            r = record["resume"]
            print(f"  Resumed:  from {r.get('from_checkpoint')} at step {r.get('at_global_step')}")
        if record.get("tags"):
            print(f"  Tags:     {', '.join(record['tags'])}")
        if record.get("notes"):
            print(f"  Notes:    {record['notes']}")

        sessions = record.get("sessions") or []
        if len(sessions) > 1:
            print(f"  Sessions:")
            for i, s in enumerate(sessions):
                print(f"    {i + 1}. {s.get('started_at')} → {s.get('ended_at') or '…'}"
                      f" (from step {s.get('start_step', 0)}, exit: {s.get('exit') or '—'})")

        config = load_config_raw(run_dir)
        if config:
            print("  Config (key fields):")
            for key in IMPORTANT_CONFIG_KEYS:
                if key in config:
                    print(f"    {key}: {config[key]}")

        evals = run_records.load_eval_records(run_dir)
        if evals:
            print("  Evals:")
            rows = []
            for e in evals:
                s = e.get("summary") or {}
                a = e.get("args") or {}
                rows.append([
                    e.get("created_at", "—"),
                    fmt_steps((e.get("checkpoint") or {}).get("global_step")),
                    s.get("episodes", "—"),
                    fmt_pct(s.get("win_rate")),
                    f"{s.get('avg_return', '—')}",
                    "det" if a.get("deterministic") else "sample",
                    a.get("label") or "",
                ])
            print_table(["WHEN", "CKPT", "EPS", "WIN%", "RETURN", "MODE", "LABEL"], rows)
        print()
    return 0


# ---------------------------------------------------------------------------
# compare
# ---------------------------------------------------------------------------

def cmd_compare(args):
    dirs = select_run_dirs(args, args.runs_root)
    if len(dirs) < 2:
        print("ERROR: compare needs at least 2 runs", file=sys.stderr)
        return 1

    configs = [load_config_raw(d) for d in dirs]
    records = []
    for d in dirs:
        record = run_records.load_record(d) or {"run_name": d.name, "status": None}
        record["run_dir"] = str(d)
        records.append(record)

    print(f"=== Comparing {len(dirs)} runs ===\n")

    # Shared setup: key config values identical across all runs
    print("--- Shared setup ---")
    shown = False
    for key in IMPORTANT_CONFIG_KEYS:
        vals = {str(c.get(key, "—")) for c in configs}
        if len(vals) == 1 and any(key in c for c in configs):
            print(f"  {key}: {configs[0].get(key)}")
            shown = True
    if not shown:
        print("  (none)")

    # Config differences
    diffs = config_diff(configs) if len(configs) >= 2 else []
    if diffs:
        print("\n--- Config differences ---")
        headers = ["KEY"] + [d.name for d in dirs]
        rows = [[k] + vals for k, vals in diffs]
        print_table(headers, rows)

    # Results
    print("\n--- Results ---")
    rows = []
    for record in records:
        m = record.get("metrics") or {}
        p = record.get("progress") or {}
        evals = run_records.load_eval_records(record["run_dir"])
        latest_eval = evals[-1]["summary"] if evals else {}
        rows.append([
            record["run_name"],
            effective_status(record),
            fmt_steps(p.get("global_step")),
            fmt_int(m.get("total_games")),
            fmt_pct(m.get("win_rate")),
            fmt_pct(m.get("rolling_win_pct")),
            fmt_hms(m.get("elapsed_seconds")),
            fmt_pct(latest_eval.get("win_rate")),
        ])
    print_table(["RUN", "STATUS", "STEPS", "GAMES", "WIN%", "ROLL50", "DUR", "EVAL WIN%"],
                rows)

    if args.tb:
        print("\n")
        import tb_summary
        tb_runs = [tb_summary.load_run(str(d)) for d in dirs]
        tb_summary.print_comparison(tb_runs)
    return 0


# ---------------------------------------------------------------------------
# md
# ---------------------------------------------------------------------------

def cmd_md(args):
    dirs = select_run_dirs(args, args.runs_root)
    if not dirs:
        return 1

    configs = [load_config_raw(d) for d in dirs]
    diffs = config_diff(configs) if len(configs) >= 2 else []

    headers = ["Run", "Seed", "Steps", "Games", "Win%", "Roll50", "Config delta", "Notes"]
    if args.eval:
        headers[6:6] = ["Eval Win%", "Eval Return"]

    lines = ["| " + " | ".join(headers) + " |",
             "|" + "|".join("---" for _ in headers) + "|"]
    for i, d in enumerate(dirs):
        record = run_records.load_record(d) or {}
        m = record.get("metrics") or {}
        p = record.get("progress") or {}
        delta = "; ".join(f"{k}={vals[i]}" for k, vals in diffs)
        # Short display name: drop the timestamp suffix
        parts = d.name.rsplit("__", 1)
        display = parts[0] if len(parts) == 2 else d.name
        row = [
            display,
            str(record.get("seed", "—")),
            fmt_steps(p.get("global_step")),
            fmt_int(m.get("total_games")),
            fmt_pct(m.get("win_rate")),
            fmt_pct(m.get("rolling_win_pct")),
            delta,
            record.get("notes") or "",
        ]
        if args.eval:
            evals = run_records.load_eval_records(d)
            s = evals[-1]["summary"] if evals else {}
            row[6:6] = [fmt_pct(s.get("win_rate")),
                        str(s.get("avg_return", "—"))]
        lines.append("| " + " | ".join(row) + " |")
    print("\n".join(lines))
    return 0


# ---------------------------------------------------------------------------
# note / tag
# ---------------------------------------------------------------------------

def cmd_note(args):
    dirs = resolve_runs([args.run], args.runs_root)
    if len(dirs) != 1:
        print(f"ERROR: '{args.run}' must match exactly one run (matched {len(dirs)})",
              file=sys.stderr)
        return 1
    if run_records.load_record(dirs[0]) is None:
        print(f"ERROR: {dirs[0].name} has no run.json (run backfill first)", file=sys.stderr)
        return 1
    run_records.update_record(dirs[0], notes=args.text)
    print(f"{dirs[0].name}: notes = {args.text!r}")
    return 0


def cmd_tag(args):
    dirs = resolve_runs([args.run], args.runs_root)
    if len(dirs) != 1:
        print(f"ERROR: '{args.run}' must match exactly one run (matched {len(dirs)})",
              file=sys.stderr)
        return 1
    record = run_records.load_record(dirs[0])
    if record is None:
        print(f"ERROR: {dirs[0].name} has no run.json (run backfill first)", file=sys.stderr)
        return 1
    tags = list(record.get("tags") or [])
    for spec in args.tags:
        name = spec.lstrip("+")
        if name and name not in tags:
            tags.append(name)
    for name in args.rm or []:
        tags = [t for t in tags if t != name]
    run_records.update_record(dirs[0], tags=tags)
    print(f"{dirs[0].name}: tags = {tags}")
    return 0


# ---------------------------------------------------------------------------
# backfill
# ---------------------------------------------------------------------------

def _mtime_iso(path):
    return datetime.fromtimestamp(Path(path).stat().st_mtime).astimezone().isoformat(
        timespec="seconds")


def backfill_record(run_dir):
    """Build a run.json record for a pre-tracking run dir. Never reads TB events."""
    import torch

    run_dir = Path(run_dir)
    name = run_dir.name
    exp_name, seed, created_at = None, None, None
    parts = name.rsplit("__", 2)
    if len(parts) == 3:
        exp_name = parts[0]
        try:
            seed = int(parts[1])
        except ValueError:
            pass
        try:
            created_at = datetime.strptime(parts[2], "%Y%m%d_%H%M%S").astimezone().isoformat(
                timespec="seconds")
        except ValueError:
            pass

    config = load_config_raw(run_dir)
    if exp_name is None:
        exp_name = config.get("exp_name")
    if created_at is None:
        config_path = run_dir / "config.yaml"
        created_at = _mtime_iso(config_path) if config_path.exists() else _mtime_iso(run_dir)
    total_timesteps = config.get("total_timesteps")

    record = {
        "schema_version": run_records.SCHEMA_VERSION,
        "run_name": name,
        "exp_name": exp_name,
        "seed": seed if seed is not None else config.get("seed"),
        "created_at": created_at,
        "updated_at": run_records.now_iso(),
        "ended_at": None,
        "status": None,
        "error": None,
        "hostname": None,
        "pid": None,
        "command": None,
        "cli_overrides": {},
        "config_path": "config.yaml" if (run_dir / "config.yaml").exists() else None,
        "git": None,
        "queue": None,
        "resume": None,
        "sessions": [],
        "progress": {
            "global_step": None,
            "update": None,
            "total_timesteps": total_timesteps,
            "last_checkpoint": None,
            "last_checkpoint_at": None,
        },
        "metrics": None,
        "notes": "",
        "tags": [],
        "backfilled": True,
    }

    latest = run_dir / "checkpoints" / "latest.pt"
    if latest.exists():
        try:
            ckpt = torch.load(latest, map_location="cpu", weights_only=False)
        except Exception as e:
            print(f"WARNING: failed to load {latest}: {e}", file=sys.stderr)
            ckpt = None
        if ckpt:
            global_step = ckpt.get("global_step")
            record["progress"].update({
                "global_step": global_step,
                "update": ckpt.get("update"),
                "last_checkpoint": "checkpoints/latest.pt",
                "last_checkpoint_at": _mtime_iso(latest),
            })
            record["metrics"] = run_records.metrics_from_checkpoint(ckpt)
            record["ended_at"] = _mtime_iso(latest)
            completed = bool(total_timesteps and global_step
                             and global_step >= total_timesteps)
            if not completed:
                # Checkpoints only happen every save_interval updates, so a run
                # that trained to the end still has its last checkpoint at the
                # final checkpointable update, not at total_timesteps exactly.
                num_envs = config.get("num_envs")
                num_steps = config.get("num_steps")
                save_interval = config.get("save_interval")
                update = ckpt.get("update")
                if total_timesteps and num_envs and num_steps and save_interval and update:
                    num_updates = total_timesteps // (num_envs * num_steps)
                    final_ckpt_update = (num_updates // save_interval) * save_interval
                    completed = final_ckpt_update > 0 and update >= final_ckpt_update
            # Interrupted before finishing; crash vs Ctrl+C is indistinguishable here
            record["status"] = "completed" if completed else "aborted"
        else:
            record["status"] = "crashed"
    else:
        # Dead stub: launch that never reached a checkpoint
        record["status"] = "crashed"
        newest = max((f.stat().st_mtime for f in run_dir.rglob("*") if f.is_file()),
                     default=None)
        record["ended_at"] = (datetime.fromtimestamp(newest).astimezone().isoformat(
            timespec="seconds") if newest else created_at)
    return record


def cmd_backfill(args):
    root = Path(args.runs_root)
    written, skipped = 0, 0
    for run_dir in run_records.iter_run_dirs(root):
        if (run_dir / run_records.RECORD_NAME).exists() and not args.force:
            skipped += 1
            continue
        record = backfill_record(run_dir)
        m = record.get("metrics") or {}
        desc = (f"{record['status']:<10} steps={fmt_steps(record['progress'].get('global_step'))}"
                f" games={fmt_int(m.get('total_games'))} win={fmt_pct(m.get('win_rate'))}")
        if args.dry_run:
            print(f"would write {run_dir.name}: {desc}")
        else:
            run_records.atomic_write_json(run_dir / run_records.RECORD_NAME, record)
            print(f"wrote {run_dir.name}: {desc}")
        written += 1

    # Patch queue membership + duration + failure status from queue_state.yaml
    for state_path in sorted(root.glob("queue__*/queue_state.yaml")):
        try:
            with open(state_path) as f:
                state = yaml.safe_load(f) or {}
        except Exception as e:
            print(f"WARNING: failed to read {state_path}: {e}", file=sys.stderr)
            continue
        for entry in state.get("completed") or []:
            entry_dir = entry.get("run_dir")
            if not entry_dir:
                continue
            run_dir = Path(entry_dir)
            record = run_records.load_record(run_dir)
            if record is None or (not record.get("backfilled") and not args.force):
                continue
            queue_info = {"queue_dir": str(state_path.parent),
                          "name": entry.get("name"), "index": entry.get("index")}
            updates = {"queue": queue_info}
            if entry.get("duration_seconds") is not None:
                updates["metrics"] = {"elapsed_seconds": entry["duration_seconds"]}
            if entry.get("status") == "failed" and record.get("status") != "completed":
                updates["status"] = "crashed"
            if args.dry_run:
                print(f"would patch {run_dir.name}: queue={queue_info['name']}")
            else:
                metrics = updates.pop("metrics", None)
                run_records.update_record(run_dir, metrics=metrics, **updates)
                print(f"patched {run_dir.name}: queue={queue_info['name']}")

    action = "Would write" if args.dry_run else "Wrote"
    print(f"\n{action} {written} record(s), skipped {skipped} existing "
          f"(use --force to rewrite).")
    return 0


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def build_parser():
    parser = argparse.ArgumentParser(
        description="Experiment tracking over runs/<run>/run.json records")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--runs-root", default=RUNS_ROOT, help=argparse.SUPPRESS)
    sub = parser.add_subparsers(dest="command")

    p = sub.add_parser("list", parents=[common], help="List runs (default command)")
    p.add_argument("--exp", help="Filter by exp_name substring")
    p.add_argument("--status", choices=["running", "completed", "aborted", "crashed",
                                        "untracked"],
                   help="Filter by effective status ('crashed' includes inferred 'crashed?')")
    p.add_argument("--since", help="Only runs created on/after this date (YYYY-MM-DD)")
    p.add_argument("--tag", help="Filter by tag")
    p.add_argument("--sort", choices=["started", "steps", "win_rate", "games"],
                   default="started")
    p.add_argument("--limit", type=int, help="Show at most N runs")
    p.add_argument("--json", action="store_true", help="Output records as JSON")
    p.add_argument("--fix-status", action="store_true",
                   help="Persist 'crashed' for running records whose process is dead")
    p.set_defaults(func=cmd_list)

    p = sub.add_parser("show", parents=[common], help="Show full record(s) for run(s)")
    p.add_argument("runs", nargs="+", help="Run names, paths, globs, or prefixes")
    p.set_defaults(func=cmd_show)

    p = sub.add_parser("compare", parents=[common],
                       help="Compare setup and results across runs")
    p.add_argument("runs", nargs="*", help="Run names, paths, globs, or prefixes")
    p.add_argument("--last", type=int, metavar="N", help="Compare the N most recent runs")
    p.add_argument("--tb", action="store_true",
                   help="Also run tb_summary's TensorBoard comparison (slow)")
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("md", parents=[common],
                       help="Paste-ready markdown table for the experiment log")
    p.add_argument("runs", nargs="*", help="Run names, paths, globs, or prefixes")
    p.add_argument("--last", type=int, metavar="N", help="Use the N most recent runs")
    p.add_argument("--eval", action="store_true", help="Include latest eval columns")
    p.set_defaults(func=cmd_md)

    p = sub.add_parser("note", parents=[common], help="Set the notes field on a run")
    p.add_argument("run", help="Run name, path, or unique prefix")
    p.add_argument("text", help="Note text (replaces existing notes)")
    p.set_defaults(func=cmd_note)

    p = sub.add_parser("tag", parents=[common],
                       help="Add/remove tags on a run")
    p.add_argument("run", help="Run name, path, or unique prefix")
    p.add_argument("tags", nargs="*", help="Tags to add ('good' or '+good')")
    p.add_argument("--rm", action="append", metavar="TAG", help="Tag to remove (repeatable)")
    p.set_defaults(func=cmd_tag)

    p = sub.add_parser("backfill", parents=[common],
                       help="Write records for pre-tracking run dirs")
    p.add_argument("--dry-run", action="store_true", help="Print without writing")
    p.add_argument("--force", action="store_true", help="Rewrite existing records")
    p.set_defaults(func=cmd_backfill)

    return parser


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    # Default to `list` when invoked with no subcommand (bare or flags-only)
    if not argv:
        argv = ["list"]
    elif argv[0] not in COMMANDS and argv[0] not in ("-h", "--help"):
        argv.insert(0, "list")
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
