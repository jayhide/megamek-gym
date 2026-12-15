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
    poetry run python experiments.py status                 # what is running now: pct / ETA / stalls
    poetry run python experiments.py stop <run|queue_dir>   # graceful abort (SIGINT); --force kills
    poetry run python experiments.py wait [targets...]      # block until the runs/queues finish
"""

import argparse
import json
import os
import socket
import signal
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import yaml

from megamek_gym import run_records
from megamek_gym.run_records import IMPORTANT_CONFIG_KEYS, config_diff

RUNS_ROOT = "runs"

COMMANDS = ("list", "show", "compare", "md", "note", "tag", "backfill",
            "status", "stop", "wait")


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
        pf = record.get("pathfind")
        if pf:
            print(f"  Pathfind: {pf.get('form')} ({pf.get('reason')})")
        ss = record.get("scalar_summary")
        if isinstance(ss, dict) and ss.get("scalars"):
            print(f"  Scalars (mean of the last {ss.get('window')} updates, last value):")
            for tag, v in ss["scalars"].items():
                n = v.get("n")
                short = f" (n={n})" if n is not None and n < ss.get("window", 0) else ""
                print(f"    {tag}: {v.get('mean'):.4f}  last {v.get('last'):.4f}"
                      f" @ update {v.get('last_update', '—')}{short}")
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
            if isinstance(q.get("after"), dict):
                a = q["after"]
                print(f"  After:    {a.get('name')}: {a.get('checkpoint_field')} = "
                      f"{a.get('parent_checkpoint')} (sha256 {a.get('parent_checkpoint_sha256')}"
                      + (f", copied from {a['parent_checkpoint_source']}"
                         if a.get("parent_checkpoint_source") else "") + ")")
        if record.get("resume"):
            r = record["resume"]
            print(f"  Resumed:  from {r.get('from_checkpoint')} at step {r.get('at_global_step')}")
        if record.get("tags"):
            print(f"  Tags:     {', '.join(record['tags'])}")
        if record.get("notes"):
            print(f"  Notes:    {record['notes']}")

        sessions = record.get("sessions") or []
        if len(sessions) > 1:
            print("  Sessions:")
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
                    ("det" if a.get("deterministic") else "sample")
                    + SEEDING_LABEL.get(run_records.eval_seeding(e), "/" + run_records.eval_seeding(e)),
                    run_records.altered_eval_label(e) + (a.get("label") or ""),
                ])
            print_table(["WHEN", "CKPT", "EPS", "WIN%", "RETURN", "MODE", "LABEL"], rows)
        print()
    return 0


# ---------------------------------------------------------------------------
# compare
# ---------------------------------------------------------------------------

# ``show``'s MODE suffix per seeding scheme (run_records.eval_seeding, T-198)
SEEDING_LABEL = {run_records.EVAL_SEEDING_EPISODE_STREAMS: "/ep", "stream": "/stream",
                 run_records.EVAL_SEEDING_COUPLED: "/ep-coupled"}


def seeding_note(schemes: list[str]) -> str | None:
    """A warning line when the eval records compared were played under different
    episode-seeding schemes (``run_records.eval_seeding``, T-198): not the same
    games, so a paired reading does not apply."""
    if len(set(schemes)) > 1:
        return ("NOTE: the eval records compared mix seeding schemes (" + ", ".join(sorted(set(schemes)))
                + "): eval.py --seeding; not the same games")
    return None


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
    latest_seedings = []
    for record in records:
        m = record.get("metrics") or {}
        p = record.get("progress") or {}
        evals = [e for e in run_records.load_eval_records(record["run_dir"])
                 if not run_records.is_altered_eval(e)]
        latest_eval = evals[-1]["summary"] if evals else {}
        if evals:
            latest_seedings.append(run_records.eval_seeding(evals[-1]))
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
    note = seeding_note(latest_seedings)
    if note:
        print(note)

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

    md_seedings = []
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
            evals = [e for e in run_records.load_eval_records(d)
                     if not run_records.is_altered_eval(e)]
            s = evals[-1]["summary"] if evals else {}
            if evals:
                md_seedings.append(run_records.eval_seeding(evals[-1]))
            row[6:6] = [fmt_pct(s.get("win_rate")),
                        str(s.get("avg_return", "—"))]
        lines.append("| " + " | ".join(row) + " |")
    print("\n".join(lines))
    note = seeding_note(md_seedings) if args.eval else None
    if note:
        print("\n" + note)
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
    from megamek_gym.checkpoints import load_checkpoint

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
            ckpt = load_checkpoint(latest)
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
# status
# ---------------------------------------------------------------------------

def fmt_age(seconds):
    if seconds is None:
        return "—"
    if seconds < 90:
        return f"{int(seconds)}s ago"
    if seconds < 5400:
        return f"{int(seconds // 60)}m ago"
    return f"{seconds / 3600:.1f}h ago"


def machine_summary():
    """Load, RAM headroom and thread count — the lane-budget inputs."""
    try:
        import psutil
        vm = psutil.virtual_memory()
        load1 = os.getloadavg()[0]
        return {
            "threads": os.cpu_count() or 0,
            "load1": round(load1, 1),
            "ram_total_gb": round(vm.total / 2**30, 1),
            "ram_available_gb": round(vm.available / 2**30, 1),
        }
    except Exception:
        return None


def running_records(runs_root=RUNS_ROOT):
    return sorted((r for r in load_all_records(runs_root)
                   if effective_status(r) == "running"),
                  key=record_sort_key)


def recent_records(runs_root=RUNS_ROOT, hours=6.0):
    """Runs that ended within the last `hours` (final statuses only)."""
    cutoff = datetime.now().astimezone() - timedelta(hours=hours)
    out = []
    for r in load_all_records(runs_root):
        if effective_status(r) in (None, "running", "untracked"):
            continue
        ended = r.get("ended_at") or r.get("updated_at")
        if not ended:
            continue
        try:
            if datetime.fromisoformat(ended) >= cutoff:
                out.append(r)
        except ValueError:
            continue
    return sorted(out, key=lambda r: r.get("ended_at") or "", reverse=True)


def run_status_row(record):
    p = record.get("progress") or {}
    m = record.get("metrics") or {}
    q = record.get("queue") or {}
    stalled = run_records.is_stalled(record)
    update = p.get("update")
    num_updates = p.get("num_updates")
    upd = f"{update}/{num_updates}" if update and num_updates else (f"{update}" if update else "—")
    return {
        "run": record["run_name"],
        "update": upd,
        "pct": fmt_pct(p.get("pct")),
        "eta": fmt_hms(p.get("eta_seconds")),
        "sps": m.get("sps") or p.get("sps") or "—",
        # movement search form (compiled pathfinder / Python body), None if unrecorded
        "pathfind": (record.get("pathfind") or {}).get("form"),
        "games": fmt_int(m.get("total_games")),
        "roll50": fmt_pct(m.get("rolling_win_pct")),
        "heartbeat": fmt_age(run_records.heartbeat_age_seconds(record))
                     + (" STALLED?" if stalled else ""),
        "log": q.get("log_file") or "—",
        "stalled": stalled,
    }


def status_snapshot(runs_root=RUNS_ROOT, recent_hours=6.0, inbox=None):
    inbox = inbox or run_records.DEFAULT_INBOX
    return {
        "machine": machine_summary(),
        "daemon": run_records.load_daemon_state(inbox),
        "queues": run_records.iter_live_queues(runs_root),
        "remote_queues": run_records.iter_remote_queues(runs_root),
        "running": running_records(runs_root),
        "recent": recent_records(runs_root, recent_hours),
        "box_alert": box_alert(runs_root),
    }


def daemon_state_age_minutes(inbox):
    """Minutes since <inbox>/daemon.yaml was written (rsync keeps mtimes), or None."""
    return state_file_age_minutes(inbox, run_records.DAEMON_STATE_NAME)


def state_file_age_minutes(directory, name=run_records.QUEUE_STATE_NAME):
    """Minutes since <directory>/<name> was written (rsync keeps mtimes), or None."""
    try:
        return (time.time() - (Path(directory) / name).stat().st_mtime) / 60.0
    except OSError:
        return None


def box_alert(runs_root=RUNS_ROOT):
    """Lines of runs/BOX_ALERT.txt, written by the remote box's mdadm hook on
    RAID events and pulled home by sync_runs.py (docs/remote-compute.md), or
    None when there is no alert."""
    path = Path(runs_root) / "BOX_ALERT.txt"
    try:
        lines = [ln for ln in path.read_text().splitlines() if ln.strip()]
    except OSError:
        return None
    return lines or None


def cmd_status(args):
    snap = status_snapshot(args.runs_root, args.recent, args.inbox)
    if args.json:
        out = {
            "machine": snap["machine"],
            "daemon": snap["daemon"],
            "queues": snap["queues"],
            "remote_queues": snap["remote_queues"],
            "running": [{**run_status_row(r), "run_dir": r["run_dir"],
                         "progress": r.get("progress"), "metrics": r.get("metrics")}
                        for r in snap["running"]],
            "recent": [{"run": r["run_name"], "status": effective_status(r),
                        "ended_at": r.get("ended_at"), "metrics": r.get("metrics")}
                       for r in snap["recent"]],
            "box_alert": snap["box_alert"],
        }
        print(json.dumps(out, indent=2, default=str))
        return 0

    if snap["box_alert"]:
        print(f"!!! BOX ALERT ({len(snap['box_alert'])} RAID event(s) in runs/BOX_ALERT.txt; "
              "check the box, then delete the file):")
        for ln in snap["box_alert"][-5:]:
            print(f"    {ln}")

    mach = snap["machine"]
    if mach:
        print(f"Machine: {mach['threads']} threads, load {mach['load1']}, "
              f"RAM {mach['ram_available_gb']}/{mach['ram_total_gb']} GB available")

    daemon = snap["daemon"]
    if daemon:
        cur = daemon.get("current") or {}
        remote = daemon.get("hostname") not in (None, socket.gethostname())
        if remote:
            # Synced from another machine: pids mean nothing here, so report
            # the recorded status and how old the synced state file is.
            age = daemon_state_age_minutes(args.inbox or run_records.DEFAULT_INBOX)
            state = (f"remote ({daemon.get('hostname')}), status {daemon.get('status', '?')}, "
                     f"state synced {age:.0f} min ago" if age is not None else
                     f"remote ({daemon.get('hostname')}), status {daemon.get('status', '?')}")
        else:
            alive = run_records.queue_is_live(daemon)
            state = ("live" if alive else f"not running ({daemon.get('status', 'dead')})")
        print(f"Inbox daemon: {daemon['inbox']} — {state}, pid {daemon.get('pid')}, "
              f"{daemon.get('parallel')} lane(s); "
              f"{len(daemon['pending'])} pending"
              + (f", current {cur.get('queue_dir')} ({cur.get('file')})" if cur else ""))
        for name in daemon["pending"]:
            print(f"    pending: {name}")

    queues = snap["queues"] + snap["remote_queues"]
    if queues:
        print(f"Live queues ({len(queues)}):")
        for q in queues:
            remote = q in snap["remote_queues"]
            if remote:
                age = state_file_age_minutes(q["queue_dir"])
                where = (f"remote ({q.get('hostname')}), state synced "
                         + (f"{age:.0f} min ago" if age is not None else "?"))
            else:
                where = f"pid {q.get('pid')}"
            completed = q.get("completed") or []
            total = None
            try:
                with open(q["queue_file"]) as f:
                    total = len((yaml.safe_load(f) or {}).get("runs") or [])
            except Exception:
                pass
            ok = sum(1 for e in completed if e.get("status") == "success")
            failed = sum(1 for e in completed if e.get("status") != "success")
            lanes = q.get("lanes") or []
            print(f"  {q['queue_dir']}: {ok}/{total if total is not None else '?'} done"
                  + (f", {failed} failed" if failed else "")
                  + f", {len(lanes)} lane(s) running, {where}, "
                  f"{q.get('parallel')} parallel"
                  + (f", log {q['queue_dir']}/queue.log"
                     if Path(q["queue_dir"], "queue.log").exists() else ""))
            for lane in lanes:
                kind = f" [{lane['kind']}]" if lane.get("kind") else ""
                print(f"    lane {lane.get('index')}: {lane.get('name')}{kind} (pid {lane.get('pid')}"
                      + (f", log {lane['log_file']}" if lane.get("log_file") else "") + ")")

    running = snap["running"]
    if running:
        print(f"Running ({len(running)}):")
        rows = [run_status_row(r) for r in running]
        print_table(["RUN", "UPDATE", "PCT", "ETA", "SPS", "GAMES", "ROLL50", "HEARTBEAT", "LOG"],
                    [[r["run"], r["update"], r["pct"], r["eta"],
                      f"{r['sps']} (py)" if r["pathfind"] == "python" else r["sps"], r["games"],
                      r["roll50"], r["heartbeat"], r["log"]] for r in rows])
    elif not queues:
        print("Nothing running.")

    recent = snap["recent"]
    if recent:
        print(f"Finished in the last {args.recent:g}h ({len(recent)}):")
        rows = []
        for r in recent:
            m = r.get("metrics") or {}
            rows.append([r["run_name"], effective_status(r), fmt_pct(m.get("win_rate")),
                         fmt_pct(m.get("rolling_win_pct")), fmt_hms(m.get("elapsed_seconds")),
                         (r.get("ended_at") or "—")[:19]])
        print_table(["RUN", "STATUS", "WIN%", "ROLL50", "DUR", "ENDED"], rows)
    return 0


# ---------------------------------------------------------------------------
# stop
# ---------------------------------------------------------------------------

def _send(pid, sig, label):
    try:
        os.kill(pid, sig)
        print(f"sent {sig.name} to {label} (pid {pid})")
        return True
    except ProcessLookupError:
        print(f"{label}: pid {pid} is not running")
        return False
    except PermissionError:
        print(f"{label}: no permission to signal pid {pid}", file=sys.stderr)
        return False


def resolve_stop_target(target, runs_root=RUNS_ROOT, inbox=None):
    """('daemon', state) | ('queue', state) | ('run', record) | (None, None)."""
    inbox = inbox or run_records.DEFAULT_INBOX
    if target in ("inbox", "daemon"):
        return ("daemon", run_records.load_daemon_state(inbox))
    p = Path(target)
    if p.is_dir() and (p / run_records.DAEMON_STATE_NAME).exists():
        return ("daemon", run_records.load_daemon_state(p))
    for cand in (p, Path(runs_root) / target):
        if cand.is_dir() and cand.name.startswith("queue__"):
            return ("queue", run_records.load_queue_state(cand))
    dirs = resolve_runs([target], runs_root)
    if len(dirs) == 1:
        return ("run", run_records.load_record(dirs[0]))
    if len(dirs) > 1:
        print(f"ERROR: '{target}' matches {len(dirs)} runs; be specific", file=sys.stderr)
    return (None, None)


def cmd_stop(args):
    kind, obj = resolve_stop_target(args.target, args.runs_root, args.inbox)
    if kind is None or obj is None:
        print(f"ERROR: nothing found for '{args.target}'", file=sys.stderr)
        return 1

    if kind == "run":
        if effective_status(obj) != "running":
            print(f"{obj['run_name']} is not running ({effective_status(obj)})")
            return 1
        sig = signal.SIGKILL if args.force else signal.SIGINT
        ok = _send(obj["pid"], sig, obj["run_name"])
        if ok and not args.force:
            print("  train_ppo.py will close its envs and finalize run.json as 'aborted'; "
                  "a queue owning this lane records it as failed and continues.")
        return 0 if ok else 1

    label = "inbox daemon" if kind == "daemon" else f"queue {obj.get('queue_dir')}"
    if not run_records.queue_is_live(obj):
        print(f"{label} is not running")
        return 1
    pid = obj["pid"]
    # The runner's escalation: 1 SIGINT = drain, 2 = abort lanes gracefully,
    # 3 = force-kill lanes. --drain stops at one; default sends two; --force three.
    n = 1 if args.drain else (3 if args.force else 2)
    for i in range(n):
        if not _send(pid, signal.SIGINT, label):
            return 1
        if i < n - 1:
            time.sleep(0.5)
    if args.drain:
        print("  draining: in-flight runs finish, nothing new launches"
              + ("; the daemon exits after the current queue" if kind == "daemon" else ""))
    elif args.force:
        print("  in-flight runs force-killed; their run.json stays 'running' until "
              "`experiments.py list --fix-status`")
    else:
        print("  in-flight runs get SIGINT and finalize as 'aborted'; "
              "`train_queue.py --resume <queue_state.yaml>` continues them from latest.pt")
    return 0


# ---------------------------------------------------------------------------
# wait
# ---------------------------------------------------------------------------

def _wait_targets_pending(targets, runs_root, inbox):
    """Names of the given targets that are still running."""
    pending = []
    for target in targets:
        kind, obj = resolve_stop_target(target, runs_root, inbox)
        if obj is None:
            continue
        if kind == "run":
            if effective_status(obj) == "running":
                pending.append(obj["run_name"])
        elif run_records.queue_is_live(obj):
            # a live daemon with nothing to do is idle, not busy
            if kind == "daemon" and not obj.get("current") and not obj.get("pending"):
                continue
            pending.append(target)
    return pending


def cmd_wait(args):
    """Block until the targets (or everything) finish. Exit 0 if every awaited
    run ended 'completed' (queues: all entries success), 1 otherwise, 2 on
    timeout. Meant for background shells: notify-on-finish without polling."""
    deadline = time.monotonic() + args.timeout if args.timeout else None
    started = time.monotonic()
    last_report = 0.0
    while True:
        if args.targets:
            pending = _wait_targets_pending(args.targets, args.runs_root, args.inbox)
        else:
            pending = [r["run_name"] for r in running_records(args.runs_root)]
            pending += [q["queue_dir"] for q in run_records.iter_live_queues(args.runs_root)]
        if not pending:
            break
        if deadline is not None and time.monotonic() >= deadline:
            print(f"timeout after {fmt_hms(time.monotonic() - started)}; still running: "
                  + ", ".join(pending))
            return 2
        if args.report and time.monotonic() - last_report >= args.report:
            rows = [run_status_row(r) for r in running_records(args.runs_root)]
            for r in rows:
                print(f"  [{datetime.now().strftime('%H:%M:%S')}] {r['run']}: "
                      f"{r['update']} {r['pct']} ETA {r['eta']} roll50 {r['roll50']}"
                      + (" STALLED?" if r["stalled"] else ""), flush=True)
            last_report = time.monotonic()
        time.sleep(args.poll)

    print(f"done after {fmt_hms(time.monotonic() - started)}")
    rc = 0
    if args.targets:
        for target in args.targets:
            kind, obj = resolve_stop_target(target, args.runs_root, args.inbox)
            if obj is None:
                continue
            if kind == "run":
                st = effective_status(obj)
                m = obj.get("metrics") or {}
                print(f"  {obj['run_name']}: {st}, win {fmt_pct(m.get('win_rate'))}, "
                      f"roll50 {fmt_pct(m.get('rolling_win_pct'))}")
                rc |= int(st != "completed")
            elif kind == "daemon":
                processed = obj.get("processed") or []
                ok = sum(1 for e in processed if e.get("status") == "success")
                print(f"  {target}: inbox idle, {ok}/{len(processed)} job(s) succeeded")
                rc |= int(ok != len(processed))
            else:
                completed = obj.get("completed") or []
                ok = sum(1 for e in completed if e.get("status") == "success")
                print(f"  {target}: {ok}/{len(completed)} succeeded")
                rc |= int(ok != len(completed) or not completed)
    else:
        for r in recent_records(args.runs_root, hours=max(1.0, (time.monotonic() - started) / 3600 + 0.1)):
            st = effective_status(r)
            m = r.get("metrics") or {}
            print(f"  {r['run_name']}: {st}, win {fmt_pct(m.get('win_rate'))}, "
                  f"roll50 {fmt_pct(m.get('rolling_win_pct'))}")
            rc |= int(st != "completed")
    return rc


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

    p = sub.add_parser("status", parents=[common],
                       help="What is running now: queues, lanes, pct/ETA, stalls")
    p.add_argument("--recent", type=float, default=6.0, metavar="HOURS",
                   help="Also list runs that finished within the last HOURS (default 6)")
    p.add_argument("--inbox", default=None, help=argparse.SUPPRESS)
    p.add_argument("--json", action="store_true", help="Machine-readable snapshot")
    p.set_defaults(func=cmd_status)

    p = sub.add_parser("stop", parents=[common],
                       help="Stop a run (SIGINT -> 'aborted'), a queue dir, or the inbox daemon")
    p.add_argument("target", help="Run name/prefix, runs/queue__* dir, or 'inbox'")
    p.add_argument("--drain", action="store_true",
                   help="Queue/daemon only: let in-flight runs finish, launch nothing new")
    p.add_argument("--force", action="store_true", help="SIGKILL instead of graceful abort")
    p.add_argument("--inbox", default=None, help=argparse.SUPPRESS)
    p.set_defaults(func=cmd_stop)

    p = sub.add_parser("wait", parents=[common],
                       help="Block until runs/queues finish (exit 0 ok, 1 failed, 2 timeout)")
    p.add_argument("targets", nargs="*",
                   help="Runs, queue dirs, or 'inbox'; none = everything currently running")
    p.add_argument("--timeout", type=float, default=None, metavar="SECONDS")
    p.add_argument("--poll", type=float, default=30.0, metavar="SECONDS")
    p.add_argument("--report", type=float, default=0.0, metavar="SECONDS",
                   help="Print a progress line per running run every SECONDS (0 = silent)")
    p.add_argument("--inbox", default=None, help=argparse.SUPPRESS)
    p.set_defaults(func=cmd_wait)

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
