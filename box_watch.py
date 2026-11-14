#!/usr/bin/env python
"""Event watcher over the synced runs/ tree: prints one line per change, nothing
while nothing changes, so it can drive the Monitor tool or a background shell
instead of a fixed monitoring tick.

    poetry run python box_watch.py                  # stream events until interrupted
    poetry run python box_watch.py --until-event    # exit (0) after the first poll that has events
    poetry run python box_watch.py --until-idle     # exit when the inbox is empty and the lanes are
                                                    # idle: 0 if everything succeeded since the
                                                    # watch began, 1 otherwise
    poetry run python box_watch.py --fresh          # ignore the saved baseline (events since now)

Nothing here talks to the box. `sync_runs.py pull` (the workstation's
`megamek-sync.timer`, every 5 minutes) brings the records home and the watcher
polls the local copy, so it needs no ssh session, works unchanged for queues on
this machine, and is tested against a temporary directory. The same tree that
`experiments.py status` and `box_status.py` read is the event source:

- `runs/*/run.json`: a status transition (running -> completed / crashed /
  aborted) is a `finished:` / `crashed:` / `aborted:` line with wall time, SPS
  and win rate; a running record whose heartbeat is older than
  `run_records.is_stalled` allows is a `stalled:` line, emitted once, with a
  `recovered:` line when the heartbeat returns.
- `runs/*/evals/eval_*.json`, `runs/*/oracle/*.json`: a new record is an
  `eval:` / `oracle:` line (a chained eval or oracle entry finished).
- `runs/queue__*/queue_state.yaml`: a new lane is a `lane:` line (a run, eval or
  oracle launched); a completed entry that is not a successful training run
  (evals, oracles, failures, dependents skipped because their parent failed) is
  a `queue:` line. Successful training runs are reported from their run.json.
- `runs/queue_inbox/`: a file appearing under `active/`, `done/` or `failed/` is
  an `inbox:` line, the queue-level started / succeeded / failed event.
- `runs/BOX_ALERT.txt` (the box's mdadm hook): an `ALERT:` line.
- `runs/.sync_last.json` (written by sync_runs.py): when the last pull is older
  than --sync-max-age a `sync:` line says so, once, because a stale copy makes
  every lane look stalled; `--until-idle` never exits while the copy is stale.

Silence must not be mistaken for health, so every --heartbeat minutes an `ok`
line summarises lanes, pending files, next finish and the age of the last pull;
a Monitor filter can drop it, and its absence means the watcher itself died.

The baseline survives restarts: the last snapshot is kept in
runs/.box_watch_state.json and the first poll diffs against it, so a watch
re-armed after `--until-event` or a Monitor expiry reports what happened in
between instead of losing it. --fresh starts from the current tree instead.

Exit status: 0 (idle reached with no failures, or first event seen), 1 (idle
reached after a failure), 130 on interrupt.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path

from megamek_gym import run_records

STATE_NAME = ".box_watch_state.json"
SYNC_MARKER = ".sync_last.json"
ALERT_NAME = "BOX_ALERT.txt"
FINAL_STATUSES = ("completed", "crashed", "aborted")


# Everything under runs/ was written on the box, so every string that reaches
# an event line (names, filenames, error text, the alert) is remote data: it is
# reduced to one bounded line with no control, escape or bidi characters, so a
# record cannot forge a second event line or steer the terminal / the reader.
_UNSAFE = re.compile("[\x00-\x1f\x7f-\x9f\u200b-\u200f\u2028-\u202e\u2066-\u2069]")


def clean(value, limit=80):
    """One printable line of at most `limit` characters from any value."""
    if value is None:
        return ""
    if not isinstance(value, str):
        try:
            value = json.dumps(value, default=str)
        except (TypeError, ValueError):
            value = str(value)
    value = _UNSAFE.sub("?", value).strip()
    return value[:limit]


def _text(value):
    """First line of an error field (str, list or dict), cleaned and bounded."""
    if value is None:
        return ""
    if isinstance(value, str):
        value = value.strip().splitlines()[0] if value.strip() else ""
    return clean(value, 160)


def _num(value):
    """A finite number from a remote-written field, or None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return value if value == value and abs(value) != float("inf") else None



def fmt_dur(seconds):
    seconds = _num(seconds)
    if seconds is None:
        return "?"
    h, rem = divmod(int(seconds), 3600)
    return f"{h}h{rem // 60:02d}"


def fmt_age(seconds):
    seconds = _num(seconds)
    if seconds is None:
        return "?"
    seconds = int(seconds)
    if seconds < 3600:
        return f"{seconds // 60}m"
    return fmt_dur(seconds)


# ---------------------------------------------------------------------------
# Snapshot: the subset of the tree the diff needs, as plain JSON-able dicts
# ---------------------------------------------------------------------------

def _run_entry(run_dir, record, now):
    p = record.get("progress") if isinstance(record.get("progress"), dict) else {}
    m = record.get("metrics") if isinstance(record.get("metrics"), dict) else {}
    q = record.get("queue") if isinstance(record.get("queue"), dict) else {}
    status = record.get("status") if isinstance(record.get("status"), str) else None
    ended = record.get("ended_at")
    created = record.get("created_at")
    duration = _num(m.get("elapsed_seconds"))
    if duration is None and ended and created:
        try:
            duration = (datetime.fromisoformat(ended) - datetime.fromisoformat(created)).total_seconds()
        except (ValueError, TypeError):
            duration = None
    run_dir = Path(run_dir)
    return {
        "status": status,
        "queue_name": clean(q.get("name")),
        "pct": _num(p.get("pct")),
        "update": _num(p.get("update")),
        "num_updates": _num(p.get("num_updates")),
        "eta_seconds": _num(p.get("eta_seconds")),
        "sps": _num(m.get("sps")) or _num(p.get("sps")),
        "win_rate": _num(m.get("win_rate")),
        "rolling_win_pct": _num(m.get("rolling_win_pct")),
        "duration": duration,
        "error": _text(record.get("error")),
        "heartbeat_age": run_records.heartbeat_age_seconds(record, now=now),
        "stalled": status == "running" and run_records.is_stalled(record, now=now),
        "evals": sorted(clean(x.name) for x in (run_dir / run_records.EVALS_DIRNAME).glob("eval_*.json")),
        "oracle": sorted(clean(x.name) for x in (run_dir / run_records.ORACLE_DIRNAME).glob("*.json")),
    }


def _index(entry):
    """A lane / completed entry's index as a sortable string, or None."""
    idx = entry.get("index") if isinstance(entry, dict) else None
    return str(int(idx)) if isinstance(idx, int) and not isinstance(idx, bool) else None


def _queue_entry(state):
    lanes = {}
    for lane in state.get("lanes") if isinstance(state.get("lanes"), list) else []:
        idx = _index(lane)
        if idx is not None:
            lanes[idx] = {"name": clean(lane.get("name")), "kind": clean(lane.get("kind") or "train", 16)}
    completed = {}
    for e in state.get("completed") if isinstance(state.get("completed"), list) else []:
        idx = _index(e)
        if idx is not None:
            completed[idx] = {
                "name": clean(e.get("name")), "status": clean(e.get("status"), 16),
                "kind": clean(e.get("kind") or "train", 16),
                "duration": _num(e.get("duration_seconds")), "skipped": clean(e.get("skipped"), 120)}
    status = state.get("status")
    return {"status": status if isinstance(status, str) else None, "lanes": lanes, "completed": completed}


def _inbox(inbox):
    inbox = Path(inbox)
    out = {"pending": [clean(p.name) for p in run_records.inbox_pending(inbox)]}
    for bucket in ("active", "done", "failed"):
        out[bucket] = (sorted(clean(p.name) for p in (inbox / bucket).glob("*.yaml"))
                       if (inbox / bucket).is_dir() else [])
    return out


def sync_age_seconds(runs_root, now=None):
    """Seconds since sync_runs.py last pulled into `runs_root`, or None if
    there is no marker (the tree is local, or was never synced)."""
    try:
        stamp = json.loads((Path(runs_root) / SYNC_MARKER).read_text()).get("at")
        then = datetime.fromisoformat(stamp)
    except (OSError, ValueError, AttributeError, TypeError):
        return None
    now = now or datetime.now().astimezone()
    try:
        return max((now - then).total_seconds(), 0.0)
    except TypeError:  # naive stamp
        return None


def snapshot(runs_root="runs", inbox=None, now=None, sync_max_age=None, prev=None):
    """The tree as plain dicts. With `sync_max_age` (seconds), a local copy
    whose last pull is older than that evaluates no stall: the heartbeats are
    old because the copy is, and the `sync:` line says so. Each run then keeps
    the stall flag it had in `prev` (the previous snapshot; none means not
    stalled), so a stale spell neither "recovers" runs that were stalled
    before it nor re-reports them when the pull returns."""
    runs_root = Path(runs_root)
    inbox = Path(inbox) if inbox else runs_root / "queue_inbox"
    now = now or datetime.now().astimezone()
    sync_age = sync_age_seconds(runs_root, now)
    copy_stale = sync_max_age is not None and sync_age is not None and sync_age > sync_max_age
    prev_runs = (prev or {}).get("runs") if isinstance((prev or {}).get("runs"), dict) else {}
    runs = {}
    for d in run_records.iter_run_dirs(runs_root):
        record = run_records.load_record(d)
        if isinstance(record, dict):
            try:
                entry = _run_entry(d, record, now)
                if copy_stale:
                    before = prev_runs.get(clean(d.name))
                    entry["stalled"] = bool(before.get("stalled")) if isinstance(before, dict) else False
                runs[clean(d.name)] = entry
            except Exception as e:  # one malformed record must not stop the watch
                print(f"box_watch: skipping {clean(d.name)}: {clean(repr(e), 120)}", file=sys.stderr)
    queues = {}
    for d in run_records.iter_queue_dirs(runs_root):
        state = run_records.load_queue_state(d)
        if isinstance(state, dict):
            try:
                queues[clean(d.name)] = _queue_entry(state)
            except Exception as e:
                print(f"box_watch: skipping {clean(d.name)}: {clean(repr(e), 120)}", file=sys.stderr)
    alert = None
    alert_path = runs_root / ALERT_NAME
    if alert_path.is_file():
        try:
            with open(alert_path, errors="replace") as f:
                alert = _text(f.read(4096)) or "(empty)"
        except OSError:
            alert = "(unreadable)"
    return {"at": now.isoformat(timespec="seconds"),
            "runs": runs, "queues": queues, "inbox": _inbox(inbox), "alert": alert,
            "sync_age": sync_age}


# ---------------------------------------------------------------------------
# Diff: event lines for what `cur` has that `prev` had not
# ---------------------------------------------------------------------------

def _finish_line(name, e):
    status = e.get("status")
    if status == "completed":
        parts = [f"finished: {name} completed in {fmt_dur(e.get('duration'))}"]
        if e.get("sps"):
            parts.append(f"sps {e['sps']}")
        if e.get("win_rate") is not None:
            parts.append(f"win {e['win_rate']}%")
        if e.get("rolling_win_pct") is not None:
            parts.append(f"rolling {e['rolling_win_pct']}%")
        return " | ".join(parts)
    where = f" at {e['pct']}%" if e.get("pct") is not None else ""
    line = f"{status}: {name} after {fmt_dur(e.get('duration'))}{where}"
    if e.get("error"):
        line += f" | {e['error']}"
    return line


def diff_snapshots(prev, cur, *, sync_max_age=None):
    """Event lines between two snapshots. Empty when nothing changed."""
    lines = []
    prev_runs = prev.get("runs") or {}
    for name, e in sorted(cur["runs"].items()):
        before = prev_runs.get(name) or {}
        if e["status"] in FINAL_STATUSES and before.get("status") != e["status"]:
            lines.append(_finish_line(name, e))
        for kind, label in (("evals", "eval"), ("oracle", "oracle")):
            for fname in e[kind]:
                if fname not in (before.get(kind) or []):
                    lines.append(f"{label}: {name} {fname}")
        if e["stalled"] and not before.get("stalled"):
            upd = (f" (update {e['update']}/{e['num_updates']})"
                   if e.get("update") and e.get("num_updates") else "")
            lines.append(f"stalled: {name} heartbeat {fmt_age(e['heartbeat_age'])} old{upd}")
        elif before.get("stalled") and not e["stalled"] and e["status"] == "running":
            lines.append(f"recovered: {name} heartbeat {fmt_age(e['heartbeat_age'])} old")

    prev_queues = prev.get("queues") or {}
    for qname, q in sorted(cur["queues"].items()):
        before = prev_queues.get(qname) or {}
        for idx, lane in sorted(q["lanes"].items(), key=lambda kv: int(kv[0])):
            if idx not in (before.get("lanes") or {}):
                lines.append(f"lane: {lane['name']} [{lane['kind']}] started ({qname})")
        for idx, e in sorted(q["completed"].items(), key=lambda kv: int(kv[0])):
            if idx in (before.get("completed") or {}):
                continue
            if e["kind"] == "train" and e["status"] == "success" and not e.get("skipped"):
                continue  # reported from its run.json with metrics
            status = (e.get("status") or "?").upper()  # cleaned str
            extra = f" -- {e['skipped']}" if e.get("skipped") else f" in {fmt_dur(e.get('duration'))}"
            lines.append(f"queue: {e['name']} [{e['kind']}] {status}{extra} ({qname})")

    prev_inbox = prev.get("inbox") or {}
    for bucket in ("active", "done", "failed"):
        before = set(prev_inbox.get(bucket) or [])
        for fname in cur["inbox"].get(bucket) or []:
            if fname not in before:
                lines.append(f"inbox: {fname} -> {bucket}/")

    if cur.get("alert") and cur["alert"] != prev.get("alert"):
        lines.append(f"ALERT: {cur['alert']}")

    if sync_max_age is not None and cur.get("sync_age") is not None:
        stale_now = cur["sync_age"] > sync_max_age
        stale_before = (prev.get("sync_age") or 0) > sync_max_age if prev.get("sync_age") is not None else False
        if stale_now and not stale_before:
            lines.append(f"sync: last pull {fmt_age(cur['sync_age'])} ago "
                         f"(limit {fmt_age(sync_max_age)}; stall detection paused until it is current)")
        elif stale_before and not stale_now:
            lines.append(f"sync: current again ({fmt_age(cur['sync_age'])} ago)")
    return lines


# ---------------------------------------------------------------------------
# Derived views: idle, failures, heartbeat
# ---------------------------------------------------------------------------

def live_lanes(snap):
    """(name, kind) of every lane in a queue state still marked running."""
    out = []
    for q in snap["queues"].values():
        if q.get("status") == "running":
            out.extend((lane["name"], lane["kind"]) for lane in q["lanes"].values())
    return out


def is_idle(snap):
    inbox = snap["inbox"]
    return not inbox["pending"] and not inbox["active"] and not live_lanes(snap)


def failures_between(prev, cur):
    """Queue entries and inbox files that failed between two snapshots."""
    out = []
    for qname, q in cur["queues"].items():
        before = ((prev.get("queues") or {}).get(qname) or {}).get("completed") or {}
        for idx, e in q["completed"].items():
            if idx not in before and (e.get("status") != "success" or e.get("skipped")):
                out.append(f"{e['name']} {e.get('status')}")
    before_failed = set(((prev.get("inbox") or {}).get("failed")) or [])
    out.extend(f for f in cur["inbox"]["failed"] if f not in before_failed)
    return out


def next_finish(snap):
    best = None
    for name, e in snap["runs"].items():
        eta = e.get("eta_seconds")
        if e["status"] == "running" and eta is not None and (best is None or eta < best[1]):
            best = (name, eta)
    return best


def heartbeat_line(snap):
    lanes = live_lanes(snap)
    stamp = snap["at"][11:16]
    parts = [f"ok {stamp}", f"lanes {len(lanes)}",
             f"pending {len(snap['inbox']['pending'])}"]
    nxt = next_finish(snap)
    if nxt:
        parts.append(f"next {nxt[0]} in ~{fmt_dur(nxt[1])}")
    elif not lanes:
        parts.append("idle")
    if snap.get("sync_age") is not None:
        parts.append(f"last pull {fmt_age(snap['sync_age'])} ago")
    return " | ".join(parts)


# ---------------------------------------------------------------------------
# State file + main loop
# ---------------------------------------------------------------------------

def load_state(path):
    try:
        state = json.loads(Path(path).read_text())
        return state if isinstance(state, dict) and "runs" in state else None
    except (OSError, ValueError):
        return None


def save_state(snap, path):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(snap, default=str))
    tmp.replace(path)


def watch(args, out=None):
    runs_root = Path(args.runs_root)
    inbox = Path(args.inbox) if args.inbox else runs_root / "queue_inbox"
    state_path = runs_root / STATE_NAME
    sync_max_age = args.sync_max_age * 60 if args.sync_max_age else None

    def emit(line):
        print(clean(line, 400), file=out or sys.stdout, flush=True)

    prev = None if args.fresh else load_state(state_path)
    if prev is None:
        prev = snapshot(runs_root, inbox, sync_max_age=sync_max_age)
        save_state(prev, state_path)
    failed = []
    last_beat = time.monotonic()
    while True:
        cur = snapshot(runs_root, inbox, sync_max_age=sync_max_age, prev=prev)
        events = diff_snapshots(prev, cur, sync_max_age=sync_max_age)
        for line in events:
            emit(line)
        failed.extend(failures_between(prev, cur))
        save_state(cur, state_path)
        prev = cur
        now = time.monotonic()
        if args.heartbeat and now - last_beat >= args.heartbeat * 60:
            emit(heartbeat_line(cur))
            last_beat = now
        stale = sync_max_age is not None and cur.get("sync_age") is not None and cur["sync_age"] > sync_max_age
        if args.until_idle and is_idle(cur) and not stale:
            emit("idle: " + ("all succeeded" if not failed else "failed " + ", ".join(failed)))
            return 1 if failed else 0
        if args.until_event and events:
            return 0
        if args.max_polls is not None:
            args.max_polls -= 1
            if args.max_polls <= 0:
                return 0
        time.sleep(args.interval)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-root", default="runs", help="synced runs/ directory (default: runs)")
    ap.add_argument("--inbox", default=None, help="inbox directory (default: <runs-root>/queue_inbox)")
    ap.add_argument("--interval", type=float, default=30.0, help="poll interval in seconds (default: 30)")
    ap.add_argument("--heartbeat", type=float, default=30.0,
                    help="minutes between `ok` lines while nothing changes (default: 30; 0 disables)")
    ap.add_argument("--sync-max-age", type=float, default=15.0,
                    help="minutes since the last sync_runs.py pull before a `sync:` warning "
                         "(default: 15, three timer intervals; 0 disables)")
    ap.add_argument("--until-idle", action="store_true",
                    help="exit when the inbox is empty and no lane is running (0 ok, 1 failures)")
    ap.add_argument("--until-event", action="store_true", help="exit after the first poll with events")
    ap.add_argument("--fresh", action="store_true", help="ignore the saved baseline; report changes from now")
    ap.add_argument("--max-polls", type=int, default=None, help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    if args.interval <= 0:
        ap.error("--interval must be positive")
    try:
        return watch(args)
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
