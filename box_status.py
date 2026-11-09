#!/usr/bin/env python
"""One-shot health + progress report for the remote training box.

    poetry run python box_status.py                 # pull results, then report
    poetry run python box_status.py --brief         # six lines: the monitoring-tick view
    poetry run python box_status.py --no-pull       # report on what is already local
    poetry run python box_status.py --host box --admin box-admin --json

Three sections, each independent so a failure in one still prints the rest:

1. **Pull**: `sync_runs.py pull <host>:megamek-gym/runs` so the local records are
   current (skipped with --no-pull).
2. **Host**: one SSH command on the admin alias collecting RAID state
   (/proc/mdstat), pending reboot, fail2ban bans, RAM / load / disk, the
   container's state and the daemon log tail. Flags are derived here:
   a degraded array, a reboot-required marker, low disk, or a container that is
   not "Up".
3. **Runs**: `experiments.py status` on the synced local records (its remote
   handling uses heartbeat age, not pids), including any `runs/BOX_ALERT.txt`.

Plus, in both modes, what changed since the previous invocation -- queue
entries that finished, inbox files that moved to done/ or failed/, flags that
appeared or cleared -- from a fingerprint kept in runs/.box_status_last.json
(--no-mark leaves it untouched), and the running lane closest to finishing.
A monitoring loop therefore needs one command per tick and can tell a quiet
tick from an eventful one by the "Since last check" block.

Exit status: 0 healthy, 1 when any flag is raised, 2 when the box is unreachable.
The box's address and accounts live only in ~/.ssh/config (docs/remote-compute.md).
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

from megamek_gym import run_records

LAST_FILE = Path("runs") / ".box_status_last.json"

# One compound shell command; each probe is labelled so the output parses by
# section regardless of what succeeded. `|| true` keeps one failure from
# hiding the rest.
HOST_PROBE = r"""
echo '@@mdstat'; grep -E '^md|blocks' /proc/mdstat || true
echo '@@reboot'; test -f /var/run/reboot-required && echo required || echo none
echo '@@fail2ban'; sudo -n fail2ban-client status sshd 2>/dev/null | grep -E 'Total failed|Currently banned|Total banned' | sed 's/^[| `-]*//' || echo unavailable
echo '@@mem'; free -g | awk '/Mem/{print $3, $2}'
echo '@@load'; cut -d' ' -f1-3 /proc/loadavg; nproc
echo '@@disk'; df -P / | awk 'NR==2{print $5, $4}'
echo '@@container'; sudo -n docker ps --filter name=queue --format '{{.Names}} {{.Status}}' 2>/dev/null || echo unavailable
echo '@@end'
"""

# Run as the working user (its home holds the repo; the admin cannot read it).
USER_PROBE = r"""
cd ~/megamek-gym || exit 3
echo '@@inbox'; ls runs/queue_inbox/*.yaml 2>/dev/null | xargs -n1 basename 2>/dev/null; echo '--active'; ls runs/queue_inbox/active 2>/dev/null
echo '@@log'; docker compose logs --tail 12 --no-log-prefix 2>/dev/null | grep -E '^\s+\[[0-9]+\]|SUCCESS|FAILED|waiting|Started' | tail -8 || true
echo '@@end'
"""


HERE = Path(__file__).resolve().parent
ALIAS_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


def check_alias(alias):
    """An ssh alias is a plain word: never something ssh/rsync would read as an option."""
    if not ALIAS_RE.match(alias):
        sys.exit(f"Error: ssh alias {alias!r} must be a plain host alias from ~/.ssh/config")
    return alias


def scrub(text):
    """Error text from ssh/rsync names the resolved address and port
    (`connect to host A.B.C.D port N`); keep only the shape of the failure
    so flags, --json and the fingerprint file carry no box identifiers."""
    text = re.sub(r"host \S+ port \d+", "host <box> port <n>", text)
    text = re.sub(r"\b\d{1,3}(\.\d{1,3}){3}\b", "<addr>", text)
    return text


def run_ssh(alias, command, timeout=60):
    """Run `command` on `alias`; returns (returncode, stdout, stderr)."""
    proc = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", alias, command],
                          capture_output=True, text=True, timeout=timeout)
    return proc.returncode, proc.stdout, proc.stderr


def parse_sections(text):
    """Split the probe output into {section: [lines]}."""
    sections, current = {}, None
    for line in text.splitlines():
        if line.startswith("@@"):
            current = line[2:].strip()
            sections[current] = []
        elif current is not None:
            sections[current].append(line.rstrip())
    return sections


def analyze_host(sections):
    """Derive a summary dict and a list of flags from the parsed probe sections."""
    flags = []
    summary = {}

    md = sections.get("mdstat", [])
    degraded = [ln for ln in md if re.search(r"\[[U_]*_[U_]*\]", ln)]
    arrays = [ln.split()[0] for ln in md if ln.startswith("md")]
    summary["raid"] = {"arrays": arrays, "degraded": bool(degraded)}
    if degraded:
        flags.append("RAID degraded: " + "; ".join(degraded))
    elif not arrays:
        flags.append("RAID state unreadable")

    reboot = (sections.get("reboot") or ["?"])[0].strip()
    summary["reboot_required"] = reboot == "required"
    if summary["reboot_required"]:
        flags.append("reboot required (drain the queue first)")

    f2b = {}
    for ln in sections.get("fail2ban", []):
        m = re.match(r"(Total failed|Currently banned|Total banned):\s*(\d+)", ln.strip())
        if m:
            f2b[m.group(1).lower().replace(" ", "_")] = int(m.group(2))
    summary["fail2ban"] = f2b or None

    mem = (sections.get("mem") or [""])[0].split()
    if len(mem) == 2:
        used, total = int(mem[0]), int(mem[1])
        summary["ram_gb"] = {"used": used, "total": total}
        if total and used / total > 0.9:
            flags.append(f"RAM {used}/{total} GB used")

    load = sections.get("load", [])
    if len(load) >= 2:
        try:
            l1 = float(load[0].split()[0]); n = int(load[1])
            summary["load"] = {"1m": l1, "threads": n}
        except ValueError:
            pass

    disk = (sections.get("disk") or [""])[0].split()
    if len(disk) == 2:
        pct = int(disk[0].rstrip("%")); avail_gb = int(disk[1]) // (1024 * 1024)
        summary["disk"] = {"used_pct": pct, "avail_gb": avail_gb}
        if pct >= 90:
            flags.append(f"root filesystem {pct}% full ({avail_gb} GB free)")

    cont = [ln for ln in sections.get("container", []) if ln.strip()]
    summary["container"] = cont[0] if cont else "none"
    if not cont or cont[0] == "unavailable":
        flags.append("container state unavailable")
    elif " Up" not in cont[0] and "Up " not in cont[0]:
        flags.append("container not running: " + cont[0])

    inbox = sections.get("inbox", [])
    if "--active" in inbox:
        i = inbox.index("--active")
        summary["inbox"] = {"pending": [x for x in inbox[:i] if x and x != "daemon.yaml"],
                            "active": [x for x in inbox[i + 1:] if x]}
    summary["log_tail"] = [ln for ln in sections.get("log", []) if ln.strip()]
    return summary, flags


def format_host(summary, flags):
    out = []
    if flags:
        out.append("!!! " + " | ".join(flags))
    raid = summary.get("raid", {})
    out.append(f"RAID: {', '.join(raid.get('arrays') or ['?'])} {'DEGRADED' if raid.get('degraded') else 'ok'}"
               f" | reboot: {'REQUIRED' if summary.get('reboot_required') else 'no'}"
               + (f" | fail2ban banned now {summary['fail2ban'].get('currently_banned', '?')}, "
                  f"total {summary['fail2ban'].get('total_banned', '?')}" if summary.get("fail2ban") else ""))
    ram = summary.get("ram_gb"); load = summary.get("load"); disk = summary.get("disk")
    out.append("Host: "
               + (f"RAM {ram['used']}/{ram['total']} GB" if ram else "RAM ?")
               + (f" | load {load['1m']} on {load['threads']} threads" if load else "")
               + (f" | disk {disk['used_pct']}% used, {disk['avail_gb']} GB free" if disk else ""))
    out.append(f"Container: {summary.get('container', '?')}")
    inbox = summary.get("inbox")
    if inbox:
        out.append(f"Inbox: {len(inbox['pending'])} pending {inbox['pending']} | active {inbox['active'] or 'none'}")
    if summary.get("log_tail"):
        out.append("Daemon log tail:")
        out.extend("  " + ln.strip() for ln in summary["log_tail"])
    return "\n".join(out)


# ---------------------------------------------------------------------------
# Change detection + "what is next", from the synced records
# ---------------------------------------------------------------------------

def fmt_dur(seconds):
    if seconds is None:
        return "?"
    h, rem = divmod(int(seconds), 3600)
    return f"{h}h{rem // 60:02d}"


def completed_entries(runs_root="runs"):
    """Every finished queue entry in the synced records, keyed by queue dir + index."""
    out = {}
    for d in run_records.iter_queue_dirs(runs_root):
        state = run_records.load_queue_state(d)
        for e in (state or {}).get("completed") or []:
            out[f"{Path(d).name}#{e.get('index')}"] = {
                "name": e.get("name"), "status": e.get("status"),
                "duration": e.get("duration_seconds"), "kind": e.get("kind", "train"),
                "skipped": e.get("skipped")}
    return out


def inbox_files(inbox=run_records.DEFAULT_INBOX):
    return {bucket: sorted(p.name for p in (Path(inbox) / bucket).glob("*.yaml"))
            for bucket in ("done", "failed")}


def snapshot(flags, runs_root="runs", inbox=run_records.DEFAULT_INBOX):
    return {"at": time.strftime("%Y-%m-%d %H:%M"),
            "completed": completed_entries(runs_root),
            "inbox": inbox_files(inbox),
            "flags": sorted(flags)}


def diff_snapshots(prev, cur):
    """Human-readable lines for what `cur` has that `prev` had not (and flags
    that went away). Empty when nothing changed; None when there is no baseline."""
    if not prev:
        return None
    lines = []
    for key, e in cur["completed"].items():
        if key not in (prev.get("completed") or {}):
            status = (e.get("status") or "?").upper()
            extra = f" -- {e['skipped']}" if e.get("skipped") else f" in {fmt_dur(e.get('duration'))}"
            lines.append(f"finished: {e.get('name')} {status}{extra}")
    for bucket in ("done", "failed"):
        before = set((prev.get("inbox") or {}).get(bucket) or [])
        for name in cur["inbox"].get(bucket) or []:
            if name not in before:
                lines.append(f"inbox: {name} -> {bucket}/")
    before_flags = set(prev.get("flags") or [])
    for f in cur["flags"]:
        if f not in before_flags:
            lines.append(f"new flag: {f}")
    for f in sorted(before_flags - set(cur["flags"])):
        lines.append(f"cleared: {f}")
    return lines


def load_last(path=LAST_FILE):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def save_last(snap, path=LAST_FILE):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(snap, indent=1, default=str))
    tmp.replace(path)


def next_finish(status):
    """(run, eta_seconds) of the running record closest to its end, from the
    `experiments.py status --json` snapshot; None when nothing reports an ETA."""
    best = None
    for r in status.get("running") or []:
        eta = (r.get("progress") or {}).get("eta_seconds")
        if eta is not None and (best is None or eta < best[1]):
            best = (r["run"], eta)
    return best


def lane_lines(status):
    """One line per lane: training runs with progress, then eval/oracle lanes
    (no run record of their own) from the live and synced queue states."""
    lines = [f"{r['run']} {r['pct']} ETA {r['eta']}" + (" STALLED?" if r.get("stalled") else "")
             for r in status.get("running") or []]
    for q in (status.get("queues") or []) + (status.get("remote_queues") or []):
        for lane in q.get("lanes") or []:
            if lane.get("kind"):
                lines.append(f"{lane['name']} [{lane['kind']}]")
    return lines


def format_brief(report):
    flags = report["flags"]
    host = report.get("host") or {}
    status = report.get("status") or {}
    out = [f"{time.strftime('%Y-%m-%d %H:%M')} {'FLAGS: ' + ' | '.join(flags) if flags else 'OK'}"
           + ("" if report.get("pull") is None else
              (" | pulled" if report["pull"]["ok"] else " | PULL FAILED"))]
    if host:
        raid = host.get("raid") or {}
        ram = host.get("ram_gb"); load = host.get("load"); disk = host.get("disk")
        out.append("Host: RAID " + ("DEGRADED" if raid.get("degraded") else "ok")
                   + f" | reboot {'REQUIRED' if host.get('reboot_required') else 'no'}"
                   + f" | container {host.get('container', '?')}"
                   + (f" | RAM {ram['used']}/{ram['total']} GB" if ram else "")
                   + (f" | load {load['1m']}/{load['threads']}" if load else "")
                   + (f" | disk {disk['used_pct']}%" if disk else ""))
    lanes = lane_lines(status)
    out.append(f"Lanes ({len(lanes)}): " + ("; ".join(lanes) if lanes else "idle"))
    inbox = host.get("inbox") or {}
    pending = inbox.get("pending", (status.get("daemon") or {}).get("pending", []))
    out.append(f"Inbox: {len(pending)} pending {pending} | active {inbox.get('active') or 'none'}")
    changes = report.get("changes")
    since = f" (since {report['last_check']})" if report.get("last_check") else ""
    if changes is None:
        out.append("Since last check: no baseline yet (first run)")
    elif changes:
        out.append(f"Since last check{since}:")
        out.extend("  " + ln for ln in changes)
    else:
        out.append(f"Since last check{since}: no change")
    nxt = report.get("next_finish")
    if nxt:
        out.append(f"Next finish: {nxt[0]} in ~{fmt_dur(nxt[1])}"
                   + ("" if pending or len(lanes) > 1 else " (then the box goes idle)"))
    elif not lanes:
        out.append("Next finish: nothing running")
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="box", help="ssh alias of the working user (default: box)")
    ap.add_argument("--admin", default="box-admin", help="ssh alias with sudo for host probes (default: box-admin)")
    ap.add_argument("--no-pull", action="store_true", help="skip sync_runs.py pull")
    ap.add_argument("--brief", action="store_true",
                    help="compact report: flags, host, lanes, inbox, changes since last check, next finish")
    ap.add_argument("--no-mark", action="store_true",
                    help="do not record this check as the baseline for the next 'since last check'")
    ap.add_argument("--json", action="store_true", help="machine-readable output")
    args = ap.parse_args(argv)
    check_alias(args.host)
    check_alias(args.admin)

    report = {"pull": None, "host": None, "flags": [], "runs": None, "status": None,
              "changes": None, "last_check": None, "next_finish": None}

    if not args.no_pull:
        proc = subprocess.run([sys.executable, str(HERE / "sync_runs.py"), "pull",
                               f"{args.host}:megamek-gym/runs"],
                              capture_output=True, text=True)
        report["pull"] = {"ok": proc.returncode == 0,
                          "tail": [scrub(ln) for ln in (proc.stdout or proc.stderr).strip().splitlines()[-1:]]}
        if proc.returncode != 0:
            report["flags"].append("pull failed: " + " ".join(report["pull"]["tail"]))

    out = ""
    for alias, probe in ((args.admin, HOST_PROBE), (args.host, USER_PROBE)):
        try:
            rc, chunk, err = run_ssh(alias, probe)
        except subprocess.TimeoutExpired:
            rc, chunk, err = 255, "", "ssh timeout"
        if rc == 255 or "@@end" not in chunk:
            last = err.strip().splitlines()[-1:]
            report["flags"].append(f"box unreachable via {alias} (ssh exit {rc})"
                                   + (f": {scrub(last[0])}" if last else ""))
        else:
            out += chunk
    unreachable = not out
    if out:
        summary, flags = analyze_host(parse_sections(out))
        report["host"] = summary
        report["flags"].extend(flags)

    proc = subprocess.run([sys.executable, str(HERE / "experiments.py"), "status", "--json"],
                          capture_output=True, text=True)
    try:
        report["status"] = json.loads(proc.stdout)
    except ValueError:
        report["status"] = {}
        report["flags"].append("experiments.py status failed: "
                               + (proc.stderr.strip().splitlines() or ["?"])[-1])
    if not args.brief:
        proc = subprocess.run([sys.executable, str(HERE / "experiments.py"), "status"],
                              capture_output=True, text=True)
        report["runs"] = proc.stdout.strip()
    report["next_finish"] = next_finish(report["status"])

    prev = load_last()
    cur = snapshot(report["flags"])
    report["changes"] = diff_snapshots(prev, cur)
    report["last_check"] = (prev or {}).get("at")
    if not args.no_mark:
        save_last(cur)

    if args.json:
        print(json.dumps(report, indent=2, default=str))
    elif args.brief:
        print(format_brief(report))
    else:
        if report["pull"]:
            print(("Pulled: " if report["pull"]["ok"] else "PULL FAILED: ") + " ".join(report["pull"]["tail"]))
        if report["host"]:
            print(format_host(report["host"], report["flags"]))
        elif report["flags"]:
            print("!!! " + " | ".join(report["flags"]))
        if report["changes"]:
            print("Since last check" + (f" ({report['last_check']})" if report["last_check"] else "") + ":")
            print("\n".join("  " + ln for ln in report["changes"]))
        elif report["changes"] == []:
            print(f"Since last check ({report['last_check']}): no change")
        if report["next_finish"]:
            print(f"Next finish: {report['next_finish'][0]} in ~{fmt_dur(report['next_finish'][1])}")
        print("--- runs (synced records) ---")
        print(report["runs"])
    return 2 if unreachable else (1 if report["flags"] else 0)


if __name__ == "__main__":
    sys.exit(main())
