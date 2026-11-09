"""box_status.py: parsing of the SSH probe output and the flags derived from it,
change detection between invocations, and the --brief view."""
import json
import time

import yaml

import box_status

HEALTHY = """
@@mdstat
md0 : active raid1 nvme0n1p2[0] nvme1n1p2[1]
      4189184 blocks super 1.2 [2/2] [UU]
md2 : active raid1 nvme0n1p4[0] nvme1n1p4[1]
      1870000000 blocks super 1.2 [2/2] [UU]
@@reboot
none
@@fail2ban
Total failed:	30
Currently banned:	0
Total banned:	2
@@mem
14 125
@@load
43.55 26.06 10.73
32
@@disk
3% 1700000000
@@container
megamek-gym-queue-1 Up 2 hours
@@end
@@inbox
30-next.yaml
daemon.yaml
--active
20-princess-reply.yaml
@@log
  [1] reply-desert-on-s1: [update 2/616 | 0.3% | ETA 10:58:19] SPS=75
@@end
"""


def test_parse_sections_splits_on_markers():
    sections = box_status.parse_sections(HEALTHY)
    assert sections["reboot"] == ["none"]
    assert sections["mem"] == ["14 125"]
    assert "--active" in sections["inbox"]
    assert sections["log"][0].strip().startswith("[1] reply-desert-on-s1")


def test_healthy_box_raises_no_flags():
    summary, flags = box_status.analyze_host(box_status.parse_sections(HEALTHY))
    assert flags == []
    assert summary["raid"] == {"arrays": ["md0", "md2"], "degraded": False}
    assert summary["reboot_required"] is False
    assert summary["fail2ban"] == {"total_failed": 30, "currently_banned": 0, "total_banned": 2}
    assert summary["ram_gb"] == {"used": 14, "total": 125}
    assert summary["load"] == {"1m": 43.55, "threads": 32}
    assert summary["disk"]["used_pct"] == 3
    assert summary["container"].startswith("megamek-gym-queue-1 Up")
    assert summary["inbox"] == {"pending": ["30-next.yaml"], "active": ["20-princess-reply.yaml"]}
    text = box_status.format_host(summary, flags)
    assert "RAID: md0, md2 ok" in text and "!!!" not in text
    assert "Inbox: 1 pending" in text


def test_degraded_raid_reboot_disk_and_dead_container_are_flagged():
    sick = (HEALTHY.replace("[2/2] [UU]\nmd2", "[2/1] [U_]\nmd2")
                   .replace("@@reboot\nnone", "@@reboot\nrequired")
                   .replace("@@disk\n3% 1700000000", "@@disk\n95% 50000000")
                   .replace("megamek-gym-queue-1 Up 2 hours", "megamek-gym-queue-1 Exited (1) 3 minutes ago"))
    summary, flags = box_status.analyze_host(box_status.parse_sections(sick))
    joined = " | ".join(flags)
    assert summary["raid"]["degraded"] is True
    assert "RAID degraded" in joined
    assert "reboot required" in joined
    assert "95% full" in joined
    assert "container not running" in joined
    assert box_status.format_host(summary, flags).startswith("!!! ")


def test_missing_sections_do_not_crash():
    summary, flags = box_status.analyze_host(box_status.parse_sections("@@end\n"))
    assert "RAID state unreadable" in flags
    assert "container state unavailable" in flags
    assert summary["fail2ban"] is None
    box_status.format_host(summary, flags)  # renders without KeyError


# ---------------------------------------------------------------------------
# change detection + brief view
# ---------------------------------------------------------------------------

def _queue_state(root, name, completed, lanes=(), status="finished", hostname="ax-remote"):
    d = root / "runs" / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "queue_state.yaml").write_text(yaml.safe_dump(
        {"status": status, "hostname": hostname, "pid": 1, "parallel": 4,
         "lanes": list(lanes), "completed": completed}))
    return d


def test_snapshot_diff_reports_finishes_inbox_moves_and_flags(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _queue_state(tmp_path, "queue__a", [
        {"index": 0, "name": "reply-desert-on-s1", "status": "success", "duration_seconds": 18720.0}])
    inbox = tmp_path / "runs" / "queue_inbox"
    (inbox / "done").mkdir(parents=True)
    (inbox / "failed").mkdir()
    (inbox / "done" / "queue__a_20-reply.yaml").write_text("runs: []")
    prev = box_status.snapshot(["reboot required"], "runs", inbox)
    assert prev["completed"] == {"queue__a#0": {
        "name": "reply-desert-on-s1", "status": "success", "duration": 18720.0,
        "kind": "train", "skipped": None}}
    assert prev["inbox"] == {"done": ["queue__a_20-reply.yaml"], "failed": []}

    # the box moves on: a run finishes, an eval is skipped, a file lands in failed/, the flag clears
    _queue_state(tmp_path, "queue__b", [
        {"index": 0, "name": "reply-hb-on-s1", "status": "success", "duration_seconds": 3600.0},
        {"index": 1, "name": "eval-reply-hb-on-s1-s1", "kind": "eval", "status": "failed",
         "skipped": "parent reply-hb-on-s1 failed"}])
    (inbox / "failed" / "queue__b_21-x.yaml").write_text("runs: []")
    cur = box_status.snapshot([], "runs", inbox)
    assert box_status.diff_snapshots(prev, cur) == [
        "finished: reply-hb-on-s1 SUCCESS in 1h00",
        "finished: eval-reply-hb-on-s1-s1 FAILED -- parent reply-hb-on-s1 failed",
        "inbox: queue__b_21-x.yaml -> failed/",
        "cleared: reboot required",
    ]
    assert box_status.diff_snapshots(cur, cur) == []
    assert box_status.diff_snapshots(None, cur) is None
    assert box_status.diff_snapshots(prev, {**cur, "flags": ["RAID degraded: md2"]})[-2:] == [
        "new flag: RAID degraded: md2", "cleared: reboot required"]

    last = tmp_path / "runs" / ".box_status_last.json"
    box_status.save_last(cur, last)
    assert box_status.load_last(last) == json.loads(json.dumps(cur))
    assert box_status.load_last(tmp_path / "missing.json") is None


STATUS = {
    "running": [
        {"run": "cnn-hb-reply__9203", "pct": "72.0%", "eta": "01:35:00", "stalled": False,
         "progress": {"eta_seconds": 5700.0}},
        {"run": "cnn-desert-reply__9203", "pct": "80.5%", "eta": "00:50:10", "stalled": True,
         "progress": {"eta_seconds": 3010.0}},
    ],
    "queues": [],
    "remote_queues": [{"queue_dir": "runs/queue__x", "lanes": [
        {"index": 1, "name": "eval-cnn-desert-reply__9201-s1", "kind": "eval"},
        {"index": 2, "name": "reply-hb-on-s3"}]}],
    "daemon": {"pending": ["40-next.yaml"]},
}


def test_next_finish_and_brief_format():
    assert box_status.next_finish(STATUS) == ("cnn-desert-reply__9203", 3010.0)
    assert box_status.next_finish({"running": [{"run": "x", "progress": {}}]}) is None
    assert box_status.lane_lines(STATUS) == [
        "cnn-hb-reply__9203 72.0% ETA 01:35:00",
        "cnn-desert-reply__9203 80.5% ETA 00:50:10 STALLED?",
        "eval-cnn-desert-reply__9201-s1 [eval]"]
    summary, flags = box_status.analyze_host(box_status.parse_sections(HEALTHY))
    report = {"pull": {"ok": True, "tail": []}, "host": summary, "flags": flags, "status": STATUS,
              "changes": ["finished: reply-desert-on-s2 SUCCESS in 5h10"],
              "last_check": "2026-11-08 16:00", "next_finish": box_status.next_finish(STATUS)}
    lines = box_status.format_brief(report).splitlines()
    assert lines[0].endswith("OK | pulled")
    assert lines[1] == ("Host: RAID ok | reboot no | container megamek-gym-queue-1 Up 2 hours"
                        " | RAM 14/125 GB | load 43.55/32 | disk 3%")
    assert lines[2].startswith("Lanes (3): cnn-hb-reply__9203 72.0% ETA 01:35:00; ")
    assert lines[3] == "Inbox: 1 pending ['30-next.yaml'] | active ['20-princess-reply.yaml']"
    assert lines[4] == "Since last check (since 2026-11-08 16:00):"
    assert lines[5] == "  finished: reply-desert-on-s2 SUCCESS in 5h10"
    assert lines[6] == "Next finish: cnn-desert-reply__9203 in ~0h50"

    quiet = {**report, "flags": ["container not running: x Exited"], "changes": [], "pull": None,
             "status": {"running": []}, "next_finish": None,
             "host": {**summary, "inbox": {"pending": [], "active": []}}}
    text = box_status.format_brief(quiet)
    assert text.startswith(time.strftime("%Y-%m-%d"))
    assert "FLAGS: container not running: x Exited" in text
    assert "Lanes (0): idle" in text
    assert "Since last check (since 2026-11-08 16:00): no change" in text
    assert text.endswith("Next finish: nothing running")
    first = box_status.format_brief({**quiet, "changes": None, "last_check": None})
    assert "Since last check: no baseline yet (first run)" in first


def test_scrub_and_alias_validation():
    assert box_status.scrub("ssh: connect to host 203.0.113.7 port 2222: Connection refused") == \
        "ssh: connect to host <box> port <n>: Connection refused"
    assert box_status.scrub("rsync: failed to connect to 203.0.113.7 (203.0.113.7)") == \
        "rsync: failed to connect to <addr> (<addr>)"
    assert box_status.scrub("Total transferred file size: 1,234 bytes") == \
        "Total transferred file size: 1,234 bytes"
    assert box_status.check_alias("box-admin") == "box-admin"
    import pytest
    for bad in ("-oProxyCommand=x", "", "a b", "box;rm"):
        with pytest.raises(SystemExit):
            box_status.check_alias(bad)
