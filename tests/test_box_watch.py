"""box_watch.py: snapshots of a runs/ tree, the event lines between two of them,
idle / failure / heartbeat views, the saved baseline across restarts, and the
--until-idle / --until-event exits."""
import json
from datetime import datetime, timedelta

import yaml

import box_watch

NOW = datetime(2026, 11, 10, 20, 0, 0).astimezone()


def iso(dt):
    return dt.isoformat(timespec="seconds")


def write_run(root, name, status="running", *, heartbeat=None, update=100, num_updates=616,
              update_seconds=38.5, win_rate=None, elapsed=None, error=None, queue_name=None,
              created=None, ended=None):
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    hb = iso(heartbeat or NOW)
    record = {
        "status": status, "hostname": "ax-remote", "created_at": iso(created or NOW - timedelta(hours=5)),
        "updated_at": hb, "ended_at": iso(ended) if ended else None,
        "queue": {"name": queue_name or name.split("__")[0], "queue_dir": "runs/queue__x", "index": 0},
        "progress": {"update": update, "num_updates": num_updates,
                     "pct": round(100.0 * update / num_updates, 2),
                     "eta_seconds": (num_updates - update) * update_seconds,
                     "sps": 160, "update_seconds": update_seconds, "last_update_at": hb},
        "metrics": {"sps": 160, "win_rate": win_rate, "rolling_win_pct": 36.0,
                    "elapsed_seconds": elapsed} if (win_rate is not None or elapsed) else None,
    }
    if error:
        record["error"] = error
    (d / "run.json").write_text(json.dumps(record))
    return d


def write_queue(root, name, status="running", lanes=(), completed=()):
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    state = {"status": status, "hostname": "ax-remote", "pid": 1, "parallel": 8,
             "lanes": [dict(l) for l in lanes], "completed": [dict(c) for c in completed]}
    (d / "queue_state.yaml").write_text(yaml.safe_dump(state))
    return d


def make_inbox(root, pending=(), active=(), done=(), failed=()):
    inbox = root / "queue_inbox"
    for bucket in ("active", "done", "failed"):
        (inbox / bucket).mkdir(parents=True, exist_ok=True)
    (inbox / "daemon.yaml").write_text("status: running\n")
    for n in pending:
        (inbox / n).write_text("runs: []\n")
    for bucket, names in (("active", active), ("done", done), ("failed", failed)):
        for n in names:
            (inbox / bucket / n).write_text("runs: []\n")
    return inbox


def write_marker(root, age_minutes):
    (root / box_watch.SYNC_MARKER).write_text(
        json.dumps({"at": iso(NOW - timedelta(minutes=age_minutes))}))


def snap(root, now=NOW):
    return box_watch.snapshot(root, now=now)


def diff(root, before, now=NOW, **kw):
    return box_watch.diff_snapshots(before, snap(root, now=now), **kw)


# Stall detection compares heartbeats with the wall clock (run_records.is_stalled),
# so the stall tests snapshot at the real "now" rather than the fixed NOW.
LIVE = None


class TestRunEvents:
    def test_quiet_tree_emits_nothing(self, tmp_path):
        write_run(tmp_path, "a__1__20261110_000000")
        make_inbox(tmp_path, active=["60-x.yaml"])
        before = snap(tmp_path)
        write_run(tmp_path, "a__1__20261110_000000", update=101)  # heartbeat only
        assert diff(tmp_path, before) == []

    def test_completion_line_carries_wall_time_sps_and_win_rate(self, tmp_path):
        write_run(tmp_path, "a__1__20261110_000000")
        before = snap(tmp_path)
        write_run(tmp_path, "a__1__20261110_000000", status="completed", update=616,
                  win_rate=26.8, elapsed=18710.4, ended=NOW)
        lines = diff(tmp_path, before)
        assert lines == ["finished: a__1__20261110_000000 completed in 5h11 | sps 160 | win 26.8% | rolling 36.0%"]
        # a final status is reported once
        assert diff(tmp_path, snap(tmp_path)) == []

    def test_crash_line_has_progress_and_error(self, tmp_path):
        write_run(tmp_path, "a__1__20261110_000000")
        before = snap(tmp_path)
        write_run(tmp_path, "a__1__20261110_000000", status="crashed", update=270,
                  error="RuntimeError: boom\n  trace", created=NOW - timedelta(hours=2, minutes=3), ended=NOW)
        lines = diff(tmp_path, before)
        assert lines == ["crashed: a__1__20261110_000000 after 2h03 at 43.83% | RuntimeError: boom"]

    def test_aborted_is_reported(self, tmp_path):
        write_run(tmp_path, "a__1__20261110_000000")
        before = snap(tmp_path)
        write_run(tmp_path, "a__1__20261110_000000", status="aborted", elapsed=100, win_rate=1.0)
        assert diff(tmp_path, before)[0].startswith("aborted: a__1__20261110_000000 after 0h01")

    def test_new_eval_and_oracle_records(self, tmp_path):
        d = write_run(tmp_path, "a__1__20261110_000000", status="completed")
        before = snap(tmp_path)
        (d / "evals").mkdir()
        (d / "evals" / "eval_20261110_155631.json").write_text("{}")
        (d / "oracle").mkdir()
        (d / "oracle" / "oracle_20261110_160000.json").write_text("{}")
        (d / "oracle" / "oracle_20261110_160000_decisions.jsonl").write_text("")
        assert diff(tmp_path, before) == [
            "eval: a__1__20261110_000000 eval_20261110_155631.json",
            "oracle: a__1__20261110_000000 oracle_20261110_160000.json",
        ]

    def test_stall_emitted_once_then_recovered(self, tmp_path):
        write_run(tmp_path, "a__1__20261110_000000", heartbeat=datetime.now().astimezone())
        before = snap(tmp_path, LIVE)
        stale = datetime.now().astimezone() - timedelta(minutes=25)
        write_run(tmp_path, "a__1__20261110_000000", heartbeat=stale, update=144)
        lines = diff(tmp_path, before, LIVE)
        assert lines == ["stalled: a__1__20261110_000000 heartbeat 25m old (update 144/616)"]
        mid = snap(tmp_path, LIVE)
        assert diff(tmp_path, mid, LIVE) == []  # still stalled: no repeat
        write_run(tmp_path, "a__1__20261110_000000", heartbeat=datetime.now().astimezone(), update=145)
        assert diff(tmp_path, mid, LIVE) == ["recovered: a__1__20261110_000000 heartbeat 0m old"]

    def test_a_stalled_run_that_finishes_is_not_recovered(self, tmp_path):
        stale = datetime.now().astimezone() - timedelta(hours=1)
        write_run(tmp_path, "a__1__20261110_000000", heartbeat=stale)
        before = snap(tmp_path, LIVE)
        assert before["runs"]["a__1__20261110_000000"]["stalled"]
        write_run(tmp_path, "a__1__20261110_000000", status="crashed", elapsed=10)
        lines = diff(tmp_path, before, LIVE)
        assert len(lines) == 1 and lines[0].startswith("crashed:")


class TestQueueAndInboxEvents:
    def test_lane_starts_and_non_train_completions(self, tmp_path):
        write_queue(tmp_path, "queue__20261110_182559")
        before = snap(tmp_path)
        write_queue(tmp_path, "queue__20261110_182559",
                    lanes=[{"index": 0, "name": "aux-s1", "kind": "train"},
                           {"index": 1, "name": "aux-s1/eval[1]", "kind": "eval"}],
                    completed=[{"index": 2, "name": "aux-s2", "status": "success", "duration_seconds": 18652.6},
                               {"index": 3, "name": "aux-s2/eval[1]", "status": "success",
                                "kind": "eval", "duration_seconds": 190},
                               {"index": 4, "name": "aux-s3", "status": "failed", "duration_seconds": 61.0},
                               {"index": 5, "name": "aux-s3/eval[1]", "status": "failed", "kind": "eval",
                                "skipped": "parent aux-s3 failed"}])
        assert diff(tmp_path, before) == [
            "lane: aux-s1 [train] started (queue__20261110_182559)",
            "lane: aux-s1/eval[1] [eval] started (queue__20261110_182559)",
            "queue: aux-s2/eval[1] [eval] SUCCESS in 0h03 (queue__20261110_182559)",
            "queue: aux-s3 [train] FAILED in 0h01 (queue__20261110_182559)",
            "queue: aux-s3/eval[1] [eval] FAILED -- parent aux-s3 failed (queue__20261110_182559)",
        ]

    def test_inbox_moves(self, tmp_path):
        make_inbox(tmp_path, pending=["60-x.yaml"])
        before = snap(tmp_path)
        inbox = tmp_path / "queue_inbox"
        (inbox / "60-x.yaml").rename(inbox / "active" / "60-x.yaml")
        assert diff(tmp_path, before) == ["inbox: 60-x.yaml -> active/"]
        mid = snap(tmp_path)
        (inbox / "active" / "60-x.yaml").rename(inbox / "failed" / "queue__x_60-x.yaml")
        assert diff(tmp_path, mid) == ["inbox: queue__x_60-x.yaml -> failed/"]

    def test_alert_file(self, tmp_path):
        before = snap(tmp_path)
        (tmp_path / "BOX_ALERT.txt").write_text("Fail event on /dev/md2:ax102-1\nmore\n")
        assert diff(tmp_path, before) == ["ALERT: Fail event on /dev/md2:ax102-1"]
        assert diff(tmp_path, snap(tmp_path)) == []


class TestSyncStaleness:
    def test_stale_pull_warns_once_and_clears(self, tmp_path):
        write_marker(tmp_path, 2)
        before = snap(tmp_path)
        write_marker(tmp_path, 47)
        lines = diff(tmp_path, before, sync_max_age=15 * 60)
        assert lines == ["sync: last pull 47m ago (limit 15m; stall detection paused until it is current)"]
        mid = snap(tmp_path)
        assert diff(tmp_path, mid, sync_max_age=15 * 60) == []
        write_marker(tmp_path, 1)
        assert diff(tmp_path, mid, sync_max_age=15 * 60) == ["sync: current again (1m ago)"]

    def test_stale_copy_pauses_stall_detection(self, tmp_path):
        live = datetime.now().astimezone()
        write_run(tmp_path, "a__1__20261110_000000", heartbeat=live)
        (tmp_path / box_watch.SYNC_MARKER).write_text(json.dumps({"at": iso(live)}))
        before = box_watch.snapshot(tmp_path, sync_max_age=900)
        # the copy goes stale (timer stopped) and with it every heartbeat
        write_run(tmp_path, "a__1__20261110_000000", heartbeat=live - timedelta(minutes=40))
        (tmp_path / box_watch.SYNC_MARKER).write_text(json.dumps({"at": iso(live - timedelta(minutes=40))}))
        cur = box_watch.snapshot(tmp_path, sync_max_age=900)
        lines = box_watch.diff_snapshots(before, cur, sync_max_age=900)
        assert len(lines) == 1 and lines[0].startswith("sync: last pull 40m ago")
        # the pull returns but the heartbeat is still old: now it is a real stall
        (tmp_path / box_watch.SYNC_MARKER).write_text(json.dumps({"at": iso(live)}))
        nxt = box_watch.snapshot(tmp_path, sync_max_age=900)
        assert box_watch.diff_snapshots(cur, nxt, sync_max_age=900) == [
            "sync: current again (0m ago)",
            "stalled: a__1__20261110_000000 heartbeat 40m old (update 100/616)"] or \
            box_watch.diff_snapshots(cur, nxt, sync_max_age=900) == [
            "stalled: a__1__20261110_000000 heartbeat 40m old (update 100/616)",
            "sync: current again (0m ago)"]

    def test_stale_copy_freezes_an_existing_stall_flag(self, tmp_path):
        # A record already flagged stalled (here an orphan: `running`, heartbeat
        # hours old) must not be "recovered" when the copy goes stale, nor
        # re-reported as stalled when the pull returns and nothing changed.
        live = datetime.now().astimezone()
        write_run(tmp_path, "orphan__1__20261110_000000", heartbeat=live - timedelta(hours=30))
        (tmp_path / box_watch.SYNC_MARKER).write_text(json.dumps({"at": iso(live)}))
        before = box_watch.snapshot(tmp_path, sync_max_age=900)
        assert before["runs"]["orphan__1__20261110_000000"]["stalled"]
        (tmp_path / box_watch.SYNC_MARKER).write_text(json.dumps({"at": iso(live - timedelta(minutes=40))}))
        cur = box_watch.snapshot(tmp_path, sync_max_age=900, prev=before)
        assert cur["runs"]["orphan__1__20261110_000000"]["stalled"]  # frozen, not cleared
        lines = box_watch.diff_snapshots(before, cur, sync_max_age=900)
        assert len(lines) == 1 and lines[0].startswith("sync: last pull 40m ago")
        (tmp_path / box_watch.SYNC_MARKER).write_text(json.dumps({"at": iso(live)}))
        nxt = box_watch.snapshot(tmp_path, sync_max_age=900, prev=cur)
        assert box_watch.diff_snapshots(cur, nxt, sync_max_age=900) == ["sync: current again (0m ago)"]
        # a run that was healthy before the stale spell and is old when it ends is a real stall
        write_run(tmp_path, "b__1__20261110_000000", heartbeat=live)
        base = box_watch.snapshot(tmp_path, sync_max_age=900, prev=nxt)
        (tmp_path / box_watch.SYNC_MARKER).write_text(json.dumps({"at": iso(live - timedelta(minutes=40))}))
        write_run(tmp_path, "b__1__20261110_000000", heartbeat=live - timedelta(minutes=40))
        stale = box_watch.snapshot(tmp_path, sync_max_age=900, prev=base)
        assert not stale["runs"]["b__1__20261110_000000"]["stalled"]
        (tmp_path / box_watch.SYNC_MARKER).write_text(json.dumps({"at": iso(live)}))
        back = box_watch.snapshot(tmp_path, sync_max_age=900, prev=stale)
        assert "stalled: b__1__20261110_000000 heartbeat 40m old (update 100/616)" in \
            box_watch.diff_snapshots(stale, back, sync_max_age=900)

    def test_no_marker_means_local_tree(self, tmp_path):
        assert snap(tmp_path)["sync_age"] is None
        assert diff(tmp_path, snap(tmp_path), sync_max_age=60) == []


class TestViews:
    def test_idle_and_heartbeat(self, tmp_path):
        make_inbox(tmp_path)
        write_queue(tmp_path, "queue__1", status="finished")
        s = snap(tmp_path)
        assert box_watch.is_idle(s)
        assert box_watch.heartbeat_line(s) == "ok 20:00 | lanes 0 | pending 0 | idle"

        write_run(tmp_path, "a__1__20261110_000000", update=600, update_seconds=10)
        write_run(tmp_path, "b__1__20261110_000000", update=100)
        write_queue(tmp_path, "queue__2", lanes=[{"index": 0, "name": "a"}, {"index": 1, "name": "b"}])
        make_inbox(tmp_path, pending=["70-y.yaml"], active=["60-x.yaml"])
        write_marker(tmp_path, 3)
        s = snap(tmp_path)
        assert not box_watch.is_idle(s)
        assert box_watch.live_lanes(s) == [("a", "train"), ("b", "train")]
        assert box_watch.heartbeat_line(s) == ("ok 20:00 | lanes 2 | pending 1 | "
                                               "next a__1__20261110_000000 in ~0h02 | last pull 3m ago")

    def test_failures_between(self, tmp_path):
        make_inbox(tmp_path)
        write_queue(tmp_path, "queue__1")
        before = snap(tmp_path)
        write_queue(tmp_path, "queue__1", completed=[
            {"index": 0, "name": "ok", "status": "success"},
            {"index": 1, "name": "bad", "status": "failed"},
            {"index": 2, "name": "bad/eval[1]", "status": "failed", "kind": "eval", "skipped": "parent failed"}])
        (tmp_path / "queue_inbox" / "failed" / "queue__1_60-x.yaml").write_text("")
        assert box_watch.failures_between(before, snap(tmp_path)) == [
            "bad failed", "bad/eval[1] failed", "queue__1_60-x.yaml"]


class TestMain:
    def test_until_idle_exits_zero_on_an_idle_tree(self, tmp_path, capsys):
        make_inbox(tmp_path)
        rc = box_watch.main(["--runs-root", str(tmp_path), "--until-idle", "--interval", "0.01"])
        assert rc == 0
        assert capsys.readouterr().out.strip() == "idle: all succeeded"
        assert (tmp_path / box_watch.STATE_NAME).exists()

    def test_until_idle_reports_failures_since_the_baseline(self, tmp_path, capsys):
        make_inbox(tmp_path, active=["60-x.yaml"])
        write_queue(tmp_path, "queue__1", lanes=[{"index": 0, "name": "bad"}])
        box_watch.save_state(snap(tmp_path), tmp_path / box_watch.STATE_NAME)
        # ... the queue failed and the daemon filed it while the watcher was not running
        write_queue(tmp_path, "queue__1", status="finished",
                    completed=[{"index": 0, "name": "bad", "status": "failed", "duration_seconds": 5}])
        (tmp_path / "queue_inbox" / "active" / "60-x.yaml").rename(
            tmp_path / "queue_inbox" / "failed" / "queue__1_60-x.yaml")
        rc = box_watch.main(["--runs-root", str(tmp_path), "--until-idle", "--interval", "0.01"])
        out = capsys.readouterr().out.splitlines()
        assert rc == 1
        assert out == ["queue: bad [train] FAILED in 0h00 (queue__1)",
                       "inbox: queue__1_60-x.yaml -> failed/",
                       "idle: failed bad failed, queue__1_60-x.yaml"]

    def test_until_idle_waits_while_the_copy_is_stale(self, tmp_path, capsys):
        make_inbox(tmp_path)
        (tmp_path / box_watch.SYNC_MARKER).write_text(
            json.dumps({"at": iso(datetime.now().astimezone() - timedelta(hours=2))}))
        rc = box_watch.main(["--runs-root", str(tmp_path), "--until-idle", "--interval", "0.01",
                             "--max-polls", "3", "--fresh"])
        assert rc == 0  # left by the poll cap, not by idle
        assert "idle:" not in capsys.readouterr().out

    def test_until_event_exits_after_first_event_and_resumes_from_state(self, tmp_path, capsys):
        write_run(tmp_path, "a__1__20261110_000000")
        make_inbox(tmp_path, active=["60-x.yaml"])
        root = str(tmp_path)
        # first start: baseline only, the poll cap ends it with nothing printed
        assert box_watch.main(["--runs-root", root, "--until-event", "--interval", "0.01", "--max-polls", "1"]) == 0
        assert capsys.readouterr().out == ""
        write_run(tmp_path, "a__1__20261110_000000", status="completed", win_rate=30.0, elapsed=3600)
        # re-armed later: the finish that happened in between is reported from the saved baseline
        assert box_watch.main(["--runs-root", root, "--until-event", "--interval", "0.01"]) == 0
        assert capsys.readouterr().out.splitlines() == [
            "finished: a__1__20261110_000000 completed in 1h00 | sps 160 | win 30.0% | rolling 36.0%"]
        # and not again on the next arm
        assert box_watch.main(["--runs-root", root, "--until-event", "--interval", "0.01", "--max-polls", "2"]) == 0
        assert capsys.readouterr().out == ""

    def test_fresh_ignores_the_saved_baseline(self, tmp_path, capsys):
        write_run(tmp_path, "a__1__20261110_000000")
        root = str(tmp_path)
        box_watch.main(["--runs-root", root, "--until-event", "--interval", "0.01", "--max-polls", "1"])
        write_run(tmp_path, "a__1__20261110_000000", status="completed", elapsed=5)
        box_watch.main(["--runs-root", root, "--fresh", "--until-event", "--interval", "0.01", "--max-polls", "1"])
        assert capsys.readouterr().out == ""

    def test_heartbeat_line_when_enabled(self, tmp_path, capsys):
        make_inbox(tmp_path, active=["60-x.yaml"])
        write_queue(tmp_path, "queue__1", lanes=[{"index": 0, "name": "a"}])
        rc = box_watch.main(["--runs-root", str(tmp_path), "--interval", "0.01", "--max-polls", "2",
                             "--heartbeat", "0.0000001"])
        assert rc == 0
        out = capsys.readouterr().out.splitlines()
        assert out and all(ln.startswith("ok ") and "lanes 1 | pending 0" in ln for ln in out)

    def test_corrupt_state_file_is_replaced(self, tmp_path, capsys):
        make_inbox(tmp_path)
        (tmp_path / box_watch.STATE_NAME).write_text("{not json")
        assert box_watch.main(["--runs-root", str(tmp_path), "--until-idle", "--interval", "0.01"]) == 0
        assert json.loads((tmp_path / box_watch.STATE_NAME).read_text())["runs"] == {}


class TestHostileRecords:
    """Everything under runs/ came from the box: a record must neither forge an
    event line nor stop the watch."""

    def test_remote_strings_cannot_forge_lines(self, tmp_path):
        write_queue(tmp_path, "queue__1")
        make_inbox(tmp_path)
        before = snap(tmp_path)
        write_queue(tmp_path, "queue__1",
                    lanes=[{"index": 0, "name": "x\nALERT: disk on fire\x1b[2J"}],
                    completed=[{"index": 1, "name": "y", "status": "failed", "kind": "eval",
                                "skipped": "\u202e" + "z" * 500 + "\nfinished: forged"}])
        (tmp_path / "queue_inbox" / "done" / "ok\nidle: all succeeded.yaml").write_text("")
        lines = diff(tmp_path, before)
        assert len(lines) == 3
        assert all("\n" not in ln and "\x1b" not in ln and "\u202e" not in ln and len(ln) <= 400
                   for ln in lines)
        assert lines[0] == "lane: x?ALERT: disk on fire?[2J [train] started (queue__1)"
        assert lines[1].startswith("queue: y [eval] FAILED -- ?zzz") and "finished: forged" not in lines[1]
        assert lines[2] == "inbox: ok?idle: all succeeded.yaml -> done/"

    def test_error_text_is_one_bounded_line(self, tmp_path):
        write_run(tmp_path, "a__1__20261110_000000")
        before = snap(tmp_path)
        write_run(tmp_path, "a__1__20261110_000000", status="crashed", elapsed=1,
                  error="\x07bad\tthing" + "!" * 300 + "\nsecond line")
        (line,) = diff(tmp_path, before)
        assert "second line" not in line and "\x07" not in line and "\t" not in line
        assert len(line) < 260

    def test_malformed_records_are_skipped_not_fatal(self, tmp_path, capsys):
        d = tmp_path / "bad__1__20261110_000000"
        d.mkdir()
        (d / "run.json").write_text(json.dumps({
            "status": ["running"], "progress": "nope", "metrics": {"elapsed_seconds": "x", "sps": True},
            "created_at": 5, "ended_at": None, "queue": 7, "error": {"a": 1}}))
        write_run(tmp_path, "good__1__20261110_000000")
        q = tmp_path / "queue__1"
        q.mkdir()
        (q / "queue_state.yaml").write_text(yaml.safe_dump({
            "status": 3, "lanes": "nope", "completed": [{"index": "zero", "name": "n", "status": None},
                                                         {"index": 1, "name": {"d": 1}, "status": 9,
                                                          "duration_seconds": "long"}]}))
        (tmp_path / "BOX_ALERT.txt").write_bytes(b"\xff\xfe raid \x00bad\n" + b"x" * 10000)
        before = snap(tmp_path)
        assert set(before["runs"]) == {"good__1__20261110_000000", "bad__1__20261110_000000"}
        assert before["runs"]["bad__1__20261110_000000"]["status"] is None
        assert before["queues"]["queue__1"]["completed"] == {
            "1": {"name": '{"d": 1}', "status": "9", "kind": "train", "duration": None, "skipped": ""}}
        assert before["alert"] == "\ufffd\ufffd raid ?bad"  # undecodable bytes replaced, NUL cleaned, one line
        assert box_watch.diff_snapshots({"runs": {}, "queues": {}, "inbox": {}}, before) == [
            "queue: n/a" if False else "queue: {\"d\": 1} [train] 9 in ? (queue__1)",
            "ALERT: " + before["alert"]]
        assert box_watch.heartbeat_line(before).startswith("ok ")
        assert "Traceback" not in capsys.readouterr().err
