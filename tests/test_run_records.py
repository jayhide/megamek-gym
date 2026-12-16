"""Unit tests for megamek_gym.run_records (run.json experiment records)."""

import json
import os
import socket
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace


from megamek_gym import run_records
from megamek_gym.run_records import (
    append_eval_record,
    collect_git,
    create_record,
    finalize_record,
    find_run_dir_for_checkpoint,
    git_info,
    infer_status,
    is_pid_alive,
    iter_records,
    iter_run_dirs,
    load_eval_records,
    load_record,
    metrics_from_checkpoint,
    queue_info_from_env,
    update_record,
)

REPO_ROOT = Path(__file__).resolve().parent.parent

# A pid that cannot exist (beyond Linux's default pid_max of 2^22)
DEAD_PID = 2**30


def make_cfg(**kwargs):
    defaults = dict(exp_name="test-exp", seed=42, total_timesteps=1000)
    defaults.update(kwargs)
    return SimpleNamespace(**defaults)


def make_run(tmp_path, name="test-exp__42__20260810_120000", **create_kwargs):
    run_dir = tmp_path / "runs" / name
    run_dir.mkdir(parents=True)
    record = create_record(run_dir, make_cfg(), argv=["train_ppo.py"], **create_kwargs)
    assert record is not None
    return run_dir


class TestRecordIO:
    def test_create_load_roundtrip(self, tmp_path):
        run_dir = make_run(tmp_path, cli_overrides={"num_envs": 2},
                           git={"megamek_gym": None, "megamek": None})
        record = load_record(run_dir)
        assert record["schema_version"] == 1
        assert record["run_name"] == "test-exp__42__20260810_120000"
        assert record["exp_name"] == "test-exp"
        assert record["seed"] == 42
        assert record["status"] == "running"
        assert record["pid"] == os.getpid()
        assert record["hostname"] == socket.gethostname()
        assert record["command"] == ["train_ppo.py"]
        assert record["cli_overrides"] == {"num_envs": 2}
        assert record["progress"]["total_timesteps"] == 1000
        assert record["metrics"] is None
        assert len(record["sessions"]) == 1
        assert record["backfilled"] is False

    def test_update_merges_progress_and_metrics(self, tmp_path):
        run_dir = make_run(tmp_path)
        update_record(run_dir, progress={"global_step": 500},
                      metrics={"total_games": 10, "win_rate": 60.0})
        update_record(run_dir, metrics={"total_games": 20})
        record = load_record(run_dir)
        assert record["progress"]["global_step"] == 500
        assert record["progress"]["total_timesteps"] == 1000  # preserved
        assert record["metrics"]["total_games"] == 20  # overwritten
        assert record["metrics"]["win_rate"] == 60.0  # preserved
        assert record["updated_at"] is not None

    def test_finalize_sets_status_and_closes_session(self, tmp_path):
        run_dir = make_run(tmp_path)
        finalize_record(run_dir, "completed", metrics={"total_games": 5})
        record = load_record(run_dir)
        assert record["status"] == "completed"
        assert record["ended_at"] is not None
        assert record["sessions"][-1]["ended_at"] is not None
        assert record["sessions"][-1]["exit"] == "completed"
        assert record["metrics"]["total_games"] == 5

    def test_finalize_crashed_records_error(self, tmp_path):
        run_dir = make_run(tmp_path)
        finalize_record(run_dir, "crashed", error="Traceback: boom")
        record = load_record(run_dir)
        assert record["status"] == "crashed"
        assert record["error"] == "Traceback: boom"

    def test_atomic_write_leaves_no_tmp(self, tmp_path):
        run_dir = make_run(tmp_path)
        update_record(run_dir, progress={"global_step": 1})
        assert not list(run_dir.glob("*.tmp"))

    def test_corrupt_record_returns_none(self, tmp_path, capsys):
        run_dir = tmp_path / "bad-run"
        run_dir.mkdir()
        (run_dir / "run.json").write_text("{not json")
        assert load_record(run_dir) is None

    def test_missing_record_returns_none(self, tmp_path):
        assert load_record(tmp_path) is None

    def test_update_missing_record_is_noop(self, tmp_path):
        update_record(tmp_path, progress={"global_step": 1})  # must not raise
        assert load_record(tmp_path) is None


class TestResume:
    def test_resume_appends_session_and_preserves_created_at(self, tmp_path):
        run_dir = make_run(tmp_path)
        original = load_record(run_dir)
        finalize_record(run_dir, "aborted")

        resume_info = {"from_checkpoint": "x/latest.pt", "from_run": run_dir.name,
                       "at_global_step": 500}
        create_record(run_dir, make_cfg(), argv=["train_ppo.py", "--resume"],
                      resume_info=resume_info)
        record = load_record(run_dir)
        assert record["created_at"] == original["created_at"]
        assert record["status"] == "running"
        assert record["ended_at"] is None
        assert record["resume"] == resume_info
        assert len(record["sessions"]) == 2
        assert record["sessions"][-1]["start_step"] == 500
        assert record["command"] == ["train_ppo.py"]  # original launch preserved


class TestGit:
    def test_git_info_on_real_repo(self):
        info = git_info(REPO_ROOT)
        assert info is not None
        assert len(info["commit"]) == 40
        assert isinstance(info["dirty"], bool)
        assert isinstance(info["branch"], str)

    def test_git_info_on_non_repo(self, tmp_path):
        assert git_info(tmp_path) is None

    def test_git_info_on_missing_dir(self, tmp_path):
        assert git_info(tmp_path / "nope") is None

    def test_pathfind_info_names_the_form(self, monkeypatch):
        import megamek_gym.sim.movement as mv
        from megamek_gym.run_records import pathfind_info
        monkeypatch.setattr(mv, "_pathfind", None)
        info = pathfind_info()
        assert info["form"] == "python" and info["reason"]
        monkeypatch.setattr(mv, "PATHFIND_STATUS", {"form": "compiled", "reason": "built"})
        monkeypatch.setattr(mv, "_pathfind", object())
        assert pathfind_info()["form"] == "compiled"
        json.dumps(pathfind_info())

    def test_collect_git_shape(self, tmp_path):
        git = collect_git(str(tmp_path))
        assert git["megamek_gym"] is not None
        assert git["megamek"] is None  # tmp_path is not a repo


class TestStatusInference:
    def test_alive_pid_stays_running(self, tmp_path):
        run_dir = make_run(tmp_path)  # pid = this test process
        assert infer_status(load_record(run_dir)) == "running"

    def test_dead_pid_infers_crashed(self, tmp_path):
        run_dir = make_run(tmp_path)
        update_record(run_dir, pid=DEAD_PID)
        assert infer_status(load_record(run_dir)) == "crashed?"

    def test_other_host_stale_infers_crashed(self, tmp_path):
        run_dir = make_run(tmp_path)
        stale = (datetime.now().astimezone() - timedelta(hours=7)).isoformat(timespec="seconds")
        record = load_record(run_dir)
        record["hostname"] = "some-other-host"
        record["updated_at"] = stale
        assert infer_status(record) == "crashed?"

    def test_other_host_fresh_stays_running(self, tmp_path):
        run_dir = make_run(tmp_path)
        record = load_record(run_dir)
        record["hostname"] = "some-other-host"
        assert infer_status(record) == "running"

    def test_final_statuses_never_reinterpreted(self, tmp_path):
        run_dir = make_run(tmp_path)
        update_record(run_dir, pid=DEAD_PID)
        finalize_record(run_dir, "completed")
        assert infer_status(load_record(run_dir)) == "completed"

    def test_is_pid_alive(self):
        assert is_pid_alive(os.getpid())
        assert not is_pid_alive(DEAD_PID)
        assert not is_pid_alive(None)


class TestDiscovery:
    def test_iter_run_dirs_skips_queue_and_junk(self, tmp_path):
        runs = tmp_path / "runs"
        make_run(tmp_path, name="a__1__20260810_120000")
        (runs / "queue__20260810_120000").mkdir()
        (runs / "random-junk").mkdir()  # no config.yaml or run.json
        (runs / "old-run").mkdir()
        (runs / "old-run" / "config.yaml").write_text("exp_name: old\n")
        dirs = [d.name for d in iter_run_dirs(runs)]
        assert dirs == ["a__1__20260810_120000", "old-run"]

    def test_iter_records_attaches_run_dir(self, tmp_path):
        make_run(tmp_path, name="a__1__20260810_120000")
        records = iter_records(tmp_path / "runs")
        assert len(records) == 1
        assert records[0]["run_dir"].endswith("a__1__20260810_120000")

    def test_iter_run_dirs_missing_root(self, tmp_path):
        assert iter_run_dirs(tmp_path / "nope") == []


class TestEvalRecords:
    def test_append_and_load(self, tmp_path):
        run_dir = make_run(tmp_path)
        path = append_eval_record(run_dir, {"summary": {"win_rate": 90.0}})
        assert path.exists()
        assert path.parent.name == "evals"
        records = load_eval_records(run_dir)
        assert len(records) == 1
        assert records[0]["summary"]["win_rate"] == 90.0

    def test_unique_filenames_same_second(self, tmp_path):
        run_dir = make_run(tmp_path)
        p1 = append_eval_record(run_dir, {"n": 1})
        p2 = append_eval_record(run_dir, {"n": 2})
        assert p1 != p2
        assert len(load_eval_records(run_dir)) == 2

    def test_load_empty(self, tmp_path):
        run_dir = make_run(tmp_path)
        assert load_eval_records(run_dir) == []


class TestFindRunDir:
    def test_path_shape(self, tmp_path):
        run_dir = make_run(tmp_path)
        ckpt = run_dir / "checkpoints" / "latest.pt"
        ckpt.parent.mkdir()
        ckpt.write_bytes(b"")
        assert find_run_dir_for_checkpoint(ckpt) == run_dir.resolve()

    def test_run_name_fallback(self, tmp_path):
        run_dir = make_run(tmp_path)
        orphan = tmp_path / "copied.pt"
        orphan.write_bytes(b"")
        found = find_run_dir_for_checkpoint(
            orphan, {"run_name": run_dir.name}, runs_root=tmp_path / "runs")
        assert found == tmp_path / "runs" / run_dir.name

    def test_orphan_returns_none(self, tmp_path):
        orphan = tmp_path / "copied.pt"
        orphan.write_bytes(b"")
        assert find_run_dir_for_checkpoint(
            orphan, {"run_name": "nope"}, runs_root=tmp_path / "runs") is None


class TestHelpers:
    def test_metrics_from_checkpoint(self):
        ckpt = {"total_games": 100, "total_wins": 60, "total_losses": 35,
                "total_draws": 5, "total_crashes": 0, "total_early_terms": 0,
                "rolling_outcomes": [1] * 40 + [0] * 10}
        m = metrics_from_checkpoint(ckpt)
        assert m["win_rate"] == 60.0
        assert m["rolling_win_pct"] == 80.0

    def test_metrics_zero_games_and_short_rolling(self):
        m = metrics_from_checkpoint({"rolling_outcomes": [1, 0]})
        assert m["win_rate"] is None
        assert m["rolling_win_pct"] is None

    def test_queue_info_from_env(self, monkeypatch):
        monkeypatch.delenv("MEGAMEK_QUEUE_DIR", raising=False)
        assert queue_info_from_env() is None
        monkeypatch.setenv("MEGAMEK_QUEUE_DIR", "runs/queue__x")
        monkeypatch.setenv("MEGAMEK_QUEUE_NAME", "lr-high")
        monkeypatch.setenv("MEGAMEK_QUEUE_INDEX", "3")
        assert queue_info_from_env() == {
            "queue_dir": "runs/queue__x", "name": "lr-high", "index": 3, "log_file": None}
        monkeypatch.setenv("MEGAMEK_QUEUE_LOG", "runs/queue__x/logs/03_lr-high.log")
        assert queue_info_from_env()["log_file"] == "runs/queue__x/logs/03_lr-high.log"


class TestLiveProgress:
    def test_num_updates_for(self):
        class Cfg:
            num_envs, num_steps, total_timesteps = 8, 256, 3_000_000
        assert run_records.num_updates_for(Cfg()) == 3_000_000 // 2048
        assert run_records.num_updates_for(object()) is None

    def test_live_progress_eta_and_pct(self):
        p = run_records.live_progress(global_step=2048 * 10, update=10, num_updates=40,
                                      start_update=1, elapsed=100.0, sps=204,
                                      update_seconds=10.0)
        assert p["pct"] == 25.0
        assert p["eta_seconds"] == 300.0  # 10 s/update x 30 remaining
        assert p["update_seconds"] == 10.0
        assert p["last_update_at"]
        # resumed session: only the updates of this session count toward the rate
        p = run_records.live_progress(global_step=0, update=30, num_updates=40,
                                      start_update=21, elapsed=100.0, sps=0,
                                      update_seconds=10.0)
        assert p["eta_seconds"] == 100.0

    def test_create_record_stores_num_updates(self, tmp_path):
        cfg = make_cfg(num_envs=4, num_steps=64, total_timesteps=2560)
        record = run_records.create_record(tmp_path, cfg)
        assert record["progress"]["num_updates"] == 10

    def test_heartbeat_age_and_stall(self, tmp_path):
        record = {"progress": {"last_update_at": run_records.now_iso(), "update_seconds": 30.0}}
        assert run_records.heartbeat_age_seconds(record) < 5
        assert not run_records.is_stalled(record)
        old = (datetime.now().astimezone() - timedelta(minutes=20)).isoformat(timespec="seconds")
        record = {"progress": {"last_update_at": old, "update_seconds": 30.0}}
        assert run_records.is_stalled(record)
        # a slow run (10-minute updates) is not stalled after 20 minutes
        record = {"progress": {"last_update_at": old, "update_seconds": 600.0}}
        assert not run_records.is_stalled(record)
        assert not run_records.is_stalled({"progress": {}})


class TestQueueState:
    def test_live_queue_discovery(self, tmp_path):
        import os
        import socket
        import yaml
        root = tmp_path / "runs"
        live = root / "queue__live"
        dead = root / "queue__dead"
        done = root / "queue__done"
        legacy = root / "queue__legacy"
        for d in (live, dead, done, legacy):
            d.mkdir(parents=True)
        host = socket.gethostname()
        (live / "queue_state.yaml").write_text(yaml.safe_dump(
            {"status": "running", "pid": os.getpid(), "hostname": host}))
        (dead / "queue_state.yaml").write_text(yaml.safe_dump(
            {"status": "running", "pid": 2**30, "hostname": host}))
        (done / "queue_state.yaml").write_text(yaml.safe_dump(
            {"status": "finished", "pid": os.getpid(), "hostname": host}))
        (legacy / "queue_state.yaml").write_text(yaml.safe_dump({"completed": []}))
        assert [q["queue_dir"] for q in run_records.iter_live_queues(root)] == [str(live)]
        assert run_records.load_queue_state(root / "missing") is None

    def test_daemon_state_lists_pending(self, tmp_path):
        import yaml
        inbox = tmp_path / "inbox"
        inbox.mkdir()
        assert run_records.load_daemon_state(inbox) is None
        (inbox / "daemon.yaml").write_text(yaml.safe_dump({"pid": 1, "status": "running"}))
        (inbox / "20-b.yaml").write_text("runs: []")
        (inbox / "10-a.yaml").write_text("runs: []")
        (inbox / "active").mkdir()
        (inbox / "active" / "x.yaml").write_text("runs: []")
        state = run_records.load_daemon_state(inbox)
        assert state["pending"] == ["10-a.yaml", "20-b.yaml"]
        assert state["inbox"] == str(inbox)


class TestScalarWindow:
    def test_window_mean_last_and_count(self):
        w = run_records.ScalarWindow(window=3)
        for u, v in enumerate([1.0, 2.0, 3.0, 4.0, 5.0], start=1):
            w.add("losses/aux_acc", v, u)
        s = w.summary()
        assert s["window"] == 3
        assert s["scalars"] == {"losses/aux_acc": {"mean": 4.0, "last": 5.0, "n": 3, "last_update": 5}}

    def test_untracked_tags_and_non_finite_skipped(self):
        w = run_records.ScalarWindow()
        w.add("charts/SPS", 100.0, 1)            # not a summary tag
        w.add("losses/explained_variance", float("nan"), 1)
        w.add("losses/explained_variance", None, 2)
        assert w.summary()["scalars"] == {}
        w.add("losses/explained_variance", 0.25, 3)
        assert w.summary()["scalars"]["losses/explained_variance"]["n"] == 1

    def test_numpy_scalars_accepted_and_json_safe(self, tmp_path):
        import numpy as np
        w = run_records.ScalarWindow()
        w.add("charts/pred_reply_acc", np.float32(0.5), 1)
        w.add("charts/pred_reply_acc", np.float64(0.75), 2)
        run_dir = make_run(tmp_path)
        run_records.update_record(run_dir, scalar_summary=w.summary())
        rec = load_record(run_dir)
        assert rec["scalar_summary"]["scalars"]["charts/pred_reply_acc"]["mean"] == 0.625

    def test_heartbeat_tags_cover_close_out_scalars(self):
        assert {"losses/aux_acc", "charts/pred_reply_acc"} <= set(run_records.SUMMARY_SCALARS)
        assert run_records.SUMMARY_SCALAR_WINDOW == 20


def test_create_run_dir_is_exclusive_and_keeps_the_name_format(tmp_path):
    """Review 2 of the workstation jobs, finding 5: two lanes admitted in the
    same second must not share a run dir. The name keeps its format
    (``<exp>__<seed>__%Y%m%d_%H%M%S``: experiments.py and
    tools/analysis/budget_screen.py parse it); a taken second waits for the
    next one."""
    import re
    import time as _time
    now = [_time.mktime((2026, 12, 15, 10, 0, 0, 0, 0, -1)) + 0.4]
    slept = []

    def sleep(s):
        slept.append(s)
        now[0] += s
    first = run_records.create_run_dir("exp__1", runs_root=tmp_path, clock=lambda: now[0], sleep=sleep)
    second = run_records.create_run_dir("exp__1", runs_root=tmp_path, clock=lambda: now[0], sleep=sleep)
    assert first == "exp__1__20261215_100000" and second == "exp__1__20261215_100001"
    assert (tmp_path / first).is_dir() and (tmp_path / second).is_dir() and len(slept) == 1
    assert re.fullmatch(r"exp__1__\d{8}_\d{6}", second)
    text = (Path(__file__).resolve().parents[1] / "train_ppo.py").read_text()
    assert 'run_records.create_run_dir(f"{cfg.exp_name}__{cfg.seed}")' in text
