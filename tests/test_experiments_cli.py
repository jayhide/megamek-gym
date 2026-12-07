"""Unit tests for experiments.py (list/show/compare/md/note/tag/backfill)."""

import json
from pathlib import Path

import pytest
import torch
import yaml

import experiments
from megamek_gym import run_records
from megamek_gym.run_records import config_diff


def make_run(tmp_path, name, *, config=None, status="completed", metrics=None,
             progress=None, notes="", tags=(), record_extra=None, no_record=False):
    """Build a synthetic run dir with config.yaml and (optionally) run.json."""
    run_dir = tmp_path / "runs" / name
    run_dir.mkdir(parents=True)
    cfg = {"exp_name": name.split("__")[0], "total_timesteps": 1000,
           "board": "16x17 BattleForce 2", "rl_unit": "Trebuchet TBT-5S"}
    cfg.update(config or {})
    (run_dir / "config.yaml").write_text(yaml.dump(cfg))
    if no_record:
        return run_dir
    parts = name.rsplit("__", 2)
    record = {
        "schema_version": 1,
        "run_name": name,
        "exp_name": parts[0],
        "seed": int(parts[1]) if len(parts) == 3 else None,
        "created_at": f"2026-08-{name[-2:] if name[-2:].isdigit() else '01'}T12:00:00+00:00",
        "updated_at": "2026-08-10T12:00:00+00:00",
        "ended_at": None,
        "status": status,
        "error": None,
        "hostname": "testhost",
        "pid": 1234,
        "command": ["train_ppo.py"],
        "cli_overrides": {},
        "config_path": "config.yaml",
        "git": {"megamek_gym": {"commit": "a" * 40, "dirty": True, "branch": "master"},
                "megamek": None},
        "queue": None,
        "resume": None,
        "sessions": [],
        "progress": {"global_step": 1000, "update": 10, "total_timesteps": 1000,
                     "last_checkpoint": None, "last_checkpoint_at": None,
                     **(progress or {})},
        "metrics": metrics,
        "notes": notes,
        "tags": list(tags),
        "backfilled": False,
    }
    record.update(record_extra or {})
    run_records.atomic_write_json(run_dir / "run.json", record)
    return run_dir


METRICS = {"total_games": 100, "total_wins": 90, "total_losses": 10, "total_draws": 0,
           "total_crashes": 0, "total_early_terms": 0, "win_rate": 90.0,
           "rolling_win_pct": 92.0, "sps": 200, "elapsed_seconds": 3600}


class TestList:
    def test_lists_and_sorts_newest_first(self, tmp_path, capsys):
        make_run(tmp_path, "a__1__20260801_120000", metrics=METRICS,
                 record_extra={"created_at": "2026-08-01T12:00:00+00:00"})
        make_run(tmp_path, "b__2__20260805_120000", metrics=METRICS,
                 record_extra={"created_at": "2026-08-05T12:00:00+00:00"})
        assert experiments.main(["list", "--runs-root", str(tmp_path / "runs")]) == 0
        out = capsys.readouterr().out
        assert out.index("b__2") < out.index("a__1")
        assert "90.0%" in out
        assert "aaaaaaa*" in out  # short git hash with dirty marker

    def test_filters(self, tmp_path, capsys):
        make_run(tmp_path, "alpha__1__20260801_120000", status="completed")
        make_run(tmp_path, "beta__2__20260801_120000", status="aborted")
        experiments.main(["list", "--runs-root", str(tmp_path / "runs"),
                          "--status", "aborted"])
        out = capsys.readouterr().out
        assert "beta__2" in out and "alpha__1" not in out

        experiments.main(["list", "--runs-root", str(tmp_path / "runs"),
                          "--exp", "alpha"])
        out = capsys.readouterr().out
        assert "alpha__1" in out and "beta__2" not in out

    def test_untracked_run_shown(self, tmp_path, capsys):
        make_run(tmp_path, "old-run__1__20260801_120000", no_record=True)
        experiments.main(["list", "--runs-root", str(tmp_path / "runs")])
        out = capsys.readouterr().out
        assert "old-run__1" in out and "untracked" in out

    def test_dead_running_shown_as_crashed(self, tmp_path, capsys):
        import socket
        make_run(tmp_path, "dead__1__20260801_120000", status="running",
                 record_extra={"hostname": socket.gethostname(), "pid": 2**30})
        experiments.main(["list", "--runs-root", str(tmp_path / "runs")])
        assert "crashed?" in capsys.readouterr().out

    def test_fix_status_persists(self, tmp_path, capsys):
        import socket
        run_dir = make_run(tmp_path, "dead__1__20260801_120000", status="running",
                           record_extra={"hostname": socket.gethostname(), "pid": 2**30})
        experiments.main(["list", "--runs-root", str(tmp_path / "runs"), "--fix-status"])
        record = run_records.load_record(run_dir)
        assert record["status"] == "crashed"

    def test_json_output(self, tmp_path, capsys):
        make_run(tmp_path, "a__1__20260801_120000", metrics=METRICS)
        experiments.main(["list", "--runs-root", str(tmp_path / "runs"), "--json"])
        data = json.loads(capsys.readouterr().out)
        assert data[0]["run_name"] == "a__1__20260801_120000"
        assert data[0]["effective_status"] == "completed"

    def test_default_command_is_list(self, tmp_path, capsys):
        make_run(tmp_path, "a__1__20260801_120000")
        assert experiments.main(["--runs-root", str(tmp_path / "runs")]) == 0
        assert "a__1" in capsys.readouterr().out


class TestResolveRuns:
    def test_name_glob_prefix(self, tmp_path):
        d1 = make_run(tmp_path, "cnn-a__1__20260801_120000")
        d2 = make_run(tmp_path, "cnn-b__2__20260801_120000")
        root = tmp_path / "runs"
        assert experiments.resolve_runs([d1.name], root) == [root / d1.name]
        assert experiments.resolve_runs(["cnn-*"], root) == [root / d1.name, root / d2.name]
        assert experiments.resolve_runs(["cnn-b"], root) == [root / d2.name]
        assert experiments.resolve_runs([str(d1)], root) == [d1]

    def test_no_match_warns(self, tmp_path, capsys):
        assert experiments.resolve_runs(["nope"], tmp_path / "runs") == []
        assert "no run matches" in capsys.readouterr().err

    def test_dedup(self, tmp_path):
        d1 = make_run(tmp_path, "cnn-a__1__20260801_120000")
        root = tmp_path / "runs"
        assert experiments.resolve_runs([d1.name, "cnn-*"], root) == [root / d1.name]


class TestShow:
    def test_show_full_record(self, tmp_path, capsys):
        run_dir = make_run(tmp_path, "a__1__20260801_120000", metrics=METRICS,
                           notes="hello", tags=["good"])
        run_records.append_eval_record(run_dir, {
            "created_at": "2026-08-10T12:00:00+00:00",
            "checkpoint": {"global_step": 1000},
            "args": {"deterministic": True, "label": "final"},
            "summary": {"episodes": 10, "win_rate": 80.0, "avg_return": 5.5},
        })
        experiments.main(["show", "a__1", "--runs-root", str(tmp_path / "runs")])
        out = capsys.readouterr().out
        assert "completed" in out
        assert "90.0%" in out
        assert "hello" in out
        assert "good" in out
        assert "80.0%" in out  # eval table
        assert "final" in out


    def test_show_scalar_summary(self, tmp_path, capsys):
        make_run(tmp_path, "a__1__20260801_120000", metrics=METRICS, record_extra={
            "scalar_summary": {"window": 20, "scalars": {
                "losses/aux_acc": {"mean": 0.5791, "last": 0.572, "n": 20, "last_update": 600},
                "charts/pred_reply_acc": {"mean": 0.25, "last": 0.3, "n": 4, "last_update": 4}}}})
        experiments.main(["show", "a__1", "--runs-root", str(tmp_path / "runs")])
        out = capsys.readouterr().out
        assert "mean of the last 20 updates" in out
        assert "losses/aux_acc: 0.5791  last 0.5720 @ update 600" in out
        assert "charts/pred_reply_acc: 0.2500  last 0.3000 @ update 4 (n=4)" in out


class TestCompare:
    def test_shared_setup_and_diff(self, tmp_path, capsys):
        make_run(tmp_path, "a__1__20260801_120000", metrics=METRICS,
                 config={"learning_rate": 0.001})
        make_run(tmp_path, "b__2__20260802_120000", metrics=METRICS,
                 config={"learning_rate": 0.0001})
        assert experiments.main(["compare", "a__1", "b__2",
                                 "--runs-root", str(tmp_path / "runs")]) == 0
        out = capsys.readouterr().out
        assert "Shared setup" in out
        assert "rl_unit: Trebuchet TBT-5S" in out  # same in both
        assert "learning_rate" in out  # differs
        assert "0.001" in out and "0.0001" in out
        assert "90.0%" in out  # results

    def test_compare_last_n(self, tmp_path, capsys):
        for i, day in enumerate(["01", "02", "03"]):
            make_run(tmp_path, f"r{i}__{i}__202608{day}_120000", metrics=METRICS,
                     record_extra={"created_at": f"2026-08-{day}T12:00:00+00:00"})
        experiments.main(["compare", "--last", "2",
                          "--runs-root", str(tmp_path / "runs")])
        out = capsys.readouterr().out
        assert "r2__" in out and "r1__" in out and "r0__" not in out

    def test_compare_needs_two(self, tmp_path, capsys):
        make_run(tmp_path, "a__1__20260801_120000")
        assert experiments.main(["compare", "a__1",
                                 "--runs-root", str(tmp_path / "runs")]) == 1


class TestMd:
    def test_md_table(self, tmp_path, capsys):
        make_run(tmp_path, "a__1__20260801_120000", metrics=METRICS,
                 config={"learning_rate": 0.001}, notes="baseline")
        make_run(tmp_path, "b__2__20260802_120000", metrics=METRICS,
                 config={"learning_rate": 0.0001})
        experiments.main(["md", "a__1", "b__2", "--runs-root", str(tmp_path / "runs")])
        out = capsys.readouterr().out
        lines = out.strip().splitlines()
        assert lines[0].startswith("| Run |")
        assert set(lines[1].replace("|", "").strip()) <= {"-", " "}
        assert all(line.startswith("|") and line.endswith("|") for line in lines)
        assert "learning_rate=0.001" in out
        assert "baseline" in out
        assert "| a__1 |" in out  # timestamp suffix dropped from display name

    def test_md_eval_columns(self, tmp_path, capsys):
        run_dir = make_run(tmp_path, "a__1__20260801_120000", metrics=METRICS)
        make_run(tmp_path, "b__2__20260802_120000", metrics=METRICS)
        run_records.append_eval_record(run_dir, {
            "summary": {"win_rate": 70.0, "avg_return": 3.2}})
        experiments.main(["md", "a__1", "b__2", "--eval",
                          "--runs-root", str(tmp_path / "runs")])
        out = capsys.readouterr().out
        assert "Eval Win%" in out
        assert "70.0%" in out
        assert "3.2" in out


class TestNoteTag:
    def test_note(self, tmp_path, capsys):
        run_dir = make_run(tmp_path, "a__1__20260801_120000")
        assert experiments.main(["note", "a__1", "try lower LR next",
                                 "--runs-root", str(tmp_path / "runs")]) == 0
        assert run_records.load_record(run_dir)["notes"] == "try lower LR next"

    def test_tag_add_remove(self, tmp_path):
        run_dir = make_run(tmp_path, "a__1__20260801_120000", tags=["stale"])
        experiments.main(["tag", "a__1", "+good", "best", "--rm", "stale",
                          "--runs-root", str(tmp_path / "runs")])
        assert run_records.load_record(run_dir)["tags"] == ["good", "best"]

    def test_ambiguous_run_errors(self, tmp_path, capsys):
        make_run(tmp_path, "a__1__20260801_120000")
        make_run(tmp_path, "a__2__20260802_120000")
        assert experiments.main(["note", "a__", "x",
                                 "--runs-root", str(tmp_path / "runs")]) == 1


class TestConfigDiff:
    def test_config_diff(self):
        diffs = config_diff([
            {"lr": 0.001, "board": "x", "envs": 8},
            {"lr": 0.0001, "board": "x", "envs": 8},
            {"lr": 0.001, "board": "x"},
        ])
        keys = [k for k, _ in diffs]
        assert keys == ["envs", "lr"]
        envs_vals = dict(diffs)["envs"]
        assert envs_vals == ["8", "8", "—"]


class TestBackfill:
    def _make_ckpt(self, run_dir, global_step, **counters):
        ckpt_dir = run_dir / "checkpoints"
        ckpt_dir.mkdir()
        ckpt = {"global_step": global_step, "update": 10,
                "total_games": 50, "total_wins": 30, "total_losses": 20,
                "total_draws": 0, "total_crashes": 0, "total_early_terms": 0,
                "rolling_outcomes": [1] * 30 + [0] * 20}
        ckpt.update(counters)
        torch.save(ckpt, ckpt_dir / "latest.pt")

    def test_classification(self, tmp_path):
        done = make_run(tmp_path, "done__1__20260801_120000", no_record=True)
        self._make_ckpt(done, 1000)
        partial = make_run(tmp_path, "part__2__20260801_120000", no_record=True)
        self._make_ckpt(partial, 400)
        stub = make_run(tmp_path, "stub__3__20260801_120000", no_record=True)

        assert experiments.main(["backfill", "--runs-root", str(tmp_path / "runs")]) == 0

        assert run_records.load_record(done)["status"] == "completed"
        assert run_records.load_record(partial)["status"] == "aborted"
        assert run_records.load_record(stub)["status"] == "crashed"

        record = run_records.load_record(done)
        assert record["backfilled"] is True
        assert record["seed"] == 1
        assert record["exp_name"] == "done"
        assert record["created_at"].startswith("2026-08-01T12:00:00")
        assert record["metrics"]["total_games"] == 50
        assert record["metrics"]["win_rate"] == 60.0
        assert record["metrics"]["rolling_win_pct"] == 60.0
        assert record["progress"]["global_step"] == 1000

    def test_final_checkpoint_boundary_counts_as_completed(self, tmp_path):
        # batch=100, num_updates=10, save_interval=4 → final checkpoint at update 8
        cfg = {"total_timesteps": 1000, "num_envs": 2, "num_steps": 50,
               "save_interval": 4}
        done = make_run(tmp_path, "edge__1__20260801_120000", no_record=True, config=cfg)
        ckpt_dir = done / "checkpoints"
        ckpt_dir.mkdir()
        torch.save({"global_step": 800, "update": 8, "rolling_outcomes": []},
                   ckpt_dir / "latest.pt")
        partial = make_run(tmp_path, "part__2__20260801_120000", no_record=True, config=cfg)
        ckpt_dir = partial / "checkpoints"
        ckpt_dir.mkdir()
        torch.save({"global_step": 400, "update": 4, "rolling_outcomes": []},
                   ckpt_dir / "latest.pt")

        experiments.main(["backfill", "--runs-root", str(tmp_path / "runs")])
        assert run_records.load_record(done)["status"] == "completed"
        assert run_records.load_record(partial)["status"] == "aborted"

    def test_idempotent_and_force(self, tmp_path, capsys):
        run_dir = make_run(tmp_path, "done__1__20260801_120000", no_record=True)
        self._make_ckpt(run_dir, 1000)
        experiments.main(["backfill", "--runs-root", str(tmp_path / "runs")])
        run_records.update_record(run_dir, notes="keep me")
        capsys.readouterr()
        experiments.main(["backfill", "--runs-root", str(tmp_path / "runs")])
        assert "skipped 1 existing" in capsys.readouterr().out
        assert run_records.load_record(run_dir)["notes"] == "keep me"
        experiments.main(["backfill", "--force", "--runs-root", str(tmp_path / "runs")])
        assert run_records.load_record(run_dir)["notes"] == ""

    def test_dry_run_writes_nothing(self, tmp_path, capsys):
        run_dir = make_run(tmp_path, "done__1__20260801_120000", no_record=True)
        self._make_ckpt(run_dir, 1000)
        experiments.main(["backfill", "--dry-run", "--runs-root", str(tmp_path / "runs")])
        assert "would write" in capsys.readouterr().out
        assert not (run_dir / "run.json").exists()

    def test_queue_patching(self, tmp_path):
        run_dir = make_run(tmp_path, "q__1__20260801_120000", no_record=True)
        self._make_ckpt(run_dir, 1000)
        queue_dir = tmp_path / "runs" / "queue__20260801_110000"
        queue_dir.mkdir()
        state = {"queue_file": "q.yaml", "completed": [
            {"index": 0, "name": "q-run", "config": "configs/q.yaml",
             "status": "success", "exit_code": 0, "duration_seconds": 123.4,
             "run_dir": str(run_dir), "stats": None},
        ]}
        (queue_dir / "queue_state.yaml").write_text(yaml.dump(state))

        experiments.main(["backfill", "--runs-root", str(tmp_path / "runs")])
        record = run_records.load_record(run_dir)
        assert record["queue"]["name"] == "q-run"
        assert record["queue"]["index"] == 0
        assert record["metrics"]["elapsed_seconds"] == 123.4

    def test_queue_failed_overrides_status(self, tmp_path):
        run_dir = make_run(tmp_path, "q__1__20260801_120000", no_record=True)
        self._make_ckpt(run_dir, 400)  # partial → would be "aborted"
        queue_dir = tmp_path / "runs" / "queue__20260801_110000"
        queue_dir.mkdir()
        state = {"completed": [
            {"index": 0, "name": "q-run", "status": "failed", "exit_code": 1,
             "duration_seconds": 10.0, "run_dir": str(run_dir)},
        ]}
        (queue_dir / "queue_state.yaml").write_text(yaml.dump(state))
        experiments.main(["backfill", "--runs-root", str(tmp_path / "runs")])
        assert run_records.load_record(run_dir)["status"] == "crashed"


# ---------------------------------------------------------------------------
# status / stop / wait
# ---------------------------------------------------------------------------

def _live_extra():
    import os
    import socket
    return {"hostname": socket.gethostname(), "pid": os.getpid()}


def make_live_run(tmp_path, name, **kw):
    progress = {"update": 120, "num_updates": 366, "pct": 32.8, "eta_seconds": 4320.0,
                "sps": 460, "update_seconds": 20.0,
                "last_update_at": run_records.now_iso()}
    progress.update(kw.pop("progress", {}))
    extra = {**_live_extra(), **kw.pop("record_extra", {})}
    return make_run(tmp_path, name, status="running", progress=progress,
                    metrics=kw.pop("metrics", METRICS), record_extra=extra, **kw)


def write_queue_state(tmp_path, name, **fields):
    qd = tmp_path / "runs" / name
    qd.mkdir(parents=True, exist_ok=True)
    qf = qd / "queue.yaml"
    qf.write_text(yaml.safe_dump({"runs": [{"name": "a", "config": "a.yaml"},
                                           {"name": "b", "config": "b.yaml"}]}))
    state = {"queue_file": str(qf), "parallel": 2, "status": "running",
             **_live_extra(), "lanes": [], "completed": []}
    state.update(fields)
    (qd / "queue_state.yaml").write_text(yaml.safe_dump(state))
    return qd


class TestStatus:
    def test_idle(self, tmp_path, capsys):
        make_run(tmp_path, "old__1__20260801_120000", metrics=METRICS)
        assert experiments.main(["status", "--runs-root", str(tmp_path / "runs"),
                                 "--inbox", str(tmp_path / "inbox")]) == 0
        out = capsys.readouterr().out
        assert "Nothing running." in out
        assert "Machine:" in out
        assert "old__1" not in out  # ended long ago -> not "recent"

    def test_running_run_row(self, tmp_path, capsys):
        make_live_run(tmp_path, "live__1__20260801_120000",
                      record_extra={"queue": {"queue_dir": "runs/queue__x", "name": "live",
                                              "index": 0, "log_file": "runs/queue__x/logs/00_live.log"}})
        experiments.main(["status", "--runs-root", str(tmp_path / "runs"),
                          "--inbox", str(tmp_path / "inbox")])
        out = capsys.readouterr().out
        assert "Running (1):" in out
        assert "120/366" in out and "32.8%" in out and "01:12:00" in out
        assert "92.0%" in out  # roll50 from metrics
        assert "runs/queue__x/logs/00_live.log" in out
        assert "STALLED" not in out

    def test_stalled_flag(self, tmp_path, capsys):
        from datetime import datetime, timedelta
        old = (datetime.now().astimezone() - timedelta(hours=1)).isoformat(timespec="seconds")
        make_live_run(tmp_path, "stuck__1__20260801_120000",
                      progress={"last_update_at": old, "update_seconds": 20.0})
        experiments.main(["status", "--runs-root", str(tmp_path / "runs"),
                          "--inbox", str(tmp_path / "inbox")])
        assert "STALLED?" in capsys.readouterr().out

    def test_recent_finished(self, tmp_path, capsys):
        make_run(tmp_path, "fresh__1__20260801_120000", metrics=METRICS,
                 record_extra={"ended_at": run_records.now_iso()})
        experiments.main(["status", "--runs-root", str(tmp_path / "runs"),
                          "--inbox", str(tmp_path / "inbox")])
        out = capsys.readouterr().out
        assert "Finished in the last 6h (1):" in out and "fresh__1" in out

    def test_live_queue_and_daemon(self, tmp_path, capsys):
        import os
        qd = write_queue_state(
            tmp_path, "queue__live",
            lanes=[{"index": 1, "name": "b", "pid": 999, "log_file": "l.log"}],
            completed=[{"index": 0, "name": "a", "status": "success"}])
        write_queue_state(tmp_path, "queue__dead", pid=2**30)
        inbox = tmp_path / "inbox"
        inbox.mkdir()
        (inbox / "daemon.yaml").write_text(yaml.safe_dump(
            {"pid": os.getpid(), "status": "running", "parallel": 2,
             **_live_extra(), "current": {"file": "10-x.yaml", "queue_dir": str(qd)}}))
        (inbox / "20-next.yaml").write_text("runs: []")
        experiments.main(["status", "--runs-root", str(tmp_path / "runs"),
                          "--inbox", str(inbox)])
        out = capsys.readouterr().out
        assert "Inbox daemon" in out and "live" in out and "1 pending" in out
        assert "pending: 20-next.yaml" in out
        assert "Live queues (1):" in out
        assert f"{qd}: 1/2 done, 1 lane(s) running" in out
        assert "lane 1: b (pid 999, log l.log)" in out
        assert "queue__dead" not in out

    def test_json(self, tmp_path, capsys):
        make_live_run(tmp_path, "live__1__20260801_120000")
        experiments.main(["status", "--runs-root", str(tmp_path / "runs"),
                          "--inbox", str(tmp_path / "inbox"), "--json"])
        data = json.loads(capsys.readouterr().out)
        assert data["running"][0]["run"] == "live__1__20260801_120000"
        assert data["running"][0]["progress"]["eta_seconds"] == 4320.0
        assert data["queues"] == [] and data["daemon"] is None


class TestStop:
    def test_stop_run_sends_sigint(self, tmp_path, monkeypatch, capsys):
        import os
        import signal
        make_live_run(tmp_path, "live__1__20260801_120000")
        sent = []
        monkeypatch.setattr(os, "kill", lambda pid, sig: sig and sent.append((pid, sig)))
        assert experiments.main(["stop", "live", "--runs-root", str(tmp_path / "runs")]) == 0
        assert sent == [(os.getpid(), signal.SIGINT)]
        assert "aborted" in capsys.readouterr().out

    def test_stop_run_force_sends_sigkill(self, tmp_path, monkeypatch):
        import os
        import signal
        make_live_run(tmp_path, "live__1__20260801_120000")
        sent = []
        monkeypatch.setattr(os, "kill", lambda pid, sig: sig and sent.append((pid, sig)))
        experiments.main(["stop", "live", "--force", "--runs-root", str(tmp_path / "runs")])
        assert sent == [(os.getpid(), signal.SIGKILL)]

    def test_stop_not_running(self, tmp_path, capsys):
        make_run(tmp_path, "done__1__20260801_120000")
        assert experiments.main(["stop", "done", "--runs-root", str(tmp_path / "runs")]) == 1
        assert "not running" in capsys.readouterr().out

    def test_stop_unknown(self, tmp_path, capsys):
        assert experiments.main(["stop", "nope", "--runs-root", str(tmp_path / "runs")]) == 1

    def test_stop_queue_escalation(self, tmp_path, monkeypatch):
        import os
        import signal
        qd = write_queue_state(tmp_path, "queue__live")
        sent = []
        monkeypatch.setattr(os, "kill", lambda pid, sig: sig and sent.append(sig))
        monkeypatch.setattr(experiments.time, "sleep", lambda s: None)
        root = ["--runs-root", str(tmp_path / "runs")]
        assert experiments.main(["stop", str(qd), "--drain", *root]) == 0
        assert sent == [signal.SIGINT]
        sent.clear()
        assert experiments.main(["stop", "queue__live", *root]) == 0   # bare name resolves too
        assert sent == [signal.SIGINT] * 2
        sent.clear()
        assert experiments.main(["stop", str(qd), "--force", *root]) == 0
        assert sent == [signal.SIGINT] * 3

    def test_stop_finished_queue(self, tmp_path, capsys):
        qd = write_queue_state(tmp_path, "queue__old", status="finished")
        assert experiments.main(["stop", str(qd), "--runs-root", str(tmp_path / "runs")]) == 1
        assert "not running" in capsys.readouterr().out

    def test_stop_daemon_by_dir_and_keyword(self, tmp_path, monkeypatch):
        import os
        import signal
        inbox = tmp_path / "inbox"
        inbox.mkdir()
        (inbox / "daemon.yaml").write_text(yaml.safe_dump(
            {"status": "running", **_live_extra()}))
        sent = []
        monkeypatch.setattr(os, "kill", lambda pid, sig: sig and sent.append(sig))
        monkeypatch.setattr(experiments.time, "sleep", lambda s: None)
        root = ["--runs-root", str(tmp_path / "runs")]
        assert experiments.main(["stop", str(inbox), "--drain", *root]) == 0
        assert sent == [signal.SIGINT]
        sent.clear()
        assert experiments.main(["stop", "inbox", "--inbox", str(inbox), *root]) == 0
        assert sent == [signal.SIGINT] * 2


class TestWait:
    def test_returns_immediately_when_idle(self, tmp_path, capsys):
        make_run(tmp_path, "done__1__20260801_120000", metrics=METRICS)
        assert experiments.main(["wait", "--runs-root", str(tmp_path / "runs"),
                                 "--inbox", str(tmp_path / "inbox")]) == 0
        assert "done after" in capsys.readouterr().out

    def test_timeout_exit_code(self, tmp_path, capsys):
        make_live_run(tmp_path, "live__1__20260801_120000")
        rc = experiments.main(["wait", "--runs-root", str(tmp_path / "runs"),
                               "--inbox", str(tmp_path / "inbox"),
                               "--timeout", "0.3", "--poll", "0.05", "--report", "0.05"])
        assert rc == 2
        out = capsys.readouterr().out
        assert "timeout" in out and "live__1__20260801_120000" in out
        assert "120/366" in out  # --report progress line

    def test_target_finishes_during_wait(self, tmp_path, monkeypatch):
        run_dir = make_live_run(tmp_path, "live__1__20260801_120000")
        polls = {"n": 0}
        real_sleep = experiments.time.sleep

        def finish_then_sleep(s):
            polls["n"] += 1
            if polls["n"] == 2:
                run_records.finalize_record(run_dir, "completed")
            real_sleep(0)

        monkeypatch.setattr(experiments.time, "sleep", finish_then_sleep)
        assert experiments.main(["wait", "live", "--runs-root", str(tmp_path / "runs"),
                                 "--poll", "0.01"]) == 0

    def test_failed_target_exit_code(self, tmp_path):
        make_run(tmp_path, "crashed__1__20260801_120000", status="crashed", metrics=METRICS)
        assert experiments.main(["wait", "crashed", "--runs-root", str(tmp_path / "runs")]) == 1

    def test_queue_target_and_idle_daemon(self, tmp_path):
        import os
        qd = write_queue_state(tmp_path, "queue__done", status="finished",
                               completed=[{"index": 0, "status": "success"},
                                          {"index": 1, "status": "success"}])
        root = ["--runs-root", str(tmp_path / "runs")]
        assert experiments.main(["wait", str(qd), *root]) == 0
        qd2 = write_queue_state(tmp_path, "queue__failed", status="finished",
                                completed=[{"index": 0, "status": "failed"}])
        assert experiments.main(["wait", str(qd2), *root]) == 1
        # a live daemon with an empty inbox is idle: wait does not block on it
        inbox = tmp_path / "inbox"
        inbox.mkdir()
        (inbox / "daemon.yaml").write_text(yaml.safe_dump(
            {"status": "running", "pid": os.getpid(), **_live_extra(), "current": None}))
        assert experiments.main(["wait", str(inbox), "--timeout", "0.2", "--poll", "0.05",
                                 *root]) == 0


def test_status_shows_box_alert(tmp_path, capsys):
    """runs/BOX_ALERT.txt (from the box's mdadm hook) is surfaced by `status`."""
    import experiments
    (tmp_path / "BOX_ALERT.txt").write_text("2026-11-07T20:38:02+01:00 mdadm Fail /dev/md/2 /dev/nvme1n1p4\n")
    assert experiments.box_alert(tmp_path) == [
        "2026-11-07T20:38:02+01:00 mdadm Fail /dev/md/2 /dev/nvme1n1p4"]
    assert experiments.box_alert(tmp_path / "missing") is None
    snap = experiments.status_snapshot(tmp_path, inbox=tmp_path / "queue_inbox")
    assert snap["box_alert"] and "Fail" in snap["box_alert"][0]


def test_status_shows_synced_remote_queue_with_eval_lanes(tmp_path, capsys):
    """A queue_state.yaml synced from the box (status running, foreign hostname)
    is listed with its lanes -- eval lanes included -- and its state-file age,
    where pid liveness would have hidden it."""
    qd = write_queue_state(
        tmp_path, "queue__remote", hostname="ax-remote", pid=1,
        lanes=[{"index": 0, "name": "reply-hb-on-s3", "pid": 7, "log_file": "l0.log"},
               {"index": 1, "name": "eval-reply-desert-on-s3-s1", "kind": "eval", "pid": 8,
                "checkpoint": "runs/x/checkpoints/latest.pt"}],
        completed=[{"index": 2, "name": "a", "status": "success"}])
    write_queue_state(tmp_path, "queue__remote_done", hostname="ax-remote", pid=1, status="finished")
    snap = experiments.status_snapshot(tmp_path / "runs", inbox=tmp_path / "inbox")
    assert [q["queue_dir"] for q in snap["remote_queues"]] == [str(qd)] and snap["queues"] == []
    experiments.main(["status", "--runs-root", str(tmp_path / "runs"), "--inbox", str(tmp_path / "inbox")])
    out = capsys.readouterr().out
    assert "Live queues (1):" in out
    assert f"{qd}: 1/2 done, 2 lane(s) running, remote (ax-remote), state synced 0 min ago" in out
    assert "lane 0: reply-hb-on-s3 (pid 7, log l0.log)" in out
    assert "lane 1: eval-reply-desert-on-s3-s1 [eval] (pid 8)" in out
    assert "Nothing running" not in out
    experiments.main(["status", "--runs-root", str(tmp_path / "runs"), "--inbox", str(tmp_path / "inbox"), "--json"])
    data = json.loads(capsys.readouterr().out)
    assert data["remote_queues"][0]["lanes"][1]["kind"] == "eval"
