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
