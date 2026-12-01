"""sync_runs.py: rsync argv construction and a real local-to-local pull."""
import json
from datetime import datetime
import shutil

import pytest

import sync_runs


class TestBuildCmd:
    def test_default_pull(self):
        cmd = sync_runs.build_rsync_cmd("box:megamek-gym/runs", "runs")
        assert cmd[0] == "rsync" and cmd[-2:] == ["box:megamek-gym/runs/", "runs/"]
        assert "--prune-empty-dirs" in cmd and "--safe-links" in cmd and "--dry-run" not in cmd
        assert cmd.index("--include=*/") < cmd.index("--include=run.json") < cmd.index("--exclude=*")
        assert "--include=checkpoints/latest.pt" in cmd
        assert "--include=checkpoints/*.pt" not in cmd

    def test_only_selects_top_level_dirs_before_the_file_rules(self):
        cmd = sync_runs.build_rsync_cmd("src", "dst", only=["exp__1__x", "reply_*"])
        i_inc = cmd.index("--include=/exp__1__x/")
        assert cmd[i_inc + 1] == "--include=/reply_*/"
        assert cmd[i_inc + 2] == "--exclude=/*/"
        assert cmd.index("--exclude=/*/") < cmd.index("--include=*/")

    def test_flags(self):
        cmd = sync_runs.build_rsync_cmd("src", "dst", all_checkpoints=True, dry_run=True)
        assert "--include=checkpoints/*.pt" in cmd
        assert "--dry-run" in cmd and "--itemize-changes" in cmd


def _make_remote(root):
    run = root / "exp__1__20261101_120000"
    (run / "checkpoints").mkdir(parents=True)
    (run / "evals").mkdir()
    (run / "oracle").mkdir()
    (run / "run.json").write_text("{}")
    (run / "config.yaml").write_text("a: 1")
    (run / "events.out.tfevents.1.box.1.0").write_bytes(b"ev")
    (run / "checkpoints" / "latest.pt").write_bytes(b"latest")
    for s in (100, 200):
        (run / "checkpoints" / f"step_{s}.pt").write_bytes(b"step")
    (run / "evals" / "eval_1.json").write_text("{}")
    (run / "oracle" / "oracle_1.json").write_text("{}")
    (run / "oracle" / "oracle_1_obs.npz").write_bytes(b"big")
    other = root / "other__2__20261101_130000"
    other.mkdir()
    (other / "run.json").write_text("{}")
    q = root / "queue__20261101_120000"
    (q / "logs").mkdir(parents=True)
    (q / "queue_state.yaml").write_text("status: finished")
    (q / "queue.yaml").write_text("runs: []")
    (q / "logs" / "00_exp.log").write_text("log")
    (q / "configs").mkdir()
    (q / "configs" / "01_pred.yaml").write_text("predicted_reply_channels: x")  # chained launch config
    (q / "checkpoints").mkdir()
    (q / "checkpoints" / "01_aux.pt").write_bytes(b"parent copy")  # its parent checkpoint copy
    (run / "configs").mkdir()
    (run / "configs" / "stray.yaml").write_text("x: 1")  # not a queue dir: left behind
    inbox = root / "queue_inbox"
    (inbox / "done").mkdir(parents=True)
    (inbox / "daemon.yaml").write_text("status: running")
    (inbox / "done" / "queue__x_job.yaml").write_text("runs: []")
    (root / "calibration").mkdir()
    (root / "calibration" / "calibration_1.json").write_text("{}")   # tune_envs/tune_lanes report: pulled
    (root / "calibration" / "lanes_1" / "arm_4x4").mkdir(parents=True)
    (root / "calibration" / "lanes_1" / "arm_4x4" / "config.yaml").write_text("x: 1")  # work dir: left behind
    (root / "calibrate-lanes__9201__20261109_071131").mkdir()
    (root / "calibrate-lanes__9201__20261109_071131" / "run.json").write_text("{}")  # calibration run: left behind
    return run


@pytest.mark.skipif(shutil.which("rsync") is None, reason="rsync not installed")
class TestPull:
    def test_pulls_results_not_periodic_checkpoints(self, tmp_path, capsys):
        remote = tmp_path / "remote"
        _make_remote(remote)
        dest = tmp_path / "runs"
        assert sync_runs.main(["pull", str(remote), "--dest", str(dest)]) == 0
        run = dest / "exp__1__20261101_120000"
        assert (run / "run.json").exists() and (run / "config.yaml").exists()
        assert (run / "events.out.tfevents.1.box.1.0").exists()
        assert (run / "checkpoints" / "latest.pt").exists()
        assert not (run / "checkpoints" / "step_100.pt").exists()
        assert (run / "evals" / "eval_1.json").exists()
        assert (run / "oracle" / "oracle_1.json").exists()
        assert not (run / "oracle" / "oracle_1_obs.npz").exists()
        assert (dest / "other__2__20261101_130000" / "run.json").exists()
        assert (dest / "queue__20261101_120000" / "queue_state.yaml").exists()
        assert (dest / "queue__20261101_120000" / "logs" / "00_exp.log").exists()
        assert (dest / "queue__20261101_120000" / "configs" / "01_pred.yaml").exists()
        assert (dest / "queue__20261101_120000" / "checkpoints" / "01_aux.pt").read_bytes() == b"parent copy"
        assert not (run / "configs").exists()
        assert (dest / "queue_inbox" / "daemon.yaml").exists()
        assert (dest / "queue_inbox" / "done" / "queue__x_job.yaml").exists()
        assert (dest / "calibration" / "calibration_1.json").exists()
        assert not (dest / "calibration" / "lanes_1").exists()
        assert not (dest / "calibrate-lanes__9201__20261109_071131").exists()
        assert "transferred:" in capsys.readouterr().out
        marker = json.loads((dest / sync_runs.SYNC_MARKER).read_text())
        assert (datetime.now().astimezone() - datetime.fromisoformat(marker["at"])).total_seconds() < 60
        assert (dest / sync_runs.LOCK_NAME).exists()

    def test_only_and_all_checkpoints(self, tmp_path):
        remote = tmp_path / "remote"
        _make_remote(remote)
        dest = tmp_path / "runs"
        assert sync_runs.main(["pull", str(remote), "--dest", str(dest),
                               "--only", "exp__*", "--all-checkpoints"]) == 0
        assert (dest / "exp__1__20261101_120000" / "checkpoints" / "step_100.pt").exists()
        assert not (dest / "other__2__20261101_130000").exists()
        assert not (dest / "queue__20261101_120000").exists()
        assert not (dest / sync_runs.SYNC_MARKER).exists()  # a partial pull is not "current"

    def test_lock_is_bounded(self, tmp_path, capsys):
        import fcntl
        remote = tmp_path / "remote"
        _make_remote(remote)
        dest = tmp_path / "runs"
        dest.mkdir()
        with open(dest / sync_runs.LOCK_NAME, "w") as other:
            fcntl.flock(other, fcntl.LOCK_EX)
            rc = sync_runs.main(["pull", str(remote), "--dest", str(dest), "--lock-timeout", "0.1"])
        assert rc == 3
        assert "giving up" in capsys.readouterr().out
        assert not (dest / sync_runs.SYNC_MARKER).exists()
        assert sync_runs.main(["pull", str(remote), "--dest", str(dest)]) == 0  # released: proceeds

    def test_dry_run_transfers_nothing(self, tmp_path, capsys):
        remote = tmp_path / "remote"
        _make_remote(remote)
        dest = tmp_path / "runs"
        assert sync_runs.main(["pull", str(remote), "--dest", str(dest), "--dry-run"]) == 0
        assert not dest.exists() or not any(dest.iterdir())
        out = capsys.readouterr().out
        assert "would transfer" in out and "run.json" in out

    def test_never_deletes_local_files(self, tmp_path):
        remote = tmp_path / "remote"
        _make_remote(remote)
        dest = tmp_path / "runs"
        local_only = dest / "local__3__20261101_140000"
        local_only.mkdir(parents=True)
        (local_only / "run.json").write_text("{}")
        assert sync_runs.main(["pull", str(remote), "--dest", str(dest)]) == 0
        assert (local_only / "run.json").exists()
