"""Unit tests for tune_lanes.py (lane count x torch thread cap calibration)."""

from pathlib import Path

import pytest
import yaml

from megamek_gym import resources
from tune_lanes import (parse_grid, derive_config, summarize_lanes, best_arm,
                        write_arm_files, main)

REPO = Path(__file__).resolve().parents[1]


LANE_LOG = """\
  PPO Training — calibrate-lanes
[update 1/4 | 25.0% | ETA 00:00:06] SPS=9 | pg=-0.06 | rollout=10.0s train=0.5s episodes=4
[update 2/4 | 50.0% | ETA 00:00:03] SPS=18 | pg=-0.03 | rollout=4.0s train=1.0s episodes=3
[update 3/4 | 75.0% | ETA 00:00:01] SPS=20 | pg=-0.03 | rollout=3.0s train=2.0s episodes=3
[update 4/4 | 100.0% | ETA 00:00:00] SPS=20 | pg=-0.03 | rollout=3.0s train=2.0s episodes=3

  Run directory:  runs/calibrate-lanes__1__20261109_000000
"""


def test_parse_grid_explicit_and_auto():
    arms = parse_grid("4x4,6x2,8xauto", cpu_count=32)
    assert [(a["lanes"], a["threads"]) for a in arms] == [
        (4, 4), (6, 2), (8, resources.lane_torch_threads(8, 32))]
    assert arms[2]["threads_spec"] == "auto"
    assert arms[2]["threads"] == 2  # 32 // 2 // 8


@pytest.mark.parametrize("bad", ["", "4", "4x0", "0x4", "ax4", "4xb"])
def test_parse_grid_rejects_malformed(bad):
    with pytest.raises(ValueError):
        parse_grid(bad, cpu_count=32)


def test_derive_config_sets_budget_only():
    base = {"exp_name": "cnn-desert-reply", "cuda": True, "num_envs": 38,
            "num_steps": 128, "total_timesteps": 3_000_000, "save_interval": 25,
            "princess_reply_channels": True, "seed": 9201}
    cfg = derive_config(base, updates=12)
    assert cfg["total_timesteps"] == 38 * 128 * 12
    assert cfg["cuda"] is False
    assert cfg["exp_name"] == "calibrate-lanes"
    assert cfg["save_interval"] > 12
    # Workload-shaping fields untouched; base not mutated
    assert cfg["princess_reply_channels"] is True and cfg["seed"] == 9201
    assert base["cuda"] is True and base["total_timesteps"] == 3_000_000
    small = derive_config(base, updates=2, num_envs=2, num_steps=8)
    assert small["total_timesteps"] == 2 * 8 * 2


def test_write_arm_files(tmp_path):
    cfg_path, queue_path = write_arm_files(tmp_path / "arm", {"num_envs": 2}, lanes=3)
    with open(queue_path) as f:
        queue = yaml.safe_load(f)
    assert [r["name"] for r in queue["runs"]] == ["lane-0", "lane-1", "lane-2"]
    assert all(r["config"] == str(cfg_path) for r in queue["runs"])


def test_summarize_lanes_sums_steady_sps():
    # steady (warmup 2): updates 3-4, 5 s each, batch 100 -> 20 SPS per lane
    out = summarize_lanes({"00_lane-0": LANE_LOG, "01_lane-1": LANE_LOG}, batch_size=100, warmup=2)
    assert out["per_lane_sps"] == {"00_lane-0": 20.0, "01_lane-1": 20.0}
    assert out["aggregate_sps"] == 40.0
    assert out["lanes_measured"] == 2 and out["failed_lanes"] == []
    assert out["run_dirs"]["00_lane-0"] == "runs/calibrate-lanes__1__20261109_000000"


def test_summarize_lanes_reports_lane_without_updates():
    out = summarize_lanes({"00_lane-0": LANE_LOG, "01_lane-1": "Traceback ..."},
                          batch_size=100, warmup=2)
    assert out["lanes_measured"] == 1
    assert out["failed_lanes"] == ["01_lane-1"]
    assert out["aggregate_sps"] == 20.0


def test_best_arm_ignores_failed():
    results = [{"label": "4x4", "aggregate_sps": 900.0, "error": None},
               {"label": "8x2", "aggregate_sps": 1200.0, "error": "queue not fully successful"},
               {"label": "6x2", "aggregate_sps": 1000.0, "error": None}]
    assert best_arm(results)["label"] == "6x2"
    assert best_arm([results[1]]) is None


def test_end_to_end_mini_grid(tmp_path, isolated_runs, megamek_dir):
    """Real mini-calibration through train_queue.py: two arms, tiny sim runs.
    Runs under tmp_path (`isolated_runs`): nothing lands in the repo's runs/."""
    with open(REPO / "configs" / "docker_smoke.yaml") as f:
        base = yaml.safe_load(f)
    base["megamek_dir"] = str(Path(megamek_dir).resolve())
    cfg_path = tmp_path / "docker_smoke.yaml"
    cfg_path.write_text(yaml.safe_dump(base))
    # train_queue.py launches `train_ppo.py` from its working directory
    # (the repo root on the box): link it in, so the lanes' runs/ is tmp_path's
    (tmp_path / "train_ppo.py").symlink_to(REPO / "train_ppo.py")
    report = main([
        "--config", str(cfg_path),
        "--grid", "1x1,2x1",
        "--updates", "2", "--warmup", "1",
        "--num-envs", "2", "--num-steps", "8",
        "--arm-timeout", "600",
        "--out", str(tmp_path / "lanes.json"),
    ])
    assert [r["label"] for r in report["results"]] == ["1x1", "2x1"]
    for r in report["results"]:
        assert r["error"] is None, r
        assert r["lanes_measured"] == r["lanes"]
        assert r["aggregate_sps"] > 0
        assert "cpu_pct_mean" in r or r["wall_s"] < 5  # sampler needs a few seconds
        assert "run_dirs" not in r  # calibration run dirs cleaned up
    assert report["best"]["lanes"] in (1, 2)
    assert (tmp_path / "lanes.json").exists()
    # The lanes' run dirs were made and removed under tmp_path/runs
    assert isolated_runs.is_dir()
    assert not list(isolated_runs.glob("calibrate-lanes__*"))
