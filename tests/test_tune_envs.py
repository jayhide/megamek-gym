"""Unit tests for tune_envs.py (num_envs calibration sweep)."""

import pytest

from tune_envs import parse_train_output, steady_sps, recommend, main


SAMPLE_OUTPUT = """\
  PPO Training — calibrate
[update 1/3 | 33.3% | ETA 00:00:06] SPS=9 | pg=-0.0600 vf=5.0029 ent=4.913 | kl=0.0027 clip=0.004 gn=5.356 | ev=-0.0018 | legal=288/511 dest=45/81 | rollout=10.0s train=0.5s episodes=4
  WARNING: System RAM low: 900 MB available (3% of 27000 MB) — process tree using 20000 MB
[update 2/3 | 66.7% | ETA 00:00:03] SPS=18 | pg=-0.0032 vf=0.8130 ent=4.743 | kl=0.0003 clip=0.000 gn=8.036 | ev=-0.1890 | legal=257/515 dest=43/81 | rollout=4.0s train=1.0s episodes=3
[update 3/3 | 100.0% | ETA 00:00:00] SPS=20 | pg=-0.0032 vf=0.8130 ent=4.743 | kl=0.0003 clip=0.000 gn=8.036 | ev=-0.1890 | legal=257/515 dest=43/81 | rollout=3.0s train=2.0s episodes=3

  WARNING: Destinations exceeded max_destinations (125) on 3 steps (0.02%).

  Run directory:  runs/calibrate__1__20260831_120000
"""


def test_parse_train_output():
    parsed = parse_train_output(SAMPLE_OUTPUT)
    assert len(parsed["updates"]) == 3
    assert parsed["updates"][0] == {"update": 1, "rollout_s": 10.0, "train_s": 0.5, "episodes": 4}
    assert parsed["updates"][2]["rollout_s"] == 3.0
    assert parsed["run_dir"] == "runs/calibrate__1__20260831_120000"
    # Resource warning captured; max_destinations warning is not resource-related
    assert len(parsed["resource_warnings"]) == 1
    assert "RAM low" in parsed["resource_warnings"][0]


def test_steady_sps_discards_warmup():
    updates = parse_train_output(SAMPLE_OUTPUT)["updates"]
    # Warmup=1 drops the slow first update: 2 updates x 512 steps / (5s + 5s)
    assert steady_sps(updates, batch_size=512, warmup=1) == pytest.approx(102.4)
    # Warmup=0 includes it: 3 x 512 / 20.5s
    assert steady_sps(updates, batch_size=512, warmup=0) == pytest.approx(3 * 512 / 20.5)


def test_steady_sps_falls_back_when_all_warmup():
    updates = [{"update": 1, "rollout_s": 4.0, "train_s": 1.0, "episodes": 2}]
    assert steady_sps(updates, batch_size=100, warmup=1) == pytest.approx(20.0)
    assert steady_sps([], batch_size=100) is None


def test_recommend_smallest_within_tolerance():
    results = [
        {"n_envs": 8, "sps": 200, "resource_warnings": []},
        {"n_envs": 12, "sps": 245, "resource_warnings": []},
        {"n_envs": 16, "sps": 250, "resource_warnings": []},
    ]
    # 245 >= 0.95 * 250 -> pick 12, not 16
    assert recommend(results, tolerance=0.05)["n_envs"] == 12
    assert recommend(results, tolerance=0.0)["n_envs"] == 16


def test_recommend_excludes_warned_candidates():
    results = [
        {"n_envs": 8, "sps": 200, "resource_warnings": []},
        {"n_envs": 16, "sps": 260, "resource_warnings": ["Swap usage grew 500 MB"]},
    ]
    assert recommend(results, tolerance=0.05)["n_envs"] == 8
    # Unless every candidate warned — then best of what we have
    all_warned = [
        {"n_envs": 8, "sps": 200, "resource_warnings": ["Swap usage grew 500 MB"]},
        {"n_envs": 16, "sps": 260, "resource_warnings": ["Swap usage grew 900 MB"]},
    ]
    assert recommend(all_warned, tolerance=0.05)["n_envs"] == 16


def test_recommend_skips_failed_candidates():
    results = [
        {"n_envs": 8, "sps": None, "resource_warnings": [], "error": "exit code 1"},
        {"n_envs": 12, "sps": 180, "resource_warnings": []},
    ]
    assert recommend(results)["n_envs"] == 12
    assert recommend([{"n_envs": 8, "sps": None, "resource_warnings": []}]) is None


def test_end_to_end_sim_sweep(tmp_path, monkeypatch):
    """Real mini-sweep: two candidates, tiny rollouts, sim backend, CPU."""
    report = main([
        "--env-counts", "1,2",
        "--updates", "2",
        "--num-steps", "8",
        "--warmup", "1",
        "--cuda", "False",
        "--candidate-timeout", "300",
    ])
    assert report["recommended_num_envs"] in (1, 2)
    assert len(report["results"]) == 2
    for r in report["results"]:
        assert r["error"] is None, r
        assert r["sps"] > 0
        assert r["updates_measured"] == 2
        # sys/ telemetry summarized from the run's TensorBoard events
        assert "tree_rss_mb_max" in r
        # Calibration run dirs cleaned up by default
        assert "run_dir" not in r
