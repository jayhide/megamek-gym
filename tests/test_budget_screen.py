"""tools/analysis/budget_screen.py: tail slope, eval-record selection, run discovery."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "analysis"))

import budget_screen as bs  # noqa: E402


def test_tail_slope_per_million_steps():
    # 20 windows over 3M: share falls 0.01 per 150k window = -0.0667 / M
    vals = [0.5 - 0.01 * i for i in range(20)]
    assert bs.tail_slope(vals, 3e6, 20, 5) == pytest.approx(-0.01 / 0.15)
    assert bs.tail_slope([0.2] * 20, 3e6, 20, 5) == pytest.approx(0.0, abs=1e-12)


def _eval(path: Path, seed: int, step: int, w: int, l: int, d: int, **args):
    a = {"deterministic": True, "seed": seed, "config": None, **args}
    path.write_text(json.dumps({"args": a, "checkpoint": {"global_step": step},
                                "summary": {"wins": w, "losses": l, "draws": d, "episodes": w + l + d}}))


def test_run_eval_keeps_final_greedy_own_config_one_per_seed(tmp_path):
    run = tmp_path / "cnn-mir-x-desert-sb1202__9401__20261204_000000"
    (run / "evals").mkdir(parents=True)
    (run / "run.json").write_text(json.dumps({"progress": {"global_step": 3000}}))
    _eval(run / "evals" / "a.json", 1, 3000, 60, 30, 10)
    _eval(run / "evals" / "b.json", 2, 3000, 70, 20, 10)
    _eval(run / "evals" / "c.json", 3, 1500, 0, 100, 0)  # older checkpoint
    _eval(run / "evals" / "d.json", 4, 3000, 0, 100, 0, deterministic=False)  # sampled
    _eval(run / "evals" / "e.json", 5, 3000, 0, 100, 0, config="other.yaml")  # another config
    _eval(run / "evals" / "f.json", 1, 3000, 0, 100, 0)  # repeated eval seed
    e = bs.run_eval(run)
    assert e["n"] == 200 and e["eval_seeds"] == [1, 2]
    assert e["W"] == pytest.approx(65.0) and e["WL"] == pytest.approx(40.0) and e["D"] == pytest.approx(10.0)


def test_find_runs_groups_cells_and_arms(tmp_path):
    for name in ("cnn-mir-a-desert-sb1202__9401__20261204_000000", "cnn-mir-a-desert-b6m__9401__20261205_000000",
                 "cnn-mir-a-desert-sb1202__9401__20261201_000000", "cnn-mir-b-bf2-sb1130__9402__20261130_000000",
                 "cnn-mir-a-desert-tc02-ds1206__9401__20261207_000000"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "run.json").write_text("{}")
    f = bs.find_runs(tmp_path, {"sb1202", "sb1130", "b6m"})
    assert sorted(f) == ["cnn-mir-a-desert", "cnn-mir-b-bf2"]
    assert [p.name[-15:] for p in f["cnn-mir-a-desert"]["sb1202"]] == ["20261204_000000"]  # latest per seed
    assert len(f["cnn-mir-a-desert"]["b6m"]) == 1 and len(f["cnn-mir-b-bf2"]["sb1130"]) == 1
