"""The look rule of ``tools/validation/checkpoint_parity_campaign.py`` (T-083
full measurement, docs/experiments/2026-12-17-checkpoint-parity-full.md):
a look reads each cell's first n Java games against its whole sim arm and
stops a cell on a gap (|z| of the win share at the stage's boundary) or a
void reading (too few policy moves sent exact)."""
from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _mod():
    path = ROOT / "tools" / "validation" / "checkpoint_parity_campaign.py"
    spec = importlib.util.spec_from_file_location("checkpoint_parity_campaign", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _rec(k, outcome, rounds=10, exact=10, other=0):
    return {"k": k, "outcome": outcome, "rounds": rounds,
            "counts": {"decisions": exact + other, "move_exact": exact,
                       **({"move_fallback": other} if other else {})}}


def _write(root: Path, cell: str, name: str, recs):
    (root / cell).mkdir(parents=True, exist_ok=True)
    (root / cell / name).write_text("".join(json.dumps(r) + "\n" for r in recs))


def _plan(root: Path, cells):
    plan = {"cells": {c: {"checkpoint": "x"} for c in cells}, "order": list(cells),
            "stages": [100, 200, 300], "sim_games": 1000, "batch": 50, "seed": 1,
            "cell_bounds": [3.3, 3.0, 2.65], "pooled_bounds": [3.0, 2.6, 2.1], "min_exact": 0.95}
    (root / "plan.json").write_text(json.dumps(plan))
    return plan


def test_reading_matches_two_proportion_z():
    m = _mod()
    java = [_rec(k, "WIN" if k <= 70 else "LOSS") for k in range(1, 101)]
    sim = [_rec(k, "WIN" if k <= 800 else "LOSS") for k in range(1, 1001)]
    r = m.reading(java, sim)
    sj, ss = math.sqrt(0.7 * (1 - 0.7) / 100), math.sqrt(0.8 * (1 - 0.8) / 1000)
    se = math.sqrt(sj ** 2 + ss ** 2)
    assert r["WIN"]["diff"] == 100 * (0.7 - 0.8)
    assert r["WIN"]["se"] == 100 * se
    assert r["WIN"]["z"] == (0.7 - 0.8) / se
    assert r["exact_share"] == 1.0


def test_look_reads_first_n_and_stops_gap_and_void(tmp_path):
    m = _mod()
    plan = _plan(tmp_path, ["same", "gap", "void"])
    sim = [_rec(k, "WIN" if k % 5 else "LOSS") for k in range(1, 1001)]      # 80 % win
    for c in plan["order"]:
        _write(tmp_path, c, "sim.jsonl", sim)
    # 'same': 80 % in the first 100, and games past n (all losses) are not read
    _write(tmp_path, "same", "java.jsonl",
           [_rec(k, "WIN" if k % 5 else "LOSS") for k in range(1, 101)]
           + [_rec(k, "LOSS") for k in range(101, 151)])
    # 'gap': 50 % win, z about -5.8
    _write(tmp_path, "gap", "java.jsonl", [_rec(k, "WIN" if k % 2 else "LOSS") for k in range(1, 101)])
    # 'void': same outcomes, 10 % of policy moves not exact
    _write(tmp_path, "void", "java.jsonl",
           [_rec(k, "WIN" if k % 5 else "LOSS", exact=9, other=1) for k in range(1, 101)])
    logs = []
    look = m.take_look(tmp_path, plan, 0, plan["order"], logs.append)
    assert look["cells"]["same"]["n_java"] == 100
    assert look["cells"]["same"]["WIN"]["diff"] == 0.0
    assert set(look["stopped"]) == {"gap", "void"}
    assert look["stopped"]["gap"].startswith("gap")
    assert look["stopped"]["void"].startswith("void")
    assert len(logs) == 4
    # pooled: the equal-weight mean of the three differences
    ds = [look["cells"][c]["WIN"]["diff"] for c in plan["order"]]
    assert look["pooled"]["diff"] == sum(ds) / 3
    assert m.stopped_cells([look]) == look["stopped"]


def test_a_cut_line_is_skipped(tmp_path):
    m = _mod()
    p = tmp_path / "java.jsonl"
    p.write_text(json.dumps(_rec(1, "WIN")) + "\n" + '{"k": 2, "outc')
    assert [r["k"] for r in m.load_jsonl(p)] == [1]
