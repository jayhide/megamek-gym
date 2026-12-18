"""tools/validation/parity_recollect.py: a plan cell's seeds (``seed_base`` for a
top-up set past the stored seeds) and the set directory of every reference board
(docs/experiments/2026-12-17-t887-dual-topup-desert-cells.md)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "validation"))
import parity_gate as pg  # noqa: E402
import parity_recollect as pr  # noqa: E402


def test_cell_seeds_default_and_base():
    assert pr.cell_seeds({"games": 3}) == range(0, 3)
    assert list(pr.cell_seeds({"games": 2, "seed_base": 400})) == [400, 401]


def test_status_counts_only_the_planned_seeds(tmp_path, capsys):
    cell = {"arm": "dual", "rl_unit": "Locust LCT-1V", "opp_unit": "Locust LCT-1V",
            "board": "Map Set 6/16x17 BattleForce 2", "rl_start": [8, 1], "opp_start": [8, 16],
            "max_rounds": 40, "epsilon": 0.2, "standoff": None, "policy": "engage"}
    c = {"id": pr.cell_id(cell), "group": "g", "flagged": False, "priority": 0, "cell": cell,
         "set_dir": pr.set_dir(cell), "games": 2, "seed_base": 200, "old_games": 200}
    (tmp_path / "plan.json").write_text(json.dumps({"cells": [c]}))
    f = tmp_path / c["set_dir"] / (pr.op.cell_key(cell) + "__java.jsonl")
    f.parent.mkdir(parents=True)
    f.write_text("".join(json.dumps({"seed": s, "jvm_check": {"ok": True}}) + "\n" for s in (0, 200)))
    assert pr.cmd_status(type("A", (), {"out": str(tmp_path)})) == 0
    assert "1/2" in capsys.readouterr().out


def test_every_reference_board_has_a_set_dir():
    ref = json.loads(pg.REFERENCE.read_text())
    for c in ref["cells"].values():
        assert pr.set_dir(c["cell"])
