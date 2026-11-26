"""tools/analysis/physical_split.py: the instrumented sim game is the outcome-parity game."""

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
for p in (REPO / "tools" / "analysis", REPO / "tools" / "validation"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import outcome_parity as op  # noqa: E402
import physical_split as ps  # noqa: E402


def test_instrumented_game_equals_outcome_parity_game():
    cell = ps.mirror_cell("preta")
    for seed in (0, 1):
        ref = op.play_sim_game(dict(cell), seed)
        g = ps.play_sim(cell, seed)
        assert (g["outcome"], g["rounds"]) == (ref["outcome"], ref["rounds"])
        assert g["end"] == ref["end"]
        rows = g["rows"]
        assert [r["r"] for r in rows] == list(range(1, len(rows) + 1))
        for a, b in zip(rows, rows[1:]):
            assert a["hp1"] == b["hp0"] and a["end"] == b["start"]
        # the RL side never attacks; every physical attack is Princess's
        assert all(p["att"] == "opp" for r in rows for p in r["phys"])


def test_summary_shapes():
    games = [ps.play_sim(ps.mirror_cell("preta"), s) for s in (0, 1, 2)]
    s = ps.summarize(games)
    assert s["n"] == 3
    assert s["rl_attacks"][0] == 0
    assert "kick_left" in s["attacks"]
