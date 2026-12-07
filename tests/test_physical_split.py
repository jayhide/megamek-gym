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


def test_hooks_are_removed_after_the_game():
    """Nothing of the tool stays on Game: a hook left installed hides later patches of the
    mixin methods (tests/test_rl_physical.py::test_princess_mode_is_the_patched_rlphys_game
    after this file in one worker)."""
    from megamek_gym.sim.game import Game
    before = {n: vars(Game).get(n) for n in ps._HOOKED}
    ps.play_sim(ps.mirror_cell("preta"), 0)
    assert {n: vars(Game).get(n) for n in ps._HOOKED} == before
    assert not hasattr(Game, "_physical_split_installed")


def test_summary_shapes():
    games = [ps.play_sim(ps.mirror_cell("preta"), s) for s in (0, 1, 2)]
    s = ps.summarize(games)
    assert s["n"] == 3
    assert s["rl_attacks"][0] == 0
    assert "kick_left" in s["attacks"]


def test_crit_instrument_is_removed_after_the_game():
    """outcome_parity's ammo-ending wrapper is not left on the sim after a game."""
    from megamek_gym.sim import firing, heat
    before = (firing._apply_critical_choice, heat._apply_critical_choice)
    ps.play_sim(ps.mirror_cell("preta"), 0)
    assert (firing._apply_critical_choice, heat._apply_critical_choice) == before
