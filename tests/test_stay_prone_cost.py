"""tools/analysis/stay_prone_cost.py (T-146): the stay's status under the action lookup, the rule gain."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

from megamek_gym.sim.env import MegaMekSimEnv, build_hex_move_lookup
from megamek_gym.sim.movement import enumerate_moves

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("stay_prone_cost", ROOT / "tools/analysis/stay_prone_cost.py")
spc = importlib.util.module_from_spec(spec)
sys.modules["stay_prone_cost"] = spc
spec.loader.exec_module(spc)


def _moves():
    return [
        {"dest_x": 3, "dest_y": 4, "facing": 2, "mp_used": 0, "hexes_moved": 0},   # stay
        {"dest_x": 3, "dest_y": 4, "facing": 2, "mp_used": 2, "hexes_moved": 0},   # get up, same facing
        {"dest_x": 3, "dest_y": 4, "facing": 3, "mp_used": 2, "hexes_moved": 0},   # get up and turn
        {"dest_x": 3, "dest_y": 5, "facing": 2, "mp_used": 3, "hexes_moved": 1},   # get up and walk
    ]


def test_stay_denied_by_walk_getup_on_its_key():
    moves = _moves()
    st = spc.stay_status(moves, build_hex_move_lookup(moves, walk_mp=4, jump_mode="heuristic"), 3, 4)
    assert st == {"stay_idx": 0, "selectable": False, "collide_idx": 1}


def test_stay_kept_when_getup_on_its_key_is_a_run():
    # walk MP 1: the get-up (2 MP) is a run and does not replace the stay (walk beats run only)
    moves = _moves()
    st = spc.stay_status(moves, build_hex_move_lookup(moves, walk_mp=1, jump_mode="heuristic"), 3, 4)
    assert st["selectable"] and st["collide_idx"] is None


def test_no_stay_in_list():
    moves = _moves()[1:]
    assert spc.stay_index(moves, 3, 4) is None
    assert spc.stay_status(moves, {}, 3, 4)["stay_idx"] is None


def test_choice_kind():
    m = _moves()
    assert [spc.choice_kind(x, 3, 4) for x in m] == ["stay", "getup_in_place", "getup_in_place", "move"]


def test_rule_gain():
    assert spc.rule_gain(-0.1, None) == 0.0
    assert spc.rule_gain(0.0, None) == 0.0
    assert spc.rule_gain(0.2, -0.05) == -0.05
    with pytest.raises(ValueError):
        spc.rule_gain(0.2, None)


def test_bootstrap_interval_brackets_mean():
    lo, hi = spc.bootstrap_mean_per_game([0.0, 0.0, 0.1, 0.0, 0.3], boot=500)
    assert lo <= 0.08 <= hi
    assert spc.bootstrap_mean_per_game([]) == (0.0, 0.0)


def test_sim_prone_list_denies_the_stay():
    """The measured mechanism on the sim's own list: a prone Hunchback with full MP has the stay and
    an in-place get-up at its facing; the lookup keeps the get-up."""
    env = MegaMekSimEnv(rl_unit="Hunchback HBK-4G", opponent_unit="Hunchback HBK-4G")
    try:
        env.reset(seed=3)
        game = env._game
        u = game.rl_unit
        u.prone = True
        moves = enumerate_moves(u, game.board, game.opp_units)
        st = spc.stay_status(moves, build_hex_move_lookup(moves, u.walk_mp, "heuristic"), u.x, u.y)
        assert st["stay_idx"] is not None and not st["selectable"]
        c = moves[st["collide_idx"]]
        assert (c["dest_x"], c["dest_y"], c["facing"]) == (u.x, u.y, u.facing) and c["mp_used"] > 0
    finally:
        env.close()
