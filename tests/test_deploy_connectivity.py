"""Deployment zones exclude hexes a unit can never leave (City (Downtown) sealed pocket)."""
import warnings

import pytest

from megamek_gym.config import MegaMekConfig
from megamek_gym.sim.env import MegaMekSimEnv
from megamek_gym.sim.movement import connected_deploy_hexes, reachable_closure
from megamek_gym.sim.unit import UNIT_TEMPLATES

DOWNTOWN = "Map Set 6/16x17 City (Downtown)"
WOODLAND = "Map Set 6/16x17 Woodland"
POCKET = {(0, 16), (1, 15), (1, 16)}  # walled in by CF-15 light buildings


def _env(unit, board, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cfg = MegaMekConfig(rl_unit=unit, opponent_unit=unit, board=board,
                            megamek_dir="../megamek", randomize_start=True, **kw)
        return MegaMekSimEnv(config=cfg)


class TestReachableClosure:
    def test_pocket_is_sealed_for_a_walker(self):
        env = _env("Hunchback HBK-4G", DOWNTOWN)
        board = env._game.board
        tmpl = UNIT_TEMPLATES["Hunchback HBK-4G"]
        assert reachable_closure(tmpl, board, (1, 15)) == POCKET
        main = reachable_closure(tmpl, board, (7, 8))
        assert len(main) == 136 and not (main & POCKET)
        assert not any(board.has_building(*h) for h in main)

    def test_jumper_leaves_the_pocket(self):
        env = _env("Jenner JR7-D", DOWNTOWN)
        closure = reachable_closure(UNIT_TEMPLATES["Jenner JR7-D"], env._game.board, (1, 15))
        assert (7, 8) in closure


class TestZones:
    @pytest.mark.parametrize("unit", ["Hunchback HBK-4G", "Trebuchet TBT-5S",
                                      "Preta C-PRT-O Invictus", "Locust LCT-1V"])
    def test_downtown_pocket_removed(self, unit):
        env = _env(unit, DOWNTOWN)
        assert len(env._zone_a) == 18
        assert len(env._zone_b) == 19 and not (set(env._zone_b) & POCKET)
        for seed in range(40):
            env.reset(seed=seed)
            opp = env._game.opp_unit
            assert (opp.x, opp.y) not in POCKET

    @pytest.mark.parametrize("unit", ["Jenner JR7-D", "UrbanMech UM-R60"])
    def test_downtown_kept_for_units_that_get_out(self, unit):
        env = _env(unit, DOWNTOWN)
        assert POCKET <= set(env._zone_b) and len(env._zone_b) == 22

    @pytest.mark.parametrize("axis", ["ns", "ew"])
    def test_open_board_unchanged(self, axis):
        env = _env("Hunchback HBK-4G", WOODLAND, deploy_axis=axis)
        board = env._game.board
        a, b = connected_deploy_hexes([UNIT_TEMPLATES["Hunchback HBK-4G"]], board,
                                      list(env._zone_a), list(env._zone_b))
        assert a == env._zone_a and b == env._zone_b
        assert len(env._zone_a) == len(env._zone_b) == (32 if axis == "ns" else 34)

    def test_swapped_sides_never_use_the_pocket(self):
        env = _env("Hunchback HBK-4G", DOWNTOWN, swap_start_sides=True)
        for seed in range(60):
            env.reset(seed=seed)
            g = env._game
            assert {(g.rl_unit.x, g.rl_unit.y), (g.opp_unit.x, g.opp_unit.y)}.isdisjoint(POCKET)

    def test_filter_never_empties_a_zone(self):
        env = _env("Hunchback HBK-4G", DOWNTOWN)
        a, b = connected_deploy_hexes([UNIT_TEMPLATES["Hunchback HBK-4G"]], env._game.board,
                                      [(7, 0)], [(1, 15)])
        assert a == [(7, 0)] and b == [(1, 15)]


class TestCoverRequiresLosInSim:
    """A unit standing in the Downtown woods patch: paid only on rounds an enemy
    can see it (the default), every round with the switch off."""

    @pytest.mark.parametrize("flag", [False, True])
    def test_woods_rounds(self, flag):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cfg = MegaMekConfig(rl_unit="Hunchback HBK-4G", opponent_unit="Hunchback HBK-4G",
                                board=DOWNTOWN, megamek_dir="../megamek", reward_mode="expected",
                                rl_fixed_coords=(3, 6), opponent_fixed_coords=[(15, 16)],
                                cover_requires_los=flag)
            env = MegaMekSimEnv(config=cfg)
        env.reset(seed=3)
        g = env._game
        seen = []
        for _ in range(4):
            stay = next(i for i, m in enumerate(g._cached_rl_moves)
                        if (m["dest_x"], m["dest_y"]) == (3, 6) and m["mp_used"] == 0)
            env._prev_obs = env._curr_obs
            obs = g.step(stay)
            env._curr_obs = obs
            assert not (obs["terminated"] or obs["truncated"])
            seen.append(bool(obs["has_los_current"]))
            env._reward_fn.compute(env._prev_obs, obs, False, board=g.board)
        assert not all(seen), "scenario needs at least one unseen round"
        paid = sum(seen) if flag else len(seen)
        assert env._reward_fn.episode_totals["CoverReward"] == pytest.approx(0.05 * paid)
