"""Tests for building entry PSR, collision damage, and melee absorption.

Exercises the movement-phase building entry code path in game_movement.py
that was previously untested: PSR on entry, tonnage damage to CF,
collision damage on failure, stand-up recovery, and building collapse.
"""

import math
import random

import pytest

from megamek_gym.sim.board import Board, HexData, Terrain
from megamek_gym.sim.game import Game
from megamek_gym.sim.melee import _resolve_kick, kick_damage
from megamek_gym.sim.movement import (
    building_distance_psr_modifier,
    building_type_psr_modifier,
)
from megamek_gym.sim.replay_rng import ReplayRng
from megamek_gym.sim.unit import Location, UNIT_TEMPLATES, Unit


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_building_board(
    building_hexes: dict[tuple[int, int], tuple[int, int, int]] | None = None,
    width: int = 16, height: int = 17,
) -> Board:
    """Create a board with specified buildings; all other hexes clear.

    building_hexes: {(x, y): (cf, bldg_type, bldg_elev)}
    bldg_type: 1=Light, 2=Medium, 3=Heavy, 4=Hardened
    """
    if building_hexes is None:
        building_hexes = {}
    hexes = {}
    for x in range(width):
        for y in range(height):
            if (x, y) in building_hexes:
                cf, bldg_type, bldg_elev = building_hexes[(x, y)]
                hexes[(x, y)] = HexData(
                    0, Terrain.BUILDING,
                    bldg_cf=cf, bldg_type=bldg_type,
                    bldg_elev=bldg_elev, bldg_exits=63,
                )
            else:
                hexes[(x, y)] = HexData(0, Terrain.CLEAR)
    return Board(width, height, hexes)


def _make_game_with_buildings(
    building_hexes, rl_start=(8, 8), opp_start=(8, 14), seed=42,
):
    """Create a Game with Trebuchets on a board with buildings."""
    board = _make_building_board(building_hexes)
    game = Game(
        rl_unit_name="Trebuchet TBT-5S",
        opponent_unit_names="Trebuchet TBT-5S",
        board=board,
        rl_start=rl_start,
        opp_starts=opp_start,
        rng=random.Random(seed),
    )
    game.reset()
    return game


# ---------------------------------------------------------------------------
# Class 1: Modifier functions
# ---------------------------------------------------------------------------

class TestBuildingModifiers:
    """Pure function tests for PSR modifier helpers."""

    @pytest.mark.parametrize("bldg_type, expected", [
        (1, 0), (2, 1), (3, 2), (4, 5), (0, 0),
    ])
    def test_type_modifier(self, bldg_type, expected):
        assert building_type_psr_modifier(bldg_type) == expected

    @pytest.mark.parametrize("hexes_moved, expected", [
        (1, 0), (2, 0), (3, 1), (4, 1), (5, 2), (6, 2),
        (7, 3), (9, 3), (10, 4), (17, 4), (18, 5), (24, 5), (25, 6),
    ])
    def test_distance_modifier(self, hexes_moved, expected):
        assert building_distance_psr_modifier(hexes_moved) == expected


# ---------------------------------------------------------------------------
# Class 2: Building entry PSR pass/fail
# ---------------------------------------------------------------------------

class TestBuildingEntryPsr:
    """PSR roll on building entry via _execute_move."""

    def test_psr_pass_light(self):
        """Walk 1 hex into light building, PSR passes -> not prone."""
        game = _make_game_with_buildings({(8, 7): (40, 1, 1)})
        unit = game.rl_unit

        move = {
            "dest_x": 8, "dest_y": 7, "facing": 0,
            "mp_used": 2, "hexes_moved": 1,
            "success_probability": 0.9,
            "path": ((8, 7),),
        }

        # PSR TN = piloting(5) + type(0) + dist(0) = 5
        # Roll: 3+3=6 >= 5 -> pass
        game.rng = ReplayRng([3, 3])
        result = game._execute_move(unit, [move], 0)

        assert result["fell"] is False
        assert unit.prone is False
        assert game.board._bldg_cf[8][7] == 35  # 40 - ceil(50/10)

    def test_psr_fail_light(self):
        """Walk into light building, PSR fails -> collision + fall."""
        game = _make_game_with_buildings({(8, 7): (40, 1, 1)})
        unit = game.rl_unit
        lt_armor_before = unit.armor[Location.LT][0]  # 11
        rt_armor_before = unit.armor[Location.RT][0]  # 11

        move = {
            "dest_x": 8, "dest_y": 7, "facing": 0,
            "mp_used": 2, "hexes_moved": 1,
            "success_probability": 0.9,
            "path": ((8, 7),),
        }

        # After entry damage: CF = 40 - 5 = 35
        # Collision damage = ceil(35/10) = 4
        # Fall damage = 50 // 10 * (0+1) = 5
        # After fall: mp_spent=2, remaining=5-2=3 >= 2 -> stand-up PSR attempted
        game.rng = ReplayRng([
            1, 2,    # PSR: 1+2=3 < 5 -> FAIL
            4, 4,    # collision hit loc: 4+4=8 -> LT
            3,       # fall facing: randint(0,5) = 3
            3, 3,    # fall hit loc: 3+3=6 -> RT
            1, 2,    # stand-up PSR: 3 < 5 -> FAIL (stay prone)
        ])
        result = game._execute_move(unit, [move], 0)

        assert result["fell"] is True
        assert unit.prone is True
        assert unit.facing == 3
        # Collision: 4 damage to LT
        assert unit.armor[Location.LT][0] == lt_armor_before - 4
        # Fall: 5 damage to RT
        assert unit.armor[Location.RT][0] == rt_armor_before - 5
        assert game.board._bldg_cf[8][7] == 35

    def test_medium_building_harder_psr(self):
        """Medium building adds +1 to TN; roll of 6 just passes."""
        game = _make_game_with_buildings({(8, 7): (40, 2, 1)})
        unit = game.rl_unit

        move = {
            "dest_x": 8, "dest_y": 7, "facing": 0,
            "mp_used": 2, "hexes_moved": 1,  # 1 base + 1 elev (climb mode: roof)
            "success_probability": 0.8,
            "path": ((8, 7),),
        }

        # PSR TN = 5 + 1 (medium) = 6. Roll 3+3=6 >= 6 -> pass
        game.rng = ReplayRng([3, 3])
        result = game._execute_move(unit, [move], 0)

        assert result["fell"] is False
        assert unit.prone is False
        assert game.board._bldg_cf[8][7] == 35

    def test_heavy_building_psr_fail(self):
        """Heavy building adds +2 to TN; roll of 6 fails against TN 7."""
        game = _make_game_with_buildings({(8, 7): (60, 3, 1)})
        unit = game.rl_unit
        lt_armor_before = unit.armor[Location.LT][0]  # 11

        move = {
            "dest_x": 8, "dest_y": 7, "facing": 0,
            "mp_used": 2, "hexes_moved": 1,  # 1 base + 1 elev (climb mode: roof)
            "success_probability": 0.6,
            "path": ((8, 7),),
        }

        # After entry: CF = 60 - 5 = 55. Collision = ceil(55/10) = 6
        # PSR TN = 5 + 2 (heavy) = 7. Roll 3+3=6 < 7 -> FAIL
        # Stand-up attempt: remaining_mp = 5 - 2 = 3 >= 2
        game.rng = ReplayRng([
            3, 3,    # PSR: 3+3=6 < 7 -> FAIL
            4, 4,    # collision hit loc: 8 -> LT
            3,       # fall facing
            3, 3,    # fall hit loc: 6 -> RT
            1, 1,    # stand-up PSR: 2 < 5 -> FAIL
        ])
        result = game._execute_move(unit, [move], 0)

        assert result["fell"] is True
        assert unit.prone is True
        # Collision: 6 damage to LT
        assert unit.armor[Location.LT][0] == lt_armor_before - 6
        assert game.board._bldg_cf[8][7] == 55

    def test_distance_modifier_increases_tn(self):
        """Walking 3 hexes to building adds +1 distance modifier."""
        # Building at (8, 5), unit starts at (8, 8), path through 3 hexes
        game = _make_game_with_buildings({(8, 5): (40, 1, 1)})
        unit = game.rl_unit

        move = {
            "dest_x": 8, "dest_y": 5, "facing": 0,
            "mp_used": 4, "hexes_moved": 3,
            "success_probability": 0.8,
            "path": ((8, 7), (8, 6), (8, 5)),
        }

        # hexes_moved=3 at building entry -> dist_mod=1
        # PSR TN = 5 + 0 (light) + 1 (distance) = 6
        # Roll: 3+3=6 >= 6 -> pass
        game.rng = ReplayRng([3, 3])
        result = game._execute_move(unit, [move], 0)

        assert result["fell"] is False
        assert unit.prone is False
        assert game.board._bldg_cf[8][5] == 35


# ---------------------------------------------------------------------------
# Class 3: Building entry damage (CF reduction)
# ---------------------------------------------------------------------------

class TestBuildingEntryDamage:
    """Building always takes ceil(tonnage/10) CF damage on entry."""

    def test_tonnage_damage_on_entry(self):
        """CF reduced by ceil(50/10) = 5 regardless of PSR outcome."""
        game = _make_game_with_buildings({(8, 7): (40, 1, 1)})
        unit = game.rl_unit

        move = {
            "dest_x": 8, "dest_y": 7, "facing": 0,
            "mp_used": 2, "hexes_moved": 1,
            "success_probability": 0.9,
            "path": ((8, 7),),
        }

        game.rng = ReplayRng([3, 3])  # PSR pass
        game._execute_move(unit, [move], 0)

        expected_cf = 40 - math.ceil(50 / 10.0)
        assert game.board._bldg_cf[8][7] == expected_cf

    def test_building_collapse_from_entry(self):
        """50-ton mech enters CF=5 building -> collapse to rubble."""
        # CF=5 would normally be filtered by move enumeration (tonnage > CF),
        # but we bypass that by constructing the move dict directly.
        game = _make_game_with_buildings({(8, 7): (5, 1, 1)})
        unit = game.rl_unit

        move = {
            "dest_x": 8, "dest_y": 7, "facing": 0,
            "mp_used": 2, "hexes_moved": 1,
            "success_probability": 0.5,
            "path": ((8, 7),),
        }

        # Entry damage = 5 = CF -> collapse. PSR still checked (pass).
        game.rng = ReplayRng([3, 3])  # PSR pass
        result = game._execute_move(unit, [move], 0)

        assert game.board._bldg_cf[8][7] == 0
        assert game.board._terr[8][7] == int(Terrain.RUBBLE)
        assert unit.prone is False


# ---------------------------------------------------------------------------
# Class 4: Collision damage on PSR failure
# ---------------------------------------------------------------------------

class TestBuildingCollisionDamage:
    """PSR failure applies ceil(CF/10) collision damage before fall."""

    def test_collision_damage_applied(self):
        """PSR fail: collision = ceil(35/10) = 4 to hit location."""
        game = _make_game_with_buildings({(8, 7): (40, 1, 1)})
        unit = game.rl_unit
        lt_armor_before = unit.armor[Location.LT][0]  # 11

        move = {
            "dest_x": 8, "dest_y": 7, "facing": 0,
            "mp_used": 2, "hexes_moved": 1,
            "success_probability": 0.9,
            "path": ((8, 7),),
        }

        # After entry: CF = 35. Collision = ceil(35/10) = 4
        # After fall: mp_spent=2, remaining=3 >= 2 -> stand-up PSR attempted
        game.rng = ReplayRng([
            1, 2,    # PSR: 3 < 5 -> FAIL
            4, 4,    # collision hit loc: 8 -> LT
            3,       # fall facing
            3, 3,    # fall hit loc: 6 -> RT
            1, 2,    # stand-up PSR: 3 < 5 -> FAIL
        ])
        game._execute_move(unit, [move], 0)

        # Collision damage exactly 4 to LT
        assert unit.armor[Location.LT][0] == lt_armor_before - 4

    def test_no_collision_if_building_collapsed(self):
        """If entry damage collapses building, no collision damage."""
        game = _make_game_with_buildings({(8, 7): (5, 1, 1)})
        unit = game.rl_unit
        rt_armor_before = unit.armor[Location.RT][0]  # 11

        move = {
            "dest_x": 8, "dest_y": 7, "facing": 0,
            "mp_used": 2, "hexes_moved": 1,
            "success_probability": 0.5,
            "path": ((8, 7),),
        }

        # Entry damage = 5 -> CF = 0 -> collapse
        # PSR fails, but building gone -> _bldg_cf == 0 -> no collision
        # Only fall damage: 50//10 * 1 = 5
        # After fall: mp_spent=2, remaining=3 >= 2 -> stand-up PSR attempted
        game.rng = ReplayRng([
            1, 2,    # PSR: 3 < 5 -> FAIL
            3,       # fall facing (no collision rolls — building collapsed)
            3, 3,    # fall hit loc: 6 -> RT
            1, 2,    # stand-up PSR: 3 < 5 -> FAIL
        ])
        result = game._execute_move(unit, [move], 0)

        assert result["fell"] is True
        assert unit.prone is True
        # Only fall damage (5) to RT, no collision damage anywhere
        assert unit.armor[Location.RT][0] == rt_armor_before - 5
        assert game.board._bldg_cf[8][7] == 0


# ---------------------------------------------------------------------------
# Class 5: Stand-up recovery after building PSR failure
# ---------------------------------------------------------------------------

class TestBuildingPsrRecovery:
    """Post-fall recovery: stand-up PSR and greedy walk."""

    def test_standup_after_fall_with_mp(self):
        """Fall at 1st hex (mp_spent=2), remaining=3 >= 2 -> stand-up."""
        game = _make_game_with_buildings({(8, 7): (40, 1, 1)})
        unit = game.rl_unit
        # walk_mp = 5, mp_spent at building = 2, remaining = 3

        move = {
            "dest_x": 8, "dest_y": 7, "facing": 0,
            "mp_used": 2, "hexes_moved": 1,
            "success_probability": 0.9,
            "path": ((8, 7),),
        }

        game.rng = ReplayRng([
            1, 2,    # building PSR: 3 < 5 -> FAIL
            4, 4,    # collision hit loc: 8 -> LT (4 dmg)
            3,       # fall facing
            3, 3,    # fall hit loc: 6 -> RT (5 dmg)
            3, 3,    # stand-up PSR: 6 >= 5 -> PASS
        ])
        result = game._execute_move(unit, [move], 0)

        assert result["stood_up"] is True
        assert unit.prone is False

    def test_no_standup_without_mp(self):
        """Fall deep in path, remaining MP < 2 -> can't stand."""
        # Building at (8, 5), 3 hexes away. mp_cost = 1+1+2 = 4
        # remaining = 5 - 4 = 1 < 2 -> no stand-up
        game = _make_game_with_buildings({(8, 5): (40, 1, 1)})
        unit = game.rl_unit

        move = {
            "dest_x": 8, "dest_y": 5, "facing": 0,
            "mp_used": 4, "hexes_moved": 3,
            "success_probability": 0.8,
            "path": ((8, 7), (8, 6), (8, 5)),
        }

        # hexes_moved=3 at building -> dist_mod=1, TN = 5+0+1 = 6
        game.rng = ReplayRng([
            1, 2,    # building PSR: 3 < 6 -> FAIL
            4, 4,    # collision hit loc: 8 -> LT (4 dmg)
            3,       # fall facing
            3, 3,    # fall hit loc: 6 -> RT (5 dmg)
        ])
        result = game._execute_move(unit, [move], 0)

        assert result["stood_up"] is False
        assert unit.prone is True
        assert result["recovery_dest"] == (8, 5)


# ---------------------------------------------------------------------------
# Class 6: Melee damage absorption in buildings
# ---------------------------------------------------------------------------

class TestMeleeBuildingAbsorption:
    """Physical attack damage absorbed by building when target is inside."""

    def test_kick_damage_absorbed_by_building(self):
        """Kick at target in building: building absorbs ceil(CF/10)."""
        board = _make_building_board({(8, 7): (40, 1, 1)})

        attacker = Unit(UNIT_TEMPLATES["Trebuchet TBT-5S"],
                        entity_id=0, owner=0)
        attacker.x, attacker.y, attacker.facing = 8, 8, 0

        target = Unit(UNIT_TEMPLATES["Trebuchet TBT-5S"],
                      entity_id=1, owner=1)
        target.x, target.y, target.facing = 8, 7, 3

        # Kick damage = floor(50/5) = 10
        # Building absorption = ceil(40/10) = 4
        # Damage to unit = 10 - 4 = 6
        assert kick_damage(attacker, 0) == 10

        attack = {"attack_type": "kick", "arm_or_leg_idx": 0,
                  "expected_damage": 10}

        rng = ReplayRng([
            3, 4,    # to-hit roll: 7 (hit)
            3,       # melee kick hit loc (1d6): 3 -> RL (front kick table)
        ])
        rl_armor_before = target.armor[Location.RL][0]  # 15

        result = _resolve_kick(attacker, target, 0, "front", False, rng,
                               board=board)

        assert result["hit"] is True
        assert result["damage"] == 6  # 10 - 4 absorbed
        assert target.armor[Location.RL][0] == rl_armor_before - 6
        assert board._bldg_cf[8][7] == 36  # 40 - 4
