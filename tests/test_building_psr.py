"""Tests for building roof movement and melee absorption.

Roof steps (the only building steps with climb mode ON) resolve with no
PSR, no CF damage and no collision, in both move enumeration and
game_movement.py; melee damage against a unit in a building is absorbed.
"""

import copy
import random

import pytest

from megamek_gym.sim.board import Board, HexData, Terrain
from megamek_gym.sim.game import Game
from megamek_gym.sim.melee import kick_damage, resolve_physical_attack
from megamek_gym.sim.movement import enumerate_moves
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
# Class 1: Roof steps resolve with no roll and no building damage
# ---------------------------------------------------------------------------

def _roof_move(path, mp_used):
    dx, dy = path[-1]
    return {
        "dest_x": dx, "dest_y": dy, "facing": 0,
        "mp_used": mp_used, "hexes_moved": len(path),
        "success_probability": 1.0,
        "path": tuple(path),
    }


class TestRoofStepNoPsr:
    """With climb mode ON a mech stepping onto a building ends on the roof.

    Java rolls ``rollMovementInBuilding`` and calls ``passBuildingWall`` only
    for steps that end INSIDE a building (``Entity.checkMovementInBuilding``
    bit 2); a roof step returns 4, so there is no PSR, no CF damage and no
    collision.  Cross-validated on City (Downtown) by
    ``test_val_downtown.py`` (Java reports success probability 1.0 for every
    roof move).
    """

    @pytest.mark.parametrize("bldg_type", [1, 2, 3, 4])
    def test_no_roll_no_damage_any_type(self, bldg_type):
        """Light through hardened: no dice consumed, CF and armor untouched."""
        game = _make_game_with_buildings({(8, 7): (60, bldg_type, 1)})
        unit = game.rl_unit
        armor_before = copy.deepcopy(unit.armor)

        # An empty ReplayRng raises if any die is rolled.
        game.rng = ReplayRng([])
        result = game._execute_move(unit, [_roof_move([(8, 7)], 2)], 0)

        assert result["fell"] is False
        assert unit.prone is False
        assert (unit.x, unit.y) == (8, 7)
        assert game.board._bldg_cf[8][7] == 60
        assert unit.armor == armor_before

    def test_no_roll_after_long_approach(self):
        """No distance-based roll either: 3 hexes moved before the roof."""
        game = _make_game_with_buildings({(8, 5): (40, 1, 1)})
        unit = game.rl_unit

        game.rng = ReplayRng([])
        result = game._execute_move(
            unit, [_roof_move([(8, 7), (8, 6), (8, 5)], 4)], 0)

        assert result["fell"] is False
        assert (unit.x, unit.y) == (8, 5)
        assert game.board._bldg_cf[8][5] == 40

    def test_roof_to_roof_no_roll(self):
        """Walking across adjacent roofs of one building rolls nothing."""
        game = _make_game_with_buildings(
            {(8, 8): (120, 4, 3), (8, 7): (120, 4, 3), (8, 6): (120, 4, 3)})
        unit = game.rl_unit

        game.rng = ReplayRng([])
        result = game._execute_move(
            unit, [_roof_move([(8, 7), (8, 6)], 2)], 0)

        assert result["fell"] is False
        assert (unit.x, unit.y) == (8, 6)
        assert game.board._bldg_cf[8][7] == 120
        assert game.board._bldg_cf[8][6] == 120


class TestRoofMoveEnumeration:
    """Move enumeration reports no fall risk for roof steps."""

    @pytest.mark.parametrize("bldg_type", [1, 2, 3, 4])
    def test_roof_moves_have_full_success_probability(self, bldg_type):
        bldgs = {(x, y): (120, bldg_type, 3)
                 for x in range(6, 11) for y in range(5, 10)}
        board = _make_building_board(bldgs)
        unit = Unit(UNIT_TEMPLATES["Trebuchet TBT-5S"], entity_id=0, owner=0)
        unit.x, unit.y, unit.facing = 8, 8, 0

        moves = enumerate_moves(unit, board)
        dests = {(m["dest_x"], m["dest_y"]) for m in moves}

        assert all(m["success_probability"] == 1.0 for m in moves)
        # The whole walk range across the roof is reachable (hardened used to
        # be cut off entirely by a +5 building PSR).
        assert (8, 5) in dests and (8, 3) not in dests
        assert len(dests) > 10


# ---------------------------------------------------------------------------
# Class 6: Melee damage absorption in buildings
# ---------------------------------------------------------------------------

class TestMeleeBuildingAbsorption:
    """A kick at a mek on a building's roof: no absorption (buildings step B4).
    Java absorbs only for a target inside (``Compute.isInBuilding``,
    TWGameManager.java:12068-12077); a target inside is never kicked by
    Princess (she attacks the building, ``melee.building_attack_options``).
    Until B4 the sim absorbed ``ceil(CF / 10)`` on any unit on a building hex."""

    def test_kick_on_a_roof_not_absorbed(self):
        board = _make_building_board({(8, 7): (40, 1, 1)})

        attacker = Unit(UNIT_TEMPLATES["Trebuchet TBT-5S"],
                        entity_id=0, owner=0)
        attacker.x, attacker.y, attacker.facing = 8, 8, 0

        target = Unit(UNIT_TEMPLATES["Trebuchet TBT-5S"],
                      entity_id=1, owner=1)
        target.x, target.y, target.facing = 8, 7, 3     # on the roof (hex elevation)

        assert kick_damage(attacker, 0) == 10
        attack = {"attack_type": "kick", "arm_or_leg_idx": 0,
                  "expected_damage": 10}
        rng = ReplayRng([
            3, 4,    # to-hit roll: 7 (hit)
            3,       # melee kick hit loc (1d6): 3 -> RL (front kick table)
        ])
        rl_armor_before = target.armor[Location.RL][0]

        result = resolve_physical_attack(attacker, target, attack, rng, board=board)

        assert result["hit"] is True
        assert result["damage"] == 10
        assert target.armor[Location.RL][0] == rl_armor_before - 10
        assert board._bldg_cf[8][7] == 40
