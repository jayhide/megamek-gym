"""Tests for jump landing PSR mechanics (water landing, terrain modifiers)."""

import random

import pytest

from megamek_gym.sim.board import Board, HexData, Terrain
from megamek_gym.sim.game import Game
from megamek_gym.sim.movement import (
    _PSR_PROBS,
    _enumerate_jump_moves,
    enumerate_moves,
    water_psr_modifier,
)
from megamek_gym.sim.unit import UNIT_TEMPLATES, Unit


def _make_water_board(water_hexes: dict[tuple[int, int], int] | None = None,
                      width: int = 16, height: int = 17) -> Board:
    """Create a Woodland-sized board with specified water hexes.

    water_hexes: mapping of (x, y) -> depth for water hexes.
    All other hexes are clear at elevation 0.
    """
    if water_hexes is None:
        water_hexes = {}
    hexes = {}
    for x in range(width):
        for y in range(height):
            if (x, y) in water_hexes:
                depth = water_hexes[(x, y)]
                hexes[(x, y)] = HexData(0, Terrain.WATER, depth=depth)
            else:
                hexes[(x, y)] = HexData(0, Terrain.CLEAR)
    return Board(width, height, hexes)


def _make_jenner(entity_id: int = 1, owner: int = 0) -> Unit:
    return Unit(UNIT_TEMPLATES["Jenner JR7-D"], entity_id=entity_id, owner=owner)


def _make_game_with_water(water_hexes, rl_start=(8, 8), opp_start=(8, 14),
                          seed=42):
    """Create a Game with Jenner vs Jenner on a board with water."""
    board = _make_water_board(water_hexes)
    game = Game(
        rl_unit_name="Jenner JR7-D",
        opponent_unit_names="Jenner JR7-D",
        rl_start=rl_start,
        opp_starts=opp_start,
        board=board,
        rng=random.Random(seed),
    )
    game.reset()
    return game


class TestJumpWaterPsrExecution:
    """Test water PSR checks during jump landing execution."""

    def test_jump_water_psr_fail(self):
        """Undamaged Jenner jumps to depth-1 water, PSR fails -> falls."""
        # Water hex at (8, 5), within jump range of start (8, 8)
        game = _make_game_with_water(water_hexes={(8, 5): 1})

        # Undamaged Jenner: water PSR target = 5 (piloting) + (-1) (depth 1) = 4
        # Roll < 4 means fail. We need roll = 3 (dice: 1+2).
        # Sequence: d6×2 for PSR, randint(0,5) for fall facing,
        # d6×2 for hit location roll
        class MockRng:
            def __init__(self):
                # Water PSR: 1+2=3 (fail), hit loc: 3+4=7
                self._d6_values = [1, 2, 3, 4]
                self._d6_idx = 0
                self._randint_idx = 0
            def randint(self, a, b):
                if a == 1 and b == 6:
                    val = self._d6_values[self._d6_idx]
                    self._d6_idx += 1
                    return val
                return 3  # fall facing
            def random(self):
                return 0.5

        unit = game.rl_unit
        assert unit.gyro_hits == 0
        assert not any(unit.hip_hits)

        move = {
            "dest_x": 8, "dest_y": 5, "facing": 0,
            "mp_used": 3, "hexes_moved": 3,
            "success_probability": 1.0,
            "path": ((8, 8), (8, 5)),
            "is_jump": True,
        }

        game.rng = MockRng()
        result = game._execute_move(unit, [move], 0)

        assert result["fell"] is True
        assert unit.prone is True
        # Fall damage = 35 // 10 = 3
        assert result["fall_damage"] == 3
        assert result["psr_reason"] == "water_landing"

    def test_jump_water_psr_pass(self):
        """Undamaged Jenner jumps to depth-1 water, PSR passes -> no fall."""
        game = _make_game_with_water(water_hexes={(8, 5): 1})
        unit = game.rl_unit

        move = {
            "dest_x": 8, "dest_y": 5, "facing": 0,
            "mp_used": 3, "hexes_moved": 3,
            "success_probability": 1.0,
            "path": ((8, 8), (8, 5)),
            "is_jump": True,
        }

        # Water PSR target = 4, need roll >= 4. Dice: 2+3=5 (pass)
        class MockRng:
            def __init__(self):
                self._d6_values = [2, 3]
                self._d6_idx = 0
            def randint(self, a, b):
                if a == 1 and b == 6:
                    val = self._d6_values[self._d6_idx]
                    self._d6_idx += 1
                    return val
                return 0
            def random(self):
                return 0.5

        game.rng = MockRng()
        result = game._execute_move(unit, [move], 0)

        assert result["fell"] is False
        assert unit.prone is False

    def test_jump_damage_psr_pass_water_psr_fail(self):
        """Damaged Jenner: passes damage PSR but fails water PSR."""
        game = _make_game_with_water(water_hexes={(8, 5): 1})
        unit = game.rl_unit
        unit.gyro_hits = 1  # Damage PSR target = 5 + 3 = 8

        move = {
            "dest_x": 8, "dest_y": 5, "facing": 0,
            "mp_used": 3, "hexes_moved": 3,
            "success_probability": 0.5,
            "path": ((8, 8), (8, 5)),
            "is_jump": True,
        }

        # Damage PSR target = 8 (piloting 5 + gyro 3)
        # Water PSR target = 5 + 3 + (-1) = 7
        # Sequence: damage PSR d6×2 (4+4=8, pass), water PSR d6×2 (3+3=6, fail),
        # fall facing randint, hit location d6×2
        class MockRng:
            def __init__(self):
                # Damage PSR: 4+4=8 (pass)
                # Water PSR: 3+3=6 (fail, target 7)
                # Hit location: 3+4=7
                self._d6_values = [4, 4, 3, 3, 3, 4]
                self._d6_idx = 0
            def randint(self, a, b):
                if a == 1 and b == 6:
                    val = self._d6_values[self._d6_idx]
                    self._d6_idx += 1
                    return val
                return 2  # fall facing
            def random(self):
                return 0.5

        game.rng = MockRng()
        result = game._execute_move(unit, [move], 0)

        assert result["fell"] is True
        assert unit.prone is True
        assert result["psr_reason"] == "water_landing"
        assert result["psr_target"] == 7

    def test_jump_damage_psr_fails_skips_water(self):
        """Damaged Jenner fails damage PSR -> already prone, water PSR skipped."""
        game = _make_game_with_water(water_hexes={(8, 5): 1})
        unit = game.rl_unit
        unit.gyro_hits = 1  # Damage PSR target = 8

        move = {
            "dest_x": 8, "dest_y": 5, "facing": 0,
            "mp_used": 3, "hexes_moved": 3,
            "success_probability": 0.5,
            "path": ((8, 8), (8, 5)),
            "is_jump": True,
        }

        # Damage PSR: 3+4=7 (fail, target 8)
        # After fall: unit is prone, water PSR should be skipped.
        # Fall uses: randint(0,5) for facing, then d6(2) for hit location
        d6_calls = []

        class MockRng:
            def __init__(self):
                # Damage PSR: 3+4=7 (fail)
                # Hit location roll: 4+3=7
                self._d6_values = [3, 4, 4, 3]
                self._d6_idx = 0
                self._randint_values = [1]  # fall facing
                self._randint_idx = 0
            def randint(self, a, b):
                if a == 1 and b == 6:
                    val = self._d6_values[self._d6_idx]
                    self._d6_idx += 1
                    d6_calls.append(val)
                    return val
                val = self._randint_values[self._randint_idx % len(self._randint_values)]
                self._randint_idx += 1
                return val
            def random(self):
                return 0.5

        game.rng = MockRng()
        result = game._execute_move(unit, [move], 0)

        assert result["fell"] is True
        assert unit.prone is True
        # Should NOT have "water_landing" reason — fell from damage PSR
        assert result.get("psr_reason") is None or result["psr_reason"] != "water_landing"
        # Only 4 d6 calls: 2 for damage PSR + 2 for hit location (no water PSR)
        assert len(d6_calls) == 4

    def test_jump_to_dry_hex_no_water_psr(self):
        """Jump to dry hex with water elsewhere on board -> no water PSR."""
        game = _make_game_with_water(water_hexes={(8, 3): 1})
        unit = game.rl_unit

        # Jump to (8, 5) which is dry
        move = {
            "dest_x": 8, "dest_y": 5, "facing": 0,
            "mp_used": 3, "hexes_moved": 3,
            "success_probability": 1.0,
            "path": ((8, 8), (8, 5)),
            "is_jump": True,
        }

        result = game._execute_move(unit, [move], 0)
        assert result["fell"] is False
        assert unit.prone is False


class TestJumpEnumerationProbability:
    """Test that jump move enumeration includes water PSR in success_probability."""

    def test_undamaged_water_destination(self):
        """Undamaged Jenner: water hex should have water PSR probability."""
        board = _make_water_board(water_hexes={(8, 5): 1})
        unit = _make_jenner()
        unit.deploy(8, 8, 0)

        moves = _enumerate_jump_moves(unit, board, enemy_xy=(8, 14))

        # Find a move to the water hex
        water_moves = [m for m in moves if m["dest_x"] == 8 and m["dest_y"] == 5]
        assert len(water_moves) > 0

        # Water PSR target = 5 (piloting) + (-1) (depth 1) = 4
        expected_prob = _PSR_PROBS[4]
        for m in water_moves:
            assert m["success_probability"] == pytest.approx(expected_prob)

        # Dry hex should have probability 1.0
        dry_moves = [m for m in moves if m["dest_x"] == 8 and m["dest_y"] == 6]
        assert len(dry_moves) > 0
        for m in dry_moves:
            assert m["success_probability"] == 1.0

    def test_damaged_unit_water_destination(self):
        """Damaged Jenner: both damage PSR and water PSR affect probability."""
        board = _make_water_board(water_hexes={(8, 5): 1})
        unit = _make_jenner()
        unit.deploy(8, 8, 0)
        unit.gyro_hits = 1

        moves = _enumerate_jump_moves(unit, board, enemy_xy=(8, 14))

        # Damage PSR target = 5 + 3 = 8
        # Water PSR target = 5 + 3 + (-1) = 7
        damage_prob = _PSR_PROBS[8]
        water_prob = _PSR_PROBS[7]
        expected_water = damage_prob * water_prob

        water_moves = [m for m in moves if m["dest_x"] == 8 and m["dest_y"] == 5]
        assert len(water_moves) > 0
        for m in water_moves:
            assert m["success_probability"] == pytest.approx(expected_water)

        # Dry hex: only damage PSR
        dry_moves = [m for m in moves if m["dest_x"] == 8 and m["dest_y"] == 6]
        assert len(dry_moves) > 0
        for m in dry_moves:
            assert m["success_probability"] == pytest.approx(damage_prob)

    def test_deep_water_higher_target(self):
        """Depth 2 and depth 3+ water should use correct modifiers."""
        board = _make_water_board(water_hexes={(8, 5): 2, (8, 6): 3})
        unit = _make_jenner()
        unit.deploy(8, 8, 0)

        moves = _enumerate_jump_moves(unit, board)

        # Depth 2: target = 5 + 0 = 5
        depth2_moves = [m for m in moves if m["dest_x"] == 8 and m["dest_y"] == 5]
        assert len(depth2_moves) > 0
        for m in depth2_moves:
            assert m["success_probability"] == pytest.approx(_PSR_PROBS[5])

        # Depth 3: target = 5 + 1 = 6
        depth3_moves = [m for m in moves if m["dest_x"] == 8 and m["dest_y"] == 6]
        assert len(depth3_moves) > 0
        for m in depth3_moves:
            assert m["success_probability"] == pytest.approx(_PSR_PROBS[6])

    def test_fall_tolerance_filters_risky_water(self):
        """Heavily damaged unit jumping into water should be filtered by fall tolerance."""
        board = _make_water_board(water_hexes={(8, 5): 2})
        unit = _make_jenner()
        unit.deploy(8, 8, 0)
        # 1 gyro hit + both hips damaged -> very high PSR targets
        unit.gyro_hits = 1
        unit.hip_hits[0] = True
        unit.hip_hits[1] = True
        # Damage PSR target = 5 + 3 + 2 + 2 = 12
        # Water PSR target = 5 + 3 + 2 + 2 + 0 = 12
        # Combined prob = _PSR_PROBS[12] * _PSR_PROBS[12] = (1/36)^2 ≈ 0.00077
        # This should be filtered out (< 0.3)

        all_moves = enumerate_moves(unit, board, enemy=None, algorithm="bfs")
        water_jumps = [m for m in all_moves
                       if m.get("is_jump") and m["dest_x"] == 8 and m["dest_y"] == 5]
        # Should be filtered out by fall tolerance
        assert len(water_jumps) == 0
