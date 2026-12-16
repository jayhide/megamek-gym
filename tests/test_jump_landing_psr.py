"""Tests for jump landing PSR mechanics (water landing, terrain modifiers).

A jump landing in water rolls the base piloting target + 0 at every depth
("jumping into depth N water", Entity.checkWaterMove, Entity.java:9672-9678,
upstream ``4407c2de2e``; T-211); walking into water keeps -1 / 0 / +1."""

import random

import pytest

from megamek_gym.sim.board import Board, HexData, Terrain
from megamek_gym.sim.game import Game
from megamek_gym.sim.movement import (
    _PSR_PROBS,
    _enumerate_jump_moves,
    enumerate_moves,
)
from megamek_gym.sim.replay_rng import ReplayRng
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

        # Water PSR: 1+2=3 (fail, TN=5), fall direction 0 (front table), hit loc: 3+4=7,
        # the breach roll of that location 1+1 (holds), the pilot's roll 6+6
        # (hull breach, 2026-11-29: a fall into water makes every location wet, so the group's location rolls for a breach before the pilot's roll: 1+1, holds)
        game.rng = ReplayRng([1, 2, 0, 3, 4, 1, 1, 6, 6])
        result = game._execute_move(unit, [move], 0)

        assert result["fell"] is True
        assert unit.prone is True
        # A failed water-landing roll is a fall from the surface to the floor
        # (Java rolls it with the unit at elevation 0, MovePathHandler.java:
        # 845-853): round(35 / 10) x (1 + 1) / 2 = 4, all of it under water.
        # Until 2026-11-30 this was 2, the damage of a fall in place in
        # depth-1 water (the Java trace of 2026-11-25 was a failed get-up);
        # 47 Java jumps that fail this roll replay on 4
        # (tests/test_breach_replay.py::TestMoveReplay).
        assert result["fall_damage"] == 4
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

        # Water PSR target = 5 (flat 0), need roll >= 5. Dice: 2+3=5 (pass)
        game.rng = ReplayRng([2, 3])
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

        # Damage PSR: 4+4=8 (pass, TN=8)
        # Water PSR: 3+3=6 (fail, TN=8), facing=2, hit loc: 3+4=7, breach roll 1+1
        # (hull breach, 2026-11-29: a fall into water makes every location wet, so the group's location rolls for a breach before the pilot's roll: 1+1, holds)
        game.rng = ReplayRng([4, 4, 3, 3, 2, 3, 4, 1, 1, 6, 6])
        result = game._execute_move(unit, [move], 0)

        assert result["fell"] is True
        assert unit.prone is True
        assert result["psr_reason"] == "water_landing"
        assert result["psr_target"] == 8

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

        # Damage PSR: 3+4=7 (fail, TN=8), facing=1, hit loc: 4+3=7
        # After fall: unit is prone, water PSR should be skipped.
        # Breach roll 1+1 after the hit location
        # (hull breach, 2026-11-29: a fall into water makes every location wet, so the group's location rolls for a breach before the pilot's roll: 1+1, holds)
        rng = ReplayRng([3, 4, 1, 4, 3, 1, 1, 6, 6])
        game.rng = rng
        result = game._execute_move(unit, [move], 0)

        assert result["fell"] is True
        assert unit.prone is True
        # Should NOT have "water_landing" reason — fell from damage PSR
        assert result.get("psr_reason") is None or result["psr_reason"] != "water_landing"
        # 2 for damage PSR + 1 facing + 2 for hit location + 2 for the breach
        # roll + 2 for the pilot (no water PSR)
        assert rng.consumed == 9          # + the pilot's roll to avoid damage

    @pytest.mark.parametrize("depth, psr, avoid", [(1, 5, 5), (2, 5, 6), (3, 5, 7)])
    def test_failed_water_landing_pilot_roll_counts_the_depth(self, depth, psr, avoid):
        """The pilot's roll to avoid damage after a failed water-landing roll
        has the height of the fall: Java rolls the check with the unit at
        elevation 0 (MovePathHandler.java:845-853), the in-place fall has the
        height elevation + depth (``doEntityFall(entity, roll)``,
        TWGameManager.java:24934-24958) and ``checkPilotAvoidFallDamage``
        adds height - 1 to the failed roll (:24755, :24844-24846). Jenner
        (piloting 5): the water roll is 5 + 0 at every depth (the jump's flat
        modifier, T-211; the walking table gave 4 / 5 / 6), the avoid roll
        that + 0 / + 1 / + 2. Until 2026-11-30 the sim passed
        height 0 (avoid 4 / 5 / 6), the review's finding A1; depth 2 is the
        Downtown pond at (7, 8)."""
        game = _make_game_with_water(water_hexes={(8, 5): depth})
        unit = game.rl_unit

        class _Ones:            # every die a 1: the water roll fails (2)
            def randint(self, a, b):
                return a

            def random(self):
                return 0.0

        game.rng = _Ones()
        move = {
            "dest_x": 8, "dest_y": 5, "facing": 0,
            "mp_used": 3, "hexes_moved": 3,
            "success_probability": 1.0,
            "path": ((8, 8), (8, 5)),
            "is_jump": True,
        }
        result = game._execute_move(unit, [move], 0)

        assert result["fell"] is True and result["psr_reason"] == "water_landing"
        assert result["psr_target"] == psr
        assert result["pilot_avoid_target"] == avoid
        assert result["pilot_avoid_roll"] == 2 and result["pilot_hit"]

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

        # Water PSR target = 5 (piloting) + 0 (a jump: no depth modifier) = 5
        expected_prob = _PSR_PROBS[5]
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
        # Water PSR target = 5 + 3 + 0 = 8
        damage_prob = _PSR_PROBS[8]
        water_prob = _PSR_PROBS[8]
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
        """Depth 2 and depth 3+ water: the jump's flat 0 as well."""
        board = _make_water_board(water_hexes={(8, 5): 2, (8, 6): 3})
        unit = _make_jenner()
        unit.deploy(8, 8, 0)

        moves = _enumerate_jump_moves(unit, board)

        # Depth 2: target = 5 + 0 = 5
        depth2_moves = [m for m in moves if m["dest_x"] == 8 and m["dest_y"] == 5]
        assert len(depth2_moves) > 0
        for m in depth2_moves:
            assert m["success_probability"] == pytest.approx(_PSR_PROBS[5])

        # Depth 3: target = 5 + 0 = 5 (the walking table's +1 is gone)
        depth3_moves = [m for m in moves if m["dest_x"] == 8 and m["dest_y"] == 6]
        assert len(depth3_moves) > 0
        for m in depth3_moves:
            assert m["success_probability"] == pytest.approx(_PSR_PROBS[5])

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

        all_moves = enumerate_moves(unit, board, enemy=None)
        water_jumps = [m for m in all_moves
                       if m.get("is_jump") and m["dest_x"] == 8 and m["dest_y"] == 5]
        # Should be filtered out by fall tolerance
        assert len(water_jumps) == 0


class TestClimbOffDeckLanding:
    """Princess's jump onto a bridge deck over water that her enumerator
    wrapped in CLIMB_MODE_ON ... CLIMB_MODE_OFF (PathEnumerator
    .adjustPathForBridge: a bridge whose CF holds her weight): the last step
    is out of climb mode, so the landing rolls for the water below
    (SharedUtility.java:637-641 in her path's success probability,
    MovePathHandler.java:842-845 in the move). Pinned against stored Java
    decisions by tests/test_princess_readiness.py (her UrbanMech's landings on
    the BattleForce 2 deck (2, 6)); here the rule and the move's roll."""

    BF2 = "Map Set 6/16x17 BattleForce 2"

    def _board(self):
        from pathlib import Path
        root = Path(__file__).resolve().parents[1]
        return Board.from_file(root.parent / "megamek" / "megamek" / "data" / "boards"
                               / (self.BF2 + ".board"))

    def _deck(self, moves):
        return [m for m in moves if m.get("is_jump") and (m["dest_x"], m["dest_y"]) == (2, 6)]

    def test_candidates_roll_when_the_bridge_holds_her(self):
        from megamek_gym.sim import princess_paths as pp
        board = self._board()
        assert board._bridge_cf[2][6] == 40 and board._depth[2][6] == 1
        u = Unit(UNIT_TEMPLATES["UrbanMech UM-R60"], entity_id=1, owner=0)    # 30 t
        u.reset_state()
        u.x, u.y, u.facing = 1, 5, 2
        deck = self._deck(pp.candidate_paths(u, board, []))
        assert len(deck) == 6
        assert all(m["climb_off"] and m["success_probability"] == _PSR_PROBS[5] for m in deck)
        # the RL list (no bridge wrapping): no roll on the deck
        assert all(m["success_probability"] == 1.0 for m in self._deck(enumerate_moves(u, board)))

    @pytest.mark.parametrize("climb_off, fell", [(True, True), (False, False)])
    def test_the_move_rolls(self, climb_off, fell):
        game = Game(rl_unit_name="Jenner JR7-D", opponent_unit_names="Jenner JR7-D",
                    rl_start=(1, 5), opp_starts=(12, 12), board=self._board(),
                    rng=random.Random(1))
        game.reset()
        unit = game.rl_unit
        unit.x, unit.y, unit.facing = 1, 5, 2
        move = {"dest_x": 2, "dest_y": 6, "facing": 2, "mp_used": 1, "hexes_moved": 1,
                "success_probability": _PSR_PROBS[5], "path": ((1, 5), (2, 6)),
                "is_jump": True}
        if climb_off:
            move["climb_off"] = True
        # 1+1 = 2 < 5: the water roll fails (then the fall's own dice)
        game.rng = ReplayRng([1, 1] + [3] * 40)
        result = game._execute_move(unit, [move], 0)
        assert result["fell"] is fell
        if fell:
            assert result["psr_reason"] == "water_landing" and result["psr_target"] == 5
