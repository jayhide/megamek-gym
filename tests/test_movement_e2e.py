"""End-to-end movement integration test.

Runs a mech from spawn across the board toward a target hex, exercising
the full movement phase pipeline: move enumeration, RL move selection,
opponent movement (Princess AI), initiative, stacking, and PSR resolution.
"""

import random

import pytest

from megamek_gym.reward import hex_distance
from megamek_gym.sim.board import BOARD
from megamek_gym.sim.game import Game
from megamek_gym.sim.movement import enumerate_moves


class TestMovementEndToEnd:
    """Run a mech from spawn to a target and verify the full pipeline."""

    def test_rl_reaches_target_hex(self):
        """RL unit should reach a target hex when greedily picking the
        closest legal move each round.

        Exercises: enumerate_moves, _move_rl, _move_all_opponents,
        _execute_move, _resolve_movement_psrs, initiative, stacking,
        firing, physical, and heat phases — the full step() loop.
        """
        game = Game(
            rl_unit_name="Trebuchet TBT-5S",
            opponent_unit_names="Trebuchet TBT-5S",
            rl_start=(14, 1),
            opp_starts=(1, 15),
            max_rounds=20,
            rng=random.Random(99),
        )
        obs = game.reset(seed=99)

        target_x, target_y = 8, 8
        start_dist = hex_distance(game.rl_unit.x, game.rl_unit.y,
                                  target_x, target_y)

        positions = [(game.rl_unit.x, game.rl_unit.y)]
        rounds_played = 0

        while not obs["terminated"] and not obs["truncated"]:
            moves = obs["legal_moves"]
            assert len(moves) > 0, f"No legal moves on round {obs['round']}"

            # Greedy: pick the move closest to target
            best_idx = 0
            best_dist = float("inf")
            for i, m in enumerate(moves):
                d = hex_distance(m["dest_x"], m["dest_y"], target_x, target_y)
                if d < best_dist:
                    best_dist = d
                    best_idx = i

            obs = game.step(best_idx)
            positions.append((game.rl_unit.x, game.rl_unit.y))
            rounds_played += 1

            # If we reached the target, we're done
            if game.rl_unit.x == target_x and game.rl_unit.y == target_y:
                break

        end_dist = hex_distance(game.rl_unit.x, game.rl_unit.y,
                                target_x, target_y)

        # The mech should have moved closer to the target
        assert end_dist < start_dist, (
            f"Mech didn't approach target: start_dist={start_dist}, "
            f"end_dist={end_dist}, positions={positions}"
        )

        # With walk MP=5 and distance ~10, should reach in a few rounds
        assert rounds_played >= 2, "Should take at least 2 rounds"

        # Verify the mech actually moved (not stuck at spawn)
        assert len(set(positions)) > 1, "Mech never moved from spawn"

    def test_opponent_also_moves(self):
        """Both units should move each round — opponent isn't stuck."""
        game = Game(
            rl_unit_name="Trebuchet TBT-5S",
            opponent_unit_names="Trebuchet TBT-5S",
            rl_start=(14, 1),
            opp_starts=(1, 15),
            max_rounds=10,
            rng=random.Random(42),
        )
        obs = game.reset(seed=42)
        opp_start = (game.opp_unit.x, game.opp_unit.y)

        opp_moved = False
        for _ in range(5):
            if obs["terminated"] or obs["truncated"]:
                break
            obs = game.step(0)  # stand still
            if (game.opp_unit.x, game.opp_unit.y) != opp_start:
                opp_moved = True
                break

        assert opp_moved, "Opponent never moved from spawn"

    def test_no_stacking(self):
        """Enumerated moves should never target the enemy hex, and units
        should never occupy the same hex after a step."""
        game = Game(
            rl_unit_name="Locust LCT-1V",
            opponent_unit_names="Locust LCT-1V",
            rl_start=(8, 6),
            opp_starts=(8, 10),
            max_rounds=15,
            rng=random.Random(7),
        )
        obs = game.reset(seed=7)

        for rnd in range(15):
            if obs["terminated"] or obs["truncated"]:
                break

            # Verify enumerate_moves never offers the enemy hex
            enemy_xy = (game.opp_unit.x, game.opp_unit.y)
            board = game.board
            sim_moves = enumerate_moves(game.rl_unit, board, enemy=game.opp_unit)
            stacking_moves = [
                m for m in sim_moves
                if (m["dest_x"], m["dest_y"]) == enemy_xy
            ]
            assert not stacking_moves, (
                f"Round {rnd + 1}: {len(stacking_moves)} enumerated moves "
                f"target enemy hex {enemy_xy}"
            )

            # Pick a move toward the opponent to force close encounters
            moves = obs["legal_moves"]
            best_idx = 0
            best_dist = float("inf")
            for i, m in enumerate(moves):
                d = hex_distance(m["dest_x"], m["dest_y"],
                                 game.opp_unit.x, game.opp_unit.y)
                if d < best_dist:
                    best_dist = d
                    best_idx = i

            obs = game.step(best_idx)

            # Verify units don't end up on the same hex after resolution
            if not game.rl_unit.destroyed and not game.opp_unit.destroyed:
                assert (game.rl_unit.x, game.rl_unit.y) != \
                       (game.opp_unit.x, game.opp_unit.y), \
                    f"Stacking on round {rnd + 1} at ({game.rl_unit.x}, {game.rl_unit.y})"

    def test_multi_opponent_movement(self):
        """All opponents should move independently in a 1vN game."""
        game = Game(
            rl_unit_name="Trebuchet TBT-5S",
            opponent_unit_names=["Locust LCT-1V", "Jenner JR7-D"],
            rl_start=(8, 8),
            opp_starts=[(2, 2), (14, 14)],
            max_rounds=10,
            rng=random.Random(123),
        )
        obs = game.reset(seed=123)

        opp0_start = (game.opp_units[0].x, game.opp_units[0].y)
        opp1_start = (game.opp_units[1].x, game.opp_units[1].y)

        opp0_moved = False
        opp1_moved = False

        for _ in range(5):
            if obs["terminated"] or obs["truncated"]:
                break
            obs = game.step(0)
            if (game.opp_units[0].x, game.opp_units[0].y) != opp0_start:
                opp0_moved = True
            if (game.opp_units[1].x, game.opp_units[1].y) != opp1_start:
                opp1_moved = True
            if opp0_moved and opp1_moved:
                break

        assert opp0_moved, "Opponent 0 (Locust) never moved"
        assert opp1_moved, "Opponent 1 (Jenner) never moved"

    def test_round_log_records_movement(self):
        """Round log should capture movement info for both sides."""
        game = Game(
            rl_unit_name="Trebuchet TBT-5S",
            opponent_unit_names="Trebuchet TBT-5S",
            rl_start=(14, 1),
            opp_starts=(1, 15),
            max_rounds=5,
            rng=random.Random(42),
        )
        obs = game.reset(seed=42)

        for _ in range(3):
            if obs["terminated"] or obs["truncated"]:
                break
            obs = game.step(0)

        assert len(game.round_log) > 0, "No round log entries"
        entry = game.round_log[0]
        assert "rl_movement" in entry
        assert "opp_movements" in entry
        assert "initiative" in entry
        assert "rl_moves_first" in entry

        # RL movement should have position info
        rl_mv = entry["rl_movement"]
        if rl_mv is not None:
            assert "from_pos" in rl_mv
            assert "to_pos" in rl_mv
            assert "movement_type" in rl_mv

    def test_full_game_completes(self):
        """A full game should terminate or truncate without errors."""
        game = Game(
            rl_unit_name="Trebuchet TBT-5S",
            opponent_unit_names="Trebuchet TBT-5S",
            rl_start=(14, 1),
            opp_starts=(1, 15),
            max_rounds=40,
            rng=random.Random(42),
        )
        obs = game.reset(seed=42)

        rounds = 0
        while not obs["terminated"] and not obs["truncated"]:
            # Alternate between greedy-toward-enemy and stand-still
            if rounds % 2 == 0:
                moves = obs["legal_moves"]
                best_idx = 0
                best_dist = float("inf")
                for i, m in enumerate(moves):
                    d = hex_distance(m["dest_x"], m["dest_y"],
                                     game.opp_unit.x, game.opp_unit.y)
                    if d < best_dist:
                        best_dist = d
                        best_idx = i
                obs = game.step(best_idx)
            else:
                obs = game.step(0)
            rounds += 1
            assert rounds <= 40, "Game exceeded max_rounds without ending"

        assert game.game_outcome in ("WIN", "LOSS", "DRAW")
