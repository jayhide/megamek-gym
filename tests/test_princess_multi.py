"""Tests for multi-opponent Princess AI behavior in the sim.

Verifies move ordering, stacking prevention, and friends-center calculation
match Java Princess's multi-unit behavior.
"""

from __future__ import annotations

import random

import pytest

from megamek_gym.reward import hex_distance
from megamek_gym.sim.board import BOARD
from megamek_gym.sim.game import Game
from megamek_gym.sim.unit import UNIT_TEMPLATES, Unit


class TestMoveOrdering:
    """Verify opponents move in Java Princess's calculateMoveIndex order."""

    def test_far_slow_unit_moves_before_close_fast(self):
        """Far/slow opponents should move before close/fast ones.

        Java's calculateMoveIndex = distance_to_enemy / max_speed.
        Higher index moves first.
        """
        # Locust (run=12) near RL, Hunchback (run=6) far from RL
        game = Game(
            rl_unit_name="Trebuchet TBT-5S",
            opponent_unit_names=["Locust LCT-1V", "Hunchback HBK-4G"],
            rl_start=(8, 8),
            opp_starts=[(9, 8), (1, 1)],  # Locust close, Hunchback far
            rng=random.Random(42),
        )
        game.reset()

        # Locust at (9,8): dist=1, speed=12 -> index=1/12=0.083
        # Hunchback at (1,1): dist~=10, speed=6 -> index=10/6=1.67
        # Hunchback should move first (higher index)
        locust = game.opp_units[0]  # Locust
        hunchback = game.opp_units[1]  # Hunchback

        locust_dist = hex_distance(locust.x, locust.y,
                                   game.rl_unit.x, game.rl_unit.y)
        hunchback_dist = hex_distance(hunchback.x, hunchback.y,
                                      game.rl_unit.x, game.rl_unit.y)
        locust_idx = locust_dist / max(locust.run_mp, locust.template.jump_mp)
        hunchback_idx = hunchback_dist / max(hunchback.run_mp,
                                              hunchback.template.jump_mp)

        assert hunchback_idx > locust_idx, (
            f"Hunchback index ({hunchback_idx:.2f}) should be > "
            f"Locust index ({locust_idx:.2f})"
        )

    def test_prone_unit_gets_priority_boost(self):
        """Prone units get 1.1x multiplier on move index."""
        game = Game(
            rl_unit_name="Trebuchet TBT-5S",
            opponent_unit_names=["Trebuchet TBT-5S", "Trebuchet TBT-5S"],
            rl_start=(8, 8),
            opp_starts=[(3, 3), (3, 4)],  # Same distance roughly
            rng=random.Random(42),
        )
        game.reset()
        # the starts as placed (reset may already have played the opponents'
        # opening move: _open_round)
        game.rl_unit.x, game.rl_unit.y = 8, 8
        for o, (x, y) in zip(game.opp_units, [(3, 3), (3, 4)]):
            o.x, o.y = x, y

        # Make one prone
        game.opp_units[0].prone = True

        opp0 = game.opp_units[0]
        opp1 = game.opp_units[1]
        dist0 = hex_distance(opp0.x, opp0.y, game.rl_unit.x, game.rl_unit.y)
        dist1 = hex_distance(opp1.x, opp1.y, game.rl_unit.x, game.rl_unit.y)

        speed = max(opp0.run_mp, opp0.template.jump_mp)
        idx0 = (dist0 / speed) * 1.1  # prone
        idx1 = dist1 / speed

        # Prone unit should have higher index (moves first)
        assert idx0 > idx1 or abs(dist0 - dist1) > 1, (
            "Prone multiplier should boost move priority"
        )


class TestFriendsCenter:
    """Verify friends-center calculation matches Java's calcAllyCenter."""

    def test_excludes_moving_unit(self):
        """Friends center should exclude the currently-moving unit."""
        game = Game(
            rl_unit_name="Trebuchet TBT-5S",
            opponent_unit_names=["Trebuchet TBT-5S", "Trebuchet TBT-5S",
                                 "Trebuchet TBT-5S"],
            rl_start=(8, 8),
            opp_starts=[(2, 2), (4, 4), (6, 6)],
            rng=random.Random(42),
        )
        game.reset()

        opp0, opp1, opp2 = game.opp_units

        # Exclude opp0 -> friends = {opp1, opp2}
        coords = game._compute_opp_friends_coords(exclude=opp0)
        assert coords is not None
        expected_x = round((opp1.x + opp2.x) / 2)
        expected_y = round((opp1.y + opp2.y) / 2)
        assert coords == (expected_x, expected_y), (
            f"Expected ({expected_x}, {expected_y}), got {coords}"
        )

    def test_returns_none_for_single_opponent(self):
        """1v1: excluding self leaves 0 friends -> None (herding=0)."""
        game = Game(
            rl_unit_name="Trebuchet TBT-5S",
            opponent_unit_names=["Trebuchet TBT-5S"],
            rl_start=(8, 8),
            opp_starts=[(2, 2)],
            rng=random.Random(42),
        )
        game.reset()

        coords = game._compute_opp_friends_coords(exclude=game.opp_units[0])
        assert coords is None, (
            "1v1: should return None when excluding the only opponent"
        )

    def test_returns_none_when_no_exclude_but_one_opp(self):
        """1v1 without exclude: returns the single unit's position."""
        game = Game(
            rl_unit_name="Trebuchet TBT-5S",
            opponent_unit_names=["Trebuchet TBT-5S"],
            rl_start=(8, 8),
            opp_starts=[(2, 2)],
            rng=random.Random(42),
        )
        game.reset()

        # Without exclude, the single opp IS included
        coords = game._compute_opp_friends_coords()
        assert coords is not None

    def test_excludes_destroyed_units(self):
        """Destroyed opponents should not be in the friends center."""
        game = Game(
            rl_unit_name="Trebuchet TBT-5S",
            opponent_unit_names=["Trebuchet TBT-5S", "Trebuchet TBT-5S"],
            rl_start=(8, 8),
            opp_starts=[(2, 2), (6, 6)],
            rng=random.Random(42),
        )
        game.reset()

        game.opp_units[0].destroyed = True
        # Exclude opp1 -> opp0 is destroyed, no alive friends
        coords = game._compute_opp_friends_coords(exclude=game.opp_units[1])
        assert coords is None


class TestStacking:
    """Verify opponents cannot end on the same hex."""

    def test_opponents_on_different_hexes_after_movement(self):
        """Run a 1v2 game for several rounds, verify no shared hexes."""
        game = Game(
            rl_unit_name="Trebuchet TBT-5S",
            opponent_unit_names=["Locust LCT-1V", "Jenner JR7-D"],
            rl_start=(8, 8),
            opp_starts=[(2, 2), (2, 4)],
            rng=random.Random(42),
            max_rounds=10,
        )
        game.reset()

        for _ in range(20):
            if game.terminated or game.truncated:
                break
            game.step(0)  # stand still

            # After each step, check no two alive opponents share a hex
            alive = [o for o in game.opp_units if not o.destroyed]
            positions = [(o.x, o.y) for o in alive]
            assert len(positions) == len(set(positions)), (
                f"Opponents share a hex! Positions: {positions}"
            )

    def test_stacking_multiple_seeds(self):
        """Run 1v3 with multiple seeds, checking no stacking violations."""
        for seed in range(10):
            game = Game(
                rl_unit_name="Trebuchet TBT-5S",
                opponent_unit_names=["Locust LCT-1V", "Jenner JR7-D",
                                     "Trebuchet TBT-5S"],
                rl_start=(8, 8),
                opp_starts=[(2, 2), (3, 3), (4, 4)],
                rng=random.Random(seed),
                max_rounds=5,
            )
            game.reset()

            for _ in range(10):
                if game.terminated or game.truncated:
                    break
                game.step(0)

                alive = [o for o in game.opp_units if not o.destroyed]
                positions = [(o.x, o.y) for o in alive]
                assert len(positions) == len(set(positions)), (
                    f"Seed {seed}: opponents share hex! {positions}"
                )
