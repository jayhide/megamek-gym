"""Tests for hex geometry helpers: distance, bearing, firing arcs."""

import pytest

from megamek_gym.reward import (
    hex_bearing, hex_distance, in_firing_arc, in_firing_arc_with_twist,
)


class TestHexDistance:
    def test_same_hex(self):
        assert hex_distance(3, 4, 3, 4) == 0

    def test_adjacent(self):
        # Even column (0): neighbors of (0,0) include (1,0), (0,1), (1,-1) etc.
        assert hex_distance(0, 0, 1, 0) == 1
        assert hex_distance(0, 0, 0, 1) == 1

    def test_known_distance(self):
        # (0,0) to (2,2): cube(0,0)=(0,0,0), cube(2,2)=(2,1,-3) -> dist=3
        assert hex_distance(0, 0, 2, 2) == 3

    def test_symmetric(self):
        assert hex_distance(1, 3, 5, 7) == hex_distance(5, 7, 1, 3)

    def test_odd_column_offset(self):
        # Odd column (1): (1,0) to (2,0) should be 1
        assert hex_distance(1, 0, 2, 0) == 1


class TestHexBearing:
    def test_same_hex(self):
        assert hex_bearing(3, 3, 3, 3) == 0.0

    def test_due_north(self):
        # (5, 5) to (5, 3) -- straight up (decreasing y = north)
        bearing = hex_bearing(5, 5, 5, 3)
        assert bearing == pytest.approx(0.0, abs=1.0)

    def test_due_south(self):
        bearing = hex_bearing(5, 3, 5, 5)
        assert bearing == pytest.approx(180.0, abs=1.0)

    def test_northeast(self):
        # Moving right and up in hex grid -- bearing should be roughly 0-90
        bearing = hex_bearing(4, 4, 5, 3)
        assert 0 < bearing < 90

    def test_southeast(self):
        bearing = hex_bearing(4, 4, 5, 5)
        assert 90 < bearing < 180

    def test_symmetry(self):
        """Bearing from A->B and B->A should differ by ~180."""
        b1 = hex_bearing(2, 3, 5, 1)
        b2 = hex_bearing(5, 1, 2, 3)
        diff = abs(b1 - b2)
        if diff > 180:
            diff = 360 - diff
        assert diff == pytest.approx(180.0, abs=1.0)


class TestInFiringArc:
    def test_forward_weapon_facing_north_target_north(self):
        """CT weapon, facing 0 (north), target due north -> in arc."""
        assert in_firing_arc(0, 1, 0.0) is True

    def test_forward_weapon_facing_north_target_east(self):
        """CT weapon, facing 0 (north), target 90 east -> outside forward arc (+/-60)."""
        assert in_firing_arc(0, 1, 90.0) is False

    def test_forward_weapon_facing_north_target_ne(self):
        """CT weapon, facing 0 (north), target 60 NE -> exactly at boundary."""
        assert in_firing_arc(0, 1, 60.0) is True

    def test_forward_weapon_facing_north_target_behind(self):
        """CT weapon, facing 0 (north), target 180 south -> behind, out of arc."""
        assert in_firing_arc(0, 1, 180.0) is False

    def test_right_arm_extends_right(self):
        """RA (loc 4), facing 0 (north), target 120 -> at RA boundary (120 right)."""
        # Forward arc covers +/-60. RA extends to 120 clockwise from facing.
        assert in_firing_arc(0, 4, 120.0) is True

    def test_right_arm_limit(self):
        """RA (loc 4), facing 0 (north), target 160 -> outside even RA arc (>120)."""
        assert in_firing_arc(0, 4, 160.0) is False

    def test_left_arm_extends_left(self):
        """LA (loc 5), facing 0 (north), target 240 -> at LA boundary (120 left)."""
        assert in_firing_arc(0, 5, 240.0) is True

    def test_left_arm_limit(self):
        """LA (loc 5), facing 0 (north), target 200 -> outside even LA arc (>120 left)."""
        assert in_firing_arc(0, 5, 200.0) is False

    def test_facing_3_south(self):
        """Facing 3 (south = 180), CT weapon, target due south -> in arc."""
        assert in_firing_arc(3, 1, 180.0) is True

    def test_facing_3_north_behind(self):
        """Facing 3 (south = 180), CT weapon, target due north -> behind."""
        assert in_firing_arc(3, 1, 0.0) is False

    def test_head_same_as_forward(self):
        """HD (loc 0) uses forward arc."""
        assert in_firing_arc(0, 0, 45.0) is True
        assert in_firing_arc(0, 0, 180.0) is False

    def test_leg_same_as_forward(self):
        """Legs (loc 6, 7) use forward arc."""
        assert in_firing_arc(0, 6, 45.0) is True
        assert in_firing_arc(0, 7, 180.0) is False


class TestInFiringArcWithTwist:
    def test_twist_brings_ct_into_arc(self):
        """CT weapon just outside forward arc -- twist +/-1 brings it in."""
        # Facing 0 (north), target at 90 -> outside forward arc (+/-60)
        assert in_firing_arc(0, 1, 90.0) is False
        # But twisting right (+1 = facing 1 = 60) brings 90 into forward arc
        assert in_firing_arc_with_twist(0, 1, 90.0) is True

    def test_no_twist_needed(self):
        """Target already in arc without twist."""
        assert in_firing_arc_with_twist(0, 1, 30.0) is True

    def test_twist_insufficient(self):
        """Target too far behind -- even +/-1 twist can't reach it."""
        # Facing 0 (north), target at 180 (due south) -- +/-1 twist covers up to +/-120
        assert in_firing_arc_with_twist(0, 1, 180.0) is False

    def test_leg_weapon_no_twist(self):
        """Leg weapons use primary facing only -- twist doesn't help."""
        # Facing 0, target at 90 -> outside forward arc
        assert in_firing_arc(0, 6, 90.0) is False
        # Twist doesn't help legs
        assert in_firing_arc_with_twist(0, 6, 90.0) is False
        assert in_firing_arc_with_twist(0, 7, 90.0) is False

    def test_arm_weapon_twist(self):
        """Arm weapon benefits from twist to widen effective coverage."""
        # Facing 0 (north), RA (loc 4), target at 160 -- outside RA arc (<=120)
        assert in_firing_arc(0, 4, 160.0) is False
        # Twist right (+1 = facing 1): RA arc now covers up to 180 -> 160 is in
        assert in_firing_arc_with_twist(0, 4, 160.0) is True

    def test_max_twist_0_same_as_no_twist(self):
        """max_twist=0 should behave identically to in_firing_arc."""
        assert in_firing_arc_with_twist(0, 1, 90.0, max_twist=0) is False
        assert in_firing_arc_with_twist(0, 1, 30.0, max_twist=0) is True

    def test_max_twist_2_extended(self):
        """Extended twist (+/-2) reaches further."""
        # Facing 0, CT, target at 150 -> +/-1 twist can't reach, +/-2 can
        # Twist +2 = facing 2 (120): forward arc covers 120 +/- 60 = [60, 180]
        assert in_firing_arc_with_twist(0, 1, 150.0, max_twist=1) is False
        assert in_firing_arc_with_twist(0, 1, 150.0, max_twist=2) is True

    def test_twist_left(self):
        """Twist left brings left-side targets into arc."""
        # Facing 0 (north), CT, target at 270 (due west) -> outside forward arc
        assert in_firing_arc(0, 1, 270.0) is False
        # Twist left (-1 = facing 5 = 300): forward arc covers 300 +/- 60 = [240, 360]
        assert in_firing_arc_with_twist(0, 1, 270.0) is True
