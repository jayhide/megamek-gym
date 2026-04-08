"""Tests for ReplayRng and RawReplayRng."""

import pytest
from megamek_gym.sim.replay_rng import RawReplayRng, ReplayRng


class TestReplayRng:
    def test_randint_returns_values_in_order(self):
        rng = ReplayRng([3, 5, 1])
        assert rng.randint(1, 6) == 3
        assert rng.randint(1, 6) == 5
        assert rng.randint(1, 6) == 1

    def test_exhausted_raises(self):
        rng = ReplayRng([3])
        rng.randint(1, 6)
        with pytest.raises(IndexError, match="exhausted"):
            rng.randint(1, 6)

    def test_out_of_range_raises(self):
        rng = ReplayRng([7])
        with pytest.raises(ValueError, match="out of range"):
            rng.randint(1, 6)

    def test_consumed_and_remaining(self):
        rng = ReplayRng([1, 2, 3])
        assert rng.consumed == 0
        assert rng.remaining == 3
        rng.randint(1, 6)
        assert rng.consumed == 1
        assert rng.remaining == 2


class TestRawReplayRng:
    def test_d6_mapping(self):
        """[6, raw] maps to raw+1 for d6 rolls (randint(1, 6))."""
        # raw=0 → 1, raw=5 → 6
        rng = RawReplayRng([[6, 0], [6, 5], [6, 2]])
        assert rng.randint(1, 6) == 1
        assert rng.randint(1, 6) == 6
        assert rng.randint(1, 6) == 3

    def test_randint_0_5_mapping(self):
        """[6, raw] maps to raw for randint(0, 5) (fall facing)."""
        rng = RawReplayRng([[6, 3]])
        assert rng.randint(0, 5) == 3

    def test_maxvalue_mismatch_raises(self):
        """Alignment error: caller expects different maxValue."""
        rng = RawReplayRng([[6, 3]])
        with pytest.raises(ValueError, match="maxValue mismatch"):
            rng.randint(1, 12)  # expects maxValue=12, got 6

    def test_choice_mapping(self):
        """[N, idx] selects items[idx]."""
        items = ["a", "b", "c", "d"]
        rng = RawReplayRng([[4, 2]])
        assert rng.choice(items) == "c"

    def test_choice_maxvalue_mismatch(self):
        rng = RawReplayRng([[4, 0]])
        with pytest.raises(ValueError, match="maxValue mismatch"):
            rng.choice(["a", "b"])  # len=2, not 4

    def test_exhausted_raises(self):
        rng = RawReplayRng([[6, 0]])
        rng.randint(1, 6)
        with pytest.raises(IndexError, match="exhausted"):
            rng.randint(1, 6)

    def test_consumed_remaining(self):
        rng = RawReplayRng([[6, 0], [6, 1]])
        assert rng.consumed == 0
        assert rng.remaining == 2
        rng.randint(1, 6)
        assert rng.consumed == 1
        assert rng.remaining == 1

    def test_2d6_sum(self):
        """Two consecutive d6 rolls sum correctly (e.g., to-hit 2d6)."""
        # raw 2+4 → dice 3+5 = 8
        rng = RawReplayRng([[6, 2], [6, 4]])
        d1 = rng.randint(1, 6)
        d2 = rng.randint(1, 6)
        assert d1 + d2 == 8
