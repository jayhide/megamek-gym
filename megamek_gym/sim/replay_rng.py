"""Mock RNG classes for deterministic cross-validation.

ReplayRng replays final dice values (1-6 for d6).
RawReplayRng replays Java's raw randomInt(maxValue) calls as [maxValue, result]
pairs, with maxValue assertions to catch roll-order misalignment.
"""

from __future__ import annotations


class ReplayRng:
    """RNG that returns values from a predetermined sequence.

    Each call to randint() or choice() consumes the next value from the
    sequence. Raises IndexError if the sequence is exhausted.

    For randint(a, b), the stored value must be in [a, b].
    For choice(items), the stored value is used as an index (mod len).
    """

    def __init__(self, rolls: list[int]) -> None:
        self.rolls = list(rolls)
        self.index = 0

    def randint(self, a: int, b: int) -> int:
        """Return the next predetermined value, asserting it's in range."""
        if self.index >= len(self.rolls):
            raise IndexError(
                f"ReplayRng exhausted: consumed all {len(self.rolls)} rolls"
            )
        val = self.rolls[self.index]
        self.index += 1
        if not (a <= val <= b):
            raise ValueError(
                f"ReplayRng roll {val} out of range [{a}, {b}] "
                f"(roll index {self.index - 1})"
            )
        return val

    def choice(self, items):
        """Return an item selected by the next predetermined value (mod len)."""
        if self.index >= len(self.rolls):
            raise IndexError(
                f"ReplayRng exhausted: consumed all {len(self.rolls)} rolls"
            )
        val = self.rolls[self.index]
        self.index += 1
        return items[val % len(items)]

    @property
    def consumed(self) -> int:
        """Number of rolls consumed so far."""
        return self.index

    @property
    def remaining(self) -> int:
        """Number of rolls remaining in the sequence."""
        return len(self.rolls) - self.index


class RawReplayRng:
    """RNG that replays Java's raw randomInt(maxValue) calls.

    Each entry is a [maxValue, result] pair where result is in [0, maxValue).
    This maps to Python's RNG interface:
    - randint(a, b): asserts maxValue == (b - a + 1), returns result + a
    - choice(items): asserts maxValue == len(items), returns items[result]

    The maxValue assertion is the key safety mechanism: if Python and Java
    consume rolls in a different order, the mismatch is detected immediately.
    """

    def __init__(self, raw_rolls: list[list[int]]) -> None:
        self.raw_rolls = list(raw_rolls)
        self.index = 0

    def randint(self, a: int, b: int) -> int:
        """Consume next raw roll, mapping [0, maxValue) to [a, b]."""
        if self.index >= len(self.raw_rolls):
            raise IndexError(
                f"RawReplayRng exhausted: consumed all {len(self.raw_rolls)} rolls"
            )
        max_val, result = self.raw_rolls[self.index]
        self.index += 1
        expected_max = b - a + 1
        if max_val != expected_max:
            raise ValueError(
                f"RawReplayRng maxValue mismatch at index {self.index - 1}: "
                f"expected {expected_max} (for randint({a}, {b})), got {max_val}"
            )
        return result + a

    def choice(self, items):
        """Consume next raw roll as an index into items."""
        if self.index >= len(self.raw_rolls):
            raise IndexError(
                f"RawReplayRng exhausted: consumed all {len(self.raw_rolls)} rolls"
            )
        max_val, result = self.raw_rolls[self.index]
        self.index += 1
        if max_val != len(items):
            raise ValueError(
                f"RawReplayRng maxValue mismatch at index {self.index - 1}: "
                f"expected {len(items)} (for choice of {len(items)} items), got {max_val}"
            )
        return items[result]

    @property
    def consumed(self) -> int:
        """Number of rolls consumed so far."""
        return self.index

    @property
    def remaining(self) -> int:
        """Number of rolls remaining in the sequence."""
        return len(self.raw_rolls) - self.index
