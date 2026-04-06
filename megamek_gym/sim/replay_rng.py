"""Mock RNG that replays a predetermined sequence of values.

Used to replay Java's actual dice rolls through the Python sim
for deterministic cross-validation. Satisfies the same interface
as random.Random (randint, choice) used by the sim's d6() helper.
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
