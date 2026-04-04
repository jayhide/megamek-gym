"""Ammo explosion boundary validation.

Validates that the Python sim's ammo explosion logic matches BattleTech
rules (Total Warfare p.153) using deterministic rigged RNG.
"""

from __future__ import annotations

from megamek_gym.sim.heat import check_overheat
from megamek_gym.sim.unit import UNIT_TEMPLATES, Unit


# ---------------------------------------------------------------------------
# Ammo explosion TN validation
# ---------------------------------------------------------------------------

def _make_unit_at_heat(heat: int, with_ammo: bool = True) -> Unit:
    """Create a Jenner JR7-D at a specific heat level for testing."""
    template = UNIT_TEMPLATES["Jenner JR7-D"]
    unit = Unit(template, entity_id=1, owner=1)
    unit.heat = heat
    if not with_ammo:
        for i in range(len(unit.ammo_remaining)):
            unit.ammo_remaining[i] = 0
    return unit


def validate_ammo_explosion_boundary(heat: int, roll: int,
                                     should_explode: bool) -> dict:
    """Test a specific heat + roll combination for deterministic validation.

    Uses a rigged RNG that returns a specific 2d6 result.
    """

    class RiggedRng:
        """RNG that returns two d6 values summing to target_sum."""
        def __init__(self, target_sum: int):
            self._target = target_sum

        def randint(self, a: int, b: int) -> int:
            # First call: return as much as possible, second gets the rest
            if not hasattr(self, '_first_done'):
                self._first_done = True
                return min(self._target - 1, 6)
            else:
                del self._first_done
                return self._target - min(self._target - 1, 6)

    rng = RiggedRng(roll)
    unit = _make_unit_at_heat(heat, with_ammo=True)
    effects = check_overheat(unit, rng=rng)
    exploded = effects.get("ammo_explosion", False)

    return {
        "heat": heat,
        "roll": roll,
        "should_explode": should_explode,
        "did_explode": exploded,
        "passed": exploded == should_explode,
    }
