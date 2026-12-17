"""To-hit rules table (no JVM): hand-typed from the Java source, not a Java check.

These values are typed from MegaMek's code (megamek ``6463b6e96d``), as the
sim's functions were: a mistake made in both places passes here (the heat
error fixed in 054ebdd lived in both; T-073). The check against Java's own
output is ``tests/test_to_hit_java.py`` (stored to-hit descriptions), which
reaches heat 0-15 and 0-13 hexes moved; the rows past that are only here.
Moved out of the ``validation`` marker (``test_val_combat.TestToHitComponents``,
``tests/sim_validation/test_to_hit.validate_to_hit_components``) 2026-12-16.
"""

from __future__ import annotations

import pytest

from megamek_gym.sim.firing import target_movement_modifier
from megamek_gym.sim.unit import UNIT_TEMPLATES, Unit

# Compute.getTargetMovementModifier, Total Warfare branch (Compute.java:3243-3255):
# 0-2: 0, 3-4: 1, 5-6: 2, 7-9: 3, 10-17: 4, 18-24: 5, 25+: 6
TMM = {0: 0, 1: 0, 2: 0, 3: 1, 4: 1, 5: 2, 6: 2, 7: 3, 9: 3, 10: 4, 13: 4, 17: 4,
       18: 5, 24: 5, 25: 6, 30: 6}
# + 1 "target jumped" (Compute.java:3262-3263), also after a jump of 0 hexes
# (the early return at :3221 needs distance 0 *and* no jump)
JUMP_TMM = {n: v + 1 for n, v in TMM.items()}
# Entity.getHeatFiringModifier (Entity.java:4889-4902): +1 at 8, 13, 17, 24;
# nothing more without the TacOps heat option (off in the harness)
HEAT = {0: 0, 7: 0, 8: 1, 12: 1, 13: 2, 16: 2, 17: 3, 20: 3, 21: 3, 23: 3, 24: 4, 25: 4, 30: 4,
        40: 4}


@pytest.mark.parametrize("hexes, expected", sorted(TMM.items()))
def test_target_movement_modifier(hexes, expected):
    assert target_movement_modifier(hexes) == expected


@pytest.mark.parametrize("hexes, expected", sorted(JUMP_TMM.items()))
def test_jump_target_movement_modifier(hexes, expected):
    assert target_movement_modifier(hexes, is_jump=True) == expected


@pytest.mark.parametrize("heat, expected", sorted(HEAT.items()))
def test_heat_firing_modifier(heat, expected):
    u = Unit(template=UNIT_TEMPLATES["Trebuchet TBT-5S"], entity_id=99, owner=0)
    u.heat = heat
    assert u.gunnery_modifier == expected
