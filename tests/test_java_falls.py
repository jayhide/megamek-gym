"""The fall-side rule the replay harnesses share (``tests/sim_validation/java_falls.py``):
which move facing a fall in Java's records allows, and which move made the roll."""
from __future__ import annotations

import pytest

from tests.sim_validation import java_falls as JF


@pytest.mark.parametrize("fall_facing", range(6))
def test_facings_that_fit_a_side(fall_facing):
    """TWGameManager.doEntityFall: new facing = facing + d6 - 1, the same die
    the side (front 0, right 1-2, rear 3, left 4-5): from Java's facing after
    the fall, one move facing fits front or rear, two fit right or left, and
    the facing after the fall itself fits the front only (the rule a harness
    that matches the end state applies, wrong on every other side)."""
    fits = {s: [f for f in range(6) if JF.facing_fits(f, fall_facing, s)]
            for s in ("front", "right", "rear", "left")}
    assert fits == {"front": [fall_facing],
                    "right": sorted([(fall_facing - 1) % 6, (fall_facing - 2) % 6]),
                    "rear": [(fall_facing - 3) % 6],
                    "left": sorted([(fall_facing - 4) % 6, (fall_facing - 5) % 6])}
    assert all(JF.facing_fits(f, fall_facing, None) for f in range(6))
    for offset, side in enumerate(JF.FALL_SIDES):
        assert JF.fall_side((fall_facing - offset) % 6, fall_facing) == side
        assert JF.FALL_SIDES[JF.SIDE_OFFSET[side]] == side


def test_side_after_takes_the_units_next_record():
    hits = [{"seq": 9, "entity_id": 1, "side": "rear"}, {"seq": 4, "entity_id": 2, "side": "left"},
            {"seq": 6, "entity_id": 1, "side": "right"}, {"seq": 2, "entity_id": 1, "side": "front"}]
    assert JF.side_after(hits, 1, 3) == "right"
    assert JF.side_after(hits, 2, 3) == "left"
    assert JF.side_after(hits, 2, 4) is None


def test_the_move_that_makes_the_roll():
    """Running with damage: a ground move over walk MP (sim ``is_jump`` or
    Java ``jumping``); a landing or a jump into water: a jump; other rolls:
    any move."""
    walk, run, jump = ({"mp_used": 3}, {"mp_used": 4}, {"mp_used": 4, "jumping": True})
    assert [JF.makes_end_roll(m, JF.RUN_DAMAGE_TRIGGER, 3) for m in (walk, run, jump)] == [
        False, True, False]
    for t in ("landing with damaged leg or gyro", "jumping into depth 1 water"):
        assert [JF.makes_end_roll(m, t, 3) for m in (walk, run, jump, {"mp_used": 2, "is_jump": True})] \
            == [False, False, True, True]
    assert all(JF.makes_end_roll(m, "hip actuator hit", 3) for m in (walk, run, jump))
