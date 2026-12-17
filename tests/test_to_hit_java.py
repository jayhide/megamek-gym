"""To-hit components against Java's own to-hit descriptions (no JVM; T-073).

``tests/sim_validation/to_hit_java.py``: every RL weapon of every stored
firing report in ``tests/data`` (5,461 weapons with a description), Java's
``heat`` modifier at the attacker's heat and its target-movement modifiers at
the target's hexes moved / jump, against the sim's ``Unit.gunnery_modifier``
and ``firing.target_movement_modifier``. Exact on every case.

What the stored records reach (pinned below, so a re-collected set that loses
a case fails here): attacker heat 0-13 and 15 (the +1 at 8 and the +2 at 13
seen; 16 and above never: the +3 at 17, the +4 at 24 and the old error at 21+
that lived in the sim and the hand table until 054ebdd have no Java case);
target moved 0-13 hexes walking / running / sprinting / skidding (brackets
0-2, 3-4, 5-6, 7-9 and 10-17 up to 13), jumped 1-5 hexes (no jump of 0 hexes,
nothing at 14+). The rest is the rules table (tests/test_to_hit_rules_table.py),
hand-typed from the Java source.
"""

from __future__ import annotations

import pytest

from megamek_gym.sim.firing import target_movement_modifier
from megamek_gym.sim.unit import UNIT_TEMPLATES, Unit
from tests.sim_validation.to_hit_java import (
    heat_mismatches, java_heat_mod, java_tmm, scan, terms, tmm_mismatches,
)

HEATS = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15}
MOVED = set(range(14))                  # hexes moved, not jumping
JUMPED = {1, 2, 3, 4, 5}


@pytest.fixture(scope="module")
def cases():
    return scan().cases


def _sim_heat(h: int) -> int:
    u = Unit(template=UNIT_TEMPLATES["Trebuchet TBT-5S"], entity_id=99, owner=0)
    u.heat = h
    return u.gunnery_modifier


def test_terms_parse():
    ts = terms("4 (gunnery skill) + 1 (heat) - 4 (target immobile) + 1 (target has partial cover (water))"
               " + 2 (target moved 5-6 hexes) + 1 (target jumped)")
    assert ts == [(4, "gunnery skill"), (1, "heat"), (-4, "target immobile"),
                  (1, "target has partial cover (water)"), (2, "target moved 5-6 hexes"),
                  (1, "target jumped")]
    assert java_heat_mod(ts) == 1 and java_tmm(ts) == 3


def test_case_count(cases):
    assert len(cases) == 5461


def test_heat_modifier_matches_java(cases):
    assert heat_mismatches(cases, _sim_heat) == []
    assert {c.heat for c in cases} == HEATS
    assert {c.heat for c in cases if java_heat_mod(c.terms)} == {h for h in HEATS if h >= 8}


def test_target_movement_modifier_matches_java(cases):
    assert tmm_mismatches(cases, target_movement_modifier) == []
    assert {c.hexes for c in cases if not c.jumped} == MOVED
    assert {c.hexes for c in cases if c.jumped} == JUMPED


# --- seeded errors: each trips the check ------------------------------------

def test_seeded_heat_threshold_off_by_one(cases):
    """+1 from heat 9 instead of 8: the heat-8 cases differ."""
    wrong = lambda h: sum(h >= t for t in (9, 13, 17, 24))   # noqa: E731
    assert len(heat_mismatches(cases, wrong)) == sum(c.heat == 8 for c in cases) > 0


def test_seeded_old_heat_table_not_reached(cases):
    """The error fixed in 054ebdd (+4 at 21, +5 at 25) is invisible here: no
    stored case is hotter than 15 (stated, not a pass)."""
    old = lambda h: 5 if h >= 25 else 4 if h >= 21 else 3 if h >= 17 else 2 if h >= 13 else 1 if h >= 8 else 0  # noqa: E731
    assert heat_mismatches(cases, old) == []
    assert max(c.heat for c in cases) == 15


def test_seeded_tmm_bracket(cases):
    """3-4 hexes read as 0 (the 0-2 bracket to 4): the 3- and 4-hex cases differ."""
    def wrong(n, jumped):
        return target_movement_modifier(2 if n in (3, 4) else n, jumped)
    assert len(tmm_mismatches(cases, wrong)) == sum(c.hexes in (3, 4) for c in cases) > 0


def test_seeded_no_jump_bonus(cases):
    def wrong(n, jumped):
        return target_movement_modifier(n, False)
    assert len(tmm_mismatches(cases, wrong)) == sum(c.jumped for c in cases) > 0
