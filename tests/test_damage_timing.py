"""When a critical hit or a lost leg starts to count (no JVM).

Java marks a slot a critical hit lands on *hit*; ``Entity.applyDamage`` turns it
*destroyed* when the phase is over (Entity.java:7394-7410; every phase's
preparation, ``TWGameManager.resetEntityPhase``, TWGameManager.java:1112; and
before a turn continued after a fall, MovePathHandler.java:1094; and on the
target of a skid charge, TWGameManager.java:4619). Every predicate the rules
read counts *destroyed* (or breached / missing) slots only:

- ``Mek.legHasHipCrit`` / ``hasHipCrit``: ``getGoodCriticalSlots`` == 0 (not
  destroyed, not breached), Entity.java:5591-5593, Mek.java:680-703;
- ``countLegActuatorCrits`` (walk MP), Mek.java:734-750; ``isLocationBad``
  (ARMOR_DESTROYED, or blown off in an earlier phase), Entity.java:4190-4193;
  ``countBadLegs`` (run MP), Mek.java:654-662;
- ``getBadCriticalSlots`` (destroyed / breached / missing) for the gyro of
  ``checkRunningWithDamage`` and ``checkLandingWithDamage`` and for
  ``hasLegActuatorCrit``, Entity.java:5596-5602, 5743-5758, 8171-8186, 8338-8356;
- the base piloting roll (``addEntityBonuses``), already ported
  (``Unit.base_piloting_target``).

A blown-off leg's slots are *missing* at once (bad for the base roll and the
landing roll), but the location is not bad before ``applyDamage``.

``EXPECTED`` is the output of tools/validation/DamageTimingProbe.java (Java's own
methods on a Hunchback HBK-4G, piloting 5; run on megamek ``main`` 9d1d9e9efe, 2026-12-09):
per state, before and after ``applyDamage``, hasHipCrit / walk MP / run MP /
base piloting target / a running-with-damage roll / a landing-with-damage roll.
"""

import pytest

from megamek_gym.sim.board import BOARD
from megamek_gym.sim.firing import _apply_critical_choice, _check_critical, _destroy_location
from megamek_gym.sim.game_movement import runs_with_damage
from megamek_gym.sim.movement import landing_roll_needed, run_damage_probability
from megamek_gym.sim.replay_rng import ReplayRng
from megamek_gym.sim.unit import UNIT_TEMPLATES, Location, Unit

HBK = "Hunchback HBK-4G"
LL = Location.LL

#: state -> ((hasHipCrit, walk, run, base, run-damage roll, landing roll) at the
#: hit, the same after applyDamage)  -- DamageTimingProbe.java output
EXPECTED = {
    "pristine":      ((False, 4, 6, 5, False, False), (False, 4, 6, 5, False, False)),
    "hip hit":       ((False, 4, 6, 5, False, False), (True, 2, 3, 7, True, True)),
    "upper leg hit": ((False, 4, 6, 5, False, False), (False, 3, 5, 6, False, True)),
    "gyro hit":      ((False, 4, 6, 5, False, False), (False, 4, 6, 8, True, True)),
    "leg destroyed": ((False, 4, 6, 5, False, False), (False, 1, 1, 10, False, True)),
    "leg blown off": ((False, 4, 6, 7, False, True), (False, 1, 1, 10, False, True)),
}


def _unit():
    u = Unit(template=UNIT_TEMPLATES[HBK], entity_id=1, owner=0)
    u.x, u.y, u.facing = 8, 8, 0
    return u


def _damaged(state):
    u = _unit()
    if state == "hip hit":
        _apply_critical_choice(u, LL, "system", "hip")
    elif state == "upper leg hit":
        _apply_critical_choice(u, LL, "system", "upper_leg")
    elif state == "gyro hit":
        _apply_critical_choice(u, Location.CT, "system", "gyro")
    elif state == "leg destroyed":
        u.armor[LL] = [0, 0, 0]
        u.loc_destroyed[LL] = True
        _destroy_location(u, LL)
    elif state == "leg blown off":
        _check_critical(u, LL, ReplayRng([6, 6]))
    return u


def _reading(u):
    return (u.has_hip_crit(), u.walk_mp, u.run_mp, u.base_piloting_target(),
            run_damage_probability(u, BOARD) < 1.0, landing_roll_needed(u))


@pytest.mark.parametrize("state", list(EXPECTED))
def test_counts_from_apply_damage(state):
    at_hit, applied = EXPECTED[state]
    u = _damaged(state)
    assert _reading(u) == at_hit
    assert runs_with_damage(u) == at_hit[4]
    u.apply_damage_marks()
    assert _reading(u) == applied
    assert runs_with_damage(u) == applied[4]


def test_breached_hip_counts_at_once():
    """A breached slot is bad at once (getBadCriticalSlots / getGoodCriticalSlots
    both test ``isBreached``): a hip hit this phase whose leg then floods."""
    from megamek_gym.sim.breach import breach_location
    u = _damaged("hip hit")
    breach_location(u, LL, "test")
    assert u.has_hip_crit() and u.walk_mp == 2 and landing_roll_needed(u)


def test_control_hit_counted_at_once(monkeypatch):
    """Seeded error: the hip predicate before 2026-12-09 (a hip hit this phase
    counts) reads the hit state as Java's applied one."""
    monkeypatch.setattr(Unit, "hip_bad", lambda self, i: self.hip_hits[i])
    u = _damaged("hip hit")
    assert u.has_hip_crit() and u.walk_mp == 2
    assert (u.has_hip_crit(), u.walk_mp) != EXPECTED["hip hit"][0][:2]
