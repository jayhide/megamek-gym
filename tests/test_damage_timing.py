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

from pathlib import Path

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


# ---------------------------------------------------------------------------
# What the observation and Princess read (review finding F4): Java's own
# methods before / after applyDamage on a Jenner JR7-D, the raw output of
# tools/validation/DamageTimingObsProbe.java (megamek main 9d1d9e9efe,
# 2026-12-09), against the sim's readers of the same state.
# ---------------------------------------------------------------------------

OBS_PROBE = Path(__file__).parent / "data" / "damage_timing_obs_probe.txt"
JR7 = "Jenner JR7-D"


def _probe() -> dict:
    """(state, 'hit' | 'applied') -> field -> Java's value, as printed."""
    out = {}
    for line in OBS_PROBE.read_text().splitlines():
        state, when, *fields = line.split("|")
        out[(state, when)] = dict(f.split("=", 1) for f in fields)
    return out


def _jenner_damaged(state):
    u = Unit(template=UNIT_TEMPLATES[JR7], entity_id=1, owner=0)
    u.x, u.y, u.facing = 8, 8, 0
    ra = Location.RA
    if state == "jet hit":
        _apply_critical_choice(u, Location.RT, "system", "jump_jet")
    elif state == "side torso destroyed":
        u.armor[Location.RT] = [0, 0, 0]
        u.loc_destroyed[Location.RT] = True
        _destroy_location(u, Location.RT)     # the arm goes with it, blown off
    elif state == "arm weapon hit":
        i = next(i for i, w in enumerate(u.template.weapons) if w.location == ra)
        _apply_critical_choice(u, ra, "weapon", i)
    elif state == "arm destroyed":
        u.armor[ra] = [0, 0, 0]
        u.loc_destroyed[ra] = True
        _destroy_location(u, ra)
    elif state == "arm blown off":
        _check_critical(u, ra, ReplayRng([6, 6]))
    elif state in ("leg destroyed", "leg blown off"):
        if state == "leg destroyed":
            u.armor[LL] = [0, 0, 0]
            u.loc_destroyed[LL] = True
            _destroy_location(u, LL)
        else:
            _check_critical(u, LL, ReplayRng([6, 6]))
    return u


def _sim_obs_reading(u) -> dict:
    """The probe's fields as the sim's readers give them: ``Unit.jump_mp``
    (the observation's ``mp_jump``), the observation record's weapon
    ``destroyed`` (``Unit.to_obs_dict``: the weapon-destroyed feature,
    Princess's estimates), its left-leg ``crit_state`` slots
    (``Unit._leg_crit_obs``), and Java's ``isLocationBad`` of the left leg as
    the sim's rules (``Unit.leg_bad``) and Princess's physical terms
    (``princess_physical._loc_bad`` on the record) read it."""
    from megamek_gym.sim.princess_physical import _loc_bad
    obs = u.to_obs_dict()
    leg = u._leg_crit_obs(1)
    ra = [w for w in obs["weapons"] if w["location"] == int(Location.RA)]
    return {"jump": str(u.jump_mp),
            "ra_weapons": "".join("1" if w["destroyed"] else "0" for w in ra),
            "ll_slots": ",".join(str(leg[k]) for k in ("hip_hits", "upper_leg_hits",
                                                       "lower_leg_hits", "foot_hits")),
            "ll_bad": str(u.leg_bad(1)).lower(),
            "ll_bad_princess": str(_loc_bad(obs, "LL")).lower()}


#: Where the sim's reader differs from Java's value, pinned exactly
#: ((state, when, field): (sim, Java)); BACKLOG "Hit-now readers in the
#: observation window" (2026-12-09). Everything else of the probe is equal.
OBS_KNOWN_DIFFERENCES = {
    # Unit.jump_mp drops a jet at the hit (jump_jets_remaining); Java's
    # getJumpMP counts Mounted::isOperable jets, a jet only hit is operable
    ("jet hit", "hit", "jump"): ("4", "5"),
    ("side torso destroyed", "hit", "jump"): ("3", "5"),
    # the record's weapon "destroyed" is Unit.weapon_destroyed, set at the hit;
    # Java's is Mounted.isDestroyed, set by applyDamage
    ("arm weapon hit", "hit", "ra_weapons"): ("10", "00"),
    ("arm destroyed", "hit", "ra_weapons"): ("11", "00"),
    # a limb blown off (an arm alone, or with its side torso: Java's dependent
    # location, Entity.java:12558-12561): the sim's record reads its weapons
    # destroyed (cannot be used: Unit.to_obs_dict, by design); Java's mounts
    # are missing, isDestroyed false for good
    ("side torso destroyed", "hit", "ra_weapons"): ("11", "00"),
    ("side torso destroyed", "applied", "ra_weapons"): ("11", "00"),
    ("arm blown off", "hit", "ra_weapons"): ("11", "00"),
    ("arm blown off", "applied", "ra_weapons"): ("11", "00"),
    # a leg destroyed by damage: Java's slots are destroyed after applyDamage
    # (getBadCriticalSlots 1 each); the sim's record has the hip only (no reader
    # of the actuator fields gets past the destroyed leg)
    ("leg destroyed", "applied", "ll_slots"): ("1,0,0,0", "1,1,1,1"),
    ("leg blown off", "hit", "ll_slots"): ("1,0,0,0", "1,1,1,1"),
    ("leg blown off", "applied", "ll_slots"): ("1,0,0,0", "1,1,1,1"),
    # Princess's _loc_bad reads a leg destroyed this phase as bad (the record's
    # loc_destroyed; a Java record's internal <= 0 includes the doomed -2);
    # Java's isLocationBad is false until applyDamage
    ("leg destroyed", "hit", "ll_bad_princess"): ("true", "false"),
    ("leg blown off", "hit", "ll_bad_princess"): ("true", "false"),
}


def test_observation_readers_against_javas_probe():
    java = _probe()
    assert len(java) == 16
    diffs = {}
    for (state, when), jv in java.items():
        u = _jenner_damaged(state)
        if when == "applied":
            u.apply_damage_marks()
        sim = _sim_obs_reading(u)
        jv = dict(jv, ll_bad_princess=jv["ll_bad"])
        for field in sim:
            if sim[field] != jv[field]:
                diffs[(state, when, field)] = (sim[field], jv[field])
    assert diffs == OBS_KNOWN_DIFFERENCES


def test_probe_is_javas_timing():
    """Java's side alone: every value changes at ``applyDamage`` except what a
    blown-off limb makes missing at once."""
    java = _probe()
    assert java[("jet hit", "hit")]["jump"] == "5" and java[("jet hit", "applied")]["jump"] == "4"
    assert java[("arm weapon hit", "hit")]["ra_weapons"] == "00"
    assert java[("arm weapon hit", "applied")]["ra_weapons"] == "10"
    assert java[("leg destroyed", "hit")]["ll_slots"] == "0,0,0,0"
    assert java[("leg destroyed", "applied")]["ll_slots"] == "1,1,1,1"
    assert java[("leg blown off", "hit")]["ll_slots"] == "1,1,1,1"
    assert java[("leg destroyed", "hit")]["ll_internal"] == "-2"
    assert java[("leg destroyed", "applied")]["ll_internal"] == "-3"
