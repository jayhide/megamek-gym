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
# What the observation and Princess read (review finding F4, "Hit-now
# readers in the observation window", fixed 2026-12-09 on branch
# hit-now-readers): Java's own methods before / after applyDamage on a Jenner
# JR7-D, the raw output of tools/validation/DamageTimingObsProbe.java (megamek
# main 9d1d9e9efe, 2026-12-09; re-run with four more states and the kick
# guess's two predicates, and again after review with three more states --
# a jet hit then its torso breached, the right arm destroyed / blown off with
# no other weapon left -- and torsoJumpJets, getMaxWeaponRange and isReady per
# weapon; re-run 2026-12-16 on the merged upstream Java, megamek 6463b6e96d:
# byte-identical), against the sim's readers of the same state.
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


def _hit_slot(u, loc, name):
    _apply_critical_choice(u, loc, "system", name)


def _destroy_by_damage(u, loc):
    u.armor[loc] = [0, 0, 0]
    u.loc_destroyed[loc] = True
    _destroy_location(u, loc)


def _jenner_damaged(state):
    u = Unit(template=UNIT_TEMPLATES[JR7], entity_id=1, owner=0)
    u.x, u.y, u.facing = 8, 8, 0
    ra = Location.RA
    if state.startswith("old hip, "):
        # the hip destroyed in an earlier phase, then the leg lost now
        _hit_slot(u, LL, "hip")
        u.apply_damage_marks()
        state = state[len("old hip, "):]
    if state.startswith("only arm weapons, "):
        # every weapon outside the right arm destroyed in an earlier phase
        for i, w in enumerate(u.template.weapons):
            if w.location != ra:
                _apply_critical_choice(u, w.location, "weapon", i)
        u.apply_damage_marks()
        state = state[len("only arm weapons, "):]
    if state == "jet hit":
        _hit_slot(u, Location.RT, "jump_jet")
    elif state == "jet hit, torso breached":
        from megamek_gym.sim.breach import breach_location
        _hit_slot(u, Location.RT, "jump_jet")
        breach_location(u, Location.RT, "test")
    elif state == "side torso destroyed":
        _destroy_by_damage(u, Location.RT)      # the arm goes with it, blown off
    elif state == "arm weapon hit":
        i = next(i for i, w in enumerate(u.template.weapons) if w.location == ra)
        _apply_critical_choice(u, ra, "weapon", i)
    elif state == "arm destroyed":
        _destroy_by_damage(u, ra)
    elif state == "arm blown off":
        _check_critical(u, ra, ReplayRng([6, 6]))
    elif state == "leg destroyed":
        _destroy_by_damage(u, LL)
    elif state == "leg blown off":
        _check_critical(u, LL, ReplayRng([6, 6]))
    elif state == "upper leg hit":
        _hit_slot(u, LL, "upper_leg")
    elif state == "hip hit":
        _hit_slot(u, LL, "hip")
    else:
        assert state == "pristine", state
    return u


TORSO = (Location.CT, Location.LT, Location.RT)


def _ready(obs) -> str:
    """Java's ``ready`` field from a record: ``LOC:1`` per weapon that is not
    ``reward.weapon_unusable``, sorted (Java prints getWeaponList order)."""
    from megamek_gym.reward import weapon_unusable
    return ",".join(sorted(f"{Location(w['location']).name}:{0 if weapon_unusable(w, obs) else 1}"
                           for w in obs["weapons"]))


def _sim_obs_reading(u) -> dict:
    """The probe's fields as the sim's readers give them: ``Unit.jump_mp``
    (the observation's ``mp_jump``), the observation record's weapon
    ``destroyed`` (``Unit.to_obs_dict``: Java's ``Mounted.isDestroyed``), its
    left-leg ``crit_state`` slots (``Unit._leg_crit_obs``: Java's
    ``getBadCriticalSlots``), Java's ``isLocationBad`` of the left leg as the
    sim's rules (``Unit.leg_bad``) and Princess's physical terms
    (``princess_physical._loc_bad`` on the record) read it, and the kick
    guess's ``hasHipCrit`` / ``hasWorkingSystem`` of the left leg's actuators
    as Princess reads them (``princess_physical.obs_with_elevation`` ->
    ``_has_hip_crit``; ``Unit.leg_actuators_damaged``, the left-leg twin of
    ``kick_leg_state``'s ``right_leg_damaged``); since the review of
    2026-12-09 also the torso jets as the depth-1 water jump and the
    long-range search count them (``Unit.operable_jets``: Java
    ``torsoJumpJets``), the weapons the "cannot be used" readers keep
    (``reward.weapon_unusable``: Java ``isReady``), the longest range among
    them (``reward._usable_long_range``: Java ``getMaxWeaponRange``, which for
    a biped has no physical-attack floor) and Princess's kick-guess range
    check (``princess_physical._in_weapon_range``: ``getMaxWeaponRange`` >= 1)."""
    from megamek_gym.reward import _usable_long_range
    from megamek_gym.sim.princess_physical import (
        _has_hip_crit, _in_weapon_range, _loc_bad, obs_with_elevation)
    obs = u.to_obs_dict()
    leg = u._leg_crit_obs(1)
    ra = [w for w in obs["weapons"] if w["location"] == int(Location.RA)]
    return {"jump": str(u.jump_mp),
            "ra_weapons": "".join("1" if w["destroyed"] else "0" for w in ra),
            "ll_slots": ",".join(str(leg[k]) for k in ("hip_hits", "upper_leg_hits",
                                                       "lower_leg_hits", "foot_hits")),
            "ll_bad": str(u.leg_bad(1)).lower(),
            "ll_bad_princess": str(_loc_bad(obs, "LL")).lower(),
            "ll_hip_crit": str(_has_hip_crit(obs_with_elevation(u, BOARD))).lower(),
            "ll_working": "".join("0" if d else "1" for d in u.leg_actuators_damaged(1)),
            "torso_jets": str(sum(u.operable_jets(loc) for loc in TORSO)),
            "max_range": str(_usable_long_range(obs)),
            "in_range": str(_in_weapon_range(obs)).lower(),
            "ready": _ready(obs)}


def _obs_diffs() -> dict:
    """(state, when, field) -> (sim, Java) wherever the sim's reader differs."""
    java = _probe()
    diffs = {}
    for (state, when), jv in java.items():
        u = _jenner_damaged(state)
        if when == "applied":
            u.apply_damage_marks()
        sim = _sim_obs_reading(u)
        jv = dict(jv, ll_bad_princess=jv["ll_bad"],
                  in_range=str(int(jv["max_range"]) >= 1).lower(),
                  ready=",".join(sorted(jv["ready"].split(","))))
        for field in sim:
            if sim[field] != jv[field]:
                diffs[(state, when, field)] = (sim[field], jv[field])
    return diffs


def test_observation_readers_against_javas_probe():
    """Every reader equals Java's method on every state, at the hit and after
    ``applyDamage`` (the four readers pinned as known differences until
    2026-12-09: jump MP, weapon ``destroyed``, destroyed-leg slots, ``_loc_bad``)."""
    assert len(_probe()) == 30
    assert _obs_diffs() == {}


# Seeded errors: each reader put back as it was before the fix, and the probe
# comparison catches it on exactly the states the fix was for.

def test_control_jump_counted_at_the_hit(monkeypatch):
    def old_jump(self):
        total = sum(self.template.jump_jet_locations.values())
        return max(0, self.template.jump_mp - (total - sum(self.jump_jets_remaining.values())))
    monkeypatch.setattr(Unit, "jump_mp", property(old_jump))
    assert _obs_diffs() == {("jet hit", "hit", "jump"): ("4", "5"),
                            ("side torso destroyed", "hit", "jump"): ("3", "5")}


def test_control_weapon_destroyed_at_the_hit(monkeypatch):
    orig = Unit.to_obs_dict

    def old_record(self):
        obs = orig(self)
        for i, w in enumerate(obs["weapons"]):
            w["destroyed"] = self.weapon_destroyed[i] or self.weapon_breached(i)
        return obs
    monkeypatch.setattr(Unit, "to_obs_dict", old_record)
    diffs = {k: v for k, v in _obs_diffs().items() if k[2] == "ra_weapons"}
    assert diffs == {
        ("arm weapon hit", "hit", "ra_weapons"): ("10", "00"),
        ("arm destroyed", "hit", "ra_weapons"): ("11", "00"),
        ("side torso destroyed", "hit", "ra_weapons"): ("11", "00"),
        ("side torso destroyed", "applied", "ra_weapons"): ("11", "00"),
        ("arm blown off", "hit", "ra_weapons"): ("11", "00"),
        ("arm blown off", "applied", "ra_weapons"): ("11", "00"),
        ("only arm weapons, arm destroyed", "hit", "ra_weapons"): ("11", "00"),
        ("only arm weapons, arm blown off", "hit", "ra_weapons"): ("11", "00"),
        ("only arm weapons, arm blown off", "applied", "ra_weapons"): ("11", "00"),
        # Java's ``isDestroyed`` stays false for a breached mount (``useless``)
        ("jet hit, torso breached", "hit", "ra_weapons"): ("11", "00"),
        ("jet hit, torso breached", "applied", "ra_weapons"): ("11", "00"),
    }


def test_control_leg_slots_at_the_hit(monkeypatch):
    def old_leg(self, i):
        loc = (Location.RL, Location.LL)[i]
        hip = self.hip_bad(i) or self.leg_bad(i) or loc in self.blown_off_locs
        return {"destroyed": bool(self.loc_destroyed[loc]), "hip_hits": int(hip),
                "upper_leg_hits": int(self.upper_leg_destroyed[i]),
                "lower_leg_hits": int(self.lower_leg_destroyed[i]),
                "foot_hits": int(self.foot_destroyed[i])}
    monkeypatch.setattr(Unit, "_leg_crit_obs", old_leg)
    diffs = _obs_diffs()
    assert {k for k in diffs if k[2] == "ll_slots"} == {
        ("leg destroyed", "applied", "ll_slots"), ("leg blown off", "hit", "ll_slots"),
        ("leg blown off", "applied", "ll_slots"), ("upper leg hit", "hit", "ll_slots"),
        ("old hip, leg destroyed", "applied", "ll_slots"),
        ("old hip, leg blown off", "hit", "ll_slots"),
        ("old hip, leg blown off", "applied", "ll_slots")}
    # the record's leg flag was the hit-now loc_destroyed: _loc_bad with it
    assert {k for k in diffs if k[2] == "ll_bad_princess"} == {
        ("leg destroyed", "hit", "ll_bad_princess"), ("leg blown off", "hit", "ll_bad_princess"),
        ("old hip, leg destroyed", "hit", "ll_bad_princess"),
        ("old hip, leg blown off", "hit", "ll_bad_princess")}


def test_control_hip_crit_off_the_record(monkeypatch):
    """Princess's hasHipCrit read off the observation fields instead of the
    unit (``getBadCriticalSlots`` counts a missing hip): wrong on a blown-off
    leg and, with the hit-now leg flag, on a leg lost while its hip was gone."""
    monkeypatch.setattr(Unit, "kick_leg_state", lambda self: {})
    diffs = {k: v for k, v in _obs_diffs().items() if k[2] == "ll_hip_crit"}
    assert diffs == {("leg blown off", "hit", "ll_hip_crit"): ("true", "false")}


def test_right_leg_mod_reads_the_unit():
    """``_right_leg_mod`` = Java's kick-guess actuator modifiers off the
    unit's right leg: a hit counts at once, a leg destroyed by damage gives
    5 at once, a blown-off leg's missing slots work (Java ``hasWorkingSystem``
    on the probe's left leg: ``ll_working`` 011 / 000 / 111)."""
    from megamek_gym.sim.princess_physical import _right_leg_mod, obs_with_elevation
    RL = Location.RL

    def mod(setup):
        u = Unit(template=UNIT_TEMPLATES[JR7], entity_id=1, owner=0)
        u.x, u.y, u.facing = 8, 8, 0
        setup(u)
        return _right_leg_mod(obs_with_elevation(u, BOARD))
    assert mod(lambda u: None) == 0
    assert mod(lambda u: _hit_slot(u, RL, "upper_leg")) == 2
    assert mod(lambda u: _hit_slot(u, RL, "foot")) == 1
    assert mod(lambda u: _destroy_by_damage(u, RL)) == 5
    assert mod(lambda u: _check_critical(u, RL, ReplayRng([6, 6]))) == 0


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


# ---------------------------------------------------------------------------
# Per-reader checks on the probe's states (review of hit-now-readers,
# 2026-12-09): each reader of "hit this phase" against Java's value through
# the reader's own entry point, not only through the comparison above.
# ---------------------------------------------------------------------------

DOWNTOWN = "Map Set 6/16x17 City (Downtown)"
DEPTH_1, DEPTH_2 = (7, 7), (7, 8)        # Downtown water (tests/test_water_jump.py)


@pytest.fixture(scope="module")
def downtown(megamek_boards_dir):
    from megamek_gym.sim.board import Board
    b = Board.from_file(megamek_boards_dir / (DOWNTOWN + ".board"))
    assert b._depth[DEPTH_1[0]][DEPTH_1[1]] == 1 and b._depth[DEPTH_2[0]][DEPTH_2[1]] == 2
    return b


def _probe_states():
    return sorted(_probe())


@pytest.mark.parametrize("state,when", _probe_states())
def test_water_jump_and_long_range_torso_jets(state, when, downtown):
    """In depth-1 water a mek jumps with its torso jets (Mek.getJumpMP ->
    ``torsoJumpJets``: ``!isDestroyed() && !isBreached()``, so a jet hit this
    phase lifts until applyDamage and a breached one does not); in depth 2 it
    does not jump. ``movement.jump_mp_with_terrain`` and Princess's long-range
    search (``princess_longrange._Search.torso_jets``) read
    ``Unit.operable_jets``: Java's ``torso_jets`` on every probe state."""
    from megamek_gym.sim.movement import jump_mp_with_terrain
    from megamek_gym.sim.princess_longrange import _Search
    java = _probe()[(state, when)]
    u = _jenner_damaged(state)
    if when == "applied":
        u.apply_damage_marks()
    u.x, u.y = DEPTH_1
    assert jump_mp_with_terrain(u, downtown) == int(java["torso_jets"])
    search = _Search(u, downtown, [], (0, 0), (0, 0), 0.0, True, u.jump_mp)
    assert search.torso_jets == int(java["torso_jets"])
    u.x, u.y = DEPTH_2
    assert jump_mp_with_terrain(u, downtown) == 0


def test_breach_takes_a_jet_hit_this_phase_at_once():
    """A jet hit this phase in a torso that then floods is useless at once
    (``isBreached``; ``breach.breach_location`` drops it from
    ``jets_hit_this_phase``): Java 3 = 5 minus the right torso's two."""
    java = _probe()[("jet hit, torso breached", "hit")]
    u = _jenner_damaged("jet hit, torso breached")
    assert (u.jump_mp, u.operable_jets(Location.RT)) == (int(java["jump"]), 0)
    assert u.jets_hit_this_phase == {}


@pytest.mark.parametrize("state,when", _probe_states())
def test_cannot_be_used_readers(state, when):
    """The readers that mean "cannot be used" (Java ``isReady``: destroyed
    from applyDamage on, breached or missing at once), each through its own
    entry point, against Java's ``isReady`` per weapon and
    ``getMaxWeaponRange``: Princess's kick-guess range check
    (``_in_weapon_range``), the no-contact reward's weapon reach
    (``_usable_long_range``) and the range-advantage score (``range_quality``
    = the score of the weapons Java has ready, at every distance)."""
    from megamek_gym.reward import _usable_long_range, range_quality
    from megamek_gym.sim.princess_physical import _in_weapon_range
    java = _probe()[(state, when)]
    u = _jenner_damaged(state)
    if when == "applied":
        u.apply_damage_marks()
    obs = u.to_obs_dict()
    max_range = int(java["max_range"])
    assert _in_weapon_range(obs) == (max_range >= 1)
    assert _usable_long_range(obs) == max_range
    # Java's ready flags per location, in list order, onto the sim's weapons
    # of that location in template order (the Jenner's two weapons of an arm
    # are alike)
    flags = {}
    for tok in java["ready"].split(","):
        loc, r = tok.split(":")
        flags.setdefault(loc, []).append(r == "1")
    ready = [w for w in obs["weapons"] if flags[Location(w["location"]).name].pop(0)]
    assert all(not f for f in flags.values() for f in f)
    java_ready = {"weapons": ready}
    for d in range(0, 12):
        assert range_quality(obs, d) == range_quality(java_ready, d), d


def test_only_missing_weapons_left_reads_unarmed():
    """The state the readers above turn on: every weapon left is in a limb
    blown off this phase. Java: none ready, max range 0 at once; the sim's
    record still says ``destroyed`` false for them (Java's ``isDestroyed``)."""
    java = _probe()[("only arm weapons, arm blown off", "hit")]
    assert java["max_range"] == "0" and java["ra_weapons"] == "00"
    obs = _jenner_damaged("only arm weapons, arm blown off").to_obs_dict()
    ra = [w for w in obs["weapons"] if w["location"] == int(Location.RA)]
    assert ra and not any(w["destroyed"] for w in ra)


@pytest.mark.parametrize("state,when", _probe_states())
def test_loc_bad_on_a_java_record(state, when):
    """``princess_physical._loc_bad`` on a record built from Java's own values
    (Java's observation has no ``destroyed`` leg flag: the fallback reads
    ``internal``, where ``ARMOR_DOOMED`` -2 = lost this phase, not bad until
    applyDamage, and -3 = bad) = Java's ``isLocationBad``."""
    from megamek_gym.sim.princess_physical import _loc_bad
    java = _probe()[(state, when)]
    hip, upper, lower, foot = (int(v) for v in java["ll_slots"].split(","))
    record = {"armor": [{"location": "LL", "internal": int(java["ll_internal"]),
                         "internal_max": 8}],
              "crit_state": {"left_leg": {"hip_hits": hip, "upper_leg_hits": upper,
                                          "lower_leg_hits": lower, "foot_hits": foot}}}
    assert _loc_bad(record, "LL") == (java["ll_bad"] == "true")


def test_observation_flag_of_a_blown_off_limbs_weapon():
    """Design choice (pinned): the observation's weapon-destroyed feature
    reads 1 for a weapon of a blown-off limb (``reward.weapon_unusable``: it
    is missing, Java ``isReady`` false), from the hit on. Java's flat
    feature reads 0 there: Java's record has no missing field (its weapon
    ``destroyed`` is ``isDestroyed``, false for a missing mount, and it
    writes no ``blown_off``), so the same feature on Java's record of the
    state is 0. The sim backend is the training backend; the Java env is a
    validation oracle (CLAUDE.md)."""
    import numpy as np
    from megamek_gym import observation
    start = 2 + 6 + 3 + 1 + 4 + observation.MAX_ARMOR_LOCATIONS * 4
    for when in ("hit", "applied"):
        u = _jenner_damaged("arm blown off")
        if when == "applied":
            u.apply_damage_marks()
        d = u.to_obs_dict()
        n = len(d["weapons"])
        expected = [1.0 if w["location"] == int(Location.RA) else 0.0 for w in d["weapons"]]
        buf = np.zeros(observation.UNIT_FEATURES, dtype=np.float32)
        observation._encode_unit(buf, 0, d, 16, 17)
        assert list(buf[start:start + n]) == expected, when
        # Java's record of the same state: no blown_off, destroyed false
        d.pop("blown_off")
        buf = np.zeros(observation.UNIT_FEATURES, dtype=np.float32)
        observation._encode_unit(buf, 0, d, 16, 17)
        assert list(buf[start:start + n]) == [0.0] * n, when


# Seeded Jenner mirror games (random legal moves, max 40 rounds) that end with
# damage taken in their last phase still marked hit: seed -> what is pending
# (unit index 0 = RL, 1 = opponent; weapons hit, jets hit per location).
# Seeds 14 / 456 since T-012 (2026-12-17; seeds 0-1500 scanned): 60 / 183 were
# games whose last round ended in its movement phase (an opening-move death, a
# fall), with the hits of that phase pending; the round is now played out, and
# the firing phase applies them. Seed 14 (unchanged by T-012: an ammunition
# explosion in the heat phase, a DRAW) leaves the opponent's SRM 4 pending with
# jets in the right and center torsos, seed 456 the RL unit's. (Seeds 60 / 183
# since the 2026-12-16 upstream-port integration, 37 / 74 after Princess's
# closing incentive, T-214, 2026-12-16; until then 39 / 137.)
# Seed 96 since T-880 (Java's deployment facings and initiative roll: other
# dice; 14 before): again a heat-phase ammunition explosion of the opponent
# after the RL unit's death in the firing phase, a DRAW, its SRM 4 pending with
# jets in the center torso and two in the right torso. Seed 456 unchanged.
# Seed 14 since T-934 (a prone mek's blocked arm weapons roll their dice: seed
# 96's game changed, a WIN with nothing pending; seeds 0-1500 scanned): the
# opponent's SRM 4 pending with jets in the center and two in the right torso,
# a DRAW. Seed 456 unchanged.
TERMINAL_PENDING = {
    14: {1: ((4,), {Location.CT: 1, Location.RT: 2})},
    456: {0: ((4,), {Location.CT: 1, Location.RT: 1})},
}


@pytest.mark.parametrize("seed", sorted(TERMINAL_PENDING))
def test_terminal_observation_reads_damage_applied(seed, monkeypatch):
    """Java ends a game in its END phase after ``resetEntityPhase``
    (``Entity.applyDamage``) and before ``victory()``
    (TWPhaseEndManager.java:277-290): the units of the terminal observation
    read every hit as applied. Seeded games whose last phase left hits
    pending (recorded as the terminal observation is built): each unit's
    record = the record of the unit with its damage applied, and the pending
    weapons read destroyed, the pending jets lost."""
    import copy
    import random
    from megamek_gym.sim.game import Game
    pending, applied = {}, {}
    orig = Game._build_terminal_observation

    def recording(self):
        units = (self.rl_unit, *self.opp_units)
        pending.update({i: (tuple(sorted(u.weapons_hit_this_phase)), dict(u.jets_hit_this_phase))
                        for i, u in enumerate(units)
                        if u.weapons_hit_this_phase or u.jets_hit_this_phase})
        for i, u in enumerate(units):
            c = copy.deepcopy(u)
            c.apply_damage_marks()
            applied[i] = c.to_obs_dict()
        return orig(self)
    monkeypatch.setattr(Game, "_build_terminal_observation", recording)
    game = Game(rl_unit_name=JR7, opponent_unit_names=JR7, max_rounds=40)
    rng = random.Random(seed)
    obs = game.reset(seed=seed)
    while not (obs.get("terminated") or obs.get("truncated")):
        obs = game.step(rng.randrange(len(obs["legal_moves"])))
    assert pending == TERMINAL_PENDING[seed]
    for i, record in enumerate(obs["units"]):
        assert record == applied[i], i
    for i, (weapons, jets) in pending.items():
        record = obs["units"][i]
        assert all(record["weapons"][w]["destroyed"] for w in weapons)
        unit = (game.rl_unit, *game.opp_units)[i]
        assert record["mp_jump"] == unit.jump_mp
        assert unit.jump_mp == max(0, UNIT_TEMPLATES[JR7].jump_mp
                                   - sum(UNIT_TEMPLATES[JR7].jump_jet_locations.values())
                                   + sum(unit.jump_jets_remaining.values()))
