"""Stored ``physical_trebuchet_jenner`` games replayed on Java's dice (no JVM).

211 real-Princess games of the physical fixture ``physical_trebuchet_jenner``
(``tests/sim_validation/physical_exchange.py``: a weaponless Trebuchet kicks
and punches a thin-armored Jenner on the Woodland hilltop), re-collected
2026-12-16 on the merged upstream Java (megamek ``6463b6e96d``) by
``tools/validation/physical_games.py`` (``collect_physical_trace`` with game
*k*'s dice seed ``101 + k``, tag ``g{k}_s{101+k}``; Princess's games are not
reproducible from a seed) and stored with ``physical_exchange.game_record``
(``tests/data/physical_trebuchet_jenner_games.json.gz``; entry
docs/experiments/2026-12-16-recollect-p4-fire-melee-sets.md). Every game is
replayed through the JVM test's own validator (``validate_physical_trace``)
in both role directions, and must be exact (``KNOWN`` is empty).

The rules the seeded controls take out, each failing exactly its games:

* ``LEG_AT_ZERO``: a kick / punch takes a leg's last structure and its
  critical roll is a 12. Java blows a leg off only while it has structure
  (``TWGameManager.criticalEntity``; the structure is set to 0 before the
  critical rolls and the location destroyed after them): the leg is
  destroyed, its slots hit rather than missing, so the end-of-phase piloting
  roll has no +2 for its hip (``LEG_AT_ZERO_FALL``: base roll 5, not 7).
* ``BLOWN_OFF``: a limb Java blew off on a 12.
* ``UNCONSCIOUS_FALL``: the pilot is knocked out earlier in the phase, then the
  unit falls; Java's roll to avoid the fall's pilot damage is an automatic
  failure (``crew.avoid_target_now``).
* Engine slots: Java keeps an engine slot hittable until it is hit
  (``CriticalSlot.isHittable``), a third engine hit or not. No game of this
  set reaches it (an engine hit on a unit with three already): its control is
  pinned to no game here; the live ``physical_engine_slots`` fixture of
  test_val_physical_exchange.py reaches it in every session (coverage floor,
  seeded control ``engine_slots_closed_at_three``).

Ammunition explosions: the 35 of the fixture (a Jenner's SRM bin, from kicks,
punches and falls) go through the sim's own explosion -- armor skipped, a
critical roll per location with structure hit, the rest inward -- and every
one of Java's rolls inside them is made by the sim, in order
(``fire_exchange._own_record``: the records of an explosion's damage come
before the record of the roll that set it off), the unit's state after
compared like any other. ``test_explosions_replayed`` adds the three
``physical_stream_games`` explosions (each a game's last round, compared in
full: the game's terminal observation). Seeded errors: no transfer inward, no
critical roll of the explosion's own, a roll on a location at 0 structure,
Java's explosion records ignored.
"""

from __future__ import annotations

import gzip
import json
from contextlib import contextmanager
from pathlib import Path

import pytest

from megamek_gym.sim import firing
from megamek_gym.sim.board import BOARD
from tests.sim_validation import fire_exchange
from tests.sim_validation.physical_exchange import trace_from_record, validate_physical_trace

FIXTURE = Path(__file__).parent / "data" / "physical_trebuchet_jenner_games.json.gz"

# a leg taken to 0 structure by a kick / punch, then a 12 on it (module docstring)
LEG_AT_ZERO = ("g103_s204", "g108_s209", "g116_s217", "g178_s279", "g179_s280", "g25_s126",
               "g47_s148", "g55_s156", "g60_s161")
# ... of them, those whose end-of-phase piloting roll shows the hip's +2
LEG_AT_ZERO_FALL = ("g103_s204", "g108_s209", "g25_s126", "g47_s148")
# a limb Java blew off on a 12 (fire_exchange.java_blows_limb_off)
BLOWN_OFF = ("g141_s242", "g154_s255", "g183_s284", "g190_s291", "g30_s131", "g33_s134",
             "g51_s152", "g90_s191")
# a pilot knocked out earlier in the phase by an ammunition explosion's
# pilot damage and a failed automatic ejection, then a fall at the phase's
# end: Java's roll to avoid the fall's pilot damage is an automatic failure
# (``crew.avoid_target_now``, TWGameManager.java:25309-25312)
UNCONSCIOUS_FALL = ("g11_s112", "g27_s128", "g61_s162")
# Replay errors pinned by owner (game -> first error), both directions: none
KNOWN: dict[str, str] = {}
KNOWN_OWNER = "none"


@pytest.fixture(scope="module")
def games():
    with gzip.open(FIXTURE, "rt") as f:
        data = json.load(f)
    assert data["fixture"] == "physical_trebuchet_jenner"
    assert data["board"] == "Map Set 6/16x17 Woodland"
    return data["games"]


def _replay(record, swap):
    return validate_physical_trace(trace_from_record(record), BOARD, swap=swap)


def test_fixture_shape(games):
    assert len(games) == 211
    for tag in LEG_AT_ZERO + BLOWN_OFF + UNCONSCIOUS_FALL + tuple(KNOWN):
        assert tag in games


def _new_errors(errors: list[str], tag: str) -> list[str]:
    """*errors* without the game's pinned ``KNOWN`` error (and its attack line)."""
    if tag not in KNOWN:
        return errors
    i = errors.index(KNOWN[tag])
    return errors[:i] + errors[i + 2:]


@pytest.mark.parametrize("swap", [False, True], ids=["princess", "swapped"])
def test_every_game_exact(games, swap):
    """Every stored game, both role directions: no error, and the replay
    covers what it covered when the fixture was stored (a validator that
    silently skips more would otherwise pass)."""
    failed, known = {}, {}
    totals = dict(rounds=0, physical=0, physical_hits=0, crit_rolls=0, blown_off=0,
                  blown_off_checked=0, limb_mounts_compared=0, falls=0, states_compared=0,
                  heat_compared=0, explosions=0, nested_rolls=0)
    for tag, rec in games.items():
        res = _replay(rec, swap)
        if res.errors:
            known[tag] = res.errors[0]
            if _new_errors(res.errors, tag):
                failed[tag] = res.errors[:4]
        for k in totals:
            totals[k] += getattr(res, k)
    assert failed == {}
    assert known == KNOWN, KNOWN_OWNER
    assert totals == EXPECTED_TOTALS


# summed over the 211 games, either direction (the same phases are replayed)
EXPECTED_TOTALS = dict(rounds=1263, physical=1429, physical_hits=977, crit_rolls=1328,
                       blown_off=19, blown_off_checked=17, limb_mounts_compared=1306, falls=247,
                       states_compared=2505, heat_compared=2318, explosions=35, nested_rolls=48)


# ---------------------------------------------------------------------------
# Seeded-error controls: each rule undone, its games (and only those) fail
# ---------------------------------------------------------------------------

@contextmanager
def _old_leg_rule():
    """Every limb blown off on a 12 (the sim before 2026-12-09)."""
    orig = firing.limb_blows_off
    firing.limb_blows_off = lambda t, loc: not t.loc_destroyed[loc]
    try:
        yield
    finally:
        firing.limb_blows_off = orig


@contextmanager
def _no_blow_off():
    """No limb ever blown off on a 12: the comparison of Java's
    ``<loc>_blown_off`` records the other way."""
    orig = firing.limb_blows_off
    firing.limb_blows_off = lambda t, loc: False
    try:
        yield
    finally:
        firing.limb_blows_off = orig


@contextmanager
def _old_engine_pool():
    """No engine slot in the pool once the unit has three engine hits."""
    orig = firing.critical_pool
    firing.critical_pool = lambda t, loc: [
        e for e in orig(t, loc) if not (e == ("system", "engine") and t.engine_hits >= 3)]
    try:
        yield
    finally:
        firing.critical_pool = orig


# the games with an ammunition explosion
EXPLODED = ("g03_s104", "g101_s202", "g115_s216", "g11_s112", "g122_s223", "g131_s232",
            "g136_s237", "g138_s239", "g149_s250", "g14_s115", "g154_s255", "g156_s257",
            "g162_s263", "g166_s267", "g168_s269", "g169_s270", "g200_s301", "g201_s302",
            "g204_s305", "g207_s308", "g21_s122", "g24_s125", "g27_s128", "g30_s131", "g40_s141",
            "g47_s148", "g50_s151", "g54_s155", "g61_s162", "g65_s166", "g67_s168", "g70_s171",
            "g74_s175", "g82_s183", "g85_s186")
# ... of them, those whose bin's location the hit had already taken to 0
# structure: the explosion rolls no critical there (TWDamageManager.java:903)
EXPLODED_AT_ZERO = ("g03_s104", "g101_s202", "g115_s216", "g136_s237", "g149_s250", "g14_s115",
                    "g154_s255", "g166_s267", "g169_s270", "g204_s305", "g21_s122", "g24_s125",
                    "g30_s131", "g47_s148", "g50_s151", "g54_s155", "g65_s166", "g67_s168",
                    "g70_s171", "g74_s175", "g82_s183", "g85_s186")


@contextmanager
def _no_explosion_transfer():
    """CASE in every location: the explosion stops at the bin's location (the
    sim before the explosion damage port, but with the location's critical roll)."""
    orig = firing.has_case
    firing.has_case = lambda t, loc: True
    try:
        yield
    finally:
        firing.has_case = orig


@contextmanager
def _no_explosion_crit():
    """The explosion's damage rolls no critical hit (the sim before the port, but
    with the transfer)."""
    orig = firing.apply_damage

    def apply_damage(target, loc, damage, *a, ammo_explosion=False, **kw):
        if not ammo_explosion:
            return orig(target, loc, damage, *a, **kw)
        check = firing._check_critical          # the replay's, at call time
        firing._check_critical = lambda *a, **k: None
        try:
            return orig(target, loc, damage, *a, ammo_explosion=True, **kw)
        finally:
            firing._check_critical = check
    firing.apply_damage = apply_damage
    try:
        yield
    finally:
        firing.apply_damage = orig


@contextmanager
def _crit_at_zero_structure():
    """A location the explosion finds at 0 structure (not destroyed yet) rolls
    its critical anyway: one structure point put back for the roll."""
    orig = firing.apply_damage

    def apply_damage(target, loc, damage, *a, ammo_explosion=False, **kw):
        if ammo_explosion and target.armor[loc][2] == 0 and not target.loc_destroyed[loc]:
            target.armor[loc][2] = 1
            damage += 1
        return orig(target, loc, damage, *a, ammo_explosion=ammo_explosion, **kw)
    firing.apply_damage = apply_damage
    try:
        yield
    finally:
        firing.apply_damage = orig


@contextmanager
def _explosions_ignored():
    """The replay without Java's explosion records: every roll takes the
    unit's first record (an explosion's own rolls given to the roll that set
    it off)."""
    orig = fire_exchange._own_record
    fire_exchange._own_record = lambda log, explosions, bound: 0 if log and log[0]["seq"] < bound else None
    try:
        yield
    finally:
        fire_exchange._own_record = orig


@contextmanager
def _conscious_avoid():
    """Undo the rule: the pilot rolls to avoid a fall's damage on the
    assembled target even when unconscious."""
    from megamek_gym.sim import crew
    orig = crew.avoid_target_now
    crew.avoid_target_now = lambda unit, target: target
    try:
        yield
    finally:
        crew.avoid_target_now = orig


@pytest.mark.parametrize("control, tags, message, shown", [
    (_old_leg_rule, LEG_AT_ZERO, "base roll sim 7 java 5", LEG_AT_ZERO_FALL),
    (_old_leg_rule, LEG_AT_ZERO, "Java's rule blows the limb off: False, the sim: True",
     LEG_AT_ZERO),
    (_no_blow_off, BLOWN_OFF, "Java's rule blows the limb off: True, the sim: False", BLOWN_OFF),
    (_old_engine_pool, (), "", ()),     # no game reaches it (module docstring)
    (_no_explosion_transfer, EXPLODED, "not made by the sim", EXPLODED),
    (_no_explosion_crit, EXPLODED, "not made by the sim", EXPLODED),
    (_crit_at_zero_structure, EXPLODED_AT_ZERO, "where Java's next record is", EXPLODED_AT_ZERO),
    (_explosions_ignored, EXPLODED, "not made by the sim", EXPLODED),
    (_conscious_avoid, UNCONSCIOUS_FALL, "Java 2147483646", UNCONSCIOUS_FALL),
], ids=["leg-at-zero", "leg-at-zero-blown-off", "no-blow-off", "engine-slots",
     "explosion-no-transfer", "explosion-no-crit", "explosion-crit-at-zero",
     "explosion-records-ignored", "unconscious-avoid"])
def test_control(games, control, tags, message, shown):
    """The control's games fail with errors beyond their ``KNOWN`` one, and
    only those; *message* is among the errors of the games *shown*."""
    base = {tag: _replay(games[tag], swap).errors for tag in KNOWN for swap in (False, True)}
    failed = {}
    with control():
        for tag, rec in games.items():
            for swap in (False, True):
                res = _replay(rec, swap)
                errors = res.errors
                if tag in KNOWN and errors == base[tag]:
                    continue
                if errors:
                    failed.setdefault(tag, []).extend(errors)
    assert sorted(failed) == sorted(tags)
    for tag in shown:
        assert any(message in e for e in failed[tag]), failed[tag][:4]


def test_blown_off_in_javas_own_record(games, monkeypatch):
    """Java writes ``<loc>_blown_off`` for every 12 on a limb, whether or not
    it goes; ``blown_off_checked`` compares the sim with the replay's own
    statement of Java's rule (``fire_exchange.java_blows_limb_off``). Java's
    next observation tells the two apart by itself where the limb carries a
    weapon: a blown-off limb's mounts are missing, not destroyed
    (``Mounted.isDestroyed()`` false, the observation's ``destroyed``), a
    destroyed one's are destroyed after ``applyDamage``
    (``limb_mounts_compared``). Seeded error with the rule statement taken
    out of the comparison (it reads the sim's own outcome): no limb blown off
    shows in Java's record in the four Jenner arm games."""
    monkeypatch.setattr(fire_exchange, "java_blows_limb_off",
                        lambda t, loc: firing.limb_blows_off(t, loc))
    with _no_blow_off():
        hits = {tag for tag, rec in games.items() for swap in (False, True)
                if any("mounts of a lost location" in e for e in _replay(rec, swap).errors)}
    assert hits == {"g141_s242", "g154_s255", "g190_s291", "g33_s134"}


# ---------------------------------------------------------------------------
# Every stored explosion of the physical fixtures
# ---------------------------------------------------------------------------

STREAM = Path(__file__).parent / "data" / "physical_stream_games.json.gz"


def test_explosions_replayed(games):
    """The 35 explosions of this fixture and the 3 of ``physical_stream_games``
    (each a game's last round), every one replayed on Java's dice through
    ``firing.apply_damage(.., ammo_explosion=True)`` with every critical record
    inside it made by the sim, in order. The stream games' terminal
    observation carries Java's state after them, so none is records only."""
    with gzip.open(STREAM, "rt") as f:
        stream = json.load(f)["games"]
    got = {}
    for tag, rec in {**games, **stream}.items():
        res = _replay(rec, False)
        assert not _new_errors(res.errors, tag), (tag, res.errors[:4])
        if res.explosions:
            got[tag] = (res.explosions, res.nested_rolls, res.records_only)
    two = {"g11_s112", "g27_s128", "g40_s141", "g61_s162", "g122_s223", "g131_s232",
           "g138_s239", "g156_s257", "g162_s263", "g168_s269", "g200_s301", "g201_s302",
           "g207_s308"}
    want = {tag: (1, 2 if tag in two else 1, 0) for tag in EXPLODED}
    want.update({"physical_punch_left_4": (1, 2, 0), "physical_punch_right_1": (1, 2, 0),
                 "physical_preta_hunchback_2": (1, 2, 0)})
    assert got == want


# ---------------------------------------------------------------------------
# The replay's record order on constructed records
# ---------------------------------------------------------------------------

def _crit(seq, loc, roll, applied=()):
    return {"entity_id": 1, "location": loc, "roll": roll, "num_crits": len(applied),
            "crits_applied": list(applied), "seq": seq}


def _boom(seq):
    return {"entity_id": 1, "hits": 2, "total": 2, "source": "explosion", "applied": True,
            "seq": seq}


def _jenner():
    from megamek_gym.sim.unit import UNIT_TEMPLATES, Unit
    return Unit(template=UNIT_TEMPLATES["Jenner JR7-D"], entity_id=1, owner=0)


def _hunchback():
    from megamek_gym.sim.unit import UNIT_TEMPLATES, Unit
    return Unit(template=UNIT_TEMPLATES["Hunchback HBK-4G"], entity_id=1, owner=0)


def _phase(crits, explosions=()):
    return fire_exchange._Phase(attacks={}, hit_locs={}, crits={1: list(crits)},
                                weapon_names={}, java_units={},
                                explosions=fire_exchange.explosion_records(list(explosions)))


# w4_g10_s1 round 6 (the 2026-12-09 set, megamek 9d1d9e9efe): a punch's damage moves from the destroyed right leg to the
# right torso (roll 6, seq 25); then the end-of-phase piloting roll (26), the
# fall's location (27), and the fall's 12 on the right torso (36) exploding the
# SRM bin: its pilot damage (28), then its own rolls (34, 35), written before 36
_PUNCH_THEN_FALL = [_crit(25, "RT", 6), _crit(34, "RT", 3), _crit(35, "CT", 10, ["Standard Gyro"] * 2),
                    _crit(36, "RT", 12, ["Jump Jet", "Jump Jet", "SRM 4 Ammo"])]


def test_explosion_records():
    recs = [_boom(28), dict(_boom(12), entity_id=2), dict(_boom(40), applied=False),
            dict(_boom(30), source="head")]
    got = fire_exchange.explosion_records(recs)
    assert {i: [d["seq"] for d in q] for i, q in got.items()} == {1: [28, 40], 2: [12]}


def test_roll_before_the_explosion_takes_its_own_record():
    """The punch's roll is its own record, not the fall's explosion behind it."""
    from megamek_gym.sim.unit import Location
    phase = _phase(_PUNCH_THEN_FALL, [_boom(28)])
    rec = fire_exchange._next_crit_record(phase, _jenner(), Location.RT)
    assert rec["seq"] == 25 and phase.nested_rolls == 0
    assert [r["seq"] for r in phase.crits[1]] == [34, 35, 36]


def test_roll_that_sets_the_explosion_off_takes_the_record_after_its_rolls():
    """The fall's own roll: the explosion's rolls (34, 35) come first in the
    log and stay there for the sim's rolls inside the explosion."""
    from megamek_gym.sim.unit import Location
    phase = _phase(_PUNCH_THEN_FALL[1:], [_boom(28)])
    rec = fire_exchange._next_crit_record(phase, _jenner(), Location.RT)
    assert rec["seq"] == 36 and phase.nested_rolls == 2
    assert [r["seq"] for r in phase.crits[1]] == [34, 35]


def test_chain_explosion_nests():
    """physical_preta_hunchback_2 round 12: a 9 on the left torso hits an
    AC/20 bin (64; its explosion 57); the explosion's roll on the left torso
    (63) hits the other bin (its explosion 61), whose damage, the torso at 0,
    goes on to the center torso (62). Outer roll first, then each explosion's,
    innermost last, as the sim makes them."""
    from megamek_gym.sim.unit import Location
    hbk = _hunchback()
    phase = _phase([_crit(62, "CT", 6), _crit(63, "LT", 8, ["AC/20 Ammo"]),
                    _crit(64, "LT", 9, ["AC/20 Ammo"])], [_boom(57), _boom(61)])
    assert fire_exchange._next_crit_record(phase, hbk, Location.LT)["seq"] == 64
    phase.explosions[1].popleft()           # the sim's first explosion (57)
    assert fire_exchange._next_crit_record(phase, hbk, Location.LT)["seq"] == 63
    phase.explosions[1].popleft()           # ... and its second (61)
    assert fire_exchange._next_crit_record(phase, hbk, Location.CT)["seq"] == 62
    assert phase.crits[1] == [] and phase.nested_rolls == 3


def test_roll_inside_an_explosion_stays_inside():
    """A roll made inside an explosion takes no record written after the roll
    that set the explosion off (``crit_bounds``): a sim that rolls once more
    than Java there finds nothing, not the next attack's record."""
    from megamek_gym.sim.unit import Location
    phase = _phase([_crit(34, "RT", 3), _crit(36, "RT", 12, ["SRM 4 Ammo"]),
                    _crit(40, "RT", 9)])
    phase.crit_bounds[1] = [36]
    assert fire_exchange._next_crit_record(phase, _jenner(), Location.RT)["seq"] == 34
    phase.crits[1].pop(0)                   # 36: the outer one, taken already
    assert fire_exchange._next_crit_record(phase, _jenner(), Location.RT) is None
