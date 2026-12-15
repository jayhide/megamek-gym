"""Stored ``physical_trebuchet_jenner`` games replayed on Java's dice (no JVM).

61 real-Princess games of the physical fixture ``physical_trebuchet_jenner``
(``tests/sim_validation/physical_exchange.py``: a weaponless Trebuchet kicks
and punches a thin-armored Jenner on the Woodland hilltop), collected
2026-12-09 on megamek ``9d1d9e9efe`` by looping
``collect_physical_trace`` (seed 1 on every other game, the rest
``100 + 10 * worker + game``; Princess's games are not reproducible from a
seed) and stored with ``physical_exchange.game_record``
(``tests/data/physical_trebuchet_jenner_games.json.gz``). Every game is
replayed through the JVM test's own validator (``validate_physical_trace``)
in both role directions, and must be exact.

Four of them failed the replay before 2026-12-09, each for one cause:

* ``w2_g13_s133``, ``w3_g09_s139``: a kick / punch takes a leg's last
  structure and its critical roll is a 12. Java blows a leg off only while it
  has structure (``TWGameManager.criticalEntity``, TWGameManager.java:23059-23066;
  the structure is set to 0 before the critical rolls and the location
  destroyed after them, TWDamageManager.java:1007, 1032-1043, 1168-1171): the
  leg is destroyed, its slots hit rather than missing, so the end-of-phase
  piloting roll has no +2 for its hip (BipedMek.java:315-330). The sim blew it
  off (base roll 7 instead of 5).
* ``w2_g06_s1``: a 12 on the center torso of a Jenner with two engine hits
  hits the gyro and the engine twice. Java keeps an engine slot hittable until
  it is hit (``CriticalSlot.isHittable``, CriticalSlot.java:161-163), a third
  engine hit or not; the sim's pool dropped the engine slots at three hits.
* ``w4_g10_s1``: a punch's transferred critical roll on the right torso was
  matched by the replay to a later fall's ammunition roll on the same torso
  (``fire_exchange._next_crit_record`` looked past the fall's piloting and
  hit-location records for an explosion's outer record).

Ammunition explosions: the eight of the fixture (a Jenner's SRM bin,
from kicks, punches and a fall) go through the sim's own explosion -- armor
skipped, a critical roll per location with structure hit, the rest inward --
and every one of Java's rolls inside them is made by the sim, in order
(``fire_exchange._own_record``: the records of an explosion's damage come
before the record of the roll that set it off), the unit's state after
compared like any other. ``test_explosions_replayed`` adds the eight
``physical_stream_games`` explosions in their games' last rounds (records
only: no Java state after them), a Hunchback's chain of two AC/20 bins among
them. Seeded errors: no transfer inward, no critical roll of the explosion's
own, a roll on a location at 0 structure, Java's explosion records ignored.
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

# the games that failed before 2026-12-09, by cause (module docstring)
LEG_AT_ZERO = ("w2_g13_s133", "w3_g09_s139")
ENGINE_SLOTS = ("w2_g06_s1",)
NESTED_SEARCH = ("w4_g10_s1",)
# a limb Java blew off on a 12 (fire_exchange.java_blows_limb_off: every one an arm)
BLOWN_OFF = ("w1_g03_s113", "w2_g06_s1", "w2_g07_s127", "w2_g09_s129", "w3_g03_s133",
             "w3_g11_s141")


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
    assert len(games) == 61
    for tag in LEG_AT_ZERO + ENGINE_SLOTS + NESTED_SEARCH + BLOWN_OFF:
        assert tag in games


@pytest.mark.parametrize("swap", [False, True], ids=["princess", "swapped"])
def test_every_game_exact(games, swap):
    """Every stored game, both role directions: no error, and the replay
    covers what it covered when the fixture was stored (a validator that
    silently skips more would otherwise pass)."""
    failed = {}
    totals = dict(rounds=0, physical=0, physical_hits=0, crit_rolls=0, blown_off=0,
                  blown_off_checked=0, limb_mounts_compared=0, falls=0, states_compared=0,
                  heat_compared=0, explosions=0, nested_rolls=0)
    for tag, rec in games.items():
        res = _replay(rec, swap)
        if res.errors:
            failed[tag] = res.errors[:4]
        for k in totals:
            totals[k] += getattr(res, k)
    assert failed == {}
    assert totals == EXPECTED_TOTALS


# summed over the 61 games, either direction (the same phases are replayed);
# states_compared 864 -> 872 since the explosion damage port: the unit of each of the eight
# explosions, compared on ``destroyed`` only before, is compared in full
EXPECTED_TOTALS = dict(rounds=436, physical=630, physical_hits=275, crit_rolls=336, blown_off=9,
                       blown_off_checked=8, limb_mounts_compared=296, falls=72, states_compared=872,
                       heat_compared=822, explosions=8, nested_rolls=12)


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
EXPLODED = ("w1_g05_s115", "w1_g09_s119", "w2_g01_s121", "w2_g05_s125", "w3_g05_s135",
            "w4_g01_s141", "w4_g09_s149", "w4_g10_s1")
# ... of them, those whose bin's location the hit had already taken to 0
# structure: the explosion rolls no critical there (TWDamageManager.java:903)
EXPLODED_AT_ZERO = ("w1_g09_s119", "w2_g01_s121", "w3_g05_s135", "w4_g09_s149")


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


@pytest.mark.parametrize("control, tags, message", [
    (_old_leg_rule, LEG_AT_ZERO, "base roll sim 7 java 5"),
    (_old_leg_rule, LEG_AT_ZERO, "Java's rule blows the limb off: False, the sim: True"),
    (_no_blow_off, BLOWN_OFF, "Java's rule blows the limb off: True, the sim: False"),
    (_old_engine_pool, ENGINE_SLOTS, "'Engine' (engine): no such slot in the sim's pool"),
    (_no_explosion_transfer, EXPLODED, "not made by the sim"),
    (_no_explosion_crit, EXPLODED, "not made by the sim"),
    (_crit_at_zero_structure, EXPLODED_AT_ZERO, "where Java's next record is"),
    (_explosions_ignored, EXPLODED, "not made by the sim"),
], ids=["leg-at-zero", "leg-at-zero-blown-off", "no-blow-off", "engine-slots",
     "explosion-no-transfer", "explosion-no-crit", "explosion-crit-at-zero",
     "explosion-records-ignored"])
def test_control(games, control, tags, message):
    failed = {}
    with control():
        for tag, rec in games.items():
            for swap in (False, True):
                res = _replay(rec, swap)
                if res.errors:
                    failed.setdefault(tag, []).extend(res.errors)
    assert sorted(failed) == sorted(tags)
    for tag in tags:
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
    assert hits == {"w2_g06_s1", "w2_g07_s127", "w3_g03_s133", "w3_g11_s141"}


# ---------------------------------------------------------------------------
# Every stored explosion of the physical fixtures
# ---------------------------------------------------------------------------

STREAM = Path(__file__).parent / "data" / "physical_stream_games.json.gz"


def test_explosions_replayed(games):
    """The 8 explosions of this fixture and the 6 of ``physical_stream_games``
    (four games' last rounds: the records, no Java state after them; one
    Hunchback's two AC/20 bins, the second set off inside the first's blast,
    and a Hunchback whose two bins go off in two rolls), every one replayed on
    Java's dice through ``firing.apply_damage(.., ammo_explosion=True)`` with
    every critical record inside it made by the sim, in order."""
    with gzip.open(STREAM, "rt") as f:
        stream = json.load(f)["games"]
    got = {}
    for tag, rec in {**games, **stream}.items():
        res = _replay(rec, False)
        assert not res.errors, (tag, res.errors[:4])
        if res.explosions:
            got[tag] = (res.explosions, res.nested_rolls, res.records_only)
    assert got == {
        "w1_g05_s115": (1, 2, 0), "w1_g09_s119": (1, 1, 0), "w2_g01_s121": (1, 1, 0),
        "w2_g05_s125": (1, 2, 0), "w3_g05_s135": (1, 1, 0), "w4_g01_s141": (1, 2, 0),
        "w4_g09_s149": (1, 1, 0), "w4_g10_s1": (1, 2, 0),
        "physical_punch_left_3": (1, 2, 1), "physical_punch_left_4": (2, 3, 1),
        "physical_punch_right_2": (1, 2, 1), "physical_preta_hunchback_2": (2, 3, 1),
    }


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


# w4_g10_s1 round 6: a punch's damage moves from the destroyed right leg to the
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
