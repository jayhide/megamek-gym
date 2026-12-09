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
                  heat_compared=0)
    for tag, rec in games.items():
        res = _replay(rec, swap)
        if res.errors:
            failed[tag] = res.errors[:4]
        for k in totals:
            totals[k] += getattr(res, k)
    assert failed == {}
    assert totals == EXPECTED_TOTALS


# summed over the 61 games, either direction (the same phases are replayed)
EXPECTED_TOTALS = dict(rounds=436, physical=630, physical_hits=275, crit_rolls=336, blown_off=9,
                       blown_off_checked=8, limb_mounts_compared=296, falls=72, states_compared=864,
                       heat_compared=822)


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


@contextmanager
def _unbounded_search():
    """The nested-explosion search with no bound (the replay before 2026-12-09)."""
    orig = fire_exchange._crit_search_end
    fire_exchange._crit_search_end = lambda phase, target, log: len(log)
    try:
        yield
    finally:
        fire_exchange._crit_search_end = orig


@pytest.mark.parametrize("control, tags, message", [
    (_old_leg_rule, LEG_AT_ZERO, "base roll sim 7 java 5"),
    (_old_leg_rule, LEG_AT_ZERO, "Java's rule blows the limb off: False, the sim: True"),
    (_no_blow_off, BLOWN_OFF, "Java's rule blows the limb off: True, the sim: False"),
    (_old_engine_pool, ENGINE_SLOTS, "'Engine' (engine): no such slot in the sim's pool"),
    (_unbounded_search, NESTED_SEARCH, "unit 1 falls in the sim: False, Java: True"),
], ids=["leg-at-zero", "leg-at-zero-blown-off", "no-blow-off", "engine-slots",
     "nested-search"])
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
# The replay's nested-explosion search on constructed records
# ---------------------------------------------------------------------------

def _crit(seq, loc, roll, applied=()):
    return {"entity_id": 1, "location": loc, "roll": roll, "num_crits": len(applied),
            "crits_applied": list(applied), "seq": seq}


def _jenner():
    from megamek_gym.sim.unit import UNIT_TEMPLATES, Unit
    return Unit(template=UNIT_TEMPLATES["Jenner JR7-D"], entity_id=1, owner=0)


def _phase(crits, roll_log):
    return fire_exchange._Phase(attacks={}, hit_locs={}, crits={1: list(crits)},
                                weapon_names={}, java_units={},
                                event_seqs=fire_exchange.damage_event_seqs(roll_log))


# w4_g10_s1 round 6: a punch's damage moves from the destroyed right leg to the
# right torso (roll 6, seq 25); then the end-of-phase piloting roll (26), the
# fall's location (27), and the fall's 12 on the right torso (36) exploding the
# SRM bin, whose own rolls (34, 35) are written before it
_PUNCH_THEN_FALL = [_crit(25, "RT", 6), _crit(34, "RT", 3), _crit(35, "CT", 10, ["Standard Gyro"] * 2),
                    _crit(36, "RT", 12, ["Jump Jet", "Jump Jet", "SRM 4 Ammo"])]
_EVENTS = {"hit_locations": [{"entity_id": 1, "seq": 20}, {"entity_id": 1, "seq": 23},
                             {"entity_id": 1, "seq": 27}, {"entity_id": 2, "seq": 30}],
           "psrs": [{"entity_id": 1, "seq": 26}]}


def test_damage_event_seqs():
    assert fire_exchange.damage_event_seqs(_EVENTS) == {1: [20, 23, 26, 27], 2: [30]}


def test_search_stops_at_the_next_damage_event():
    """The punch's roll is its own record, not the fall's explosion behind the
    piloting roll and the fall's hit location."""
    from megamek_gym.sim.unit import Location
    phase = _phase(_PUNCH_THEN_FALL, _EVENTS)
    rec = fire_exchange._next_crit_record(phase, _jenner(), Location.RT)
    assert rec["seq"] == 25 and phase.nested_rolls == 0
    assert [r["seq"] for r in phase.crits[1]] == [34, 35, 36]


def test_search_finds_the_outer_record_inside_one_event():
    """The fall's own roll: the explosion's nested rolls (34, 35) come first,
    the outer record (36) is returned and the nested ones dropped."""
    from megamek_gym.sim.unit import Location
    phase = _phase(_PUNCH_THEN_FALL[1:], _EVENTS)
    rec = fire_exchange._next_crit_record(phase, _jenner(), Location.RT)
    assert rec["seq"] == 36 and phase.nested_rolls == 2 and phase.crits[1] == []


def test_control_unbounded_search_reaches_the_fall():
    """Seeded error: without the bound the punch's roll takes the fall's."""
    from megamek_gym.sim.unit import Location
    phase = _phase(_PUNCH_THEN_FALL, _EVENTS)
    with _unbounded_search():
        rec = fire_exchange._next_crit_record(phase, _jenner(), Location.RT)
    assert rec["seq"] == 36
