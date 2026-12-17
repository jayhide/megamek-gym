"""Critical slot selection against Java's dice stream (no JVM; docs/TODO.md T-070).

``tests/sim_validation/crit_slot_stream.py`` (module docstring): on every
one-attack hit phase of a seeded physical fixture game that the stream replay
places, the sim's own pool at its first critical slot draw is compared with
Java's hittable slots (exact, every placing pair), and Java's slot rule --
``randomInt(slots in the location)``, rerolled on an empty or unhittable
index -- replayed on Java's dice from that position must reproduce the slots
Java's record names. Two rules that are not Java's run on the same pairs as
controls: the sim's own mapping (one draw over ``critical_pool``, T-215) and
Java's table without the reroll. Both give a hit slot the same odds as Java's
rule, or nearly; what they lack is Java's dice-to-slot mapping, so they
reproduce a record only by chance.

Fixtures: ``physical_stream_games.json.gz`` (8 games: punches and kicks into
the arms, legs and center torso) and ``physical_trebuchet_jenner_games.json.gz``
(211 games, Princess's Trebuchet kicking and punching a Jenner; every 5th game
here, by sorted name; all of them under ``-m exhaustive``). The head is never reached by a
placed phase with a slot (no head crit in these games).

The pool is the sim's own: ``crit_slot_stream.own_slots`` replaces the
physical replays' syncs that raise or set weapon, equipment, heat-sink and
jump-jet slots to Java's, and takes from Java's record only the slots hit
before the phase. Seeded errors in the sim's slot table (a weapon, heat-sink
or jump-jet slot dropped from ``firing.location_slots``) trip the pool check
(``test_seeded_slot_table``); under the syncs they tripped none (reviewer's
scan, 2026-12-16). Not independent: which slots were hit before the phase,
and the flags ``reconstruct_unit`` reads (destroyed weapons, actuators,
engine / gyro hits, ammo bins), are Java's -- history the rebuilt unit
cannot know.

Windows: a game's initiative records lie on the stream in several ways, and
several placements often place equally many phases; which is Java's the
count cannot tell. Until 2026-12-16 the first in stream order was taken, and
three phases (g04_s105 round 3, g195_s296 round 4, g203_s304 round 2) were
read in a window that ended at the next round's initiative before the
phase's own slot draws did (g04: start 100, Java's slot draws to 115, the
window's end 106): an impossible placement. Every placement tied for the most
phases now gives its window (``StreamResult.placed_window``), and all three
reproduce at the start the tie admits (111, 150, 100).

``KNOWN``: one placed phase Java's rule does not reproduce: g129_s230 round
8. In its window (282, 394) no start fits (every initiative placement gives
it (282, 302), (282, 313) or (282, 394)); the only start of the stream's
first 1,500 where the record's to-hit roll, location, critical roll *and*
slots line up with Java's rule is 749, 355 past the window's end. Unexplained (docs/TODO.md T-790); the pool there is
exact, as everywhere.
"""

from __future__ import annotations

import gzip
import json
from contextlib import contextmanager
from pathlib import Path

import pytest

from megamek_gym.sim import firing
from megamek_gym.sim.board import BOARD
from megamek_gym.sim.unit import Location
from tests.sim_validation import crit_slot_stream as css
from tests.sim_validation.crit_slot_stream import (
    NUM_SLOTS, RULES, Case, Draw, check_game, fitting_starts, java_no_reroll_draws,
    java_slot_draws,
)
from tests.sim_validation.physical_stream import chance_tail

DATA = Path(__file__).parent / "data"
CHANCE_BOUND = 1e-6

KNOWN = {("g129_s230", "round 8")}
KNOWN_FIT = {("g129_s230", "round 8"): [749]}   # starts that fit, of the first 1,500

# fixture -> (phases with a slot, (start, light) pairs, phases each rule
# reproduces: java, java_no_reroll, sim; placed phases whose first critical
# roll landed no slot)
EXPECTED = {
    "stream": dict(phases=11, pairs=16, java=11, java_no_reroll=5, sim=3, no_slot=28),
    "sample": dict(phases=46, pairs=117, java=46, java_no_reroll=30, sim=26, no_slot=63),
    "all": dict(phases=205, pairs=489, java=204, java_no_reroll=124, sim=113, no_slot=299),
}


def _games(name):
    with gzip.open(DATA / name, "rt") as f:
        data = json.load(f)
    assert data["board"] == "Map Set 6/16x17 Woodland"
    return data["games"]


def _select(which):
    if which == "stream":
        return _games("physical_stream_games.json.gz")
    games = _games("physical_trebuchet_jenner_games.json.gz")
    names = sorted(games)
    if which == "sample":
        names = names[::5]
    return {n: games[n] for n in names}


def _check(which):
    out = []
    for name, g in sorted(_select(which).items()):
        res = check_game(g["obs"], g["seed"], BOARD)
        assert res.unreached == [], (name, res.unreached)
        assert res.history_errors == [], (name, res.history_errors)
        out += [(name, ph) for ph in res.phases]
        out.append((name, res.no_slot))
    return out


_CACHE: dict = {}


def _results(which):
    if which not in _CACHE:
        _CACHE[which] = _check(which)
    return _CACHE[which]


def _summary(results):
    phases = [(n, p) for n, p in results if not isinstance(p, int)]
    no_slot = sum(p for _, p in results if isinstance(p, int))
    s = dict(phases=len(phases), pairs=sum(len(p.pairs) for _, p in phases), no_slot=no_slot)
    for rn, rule in RULES.items():
        s[rn] = sum(bool(p.reproduced(rule)) for _, p in phases)
    return s, phases


def _assert_fixture(which):
    s, phases = _summary(_results(which))
    pool_errors = [(n, p.where, p.pool_errors) for n, p in phases if p.pool_errors]
    assert pool_errors == []
    missed = {(n, p.where) for n, p in phases if not p.reproduced(java_slot_draws)}
    assert missed == (KNOWN if which == "all" else set())
    assert s == EXPECTED[which]
    probs = [p.chance() for _, p in phases]
    tail = chance_tail(probs, s["java"])
    print(f"{which}: Java's rule {s['java']} of {s['phases']}, chance expects "
          f"{sum(probs):.1f}, P(chance >= {s['java']}) = {tail:.1e}; controls "
          f"{s['java_no_reroll']} (no reroll), {s['sim']} (the sim's mapping)")
    assert tail < CHANCE_BOUND
    # the controls stay near chance: below Java's rule by a wide margin
    assert max(s["java_no_reroll"], s["sim"]) < s["java"] - 5


def test_stream_games():
    _assert_fixture("stream")


def test_trebuchet_jenner_sample():
    _assert_fixture("sample")


@pytest.mark.exhaustive
def test_trebuchet_jenner_all():
    _assert_fixture("all")


def test_known_phase_fits_only_far_from_its_windows():
    """KNOWN (docstring): no start in the phase's windows fits; of the
    stream's first 1,500 starts only KNOWN_FIT's do."""
    games = _games("physical_trebuchet_jenner_games.json.gz")
    for (name, where), want in KNOWN_FIT.items():
        g = games[name]
        fits, windows = fitting_starts(g["obs"], g["seed"], BOARD, where, range(1500))
        assert windows == [(282, 394)]
        assert fits == want
        assert not any(lo <= p < hi for p in fits for lo, hi in windows)


def test_locations_covered():
    """Every location but the head has a placed phase with a slot."""
    locs = {p.loc for _, p in _summary(_results("stream"))[1] + _summary(_results("sample"))[1]}
    assert locs == {"CT", "LT", "RT", "LA", "RA", "LL", "RL"}


def test_rerolls_seen():
    """Java's rule rerolls on empty / unhittable indices in the fixtures: the
    reroll part of the rule is exercised (a leg's two empty slots, slots hit
    earlier in the roll)."""
    rerolls = 0
    for _, p in _summary(_results("sample"))[1]:
        for _key, case in p.pairs:
            labels, drawn = java_slot_draws(case)
            if labels == p.record:
                rerolls += len(drawn) - len(labels)
    assert rerolls > 0


# --- the rule itself on a constructed stream ------------------------------

def _case(stream_vals, table, n_slots, hits):
    # stream values u with u % n == wanted index (n_slots divides 12 or 6)
    return Case(stream_vals, Draw(0, "LL", None, None, None), table, n_slots, hits)


def test_java_rule_rerolls_empty_and_hit_slots():
    table = {0: ("hip", True), 1: ("upper_leg", False), 2: ("lower_leg", True), 3: ("foot", True)}
    # indices drawn: 5 (empty), 1 (destroyed), 3 (foot), 3 (hit this roll), 0 (hip)
    labels, drawn = java_slot_draws(_case([5, 1, 3, 3, 0], table, 6, 2))
    assert labels == ["foot", "hip"]
    assert drawn == [5, 1, 3, 3, 0]


def test_java_rule_stops_when_no_slot_left():
    table = {0: ("jump_jet", True), 1: ("jump_jet", False)}
    labels, drawn = java_slot_draws(_case([7, 0], table, 12, 3))
    assert labels == ["jump_jet"] and drawn == [7, 0]


def test_controls_differ_from_java_rule():
    table = {0: ("hip", True), 1: ("upper_leg", True), 2: ("lower_leg", True), 3: ("foot", True)}
    case = _case([5, 2], table, 6, 1)
    assert java_slot_draws(case)[0] == ["lower_leg"]       # 5 empty, rerolled
    # Random.nextInt(4), a power of two, takes the high bits: 5 -> 0
    assert java_no_reroll_draws(case)[0] == ["hip"]
    assert NUM_SLOTS["HD"] == NUM_SLOTS["RL"] == 6 and NUM_SLOTS["CT"] == 12


# --- seeded errors -----------------------------------------------------------

@contextmanager
def leg_actuators_stay_hittable():
    """Seeded error: a leg actuator hit in an earlier phase stays in the pool."""
    orig = firing.critical_pool

    def pool(target, loc):
        out = orig(target, loc)
        if out and loc in (Location.RL, Location.LL):
            i = 0 if loc == Location.RL else 1
            for name, hit in (("hip", target.hip_hits[i]),
                              ("upper_leg", target.upper_leg_destroyed[i]),
                              ("lower_leg", target.lower_leg_destroyed[i]),
                              ("foot", target.foot_destroyed[i])):
                if hit:
                    out.append(("system", name))
        return out
    firing.critical_pool = pool
    try:
        yield
    finally:
        firing.critical_pool = orig


def test_seeded_pool_error():
    """The pool check trips on a leg actuator that stays hittable after a hit:
    in the sample, exactly the two phases below (the sample's other games,
    run once by hand, trip none; here the two and one that does not)."""
    sample = _select("sample")
    games = {n: sample[n] for n in ("g00_s101", "g196_s297", "g39_s140")}
    errors = []
    with leg_actuators_stay_hittable():
        for name, g in sorted(games.items()):
            res = check_game(g["obs"], g["seed"], BOARD)
            errors += [(name, p.where) for p in res.phases if p.pool_errors]
    assert errors == SEEDED_POOL


SEEDED_POOL = [("g196_s297", "round 8"), ("g39_s140", "round 6")]


@contextmanager
def slot_table_short(kind):
    """Seeded error in the sim's own slot table: one slot gone from
    ``firing.location_slots`` -- of the location's first weapon not destroyed
    (``weapon``), or one heat-sink / jump-jet slot (``heat_sink`` /
    ``jump_jet``)."""
    orig = firing.location_slots

    def slots(target, loc):
        out = orig(target, loc)
        if kind == "weapon":
            i = next((i for i, w in enumerate(target.template.weapons)
                      if w.location == loc and not target.weapon_destroyed[i]), None)
            if i is not None:
                out.remove(("weapon", i))
        elif ("system", kind) in out:
            out.remove(("system", kind))
        return out
    firing.location_slots = slots
    try:
        yield
    finally:
        firing.location_slots = orig


# kind -> (fixture, game, the phases whose pool check it trips). Over the
# stream games and the sample (57 phases) the three trip 21, 9 and 27 phases;
# one game each here. Under the syncs own_slots replaces, the weapon error
# tripped none (review, 2026-12-16).
SEEDED_SLOT_TABLE = {
    "weapon": ("sample", "g155_s256", ["round 3", "round 5"]),
    "heat_sink": ("stream", "physical_punch_left_4", ["round 2"]),
    "jump_jet": ("sample", "g05_s106", ["round 2"]),
}


@pytest.mark.parametrize("kind", sorted(SEEDED_SLOT_TABLE))
def test_seeded_slot_table(kind):
    """A slot dropped from the sim's slot table trips the pool check at the
    phases below (the pool is the sim's own: module docstring)."""
    which, name, want = SEEDED_SLOT_TABLE[kind]
    g = _select(which)[name]
    with slot_table_short(kind):
        res = check_game(g["obs"], g["seed"], BOARD)
    assert [p.where for p in res.phases if p.pool_errors] == want
    clean = check_game(g["obs"], g["seed"], BOARD)
    assert [p.where for p in clean.phases if p.pool_errors] == []


def test_seeded_slot_rules():
    """The two controls are seeded slot-rule errors: each misses phases Java's
    rule reproduces (counts in EXPECTED)."""
    s, _ = _summary(_results("stream"))
    assert s["java_no_reroll"] < s["java"] and s["sim"] < s["java"]


def test_module_patches_restored():
    """check_game leaves the stream replay and the sim as it found them."""
    from tests.sim_validation import physical_exchange as pe
    from tests.sim_validation import physical_stream as ps

    def now():
        return (ps._try, ps._Phase, ps.StreamDice.choice, firing._apply_critical,
                pe._sync_spent_slots, pe._sync_sink_and_jet_slots)
    before = now()
    g = _select("stream")["physical_punch_right_1"]
    check_game(g["obs"], g["seed"], BOARD)
    assert now() == before
    assert css.firing is firing
