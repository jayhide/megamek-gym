"""Hull breach: the sim's consequences of a breached location against stored
Java states (no JVM).

``tests/data/java_corpus_breach_states.json.gz`` (``java_corpus.py
slice-breach``; megamek ``rl-building-fields`` ``4df46c5cb8``, the sets
``ac10`` / ``topup`` / ``skid`` of docs/experiments/2026-11-29-bridge-fields-and-breach.md)
holds **every** fire state of those 460 Java games whose attacker has a
breached location at the volley (942) and every distinct unit state with a
breached unit (644): no sampling, and the choice does not look at the sim.
Each rebuilt unit carries Java's location statuses the way the sim's own rule
leaves them (``reconstruct.apply_exposure``); what the sim then makes of the
state is compared with Java, both directions, by the comparators of
``tests/sim_validation/corpus.py``:

* per weapon of the firing report: fireability (a weapon in a breached
  location does not fire, one fed only by a breached bin does not either), the
  to-hit number, cover, line of sight; the fire plan and its heat capacity;
* per unit: walk / run / jump MP and the crippled flag.

Pinned as ``tests/test_java_corpus.py`` pins its slice: per state in
``tests/data/java_corpus_breach_expected.json`` and per mechanism by hand
below.  ``F-breach`` was 1,125 entries on this slice without the rule
(``TestWithoutTheRule`` keeps that number: the rule is what closes them) and
is 6 with it, all six the stale-input heat cases of the groundwork entry (a
sink destroyed between the observation the units are rebuilt from and the
volley).

What this file does not pin: *when* a location is breached (the roll, the
exposure check, their order among a hit's dice): ``tests/test_breach_replay.py``
on Java's dice.  Entry: docs/experiments/2026-11-29-hull-breach.md.
"""
from __future__ import annotations

import copy
import hashlib
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path

import pytest

from megamek_gym.sim.unit import LOC_NAMES, Location
from tests.sim_validation import corpus as C
from tests.sim_validation.reconstruct import apply_breach, breached_locations

EXPECTED = Path(__file__).parent / "data" / "java_corpus_breach_expected.json"
N_CHUNKS = 8

pytestmark = pytest.mark.skipif(
    not C.BREACH_FIXTURE.exists()
    or not (C.REPO.parent / "megamek").exists() and not (C.REPO / "megamek").exists(),
    reason="fixture or the megamek board files are missing")

@pytest.fixture(autouse=True)
def _pre_merge_java(monkeypatch):
    """The slice is the pre-merge Java's (T-208): replayed under that Java's
    cover and jump-into-water rules (``tests/sim_validation/pre_merge.py``;
    T-210, T-211; the merged rules' count: ``test_the_merged_rules_differ_on_the_record``)
    until it is re-collected. A test's own patch of the same function stays."""
    from tests.sim_validation.pre_merge import pre_merge_rules
    pre_merge_rules(monkeypatch)


def test_the_merged_rules_differ_on_the_record(monkeypatch):
    """Under the merged Java's rules the pre-merge records differ in the fire
    states with a mek in depth-1 water (the +1 "(water)"); exact count."""
    from tests.sim_validation.pre_merge import merged_rules, pre_merge_rules
    merged_rules(monkeypatch)
    pre_merge_rules(monkeypatch, cover=False, jump_water=False)   # fire control: below
    exp = _expected()["states"]
    got = Counter(C.state_id(st).split(":")[0] for st in _fixture()["states"]
                  if C.summarize_state(st) != exp[C.state_id(st)])
    assert got == {"fire": 31}, got


# Mechanism totals on the slice with the rule (``corpus.MECHANISMS``), written
# by hand; the per-state record cannot move them.
PINNED: dict[str, tuple[str, int]] = {
    # 1,125 without the rule (TestWithoutTheRule). Left: a heat sink destroyed
    # between the observation the units are rebuilt from and the volley (the
    # firing report's own numbers close: capacity = total - destroyed - breached)
    "F-breach": ("verified: comparator input older than the volley, not a breach question", 6),
    # 218 without the rule: a plan follows its weapons and heat capacity
    # 13 before buildings step B4 (2026-12-01): 4 plans of the roof / inside states below
    "F-plan-follows": ("follows from the fireability / line-of-sight difference of the same state", 9),
    "F-underwater": ("known (not ported, Compute.java:1426-1466)", 10),
    "F-prone-water-arc": ("known (TODO.md T-093, water-cover review)", 6),
    # 12 without the rule: 5 were "Java: Weapon out of ammo." on a weapon whose
    # only bin is in a breached location
    "F-other": ("unverified (to-hit of a prone attacker in water; one range reading)", 7),
    # F-roof 2 and M-inside 4 before buildings step B4 (2026-12-01): line of sight and
    # fire from each unit's own elevation (on the roof, inside, in a basement;
    # firing.unit_top / los.java_los); these records carry Java's elevations and
    # building state, and every such state is exact now. No allowance left.
    # M-under-bridge 2 before buildings step B2 (2026-12-01): the reconstruction
    # seats Java's elevation under the bridge and the state's line of sight
    # agrees with Java
    "U-other": ("unverified (jump MP of a Jenner with a destroyed jet slot, sim lower)", 1),
    # an engine hit with a destroyed gyro: crippled upstream, HEAVY in the old
    # Java's record (T-301 ported); the two states of one Jenner, until T-208
    "U-crippled-upstream": ("known: old-Java record, Mek.isCrippled ported (T-301)", 2),
}

# The four classes of the groundwork entry on this slice when the units carry
# no breach state (the sim before the rule, or a rule that did nothing)
WITHOUT_THE_RULE = {
    "fire | sim-only | fireability | Java can_fire false, cause not in the record": 508,
    "fire | value | fire-control input | heat_capacity: sim higher": 465,
    "unit | value | unit | crippled: sim False java True": 115,
    "unit | value | unit | mp_jump: sim higher": 37,
}


@lru_cache(maxsize=1)
def _fixture() -> dict:
    return C.load_fixture(C.BREACH_FIXTURE)


@lru_cache(maxsize=1)
def _expected() -> dict:
    return json.loads(EXPECTED.read_text())


def _strip(st: dict) -> dict:
    """The state as a record without the hull-breach fields."""
    st = copy.deepcopy(st)
    for u in st["units"]:
        for a in u["armor"]:
            a.pop("exposure", None)
            a.pop("breached", None)
        for part in (u.get("ammo", []), u.get("weapons", [])):
            for x in part:
                x.pop("breached", None)
        u.pop("jj_br", None)
    if st["k"] == "fire":
        for e in ("rl_entity", "opp_entity"):
            for k in ("exposure", "heat_sinks_breached", "jump_jets_breached"):
                st["fr"][e].pop(k, None)
    return st


def _mechanisms(records) -> Counter:
    out: Counter = Counter()
    for rec in records:
        for key, n in rec.get("residual", {}).items():
            m = C.mechanism_of(key)
            assert m is not None, f"residual class without a mechanism: {key}"
            out[m] += n
    return out


class TestSlice:
    def test_fixture_meta(self):
        fx = _fixture()
        meta = fx["meta"]
        assert meta["megamek"] == "4df46c5cb8"
        assert meta["sets"] == ["ac10", "skid", "topup"]
        assert all(g["forced_withdrawal"] is False for g in meta["game_meta"].values())
        assert meta["n"] == dict(Counter(s["k"] for s in fx["states"])) == {"fire": 942, "unit": 644}
        ids = [C.state_id(s) for s in fx["states"]]
        assert len(ids) == len(set(ids))
        assert sorted(ids) == sorted(_expected()["states"])
        # every state is one with a breach in Java's record
        for st in fx["states"]:
            if st["k"] == "fire":
                assert -1 in st["fr"]["rl_entity"]["exposure"]
            else:
                assert any(breached_locations(u) for u in st["units"])

    @pytest.mark.parametrize("chunk", range(N_CHUNKS))
    def test_states_exact(self, chunk):
        """Every state: compared / skipped counts and residual classes exactly
        as recorded, nothing missing, nothing extra."""
        states = _fixture()["states"]
        exp = _expected()["states"]
        bad = []
        for st in states[chunk::N_CHUNKS]:
            got = C.summarize_state(st)
            if got != exp[C.state_id(st)]:
                bad.append(f"{C.state_id(st)}:\n      now      {got}\n      recorded {exp[C.state_id(st)]}")
        assert not bad, f"{len(bad)} state(s) differ from the record:\n  " + "\n  ".join(bad[:8])

    def test_mechanism_totals(self):
        totals = _mechanisms(_expected()["states"].values())
        pinned = {name: total for name, (_status, total) in PINNED.items()}
        assert dict(totals) == pinned
        exp = _expected()
        assert exp["skips"] == {}
        assert exp["totals"] == C.expected_totals(exp["states"])

    def test_the_six_left_are_stale_sink_counts(self):
        """The F-breach entries left: in each, the sim's capacity is above
        Java's by whole sinks, and the firing report's own breached-sink count
        differs from the unit observation's (a sink state newer than the
        observation the unit is rebuilt from) or a sink was destroyed in
        between (the report's capacity is below total - destroyed - breached of
        the observation)."""
        fx, exp = _fixture(), _expected()["states"]
        n = 0
        for st in fx["states"]:
            res = exp[C.state_id(st)].get("residual", {})
            if not any("heat_capacity" in k for k in res):
                continue
            n += 1
            e = st["fr"]["rl_entity"]
            pre = next(u for u in st["units"] if u["owner"] == e["owner"])
            cs = pre["crit_state"]
            per = 2 if "Preta" in pre["chassis"] else 1
            from_obs = (cs["heat_sinks_total"] - cs["heat_sinks_destroyed"] - e["heat_sinks_breached"]) * per \
                if "heat_sinks_total" in cs else None
            assert (e["heat_sinks_breached"] != cs["heat_sinks_breached"]
                    or (from_obs is not None and e["heat_capacity"] < from_obs)), C.state_id(st)
        assert n == 6


class TestWithoutTheRule:
    """Two-sided control: the same states with the breach fields removed give
    the groundwork's four difference classes back, in the numbers written
    above; with them, none of the weapon / crippled / jump entries is left.
    A rule that did nothing, or half of it, cannot pass both."""

    @lru_cache(maxsize=1)  # noqa: B019 (one fixture, kept for the session on purpose)
    def _stripped(self):
        return [C.summarize_state(_strip(st)) for st in _fixture()["states"]]

    def test_four_classes_come_back(self):
        got: Counter = Counter()
        for rec in self._stripped():
            for key, n in rec.get("residual", {}).items():
                if C.mechanism_of(key) == "F-breach":
                    got[key.split(" (")[0]] += n
        assert dict(got) == WITHOUT_THE_RULE
        assert sum(WITHOUT_THE_RULE.values()) == 1125

    def test_with_the_rule_only_the_heat_cases_stay(self):
        left: Counter = Counter()
        for rec in _expected()["states"].values():
            for key, n in rec.get("residual", {}).items():
                if C.mechanism_of(key) == "F-breach":
                    left[key.split(" (")[0]] += n
        assert dict(left) == {"fire | value | fire-control input | heat_capacity: sim higher": 6}


class TestReferenceEmulation:
    def test_native_state_equals_apply_breach(self):
        """The groundwork's reference emulation (``reconstruct.apply_breach``:
        weapons of a breached location out, breached sinks and jets not
        working, breached bins empty) and the sim's own breach state give the
        same heat capacity, jump MP, crippled flag and set of usable weapons
        on every unit of the slice."""
        n = 0
        for st in _fixture()["states"]:
            if st["k"] != "unit":
                continue
            for u in st["units"]:
                if u.get("destroyed") or u.get("crit_state") is None:
                    continue
                native = C.rebuild_unit(u, walk_override=False)
                ref = C.rebuild_unit(u, walk_override=False, breach=True)
                weapons = range(len(native.template.weapons))
                assert [native.weapon_inoperable(i) for i in weapons] \
                    == [ref.weapon_inoperable(i) for i in weapons], C.state_id(st)
                assert (native.heat_capacity, native.jump_mp, native.is_crippled(),
                        native.walk_mp, native.run_mp) \
                    == (ref.heat_capacity, ref.jump_mp, ref.is_crippled(),
                        ref.walk_mp, ref.run_mp), C.state_id(st)
                # ... and Java's own heat capacity
                assert native.heat_capacity == u["crit_state"]["heat_capacity"], C.state_id(st)
                n += bool(apply_breach(C.rebuild_unit(u, exposure=False), u))
        assert n == 751                 # units with a breached location, of 1,288


class TestControls:
    """A seeded error per direction must be reported."""

    def _fire_state(self, pred):
        return next(st for st in _fixture()["states"] if st["k"] == "fire" and pred(st))

    def test_a_breach_taken_away_is_reported(self):
        """Java's breached weapon made merely wet: the sim fires it, Java does
        not ("sim-only")."""
        def has_explained_weapon(st):
            s = C.summarize_state(_strip(st))
            return any("Java can_fire false" in k for k in s.get("residual", {}))
        st = self._fire_state(has_explained_weapon)
        assert not any("Java can_fire false" in k
                       for k in C.summarize_state(st).get("residual", {}))
        bad = copy.deepcopy(st)
        e = bad["fr"]["rl_entity"]
        e["exposure"] = [2 if x < 0 else x for x in e["exposure"]]
        got = C.summarize_state(bad)
        assert any("sim-only | fireability | Java can_fire false" in k for k in got["residual"])

    def test_a_breach_added_is_reported(self):
        """A location Java fires a weapon from, marked breached: Java gives a
        to-hit number, the sim rules the weapon out ("java-only")."""
        def fires_one(st):
            rec = C.state_record(st)
            return "skip" not in rec["res"] and rec["res"]["n_to_hit"] > 0
        st = self._fire_state(fires_one)
        before = C.state_record(st)["res"]
        me = C.fire_units(st["units"], st["fr"])[0]
        java = [w for w in st["fr"]["rl_weapons"] if w["weapon_name"] != "Anti-Missile System"]
        wi = next(wi for jw, wi in zip(java, me.template.weapon_fire_order)
                  if jw.get("can_fire") and not jw.get("impossible"))
        bad = copy.deepcopy(st)
        bad["fr"]["rl_entity"]["exposure"][int(me.template.weapons[wi].location)] = -1
        after = C.state_record(bad)["res"]
        assert len(after["java_only"]) > len(before["java_only"])

    def test_unit_comparator_reports_a_missing_jet_breach(self):
        """A breached jump-jet location made merely wet: the sim's jump MP is
        above Java's."""
        st = next(s for s in _fixture()["states"] if s["k"] == "unit"
                  and any(u.get("jj_br") for u in s["units"]))
        assert not any("mp_jump: sim higher" in k
                       for k in C.summarize_state(st).get("residual", {}))
        bad = copy.deepcopy(st)
        for u in bad["units"]:
            for a in u["armor"]:
                if a["location"] in (u.get("jj_br") or {}):
                    a.update(exposure=2, breached=False)
        got = C.summarize_state(bad)
        assert any("mp_jump: sim higher" in k for k in got["residual"])
        assert LOC_NAMES[Location.CT] == "CT"


def test_the_merged_fire_control_differs_on_the_record(monkeypatch):
    """The merged Java's fire control alone (T-212 heat tolerance, T-339 plan
    valuation and ammunition, T-340 spot; 2026-12-16-port-fire-control), the
    pre-merge cover and jump rules kept: the fire states whose plan moves;
    exact count."""
    from tests.sim_validation.pre_merge import merged_rules, pre_merge_rules
    merged_rules(monkeypatch)
    pre_merge_rules(monkeypatch, fire_control=False)
    exp = _expected()["states"]
    ids = sorted(C.state_id(st) for st in _fixture()["states"]
                 if C.summarize_state(st) != exp[C.state_id(st)])
    assert Counter(i.split(":")[0] for i in ids) == {"fire": 14}, ids
    # which states, not only how many: sha256 of the sorted ids, one per line
    assert hashlib.sha256("\n".join(ids).encode()).hexdigest() == "1c7b4d2d93493d77f414cb8da84e3705dfc8ea1d3e072cf257f8a866a1788e3c", ids
