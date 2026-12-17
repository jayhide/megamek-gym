"""Hull breach: the sim's consequences of a breached location against stored
Java states (no JVM).

``tests/data/java_corpus_breach_states.json.gz`` (``java_corpus.py
slice-breach``; megamek ``6463b6e96d`` (the merged Java), the sets
``ac10`` / ``topup`` / ``skid`` of docs/experiments/2026-11-29-bridge-fields-and-breach.md)
holds **every** fire state of those 460 Java games whose attacker has a
breached location at the volley (715) and every distinct unit state with a
breached unit (587): no sampling, and the choice does not look at the sim.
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
below.  ``F-breach`` was 819 entries on this slice without the rule
(``TestWithoutTheRule`` keeps that number: the rule is what closes them) and
is 3 with it, all three the stale-input heat cases of the groundwork entry (a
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

# Mechanism totals on the slice with the rule (``corpus.MECHANISMS``), written
# by hand; the per-state record cannot move them.
PINNED: dict[str, tuple[str, int]] = {
    # 819 without the rule (TestWithoutTheRule). Left: a heat sink destroyed
    # between the observation the units are rebuilt from and the volley (the
    # firing report's own numbers close: capacity = total - destroyed - breached)
    "F-breach": ("verified: comparator input older than the volley, not a breach question", 3),
    "F-plan-follows": ("follows from the fireability / line-of-sight difference of the same state", 5),
    "F-underwater": ("known (not ported, Compute.java:1426-1466)", 5),
    "U-other": ("unverified (jump MP of a Jenner with a destroyed jet slot, sim lower)", 1),
}

# The four classes of the groundwork entry on this slice when the units carry
# no breach state (the sim before the rule, or a rule that did nothing)
WITHOUT_THE_RULE = {
    "fire | sim-only | fireability | Java can_fire false, cause not in the record": 347,
    "fire | value | fire-control input | heat_capacity: sim higher": 312,
    "unit | value | unit | crippled: sim False java True": 130,
    "unit | value | unit | mp_jump: sim higher": 30,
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
            # ammo_shots: the volley's usable rounds leave a breached bin out
            # already (``corpus.fire_units`` takes them since T-703)
            for k in ("exposure", "heat_sinks_breached", "jump_jets_breached", "ammo_shots"):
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
        assert meta["megamek"] == "6463b6e96d"
        assert meta["sets"] == ["ac10", "skid", "topup"]
        assert all(g["forced_withdrawal"] is False for g in meta["game_meta"].values())
        assert meta["n"] == dict(Counter(s["k"] for s in fx["states"])) == {"fire": 715, "unit": 587}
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

    def test_the_three_left_are_stale_sink_counts(self):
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
        assert n == 3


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
        assert sum(WITHOUT_THE_RULE.values()) == 819

    def test_with_the_rule_only_the_heat_cases_stay(self):
        left: Counter = Counter()
        for rec in _expected()["states"].values():
            for key, n in rec.get("residual", {}).items():
                if C.mechanism_of(key) == "F-breach":
                    left[key.split(" (")[0]] += n
        assert dict(left) == {"fire | value | fire-control input | heat_capacity: sim higher": 3}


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
        assert n == 640                 # units with a breached location, of 1,174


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
        me = C.fire_units(st["units"], st["fr"], st["su"])[0]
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


#: rule -> the states each pre-merge rule moves on the slice: by kind, and
#: which ones (sha256 of the sorted state ids, one per line). No jump-into-water
#: control: the slice has no move state, so that rule cannot move it. The
#: pre-merge fire control moves one state here, through its heat tolerance
#: alone (T-212; the valuation, pooled-ammunition, loadAmmo and spot rules move
#: none: the breached attackers' plans are rarely heat- or ammunition-bound)
OLD_RULE_STATES = {
    "water": ({"fire": 27}, "6905809b62c350e9a09d47e0a4f3dd29f42b7ee01dea4f197e3d9683be5ca92a"),
    "fire_control": ({"fire": 1}, "52ed89e03943228f3a1c3d1f713d13f7c56218f639dab518db905fa63355ca5e"),
}
#: the one state the pre-merge fire control moves
FIRE_CONTROL_STATE = "fire:topup/downtown_preta_hbk_s2_5.json.gz:12:0"


def _old_rule(monkeypatch, rule: str) -> None:
    """The pre-merge Java's rule *rule* (T-208), as a seeded error: ``water``
    no +1 for the depth-1 water a mek stands in (T-210); ``fire_control`` the
    pre-merge fire control (T-212, T-339, T-340; ``fire_plan.PRE_MERGE_FIRE_CONTROL``)."""
    from megamek_gym.sim import firing
    if rule == "water":
        monkeypatch.setattr(firing, "water_cover_plus", lambda *a, **k: False)
    else:
        from tests.sim_validation.fire_plan import PRE_MERGE_FIRE_CONTROL, pre_merge_fire_control
        pre_merge_fire_control(monkeypatch, *PRE_MERGE_FIRE_CONTROL)


@pytest.mark.parametrize("rule, want", OLD_RULE_STATES.items())
def test_the_old_rule_differs_on_the_record(monkeypatch, rule, want):
    """Seeded-error control: each pre-merge rule the slice was once replayed
    under (``pre_merge``'s switches, removed with the re-collection on the
    merged Java, T-208 P3) moves states of the record; exact counts and the
    states themselves."""
    counts, digest = want
    _old_rule(monkeypatch, rule)
    exp = _expected()["states"]
    ids = sorted(C.state_id(st) for st in _fixture()["states"]
                 if C.summarize_state(st) != exp[C.state_id(st)])
    assert dict(Counter(i.split(":")[0] for i in ids)) == counts, ids
    assert hashlib.sha256("\n".join(ids).encode()).hexdigest() == digest, ids
    if rule == "fire_control":
        assert ids == [FIRE_CONTROL_STATE]
