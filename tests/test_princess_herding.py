"""Princess's herding anchor (``sim/princess_heatmap.py``, ``sim/battle_value.py``)
against the real Princess.

Java herds to her friendly heat map's hot spot (``PathRanker.java:119``,
``Princess.getFriendlyHotSpot``). The fixture
(``tests/data/princess_herding_states.json.gz``, written by
``tools/validation/princess_path_states.py --compact --slim`` from a collection
with the bridge's ``rl.debug.paths`` dump, megamek ``04ee0bed90``) holds per
real-Princess move decision her unit, the heat map as Java logged it at the
decision (activity map in ``HashMap`` iteration order, last known positions,
hot-spot ratings, the anchor), the herding term of the first 20 ranked paths,
her move into the map (weight and its inputs, map before / after) and the end
phases that followed (map before / after ``ageMaps``).

``TestAgainstJava`` pins every step exactly: the weight (her current Battle
Value and MP), the move update, the end-phase ageing, the ratings and anchor
read from a logged map, the herding term per ranked path, and the map as the
sim builds it through a whole game from its own weights. ``TestRules`` needs
no fixture.
"""
from __future__ import annotations

import gzip
import json
import random
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "validation"))

import princess_path_states as ps  # noqa: E402

from megamek_gym.sim.princess_physical import princess_view
from megamek_gym.reward import hex_distance  # noqa: E402
from megamek_gym.sim.battle_value import current_bv  # noqa: E402
from megamek_gym.sim.game import Game  # noqa: E402
from megamek_gym.sim.princess_heatmap import (  # noqa: E402
    FriendlyHeatMap, JavaCoordsMap, java_direction, java_double_sum, java_hash, move_weight,
)
from megamek_gym.sim.unit import UNIT_TEMPLATES, Location, Unit  # noqa: E402

FIXTURE = Path(__file__).parent / "data" / "princess_herding_states.json.gz"
# MoveToContact paths of no MP (CLIMB_MODE_ON only): Java's one step, not empty
MTC_CLIMB = 5
# test_choice_with_the_anchor: per-path ranks of the stored first 20 equal
# Java's (bit for bit) with the anchor in 556 decisions, without it in 174
# (none in which only no-anchor matches); the Preta's are exact since its
# damage estimate leaves the Snub-Nose PPC out (35 decisions) and counts its
# AMS within one hex (118, 2026-11-28: FireControl.getMaxDamageAtRange lists
# the AMS among the weapons, damage 2 at ranges 0-1); the 254 hold the other
# open terms of her score. Jump-jet damage is matched to Java's jump MP since
# the 2026-11-26 review (468 / 162 / 333 while such decisions were skipped).
# The facing term on Java's Coords.direction (fdlibm atan, Math.round half up)
# and front-armor side bias (2026-11-28): rank-exact with the anchor 556 -> 759
# (exact choice 510 -> 746, sim paths above Java's stored ranks 34 -> 1); the 51
# left hold the other open terms
# Since 2026-11-30 (her moved-enemy line of sight at the units' current state,
# ``princess.los_as_they_stand``): Woodland Hunchback seed 16 round 18 (the RL
# unit prone) is rank-exact (was anchor False / none False: 51 -> 50, 525 -> 526),
# and the one decision with a sim path above Java's stored ranks is exact (746 ->
# 748 with the first).
# Since 2026-12-07 the harness's reconstructed units carry their leg actuator
# hits one by one (``reconstruct_unit``: upper / lower leg / foot; before only
# the hip and a sum), which her guess of a kick reads (+2 / +2 / +1): 8 more
# decisions rank-exact with the anchor (50 -> 42), exact choice 748 -> 756.
CHOICE = {"exact": 756, "ranks: anchor False, none False": 42,
          "ranks: anchor True, none False": 531, "ranks: anchor True, none True": 237,
          "rank-exact UrbanMech": 212, "rank-exact Locust": 124, "rank-exact Hunchback": 100,
          "rank-exact Jenner": 83, "rank-exact Trebuchet": 74, "rank-exact Preta": 175,
          "tie longer than the stored paths": 12, "not in the sim's list": 10}
# Under each merged rule alone (the old-record controls): the decisions by
# whether the sim's rank of every stored path is Java's with / without the
# anchor, and the rank-exact ones whose pick is not first: the rank term the
# switch owns
CHOICE_MERGED = {
    "closing": ({"ranks: anchor False, none False": 809, "ranks: anchor True, none True": 1}, 0),
    "physical": ({"ranks: anchor False, none False": 468, "ranks: anchor True, none False": 257,
                  "ranks: anchor True, none True": 85}, 0),
    "hot_spot": ({"ranks: anchor False, none False": 52, "ranks: anchor True, none False": 521,
                  "ranks: anchor True, none True": 237}, 0),
    "hold": ({"ranks: anchor False, none False": 139, "ranks: anchor True, none False": 439,
              "ranks: anchor True, none True": 232}, 0),
}
SKIPS = {None: 2172, "fell": 40}
_SHORT = {"Map Set 6/16x17 Woodland": "Woodland", "Map Set 3/16x17 Desert Mountain 2": "Desert"}


@lru_cache(maxsize=1)
def _fixture():
    return json.loads(gzip.decompress(FIXTURE.read_bytes()))


def _ident(d: dict) -> tuple:
    return (_SHORT[d["board"]], d["unit"].split()[0], d["seed"], d["round"], d["k"])


def _map(rec: dict, after: dict | None = None) -> FriendlyHeatMap:
    """A logged map, rebuilt by inserting in Java's iteration order at the
    smallest capacity that reproduces it (and *after*'s order, the same map
    one step on, at that capacity or larger: a ``HashMap`` never shrinks, so a map that once held more
    than 12 entries iterates at capacity 32 with fewer; within a bucket the
    order is insertion order, so the rebuild is Java's map)."""
    for cap in (16, 32, 64, 128):
        hm = FriendlyHeatMap()
        hm.activity.cap = cap
        for x, y, w in rec["activity"]:
            hm.activity.put((x, y), w)
        for i, x, y in rec["last"]:
            hm.last[i] = (x, y)
        if (hm.activity.cap == cap and _order_at(rec, cap)
                and (after is None or any(_order_at(after, c) for c in (16, 32, 64, 128) if c >= cap))):
            return hm
    raise AssertionError(f"no capacity reproduces {rec}")


def _order_at(rec: dict, cap: int) -> bool:
    m = JavaCoordsMap()
    m.cap = cap
    for x, y, _w in rec["activity"]:
        m.put((x, y), 0)
    return m.cap == cap and [list(k) for k in m.keys()] == [[x, y] for x, y, _ in rec["activity"]]


def _lists(hm: FriendlyHeatMap):
    return ([[x, y, w] for (x, y), w in hm.activity.items()],
            sorted([k, *v] for k, v in hm.last.items()))


def _logged(rec: dict):
    return [list(t) for t in rec["activity"]], sorted(list(t) for t in rec["last"])


def _unit(d: dict) -> Unit:
    """Her unit as stored (a weapon's ``destroyed`` is Java's
    ``Mounted.isDestroyed()``: ``Unit.weapon_mount_destroyed``, False for a
    missing mount of a blown-off limb that no critical hit destroyed)."""
    from tests.sim_validation.reconstruct import reconstruct_unit
    u = reconstruct_unit(d["opp"], d["unit"])
    u.heat = d["opp"]["heat"]
    _match_jets(u, d["opp"])
    # crew hits (Java's damage level reads them; the sim's units get
    # pilot_hits with pilot damage, princess_morale._crew_hits)
    u.pilot_hits = d["opp"].get("crit_state", {}).get("pilot_hits", 0)
    return u


def _rl_unit(d: dict) -> Unit:
    from tests.sim_validation.reconstruct import reconstruct_unit
    u = reconstruct_unit(d["rl"], d["unit"])
    ps.impose_readiness(u, d["rl"])           # Java's readiness, where recorded (T-206)
    _match_jets(u, d["rl"])
    u.pilot_hits = d["rl"].get("crit_state", {}).get("pilot_hits", 0)
    return u


def _match_jets(u: Unit, java: dict) -> None:
    """Jump jets lost as Java's ``mp_jump`` says: the reconstruction carries
    no jump-jet damage (a critical hit, or the jets of a destroyed torso);
    which torso lost them does not change the BV (every supported unit's jets
    sit in its torsos, no water in the fixture's boards), the count does."""
    want = java.get("mp_jump", u.jump_mp)
    while u.jump_mp > want:
        loc = next(l for l in (Location.LT, Location.RT, Location.CT)
                   if u.jump_jets_remaining.get(l, 0) > 0)
        u.jump_jets_remaining[loc] -= 1
    assert u.jump_mp == want, (u.template.name, u.jump_mp, want)


def _bvs(u: Unit) -> set[int]:
    """``current_bv`` of the stored unit; for a Preta whose left arm has taken
    internal damage both readings of its blade (counted / not): Java's
    observation lists no equipment (``ObservationBuilder`` writes weapons and
    ammo only), so the blade's ``isDestroyed()`` (a critical hit on it, or the
    arm destroyed by damage; not when the arm was blown off — the blade
    *missing* and still counted) is not in the fixture, and the blade is all
    that differs. The sim's own rule is pinned without a JVM
    (``TestRules.test_bv_blown_off_after_a_critical``)."""
    out = {current_bv(u)}
    t = u.template
    if t.chassis == "Preta" and u.armor[Location.LA][2] < t.armor[Location.LA][2]:
        blade = next(j for j, e in enumerate(t.equipment) if e.name == "Retractable Blade")
        saved = u.equipment_mount_destroyed[blade]
        for hit in (False, True):
            u.equipment_mount_destroyed[blade] = hit
            out.add(current_bv(u))
        u.equipment_mount_destroyed[blade] = saved
    return out


def _rally(d: dict) -> bool | None:
    """Was she broken before the round's morale check (Java's log)?"""
    mo = d.get("morale")
    return mo["units"][0]["rally"] if mo and mo["units"] else None


def _skip(d: dict) -> str | None:
    """Why the stored units are not her state at the round's movement start:
    ``fell`` (she moved first and the stored observation is after her move:
    Java's armor / internal at the morale check or at her move differ from it).
    Jump-jet damage, which the reconstruction lacks, is matched to Java's
    jump MP (``_match_jets``)."""
    mv = d.get("hm_move")
    _unit(d), _rl_unit(d)                 # every stored unit reconstructs (jets matched)
    armor = sum(max(a.get("armor", 0), 0) + max(a.get("rear_armor", 0) or 0, 0)
                for a in d["opp"]["armor"])
    internal = sum(max(a.get("internal", 0), 0) for a in d["opp"]["armor"])
    seen = [(b["armor"], b["internal"]) for b in d.get("hm_bv", [])]
    if mv and "armor" in mv and mv["round"] == d["round"]:
        seen.append((mv["armor"], mv["internal"]))
    if any(a != (armor, internal) for a in seen):
        return "fell"
    return None


class _DiceSum:
    """``randint(1, 6)`` twice summing to *roll* (Java's logged 2d6)."""

    def __init__(self, roll):
        self.vals = [] if roll is None else [max(1, roll - 6), roll - max(1, roll - 6)]
        self.used = False

    def randint(self, a, b):
        self.used = True
        return self.vals.pop(0)


def _empty(best: list) -> bool:
    """The sim's empty-path rule on Java's chosen path (``Game._record_princess_move``)."""
    return best[3] == 0 and not best[6]


def _choice_cases() -> tuple[dict, list]:
    """``test_choice_with_the_anchor``'s comparison: the counts, and the
    rank-exact decisions whose Java pick is not first under the sim's order."""
    import tests.test_princess_candidates as tc
    from megamek_gym.sim import princess
    n, bad = Counter(), []
    for d in _fixture()["decisions"]:
        if (_SHORT[d["board"]] != "Woodland" or not (d["rl_moved"] or d["rl_immobile"])
                or d["java"]["behavior"] != "Engaged" or d["opp"]["mp_used"] > 0
                or d["opp"]["prone"] or d["stale"] or not d.get("hm") or _skip(d)):
            continue
        opp, rl, cands, ranked = tc._sim_lists(d)
        if tc._mp(opp) != tc._java_mp(d):
            continue
        obs = princess_view(opp)
        packed = [ps.sim_path_key(m, opp, obs) for m in ranked]
        if not all(t[0] in packed for t in d["top"]):
            n["not in the sim's list"] += 1
            continue
        g = tc._game(d["unit"], d["board"])
        anchor = _map(d["hm"]).hot_spot((opp.x, opp.y))
        res = {}
        for arm, fc in (("anchor", anchor), ("none", None)):
            keys = princess._order_keys(ranked, obs, princess_view(rl), g.board, g.board_hexes,
                                        g.los_table, True, fc, set(), None)
            rank = dict(zip(packed, (k[0] for k in keys)))
            res[arm] = (keys, all(rank[v] == jr for v, jr, _ in d["top"]))
        keys, exact = res["anchor"]
        n["ranks: anchor %s, none %s" % (exact, res["none"][1])] += 1
        if not exact:
            continue
        n["rank-exact " + d["unit"].split()[0]] += 1
        floor = d["top"][-1][1]
        stored = {t[0] for t in d["top"]}
        if any(k[0] > floor and v not in stored for v, k in zip(packed, keys)):
            # a sim path above Java's last stored rank that she did not
            # rank: the ranked sets differ (not checkable on this fixture)
            n["sim path above Java's stored ranks"] += 1
            continue
        if len(d["top"]) == ps.TOP_RANKED and floor == d["top"][0][1]:
            n["tie longer than the stored paths"] += 1
            continue
        pick = keys[packed.index(d["java"]["best"])]
        if pick != max(keys):
            bad.append(_ident(d))
            continue
        n["exact"] += 1
    return dict(n), bad


@pytest.fixture
def _pre_merge_closing(monkeypatch):
    """Pre-merge Java records (T-208): Princess ranked them without the
    closing incentive and its square-up facing (T-214;
    ``tests/sim_validation/pre_merge.py``, T-350) until re-collected; the
    merged rule's difference: ``test_the_merged_closing_rule_differs``."""
    from tests.sim_validation.pre_merge import pre_merge_hot_spot, pre_merge_rules
    pre_merge_rules(monkeypatch, cover=False, jump_water=False)
    pre_merge_hot_spot(monkeypatch)     # the direction bound (2026-12-16-port-small-terrain-terms)


@pytest.mark.usefixtures("_pre_merge_closing")
class TestAgainstJava:
    def test_the_merged_hot_spot_rule_differs(self, monkeypatch):
        """Under the merged Java's hot spot (the distance bound) the
        pre-merge anchors no longer replay: the ``hot_spot`` switch is
        load-bearing."""
        from tests.sim_validation.pre_merge import merged_hot_spot
        merged_hot_spot(monkeypatch)
        n, bad = _choice_cases()
        assert ({k: v for k, v in n.items() if k.startswith("ranks")}, len(bad)) == CHOICE_MERGED["hot_spot"]

    def test_the_merged_closing_rule_differs(self, monkeypatch):
        """Under the merged Java's closing incentive and square-up (T-214)
        the pre-merge records no longer replay as pinned: the ``closing``
        switch is load-bearing."""
        from tests.sim_validation.pre_merge import merged_closing
        merged_closing(monkeypatch)
        n, bad = _choice_cases()
        assert ({k: v for k, v in n.items() if k.startswith("ranks")}, len(bad)) == CHOICE_MERGED["closing"]

    def test_the_merged_physical_rule_differs(self, monkeypatch):
        """Under the merged Java's physical path terms (T-213: best of kick /
        punches / club, the priced threat, no gate) the pre-merge records no
        longer replay as pinned: the ``physical`` switch is load-bearing."""
        from tests.sim_validation.pre_merge import merged_physical
        merged_physical(monkeypatch)
        n, bad = _choice_cases()
        assert ({k: v for k, v in n.items() if k.startswith("ranks")}, len(bad)) == CHOICE_MERGED["physical"]

    def test_the_merged_hold_rule_differs(self, monkeypatch):
        """Under the merged Java's position-hold credit (T-331: a zero-hex
        path in contact earns its exchange) the pre-merge records no longer
        replay as pinned: the ``hold`` switch is load-bearing."""
        from tests.sim_validation.pre_merge import merged_hold
        merged_hold(monkeypatch)
        n, bad = _choice_cases()
        assert ({k: v for k, v in n.items() if k.startswith("ranks")}, len(bad)) == CHOICE_MERGED["hold"]

    def test_fixture(self):
        data = _fixture()
        decs = data["decisions"]
        assert data["meta"]["megamek_git"].startswith("2af35b0971")
        assert Counter(_ident(d)[0] for d in decs) == {"Woodland": 1825, "Desert": 387}
        # why a stored unit is not her state at the round's movement start
        assert Counter(_skip(d) for d in decs) == SKIPS

    def test_logged_maps_rebuild(self):
        """Every logged map is a ``JavaCoordsMap`` order at some capacity:
        16 for most, 32 for maps that once outgrew 12 entries."""
        n = Counter()
        for d in _fixture()["decisions"]:
            for rec in [d.get("hm"), d.get("hm_move"), *d.get("hm_age", [])]:
                if rec:
                    n[_map(rec).activity.cap] += 1
        assert n == {16: 6410, 32: 221}, n

    def test_weight_is_javas(self):
        """``getTeamWeightAdjustment``: Java's BV is the morale check's (her
        unit's ``retrieveBV()``; -1, i.e. the initial BV, exactly when she was
        broken before the round's check), the sim's ``current_bv`` of her unit
        at the check where it is set; walk / jump MP the sim's; the weight
        ``move_weight`` of them."""
        n = Counter()
        for d in _fixture()["decisions"]:
            mv = d.get("hm_move")
            if not mv or mv["round"] != d["round"] or mv["len"] == 0 or _skip(d):
                continue
            u = _unit(d)
            rally = _rally(d)
            assert (mv["bv"] == -1) == bool(rally), _ident(d)
            bv = mv["initbv"] if mv["bv"] == -1 else mv["bv"]
            assert mv["initbv"] == u.template.bv, _ident(d)
            if mv["bv"] != -1:
                assert mv["bv"] in _bvs(u), _ident(d)
                n["blade unobserved"] += len(_bvs(u)) > 1
            if mv["walk"] != d["java"]["wmp"]:
                # her walk MP at the move line is not the one she ranked with
                # (her client's entity changed in between)
                n["walk changed"] += 1
                continue
            assert (u.walk_mp, u.jump_mp) == (mv["walk"], mv["anyjmp"]), _ident(d)
            assert move_weight(bv, u.walk_mp, u.jump_mp) == mv["weight"], _ident(d)
            n["broken" if rally else "damaged" if bv != u.template.bv else "pristine"] += 1
        assert n == {"damaged": 1248, "pristine": 493, "broken": 331, "blade unobserved": 48,
                     "walk changed": 1}, n

    # Decisions stored on the old Java whose damage level the upstream
    # crippled rule changes (T-301 port; empty the set when T-208 re-collects)
    OLD_JAVA_CRIPPLED = {("Woodland", "Locust", 21, 8, 0), ("Woodland", "Locust", 21, 9, 0)}

    def test_morale_check_is_javas(self):
        """``MoraleUtil.checkMorale`` at the round's movement start: the damage
        level, both BV sums, the ratio's term and the target number are the
        sim's for the same units; with Java's roll the sim's check breaks /
        rallies her as Java did and keeps the BV Java kept."""
        from types import SimpleNamespace
        from megamek_gym.sim.princess_morale import bv_ratio_mod, check_morale, damage_level
        n = Counter()
        for d in _fixture()["decisions"]:
            mo, bvl = d.get("morale"), d.get("hm_bv")
            if not mo or not bvl or len(mo["units"]) != 1 or _skip(d):
                continue
            u, e = _unit(d), _rl_unit(d)
            ju = mo["units"][0]
            rally = ju["rally"]
            if _ident(d) in self.OLD_JAVA_CRIPPLED:
                # T-301 ported: an engine hit with a destroyed gyro is crippling
                # upstream (Mek.java:6975); the old Java's record says HEAVY.
                # Must still disagree until T-208 re-collects the fixture.
                assert (u.engine_hits, u.gyro_hits) == (1, 2), _ident(d)
                assert damage_level(u) == ju["damage_level"] + 1, _ident(d)
                n["old java crippled"] += 1
                continue
            assert damage_level(u) == ju["damage_level"], _ident(d)
            assert rally or mo["friendly_bv"] in _bvs(u), _ident(d)
            assert not rally or mo["friendly_bv"] == 0, _ident(d)
            assert mo["enemy_bv"] in _bvs(e), _ident(d)
            assert bv_ratio_mod(mo["friendly_bv"], mo["enemy_bv"]) == mo["bv_mod"], _ident(d)
            if "target" in ju:
                assert ju["target"] == ju["base"] + ju["damage_level"] - 1 + mo["bv_mod"], _ident(d)
            roll = ju.get("roll")
            rng = _DiceSum(roll)
            g = SimpleNamespace(opp_units=[u], rl_unit=e, princess_broken={0} if rally else set(),
                                rng=rng, forced_withdrawal=False)
            if len(_bvs(u) | _bvs(e)) > 2 or len(_bvs(u)) > 1 or len(_bvs(e)) > 1:
                n["blade unobserved"] += 1        # the sums are pinned above
                continue
            check_morale(g)
            # the dump's BV records of this round (it also carries earlier
            # rounds' when the decision before was not stored)
            now, = [b for b in bvl if b["round"] == d["round"]]
            assert rng.used == (roll is not None), _ident(d)
            assert (0 in g.princess_broken) == now["broken"], _ident(d)
            assert g.princess_round_bv.get(0, -1) == now["bv"], _ident(d)
            n["rolled" if roll is not None else "no roll"] += 1
            n["broken"] += now["broken"]
        assert n == {"no roll": 1490, "rolled": 554, "broken": 395, "blade unobserved": 98,
                     "old java crippled": 2}, n

    def test_empty_path_rule(self):
        """An empty ``MovePath`` (no step) is a chosen path of no MP that is not
        a jump: what the sim leaves out of the map."""
        n = Counter()
        for d in _fixture()["decisions"]:
            mv = d.get("hm_move")
            if not mv or mv["round"] != d["round"]:
                continue
            best = d["java"]["best_record"]
            if best[9] == "<CLIMB_MODE_ON>":
                # a MoveToContact path (DestructionAwareDestinationPathfinder
                # starts with CLIMB_MODE_ON): not ported, the sim has no such path
                assert d["java"]["behavior"] == "MoveToContact", _ident(d)
                n["mtc"] += 1
                continue
            assert (mv["len"] == 0) == _empty(best) == (best[9] == ""), _ident(d)
            if mv["len"]:
                assert tuple(mv["last_step"]) == (best[0], best[1]), _ident(d)
            n[mv["len"] == 0] += 1
        assert n == {False: 2101, True: 57, "mtc": MTC_CLIMB}, n

    def test_move_update(self):
        """``updateTrackers(MovePath)``: map before + her move = map after."""
        n = 0
        for d in _fixture()["decisions"]:
            mv, after = d.get("hm_move"), d.get("hm_moved")
            if not mv or not after or mv["round"] != d["round"]:
                continue
            hm = _map(mv, after)
            last = tuple(mv["last_step"]) if mv["last_step"] else None
            hm.record_move(d["opp"]["id"], mv["len"] == 0, last, mv["weight"])
            assert _lists(hm) == _logged(after), _ident(d)
            n += 1
        assert n == 2163

    def test_end_phase(self):
        """``updateFriendlyHeatMap``: last known positions refreshed, the
        entries halved or decayed by 200, trimmed at 60 % zeros."""
        n = Counter()
        for d in _fixture()["decisions"]:
            for before, after in zip(d.get("hm_age", []), d.get("hm_aged", [])):
                hm = _map(before, after)
                pos = {i: (x, y) if tr and x >= 0 else None for i, x, y, tr in before["units"]}
                hm.end_phase({k: pos.get(k) for k in hm.last})
                assert _lists(hm) == _logged(after), _ident(d)
                n[len(after["activity"]) < len(before["activity"])] += 1
        assert n == {False: 1576, True: 657}, n        # True: entries trimmed

    def test_ratings_and_anchor(self):
        """``getHotSpotRating`` of every positive entry and
        ``getHotSpot(her hex, true)`` from the logged map."""
        n = Counter()
        for d in _fixture()["decisions"]:
            st = d.get("hm")
            if not st:
                continue
            hm = _map(st)
            got = [[x, y, hm.rating((x, y))] for (x, y), w in hm.activity.items() if w > 0]
            assert got == st["ratings"], _ident(d)
            a = hm.hot_spot((d["opp"]["x"], d["opp"]["y"]))
            assert a == (tuple(st["anchor"]) if st["anchor"] else None), _ident(d)
            n["none" if a is None else "own" if a == (d["opp"]["x"], d["opp"]["y"]) else "other"] += 1
        assert n == {"own": 1116, "none": 739, "other": 357}, n

    def test_herding_per_ranked_path(self):
        """``calculateHerdingMod``: distance from the anchor to the path's end
        (herd mentality 1.0), 0 without an anchor — every stored ranked path."""
        n = 0
        for d in _fixture()["decisions"]:
            st, herd = d.get("hm"), d.get("herd")
            if not st or herd is None:
                continue
            a = st["anchor"]
            for (v, _rank, _dmg), h in zip(d["top"], herd):
                x, y = v & 31, v >> 5 & 31
                assert h == (0.0 if a is None else float(hex_distance(a[0], a[1], x, y))), _ident(d)
                n += 1
        assert n == 43056

    def test_whole_game_chain(self):
        """The map as the sim builds it through a game, from its own weights
        (her BV and MP at each decision) and Java's moves and end-phase hexes,
        is Java's at every decision of the game (games without a missing
        decision)."""
        games: dict[tuple, list] = {}
        for d in _fixture()["decisions"]:
            games.setdefault((d["board"], d["unit"], d["seed"]), []).append(d)
        n = Counter()
        for key, decs in games.items():
            decs.sort(key=lambda d: (d["round"], d["k"]))
            rounds = [d["round"] for d in decs]
            if rounds != list(range(1, len(rounds) + 1)) or any(not d.get("hm") for d in decs):
                n["gap"] += 1
                continue
            if any(_skip(d) for d in decs):
                n["skip"] += 1
                continue
            if any(d.get("hm_move") and d["hm_move"]["round"] == d["round"]
                   and d["hm_move"]["walk"] != d["java"]["wmp"] for d in decs):
                # her walk MP at the move line is not the one she ranked with
                # (test_weight_is_javas "walk changed")
                n["walk changed"] += 1
                continue
            hm = FriendlyHeatMap()
            for d in decs:
                assert _lists(hm) == _logged(d["hm"]), (_ident(d), _lists(hm), d["hm"])
                best = d["java"]["best_record"]
                mv = d.get("hm_move")
                if mv and mv["round"] == d["round"] and mv["len"]:
                    u = _unit(d)
                    bvs = _bvs(u)
                    bv = u.template.bv if _rally(d) else (mv["bv"] if mv["bv"] in bvs else min(bvs))
                    hm.record_move(d["opp"]["id"], False, (best[0], best[1]),
                                   move_weight(bv, u.walk_mp, u.jump_mp))
                for before in d.get("hm_age", []):
                    pos = {i: (x, y) if tr and x >= 0 else None for i, x, y, tr in before["units"]}
                    hm.end_phase({k: pos.get(k) for k in hm.last})
                n["decisions"] += 1
            n["games"] += 1
        assert n == {"decisions": 1758, "games": 178, "skip": 12, "gap": 25, "walk changed": 1}, n


    def test_choice_with_the_anchor(self):
        """Her score with the herding term, moved-enemy decisions on Woodland
        (standing, ``Engaged``, her stored first ranked paths all among the
        sim's validated candidates): where the sim's rank of every stored path
        is Java's (the anchor from the logged map: ``test_ratings_and_anchor``),
        Java's pick is first under the sim's whole order (rank, hexes moved,
        expected damage) up to a full tie (these decisions are from the Java
        whose ties went by identity hash); without the anchor the
        same decisions' ranks are not Java's. Ranks compare exactly: Java's
        logged doubles are the sim's bit for bit on every rank-exact decision."""
        n, bad = _choice_cases()
        assert bad == []
        assert n == CHOICE, n


class TestRules:
    def test_java_hash_order(self):
        """Iteration by bucket ``(961 + 31 x + y) & 15``, then insertion."""
        m = JavaCoordsMap()
        for k in [(8, 10), (5, 10), (7, 10)]:
            m.put(k, 1)
        assert m.keys() == [(8, 10), (7, 10), (5, 10)]          # buckets 3, 4, 6
        assert java_hash(8, 10) == 1219
        # same bucket: insertion order; a key re-inserted after removal goes last
        a, b = (0, 0), (1, 1)                                   # 961 & 15 == 977 & 15 == 1
        assert java_hash(*a) & 15 == java_hash(*b) & 15
        m = JavaCoordsMap()
        m.put(b, 1)
        m.put(a, 1)
        assert m.keys() == [b, a]
        m.remove_if(lambda v: True)
        m.put(a, 1)
        m.put(b, 1)
        assert m.keys() == [a, b]

    def test_resize_past_twelve(self):
        m = JavaCoordsMap()
        for i in range(13):
            m.put((i, 0), 1)
        assert m.cap == 32
        m.remove_if(lambda v: True)
        assert m.cap == 32                                      # never shrinks

    def test_double_sum_is_compensated(self):
        vals = [0.1] * 10
        # The control is a plain left-to-right addition, not the builtin: `sum()` of
        # floats is itself compensated from Python 3.12 on (1.0 here).
        naive = 0.0
        for v in vals:
            naive += v
        assert java_double_sum(vals) == 1.0 != naive

    def test_direction_of_a_hex_to_itself(self):
        assert java_direction(4, 4, 4, 4) == 5

    def test_end_phase_decay(self):
        hm = FriendlyHeatMap()
        hm.record_move(0, False, (5, 5), 467)
        hm.end_phase({0: (5, 5)})
        assert hm.activity.items() == [((5, 5), 267)]
        hm.record_move(0, False, (6, 5), 300)
        hm.end_phase({0: (6, 5)})
        assert dict(hm.activity.items()) == {(5, 5): 133, (6, 5): 100}
        hm.end_phase({0: (6, 5)})                               # 66, 0: one zero in two
        assert dict(hm.activity.items()) == {(5, 5): 66, (6, 5): 0}
        hm2 = FriendlyHeatMap()
        hm2.record_move(0, False, (5, 5), 1)                    # a Locust's weight
        hm2.end_phase({0: (5, 5)})
        assert hm2.activity.items() == [] and hm2.hot_spot((5, 5)) is None

    def test_hot_spot_bound_is_the_distance(self):
        """The merged Java's loop keeps the nearest top-rated entry
        (HeatMap.java:391-400): from (8, 2) the tied (10, 2), two hexes off.
        The pre-merge loop set its bound to the first entry's direction
        (``pre_merge.old_hot_spot``: (2, 2)'s direction to (8, 2) is 2, and
        (10, 2) is not nearer than 2)."""
        from tests.sim_validation.pre_merge import old_hot_spot
        hm = FriendlyHeatMap()
        for k in [(2, 2), (10, 2)]:
            hm.activity.put(k, 100)
        assert hm.activity.keys() == [(2, 2), (10, 2)]
        assert [hm.rating(k) for k in hm.activity.keys()] == [100, 100]
        assert java_direction(2, 2, 8, 2) == 2
        assert hm.hot_spot((8, 2)) == (10, 2)
        assert old_hot_spot(hm, (8, 2)) == (2, 2)

    def test_battle_value_pristine(self):
        for name, t in UNIT_TEMPLATES.items():
            u = Unit(t, 1, 0)
            u.reset_state()
            assert current_bv(u) == t.bv, name

    def test_move_weight(self):
        assert move_weight(1067, 6, 0) == 467
        assert move_weight(432, 8, 0) == 1
        assert move_weight(875, 5, 5) == 375

    @staticmethod
    def _bv_after(name: str, crit: tuple | None, lose) -> tuple[int, Unit]:
        from megamek_gym.sim.firing import _apply_critical_choice
        u = Unit(UNIT_TEMPLATES[name], 1, 0)
        u.reset_state()
        if crit:
            _apply_critical_choice(u, *crit)
        lose(u)
        return current_bv(u), u

    def test_bv_blown_off_after_a_critical(self):
        """A mount a critical hit destroyed stays destroyed when its limb is
        blown off later (``Entity.applyDamage`` turns hit into destroyed,
        Entity.java:7394-7400; ``destroyLocation(loc, true)`` only sets it
        missing, :12519-12553), and BV skips ``isDestroyed()`` mounts
        (``processOffensiveEquipment`` BVCalculator.java:977, ``assembleAmmo``
        :1202); a missing mount no critical hit destroyed still counts."""
        from megamek_gym.sim.firing import _destroy_location

        def lose_lt(u):                 # left torso destroyed: the left arm is blown off
            u.armor[Location.LT] = [0, 0, 0]
            u.loc_destroyed[Location.LT] = True
            _destroy_location(u, Location.LT)

        def blow_off_ra(u):             # a critical roll of 12 on the right arm
            u.armor[Location.RA] = [0, 0, 0]
            u.loc_destroyed[Location.RA] = True
            u.blown_off_locs.add(Location.RA)
            _destroy_location(u, Location.RA)

        preta = "Preta C-PRT-O Invictus"
        blade = next(j for j, e in enumerate(UNIT_TEMPLATES[preta].equipment)
                     if e.name == "Retractable Blade")
        kept, u0 = self._bv_after(preta, None, lose_lt)
        hit, u1 = self._bv_after(preta, (Location.LA, "equipment", blade), lose_lt)
        assert Location.LA in u0.blown_off_locs and not u0.equipment_mount_destroyed[blade]
        assert u1.equipment_mount_destroyed[blade]
        # Java: the blade's 8.625 x speed factor 1.50 (run 9, jump 0:
        # round((1 + (9 - 5) / 10) ** 1.2, 2)) x small cockpit 0.95 = 12.29
        # leaves the offensive value; 884 - 871 = 13 after Java's rounding
        assert (kept, hit) == (884, 871)
        assert abs((kept - hit) - 8.625 * 1.50 * 0.95) < 1

        urban = "UrbanMech UM-R60"
        ac10 = next(i for i, w in enumerate(UNIT_TEMPLATES[urban].weapons) if w.name == "AC/10")
        kept, u0 = self._bv_after(urban, None, blow_off_ra)
        hit, u1 = self._bv_after(urban, (Location.RA, "weapon", ac10), blow_off_ra)
        assert not u0.weapon_mount_destroyed[ac10] and u1.weapon_mount_destroyed[ac10]
        # Java: with the AC/10 destroyed its ammo (15, in the right torso) has
        # no weapon to feed: 15 x speed factor 0.88 (run 3 + round(jump 2 / 2)
        # = 4: round((1 + (4 - 5) / 10) ** 1.2, 2)) = 13.2 leaves the
        # offensive value; missing (no critical) it still feeds it
        assert (kept, hit) == (360, 347)
        assert abs((kept - hit) - 15 * 0.88) < 1

        # destroyed by damage: every mount destroyed, the critical changes nothing
        def destroy_ra(u):
            u.armor[Location.RA] = [0, 0, 0]
            u.loc_destroyed[Location.RA] = True
            _destroy_location(u, Location.RA)
        a, ua = self._bv_after(urban, None, destroy_ra)
        b, _ = self._bv_after(urban, (Location.RA, "weapon", ac10), destroy_ra)
        assert a == b == 347 and ua.weapon_mount_destroyed[ac10]

    def test_mount_state_reaches_clone_and_snapshot(self):
        g = Game(rl_unit_name="Preta C-PRT-O Invictus",
                 opponent_unit_names="Preta C-PRT-O Invictus", rng=random.Random(1))
        g.reset(seed=3)
        u = g.opp_unit
        u.equipment_mount_destroyed[0] = True
        u.weapon_mount_destroyed[1] = True
        u.blown_off_locs.add(Location.LA)
        c = g.clone(5)
        assert c.opp_unit.equipment_mount_destroyed[0] and c.opp_unit.weapon_mount_destroyed[1]
        assert Location.LA in c.opp_unit.blown_off_locs
        c.opp_unit.equipment_mount_destroyed[0] = False
        assert u.equipment_mount_destroyed[0]
        snap = princess_view(u)
        assert snap["equipment_mount_destroyed"][0] and snap["weapons"][1]["mount_destroyed"]
        assert snap["blown_off"] == [int(Location.LA)]

    def test_treeify_reachable_only_on_wide_boards(self, megamek_dir):
        """``HashMap.treeifyBin`` treeifies a bucket at capacity >= 64 on its
        ninth key (not ported: ``JavaCoordsMap.treeified``). A heat map's keys
        are board hexes and it holds at most 100 entries (capacity <= 256):
        on a 16-column board no bucket of 64 or more holds nine hexes, on the
        32-column Grasslands one of 64 does."""
        import re
        from megamek_gym.sim.board import SUPPORTED_BOARDS
        most = {}
        for name in SUPPORTED_BOARDS:
            w, h = map(int, re.search(r"(\d+)x(\d+)", name).groups())
            for cap in (64, 128, 256):
                c = Counter(java_hash(x, y) & (cap - 1) for x in range(w) for y in range(h))
                most[(name.split()[-1], cap)] = max(c.values())
        assert {k: v for k, v in most.items() if v >= 9} == {("BattleMat", 64): 9}, most
        # Grasslands is the only 32-column board
        assert [n for n in SUPPORTED_BOARDS if "32x" in n] == [
            "Grasslands BattleMats/32x17 Grasslands C BattleMat"]

    def test_treeify_is_counted(self):
        m = JavaCoordsMap()
        m.cap = 64
        keys = [(x, y) for x in range(32) for y in range(17)
                if java_hash(x, y) & 63 == java_hash(1, 0) & 63]
        assert len(keys) == 9
        for k in keys[:8]:
            m.put(k, 1)
        assert m.treeified == 0
        m.put(keys[8], 1)
        assert m.treeified == 1 and m.cap == 64 and m.copy().treeified == 1
        # below 64 a ninth key resizes instead (treeifyBin)
        m = JavaCoordsMap()
        m.cap = 32
        same = [(x, y) for x in range(32) for y in range(17) if java_hash(x, y) & 31 == 0][:9]
        for k in same:
            m.put(k, 1)
        assert m.cap == 64 and m.treeified == 0

    def test_submerged_jets_leave_bv_and_weight_alone(self, megamek_dir):
        """Java's BV and heat-map weight read the unit's jump MP wherever it
        stands: ``BVCalculator.setJumpMP`` uses ``getJumpMP(BV_CALCULATION)``
        (BVCalculator.java:320-322) and ``HeatMap.getTeamWeightAdjustment``
        ``getAnyTypeMaxJumpMP`` -> ``getJumpMP(STANDARD)`` (HeatMap.java:604,
        Entity.java:3582-3595); both settings keep ``ignoreSubmergedJumpJets``
        true (MPCalculationSetting.java:55, 112-123, 138), so Mek.java:1100's
        submerged-jets rule is skipped. Only ``DEDUCT_SUBMERGED_JJ``
        (``getJumpMPWithTerrain``, Entity.java:3621-3623, movement legality)
        deducts them. Downtown's (7, 8) is the one depth-2 hex of the supported
        boards. Java's numbers there, Jenner 875 and UrbanMech 504, are the
        second herding review's figures carried over (no live Java
        observation reports a current BV); they equal the pristine BVs, which
        ``test_val_unit_state.py`` pins against Java's ``bv`` field."""
        import warnings
        from megamek_gym.config import MegaMekConfig
        from megamek_gym.sim.board import SUPPORTED_BOARDS
        from megamek_gym.sim.env import MegaMekSimEnv
        boards = {}
        for name in SUPPORTED_BOARDS:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                boards[name] = MegaMekSimEnv._load_board(MegaMekConfig(
                    board=name, backend="sim", megamek_dir=megamek_dir))
        deep = {n: [(x, y) for x in range(b.width) for y in range(b.height)
                    if b.water_depth(x, y) >= 2] for n, b in boards.items()}
        assert {n: v for n, v in deep.items() if v} == {"Map Set 6/16x17 City (Downtown)": [(7, 8)]}
        b = boards["Map Set 6/16x17 City (Downtown)"]
        assert not b.on_bridge_deck(7, 8) and b.water_depth(7, 7) == 1
        java = {"Jenner JR7-D": 875, "UrbanMech UM-R60": 504}
        for name, bv in java.items():
            u = Unit(UNIT_TEMPLATES[name], 1, 0)
            u.reset_state()
            assert u.jump_mp > 0, name
            for xy in ((7, 8), (7, 7), (2, 2)):
                u.x, u.y = xy
                assert current_bv(u) == bv, (name, xy)
        # her move weight from (7, 8) keeps her jump MP
        g = Game(rl_unit_name="Trebuchet TBT-5S", opponent_unit_names="Jenner JR7-D",
                 board=b, rng=random.Random(1))
        g.reset(seed=1)
        opp = g.opp_unit
        opp.x, opp.y = 7, 8
        g.princess_heatmap = FriendlyHeatMap()
        g.princess_round_bv = {0: 875}
        g._record_princess_move(0, opp, {"mp_used": 2, "is_jump": False, "dest_x": 7, "dest_y": 9})
        assert opp.jump_mp == 5
        assert g.princess_heatmap.activity.items() == [((7, 9), move_weight(875, opp.walk_mp, 5))]


class TestGameWiring:
    def _game(self, unit="Preta C-PRT-O Invictus"):
        g = Game(rl_unit_name=unit, opponent_unit_names=unit, rng=random.Random(1))
        g.reset(seed=3)
        return g

    def test_map_fills_ages_and_resets(self):
        g = self._game()
        assert g.princess_heatmap.activity.items() == []
        rng = random.Random(0)
        anchors = []
        while not (g.terminated or g.truncated) and g.round < 8:
            anchors.append(g.princess_anchor(g.opp_unit))
            g.step(rng.randrange(max(1, len(g._cached_rl_moves))))
        assert anchors[0] is None and any(a is not None for a in anchors)
        g.reset(seed=4)
        assert len(g.princess_heatmap.activity) == 0

    def test_clone_copies_the_map(self):
        g = self._game()
        g.step(0)
        g.step(0)
        c = g.clone(5)
        assert c.princess_heatmap is not g.princess_heatmap
        assert c.princess_heatmap.activity.items() == g.princess_heatmap.activity.items()
        c.princess_heatmap.record_move(0, False, (0, 0), 999)
        assert (0, 0) not in g.princess_heatmap.activity

    def test_scripted_opponent_rolls_no_morale(self, monkeypatch):
        """A scripted opponent (``opponent_move_source = "legal"``, Java's
        dual-bot games) has no Princess: no morale check, no heat map. The same
        game with Princess rolls her morale 2d6 from round 1 (a Locust against
        a Trebuchet: BV ratio 432 / 984 = 0.44, +2; target 2 - 1 + 2 = 3)."""
        import megamek_gym.sim.princess_morale as pm
        calls = []
        real = pm.d6

        def counted(n, rng):
            calls.append(n)
            return real(n, rng)
        monkeypatch.setattr(pm, "d6", counted)

        def play(scripted):
            calls.clear()
            g = Game(rl_unit_name="Trebuchet TBT-5S", opponent_unit_names="Locust LCT-1V",
                     rng=random.Random(2))
            if scripted:
                pick = random.Random(0)
                g._select_opponent_move = lambda o, moves, rl_has_moved=False: pick.randrange(len(moves))
                g.opponent_move_source = "legal"
            pol = random.Random(1)
            obs = g.reset(seed=2)
            while not (obs.get("terminated") or obs.get("truncated")) and g.round < 6:
                obs = g.step(pol.randrange(max(1, len(obs["legal_moves"]))))
            return g, len(calls)

        g, n = play(scripted=False)
        assert n >= 1 and g.princess_round_bv
        g, n = play(scripted=True)
        assert n == 0 and not g.princess_round_bv and not g.princess_broken
        assert len(g.princess_heatmap.activity) == 0 and g.princess_heatmap.last == {}

    def test_treeified_map_is_reported(self):
        g = self._game()
        g.princess_heatmap.activity.treeified = 2
        g.step(0)
        assert g.round_log[-1]["princess_heatmap_treeified"] == 2
        assert "princess_heatmap_treeified" not in self._game().round_log

    def test_anchor_reaches_the_score(self, monkeypatch):
        """``_princess_context`` passes the anchor as ``friends_coords``."""
        g = self._game()
        g.princess_heatmap.record_move(0, False, (3, 3), 500)
        ctx = g._princess_context(g.opp_unit, rl_has_moved=True)
        assert ctx["friends_coords"] == (3, 3)
