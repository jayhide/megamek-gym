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
# Java's with the anchor in 468 decisions, without it in 162 (none in which
# only no-anchor matches); the Preta's are exact since its damage estimate
# leaves the Snub-Nose PPC out (35 decisions; 434 / 159 before that fix); the 333 hold
# the other open terms of her score
CHOICE = {"exact": 436, "ranks: anchor False, none False": 333,
          "ranks: anchor True, none False": 306, "ranks: anchor True, none True": 162,
          "rank-exact UrbanMech": 174, "rank-exact Locust": 82, "rank-exact Hunchback": 76,
          "rank-exact Jenner": 55, "rank-exact Trebuchet": 46, "rank-exact Preta": 35,
          "sim path above Java's stored ranks": 20, "tie longer than the stored paths": 12,
          "not in the sim's list": 10}
SKIPS = {None: 2087, "jets": 49, "fell": 40, "rl jets": 36}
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
    """Her unit as stored, with the limbs Java's observation shows blown off
    (a weapon of a destroyed location that is not ``destroyed`` is
    *missing*: ``Entity.destroyLocation(loc, true)``)."""
    from tests.sim_validation.reconstruct import reconstruct_unit
    u = reconstruct_unit(d["opp"], d["unit"])
    u.heat = d["opp"]["heat"]
    u.blown_off_locs = _blown_off(u)
    # crew hits (Java's damage level reads them; the sim's units get
    # pilot_hits with pilot damage, princess_morale._crew_hits)
    u.pilot_hits = d["opp"].get("crit_state", {}).get("pilot_hits", 0)
    return u


def _rl_unit(d: dict) -> Unit:
    from tests.sim_validation.reconstruct import reconstruct_unit
    u = reconstruct_unit(d["rl"], d["unit"])
    u.blown_off_locs = _blown_off(u)
    u.pilot_hits = d["rl"].get("crit_state", {}).get("pilot_hits", 0)
    return u


def _blown_off(u: Unit) -> set:
    """The limbs Java's observation shows blown off: a destroyed location
    with a weapon that is not ``destroyed`` (its mounts are *missing*)."""
    out = set()
    for loc in Location:
        flags = [u.weapon_destroyed[i] for i, w in enumerate(u.template.weapons) if w.location == loc]
        if u.loc_destroyed[loc] and flags and not all(flags):
            out.add(loc)
    return out


def _bvs(u: Unit) -> set[int]:
    """``current_bv`` of the stored unit; for a Preta whose left arm has taken
    internal damage both readings of its blade (counted / not): the
    observation carries no state of the blade (a critical hit on it, or the
    arm blown off — the blade *missing* and still counted — or destroyed by
    damage), and the blade is all that differs."""
    out = {current_bv(u)}
    t = u.template
    if t.chassis == "Preta" and u.armor[Location.LA][2] < t.armor[Location.LA][2]:
        blade = next(j for j, e in enumerate(t.equipment) if e.name == "Retractable Blade")
        saved = (set(u.blown_off_locs), list(u.equipment_destroyed))
        for off, hit in ((True, False), (False, True)):
            u.blown_off_locs = saved[0] | {Location.LA} if off else saved[0] - {Location.LA}
            u.equipment_destroyed[blade] = hit
            out.add(current_bv(u))
        u.blown_off_locs, u.equipment_destroyed = saved
    return out


def _rally(d: dict) -> bool | None:
    """Was she broken before the round's morale check (Java's log)?"""
    mo = d.get("morale")
    return mo["units"][0]["rally"] if mo and mo["units"] else None


def _skip(d: dict) -> str | None:
    """Why the stored units are not her state at the round's movement start:
    ``fell`` (she moved first and the stored observation is after her move:
    Java's armor / internal at the morale check or at her move differ from it) or ``jets`` (a jump
    jet hit on her unit or the RL unit: the reconstructed unit has no such
    damage)."""
    mv = d.get("hm_move")
    u = _unit(d)
    armor = sum(max(a.get("armor", 0), 0) + max(a.get("rear_armor", 0) or 0, 0)
                for a in d["opp"]["armor"])
    internal = sum(max(a.get("internal", 0), 0) for a in d["opp"]["armor"])
    seen = [(b["armor"], b["internal"]) for b in d.get("hm_bv", [])]
    if mv and "armor" in mv and mv["round"] == d["round"]:
        seen.append((mv["armor"], mv["internal"]))
    if any(a != (armor, internal) for a in seen):
        return "fell"
    if d["opp"].get("mp_jump", u.jump_mp) != u.jump_mp:
        return "jets"
    e = _rl_unit(d)
    if d["rl"].get("mp_jump", e.jump_mp) != e.jump_mp:
        return "rl jets"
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


class TestAgainstJava:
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
        assert n == {"damaged": 1201, "pristine": 491, "broken": 308, "blade unobserved": 48,
                     "walk changed": 1}, n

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
            assert rng.used == (roll is not None), _ident(d)
            assert (0 in g.princess_broken) == bvl[0]["broken"], _ident(d)
            assert g.princess_round_bv.get(0, -1) == bvl[0]["bv"], _ident(d)
            n["rolled" if roll is not None else "no roll"] += 1
            n["broken"] += bvl[0]["broken"]
        assert n == {"no roll": 1448, "rolled": 515, "broken": 361, "blade unobserved": 98}, n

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
        assert n == {"decisions": 1530, "games": 157, "skip": 34, "gap": 25}, n


    def test_choice_with_the_anchor(self):
        """Her score with the herding term, moved-enemy decisions on Woodland
        (standing, ``Engaged``, her stored first ranked paths all among the
        sim's validated candidates): where the sim's rank of every stored path
        is Java's (the anchor from the logged map: ``test_ratings_and_anchor``),
        Java's pick is first under the sim's whole order (rank, hexes moved,
        expected damage) up to the tie-break stand-in; without the anchor the
        same decisions' ranks are not Java's."""
        import tests.test_princess_candidates as tc
        from megamek_gym.sim import princess
        import princess_path_states as ps
        n = Counter()
        for d in _fixture()["decisions"]:
            if (_SHORT[d["board"]] != "Woodland" or not (d["rl_moved"] or d["rl_immobile"])
                    or d["java"]["behavior"] != "Engaged" or d["opp"]["mp_used"] > 0
                    or d["opp"]["prone"] or d["stale"] or not d.get("hm") or _skip(d)):
                continue
            opp, rl, cands, ranked = tc._sim_lists(d)
            if tc._mp(opp) != tc._java_mp(d):
                continue
            obs = opp.to_obs_dict()
            packed = [ps.sim_path_key(m, opp, obs) for m in ranked]
            if not all(t[0] in packed for t in d["top"]):
                n["not in the sim's list"] += 1
                continue
            g = tc._game(d["unit"], d["board"])
            anchor = _map(d["hm"]).hot_spot((opp.x, opp.y))
            res = {}
            for arm, fc in (("anchor", anchor), ("none", None)):
                keys = princess._order_keys(ranked, obs, rl.to_obs_dict(), g.board, g.board_hexes,
                                            g.los_table, True, fc, set(), None)
                rank = dict(zip(packed, (k[0] for k in keys)))
                res[arm] = (keys, all(abs(rank[v] - jr) < 1e-6 for v, jr, _ in d["top"]))
            keys, exact = res["anchor"]
            n["ranks: anchor %s, none %s" % (exact, res["none"][1])] += 1
            if not exact:
                continue
            n["rank-exact " + d["unit"].split()[0]] += 1
            floor = d["top"][-1][1]
            stored = {t[0] for t in d["top"]}
            if any(k[0] > floor + 1e-9 and v not in stored for v, k in zip(packed, keys)):
                # a sim path above Java's last stored rank that she did not
                # rank: the ranked sets differ (not checkable on this fixture)
                n["sim path above Java's stored ranks"] += 1
                continue
            if len(d["top"]) == ps.TOP_RANKED and abs(floor - d["top"][0][1]) < 1e-9:
                n["tie longer than the stored paths"] += 1
                continue
            pick = keys[packed.index(d["java"]["best"])]
            assert pick == max(keys), _ident(d)
            n["exact"] += 1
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
        assert java_double_sum(vals) == 1.0 != sum(vals)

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

    def test_hot_spot_bound_is_a_direction(self):
        """Java's loop sets its bound to ``direction``, not distance: a later
        top-rated position replaces the first only if nearer than that
        direction number."""
        hm = FriendlyHeatMap()
        for k in [(2, 2), (10, 2)]:
            hm.activity.put(k, 100)
        assert [hm.rating(k) for k in hm.activity.keys()] == [100, 100]
        first = hm.activity.keys()[0]
        assert hm.hot_spot((6, 2)) == first or java_direction(*first, 6, 2) > 4

    def test_battle_value_pristine(self):
        for name, t in UNIT_TEMPLATES.items():
            u = Unit(t, 1, 0)
            u.reset_state()
            assert current_bv(u) == t.bv, name

    def test_move_weight(self):
        assert move_weight(1067, 6, 0) == 467
        assert move_weight(432, 8, 0) == 1
        assert move_weight(875, 5, 5) == 375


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

    def test_anchor_reaches_the_score(self, monkeypatch):
        """``_princess_context`` passes the anchor as ``friends_coords``."""
        g = self._game()
        g.princess_heatmap.record_move(0, False, (3, 3), 500)
        ctx = g._princess_context(g.opp_unit, rl_has_moved=True)
        assert ctx["friends_coords"] == (3, 3)
