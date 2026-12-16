"""Princess's long-range paths and the ``MoveToContact`` switch
(``sim/princess_longrange.py``) against the real Princess.

The fixture (``tests/data/princess_longrange_states.json.gz``, written by
``tools/validation/princess_path_states.py --compact --no-heatmap`` from
Java games played with the long-range dump of megamek branch ``rl-mtc-dump``)
holds, per real-Princess move decision: the units, her unit-path list and the
set she ranked, the herding anchor and her armor total as Java logged them at
the decision, and the ``lr`` record — the last long-range path search of
the round (destinations in Java's set order, the closest one, the ground and
the jump path with their costs, the board's building damage), every
``rankPaths`` pass, and the list ``getMovePathsAndSetNecessaryTargets``
built (per long-range path: the clipped path, its decorations, the similar
unit paths).

``TestAgainstJava`` pins every stage on it, both ways (the sim has nothing
Java lacks and the reverse): exact on the boards without buildings; on
BattleForce 2 and City (Downtown) the exceptions are counted by cause. Every
filter that leaves decisions out has its count and reason in ``SKIPS``.
``TestRules`` needs no fixture.
"""
from __future__ import annotations

import random
import sys
import warnings
from collections import Counter
from functools import lru_cache
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "validation"))

import princess_path_states as ps  # noqa: E402

from megamek_gym.sim.princess_physical import princess_view
from megamek_gym.sim import princess  # noqa: E402
from megamek_gym.sim import princess_longrange as lr  # noqa: E402
from megamek_gym.sim import princess_paths as pp  # noqa: E402
from megamek_gym.sim.game import Game  # noqa: E402
from megamek_gym.sim.los import LosTable  # noqa: E402
from tests.test_princess_herding import _match_jets  # noqa: E402

FIXTURE = Path(__file__).parent / "data" / "princess_longrange_states.json.gz"
WOODLAND = "Map Set 6/16x17 Woodland"
DESERT = "Map Set 3/16x17 Desert Mountain 2"
BATTLEFORCE = "Map Set 6/16x17 BattleForce 2"
DOWNTOWN = "Map Set 6/16x17 City (Downtown)"
SHORT = {WOODLAND: "Woodland", DESERT: "Desert", BATTLEFORCE: "BattleForce", DOWNTOWN: "Downtown"}
OPEN = ("Woodland", "Desert")

# Why a stored decision is not compared (checked in this order), with the
# number of the fixture's 1,199 decisions each reason takes:
SKIPS = {
    # her unit had spent MP: Java's second movement turn of a round after a
    # failed get-up, which the sim plays inside the first (docs/sim-status.md
    # "Observation timing vs initiative")
    "partial": 18,
    # no long-range search of this round was logged before the decision
    # though her unit has walk MP: her lists are an earlier state's (the path
    # enumerator runs on its own thread; docs/sim-status.md "Princess's
    # candidate paths", item 4)
    "enumerator thread": 11,
    # her unit is not at the elevation a unit has in that hex in the sim:
    # inside a building or its basement (it fell or skidded in; City
    # (Downtown))
    "her elevation": 10,
}
# Compared, and counted apart (``rec["note"]``):
NOTES = {
    # no search logged because there is none: ``updateLongRangePaths`` returns
    # at once for a unit without walk MP (PathEnumerator.java:385)
    "no walk MP": 1,
    # the RL unit is inside a building or its basement (City (Downtown), 166)
    # or under the bridge (BattleForce 2, 4); her own state is the sim's
    "rl elevation": 170,
    # a jump jet hit the observation does not carry: the sim's unit is given
    # Java's jump MP (``test_princess_herding._match_jets``)
    "jets": 8,
}


@lru_cache(maxsize=1)
def _fixture():
    return ps.load_fixture(FIXTURE)


@lru_cache(maxsize=None)
def _board(name: str):
    from megamek_gym.config import MegaMekConfig
    from megamek_gym.sim.env import MegaMekSimEnv
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return MegaMekSimEnv._load_board(MegaMekConfig(board=name, backend="sim",
                                                       megamek_dir="../megamek"))


def _board_for(d: dict):
    """The sim board as Java's Princess saw it: the board file's, with the
    current CF of damaged buildings / bridges and the collapsed ones turned
    to rubble (the dump's ``cf`` / ``rubble``)."""
    b0 = _board(d["board"])
    c = d["lr"]["calc"]
    if c is None:
        return b0
    fallen = [h for h in c["rubble"] if b0._bldg_cf[h[0]][h[1]] > 0 or b0._bridge_cf[h[0]][h[1]] > 0]
    if not c["cf"] and not fallen:
        return b0
    b = b0.snapshot()
    for x, y, cf in c["cf"]:
        if b._bldg_cf[x][y] > 0:
            b._bldg_cf[x][y] = cf
        elif b._bridge_cf[x][y] > 0:
            b._bridge_cf[x][y] = cf
    for x, y in fallen:
        if b._bldg_cf[x][y] > 0:
            b.collapse_building(x, y)
        else:
            b.collapse_bridge(x, y)
    return b


def _units(d: dict):
    from tests.sim_validation.reconstruct import _JAVA_MOVED_TO_PYTHON, reconstruct_unit
    opp = reconstruct_unit(d["opp"], d["unit"])
    rl = reconstruct_unit(d["rl"], d["unit"])
    from megamek_gym.sim.unit import Location
    for u, obs in ((opp, d["opp"]), (rl, d["rl"])):
        # the weapons of a destroyed location (internal structure -3,
        # IArmorState.ARMOR_DESTROYED; not a doomed one, -2): destroyed in the
        # sim's own state (firing._destroy_location), "missing" and not
        # destroyed in Java's observation (Mounted.isCrippled counts both)
        gone = {Location[a["location"]] for a in obs["armor"] if a["internal"] == -3}
        for i, w in enumerate(u.template.weapons):
            if w.location in gone:
                u.weapon_destroyed[i] = True
                if not u.weapon_mount_destroyed[i]:
                    # Java's record: not isDestroyed in a destroyed location,
                    # so missing -- the limb was blown off (the sim's record
                    # reads it through ``blown_off``, reward.weapon_unusable)
                    u.blown_off_locs.add(w.location)
    # the RL unit's weapons as she saw them, where the record has Java's
    # readiness (the observation predates its move; T-206)
    ps.impose_readiness(rl, d["rl"])
    # a jump jet hit is not in the observation: Java's jump MP, for both
    # units (the RL unit's from its observation's ``mp_jump``, Java's
    # ``getJumpMP()``: its potential locations and area read it)
    opp._jets_matched = opp.jump_mp != d["java"]["jmp"]
    _match_jets(opp, {"mp_jump": d["java"]["jmp"]})
    _match_jets(rl, d["rl"])
    rl.mp_used = d["rl"]["mp_used"]
    rl.moved_hexes = d["rl"]["delta_distance"]
    rl.movement_type = _JAVA_MOVED_TO_PYTHON.get(d["rl"]["moved"], "none")
    return opp, rl


def _ident(d: dict) -> tuple:
    return (SHORT[d["board"]], d["unit"].split()[0], d["seed"], d["round"], d["k"])


def _skip(d: dict, b, opp, rl) -> str | None:
    c = d["lr"]["calc"]
    if d["opp"]["mp_used"] > 0:
        return "partial"
    if c is None:
        return None if opp.walk_mp == 0 else "enumerator thread"
    # the search before her decision ran with the tracker cleared (asserted,
    # not a filter; the one search that did not is a "partial" decision)
    assert c["behavior"] == "Engaged"
    assert (opp.walk_mp, opp.run_mp, opp.jump_mp) == (d["java"]["wmp"], d["java"]["rmp"], d["java"]["jmp"])
    if d["opp"]["elevation"] != lr.unit_elevation(b, opp.x, opp.y):
        return "her elevation"
    # the search's start state is the observation's (asserted, not a filter)
    assert (opp.x, opp.y, opp.facing, opp.prone) == (c["x"], c["y"], c["facing"], c["prone"])
    return None


def _note(d: dict, b, opp, rl) -> str | None:
    """A compared decision's class of ``NOTES``, if any."""
    if d["lr"]["calc"] is None:
        return "no walk MP"
    if d["rl"]["elevation"] != lr.unit_elevation(b, rl.x, rl.y):
        return "rl elevation"
    if opp._jets_matched:
        return "jets"
    return None


def _enemy_hex(dests: list) -> tuple | None:
    """The enemy hex of a destination set: the one next to all the others."""
    hs = [tuple(h) for h in dests]
    mid = [h for h in hs if all(o == h or o in [lr.translated(h[0], h[1], k) for k in range(6)]
                                for o in hs)]
    return mid[0] if len(mid) == 1 else None


def _jkey(p: list) -> tuple:
    return (p[0], p[1], p[2], p[3], p[4], p[8])


def _skey(m: dict) -> tuple:
    return (m["dest_x"], m["dest_y"], m["facing"], m["mp_used"], m["hexes_moved"],
            0 if m.get("illegal") else 1)


def _skey_typed(m: dict, opp, opp_obs) -> tuple:
    """``_skey`` with Java's movement type of the path (``MOVE_SPRINT`` for a
    sprint; an illegal path's is not compared: OTHER)."""
    if m.get("illegal"):
        return _skey(m) + ("OTHER",)
    from megamek_gym.sim.princess_physical import path_movement_type
    return _skey(m) + ("MOVE_" + path_movement_type(m, opp.walk_mp, opp_obs).upper(),)


def _unpacked_typed(v: int) -> tuple:
    u = ps.unpack_path(v)
    return (u["x"], u["y"], u["facing"], u["mp"], u["hexes"], int(u["legal"]),
            u["type"] if u["legal"] else "OTHER")


def _unpacked(v: int) -> tuple:
    u = ps.unpack_path(v)
    return (u["x"], u["y"], u["facing"], u["mp"], u["hexes"], int(u["legal"]))


@lru_cache(maxsize=None)
def _cell(board: str, unit: str) -> list[dict]:
    """Every decision of a board x unit cell with what the sim makes of it."""
    _meta, decs = _fixture()
    out = []
    for d in decs:
        if SHORT[d["board"]] != board or d["unit"].split()[0] != unit:
            continue
        b = _board_for(d)
        opp, rl = _units(d)
        rec = {"d": d, "id": _ident(d), "b": b, "opp": opp, "rl": rl,
               "skip": _skip(d, b, opp, rl)}
        rec["note"] = None if rec["skip"] else _note(d, b, opp, rl)
        out.append(rec)
    return out


def _cells() -> list[tuple[str, str]]:
    _meta, decs = _fixture()
    return sorted({(SHORT[d["board"]], d["unit"].split()[0]) for d in decs})


CELLS = [("BattleForce", "Jenner"), ("BattleForce", "Preta"), ("BattleForce", "Trebuchet"),
         ("Desert", "Jenner"), ("Desert", "Locust"), ("Desert", "Trebuchet"),
         ("Desert", "UrbanMech"),
         ("Downtown", "Hunchback"), ("Downtown", "Jenner"), ("Downtown", "Locust"),
         ("Downtown", "Preta"), ("Downtown", "Trebuchet"), ("Downtown", "UrbanMech"),
         ("Woodland", "Hunchback"), ("Woodland", "Jenner"), ("Woodland", "Locust"),
         ("Woodland", "Preta"), ("Woodland", "Trebuchet"), ("Woodland", "UrbanMech")]


def _sprint(rec: dict) -> bool:
    """Was the decision's game played with the TacOps sprinting option on
    (the sprint fixture of tests/test_princess_sprint.py; never in this
    file's fixture)."""
    return bool(rec["d"].get("sprint"))


def _search_inputs(rec: dict):
    d, opp = rec["d"], rec["opp"]
    c = d["lr"]["calc"]
    dests = [tuple(h) for h in c["dests"]]
    enemy = _enemy_hex(dests)
    dmg = princess._sum_weapon_damage(princess_view(opp), 1)
    return c, dests, enemy, dmg


def _compare_search(rec: dict) -> dict:
    """The stages of ``updateLongRangePaths`` for one decision."""
    b, opp, rl = rec["b"], rec["opp"], rec["rl"]
    c, dests, enemy, dmg = _search_inputs(rec)
    out = {"empty": not dests}
    if not dests:
        # no destination: the only enemy is crippled (PathEnumerator.java:418-420)
        out["crippled"] = rl.is_crippled()
        out["no_paths"] = c["ground"] is None and c["jump"] is None
        return out
    out["dests"] = lr.destinations([enemy]) == dests
    out["closest"] = lr.closest_coords(dests, opp, b, dmg) == (tuple(c["closest"]) if c["closest"] else None)
    for kind, jump in (("ground", False), ("jump", True)):
        j = c[kind]
        got = lr.find_path(opp, b, dests, enemy, dmg, jump=jump, sprint=_sprint(rec))
        if j is None or got is None:
            out[kind] = (j is None) and (got is None)
            continue
        steps = j["path"][9].replace("<CLIMB_MODE_ON>", "")
        steps = steps[1:] if jump else steps
        out[kind] = ((got.steps, got.mp, got.hexes, got.leveling_cost, got.additional_cost,
                      got.elevation, [list(h) for h in got.to_level], list(got.destination))
                     == (steps, j["path"][3], j["path"][4], j["leveling"], j["additional"],
                         j["elevation"], j["to_level"], j["dest"]))
    return out


def _long_paths(rec: dict) -> list:
    c, dests, enemy, dmg = _search_inputs(rec)
    if not dests:
        return []
    return [p for p in (lr.find_path(rec["opp"], rec["b"], dests, enemy, dmg, jump=j,
                                     sprint=_sprint(rec))
                        for j in (False, True)) if p is not None]


def _compare_list(rec: dict) -> dict:
    """``getMovePathsAndSetNecessaryTargets`` for one decision whose Java
    result is the long-range list: the sorted order, per long-range path the
    clipped path, the decorations (a multiset of end state, MP, hexes moved
    and legality) and the similar unit paths (Java's own unit list as the
    input)."""
    d, b, opp, rl = rec["d"], rec["b"], rec["opp"], rec["rl"]
    li = d["lr"]["list"]
    c, dests, enemy, _dmg = _search_inputs(rec)
    longs = _long_paths(rec)
    junit = [{"dest_x": u["x"], "dest_y": u["y"], "facing": u["facing"], "mp_used": u["mp"],
              "hexes_moved": u["hexes"], **({} if u["legal"] else {"illegal": True})}
             for u in (ps.unpack_path(v) for v in d["paths"])]
    res = lr.long_range_list(opp, b, longs, junit, (rl.x, rl.y), None, enemy,
                             sprint=_sprint(rec))
    out = {"order": [g.jumping for g in lr.sort_long_paths(longs)]
           == [bool(s["path"][6]) for s in li["sorted"]],
           "pruned": True, "deco": True, "similar": True}
    if not out["order"] or len(res.groups) != len(li["groups"]):
        out.update(pruned=False, deco=False, similar=False)
        return out
    for (_lp, pruned, deco, similar), jg in zip(res.groups, li["groups"]):
        jp = jg["pruned"]
        steps = jp[9].replace("<CLIMB_MODE_ON>", "").lstrip("J")
        if (steps, _jkey(jp), bool(jp[6])) != (pruned["steps"], _skey(pruned), bool(pruned.get("is_jump"))):
            out["pruned"] = False
        if Counter(_unpacked(v) for v in jg["deco"]) != Counter(_skey(m) for m in deco):
            out["deco"] = False
        if Counter(_unpacked(v) for v in jg["similar"]) != Counter(_skey(m) for m in similar):
            out["similar"] = False
    return out


def _deco_diff_terrain(rec: dict) -> tuple:
    """The terrain of the end hexes of the decorations only one side holds
    (``bridge`` / ``building`` / ``water`` / ``open``), sorted."""
    d, b, opp, rl = rec["d"], rec["b"], rec["opp"], rec["rl"]
    _c, _dests, enemy, _dmg = _search_inputs(rec)
    res = lr.long_range_list(opp, b, _long_paths(rec), [], (rl.x, rl.y), None, enemy,
                             sprint=_sprint(rec))
    kinds = set()
    for (_lp, _pruned, deco, _similar), jg in zip(res.groups, d["lr"]["list"]["groups"]):
        j, s = Counter(_unpacked(v) for v in jg["deco"]), Counter(_skey(m) for m in deco)
        for x, y, *_rest in list((j - s).keys()) + list((s - j).keys()):
            kinds.add("bridge" if b._bridge_cf[x][y] > 0 else "building" if b._bldg_cf[x][y] > 0
                      else "water" if b._depth[x][y] > 0 else "open")
    return tuple(sorted(kinds))


_LOS: dict = {}


def _los(d: dict, board) -> LosTable:
    """Line of sight on the decision's board; it changes with the collapsed
    hexes only (not with a damaged building's CF)."""
    c = d["lr"]["calc"]
    b0 = _board(d["board"])
    fallen = frozenset((x, y) for x, y in (c["rubble"] if c else ())
                       if b0._bldg_cf[x][y] > 0 or b0._bridge_cf[x][y] > 0)
    key = (d["board"], fallen)
    if key not in _LOS:
        _LOS[key] = LosTable(board)
    return _LOS[key]


def _decide(rec: dict, anchor: bool = False):
    """``Game._opponent_moves`` on a stored decision: (the sim's ``Choice``,
    do the sim's unit paths equal Java's legal ones)."""
    d, b, opp, rl = rec["d"], rec["b"], rec["opp"], rec["rl"]
    rl_xy = (rl.x, rl.y)
    was = tuple(d["rl_was"]) if d["rl_moved"] else None
    paths = pp.RoundPaths(opp, b, was if was is not None else rl_xy, sprint=_sprint(rec))
    cands = paths.after_enemy_move(rl_xy)
    opp_obs, rl_obs = princess_view(opp), princess_view(rl)
    legal = {v for v in d["paths"] if v >> 28 & 1 and (v & 31, v >> 5 & 31) != rl_xy}
    same_units = {ps.sim_path_key(m, opp, opp_obs) for m in cands} == legal
    as_moved = d["rl_moved"] or d["rl_immobile"]
    ends, reach = None, set()
    if not as_moved:
        ends = {(m["dest_x"], m["dest_y"], m["facing"])
                for m in pp.candidate_paths(rl, b, [opp], sprint=_sprint(rec))}
        reach = {(x, y) for x, y, _f in ends}
    los = _los(d, b)
    hexes = b.to_obs_hexes()
    dmg = princess._sum_weapon_damage(opp_obs, 1)

    # anchor: the herding anchor Java logged (else none: the term is the same
    # for every path of an end hex and does not decide the list she ranks)
    fc = tuple(d["anchor"]) if anchor and d.get("anchor") else None

    def keys_fn(moves):
        return princess._order_keys(moves, opp_obs, rl_obs, b, hexes, los, as_moved, fc,
                                    reach, ends)

    choice = lr.ranked_list(opp, b, cands, rl_xy,
                            lambda: paths.long_paths(rl_xy, dmg, rl.is_crippled()),
                            keys_fn, dmg, calc_enemy_xy=paths.calc_hex(rl_xy),
                            others={rl_xy: rl.template.tonnage}, sprint=_sprint(rec))
    return choice, same_units, opp_obs


def _java_ranked(d: dict, rl) -> set[int]:
    ranked = [d["paths"][i] for i in d["valid"]] + list(d["other"])
    return {v for v in ranked if (v & 31, v >> 5 & 31) != (rl.x, rl.y)}


def _compare_decision(rec: dict) -> str:
    """One decision end to end: ``ok``, or what differs."""
    d = rec["d"]
    choice, same_units, opp_obs = _decide(rec)
    if not same_units:
        return "unit paths"
    java_list = d["lr"]["list"]
    if choice.behavior != d["java"]["behavior"]:
        return "behavior"
    if {ps.sim_path_key(m, rec["opp"], opp_obs) for m in choice.paths} == _java_ranked(d, rec["rl"]):
        return "ok"
    if java_list is not None and java_list["result"] == "unitpaths":
        return "set: leveling target in sight"
    if choice.long_range is not None and choice.long_range.result == "long":
        return "set: long-range list"
    return "set: unit paths ranked"


def _long_range_cases() -> tuple[dict, dict, list]:
    """``test_ranks_and_pick_of_the_long_range_list``'s comparison: the
    counts, the decisions not exact with their cause, and the compared ones
    whose stored ranks are not the sim's (``"ranks"``) or whose Java pick is
    not first (``"pick"``)."""
    n, known, bad = Counter(), {}, []
    for board, unit in CELLS:
        for rec in _cell(board, unit):
            if rec["skip"]:
                continue
            d, opp = rec["d"], rec["opp"]
            choice, same, obs = _decide(rec, anchor=True)
            if (not same or choice.behavior != d["java"]["behavior"]
                    or choice.long_range is None or choice.long_range.result != "long"):
                continue
            n["decisions"] += 1
            sim: dict = {}
            for m, k in zip(choice.paths, choice.keys):
                sim.setdefault(ps.sim_path_key(m, opp, obs), Counter())[(k[0], k[2])] += 1
            java: dict = {}
            for v, rank, dmg in d["top"]:
                java.setdefault(v, Counter())[(rank, dmg)] += 1
            if not all(v in sim for v in java):
                # the ranked sets differ (test_behaviour_and_ranked_set)
                n["a stored path is not in the sim's list"] += 1
                if any(cnt - sim[v] for v, cnt in java.items() if v in sim):
                    known[rec["id"]] = "ranks"
                continue
            if d["armor_logged"] != sum(max(0, a["armor"]) + max(0, a.get("rear_armor", 0))
                                        for a in d["opp"]["armor"]):
                known[rec["id"]] = "stored units later than the decision"
                continue
            if any(cnt - sim[v] for v, cnt in java.items()):
                bad.append((rec["id"], "ranks"))
                continue
            n["exact"] += 1
            n["stored paths"] += len(d["top"])
            best = max(choice.keys)
            first = {ps.sim_path_key(m, opp, obs)
                     for m, k in zip(choice.paths, choice.keys) if k == best}
            if d["java"]["best"] not in first:
                bad.append((rec["id"], "pick"))
            n["no valid unit path"] += choice.no_valid
    return dict(n), known, bad


@pytest.fixture
def _pre_merge_closing(monkeypatch):
    """Pre-merge Java records (T-208): Princess ranked them without the
    closing incentive and its square-up facing (T-214) and the unmoved-enemy
    discounts (T-332;
    ``tests/sim_validation/pre_merge.py``, T-350) until re-collected; the
    merged rule's difference: ``test_the_merged_closing_rule_differs``."""
    from tests.sim_validation.pre_merge import pre_merge_rules
    pre_merge_rules(monkeypatch, cover=False, jump_water=False, unmoved=True)
    from tests.sim_validation.pre_merge import pre_merge_longrange
    pre_merge_longrange(monkeypatch)  # the pre-merge long-range search (2026-12-16-port-longrange-destinations)


@pytest.mark.usefixtures("_pre_merge_closing")
class TestAgainstJava:
    def test_the_merged_closing_rule_differs(self, monkeypatch):
        """Under the merged Java's closing incentive and square-up (T-214)
        the pre-merge records no longer replay as pinned: the ``closing``
        switch is load-bearing."""
        from tests.sim_validation.pre_merge import merged_closing
        merged_closing(monkeypatch)
        n, _known, bad = _long_range_cases()
        assert (n["exact"], Counter(why for _id, why in bad)) == LONG_RANGE_MERGED["closing"]

    def test_the_merged_unmoved_rule_differs(self, monkeypatch):
        """Under the merged Java's unmoved-enemy discounts (T-332)
        the pre-merge records no longer replay as pinned: the ``unmoved``
        switch is load-bearing."""
        from tests.sim_validation.pre_merge import merged_unmoved
        merged_unmoved(monkeypatch)
        n, _known, bad = _long_range_cases()
        assert (n["exact"], Counter(why for _id, why in bad)) == LONG_RANGE_MERGED["unmoved"]

    def test_the_merged_physical_rule_differs(self, monkeypatch):
        """Under the merged Java's physical path terms (T-213: best of kick /
        punches / club, the priced threat, no gate) the pre-merge records no
        longer replay as pinned: the ``physical`` switch is load-bearing."""
        from tests.sim_validation.pre_merge import merged_physical
        merged_physical(monkeypatch)
        n, _known, bad = _long_range_cases()
        assert (n["exact"], Counter(why for _id, why in bad)) == LONG_RANGE_MERGED["physical"]

    def test_the_merged_longrange_rule_differs(self, monkeypatch):
        """Under the merged Java's long-range search (built at first
        use, MoveToContact to her hot spots or the far edge; wading
        cost on every step) the pre-merge records no longer replay as pinned:
        the ``longrange`` switch is load-bearing."""
        from tests.sim_validation.pre_merge import merged_longrange
        merged_longrange(monkeypatch)
        n, _known, bad = _long_range_cases()
        assert (n["exact"], Counter(why for _id, why in bad)) == LONG_RANGE_MERGED["longrange"]

    def test_fixture_and_skips(self):
        """The fixture's shape, and every decision left out of the
        comparisons, by reason."""
        meta, decs = _fixture()
        assert meta["megamek_git"] == "4496dba65f" and len(decs) == 1199
        assert sorted(_cells()) == CELLS
        skips, notes = Counter(), Counter()
        for board, unit in CELLS:
            skips.update(r["skip"] for r in _cell(board, unit) if r["skip"])
            notes.update(r["note"] for r in _cell(board, unit) if r["note"])
        assert dict(skips) == SKIPS and dict(notes) == NOTES
        assert len(decs) - sum(SKIPS.values()) == 1160          # compared
        # her behaviour at the search that precedes her decision: the tracker
        # is cleared when the movement phase begins (Princess.java:3129), so
        # it is Engaged again whatever she did last round. The exceptions
        # (the enumerator thread's race with that clearing) are in SKIPS.
        beh = Counter(d["lr"]["calc"]["behavior"] for d in decs if d["lr"]["calc"])
        assert beh == Counter({"Engaged": 1182, "NoPathToDestination": 1})

    @pytest.mark.parametrize("board,unit", CELLS)
    def test_long_range_search(self, board, unit):
        """``PathEnumerator.updateLongRangePaths``: the destination set in
        Java's order, the closest destination, and both
        ``DestructionAwareDestinationPathfinder`` paths — every step, MP,
        hexes, leveling and additional cost, final elevation, the hexes to
        level, the destination steered to — exact on every compared decision
        of every board; no destination exactly when the RL unit is crippled. The
        one decision of a unit without walk MP has no search on either side."""
        n = Counter()
        for rec in _cell(board, unit):
            if rec["skip"]:
                continue
            if rec["note"] == "no walk MP":
                # no search for a unit without walk MP (PathEnumerator.java:385):
                # Java logged none and had no long-range path to give
                rl = rec["rl"]
                paths = pp.RoundPaths(rec["opp"], rec["b"], (rl.x, rl.y))
                assert paths.long_paths((rl.x, rl.y), 3.0, rl.is_crippled()) == []
                assert rec["d"]["lr"]["list"]["result"] == "nopath"
                n["no walk MP"] += 1
                continue
            got = _compare_search(rec)
            if got.pop("empty"):
                assert got == {"crippled": True, "no_paths": True}, rec["id"]
                n["crippled"] += 1
                continue
            assert all(got.values()), (rec["id"], got)
            assert not rec["rl"].is_crippled(), rec["id"]
            n["searched"] += 1
            n["jump path"] += rec["d"]["lr"]["calc"]["jump"] is not None
        assert (n["searched"], n["crippled"], n["jump path"]) == SEARCHED[(board, unit)]
        assert n["no walk MP"] == ((board, unit) == ("Downtown", "UrbanMech"))

    @pytest.mark.parametrize("board,unit", CELLS)
    def test_long_range_list(self, board, unit):
        """``Princess.getMovePathsAndSetNecessaryTargets`` where Java returned
        the long-range list: sorted order, clipped paths and similar unit
        paths exact on every board; the decorations exact on the boards
        without buildings or water, and on the others in all but the counted
        decisions (``LIST[cell]`` = lists compared, lists with a decoration
        multiset that differs; ``DECO_TERRAIN``: per such list the terrain of
        the end hexes only one side holds). Three causes, by board:

        * BattleForce 2 Jenner (11 lists): the bridge hex (2,6) — paths the
          sim holds as legal are illegal in Java's list (the bridge gap of
          her unit-path search, docs/sim-status.md); in seed 4 round 8 also
          one path each on an open and a water hex beyond it. Verified by
          the end hexes.
        * BattleForce 2 Preta (2 lists, seed 2 rounds 7 and 16): depth-1
          water hexes, the paths illegal on both sides (they differ in MP /
          hexes moved / number). Neither bridge nor building; cause
          unverified.
        * City (Downtown) (10 lists): building hexes — Java's decoration
          search steps into and across buildings where the sim's does not
          (``MoveStep.isMovementPossible`` reads a building hex as its ground
          level for a unit that began the move on the ground,
          MoveStep.java:3172-3178; the same gap as her unit paths'). Verified
          on Downtown Preta seed 13 round 10 of the full collection by
          reading the paths, unverified for the others."""
        n = Counter()
        differs = {}
        for rec in _cell(board, unit):
            li = rec["d"]["lr"]["list"]
            if rec["skip"] or li is None or li["result"] != "long":
                continue
            got = _compare_list(rec)
            assert got["order"] and got["pruned"] and got["similar"], (rec["id"], got)
            n["lists"] += 1
            n["deco differs"] += not got["deco"]
            if not got["deco"]:
                differs[rec["id"][2:4]] = _deco_diff_terrain(rec)
        assert (n["lists"], n["deco differs"]) == LIST[(board, unit)]
        assert differs == DECO_TERRAIN.get((board, unit), {})
        if board in OPEN:
            assert n["deco differs"] == 0

    @pytest.mark.parametrize("board,unit", CELLS)
    def test_behaviour_and_ranked_set(self, board, unit):
        """``PathRanker.rankPaths`` end to end, as ``Game._opponent_moves``
        runs it: on every compared decision whose unit paths are Java's (the
        candidate-path fixture's subject, ``test_princess_candidates.py``),
        her behaviour after the decision (``Engaged`` / ``MoveToContact`` /
        ``NoPathToDestination``) and the set of paths she ranked, both ways.
        ``DECISIONS[cell]``: the outcome counts. On the open boards
        everything is ``ok`` but the decisions listed in ``KNOWN``."""
        got = Counter()
        bad = []
        for rec in _cell(board, unit):
            if rec["skip"]:
                continue
            res = _compare_decision(rec)
            got[res] += 1
            if res not in ("ok", "unit paths"):
                bad.append((rec["id"], res))
        assert dict(got) == DECISIONS[(board, unit)], (got, bad)
        if board in OPEN:
            assert sorted(bad) == sorted((k, v[0]) for k, v in KNOWN.items()
                                         if k[0] == board and k[1] == unit)

    def test_rl_unit_off_the_sims_elevation(self):
        """The decisions in which the RL unit's stored elevation is not the
        one a unit has in that hex in the sim (``NOTES["rl elevation"]``;
        left out of every comparison until 2026-11-29), by the RL hex's
        terrain: inside a Downtown building or its basement 159, a depth-1
        water hex with elevation 0 6, an open hex below its level 5. Her own
        state is the sim's, and the port's stages hold on them: the search on
        all 170, the long-range list (order, clipped path, similar paths and
        decorations) on all 79, her behaviour on all 170 (since her moved-enemy
        line of sight reads both units as they stand,
        ``princess.los_as_they_stand``; ``RL_ELEVATION_BEHAVIOR``: none
        differ)."""
        n, terrain, differs = Counter(), Counter(), {}
        for board, unit in CELLS:
            for rec in _cell(board, unit):
                if rec["note"] != "rl elevation":
                    continue
                d, b, rl = rec["d"], rec["b"], rec["rl"]
                terrain["building" if b._bldg_cf[rl.x][rl.y] > 0 else
                        "water" if b._depth[rl.x][rl.y] > 0 else "open"] += 1
                got = _compare_search(rec)
                got.pop("empty")
                assert all(got.values()), (rec["id"], got)
                n["search"] += 1
                li = d["lr"]["list"]
                if li is not None and li["result"] == "long":
                    assert all(_compare_list(rec).values()), rec["id"]
                    n["list"] += 1
                choice, _same, _obs = _decide(rec)
                if choice.behavior != d["java"]["behavior"]:
                    differs[rec["id"]] = (d["java"]["behavior"], choice.behavior)
        assert dict(n) == {"search": 170, "list": 79}
        assert dict(terrain) == {"building": 159, "water": 6, "open": 5}
        assert differs == RL_ELEVATION_BEHAVIOR

    def test_ranks_and_pick_of_the_long_range_list(self):
        """Her score and pick when she ranks the long-range list
        (``MoveToContact``, or no valid unit path), with the herding anchor
        Java logged at the decision (the fixture's ``anchor``): on every
        compared decision whose unit paths and behaviour are Java's and whose
        stored first ranked paths (20) are all in the sim's list, the rank and
        the expected damage of each stored path are the sim's bit for bit (an
        end state listed several times: Java's values among the sim's
        entries of that state, as multisets), and Java's pick is first under
        the sim's whole order (rank, hexes moved, expected damage) up to a
        full tie (identity hash in the Java these decisions come from). ``RANKS``: the counts; ``RANKS_KNOWN``: the
        decisions that are not exact, with cause."""
        n, known, bad = _long_range_cases()
        assert bad == [(k, v[0]) for k, v in RANKS_BAD.items()]
        assert n == RANKS
        assert known == {k: v[0] for k, v in RANKS_KNOWN.items()}
        # Downtown Trebuchet seed 2 round 5: Java's record holds the leveling
        # target, and every stored path with expected damage ends next to it
        rec = next(r for r in _cell("Downtown", "Trebuchet") if r["id"][2:4] == (2, 5))
        level = tuple(rec["d"]["lr"]["list"]["level"][:2])
        assert level == (10, 16)
        ends = {(v & 31, v >> 5 & 31) for v, _rank, dmg in rec["d"]["top"] if dmg > 0}
        assert ends and all(rec["b"].hex_distance(*h, *level) == 1 for h in ends)
        assert not any(k[2] > 0 for k in _decide(rec, anchor=True)[0].keys)

    def test_switch_is_javas(self):
        """The trigger itself (PathRanker.java:156-168) on Java's own record
        of each ``rankPaths`` pass: she switches exactly when the first pass
        found no expected damage, she can do damage at range 1 and she was
        engaged; and the sim finds the same on every decision where it holds
        her unit paths (counted in ``test_behaviour_and_ranked_set``)."""
        _meta, decs = _fixture()
        n = Counter()
        for d in decs:
            passes = d["lr"]["passes"]
            if not passes:
                continue
            _n_in, _n_valid, damage, behavior, damage_at_1 = passes[0]
            switched = len(passes) > 1
            assert switched == (not damage and damage_at_1 > 0 and behavior == "Engaged"), _ident(d)
            # FireControl.getMaxDamageAtRange(mover, 1, false, false): the sim's,
            # on her first decision of a round (the stored units are the
            # round's observation; a later turn of hers can follow more damage)
            if d["k"] == 0 and d["opp"]["mp_used"] == 0:
                opp, _rl = _units(d)
                assert princess._sum_weapon_damage(princess_view(opp), 1) == damage_at_1, _ident(d)
                n["damage at range 1 compared"] += 1
            n["switched" if switched else "stayed"] += 1
            n["no valid path"] += d["lr"]["novalid"] > 0
            n["no damage at range 1"] += damage_at_1 == 0
        assert dict(n) == {'stayed': 931, 'no valid path': 8, 'no damage at range 1': 22, 'damage at range 1 compared': 1181, 'switched': 268}


# (decisions searched, with a crippled RL unit, with a jump path) per cell
SEARCHED: dict = {('BattleForce', 'Jenner'): (60, 36, 59),
 ('BattleForce', 'Preta'): (43, 5, 0),
 ('BattleForce', 'Trebuchet'): (21, 3, 0),
 ('Desert', 'Jenner'): (37, 4, 35),
 ('Desert', 'Locust'): (68, 24, 0),
 ('Desert', 'Trebuchet'): (45, 2, 0),
 ('Desert', 'UrbanMech'): (50, 9, 44),
 ('Downtown', 'Hunchback'): (54, 3, 0),
 ('Downtown', 'Jenner'): (32, 10, 29),
 ('Downtown', 'Locust'): (41, 1, 0),
 ('Downtown', 'Preta'): (138, 8, 0),
 ('Downtown', 'Trebuchet'): (141, 1, 0),
 ('Downtown', 'UrbanMech'): (35, 15, 35),
 ('Woodland', 'Hunchback'): (26, 2, 0),
 ('Woodland', 'Jenner'): (29, 3, 28),
 ('Woodland', 'Locust'): (35, 7, 0),
 ('Woodland', 'Preta'): (36, 9, 0),
 ('Woodland', 'Trebuchet'): (34, 2, 0),
 ('Woodland', 'UrbanMech'): (43, 47, 43)}
# (long-range lists compared, of them with a differing decoration multiset) per cell
LIST: dict = {('BattleForce', 'Jenner'): (17, 11),
 ('BattleForce', 'Preta'): (13, 0),   # (13, 2) until the deck-to-water rule (2026-12-01)
 ('BattleForce', 'Trebuchet'): (3, 0),
 ('Desert', 'Jenner'): (3, 0),
 ('Desert', 'Locust'): (8, 0),
 ('Desert', 'Trebuchet'): (6, 0),
 ('Desert', 'UrbanMech'): (5, 0),
 ('Downtown', 'Hunchback'): (9, 0),
 ('Downtown', 'Jenner'): (3, 3),
 ('Downtown', 'Locust'): (10, 5),
 ('Downtown', 'Preta'): (67, 2),
 ('Downtown', 'Trebuchet'): (70, 0),
 ('Downtown', 'UrbanMech'): (1, 0),
 ('Woodland', 'Hunchback'): (2, 0),
 ('Woodland', 'Jenner'): (2, 0),
 ('Woodland', 'Locust'): (4, 0),
 ('Woodland', 'Preta'): (6, 0),
 ('Woodland', 'Trebuchet'): (4, 0),
 ('Woodland', 'UrbanMech'): (0, 0)}
# Per cell, (seed, round) of each list with a differing decoration multiset ->
# the terrain of the end hexes of the decorations only one side holds.
# Until 2026-12-01 Jenner (4, 8) also held 'water' and Preta (2, 7) / (2, 16)
# 'water' only: decorations stepping off the deck into the water, which Java's
# PathDecorator search (LongestPathFinder + MovePathLegalityFilter) never makes
# (movement._deck_water_steps, princess_longrange._decoration_search).
DECO_TERRAIN: dict = {('BattleForce', 'Jenner'): {(4, 8): ('bridge', 'open'),
                             (4, 10): ('bridge',),
                             (4, 12): ('bridge',),
                             (4, 16): ('bridge',),
                             (4, 18): ('bridge',),
                             (4, 20): ('bridge',),
                             (4, 23): ('bridge',),
                             (4, 26): ('bridge',),
                             (4, 28): ('bridge',),
                             (4, 33): ('bridge',),
                             (4, 38): ('bridge',)},
 ('Downtown', 'Jenner'): {(0, 4): ('building',), (2, 4): ('building',), (4, 3): ('building',)},
 ('Downtown', 'Locust'): {(0, 4): ('building',),
                          (0, 5): ('building', 'open'),
                          (3, 5): ('building',),
                          (4, 4): ('building',),
                          (4, 5): ('building',)},
 ('Downtown', 'Preta'): {(1, 5): ('building',), (1, 6): ('building',)}}
# Outcome counts of the end-to-end comparison per cell. "unit paths": the sim's
# unit paths are not Java's legal ones (the candidate-path gaps of
# docs/sim-status.md: bridge hex, buildings, the enumerator thread); not
# compared further. "ok": behaviour and ranked set equal. The others, all on
# the boards with buildings or water but one:
# - "set: leveling target in sight": Java ranked her unit paths because a
#   clipped path ends in sight of the building it wants leveled (verified:
#   Java's own record of the test); the sim has no such test.
# - "set: long-range list" / "set: unit paths ranked": the ranked sets differ
#   with equal unit paths. Cause unverified; candidates are the decoration
#   search at buildings (test_long_range_list) and the cache seeding of
#   docs/sim-status.md. (Until the collapse rule counted every step and every
#   unit in the building, ``princess_paths.will_building_collapse``, six more
#   decisions were here or under "behavior": Downtown Locust seed 0 rounds 7-9
#   and one more, UrbanMech seed 1 rounds 8 and 11 — her own weight on the
#   roof she stands on.) With the RL unit inside a building (compared since
#   2026-11-29, ``NOTES``): 17 more, Downtown Preta 14 and Trebuchet 3, cause
#   unverified.
# - "behavior": none since 2026-11-30 (BattleForce 2 Preta seed 2 round 8 was
#   one until her moved-enemy line of sight read the RL unit as it lies:
#   ``RL_ELEVATION_BEHAVIOR``).
# BattleForce 2 Preta: 'unit paths' 5 and 'set: unit paths ranked' 2 until
# 2026-12-01; with the deck-to-water rule (movement._deck_water_steps) three
# more decisions have Java's unit paths, their ranked sets still differ; the
# five match since the success-probability cache is filled in validatePaths
# order (a walk the collapse rule drops at the 50-ton Preta's bridge seeds
# nothing, 2026-12-15).

# Downtown since her search takes Java's building steps (T-454,
# 2026-12-16-port-success-probability): Hunchback ok 44 -> 54, Jenner 'set:
# unit paths ranked' 2 -> 0, Locust ok 4 -> 5, Preta ok 18 -> 96 (long-range
# list 12 -> 0, ranked 10 -> 1), UrbanMech unchanged; Trebuchet ok 102 -> 116
# but 'set: unit paths ranked' 3 -> 11 (seed 4 rounds 18-36, newly compared:
# TODO.md T-571).
DECISIONS: dict = {('BattleForce', 'Jenner'): {'ok': 15, 'unit paths': 81},
 ('BattleForce', 'Preta'): {'ok': 44,
                            'set: long-range list': 2,
                            'unit paths': 2},
 ('BattleForce', 'Trebuchet'): {'ok': 22, 'unit paths': 2},
 ('Desert', 'Jenner'): {'ok': 34, 'unit paths': 7},
 ('Desert', 'Locust'): {'ok': 90, 'unit paths': 2},
 ('Desert', 'Trebuchet'): {'ok': 47},
 ('Desert', 'UrbanMech'): {'ok': 59},
 ('Downtown', 'Hunchback'): {'ok': 54, 'unit paths': 3},
 ('Downtown', 'Jenner'): {'ok': 2, 'unit paths': 40},
 ('Downtown', 'Locust'): {'ok': 5, 'unit paths': 37},
 ('Downtown', 'Preta'): {'ok': 96,
                         'set: unit paths ranked': 1,
                         'unit paths': 49},
 ('Downtown', 'Trebuchet'): {'ok': 116,
                             'set: long-range list': 1,
                             'set: unit paths ranked': 11,
                             'unit paths': 14},
 ('Downtown', 'UrbanMech'): {'ok': 11, 'unit paths': 40},
 ('Woodland', 'Hunchback'): {'ok': 28},
 ('Woodland', 'Jenner'): {'ok': 32},
 ('Woodland', 'Locust'): {'ok': 42},
 ('Woodland', 'Preta'): {'ok': 45},
 ('Woodland', 'Trebuchet'): {'ok': 36},
 ('Woodland', 'UrbanMech'): {'ok': 88, 'unit paths': 2}}
# RL unit off the sim's elevation: (Java's behaviour, the sim's). None since
# 2026-11-30. The two there were (BattleForce 2 Preta seed 2 round 8, Downtown
# Locust seed 0 round 1: MoveToContact in Java, Engaged in the sim) had the RL
# unit lying in a depth-1 water hex: Java's moved-enemy line of sight
# (``BasicPathRanker.getCachedLos``) draws it as it lies, submerged, so no
# ranked path has expected damage and she switches; the sim read the standing
# table. Fixed by ``princess.los_as_they_stand`` (docs/experiments/
# 2026-11-30-princess-los-state.md).
RL_ELEVATION_BEHAVIOR: dict = {}
# test_ranks_and_pick_of_the_long_range_list
# 147 decisions rank the long-range list with Java's unit paths and behaviour:
# 136 exact (2,594 stored paths; 2 of them lists ranked unvalidated, where a
# clipped path's terms read the path as listed), her pick first in all 136; in
# 10 a stored path is not in the sim's list; 1 has stored units that postdate
# the decision.
# (146 / 135 / 2,574 until 2026-11-30: the decision whose behaviour became Java's
# with her line of sight at the units' current state is compared since, exact.)
# Since her search takes Java's building steps (T-454): 175 decisions, 172
# exact (3,299 stored paths), 1 with a stored path not in the sim's list, and
# one whose stored ranks are not the sim's (``RANKS_BAD``).
RANKS: dict = {"decisions": 175, "exact": 172, "stored paths": 3299, "no valid unit path": 2,
               "a stored path is not in the sim's list": 1}
# Compared decisions whose stored ranks are not the sim's: (what, owner).
# Downtown Trebuchet seed 4 round 8: compared since T-454's port (its unit
# paths became Java's), ranks off (TODO.md T-571)
RANKS_BAD: dict = {("Downtown", "Trebuchet", 4, 8, 0): ("ranks", "T-571")}
# Under each merged rule alone (the old-record controls): the compared
# decisions still exact, and the ones whose stored ranks are no longer the
# sim's / whose pick is not first: the rank term the switch owns
LONG_RANGE_MERGED = {"closing": (34, Counter({"ranks": 139})), "unmoved": (158, Counter({"ranks": 15})),
                     "physical": (171, Counter({"ranks": 2})), "longrange": (159, Counter({"pick": 2, "ranks": 2}))}
RANKS_KNOWN: dict = {
    # Java's record of the list holds a leveling target, (10,16), and the
    # stored paths that end next to it have expected damage 4.17 / 18.34 where
    # the sim's have none: ``calcDamageToStrategicTargets``
    # (BasicPathRanker.java:1334-1374: her best firing plan and kick against
    # the additional target), not ported (the sim's Princess has no building
    # target). Verified on the record (the test); 14 of Java's 25 ranked
    # paths are not in the sim's list either.
    ("Downtown", "Trebuchet", 2, 5, 0): ("ranks", "leveling target scored: verified"),
    # prone with a gyro hit: Java ranks the facings of an end hex equal where
    # the sim's are 50 / 100 apart. The stored units are the round's
    # observation, taken after her get-up failed: her armor total logged at
    # the decision is 84, the stored units' 79 (a 50 t unit's fall), and
    # Java's ranks are the sim's with the armor bias of the facing term at +1
    # (left side stronger) where the stored armor gives -1 (left 21, right
    # 24) — the 5 points fell on a left location. Not a port difference.
    ("Woodland", "Trebuchet", 4, 3, 0): ("stored units later than the decision",
                                         "verified: logged armor 84 vs stored 79"),
}
# open-board decisions that are not "ok": (what differs, cause). None: the one
# of the first port (Desert Mountain 2, Locust, seed 2, round 17: an
# unvalidated list in which three paths have expected damage against the
# unmoved RL unit at their end as listed and none at their clipped end) was the
# port scoring the unmoved-enemy estimate at the clipped end
# (``TestRules.test_clipped_path_is_scored_where_java_reads_the_path_as_listed``).
KNOWN: dict = {}


class TestRules:
    def test_cached_dry_probability_does_not_skip_the_water_roll(self):
        """A long-range list holding a dry walk (p = 1) before a walk through
        a pond to the same end hex and facing: ``validate_paths`` gives the
        pond walk the cached p = 1 (PathRanker's cache, by key), but the move
        still rolls for entering the water (MovePathHandler checks every step,
        not the ranker's number). The copy keeps the path's own probability
        in ``psr_raw``, which the move's quick exit reads."""
        from megamek_gym.sim.movement import _PSR_PROBS
        from megamek_gym.sim.replay_rng import ReplayRng
        b = _board("Map Set 6/16x17 Wide River")
        start, pond, dry, end = (1, 8), (2, 9), (1, 7), (2, 8)
        assert b._depth[pond[0]][pond[1]] == 1
        assert not any(b._depth[x][y] for x, y in (start, dry, end))
        g = Game(rl_unit_name="Trebuchet TBT-5S", opponent_unit_names="Trebuchet TBT-5S",
                 rl_start=(12, 12), opp_starts=(14, 14), board=b, rng=random.Random(1))
        g.reset()
        u = g.opp_unit
        u.x, u.y, u.facing = start[0], start[1], 1
        common = {"dest_x": end[0], "dest_y": end[1], "facing": 1, "mp_used": 3,
                  "hexes_moved": 2}
        walk_dry = dict(common, path=(dry, end), success_probability=1.0)
        walk_pond = dict(common, path=(pond, end), success_probability=_PSR_PROBS[4])
        valid = pp.validate_paths([walk_dry, walk_pond], u, b, None, long_range=True)
        assert len(valid) == 2 and valid[1]["success_probability"] == 1.0
        # 1+1 = 2: the water roll fails (then the fall's own dice)
        g.rng = ReplayRng([1, 1] + [3] * 40)
        result = g._execute_move(u, [valid[1]], 0)
        assert result is not None and result["fell"]
        assert result["psr_reason"] == "water_entry"

    def test_translated_is_the_neighbor_table(self):
        b = _board(WOODLAND)
        for x in range(b.width):
            for y in range(b.height):
                for d in range(6):
                    nx, ny = lr.translated(x, y, d)
                    on = 0 <= nx < b.width and 0 <= ny < b.height
                    assert b.neighbor_table[x][y][d] == ((nx, ny) if on else b.neighbor_table[x][y][d])
                    assert on == (b.neighbor_table[x][y][d][0] >= 0)

    def test_destinations_keep_off_board_hexes(self):
        """The destination set is the enemy's hex and its ring, off-board
        hexes included (``closest_coords`` skips them), in ``HashSet`` order."""
        d = lr.destinations([(0, 0)])
        assert len(d) == 7 and (0, -1) in d and (-1, 0) in d
        b = _board(WOODLAND)
        g = _game("Trebuchet TBT-5S", WOODLAND)
        c = lr.closest_coords(d, g.opp_unit, b, 1.0)
        assert c is not None and 0 <= c[0] < b.width and 0 <= c[1] < b.height

    def test_leveling_cost(self):
        """round(CF / damage at range 1) * run MP, half up; nothing to level
        off a building; Java's overflow with no damage at range 1."""
        b = _board(DOWNTOWN).snapshot()
        x, y = next((x, y) for x in range(b.width) for y in range(b.height) if b._bldg_cf[x][y] > 0)
        b._bldg_cf[x][y] = 15
        assert lr.leveling_cost(b, x, y, 7.0, 9) == 18      # 15 / 7 = 2.14 -> 2
        b._bldg_cf[x][y] = 10
        assert lr.leveling_cost(b, x, y, 7.0, 9) == 9       # 1.43 -> 1
        b._bldg_cf[x][y] = 35
        assert lr.leveling_cost(b, x, y, 10.0, 6) == 24     # 3.5 -> 4 (Math.round: half up)
        assert lr.leveling_cost(b, x, y, 0.0, 6) == -6      # (int) Long.MAX_VALUE * run MP
        ox, oy = next((x, y) for x in range(b.width) for y in range(b.height)
                      if b._bldg_cf[x][y] == 0)
        assert lr.leveling_cost(b, ox, oy, 7.0, 9) == lr.CANNOT_LEVEL
        assert lr.leveling_cost(b, -1, 0, 7.0, 9) == lr.CANNOT_LEVEL

    def test_a_path_past_her_run_mp_and_its_clipping(self):
        """The search runs on past her MP; ``clip_to_possible`` keeps the
        steps of a legal movement type, and the clipped path is a legal move
        of at most her run MP."""
        g = _game("Trebuchet TBT-5S", WOODLAND)
        opp, rl = g.opp_unit, g.rl_unit
        dests = lr.destinations([(rl.x, rl.y)])
        p = lr.find_path(opp, g.board, dests, (rl.x, rl.y), 27.0)
        assert p is not None and p.mp > opp.run_mp and (p.x, p.y) in dests
        assert p.destination == lr.closest_coords(dests, opp, g.board, 27.0)
        n = lr.clip_to_possible(p)
        assert 0 < n < len(p.steps) and all(p.step_legal[:n]) and not p.step_legal[n]
        m = lr.path_move(opp, g.board, p, n)
        assert m["mp_used"] <= opp.run_mp and not m.get("illegal") and m["climb_start"]
        assert lr.find_path(opp, g.board, dests, (rl.x, rl.y), 27.0, jump=True) is None

    def test_no_path_for_a_unit_that_cannot_stand(self):
        from tests.test_leg_loss import _lose
        from megamek_gym.sim.unit import Location
        g = _game("Trebuchet TBT-5S", WOODLAND)
        opp, rl = g.opp_unit, g.rl_unit
        opp.prone = True
        for loc in (Location.LA, Location.RA, Location.RL):
            _lose(opp, loc)
        dests = lr.destinations([(rl.x, rl.y)])
        assert lr.find_path(opp, g.board, dests, (rl.x, rl.y), 27.0) is None

    def test_decorations_hold_the_clipped_path_once(self):
        """The decoration searches start from the clipped path (cut to walk
        MP, run MP, sprint MP); a start path nothing extends is in Java's
        ``HashSet`` once per cut, the paths beyond run MP are listed as
        illegal, and ``validate_paths`` drops them."""
        g = _game("Trebuchet TBT-5S", WOODLAND)
        opp, rl = g.opp_unit, g.rl_unit
        dests = lr.destinations([(rl.x, rl.y)])
        p = lr.find_path(opp, g.board, dests, (rl.x, rl.y), 27.0)
        n = lr.clip_to_possible(p)
        deco = lr.decorate(opp, g.board, p, n, (rl.x, rl.y))
        assert lr.desired_mps(opp) == [opp.walk_mp, opp.run_mp, 2 * opp.walk_mp]
        same = [m for m in deco if m["steps"] == p.steps[:n]]
        assert len(same) == 1
        assert any(m.get("illegal") for m in deco) and all(
            (m["mp_used"] > opp.run_mp) == bool(m.get("illegal")) for m in deco)
        valid = pp.validate_paths(deco, opp, g.board, (rl.x, rl.y), long_range=True)
        assert valid and all(m["mp_used"] <= opp.run_mp for m in valid)
        clipped = [lr.clip_move(opp, g.board, m) for m in deco if m.get("illegal")]
        assert all(c is not None and not c.get("illegal") and c["mp_used"] <= opp.run_mp
                   for c in clipped)

    def test_clipped_path_is_scored_where_java_reads_the_path_as_listed(self, monkeypatch):
        """A path cut to its legal steps in a list ranked unvalidated
        (``clip_move``, ``"clipped_from"``): Java cuts the copy it stores
        (``BasicPathRanker.rankPath``: ``pathCopy``, :833, clipped by
        ``calculateMovePathPSRDamage`` at :851) and still reads the path as
        listed for the unmoved-enemy estimate (:891: end hex and facing) and
        for the distance of the aggression term (:974) and of the closing
        incentive (:2101, T-214). Against a moved enemy only those two terms
        (and the facing term, when the incentive decides square-up
        differently) differ from the clipped end's score; against an unmoved
        one the damage estimates are those of the end as listed, the facing
        term the clipped end's; her own estimate's movement discount (T-332)
        is the listed path's last step's, ``MOVE_ILLEGAL``: none (1.0)."""
        g = _game("Trebuchet TBT-5S", WOODLAND)
        opp, rl = g.opp_unit, g.rl_unit
        # her hex fixed (the game's first round moves her by her own rank)
        opp.x, opp.y, opp.facing = 7, 12, 0
        b = g.board
        rl_xy = (rl.x, rl.y)
        paths = pp.RoundPaths(opp, b, rl_xy)
        oo, ro = princess_view(opp), princess_view(rl)
        dmg = princess._sum_weapon_damage(oo, 1)
        raw = lr.long_range_list(opp, b, paths.long_paths(rl_xy, dmg, False), paths.base, rl_xy)
        cut = [c for c in lr.unvalidated_list(opp, b, raw.paths, [])
               if c.get("clipped_from") and c["clipped_from"][:2] != (c["dest_x"], c["dest_y"])]
        assert len(cut) == 2
        ends = {(m["dest_x"], m["dest_y"], m["facing"]) for m in pp.candidate_paths(rl, b, [opp])}
        reach = {(x, y) for x, y, _f in ends}

        def parts(m, moved, terms=None):
            return princess.score_move_parts(m, oo, ro, b, g.board_hexes, g.los_table, moved,
                                             None, reach, ends, parts=terms)

        melee = princess.estimated_melee_damage(oo)

        def facing_mod(x, y, f):
            return princess._FACING_MOD_MULTIPLIER * princess._facing_diff(x, y, f, *rl_xy, oo, b)

        damage_differs = 0
        for c in cut:
            ux, uy, uf = c["clipped_from"]
            at_clip = {k: v for k, v in c.items() if k != "clipped_from"}
            as_listed = dict(at_clip, dest_x=ux, dest_y=uy, facing=uf)
            d_clip = b.hex_distance(c["dest_x"], c["dest_y"], *rl_xy)
            d_list = b.hex_distance(ux, uy, *rl_xy)
            assert d_clip != d_list and min(d_clip, d_list) > 0
            # a moved enemy: evaluateMovedEnemy reads the clipped copy
            gt, wt = {}, {}
            got, got_dmg = parts(c, True, gt)
            want, want_dmg = parts(at_clip, True, wt)
            assert got_dmg == want_dmg
            close = princess.close_range_incentive(oo, d_list, melee, {})[0]
            assert gt["closeRangeIncentive"] == close
            assert got == pytest.approx(want - (d_list - d_clip) * princess._HYPER_AGGRESSION
                                        + close - wt["closeRangeIncentive"]
                                        - gt["facingMod"] + wt["facingMod"], abs=1e-9)
            # an unmoved enemy: the estimate of the end as listed, whose last
            # step is illegal (no movement discount)
            gt, wt = {}, {}
            got, got_dmg = parts(c, False, gt)
            assert gt["rlMoveDiscount"] == 1.0
            assert princess.attacker_movement_damage_discount(at_clip, oo) < 1.0
            with monkeypatch.context() as m:
                m.setattr(princess, "attacker_movement_damage_discount", lambda *_a: 1.0)
                want, want_dmg = parts(as_listed, False, wt)
            assert got_dmg == want_dmg
            assert gt["closeRangeIncentive"] == wt["closeRangeIncentive"] == close
            assert gt["facingMod"] == facing_mod(c["dest_x"], c["dest_y"], c["facing"]) or gt["rlSquareUp"]
            assert got == pytest.approx(want + wt["facingMod"] - gt["facingMod"], abs=1e-9)
            damage_differs += got_dmg != parts(at_clip, False)[1]
        assert damage_differs == 1

    def test_collapse_rule_counts_every_step_and_every_unit(self):
        """``PathRanker.willBuildingCollapse`` (PathRanker.java:531-573) with
        ``BotClient.getMassOfAllInBuilding`` (BotClient.java:753-770): every
        step's hex, her weight + 10 plus the weight of the units in the
        building — herself on her start hex. A Locust (20 t) on a CF 40 roof
        (Downtown Locust seed 0 rounds 7-9 of the fixture): 20 + 10 + 20 > 40,
        so every path with a step on the start hex goes, and what is left
        starts with a hex step or is the empty path."""
        b = _board(DOWNTOWN).snapshot()
        g = Game(rl_unit_name="Locust LCT-1V", opponent_unit_names="Locust LCT-1V", board=b)
        g.reset(seed=0)
        opp, rl = g.opp_unit, g.rl_unit
        opp.x, opp.y, opp.facing = 0, 9, 0
        rl.x, rl.y = 8, 1
        assert b._bldg_cf[0][9] == 40
        cands = pp.candidate_paths(opp, b, [rl])
        on_start = [m for m in cands if pp._starts_with_a_step_on_the_start_hex(m, opp, b)]
        assert on_start and len(on_start) < len(cands)
        valid = pp.validate_paths(cands, opp, b, None, others={})
        assert valid and not any(m in on_start for m in valid)
        assert all(m.get("path") for m in valid)                # each starts with a hex step
        stand = {"dest_x": 0, "dest_y": 9, "facing": 0, "mp_used": 0, "path": ()}
        assert not pp.will_building_collapse(stand, opp, b, {})    # the empty path has no step
        # a building that carries her twice over: the same paths pass again
        b._bldg_cf[0][9] = 50
        assert any(m in on_start for m in pp.validate_paths(cands, opp, b, None, others={}))

        # the steps on the start hex, read off the move
        opp.x, opp.y, opp.facing = 8, 16, 0
        north = b.neighbor_table[8][16][0]
        fwd = {"dest_x": north[0], "dest_y": north[1], "facing": 0, "mp_used": 1, "path": (north,)}
        assert not pp._starts_with_a_step_on_the_start_hex(fwd, opp, b)
        assert pp._starts_with_a_step_on_the_start_hex(dict(fwd, backward_mask=1, facing=3), opp, b)
        assert pp._starts_with_a_step_on_the_start_hex(
            {"dest_x": 8, "dest_y": 16, "facing": 1, "mp_used": 1, "path": ()}, opp, b)
        assert not pp._starts_with_a_step_on_the_start_hex(
            {"dest_x": 8, "dest_y": 16, "facing": 0, "mp_used": 0, "path": ()}, opp, b)
        assert pp._starts_with_a_step_on_the_start_hex(dict(fwd, climb_start=True), opp, b)
        assert pp._starts_with_a_step_on_the_start_hex(dict(fwd, steps="RF"), opp, b)
        assert not pp._starts_with_a_step_on_the_start_hex(dict(fwd, steps="F"), opp, b)

        # another unit in the building of a hex stepped on
        b._bldg_cf[north[0]][north[1]] = 40
        b._bldg_elev[north[0]][north[1]] = 1
        assert not pp.will_building_collapse(fwd, opp, b, {})                   # 30 <= 40
        assert pp.will_building_collapse(fwd, opp, b, {north: 20})              # 50 > 40
        assert not pp.will_building_collapse(fwd, opp, b, {(0, 0): 20})
        with pytest.raises(ValueError):
            pp.will_building_collapse(fwd, opp, b, None, enemy_xy=north)
        # a jump: the landing hex only
        far = b.neighbor_table[north[0]][north[1]][0]
        jump = {"dest_x": far[0], "dest_y": far[1], "facing": 0, "mp_used": 2, "is_jump": True,
                "path": ((8, 16), far)}
        b._bldg_cf[north[0]][north[1]] = 15
        assert not pp.will_building_collapse(jump, opp, b, {})
        b._bldg_cf[far[0]][far[1]] = 25
        assert pp.will_building_collapse(jump, opp, b, {})                      # 30 > 25

    def test_decoration_search_is_the_java_order_search(self):
        """``_decoration_search`` from the empty path is ``movement
        ._facing_bfs_deque(java_search=True)``, her unit-path search (the
        compiled pathfinder's subject): the same nodes in the same order,
        each with the same last path (hexes, MP, run-prohibited flag) — at
        walk, run and sprint MP, on every board, for every unit, from random
        hexes and facings with the enemy on a random hex. (The module keeps
        its own copy because a decoration starts from a path and carries its
        steps.)"""
        import random
        from megamek_gym.sim.movement import _facing_bfs_deque, _java_node_order
        rng = random.Random(5)
        n = 0
        for board in (WOODLAND, DESERT, BATTLEFORCE, DOWNTOWN):
            b = _board(board)
            for unit in ("Trebuchet TBT-5S", "Locust LCT-1V", "Jenner JR7-D", "UrbanMech UM-R60",
                         "Preta C-PRT-O Invictus", "Hunchback HBK-4G"):
                g = Game(rl_unit_name=unit, opponent_unit_names=unit, board=b)
                g.reset(seed=0)
                u = g.opp_unit
                for _ in range(4):
                    u.x, u.y, u.facing = rng.randrange(b.width), rng.randrange(b.height), rng.randrange(6)
                    enemy = (rng.randrange(b.width), rng.randrange(b.height))
                    if enemy == (u.x, u.y):
                        continue
                    for mp in lr.desired_mps(u):
                        acc: dict = {}
                        _facing_bfs_deque(b, u.x, u.y, u.facing, min(u.walk_mp, mp), mp,
                                          u.base_piloting_target(), backward=False,
                                          blocked_hex=enemy, java_search=True, accepted_out=acc)
                        want = []
                        for k in _java_node_order(acc):
                            x, y, f, used, hexes, _psr, path, _bmask, blocked = acc[k][-1]
                            want.append((x, y, f, used, hexes, tuple(path), bool(blocked)))
                        got = []
                        for steps, step_mp, wets in lr._decoration_search(u, b, enemy, "", (), mp):
                            x, y, f, path = lr._replay(u, steps)
                            got.append((x, y, f, step_mp[-1] if step_mp else 0, len(path), path,
                                        bool(wets[-1]) if wets else False))
                        assert got == want, (board, unit, (u.x, u.y, u.facing), enemy, mp)
                        n += 1
        assert n == 285

    def test_similar_unit_paths_rule(self):
        b = _board(WOODLAND)
        pruned = {"dest_x": 8, "dest_y": 10, "mp_used": 6}
        units = [{"dest_x": 8, "dest_y": 12, "mp_used": 4},     # 2 further, 2 MP less: similar
                 {"dest_x": 8, "dest_y": 13, "mp_used": 6},     # 3 further
                 {"dest_x": 8, "dest_y": 9, "mp_used": 9}]      # 3 MP more
        assert lr.similar_unit_paths(units, b, (8, 5), pruned) == units[:1]

    def test_ranked_list_branches(self):
        """``ranked_list`` on synthetic keys: damage on a valid path keeps the
        unit paths; none, with damage at range 1, switches; no damage at
        range 1, or no long-range path, does not rank another list."""
        g = _game("Trebuchet TBT-5S", WOODLAND)
        opp, rl = g.opp_unit, g.rl_unit
        rl_xy = (rl.x, rl.y)
        paths = pp.RoundPaths(opp, g.board, rl_xy)
        cands = paths.base
        longs = lambda: paths.long_paths(rl_xy, 27.0, False)   # noqa: E731
        hit = lambda ms: [(0.0, m["hexes_moved"], 1.0) for m in ms]    # noqa: E731
        miss = lambda ms: [(0.0, m["hexes_moved"], 0.0) for m in ms]   # noqa: E731
        c = lr.ranked_list(opp, g.board, cands, rl_xy, longs, hit, 27.0)
        assert c.behavior == lr.ENGAGED and c.long_range is None and not c.no_valid
        assert c.paths == pp.validate_paths(cands, opp, g.board, rl_xy)
        c = lr.ranked_list(opp, g.board, cands, rl_xy, longs, miss, 27.0)
        assert c.behavior == lr.MOVE_TO_CONTACT and c.long_range.result == "long"
        assert c.paths and all(not m.get("illegal") for m in c.paths)
        assert any(m.get("long_range") for m in c.paths)
        assert len(c.keys) == len(c.paths)
        # no weapon that could hit at range 1: no switch
        c = lr.ranked_list(opp, g.board, cands, rl_xy, longs, miss, 0.0)
        assert c.behavior == lr.ENGAGED and c.long_range is None
        # no long-range path (a crippled enemy): her unit paths, NoPathToDestination
        c = lr.ranked_list(opp, g.board, cands, rl_xy,
                           lambda: paths.long_paths(rl_xy, 27.0, True), miss, 27.0)
        assert c.behavior == lr.NO_PATH and c.long_range.result == "nopath"
        assert c.paths == pp.validate_paths(cands, opp, g.board, rl_xy)

    def test_game_switches_and_leaves_no_state(self):
        """In a game: a Hunchback out of range of an unmoved enemy has no
        expected damage on any path and switches (``princess_behavior`` in the
        round log's move record); the switch draws no dice, and a clone
        plays the same game."""
        g = _game("Hunchback HBK-4G", WOODLAND)
        g.reset(seed=3)
        state = g.rng.getstate()
        moves = g._opponent_moves(g.opp_unit, False)
        choice = g._princess_choice[0]
        assert choice.behavior == lr.MOVE_TO_CONTACT and moves is choice.paths
        assert g.rng.getstate() == state
        clone = g.clone(seed=11)
        assert clone._princess_choice is None
        g2 = _game("Hunchback HBK-4G", WOODLAND)
        g2.reset(seed=3)
        c2 = g2.clone(seed=11)
        seen = []
        for game in (clone, c2):
            log = []
            for _ in range(6):
                obs = game.step(0)
                if obs.get("terminated") or obs.get("truncated"):
                    break
            for r in game.round_log:
                mv = (r["opp_movements"] or [None])[0] or {}
                log.append((mv.get("to_pos"), mv.get("princess_behavior")))
            seen.append(log)
        assert seen[0] == seen[1]
        assert any(b == lr.MOVE_TO_CONTACT for _pos, b in seen[0])


def _game(unit: str, board: str) -> Game:
    """A new game (the tests change its units)."""
    g = Game(rl_unit_name=unit, opponent_unit_names=unit, board=_board(board))
    g.reset(seed=0)
    return g
