"""Princess's long-range paths and the ``MoveToContact`` switch
(``sim/princess_longrange.py``) against the real Princess.

The fixture (``tests/data/princess_longrange_states.json.gz``, written by
``tools/validation/princess_path_states.py --compact`` from upstream Princess
games, megamek ``3954a1b63b``, four boards x six mirrors, five games a cell)
holds, per real-Princess move decision: the units, her unit-path list and the
set she ranked, the herding anchor, her armor total as Java logged it at the
decision, the end-phase records her enemy heat map is rebuilt from, her
posture inputs, and the ``lr`` record -- her long-range path search where she
built it (upstream builds it at its first use, under ``MoveToContact``:
destinations in Java's set order, the closest one, the ground and the jump
path with their costs, the board's building damage), every ``rankPaths``
pass, and the list ``getMovePathsAndSetNecessaryTargets`` built (per
long-range path: the clipped path, its decorations, the similar unit paths).

``TestAgainstJava`` pins every stage on it, both ways: exceptions are listed
per decision with their TODO owner (``LIVE_*``); every filter that leaves
decisions out has its count and reason in ``LIVE_SKIPS``. The old Java's
helpers (``_skip`` .. ``_compare_decision``) stay for
tests/test_princess_sprint.py's set (TODO.md T-208). ``TestRules`` needs no
fixture.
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


def _cells() -> list[tuple[str, str]]:
    _meta, decs = _fixture()
    return sorted({(SHORT[d["board"]], d["unit"].split()[0]) for d in decs})


CELLS = [(b, u) for b in ("BattleForce", "Desert", "Downtown", "Woodland")
         for u in ("Hunchback", "Jenner", "Locust", "Preta", "Trebuchet", "UrbanMech")]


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


# ---------------------------------------------------------------------------
# The upstream Princess's decisions (this file's fixture). The helpers above
# (``_skip`` .. ``_compare_decision``) read the old Java's records, whose
# search ran with her unit paths every round: tests/test_princess_sprint.py
# uses them until its set is re-collected (TODO.md T-208). Upstream builds her
# long-range paths at their first use (``getLongRangePathsFor``), so a
# decision's ``calc`` is that search, under ``MoveToContact`` to her enemy heat
# map's hot spots or the far edge; ``None`` when she never needed them.
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def _history() -> dict:
    """Per game the RL unit at each end phase (her enemy heat map's input:
    ``test_princess_rank_terms_terrain.end_phases_of``)."""
    from tests.test_princess_rank_terms_terrain import end_phases_of
    return end_phases_of(_fixture()[1])


@lru_cache(maxsize=1)
def _postures() -> dict:
    """Per decision her combat posture resolver after it (each game replayed
    on the posture inputs Java logged: ``test_princess_rank_terms.replay_postures``)."""
    from tests.test_princess_rank_terms import replay_postures
    return replay_postures(_fixture()[1], _ident, lambda d: (d["board"], d["unit"], d["seed"]))


def _defend(d: dict) -> bool:
    from megamek_gym.sim.princess_posture import DEFEND
    return _postures()[_ident(d)].posture == DEFEND


def _live_board(d: dict):
    """The board as Java's Princess saw it at the decision: the logged
    search's building CF (``_board_for``), else the round's observed
    building state (``bstate``)."""
    if d["lr"]["calc"] is not None or not d.get("bstate"):
        return _board_for(d)
    st = d["bstate"]
    return _board_for({"board": d["board"], "lr": {"calc": {"cf": st["cf"], "rubble": st["rubble"]}}})


def _live_los(d: dict, board) -> LosTable:
    st = d["lr"]["calc"] or d.get("bstate") or {"rubble": []}
    return _los({"board": d["board"], "lr": {"calc": {"rubble": st["rubble"]}}}, board)


def _live_skip(d: dict, b, opp, rl) -> str | None:
    """Why a decision is not compared (``LIVE_SKIPS``), in this order."""
    if d["opp"]["mp_used"] > 0:
        return "partial"
    if (opp.walk_mp, opp.run_mp, opp.jump_mp) != (d["java"]["wmp"], d["java"]["rmp"], d["java"]["jmp"]):
        return "MP not Java's"
    c = d["lr"]["calc"]
    if c is not None:
        if opp.elevation != lr.unit_elevation(b, opp.x, opp.y):
            return "her elevation"
        if (opp.x, opp.y, opp.facing, opp.prone) != (c["x"], c["y"], c["facing"], c["prone"]):
            return "search state not the observation's"
    if _hot(d)[0]:
        return "no end-phase record"
    return None


def _hot(d: dict):
    """``(why not, her enemy heat map's hot spots)`` before the decision."""
    from tests.test_princess_rank_terms_terrain import _hot_spots
    return _hot_spots(d, _history())


def _live_note(d: dict, b, opp, rl) -> str | None:
    if rl.elevation != lr.unit_elevation(b, rl.x, rl.y):
        return "rl elevation"
    if opp._jets_matched:
        return "jets"
    return None


@lru_cache(maxsize=None)
def _live_cell(board: str, unit: str) -> list[dict]:
    """Every decision of a board x unit cell with what the sim makes of it:
    the units seated as the live game holds them
    (``test_princess_rank_terms_terrain._seat``)."""
    from tests.test_princess_rank_terms_terrain import _seat
    _meta, decs = _fixture()
    out = []
    for d in decs:
        if SHORT[d["board"]] != board or d["unit"].split()[0] != unit:
            continue
        b = _live_board(d)
        opp, rl = _units(d)
        _seat(d, opp, rl, b)
        rec = {"d": d, "id": _ident(d), "b": b, "opp": opp, "rl": rl,
               "skip": _live_skip(d, b, opp, rl)}
        rec["note"] = None if rec["skip"] else _live_note(d, b, opp, rl)
        out.append(rec)
    return out


def _live_search(rec: dict) -> dict:
    """The stages of her logged search: the destination set from the sim's
    own inputs (``test_princess_rank_terms_terrain._sim_destinations``: hot
    spots, the far edge, or the enemy's hex and ring), the closest
    destination and both ``DestructionAwareDestinationPathfinder`` paths
    on Java's destinations, the enemy where it stands."""
    from tests.test_princess_rank_terms_terrain import _sim_destinations
    d, b, opp, rl = rec["d"], rec["b"], rec["opp"], rec["rl"]
    c = d["lr"]["calc"]
    jd = [tuple(h) for h in c["dests"]]
    why, dests = _sim_destinations(d, b, opp, rl, _history())
    out = {"dests": not why and dests == jd}
    if not jd:
        return out
    dmg = princess._sum_weapon_damage(princess_view(opp), 1)
    out["closest"] = lr.closest_coords(jd, opp, b, dmg) == (tuple(c["closest"]) if c["closest"] else None)
    for kind, jump in (("ground", False), ("jump", True)):
        j = c[kind]
        got = lr.find_path(opp, b, jd, (rl.x, rl.y), dmg, jump=jump, sprint=_sprint(rec))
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


def _live_long_paths(rec: dict) -> list:
    """Her long-range paths on Java's destinations (the list stage apart
    from the destination stage)."""
    c, opp = rec["d"]["lr"]["calc"], rec["opp"]
    jd = [tuple(h) for h in c["dests"]]
    if not jd:
        return []
    dmg = princess._sum_weapon_damage(princess_view(opp), 1)
    rl_xy = (rec["rl"].x, rec["rl"].y)
    return [p for p in (lr.find_path(opp, rec["b"], jd, rl_xy, dmg, jump=j, sprint=_sprint(rec))
                        for j in (False, True)) if p is not None]


def _live_list(rec: dict, units: bool = True):
    """``getMovePathsAndSetNecessaryTargets`` on her long-range paths
    (*units*: Java's own unit list as the input of the similar paths)."""
    d, b, opp, rl = rec["d"], rec["b"], rec["opp"], rec["rl"]
    junit = [{"dest_x": u["x"], "dest_y": u["y"], "facing": u["facing"], "mp_used": u["mp"],
              "hexes_moved": u["hexes"], **({} if u["legal"] else {"illegal": True})}
             for u in (ps.unpack_path(v) for v in d["paths"])] if units else []
    longs = _live_long_paths(rec)
    rl_xy = (rl.x, rl.y)
    return longs, lr.long_range_list(opp, b, longs, junit, rl_xy, None, rl_xy, sprint=_sprint(rec))


def _live_compare_list(rec: dict) -> dict:
    """``_compare_list`` on the upstream records: sorted order, clipped
    paths, decorations (multisets of end state, MP, hexes moved, legality)
    and similar unit paths."""
    li = rec["d"]["lr"]["list"]
    longs, res = _live_list(rec)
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


def _live_deco_terrain(rec: dict) -> tuple:
    """``_deco_diff_terrain`` on the upstream records."""
    b = rec["b"]
    _longs, res = _live_list(rec, units=False)
    kinds = set()
    for (_lp, _pruned, deco, _similar), jg in zip(res.groups, rec["d"]["lr"]["list"]["groups"]):
        j, s = Counter(_unpacked(v) for v in jg["deco"]), Counter(_skey(m) for m in deco)
        for x, y, *_rest in list((j - s).keys()) + list((s - j).keys()):
            kinds.add("bridge" if b._bridge_cf[x][y] > 0 else "building" if b._bldg_cf[x][y] > 0
                      else "water" if b._depth[x][y] > 0 else "open")
    return tuple(sorted(kinds))


def _live_decide(rec: dict, anchor: bool = False):
    """``Game._opponent_moves`` on a stored decision: (the sim's ``Choice``,
    do the sim's unit paths equal Java's legal ones, her view). Her
    long-range paths at their first use: ``RoundPaths.contact_paths`` to the
    hot spots of her enemy heat map rebuilt from the game's end phases
    (``_hot``), or ``long_paths`` when no unit path is valid; her posture
    the replayed one (``_defend``)."""
    from megamek_gym.sim.movement import stacking_occupant
    from megamek_gym.sim.princess_physical import obs_with_elevation
    d, b, opp, rl = rec["d"], rec["b"], rec["opp"], rec["rl"]
    rl_xy = (rl.x, rl.y)
    occ = stacking_occupant(rl, b) if b.has_any_building else None
    was = tuple(d["rl_was"]) if d["rl_moved"] else None
    base_xy = was if was is not None else rl_xy
    paths = pp.RoundPaths(opp, b, base_xy, occ if base_xy == rl_xy else None, sprint=_sprint(rec))
    cands = paths.after_enemy_move(rl_xy, occ)
    opp_obs, rl_obs = obs_with_elevation(opp, b), obs_with_elevation(rl, b)
    legal = {v for v in d["paths"] if v >> 28 & 1 and (v & 31, v >> 5 & 31) != rl_xy}
    same_units = {ps.sim_path_key(m, opp, opp_obs) for m in cands} == legal
    as_moved = d["rl_moved"] or d["rl_immobile"]
    ends, reach = None, set()
    if not as_moved:
        ends = {(m["dest_x"], m["dest_y"], m["facing"])
                for m in pp.candidate_paths(rl, b, [opp], sprint=_sprint(rec))}
        reach = {(x, y) for x, y, _f in ends}
    los = _live_los(d, b)
    hexes = b.to_obs_hexes()
    dmg = princess._sum_weapon_damage(opp_obs, 1)
    fc = tuple(d["anchor"]) if anchor and d.get("anchor") else None
    defend = _defend(d)

    def keys_fn(moves):
        return princess._order_keys(moves, opp_obs, rl_obs, b, hexes, los, as_moved, fc,
                                    reach, ends, defend)

    _why, hs = _hot(d)
    choice = lr.ranked_list(opp, b, cands, rl_xy,
                            lambda: paths.long_paths(rl_xy, dmg, rl.is_crippled(), occ),
                            keys_fn, dmg, calc_enemy_xy=paths.search_hex(rl_xy),
                            others={rl_xy: rl.template.tonnage}, enemy_occupant=occ,
                            sprint=_sprint(rec),
                            contact_paths=lambda: paths.contact_paths(rl_xy, dmg, hs, occ))
    return choice, same_units, opp_obs


def _live_compare(rec: dict) -> str:
    """One decision end to end: ``ok``, or what differs."""
    d = rec["d"]
    choice, same_units, opp_obs = _live_decide(rec)
    if not same_units:
        return "unit paths"
    if choice.behavior != d["java"]["behavior"]:
        return "behavior"
    if {ps.sim_path_key(m, rec["opp"], opp_obs) for m in choice.paths} == _java_ranked(d, rec["rl"]):
        return "ok"
    java_list = d["lr"]["list"]
    if java_list is not None and java_list["result"] == "unitpaths":
        return "set: leveling target in sight"
    if choice.long_range is not None and choice.long_range.result == "long":
        return "set: long-range list"
    return "set: unit paths ranked"


def _live_long_range_cases() -> tuple[dict, list]:
    """``test_ranks_and_pick_of_the_long_range_list``'s comparison: the
    counts, and the compared decisions whose stored ranks are not the sim's
    (``"ranks"``) or whose Java pick is not first (``"pick"``)."""
    n, bad = Counter(), []
    for board, unit in CELLS:
        for rec in _live_cell(board, unit):
            if rec["skip"]:
                continue
            d, opp = rec["d"], rec["opp"]
            choice, same, obs = _live_decide(rec, anchor=True)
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
                n["a stored path is not in the sim's list"] += 1
                continue
            logged = d.get("armor_logged")
            if logged is not None and logged != sum(max(0, a["armor"]) + max(0, a.get("rear_armor", 0))
                                                    for a in d["opp"]["armor"]):
                n["stored units later than the decision"] += 1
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
    return dict(n), bad


class TestAgainstJava:
    def test_fixture_and_skips(self):
        """The fixture's shape, and every decision left out of the
        comparisons, by reason (``LIVE_SKIPS``) or counted apart
        (``LIVE_NOTES``)."""
        meta, decs = _fixture()
        assert meta["megamek_git"] == "3954a1b63b" and len(decs) == 1510
        assert sorted(_cells()) == CELLS
        skips, notes = Counter(), Counter()
        for board, unit in CELLS:
            skips.update(r["skip"] for r in _live_cell(board, unit) if r["skip"])
            notes.update(r["note"] for r in _live_cell(board, unit) if r["note"])
        assert dict(skips) == LIVE_SKIPS and dict(notes) == LIVE_NOTES
        # her long-range search is built at its first use: logged only where
        # she needed it, always under MoveToContact (to her hot spots or the
        # far edge)
        beh = Counter((d["lr"]["calc"] or {}).get("behavior") for d in decs)
        assert beh == Counter({None: 1285, "MoveToContact": 225})

    @pytest.mark.parametrize("board,unit", CELLS)
    def test_long_range_search(self, board, unit):
        """``PathEnumerator.updateLongRangePaths`` where Java logged it: the
        destination set from the sim's own inputs (her enemy heat map's hot
        spots, rebuilt from the game's end phases, else the far edge) in
        Java's order, the closest destination, and both
        ``DestructionAwareDestinationPathfinder`` paths on Java's
        destinations — every step, MP, hexes, leveling and additional cost,
        final elevation, the hexes to level, the destination steered to —
        exact on every compared decision of every board.
        ``LIVE_SEARCHED[cell]``: (searches compared, with a jump path)."""
        n = Counter()
        for rec in _live_cell(board, unit):
            c = rec["d"]["lr"]["calc"]
            if rec["skip"] or c is None:
                continue
            got = _live_search(rec)
            assert all(got.values()), (rec["id"], got)
            n["searched"] += 1
            n["jump path"] += c["jump"] is not None
        assert (n["searched"], n["jump path"]) == LIVE_SEARCHED[(board, unit)]

    @pytest.mark.parametrize("board,unit", CELLS)
    def test_long_range_list(self, board, unit):
        """``Princess.getMovePathsAndSetNecessaryTargets`` where Java returned
        the long-range list: sorted order, clipped paths and similar unit
        paths exact everywhere; the decorations exact but on the lists of
        ``LIVE_DECO_TERRAIN`` (per list the terrain of the end hexes only one
        side holds, with the owning TODO line). ``LIVE_LIST[cell]``: (lists
        compared, of them with a differing decoration multiset)."""
        n = Counter()
        differs = {}
        for rec in _live_cell(board, unit):
            li = rec["d"]["lr"]["list"]
            if rec["skip"] or rec["d"]["lr"]["calc"] is None or li is None or li["result"] != "long":
                continue
            got = _live_compare_list(rec)
            assert got["order"] and got["pruned"] and got["similar"], (rec["id"], got)
            n["lists"] += 1
            n["deco differs"] += not got["deco"]
            if not got["deco"]:
                differs[rec["id"][2:4]] = _live_deco_terrain(rec)
        assert (n["lists"], n["deco differs"]) == LIVE_LIST[(board, unit)]
        assert differs == {k: v[0] for k, v in LIVE_DECO_TERRAIN.get((board, unit), {}).items()}

    @pytest.mark.parametrize("board,unit", CELLS)
    def test_behaviour_and_ranked_set(self, board, unit):
        """``PathRanker.rankPaths`` end to end, as ``Game._opponent_moves``
        runs it (her long-range paths at their first use, her replayed
        posture): on every compared decision whose unit paths are Java's (the
        candidate-path fixture's subject, ``test_princess_candidates.py``;
        "unit paths" here), her behaviour after the decision and the set of
        paths she ranked, both ways. ``LIVE_DECISIONS[cell]``: the outcome
        counts; every other outcome than ``ok`` / ``unit paths`` is in
        ``LIVE_KNOWN`` with its owner."""
        got = Counter()
        bad = []
        for rec in _live_cell(board, unit):
            if rec["skip"]:
                continue
            res = _live_compare(rec)
            got[res] += 1
            if res not in ("ok", "unit paths"):
                bad.append((rec["id"], res))
        assert dict(got) == LIVE_DECISIONS[(board, unit)], (got, bad)
        assert sorted(bad) == sorted((k, v[0]) for k, v in LIVE_KNOWN.items()
                                     if k[0] == board and k[1] == unit)

    def test_rl_unit_off_the_sims_elevation(self):
        """The decisions in which the RL unit's stored elevation is not the
        one a unit has in that hex in the sim (``LIVE_NOTES["rl
        elevation"]``): all inside a Downtown building. Her own state is the
        sim's, and the port's stages hold on them: the search on all 37, the
        long-range list on all 13, behaviour and ranked set on all 94 whose
        unit paths are Java's."""
        n, terrain = Counter(), Counter()
        for board, unit in CELLS:
            for rec in _live_cell(board, unit):
                if rec["note"] != "rl elevation":
                    continue
                d, b, rl = rec["d"], rec["b"], rec["rl"]
                terrain["building" if b._bldg_cf[rl.x][rl.y] > 0 else
                        "water" if b._depth[rl.x][rl.y] > 0 else "open"] += 1
                if d["lr"]["calc"] is not None:
                    assert all(_live_search(rec).values()), rec["id"]
                    n["search"] += 1
                    li = d["lr"]["list"]
                    if li is not None and li["result"] == "long":
                        assert all(_live_compare_list(rec).values()), rec["id"]
                        n["list"] += 1
                n[_live_compare(rec)] += 1
        assert dict(n) == {"search": 37, "list": 13, "ok": 94, "unit paths": 6}
        assert dict(terrain) == {"building": 100}

    def test_ranks_and_pick_of_the_long_range_list(self):
        """Her score and pick when she ranks the long-range list
        (``MoveToContact``), with the herding anchor Java logged at the
        decision: on every compared decision whose unit paths and behaviour
        are Java's and whose stored first ranked paths (20) are all in the
        sim's list, the rank and the expected damage of each stored path are
        the sim's bit for bit (an end state listed several times: as
        multisets), and Java's pick is first under the sim's whole order.
        ``LIVE_RANKS``: the counts; ``LIVE_RANKS_BAD``: the decisions that
        are not exact, with owner."""
        n, bad = _live_long_range_cases()
        assert bad == [(k, v[0]) for k, v in LIVE_RANKS_BAD.items()]
        assert n == LIVE_RANKS

    def test_switch_is_javas(self):
        """The trigger itself (PathRanker.java:156-168) on Java's own record
        of each ``rankPaths`` pass: she switches exactly when the first pass
        found no expected damage, she can do damage at range 1 and she was
        engaged; and her damage at range 1 is the sim's on her first decision
        of a round but on ``SWITCH_DAMAGE_OFF``."""
        _meta, decs = _fixture()
        n, off = Counter(), {}
        for d in decs:
            passes = d["lr"]["passes"]
            _n_in, _n_valid, damage, behavior, damage_at_1 = passes[0]
            switched = len(passes) > 1
            assert switched == (not damage and damage_at_1 > 0 and behavior == "Engaged"), _ident(d)
            if d["k"] == 0 and d["opp"]["mp_used"] == 0:
                opp, _rl = _units(d)
                sim = princess._sum_weapon_damage(princess_view(opp), 1)
                if sim != damage_at_1:
                    off[_ident(d)] = (damage_at_1, sim)
                n["damage at range 1 compared"] += 1
            n["switched" if switched else "stayed"] += 1
            n["no valid path"] += d["lr"]["novalid"] > 0
            n["no damage at range 1"] += damage_at_1 == 0
        assert dict(n) == {"stayed": 1278, "switched": 232, "no valid path": 4,
                           "no damage at range 1": 47, "damage at range 1 compared": 1492}
        assert off == {k: v[0] for k, v in SWITCH_DAMAGE_OFF.items()}


# Upstream Princess (megamek 3954a1b63b): why a decision is not compared, in
# order: her unit had spent MP (a second movement turn after a failed get-up,
# which the sim plays inside the first); her elevation is not a unit's in that
# hex in the sim; the logged search's start state is not the observation's;
# no end-phase record of the round before (her hot spots cannot be rebuilt).
LIVE_SKIPS = {"partial": 18, "her elevation": 1, "search state not the observation's": 1,
              "no end-phase record": 60}
# Compared, and counted apart: the RL unit inside a Downtown building; a jump
# jet hit the observation does not carry (Java's jump MP given to the sim's unit)
LIVE_NOTES = {"rl elevation": 100, "jets": 51}
LIVE_SEARCHED: dict = {('BattleForce', 'Hunchback'): (0, 0),
 ('BattleForce', 'Jenner'): (5, 3),
 ('BattleForce', 'Locust'): (9, 0),
 ('BattleForce', 'Preta'): (5, 0),
 ('BattleForce', 'Trebuchet'): (3, 0),
 ('BattleForce', 'UrbanMech'): (6, 6),
 ('Desert', 'Hunchback'): (1, 0),
 ('Desert', 'Jenner'): (8, 6),
 ('Desert', 'Locust'): (15, 0),
 ('Desert', 'Preta'): (0, 0),
 ('Desert', 'Trebuchet'): (0, 0),
 ('Desert', 'UrbanMech'): (7, 7),
 ('Downtown', 'Hunchback'): (15, 0),
 ('Downtown', 'Jenner'): (5, 4),
 ('Downtown', 'Locust'): (15, 0),
 ('Downtown', 'Preta'): (49, 0),
 ('Downtown', 'Trebuchet'): (41, 0),
 ('Downtown', 'UrbanMech'): (3, 3),
 ('Woodland', 'Hunchback'): (2, 0),
 ('Woodland', 'Jenner'): (1, 1),
 ('Woodland', 'Locust'): (7, 0),
 ('Woodland', 'Preta'): (7, 0),
 ('Woodland', 'Trebuchet'): (3, 0),
 ('Woodland', 'UrbanMech'): (0, 0)}
LIVE_LIST: dict = {('BattleForce', 'Hunchback'): (0, 0),
 ('BattleForce', 'Jenner'): (5, 0),
 ('BattleForce', 'Locust'): (9, 0),
 ('BattleForce', 'Preta'): (5, 1),
 ('BattleForce', 'Trebuchet'): (3, 0),
 ('BattleForce', 'UrbanMech'): (6, 0),
 ('Desert', 'Hunchback'): (1, 0),
 ('Desert', 'Jenner'): (8, 1),
 ('Desert', 'Locust'): (15, 0),
 ('Desert', 'Preta'): (0, 0),
 ('Desert', 'Trebuchet'): (0, 0),
 ('Desert', 'UrbanMech'): (7, 0),
 ('Downtown', 'Hunchback'): (4, 1),
 ('Downtown', 'Jenner'): (5, 3),
 ('Downtown', 'Locust'): (15, 2),
 ('Downtown', 'Preta'): (25, 0),
 ('Downtown', 'Trebuchet'): (41, 1),
 ('Downtown', 'UrbanMech'): (3, 0),
 ('Woodland', 'Hunchback'): (2, 0),
 ('Woodland', 'Jenner'): (1, 0),
 ('Woodland', 'Locust'): (7, 0),
 ('Woodland', 'Preta'): (7, 0),
 ('Woodland', 'Trebuchet'): (3, 0),
 ('Woodland', 'UrbanMech'): (0, 0)}
LIVE_DECISIONS: dict = {('BattleForce', 'Hunchback'): {'ok': 25},
 ('BattleForce', 'Jenner'): {'ok': 36, 'unit paths': 44},
 ('BattleForce', 'Locust'): {'ok': 37,
                             'set: long-range list': 2,
                             'set: unit paths ranked': 1,
                             'unit paths': 2},
 ('BattleForce', 'Preta'): {'ok': 34, 'unit paths': 10},
 ('BattleForce', 'Trebuchet'): {'ok': 33, 'unit paths': 3},
 ('BattleForce', 'UrbanMech'): {'ok': 58, 'unit paths': 1},
 ('Desert', 'Hunchback'): {'ok': 35, 'unit paths': 3},
 ('Desert', 'Jenner'): {'ok': 43, 'set: long-range list': 1, 'unit paths': 8},
 ('Desert', 'Locust'): {'ok': 107},
 ('Desert', 'Preta'): {'ok': 83},
 ('Desert', 'Trebuchet'): {'ok': 38},
 ('Desert', 'UrbanMech'): {'ok': 79},
 ('Downtown', 'Hunchback'): {'ok': 80, 'unit paths': 1},
 ('Downtown', 'Jenner'): {'ok': 33, 'set: long-range list': 2, 'unit paths': 1},
 ('Downtown', 'Locust'): {'behavior': 5,
                          'ok': 46,
                          'set: long-range list': 4,
                          'set: unit paths ranked': 14,
                          'unit paths': 7},
 ('Downtown', 'Preta'): {'ok': 126, 'unit paths': 1},
 ('Downtown', 'Trebuchet'): {'behavior': 1, 'ok': 94, 'set: long-range list': 2, 'unit paths': 2},
 ('Downtown', 'UrbanMech'): {'ok': 45, 'set: unit paths ranked': 2, 'unit paths': 1},
 ('Woodland', 'Hunchback'): {'ok': 31, 'unit paths': 1},
 ('Woodland', 'Jenner'): {'ok': 32, 'unit paths': 1},
 ('Woodland', 'Locust'): {'ok': 54, 'unit paths': 1},
 ('Woodland', 'Preta'): {'ok': 62, 'unit paths': 1},
 ('Woodland', 'Trebuchet'): {'ok': 26},
 ('Woodland', 'UrbanMech'): {'ok': 71}}
# Per cell, (seed, round) of each list with a differing decoration multiset ->
# (the terrain of the end hexes only one side holds, owner)
LIVE_DECO_TERRAIN: dict = {
    ("BattleForce", "Preta"): {(4, 4): (("bridge",), "T-601")},
    ("Desert", "Jenner"): {(1, 8): (("open",), "T-604")},
    ("Downtown", "Hunchback"): {(2, 12): (("building",), "T-522")},
    ("Downtown", "Jenner"): {(1, 5): (("building",), "T-522"), (3, 7): (("building",), "T-522"),
                             (3, 8): (("building",), "T-522")},
    ("Downtown", "Locust"): {(1, 4): (("building",), "T-522"), (3, 15): (("building",), "T-522")},
    ("Downtown", "Trebuchet"): {(4, 5): (("building",), "T-522")},
}
# The end-to-end outcomes other than ok / unit paths, with owner: the Locust
# on BattleForce 2's bridge (T-601); Downtown ranked sets with equal unit
# paths (T-338), the RL unit at (0, 5) beside the 2-level building (T-521),
# the unmoved RL unit's end positions (T-451); open-board residuals (T-604);
# reached since Princess's roof turns and weak-roof jumps are Java's
# (2026-12-16-port-roof-steps): the Locust mirror's seed 2, a building that
# fell (T-009), the UrbanMech on the roof at (2, 7) whose paths Java ranks and
# the sim's collapse rule drops (T-642), the Jenner's decorated lists (T-522).
LIVE_KNOWN: dict = {
    ("BattleForce", "Locust", 0, 5, 0): ("set: long-range list", "T-601"),
    ("BattleForce", "Locust", 0, 6, 0): ("set: unit paths ranked", "T-601"),
    ("BattleForce", "Locust", 3, 3, 0): ("set: long-range list", "T-604"),
    ("Desert", "Jenner", 3, 16, 0): ("set: long-range list", "T-604"),
    ("Downtown", "Jenner", 1, 5, 0): ("set: long-range list", "T-522"),
    ("Downtown", "Jenner", 3, 7, 0): ("set: long-range list", "T-522"),
    ("Downtown", "Locust", 0, 12, 0): ("set: unit paths ranked", "T-338"),
    ("Downtown", "Locust", 2, 9, 0): ("set: unit paths ranked", "T-338"),
    ("Downtown", "Locust", 2, 10, 0): ("set: unit paths ranked", "T-009"),
    ("Downtown", "Locust", 2, 12, 0): ("set: unit paths ranked", "T-338"),
    ("Downtown", "Locust", 2, 15, 0): ("behavior", "T-338"),
    ("Downtown", "Locust", 2, 16, 0): ("set: unit paths ranked", "T-009"),
    ("Downtown", "Locust", 2, 17, 0): ("set: unit paths ranked", "T-009"),
    ("Downtown", "Locust", 2, 19, 0): ("set: unit paths ranked", "T-338"),
    ("Downtown", "Locust", 2, 20, 0): ("set: unit paths ranked", "T-009"),
    ("Downtown", "Locust", 2, 21, 0): ("set: long-range list", "T-338"),
    ("Downtown", "Locust", 2, 22, 0): ("set: unit paths ranked", "T-338"),
    ("Downtown", "Locust", 2, 23, 0): ("set: unit paths ranked", "T-009"),
    ("Downtown", "Locust", 2, 24, 0): ("set: unit paths ranked", "T-338"),
    ("Downtown", "Locust", 2, 26, 0): ("behavior", "T-338"),
    ("Downtown", "Locust", 2, 28, 0): ("behavior", "T-338"),
    ("Downtown", "Locust", 2, 29, 0): ("set: unit paths ranked", "T-009"),
    ("Downtown", "Locust", 2, 30, 0): ("set: long-range list", "T-338"),
    ("Downtown", "Locust", 2, 31, 0): ("set: unit paths ranked", "T-009"),
    ("Downtown", "Locust", 2, 32, 0): ("set: long-range list", "T-009"),
    ("Downtown", "Locust", 3, 8, 0): ("behavior", "T-338"),
    ("Downtown", "Locust", 4, 7, 0): ("set: unit paths ranked", "T-521"),
    ("Downtown", "Locust", 4, 8, 0): ("set: long-range list", "T-521"),
    ("Downtown", "Locust", 4, 9, 0): ("behavior", "T-521"),
    ("Downtown", "Trebuchet", 2, 12, 0): ("behavior", "T-451"),
    ("Downtown", "Trebuchet", 2, 17, 0): ("set: long-range list", "T-338"),
    ("Downtown", "Trebuchet", 2, 26, 0): ("set: long-range list", "T-338"),
    ("Downtown", "UrbanMech", 3, 13, 0): ("set: unit paths ranked", "T-642"),
    ("Downtown", "UrbanMech", 3, 14, 0): ("set: unit paths ranked", "T-642"),
}
# test_ranks_and_pick_of_the_long_range_list
LIVE_RANKS: dict = {"decisions": 164, "exact": 152, "stored paths": 2931, "no valid unit path": 0,
                    "stored units later than the decision": 2,
                    "a stored path is not in the sim's list": 5}
# BattleForce 2 Locust seed 3 round 3: a sim-only long-range path is first
# (LIVE_KNOWN); Downtown Preta seed 0 round 8: expected damage off
# (test_princess_unmoved FOUR_BOARD_OFF); the Locust mirror's seed 2 (a
# building fell, T-009) and seed 3 (rounds 9 / 10: paths onto the roof
# (13, 14) 0.67 off, T-038's building hazard; round 16: a stored end state
# listed more often than in the sim's list, T-650)
LIVE_RANKS_BAD: dict = {("BattleForce", "Locust", 3, 3, 0): ("pick", "T-604"),
                        ("Downtown", "Locust", 2, 11, 0): ("ranks", "T-009"),
                        ("Downtown", "Locust", 3, 9, 0): ("ranks", "T-038"),
                        ("Downtown", "Locust", 3, 10, 0): ("ranks", "T-038"),
                        ("Downtown", "Locust", 3, 16, 0): ("ranks", "T-650"),
                        ("Downtown", "Preta", 0, 8, 0): ("ranks", "T-451")}
# Her damage at range 1 off the sim's (Java's, the sim's): a replay artifact,
# the stored weapons are the after-move observation's (RL unit moving second:
# a weapon destroyed after her decision; TODO.md T-605)
SWITCH_DAMAGE_OFF: dict = {("Downtown", "Jenner", 0, 9, 0): ((14.0, 9.0), "T-605"),
                           ("Downtown", "UrbanMech", 3, 4, 0): ((13.0, 10.0), "T-605")}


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
