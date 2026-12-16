"""Princess's path score term by term against the new Java on water, building
and sprint games, no JVM: the validation set for T-334 / T-351 (water), the long-range
search (wading, destinations, leg breach: ported), T-338 (buildings; the heat-map hot spot ported),
T-333 (sprint: ported) and T-336 (facing-5 potential locations).

The open-board module (``tests/test_princess_rank_terms.py``) holds the
replay and its scheme; this one shares its helpers by import and adds three
fixtures (``tools/validation/princess_rank_terms.py``, megamek branch
``rl-rank-term-dump``; ``docs/experiments/2026-12-16-princess-rank-terms-terrain.md``):

* ``water``: BattleForce 2 (depth-1 water, a bridge), from the middle starts
  (8,1) / (8,16) and the west starts (2,1) / (3,16) beside the river;
* ``downtown``: City (Downtown), buildings and the depth-1 / depth-2 pool at
  (7,7) / (7,8); per decision the building CF that differs from the game's
  start (``bstate``, applied to the replay's board);
* ``sprint``: Woodland with the TacOps sprinting option on.

Each fixture also keeps Java's whole ranked set (``ranked_all``: the
ranked-set comparison, collapse among its filters), the logged friendly heat
map (``hm``: the hot-spot check) and up to 10 paths with a hazard per
decision.

Per (fixture, field, subset) ``STATUS`` pins an exact expectation: ``MATCHES``
(``==`` on every kept path of every compared decision), or ``PIN(n, "T-nnn")``:
the field mismatches on exactly *n* decisions, owned by the named to-dos. A
pin fails when the count moves either way: a port that fixes a term lowers
it (set ``MATCHES`` when it reaches 0), a regression raises it. The
``TestOnlyTheirCauses`` checks hold the mismatches to their audited causes.
"""
from __future__ import annotations

import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "validation"))

import princess_path_states as ps  # noqa: E402
import princess_rank_terms as prt  # noqa: E402

import tests.test_princess_rank_terms as base  # noqa: E402
from megamek_gym.sim import princess  # noqa: E402
from megamek_gym.sim import princess_paths as pp  # noqa: E402
from megamek_gym.sim.elevation import hex_elevation  # noqa: E402
from megamek_gym.sim.princess_area import ConvexBoardArea  # noqa: E402
from megamek_gym.sim.princess_hazard import hazard_context, path_hazard  # noqa: E402
from megamek_gym.sim.princess_physical import physical_context, princess_view  # noqa: E402
from megamek_gym.sim.princess_posture import DEFEND  # noqa: E402

DATA = Path(__file__).parent / "data"
FIXTURES = {"water": DATA / "princess_rank_terms_water.json.gz",
            "downtown": DATA / "princess_rank_terms_downtown.json.gz",
            "sprint": DATA / "princess_rank_terms_sprint.json.gz"}
SUBSETS = base.SUBSETS
MATCHES = base.MATCHES


class Pin(tuple):
    """``PIN(n, "T-334", ...)``: mismatches on exactly *n* decisions today;
    the ids own them."""


def PIN(n: int, *ids: str) -> Pin:  # noqa: N802 - reads as a status
    assert n > 0 and ids, (n, ids)
    return Pin((n, ids))


def _ident(d: dict) -> tuple:
    """``base._ident``, with the start pair of a second cell on the board
    (``cell``: "start 2,1", the water set's west starts)."""
    return base._ident(d) + ((d["cell"],) if d.get("cell") else ())


@lru_cache(maxsize=None)
def _fixture(name: str):
    return prt.load_fixture(FIXTURES[name])


def _game_key(d: dict) -> tuple:
    return base._game_key(d) + (d.get("cell"),)


@lru_cache(maxsize=None)
def _replayed_postures(name: str) -> dict:
    """``base._replayed_postures`` over a terrain set (T-330's state: one
    resolver per stored game, a start cell its own game)."""
    return base.replay_postures(_fixture(name)[1], _ident, _game_key)


def _defend(d: dict, name: str) -> bool:
    return _replayed_postures(name)[_ident(d)].posture == DEFEND


# the long-range searches' fixtures: these and the open-board ones
DEST_FIXTURES = {**FIXTURES, "open": base.FIXTURES["open"], "bf2": base.TERM_FIXTURES["bf2"][0]}


@lru_cache(maxsize=None)
def _dest_fixture(name: str):
    return prt.load_fixture(DEST_FIXTURES[name])[1]


def _sprint(d: dict) -> bool:
    return bool(d.get("sprint"))


def _board_at(d: dict, b0):
    """``(board, why)``: the sim board as Java's Princess saw it at the
    decision (the building CF the observation of the round reports, where
    it differs from the game's start), or why it cannot be rebuilt: a
    building that fell (rubble where the board file has a building: the
    replay's line-of-sight table is the board file's)."""
    st = d.get("bstate")
    if not st or (not st["cf"] and not st["rubble"]):
        return b0, None
    if any(b0._bldg_cf[x][y] > 0 or b0._bridge_cf[x][y] > 0 for x, y in st["rubble"]):
        return None, "a building fell (line-of-sight table not rebuilt)"
    b = b0.snapshot()
    for x, y, cf in st["cf"]:
        if b._bldg_cf[x][y] > 0:
            b._bldg_cf[x][y] = cf
        elif b._bridge_cf[x][y] > 0:
            b._bridge_cf[x][y] = cf
    return b, None


def _seat(d: dict, opp, rl, b) -> None:
    """The units' elevations at her decision, one rule for every replay of
    this module. Each unit is seated as the live game holds it in its hex
    (``reconstruct.seat_as_live``: where a move puts it -- the roof, the deck,
    the bottom of the water -- unless the record has it inside a building).
    Her stored elevation can be the wrong moment (T-520, T-562): the stored
    units are the RL client's observation of the round with her hex, facing
    and prone state replaced by her own state line
    (``princess_path_states.attach_states``); the observation is the RL unit's
    movement turn, so when the RL unit moves after her (``rl_moved`` false)
    it shows her after her move, its elevation her end hex's (a ground hex's
    0 on a roof, a roof's height on the ground). Her search ran from her start
    hex as a move leaves her there (``[rl-search]`` traces: from the roof, pop
    for pop the board's step rule): there she is seated on its surface
    (``elevation.hex_elevation``), whatever the stale record says."""
    from tests.sim_validation.reconstruct import seat_as_live
    seat_as_live(opp, b)
    seat_as_live(rl, b)
    if not d["rl_moved"]:
        opp.place(opp.x, opp.y, hex_elevation(b, opp.x, opp.y))


def _replay(d: dict):
    """``(reason, None)`` for a decision the sim cannot replay, else
    ``(None, (opp, rl, board, game, cands, ranked))``: the open-board
    module's replay (``base._replay``) with the TacOps sprint option of the
    game and the board's building state at the decision."""
    tc, th, tu = base._helpers()
    if d["opp"]["mp_used"] > 0:
        return "her unit already moved", None
    if d["stale"]:
        return "stale list", None
    if th._skip(d):
        return "fell (stored state is after her move)", None
    if d["java"]["behavior"] != "Engaged":
        return "not Engaged", None
    g = tc._game(d["unit"], d["board"])
    b, why = _board_at(d, g.board)
    if why:
        return why, None
    opp, rl = tc._units(d)
    _seat(d, opp, rl, b)
    th._match_jets(rl, d["rl"])
    th._match_jets(opp, d["opp"])
    was = tuple(d["rl_was"]) if d["rl_moved"] else None
    cands = pp.candidate_paths(opp, b, [rl], enemy_was=was, sprint=_sprint(d))
    ranked = pp.validate_paths(cands, opp, b, (rl.x, rl.y),
                               others={(rl.x, rl.y): rl.template.tonnage}) or cands
    if tc._mp(opp) != tc._java_mp(d):
        return "MP not Java's", None
    tu._as_in_the_sim(d, opp, rl)
    base._arms_blown_off(d, opp, rl)
    return None, (opp, rl, b, g, cands, ranked)


def _context(d, opp, rl, b, ends_filter=None):
    """``(enemy moved, her view, the enemy's view, its potential end
    positions, their hexes)`` as ``Game._princess_context`` gives them
    (``base.scorer_inputs``: ``obs_with_elevation`` views, sprint as the
    game had it). *ends_filter*: keep only the end positions
    it accepts (T-336's facing-5 check)."""
    moved, uo, eo, ends, hexes = base.scorer_inputs(opp, rl, b, base._subset(d) == "moved",
                                                    sprint=_sprint(d))
    if ends is not None and ends_filter is not None:
        ends = {e for e in ends if ends_filter(e)}
        hexes = {(x, y) for x, y, _ in ends}
    return moved, uo, eo, ends, hexes


def _sim_parts(d, opp, rl, b, g, moves, ends_filter=None, defend: bool = False) -> list[dict]:
    """``base._sim_parts`` on the decision's board (building state) with the
    game's sprint option, under the posture *defend* (the set's replayed
    posture: ``_defend``)."""
    moved, uo, eo, ends, hexes = _context(d, opp, rl, b, ends_filter)
    phys = physical_context(uo, eo, b, moved, ends)
    area = None if moved else ConvexBoardArea.of_potential_locations(hexes, b)
    cache = {"bias": princess._armor_bias(uo), "mine": {}, "theirs": {}}
    hctx = hazard_context(uo, b)
    out = []
    for m in moves:
        parts: dict = {}
        princess.score_move_parts(m, uo, eo, b, g.board_hexes, g.los_table, moved, base._anchor(d),
                                  hexes, ends, phys, area, cache, path_hazard(m, hctx), parts=parts,
                                  defend=defend)
        out.append(parts)
    return out


def path_class(m: dict, opp, b) -> frozenset:
    """The terrain features of a path the audited causes read: ``jump``,
    ``sprint``, ``prone`` (ends prone), ``in water`` (starts in water and
    moves no hex: the stand-still hazard), ``wet start`` (starts in water),
    ``enters water`` (a step into water), ``deep`` (a step into depth >= 2),
    ``building`` (a step into a building or onto a bridge hex), ``building
    start`` (she starts in one)."""
    out = set()
    if m.get("is_jump"):
        out.add("jump")
    if m.get("is_sprint"):
        out.add("sprint")
    if m.get("prone"):
        out.add("prone")
    if b._bldg_cf[opp.x][opp.y] > 0 or b._bridge_cf[opp.x][opp.y] > 0:
        out.add("building start")
    if b._depth[opp.x][opp.y] > 0:
        out.add("wet start")
        if m["hexes_moved"] == 0:
            out.add("in water")
    for x, y in m.get("path") or ():
        if b._depth[x][y] > 0:
            out.add("enters water")
            if b._depth[x][y] >= 2:
                out.add("deep")
        if b._bldg_cf[x][y] > 0 or b._bridge_cf[x][y] > 0:
            out.add("building")
    return frozenset(out)


def _decision_features(d: dict, opp, rl, b) -> frozenset:
    """Decision-wide causes, as classes of each of its paths: ``d:ends
    differ`` (unmoved: the sim's potential end positions of the RL unit are
    not Java's), ``d:rl in building``, ``d:her in building``, ``d:building
    damaged`` (a building's CF below its start)."""
    out = set()
    if base._subset(d) == "unmoved" and _context(d, opp, rl, b)[3] != d["enemy_ends"]:
        out.add("d:ends differ")
    if b._bldg_cf[rl.x][rl.y] > 0:
        out.add("d:rl in building")
    if b._bldg_cf[opp.x][opp.y] > 0:
        out.add("d:her in building")
    if (d.get("bstate") or {}).get("cf"):
        out.add("d:building damaged")
    return frozenset(out)


@lru_cache(maxsize=None)
def _paired(name: str):
    """Per compared decision ``(d, subset, [(Java's values, the sim's, the
    path)])``, the filter counts, her pick, and the ranked-set comparison
    (``same`` / ``sim extra`` / ``Java extra`` / ``both``)."""
    meta, decs = _fixture(name)
    fields = [f for f in meta["fields"] if f not in base.NOT_COMPARED]
    out, drop, choice, rset = [], Counter(), Counter(), Counter()
    for d in decs:
        why, rep = _replay(d)
        if why:
            drop[why] += 1
            continue
        opp, rl, b, g, cands, ranked = rep
        obs = princess_view(opp)
        # the paths she ranks as the game scores them (``validate_paths``
        # refills the success-probability cache with the paths that reach its
        # check), then the other candidates
        by_key: dict[int, dict] = {}
        for m in list(ranked) + list(cands):
            by_key.setdefault(ps.sim_path_key(m, opp, obs), m)
        rows = [(j, r) for j, r in enumerate(d["ranked"]) if r[1] in by_key]
        drop["Java path not a sim candidate"] += len(d["ranked"]) - len(rows)
        if not rows:
            drop["no kept path a sim candidate"] += 1
            continue
        drop["compared"] += 1
        defend = _defend(d, name)
        parts = _sim_parts(d, opp, rl, b, g, [by_key[r[1]] for _, r in rows], defend=defend)
        feats = _decision_features(d, opp, rl, b)
        paths = []
        for (j, r), p in zip(rows, parts):
            java = {f: d["terms"][f][j] for f in fields}
            java["utility"] = r[2]
            sim = {f: p.get(f, base.SIM_ABSENT.get(f)) for f in java}
            path = ps.unpack_path(r[1])
            path["cls"] = path_class(by_key[r[1]], opp, b) | feats
            paths.append((java, sim, path))
        out.append((d, base._subset(d), paths))
        moved, uo, eo, ends, hexes = _context(d, opp, rl, b)
        keys = princess._order_keys(ranked, uo, eo, b, g.board_hexes, g.los_table, moved,
                                    base._anchor(d), hexes, ends, defend=defend)
        best = max(keys)
        tops = {ps.sim_path_key(m, opp, obs) for m, k in zip(ranked, keys) if k == best}
        choice["same" if d["java"]["best"] in tops else "other"] += 1
        if d.get("ranked_all") is None:
            continue
        java_set = set(d["ranked_all"])
        sim_set = {ps.sim_path_key(m, opp, obs) for m in ranked}
        rset[("same" if sim_set == java_set else "sim extra" if sim_set > java_set
              else "Java extra" if sim_set < java_set else "both")] += 1
    return out, drop, choice, rset


@lru_cache(maxsize=None)
def _measure(name: str):
    res: dict = {}
    for d, sub, paths in _paired(name)[0]:
        for f in paths[0][0]:
            rec = res.setdefault((f, sub), {"decisions": 0, "paths": 0, "bad_decisions": 0,
                                            "bad_paths": 0, "bad": set(), "first": None})
            rec["decisions"] += 1
            bad = 0
            for java, sim, path in paths:
                rec["paths"] += 1
                if sim[f] != java[f]:
                    bad += 1
                    if rec["first"] is None:
                        rec["first"] = (_ident(d), path, java[f], sim[f])
            rec["bad_paths"] += bad
            if bad:
                rec["bad_decisions"] += 1
                rec["bad"].add(_ident(d))
    return res


def _check(rec: dict, status, what: str) -> None:
    assert rec["decisions"] > 0, f"{what}: nothing compared"
    if status == MATCHES:
        assert rec["bad_decisions"] == 0, (
            f"{what}: {rec['bad_decisions']} of {rec['decisions']} decisions mismatch "
            f"({rec['bad_paths']} paths); first (decision, path, Java, sim): {rec['first']}")
        return
    assert isinstance(status, Pin), (what, status)
    n, ids = status
    assert rec["bad_decisions"] == n, (
        f"{what}: {rec['bad_decisions']} of {rec['decisions']} decisions mismatch, pinned {n} "
        f"({', '.join(ids)}): re-pin after a port (MATCHES at 0), investigate a rise; "
        f"first (decision, path, Java, sim): {rec['first']}")


def _pinned(count: int, status, what: str) -> None:
    if status == MATCHES:
        assert count == 0, f"{what}: {count} differ"
    else:
        assert isinstance(status, Pin), (what, status)
        assert count == status[0], f"{what}: {count} differ, pinned {status[0]} ({', '.join(status[1])})"


# ---------------------------------------------------------------------------
# Pins (docs/experiments/2026-12-16-princess-rank-terms-terrain.md, "Results")
# ---------------------------------------------------------------------------

def _pins(by_field: dict, plain: tuple = ()) -> dict:
    """field -> (moved, unmoved); every field not named MATCHES on both."""
    out = {f: (MATCHES, MATCHES) for f in _FIELDS}
    out.update(by_field)
    return out


_FIELDS = ("successProbability", "fallMod", "damageExpectedPath", "myAttackFiring", "myAttackPhysical",
           "rlEnemyFire", "rlEnemyPhys", "damageExpectedTotal", "braveryMod", "closestEnemyDistance",
           "aggressionMod", "closeRangeIncentive", "rlClosePremium", "rlCloseProximity", "rlMelee", "rlSquareUp",
           "mutualSupportMod", "movementMod", "rlCrowding", "facingMod", "rlSelfPres", "sprintExposurePenalty",
           "positionQuality", "rlHeatSinkBoost", "positionHoldMod", "combatPosture", "rlAerospace", "rlOffBoard",
           "rlMoveDiscount", "rlTerrainDiscount", "rlConcealment", "rlConcealmentEdge", "rlPartialCover",
           "rlHeatSinkHex", "rlCurDist", "utility")

# Water (BattleForce 2). The water estimates are ported (T-334: the entry
# roll forgiven in the success probability, upstream's water hazard; T-351:
# its jump branch; docs/experiments/2026-12-16-port-water-terms.md): what is
# left are single decisions: T-410 (bridge ends), T-451 (the unmoved
# enemy's end set off the bridge), T-452 (moved threat), T-453 (one path /
# one position / one roll), T-481 (two rolls from the bridge deck). Posture
# (T-330) and hold credit (T-331) are ported: the replay scores under the
# set's replayed posture (``_defend``); her hold quality is off only where a
# term it reads is (the damage she takes).
_W_TOTAL = ("T-410", "T-451", "T-452")
_W_ALL = _W_TOTAL + ("T-453", "T-481")
_D_TOTAL = ("T-038", "T-213", "T-451", "T-453", "T-541")
_D_ALL = _D_TOTAL + ("T-480", "T-521", "T-570")
STATUS_BY_SET: dict[str, dict[str, tuple]] = {
    "water": _pins({
        "successProbability": (PIN(3, "T-453", "T-481"), MATCHES),
        "fallMod": (PIN(3, "T-453", "T-481"), MATCHES),
        "myAttackFiring": (MATCHES, PIN(2, "T-451")),
        "rlEnemyFire": (MATCHES, PIN(2, "T-451")),
        "rlEnemyPhys": (PIN(4, "T-452"), PIN(4, "T-410", "T-451")),
        "damageExpectedTotal": (PIN(4, "T-452"), PIN(4, "T-410", "T-451")),
        "braveryMod": (PIN(7, "T-452", "T-453", "T-481"), PIN(4, "T-410", "T-451")),
        "closestEnemyDistance": (PIN(1, "T-453"), MATCHES),
        "closeRangeIncentive": (PIN(1, "T-453"), MATCHES),
        "rlCloseProximity": (PIN(1, "T-453"), MATCHES),
        "rlMoveDiscount": (PIN(1, "T-453"), MATCHES),
        "positionQuality": (PIN(1, "T-452"), PIN(1, "T-451")),
        "utility": (PIN(7, "T-452", "T-453", "T-481"), PIN(4, "T-410", "T-451")),
    }),
    # Downtown. Her search's building steps are Java's (T-454 ported:
    # docs/experiments/2026-12-16-port-success-probability.md); her start on a
    # roof is seated as Java's search starts it (``_seat``, T-520: the stored
    # elevation is after her move); T-521: the Locust's routes beside an RL
    # unit inside a building (2 decisions, and s4 r9's terms);
    # T-570: the replay seats a prone RL unit Java has inside a building on
    # its roof (Locust seed 8, 5 decisions);
    # T-038: the building hazard (unported); T-213: her physical choice with
    # the RL unit in a building (absolute levels); T-541: the RL unit's
    # threat with it inside a building and her path's end in one; T-451: the unmoved enemy's
    # end set; T-480: one decision whose replayed posture lacks rounds the set
    # did not store. The pool's water terms are ported (T-334 / T-351)
    "downtown": _pins({
        "successProbability": (PIN(4, "T-521", "T-570"), PIN(3, "T-570")),
        "fallMod": (PIN(4, "T-521", "T-570"), PIN(3, "T-570")),
        "damageExpectedPath": (PIN(40, "T-038", "T-453"), PIN(33, "T-038", "T-521")),
        "myAttackFiring": (PIN(1, "T-453"), PIN(19, "T-451")),
        "myAttackPhysical": (PIN(13, "T-213"), MATCHES),
        "rlEnemyFire": (PIN(1, "T-453"), PIN(10, "T-451")),
        "rlEnemyPhys": (PIN(3, "T-541"), PIN(40, "T-451")),
        "damageExpectedTotal": (PIN(41, *_D_TOTAL), PIN(71, *_D_TOTAL, "T-521")),
        "braveryMod": (PIN(50, *_D_TOTAL, "T-521", "T-570"), PIN(74, *_D_TOTAL, "T-521")),
        "aggressionMod": (MATCHES, PIN(1, "T-480")),
        "combatPosture": (MATCHES, PIN(1, "T-480")),
        "positionQuality": (PIN(8, "T-038", "T-213"), PIN(22, "T-038", "T-451")),
        "positionHoldMod": (PIN(1, "T-038", "T-213"), MATCHES),
        "utility": (PIN(50, *_D_ALL), PIN(78, *_D_ALL)),
    }),
    # Sprint on (Woodland): her unit paths hold no sprint (both sides stay at
    # run MP), so the sprint terms show on her long-range list (test_long_range_list_terms).
    # T-079: Locust seed 5 round 2's divided line, as in the open set; T-451:
    # one unmoved end set
    "sprint": _pins({
        "myAttackFiring": (PIN(1, "T-079"), PIN(1, "T-451")),
        "rlEnemyPhys": (MATCHES, PIN(1, "T-451")),
        "damageExpectedTotal": (MATCHES, PIN(1, "T-451")),
        "braveryMod": (PIN(1, "T-079"), PIN(1, "T-451")),
        "positionQuality": (MATCHES, PIN(1, "T-451")),
        "utility": (PIN(1, "T-079"), PIN(1, "T-451")),
    }),
}

# What each replay compares, and what it leaves out by reason ("Java path not
# a sim candidate": kept paths; candidate-path gaps on water / building boards,
# sim-status "Princess's candidate paths")
FILTER: dict[str, dict] = {
    "water": {"compared": 856, "not Engaged": 89, "fell (stored state is after her move)": 19,
              "her unit already moved": 16, "stale list": 10, "Java path not a sim candidate": 88},
    "downtown": {"compared": 723, "not Engaged": 365, "a building fell (line-of-sight table not rebuilt)": 28,
                 "fell (stored state is after her move)": 15, "stale list": 14, "her unit already moved": 8,
                 "Java path not a sim candidate": 15},
    "sprint": {"compared": 551, "not Engaged": 87, "stale list": 4, "her unit already moved": 4,
               "fell (stored state is after her move)": 3, "Java path not a sim candidate": 16},
}
# Java's pick among the sim's best keys (decisions that differ)
CHOICE: dict[str, object] = {"water": PIN(4, *_W_ALL), "downtown": PIN(19, *_D_ALL),
                             "sprint": PIN(2, "T-079", "T-451")}
# The ranked set (validatePaths) against Java's: the candidate-path gaps of
# water boards (T-334's forgiveness, which reaches the PSR tolerance, took
# "Java extra" from 42 to 4)
RANKED_SET: dict[str, Counter] = {
    "water": Counter({"same": 811, "Java extra": 4, "sim extra": 36, "both": 5}),
    # the collapse check (T-338) is not separated here; T-454's routes (ported)
    # took "same" from 453 to 666 (T-570: Locust s8 r35 "sim extra"); T-520's
    # seating compares one more decision
    "downtown": Counter({"same": 666, "both": 23, "Java extra": 13, "sim extra": 21}),
    "sprint": Counter({"same": 548, "both": 3}),
}


def _status(name: str, field: str, subset: str):
    return STATUS_BY_SET[name][field][SUBSETS.index(subset)]


def _params():
    return [(n, f, s) for n in FIXTURES for f in STATUS_BY_SET.get(n, {}) for s in SUBSETS]


@pytest.mark.parametrize("name,field,subset", _params())
def test_term(name, field, subset):
    """One term (or input) of her score on one subset of one fixture, against
    Java: exact where ``MATCHES``, off on exactly the pinned number of
    decisions where ``PIN``."""
    _check(_measure(name).get((field, subset), {"decisions": 0}), _status(name, field, subset),
           f"{name}:{field}[{subset}]")


@pytest.mark.parametrize("name", list(FIXTURES))
class TestDecisions:
    def test_every_field_has_a_status(self, name):
        meta, _ = _fixture(name)
        fields = {f for f in meta["fields"] if f not in base.NOT_COMPARED} | {"utility"}
        assert set(STATUS_BY_SET[name]) == fields
        assert {f for f, _s in _measure(name)} == fields

    def test_filter(self, name):
        """What the replay compares, and what it leaves out by reason."""
        assert dict(_paired(name)[1]) == FILTER[name]

    def test_choice(self, name):
        """Java's pick among the sim's best paths (rank, hexes, expected
        damage; the tie-break is T-335's)."""
        _pinned(_paired(name)[2]["other"], CHOICE[name], f"{name}: her pick")

    def test_ranked_set(self, name):
        """The paths she ranks (``validatePaths``: range, the collapse check,
        the PSR tolerance) against Java's whole ranked set, as packed
        records."""
        assert _paired(name)[3] == RANKED_SET[name]


# The posture replay (T-330, ``base.test_posture_replay``) per set: decisions
# by the replayed posture, and those whose replayed resolver is not Java's
# (history, last answer or posture). T-480: Downtown Preta seeds 2 / 8, whose
# games lack the decisions of rounds Java's resolver read (2: round 32; 8:
# rounds 33-35), so the window holds fewer readings
POSTURE_REPLAYED = {"water": Counter({"DEFEND": 500, "ATTACK": 490}),
                    "downtown": Counter({"ATTACK": 747, "DEFEND": 406}),
                    "sprint": Counter({"ATTACK": 342, "DEFEND": 307})}
POSTURE_OFF = {"water": MATCHES, "downtown": PIN(6, "T-480"), "sprint": MATCHES}


@pytest.mark.parametrize("name", list(FIXTURES))
def test_posture_replay(name):
    """The sim's resolver replayed over each stored game holds Java's
    closing-window history, last answer and posture after each decision, and
    its centroid is Java's, but on the pinned decisions."""
    from megamek_gym.sim.princess_posture import centroid
    rep = _replayed_postures(name)
    n, off = Counter(), 0
    for d in _fixture(name)[1]:
        p, res = d["posture"], rep[_ident(d)]
        if p["centroid"] is not None:
            assert centroid([tuple(c) for c in p["own"]]) == tuple(p["centroid"]), _ident(d)
        off += not (res.history == dict(p["hist"]) and f"{res.resolved_round}:{res.posture}" == p["last"]
                    and res.posture == p["posture"])
        n[res.posture] += 1
    assert n == POSTURE_REPLAYED[name]
    _pinned(off, POSTURE_OFF[name], f"{name}: replayed posture")


def test_report(capsys):
    """The entry's table: per fixture, field and subset, decisions and paths
    compared and mismatching (``pytest -s`` prints it)."""
    with capsys.disabled():
        for name in FIXTURES:
            res = _measure(name)
            out, drop, choice, rset = _paired(name)
            print(f"\n{name}: {dict(drop)} pick {dict(choice)} ranked set {dict(rset)}")
            for (f, s), r in sorted(res.items()):
                st = STATUS_BY_SET.get(name, {}).get(f)
                st = st[SUBSETS.index(s)] if st else None
                tag = st if isinstance(st, str) or st is None else f"PIN {st[0]} " + ",".join(st[1])
                print(f"  {f:22s} {s:8s} {r['bad_decisions']:4d}/{r['decisions']:<4d} decisions "
                      f"{r['bad_paths']:6d}/{r['paths']:<6d} paths  {tag}  {r['first'] if r['bad'] else ''}")


# ---------------------------------------------------------------------------
# T-338: the heat map's hot spot; the long-range search; T-336: the
# facing-5 potential locations
# ---------------------------------------------------------------------------

# Per fixture: decisions with a logged friendly heat map, ``same`` / ``other``
# hot spot from the logged map, and ``tied`` (several entries at the top rating,
# the only place the hot spot's distance bound acts). Every one is Java's since
# the bound is the distance (2026-12-16-port-small-terrain-terms; 5 / 5 / 1 tied
# decisions differed under base's direction bound)
HOT_SPOT: dict[str, Counter] = {
    "water": Counter({"no map": 445, "same": 536, "same, tied": 9}),
    "downtown": Counter({"no map": 334, "same": 810, "same, tied": 9}),
    "sprint": Counter({"no map": 286, "same": 354, "same, tied": 9}),
}


@pytest.mark.parametrize("name", list(FIXTURES))
def test_hot_spot(name):
    """``HeatMap.getHotSpot(her hex, true)`` from the map Java logged at the
    decision (``test_princess_herding._map``): the sim's
    (``princess_heatmap.FriendlyHeatMap.hot_spot``: upstream's bound, the
    distance, HeatMap.java:391-400; base's was the direction) against the
    anchor Java logged. They could differ only where several entries share
    the top rating."""
    th = base._helpers()[1]
    n = Counter()
    for d in _fixture(name)[1]:
        st = d.get("hm")
        if not st or not st["activity"]:
            n["no map"] += 1
            continue
        hm = th._map(st)
        rated = [hm.rating(k) for k, w in hm.activity.items() if w > 0]
        tied = bool(rated) and rated.count(max(rated)) > 1
        a = hm.hot_spot((d["opp"]["x"], d["opp"]["y"]))
        same = a == (tuple(st["anchor"]) if st["anchor"] else None)
        if not same:
            assert tied, _ident(d)
        n[("same" if same else "other") + (", tied" if tied else "")] += 1
    assert n == HOT_SPOT[name], dict(n)


def _walk(steps: str, x: int, y: int, facing: int, board) -> list[tuple[int, int]]:
    """The hexes a Java step string enters from (x, y, facing)."""
    out, i = [], 0
    while i < len(steps):
        c = steps[i]
        if c == "<":
            i = steps.index(">", i) + 1
            continue
        i += 1
        if c == "L":
            facing = (facing + 5) % 6
        elif c == "R":
            facing = (facing + 1) % 6
        elif c in "FB":
            x, y = board.neighbor_table[x][y][facing if c == "F" else (facing + 3) % 6]
            if x < 0:
                break
            out.append((x, y))
    return out


def _long_range_skip(d: dict, b, opp) -> str | None:
    """``test_princess_longrange._skip`` as reasons (here the logged search
    is her MoveToContact decision's own, not the cleared tracker's)."""
    from megamek_gym.sim import princess_longrange as lr
    c = d["lr"]["calc"]
    if d["opp"]["mp_used"] > 0:
        return "partial"
    if (opp.walk_mp, opp.run_mp, opp.jump_mp) != (d["java"]["wmp"], d["java"]["rmp"], d["java"]["jmp"]):
        return "MP not Java's"
    if opp.elevation != lr.unit_elevation(b, opp.x, opp.y):
        return "her elevation"          # seated inside a building (``_seat``)
    if (opp.x, opp.y, opp.facing, opp.prone) != (c["x"], c["y"], c["facing"], c["prone"]):
        return "search state not the observation's"
    return None


# Per fixture: the logged long-range searches by outcome. Each search runs
# from the sim's own destinations (``_sim_destinations``; Java's where the
# sim's cannot be rebuilt: "Java's dests") with the enemy where it stands
# (``RoundPaths.search_hex``); ``wades``: Java's ground path steps into water.
# Every search compared is exact (ported, 2026-12-16-port-small-terrain-terms: with a leg's armor gone the
# ground search never steps into water, ``underwaterLegBreachCheck``,
# DestructionAwareDestinationPathfinder.java:281-283, :359-367).
LONG_RANGE: dict[str, Counter] = {
    "water": Counter({"Java's dests": 15, "closest same": 100, "ground none": 1,
                      "ground same": 99, "jump same": 21, "skipped: partial": 4}),
    "downtown": Counter({"Java's dests": 29, "closest same": 369, "ground none": 77, "ground same": 292,
                         "jump same": 65, "skipped: her elevation": 2, "skipped: partial": 5,
                         "skipped: search state not the observation's": 1}),
    "sprint": Counter({"Java's dests": 3, "closest same": 88, "ground none": 19, "ground same": 69,
                       "jump same": 10, "skipped: partial": 1}),
    "open": Counter({"Java's dests": 80, "closest same": 81, "ground none": 3, "ground same": 78,
                     "jump same": 16, "skipped: partial": 2}),
    "bf2": Counter({"Java's dests": 33, "closest same": 34, "ground same": 34, "jump same": 19}),
}


@pytest.mark.parametrize("name", list(DEST_FIXTURES))
def test_long_range_search(name):
    """``updateLongRangePaths`` on every logged search: both
    ``DestructionAwareDestinationPathfinder`` paths (``find_path``), step by
    step, with their costs and the closest destination, against Java's.
    Upstream charges every non-jump water step max(0, run - walk) + (1 or
    3) (ported, 2026-12-16-port-longrange-destinations); a ground path that
    differs is counted apart when it wades on at least one side."""
    import tests.test_princess_longrange as lrt
    from megamek_gym.sim import princess_longrange as lr
    history = _end_phases(name)
    n = Counter()
    for d in _dest_fixture(name):
        c = (d.get("lr") or {}).get("calc")
        if not c:
            continue
        b = lrt._board_for(d)
        opp, rl = lrt._units(d)
        _seat(d, opp, rl, b)
        skip = _long_range_skip(d, b, opp)
        if skip:
            n["skipped: " + skip] += 1
            continue
        why, dests = _sim_destinations(d, b, opp, rl, history)
        if why:
            dests = [tuple(h) for h in c["dests"]]
            n["Java's dests"] += 1
        if not dests:
            n["no destination"] += 1
            continue
        dmg = princess._sum_weapon_damage(princess_view(opp), 1)
        closest = lr.closest_coords(dests, opp, b, dmg)
        n["closest " + ("same" if closest == (tuple(c["closest"]) if c["closest"] else None) else "other")] += 1
        for kind, jump in (("ground", False), ("jump", True)):
            j = c[kind]
            got = lr.find_path(opp, b, dests, (rl.x, rl.y), dmg, jump=jump, sprint=_sprint(d))
            if j is None and got is None:
                if not jump:
                    n["ground none"] += 1
                continue
            same = j is not None and got is not None and (
                (got.steps, got.mp, got.hexes, got.leveling_cost, got.additional_cost, got.elevation,
                 [list(h) for h in got.to_level], list(got.destination))
                == (j["path"][9].replace("<CLIMB_MODE_ON>", "")[1 if jump else 0:], j["path"][3],
                    j["path"][4], j["leveling"], j["additional"], j["elevation"], j["to_level"], j["dest"]))
            tag = f"{kind} {'same' if same else 'other'}"
            if not jump and j is not None and not same:
                hexes = _walk(j["path"][9], opp.x, opp.y, opp.facing, b)
                if any(b._depth[x][y] > 0 for x, y in hexes):
                    tag += ", wades"
            n[tag] += 1
    assert n == LONG_RANGE[name], str(sorted(n.items()))


# ---------------------------------------------------------------------------
# Her long-range destinations (ported, 2026-12-16-port-longrange-destinations): every logged search, its destination
# set against the sim's, element by element in Java's HashSet order
# ---------------------------------------------------------------------------

def _end_phases(name: str) -> dict:
    """Per game, the RL unit at each end phase as Java's Princess tracked it
    in her enemy heat map (``Princess.updateEnemyHeatMaps``,
    Princess.java:6131): ``round -> (hex or None, walk MP, jump MP)``. The hex
    is the end-phase log's (``hm_age``: every unit's position, logged with
    her friendly map in the same ``endOfTurnProcessing``); the MP the next
    round's decision record holds (nothing changes them between the end
    phase and the next movement). A round without both is left out."""
    return end_phases_of(_dest_fixture(name))


def end_phases_of(decisions) -> dict:
    """``_end_phases`` over *decisions* (``test_princess_longrange``'s
    fixture too)."""
    hexes: dict = {}
    mps: dict = {}
    for d in decisions:
        g = (d["board"], d["unit"], d["seed"], d.get("cell"))
        rid = d["rl"]["id"]
        for a in d.get("hm_age") or []:
            pos = next(((u[1], u[2]) for u in a["units"] if u[0] == rid), None)
            hexes.setdefault(g, {})[a["round"]] = pos
        mps.setdefault(g, {}).setdefault(d["round"], (d["rl"]["mp_walk"], d["rl"]["mp_jump"]))
    out = {}
    for g, h in hexes.items():
        m = mps.get(g, {})
        out[g] = {r: (pos, *m[r + 1]) for r, pos in h.items() if r + 1 in m}
    for g in mps:
        out.setdefault(g, {})
    return out


def _hot_spots(d: dict, history: dict):
    """``(why not, hot spots)``: her enemy heat map
    (``princess_heatmap.EnemyHeatMap``) after the end phases before the
    decision's round, from the game's ``_end_phases``; the weight as
    ``Game._princess_end_phase`` gives it (the RL unit's base BV)."""
    from megamek_gym.sim.princess_heatmap import EnemyHeatMap, move_weight
    from megamek_gym.sim.unit import UNIT_TEMPLATES
    ends = history[(d["board"], d["unit"], d["seed"], d.get("cell"))]
    bv = UNIT_TEMPLATES[d["rl"]["chassis"] + " " + d["rl"]["model"]].bv
    hm = EnemyHeatMap()
    for r in range(1, d["round"]):
        if r not in ends:
            return "no end-phase record", None
        pos, walk, jump = ends[r]
        hm.end_phase({"rl": None if pos is None else (pos, move_weight(bv, walk, jump))})
    return None, hm.hot_spots()


def _sim_destinations(d: dict, b, opp, rl, history: dict):
    """The sim's destinations of the logged search: ``(why not, dests)``.
    Under ``MoveToContact`` ``princess_longrange.contact_destinations``
    (hot spots, else the far edge), else the enemy's hex and ring where it
    stands at the search (``RoundPaths.search_hex``)."""
    from megamek_gym.sim import princess_longrange as lr
    if d["lr"]["calc"]["behavior"] != "MoveToContact":
        return None, lr.destinations([(rl.x, rl.y)])
    why, hs = _hot_spots(d, history)
    if why:
        return why, None
    dmg = princess._sum_weapon_damage(princess_view(opp), 1)
    return None, lr.contact_destinations(opp, b, hs, dmg)


# Per fixture: the logged searches by outcome ("same": the sim's destination
# list equals Java's, order included). A MoveToContact search needs the RL
# unit at every end phase before it (the open-board sets carry no end-phase
# log: their round-1 searches only, an empty map, so the far edge).
_SKIP = "MoveToContact: skipped: no end-phase record"
DESTINATIONS: dict[str, Counter] = {
    "water": Counter({"Engaged: same": 1, "MoveToContact: same": 88, _SKIP: 15}),
    "downtown": Counter({"MoveToContact: same": 348, _SKIP: 29}),
    "sprint": Counter({"MoveToContact: same": 86, _SKIP: 3}),
    "open": Counter({"MoveToContact: same": 1, _SKIP: 82}),
    "bf2": Counter({"MoveToContact: same": 1, _SKIP: 33}),
}


@pytest.mark.parametrize("name", list(DEST_FIXTURES))
def test_long_range_destinations(name):
    """``updateLongRangePaths``'s destination set (PathEnumerator.java:
    479-531) on every logged search: the tracker's behaviour at the paths'
    first use (``getLongRangePathsFor``, :716-729, built lazily since the
    upstream merge) picks the branch; under ``MoveToContact`` (her
    ``rankPaths`` override, PathRanker.java:244-245, comes before the first
    use) the enemy heat map's hot spots, without any the far edge's hexes
    in her board cluster; else the enemy's hex and ring."""
    import tests.test_princess_longrange as lrt
    history = _end_phases(name)
    n = Counter()
    for d in _dest_fixture(name):
        c = (d.get("lr") or {}).get("calc")
        if not c:
            continue
        b = lrt._board_for(d)
        opp, rl = lrt._units(d)
        opp.x, opp.y, opp.facing = c["x"], c["y"], c["facing"]
        why, dests = _sim_destinations(d, b, opp, rl, history)
        if why:
            n[f"{c['behavior']}: skipped: {why}"] += 1
            continue
        same = dests == [tuple(h) for h in c["dests"]]
        n[f"{c['behavior']}: {'same' if same else 'other'}"] += 1
    assert n == DESTINATIONS[name], dict(n)


# T-336: the unmoved RL unit's potential end positions facing 5 (upstream's
# ``getEntitiesWithLocation`` loops facings 0..5, base 0..4). Per fixture
# (the existing open and BattleForce 2 sets too): unmoved decisions compared,
# those whose Java end set holds facing 5, and those whose flank-kick term
# (``rlEnemyPhys`` on an unmoved enemy) would move off Java's on some kept
# path without the sim's facing-5 ends.
FACING5: dict[str, Counter] = {
    "open": Counter({"unmoved": 404, "java ends with facing 5": 399, "flank kick on a kept path": 283,
                     "off without facing 5": 24}),
    "bf2": Counter({"unmoved": 100, "java ends with facing 5": 94, "flank kick on a kept path": 67,
                    "off without facing 5": 14}),
    "water": Counter({"unmoved": 365, "java ends with facing 5": 341, "flank kick on a kept path": 277,
                      "off without facing 5": 30, "flank kick off Java's": 3}),
    "downtown": Counter({"unmoved": 495, "java ends with facing 5": 495, "flank kick on a kept path": 177,
                         "off without facing 5": 12, "flank kick off Java's": 40}),
    "sprint": Counter({"unmoved": 230, "java ends with facing 5": 224, "flank kick on a kept path": 180,
                       "off without facing 5": 22, "flank kick off Java's": 1}),
}


def _facing5_paired(name: str):
    if name in FIXTURES:
        return _paired(name)[0], _replay, _sim_parts
    def sim_parts(d, opp, rl, b, g, moves, ends_filter=None):
        return _sim_parts(dict(d, sprint=False, bstate=None), opp, rl, b, g, moves, ends_filter)
    def replay(d):
        why, rep = base._replay(d)
        if why:
            return why, None
        opp, rl, g, cands, ranked = rep
        return None, (opp, rl, g.board, g, cands, ranked)
    return base._paired(name)[0], replay, sim_parts


@pytest.mark.parametrize("name", list(FIXTURES) + ["open", "bf2"])
def test_flank_kick_reads_facing_5(name):
    """The sim's potential end positions hold facing 5 (equal to Java's set
    where ``test_enemy_potential_end_positions`` compares them), and the
    flank-kick term reads them: dropping the facing-5 ends moves the term off
    Java's on the pinned decisions, so T-336's alignment is proved by the
    term itself (``rlEnemyPhys`` unmoved: ``MATCHES`` in every set)."""
    paired, replay, sim_parts = _facing5_paired(name)
    n = Counter()
    for d, sub, paths in paired:
        if sub != "unmoved":
            continue
        n["unmoved"] += 1
        if d.get("enemy_ends") and any(f == 5 for _x, _y, f in d["enemy_ends"]):
            n["java ends with facing 5"] += 1
        if not any(java["rlEnemyPhys"] for java, _s, _p in paths):
            continue
        if not all(sim["rlEnemyPhys"] == java["rlEnemyPhys"] for java, sim, _p in paths):
            # off Java's for its own pinned cause (the end sets differ: T-410, T-451)
            n["flank kick off Java's"] += 1
            continue
        n["flank kick on a kept path"] += 1
        _why, (opp, rl, b, g, cands, _ranked) = replay(d)
        obs = princess_view(opp)
        by_key = {}
        for m in cands:
            by_key.setdefault(ps.sim_path_key(m, opp, obs), m)
        moves = [by_key[r[1]] for r in d["ranked"] if r[1] in by_key]
        cut = sim_parts(d, opp, rl, b, g, moves, ends_filter=lambda e: e[2] != 5)
        if any(p["rlEnemyPhys"] != java["rlEnemyPhys"] for p, (java, _s, _p) in zip(cut, paths)):
            n["off without facing 5"] += 1
    assert n == FACING5[name], dict(n)


# ---------------------------------------------------------------------------
# Where a pinned term mismatches, its owner's cause is active
# ---------------------------------------------------------------------------

# fixture -> field -> (path classes, at least one of which a mismatching path
# carries; {decision: owner} of the mismatches outside those classes). Fields
# not named here (but the utility) mismatch nowhere.
_WATER_T410 = {("BattleForce", "Jenner", 3, 7, 0): "T-410", ("BattleForce", "Jenner", 3, 8, 0): "T-410"}
_WATER_T441 = {("BattleForce", "Hunchback", 4, 2, 0): "T-451",
               ("BattleForce", "Locust", 3, 6, 0, "start 2,1"): "T-451"}
_WATER_T442 = {("BattleForce", "Hunchback", 1, 4, 0, "start 2,1"): "T-452", ("BattleForce", "Preta", 2, 5, 0): "T-452",
               ("BattleForce", "Preta", 7, 13, 0): "T-452", ("BattleForce", "Preta", 7, 16, 0): "T-452"}
_WATER_T443_PSR = {("BattleForce", "Preta", 5, 5, 0, "start 2,1"): "T-453",
                   ("BattleForce", "Locust", 6, 4, 0): "T-481"}
_WATER_T443_POS = {("BattleForce", "Jenner", 4, 12, 0, "start 2,1"): "T-453"}
# the Downtown decision whose replayed posture misses rounds the set lacks
_DOWN_T480 = {("Downtown", "Preta", 8, 37, 0): "T-480"}
# a field whose every path is its owners' (no narrower class shown yet: its
# pin is the whole check)
ANY = (("*",), {})
_DOWN_T443 = {("Downtown", "Hunchback", 0, 23, 0): "T-453"}
# the RL Locust inside a building (elevation 0), her path's end in the
# building next to it: her end elevation read as the roof (T-541)
_DOWN_T541 = {("Downtown", "Locust", 4, 6, 0): "T-541", ("Downtown", "Locust", 5, 6, 0): "T-541",
              ("Downtown", "Locust", 5, 7, 0): "T-541"}
# her success probability: routes beside the RL unit inside a building
# (T-521), a prone RL unit inside seated on the roof (T-570)
_DOWN_PSR = {("Downtown", "Locust", 4, 6, 0): "T-521", ("Downtown", "Locust", 5, 6, 0): "T-521",
             **{("Downtown", "Locust", 8, r, 0): "T-570" for r in range(35, 40)}}
CAUSES: dict[str, dict[str, tuple]] = {
    "water": {
        "successProbability": ((), {**_WATER_T443_PSR, **_WATER_T443_POS}),
        "fallMod": ((), {**_WATER_T443_PSR, **_WATER_T443_POS}),
        "myAttackFiring": ((), _WATER_T441),
        "rlEnemyFire": ((), _WATER_T441),
        "rlEnemyPhys": ((), {**_WATER_T410, **_WATER_T441, **_WATER_T442}),
        "damageExpectedTotal": ((), {**_WATER_T410, **_WATER_T441, **_WATER_T442}),
        "braveryMod": ((), {**_WATER_T410, **_WATER_T441, **_WATER_T442, **_WATER_T443_PSR,
                            **_WATER_T443_POS}),
        "closestEnemyDistance": ((), _WATER_T443_POS),
        "closeRangeIncentive": ((), _WATER_T443_POS),
        "rlCloseProximity": ((), _WATER_T443_POS),
        "rlMoveDiscount": ((), _WATER_T443_POS),
        # her hold quality reads the success probability and the damage she takes
        "positionQuality": ((), {**_WATER_T441, **_WATER_T442}),
    },
    "downtown": {
        "successProbability": ((), _DOWN_PSR),
        "fallMod": ((), _DOWN_PSR),
        "damageExpectedPath": (("building", "building start"),
                               {("Downtown", "Locust", 4, 6, 0): "T-453"}),
        "myAttackFiring": (("d:ends differ",), _DOWN_T443),
        "rlEnemyFire": (("d:ends differ",), _DOWN_T443),
        "myAttackPhysical": (("d:rl in building",), {}),
        "rlEnemyPhys": (("d:ends differ",), _DOWN_T541),
        "damageExpectedTotal": ANY,
        "braveryMod": ANY,
        "positionQuality": ANY,
        "positionHoldMod": ANY,
        "aggressionMod": ((), _DOWN_T480),
        "combatPosture": ((), _DOWN_T480),
    },
    "sprint": {
        "myAttackFiring": (("d:ends differ",), {("Woodland", "Locust", 5, 2, 0): "T-079"}),
        "braveryMod": (("d:ends differ",), {("Woodland", "Locust", 5, 2, 0): "T-079"}),
        "rlEnemyPhys": (("d:ends differ",), {}),
        "damageExpectedTotal": (("d:ends differ",), {}),
        "positionQuality": (("d:ends differ",), {}),
    },
}
# the utility sums every term: no residual check of its own
NOT_RESIDUAL = ("utility",)


@pytest.mark.parametrize("name", list(FIXTURES))
def test_mismatches_only_where_their_cause_acts(name):
    """Every mismatching kept path of a pinned term carries one of the
    path classes its owner's rule reads (``path_class``: water entered or
    stood in for T-334 / T-351, a building for T-038 /
    T-338), or belongs to a decision named with its own to-do."""
    causes = CAUSES[name]
    seen = Counter()
    for d, sub, paths in _paired(name)[0]:
        for java, sim, path in paths:
            for f in java:
                if f in NOT_RESIDUAL or sim[f] == java[f]:
                    continue
                assert f in causes, (name, f, _ident(d), path)
                classes, known = causes[f]
                if classes == ANY[0] or path["cls"] & set(classes):
                    seen[f] += 1
                    continue
                assert _ident(d) in known, (name, f, _ident(d), path, java[f], sim[f])
                seen[(f, known[_ident(d)])] += 1
    for f, (classes, known) in causes.items():
        assert classes == () or seen[f] > 0, (name, f, "no mismatch in its classes: drop them")


# ---------------------------------------------------------------------------
# Her long-range list (MoveToContact decisions): sprint paths are ranked only
# there (her unit paths stay at run MP on both sides), so the sprint terms are read here
# ---------------------------------------------------------------------------

@lru_cache(maxsize=None)
def _long_range_paired(name: str):
    """Per MoveToContact decision with a logged search, Java's kept paths
    found among the sim's long-range list built from Java's own destinations
    (``princess_longrange.find_path`` / ``long_range_list``: the decorations
    of the clipped paths, without Java's unit list), scored as
    ``_sim_parts`` scores them; and the counts of what is compared."""
    import tests.test_princess_longrange as lrt
    from megamek_gym.sim import princess_longrange as lr
    tc = base._helpers()[0]
    out, n = [], Counter()
    for d in _fixture(name)[1]:
        if d["java"]["behavior"] == "Engaged" or not d.get("lr") or not d["lr"].get("calc"):
            continue
        b = lrt._board_for(d)
        opp, rl = lrt._units(d)
        _seat(d, opp, rl, b)
        why = _long_range_skip(d, b, opp)
        dests = [tuple(h) for h in d["lr"]["calc"]["dests"]]
        if why or not dests:
            n["skipped: " + (why or "no destination")] += 1
            continue
        dmg = princess._sum_weapon_damage(princess_view(opp), 1)
        longs = [p for p in (lr.find_path(opp, b, dests, (rl.x, rl.y), dmg, jump=j, sprint=_sprint(d))
                             for j in (False, True)) if p is not None]
        res = lr.long_range_list(opp, b, longs, [], (rl.x, rl.y), None, sprint=_sprint(d))
        obs = princess_view(opp)
        by_key: dict[int, dict] = {}
        for g in res.groups:
            for m in [g[1], *g[2]]:
                if not m.get("illegal"):
                    by_key.setdefault(ps.sim_path_key(m, opp, obs), m)
        rows = [(j, r) for j, r in enumerate(d["ranked"]) if r[1] in by_key]
        n["kept paths"] += len(d["ranked"])
        n["kept paths in the sim's list"] += len(rows)
        if not rows:
            n["no kept path in the sim's list"] += 1
            continue
        n["decisions"] += 1
        g = tc._game(d["unit"], d["board"])
        parts = _sim_parts(d, opp, rl, b, g, [by_key[r[1]] for _, r in rows], defend=_defend(d, name))
        paths = []
        for (j, r), p in zip(rows, parts):
            java = {f: d["terms"][f][j] for f in d["terms"] if f not in base.NOT_COMPARED}
            sim = {f: p.get(f, base.SIM_ABSENT.get(f)) for f in java}
            path = ps.unpack_path(r[1])
            n["sprint paths" if path["type"] == "MOVE_SPRINT" else "other paths"] += 1
            paths.append((java, sim, path))
        out.append((d, paths))
    return out, n


# Per fixture: what the long-range replay compares, and per field the
# decisions with a mismatching kept path, by path kind (sprint / other).
# Fields not named match on every compared path.
def _lr(off: dict, owners: dict) -> dict:
    """``{(field, kind): (decisions off, owners)}``; owners by field."""
    return {(f, k): (v, owners[f]) for (f, k), v in off.items()}


# T-456: the list's other single-decision residuals (distance, closing, fire;
# the list is built from Java's own destinations; on Downtown her current
# distance, rlCurDist, and with it the DEFEND gate); T-480: the replayed
# posture of one Downtown decision
_LR_W = {"successProbability": ("T-471",), "fallMod": ("T-471",),
         **{f: ("T-456",) for f in ("braveryMod", "closestEnemyDistance", "facingMod", "myAttackFiring",
                                    "rlMoveDiscount", "rlEnemyFire", "damageExpectedTotal", "closeRangeIncentive",
                                    "rlClosePremium", "rlCloseProximity", "rlTerrainDiscount", "rlConcealment",
                                    "rlConcealmentEdge", "rlSquareUp")}}
_LR_D = {"aggressionMod": ("T-456", "T-480"), "combatPosture": ("T-480",), "rlCurDist": ("T-456",),
         "successProbability": ("T-454",), "fallMod": ("T-454",), "damageExpectedPath": ("T-038",),
         "damageExpectedTotal": ("T-038", "T-456"), "braveryMod": ("T-038", "T-456", "T-454"),
         "closestEnemyDistance": ("T-456",), "closeRangeIncentive": ("T-456",), "rlClosePremium": ("T-456",),
         "rlCloseProximity": ("T-456",), "myAttackFiring": ("T-456",), "rlEnemyPhys": ("T-456",),
         "rlMoveDiscount": ("T-456",)}
LONG_RANGE_TERMS: dict[str, tuple[Counter, dict]] = {
    # wading cost ported: 59 more kept paths found, 8 fewer fall terms off; the
    # leg-breach water rule (2026-12-16-port-small-terrain-terms): 4 more decisions' kept paths found;
    # the water-entry forgiveness on the list too (as her unit paths): fall terms off 14 -> 9, all T-471's road rolls
    # T-520's seating (``_seat``): her two water starts compared, Locust s2 r18
    # (west cell, depth-1 water) off on its distance, fire and cover terms (T-456)
    "water": (Counter({"kept paths": 4094, "kept paths in the sim's list": 2151, "decisions": 98,
                       "other paths": 2151, "no kept path in the sim's list": 1, "skipped: partial": 4}),
              _lr({("braveryMod", "other"): 2, ("closestEnemyDistance", "other"): 2, ("facingMod", "other"): 1,
                   ("fallMod", "other"): 9, ("myAttackFiring", "other"): 2, ("rlMoveDiscount", "other"): 2,
                   ("successProbability", "other"): 9, ("rlEnemyFire", "other"): 1,
                   ("damageExpectedTotal", "other"): 1, ("closeRangeIncentive", "other"): 1,
                   ("rlClosePremium", "other"): 1, ("rlCloseProximity", "other"): 1, ("rlTerrainDiscount", "other"): 1,
                   ("rlConcealment", "other"): 1, ("rlConcealmentEdge", "other"): 1, ("rlSquareUp", "other"): 1},
                  _LR_W)),
    "downtown": (Counter({"kept paths": 12428, "kept paths in the sim's list": 1948,
                          "no kept path in the sim's list": 109, "decisions": 260, "other paths": 1948,
                          "skipped: partial": 5, "skipped: her elevation": 2,
                          "skipped: search state not the observation's": 1}),
                 _lr({("aggressionMod", "other"): 9, ("braveryMod", "other"): 7, ("closeRangeIncentive", "other"): 8,
                      ("closestEnemyDistance", "other"): 9, ("combatPosture", "other"): 1,
                      ("damageExpectedPath", "other"): 3, ("damageExpectedTotal", "other"): 7, ("fallMod", "other"): 16,
                      ("myAttackFiring", "other"): 1, ("rlClosePremium", "other"): 2,
                      ("rlCloseProximity", "other"): 8, ("rlCurDist", "other"): 8, ("rlEnemyPhys", "other"): 4,
                      ("rlMoveDiscount", "other"): 1, ("successProbability", "other"): 16}, _LR_D)),
    # the exposure penalty (ported, 2026-12-16-port-small-terrain-terms: -250
    # on 57 of the 60 decisions with a kept sprint path, 1,295 of 1,303 paths)
    # and a sprint's own damage (0) are Java's; nothing off
    "sprint": (Counter({"kept paths": 3756, "kept paths in the sim's list": 2908, "decisions": 69,
                        "other paths": 1605, "sprint paths": 1303, "no kept path in the sim's list": 19,
                        "skipped: partial": 1}),
               _lr({}, {})),
}


@pytest.mark.parametrize("name", list(FIXTURES))
def test_long_range_list_terms(name):
    """The terms of Java's kept paths on her long-range list, sprint paths
    included (Java pays -250 on a sprint that ends within an enemy's weapon
    range, ``calculateSprintExposurePenalty``, and counts no own damage for
    it: ``princess.sprint_exposure_penalty``, ``sprint_forfeits_attacks``).
    Pins per (field, path kind) the decisions off."""
    out, n = _long_range_paired(name)
    off = Counter()
    for d, paths in out:
        seen = set()
        for java, sim, path in paths:
            kind = "sprint" if path["type"] == "MOVE_SPRINT" else "other"
            for f in java:
                if sim[f] != java[f] and (f, kind) not in seen:
                    seen.add((f, kind))
                    off[(f, kind)] += 1
    want_n, want_off = LONG_RANGE_TERMS[name]
    assert n == want_n, dict(n)
    assert dict(off) == {k: v[0] for k, v in want_off.items()}, dict(off)
