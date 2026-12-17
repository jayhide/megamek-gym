"""Java's verdict on the RL list's sim-only moves on the paved boards (no JVM).

``tests/data/rl_list_legality.json.gz`` (``tools/validation/path_legality.py``)
holds every state of the Java state corpus (megamek ``ce1c938d5f`` and
``4df46c5cb8`` sets) in which the sim's RL list offers a variant Java's does
not, in mechanisms ``M-superset``, ``M-bridge-entry`` and ``M-deck``
(``tests/sim_validation/corpus.py``), with every such move the sim offered
(end state, MP, hexes, path, backward mask) and Java's verdict on that exact
path, judged by Java's own rules engine on the same state
(``megamek.client.bot.rl.RLPathJudge``, megamek branch ``rl-path-judge``:
``MovePath.isMoveLegal`` and the server's step rule; MP, end state and the
piloting rolls' success probability).

Verdicts (2026-11-30, sim ``4365e0f``): 13,321 legal (end state, MP, hexes,
path and probability Java's), 1,975 illegal in two causes:

* run into water (``M-superset``, 1,239): the path's last hex step enters a
  water hex (not pavement, not the first step) above walk MP: Java refuses a
  run into water (MoveStep.java:692-706 run prohibited, :2137 / :2630 the
  step MOVE_ILLEGAL; also isMovementPossible :3456-3475). No legal step
  sequence reaches any of those (hex, facing) (exhaustive search).
* deck to water (``M-bridge-entry`` 129, ``M-deck`` 607): a step from the
  bridge deck of BattleForce 2 (2,6) into the water ahead, (2,5) or (2,7):
  Java's ``Entity.calcElevation`` (Entity.java:2388-2407) leaves the unit at
  elevation 0 in the water hex and ``isElevationValid`` refuses it
  (MoveStep.java:3726).

What is pinned: every judged move the sim still offers is counted by verdict
and cause (``PINNED``); a legal one must keep Java's success probability.  A
total is changed by hand in the commit that changes the sim's list (a fix of
either cause lowers the illegal totals; former backlog rows "RL list: no run into
water" and "RL list: no step off the BattleForce 2 deck into the water"), never
re-pinned to pass.  A sim-only move the sim starts offering in these states is
not judged here: re-run the tool.
"""
from __future__ import annotations

import copy
import gzip
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path

import pytest

from megamek_gym.sim.movement import enumerate_moves
from megamek_gym.sim.unit import UNIT_TEMPLATES
from tests.sim_validation import corpus as C

FIXTURE = Path(__file__).parent / "data" / "rl_list_legality.json.gz"

pytestmark = pytest.mark.skipif(
    not FIXTURE.exists() or not (C.REPO.parent / "megamek").exists() and not (C.REPO / "megamek").exists(),
    reason="fixture or the megamek board files are missing")

RUN_INTO_WATER = "run into water"
DECK_TO_WATER = "deck to water: elevation invalid"
#: a judged legal move whose end state, MP and hexes the sim still offers, but
#: on another path (not judged: its legality and probability are unknown until
#: re-judged, docs/TODO.md T-109, "RL list legality: re-judge the moves carried on another
#: path"); counted apart so that a path change does not read as a lost move
ANOTHER_PATH = "judged end state still offered but on another path"

# (mechanism, board, verdict) -> judged moves the sim offers.  Lower by hand
# with the fix; never re-pin to pass.
#
# 2026-12-01 (branch rl-list-legal): both illegal classes fixed -- 1,085 + 154
# runs into water (movement._runs_into_water, _search_outputs), 129 + 607
# steps off the deck into the water (movement._deck_water_steps, the searches'
# cost table) -> 0.  The legal totals fall too (10339 / 1506 / 1312 / 171
# before): those judged moves are sim-only variants whose end state the sim
# now carries on another path or at another (MP, hexes) -- the Java-order
# search's queue no longer holds the deck-to-water candidates Java's legality
# filter never queues (ties at a node resolve otherwise), and an end state
# whose best Java-order run path is a ruled-out run into water takes the
# default search's (_search_outputs "lost").  38 judged end states are no
# longer offered at all, none of them a Java end state.  Re-judged on the
# fixed tree (path_legality.py census / build / run / analyze, megamek
# rl-path-judge 783cfe9350): every sim-only move of the three mechanisms in
# the whole corpus, 13,224 in 1,566 states, legal with Java's values; every
# state reproduced, every control passing.
#
# 2026-12-02 (buildings-on-batch review): the class ANOTHER_PATH added, the
# judged legal moves whose (end state, MP, hexes) the sim offers on another
# path: 164 + 46 on BattleForce 2 (the rl-list-legal fix above), 1 on Downtown
# (below). The legal totals are unchanged by it.
#
# buildings-on-batch (2026-12-01): Downtown legal 1448 -> 1447. One judged move
# (topup downtown_locust_locust_s1_6 state 20, the Locust's (8,10) facing 2,
# 11 MP, 6 hexes, path via (6,9), (7,9), probability 0.693889) is now carried
# on another path with the same end state, MP and hexes (via (6,10), (7,10),
# probability 0.722; not judged). Cause: buildings B2 -- the reconstruction
# seats the enemy at Java's elevation 3 on the roof of (0,7) and the RL list's
# search treats its hex by the level-aware stacking check
# (movement.stacking_occupant / stacking_ok, B2 review L2) instead of the roof
# rule; the Java-order queue then resolves the tie at (8,10) to the other
# path. Without the enemy the path is the judged one. The variant is still
# offered; only the carried path (and its probability) changed: it is the 1 of
# ANOTHER_PATH on Downtown. Re-judging that path with Java's path judge
# (path_legality.py, megamek rl-path-judge) is left for buildings step B8.
#
# t741-step-search (2026-12-16): Downtown legal 1447 -> 3, ANOTHER_PATH 1 -> 0.
# The RL list on a board with buildings is Java's step search for every start
# (inside.rl_moves, T-741): 1,445 of the judged moves -- legal paths Java's
# one-path-per-node search does not keep -- are no longer offered, as in Java's
# list, and the one carried on another path is gone with them.
PINNED = {
    ("M-superset", "BattleForce 2", "legal"): 8658,
    ("M-superset", "City (Downtown)", "legal"): 3,
    ("M-superset", "BattleForce 2", ANOTHER_PATH): 164,
    ("M-superset", "City (Downtown)", ANOTHER_PATH): 0,
    ("M-bridge-entry", "BattleForce 2", ANOTHER_PATH): 46,
    ("M-superset", "BattleForce 2", RUN_INTO_WATER): 0,
    ("M-superset", "City (Downtown)", RUN_INTO_WATER): 0,
    ("M-bridge-entry", "BattleForce 2", "legal"): 1051,
    ("M-bridge-entry", "BattleForce 2", DECK_TO_WATER): 0,
    ("M-deck", "BattleForce 2", "legal"): 68,
    ("M-deck", "BattleForce 2", DECK_TO_WATER): 0,
}


@lru_cache(maxsize=1)
def _fixture() -> dict:
    with gzip.open(FIXTURE, "rt") as f:
        return json.load(f)


def _sim_moves(st: dict) -> dict:
    """The sim's RL list of a fixture state, keyed by (x, y, facing, MP,
    hexes, path, backward mask), the units rebuilt as compare_moves does."""
    ju = next(u for u in st["units"] if u["id"] == st["active"])
    me = C.rebuild_unit(ju)
    enemies = [C.rebuild_unit(u) for u in st["units"]
               if u["id"] != ju["id"] and u.get("crit_state") is not None and C.unit_name(u) in UNIT_TEMPLATES]
    out = {}
    for m in enumerate_moves(me, C.board_for(st["board"]), enemies or None):
        if m.get("is_jump"):
            continue
        key = (m["dest_x"], m["dest_y"], m["facing"], m["mp_used"], m["hexes_moved"],
               tuple(c for h in m.get("path", ()) for c in h), m.get("backward_mask", 0))
        out[key] = m
    return out


@lru_cache(maxsize=1)
def _all_sim_moves() -> tuple:
    return tuple(_sim_moves(st) for st in _fixture()["states"])


def compare(states, sim_lists) -> tuple[Counter, list]:
    """(counts by (mechanism, board, verdict) of the judged moves the sim
    offers, mismatches of a legal one's value against Java's). A judged move
    whose (end state, MP, hexes) the sim offers on another path only counts
    under ``ANOTHER_PATH`` (an illegal one under ``ANOTHER_PATH`` with its
    cause)."""
    counts: Counter = Counter()
    bad = []
    for st, sim in zip(states, sim_lists):
        board = st["board"].split("/")[-1].replace("16x17 ", "")
        offered = {k[:5] for k in sim}
        for e in st["judged"]:
            m = sim.get(tuple(e["v"]) + (tuple(e["path"]), e["bm"]))
            if m is None:
                if tuple(e["v"]) in offered:
                    counts[(e["m"], board, ANOTHER_PATH if e["legal"]
                            else f"{ANOTHER_PATH} ({e['reason']})")] += 1
                continue
            counts[(e["m"], board, "legal" if e["legal"] else e["reason"])] += 1
            if e["legal"]:
                mp, hm, p = e["java"]
                if (mp, hm) != (m["mp_used"], m["hexes_moved"]) or \
                        round(p, 12) != round(m.get("success_probability", 1.0), 12):
                    bad.append((st["g"], st["i"], e["v"], m.get("success_probability"), p))
    return counts, bad


def test_fixture_was_judged_with_every_control_passing():
    """The run the fixture was cut from: every state reproduced (Java's own
    enumerator on the rebuilt state gives the recorded list), every Java
    recorded ground path rebuilt into steps accepted with Java's values, every
    seeded-illegal control refused."""
    stats = _fixture()["meta"]["stats"]
    assert stats["states fidelity ok"] == stats["states"] == len(_fixture()["states"])
    assert stats["java control ok"] == stats["java control paths"] > 600_000
    assert not any("ACCEPTED" in k or "BAD" in k or "error" in k for k in stats)
    for kind in ("overrun", "water-run", "enemy-hex"):
        assert sum(v for k, v in stats.items() if k.startswith(f"control {kind}: rejected")) > 1000


def test_judged_moves_against_java():
    counts, bad = compare(_fixture()["states"], _all_sim_moves())
    assert not bad, bad[:5]
    assert dict(counts) == {k: n for k, n in PINNED.items() if n}
    # The judged moves the sim carries on another path skip the probability
    # check above (164 + 46; 164 + 1 + 46 before T-741; 176 + 63 + 46 with the
    # searches entering weak buildings, branch t234-rubble-collapse, TODO.md
    # T-234): pinned as one figure too, so a growth of the unchecked share shows.
    unchecked = sum(n for (_m, _b, verdict), n in counts.items()
                    if verdict.startswith(ANOTHER_PATH))
    assert unchecked == 210, unchecked


def test_illegal_moves_have_no_legal_path_to_their_end_state():
    """Every run into water is an end state no legal path reaches; of the deck
    steps, the counts by what Java's exhaustive search found."""
    reach = Counter((e["reason"], e["reach"]) for st in _fixture()["states"] for e in st["judged"]
                    if not e["legal"])
    assert reach == {
        (RUN_INTO_WATER, "no legal path to the (hex, facing)"): 1239,
        (DECK_TO_WATER, "no legal path to the (hex, facing)"): 463,
        (DECK_TO_WATER, "legal path with the same (MP, hexes), another probability"): 224,
        (DECK_TO_WATER, "legal paths at other (MP, hexes) only"): 42,
        (DECK_TO_WATER, "legal path with the same (MP, hexes, probability)"): 7,
    }


def test_seeded_errors_are_caught():
    states = _fixture()["states"]
    sims = _all_sim_moves()
    # (a judged legal move the sim offers on its judged path)
    k = next(i for i, st in enumerate(states) if any(
        e["legal"] and tuple(e["v"]) + (tuple(e["path"]), e["bm"]) in sims[i] for e in st["judged"]))
    wrong = copy.deepcopy(states[k])
    e = next(e for e in wrong["judged"]
             if e["legal"] and tuple(e["v"]) + (tuple(e["path"]), e["bm"]) in sims[k])
    e["java"][2] = e["java"][2] / 2 + 0.01            # another probability
    _, bad = compare([wrong], [sims[k]])
    assert bad
    # an illegal move offered again (the sim's list before the fix) is counted
    # under its cause
    j = next(i for i, st in enumerate(states) if any(not e["legal"] for e in st["judged"]))
    e = next(e for e in states[j]["judged"] if not e["legal"])
    seeded = dict(sims[j])
    seeded[tuple(e["v"]) + (tuple(e["path"]), e["bm"])] = {
        "mp_used": e["v"][3], "hexes_moved": e["v"][4], "success_probability": 1.0}
    counts, _ = compare([states[j]], [seeded])
    ref, _ = compare([states[j]], [sims[j]])
    assert counts - ref == Counter({(e["m"], states[j]["board"].split("/")[-1].replace("16x17 ", ""),
                                     e["reason"]): 1})
    # a judged legal move carried on another path: counted under ANOTHER_PATH,
    # not under "legal"
    k, e = next((i, e) for i, st in enumerate(states) for e in st["judged"]
                if e["legal"] and tuple(e["v"]) + (tuple(e["path"]), e["bm"]) in sims[i])
    key = tuple(e["v"]) + (tuple(e["path"]), e["bm"])
    moved = {kk: m for kk, m in sims[k].items() if kk != key}
    moved[tuple(e["v"]) + ((-1, -1), e["bm"])] = sims[k][key]
    counts, _ = compare([states[k]], [moved])
    ref, _ = compare([states[k]], [sims[k]])
    board = states[k]["board"].split("/")[-1].replace("16x17 ", "")
    assert ref - counts == Counter({(e["m"], board, "legal"): 1})
    assert counts - ref == Counter({(e["m"], board, ANOTHER_PATH): 1})


# ---------------------------------------------------------------------------
# The two rules on every move of the fixture states (not only the judged
# ones), the RL list and Princess's candidate paths
# ---------------------------------------------------------------------------

BF2 = "Map Set 6/16x17 BattleForce 2"


def _steps(sx, sy, path, nb):
    px, py = sx, sy
    for hx, hy in path:
        yield (px, py), (hx, hy), next(d for d in range(6) if nb[px][py][d] == (hx, hy))
        px, py = hx, hy


def _breaks_a_rule(board, unit, m, walk_mp, first_cost) -> str:
    """Java's two rules on a ground move's hexes: a step from a bridge deck
    into water without a bridge (Entity.calcElevation + isElevationValid), or
    a run (MP past walk MP) through water that is not the first-step amnesty
    (MoveStep.java:692-706 / :2137 / :2329-2338)."""
    deck = {(x, y, d) for x, y, d in movement._deck_water_steps(board)}
    nb = board.neighbor_table
    for (px, py), _h, d in _steps(unit.x, unit.y, m.get("path", ()), nb):
        if (px, py, d) in deck:
            return "deck to water"
    path = m.get("path", ())
    wet = any(board._depth[x][y] > 0 and not board.on_bridge_deck(x, y) for x, y in path)
    if wet and m["mp_used"] > walk_mp and not (
            len(path) == 1 and m["facing"] == unit.facing and not m.get("backward_mask", 0)
            and m["mp_used"] == first_cost):
        return "run into water"
    return ""


from megamek_gym.sim import movement  # noqa: E402
from megamek_gym.sim import princess_paths  # noqa: E402


def test_deck_water_steps_battleforce2():
    """The deck (2, 6) to the water ahead, (2, 5) and (2, 7): the searches'
    table has no step there; the board's own table is untouched."""
    b = C.board_for(BF2)
    assert movement._deck_water_steps(b) == ((2, 6, 0), (2, 6, 3))
    t = movement._search_cost_table(b)
    assert t[2][6][0] == t[2][6][3] == -1
    assert b.mp_cost_table[2][6][0] == b.mp_cost_table[2][6][3] == 3
    assert all(t[x][y] is b.mp_cost_table[x][y] for x in range(b.width) for y in range(b.height)
               if (x, y) != (2, 6))
    for name in ("Map Set 6/16x17 Woodland", "Map Set 6/16x17 City (Downtown)"):
        ob = C.board_for(name)
        assert movement._deck_water_steps(ob) == ()
        assert movement._search_cost_table(ob) is ob.mp_cost_table


def test_no_move_breaks_either_rule():
    """Every ground move of the RL list (every variant, not only the judged
    ones) and every Princess candidate path of the active unit, on every
    fixture state, keeps both rules; a seeded move that breaks each is
    caught."""
    bad = Counter()
    n = Counter()
    for st in _fixture()["states"]:
        ju = next(u for u in st["units"] if u["id"] == st["active"])
        me = C.rebuild_unit(ju)
        board = C.board_for(st["board"])
        enemies = [C.rebuild_unit(u) for u in st["units"]
                   if u["id"] != ju["id"] and u.get("crit_state") is not None and C.unit_name(u) in UNIT_TEMPLATES]
        fx, _ = board.neighbor_table[me.x][me.y][me.facing]
        first = board.mp_cost_table[me.x][me.y][me.facing] if fx >= 0 and not me.prone else None
        walk = me.walk_mp - (2 if me.prone else 0)
        for m in _all_sim_moves()[_fixture()["states"].index(st)].values():
            n["rl"] += 1
            # the prone start's MP counts the get-up step (not in the search's)
            mv = dict(m, mp_used=m["mp_used"] - (2 if me.prone else 0))
            r = _breaks_a_rule(board, me, mv, walk, first)
            if r:
                bad[("rl", r)] += 1
        for m in princess_paths.candidate_paths(me, board, enemies or None):
            if m.get("is_jump"):
                continue
            n["princess"] += 1
            if any((px, py, d) in set(movement._deck_water_steps(board))
                   for (px, py), _h, d in _steps(me.x, me.y, m.get("path", ()), board.neighbor_table)):
                bad[("princess", "deck to water")] += 1
    assert n["rl"] > 100_000 and n["princess"] > 10_000, n
    assert not bad, dict(bad)
    # seeded controls
    b = C.board_for(BF2)
    u = C.rebuild_unit(next(u for u in _fixture()["states"][0]["units"]))
    u.x, u.y, u.facing, u.prone = 2, 6, 0, False
    assert _breaks_a_rule(b, u, {"path": ((2, 5),), "mp_used": 3, "facing": 0}, 8, 3) == "deck to water"
    u.x, u.y, u.facing = 3, 12, 0
    assert _breaks_a_rule(b, u, {"path": ((4, 13),), "mp_used": 3, "facing": 2}, 2, None) == "run into water"
    assert _breaks_a_rule(b, u, {"path": ((4, 13),), "mp_used": 2, "facing": 2}, 2, None) == ""
