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
either cause lowers the illegal totals; BACKLOG rows "RL list: no run into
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

# (mechanism, board, verdict) -> judged moves the sim offers.  Lower by hand
# with the fix; never re-pin to pass.
PINNED = {
    ("M-superset", "BattleForce 2", "legal"): 10339,
    ("M-superset", "City (Downtown)", "legal"): 1506,
    ("M-superset", "BattleForce 2", RUN_INTO_WATER): 1085,
    ("M-superset", "City (Downtown)", RUN_INTO_WATER): 154,
    ("M-bridge-entry", "BattleForce 2", "legal"): 1312,
    ("M-bridge-entry", "BattleForce 2", DECK_TO_WATER): 129,
    ("M-deck", "BattleForce 2", "legal"): 171,
    ("M-deck", "BattleForce 2", DECK_TO_WATER): 607,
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
    offers, mismatches of a legal one's value against Java's)."""
    counts: Counter = Counter()
    bad = []
    for st, sim in zip(states, sim_lists):
        board = st["board"].split("/")[-1].replace("16x17 ", "")
        for e in st["judged"]:
            m = sim.get(tuple(e["v"]) + (tuple(e["path"]), e["bm"]))
            if m is None:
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
    assert dict(counts) == PINNED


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
    k = next(i for i, st in enumerate(states) if any(e["legal"] for e in st["judged"]))
    wrong = copy.deepcopy(states[k])
    e = next(e for e in wrong["judged"] if e["legal"])
    e["java"][2] = e["java"][2] / 2 + 0.01            # another probability
    _, bad = compare([wrong], [sims[k]])
    assert bad
    j = next(i for i, st in enumerate(states) if any(not e["legal"] for e in st["judged"]))
    flipped = copy.deepcopy(states[j])
    e = next(e for e in flipped["judged"] if not e["legal"])
    e["legal"], e["java"] = True, [e["v"][3], e["v"][4], 1.0]
    counts, _ = compare([flipped], [sims[j]])
    ref, _ = compare([states[j]], [sims[j]])
    assert counts != ref
