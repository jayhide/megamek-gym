"""tools/validation/game_hash.py: the game-log hash gate.

The reference digests (tests/data/game_hashes.json) were recorded on the
unmodified sim at master 632bfc5, before any pathfinder optimisation. A subset
replays here; the full gate is ``game_hash.py check tests/data/game_hashes.json
--jobs 12`` (~1 min). The gate must notice a changed tie-break: a different
queue order of equal-cost candidates, a tie in the walk / run output going the
other way.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "validation"))
import game_hash as gh  # noqa: E402

import megamek_gym.sim.movement as mv  # noqa: E402

REFERENCE = ROOT / "tests" / "data" / "game_hashes.json"
MEGAMEK = Path("../megamek")


@pytest.fixture(scope="module")
def reference():
    if not (MEGAMEK / "megamek" / "data" / "boards").is_dir():
        pytest.skip("needs the sibling megamek checkout for board files")
    return json.loads(REFERENCE.read_text())


def _replay(cell, reference, n):
    seeds = [g["seed"] for g in reference["cells"][cell][:n]]
    _, got = gh.hash_cell((cell, seeds, str(MEGAMEK)))
    return got


def test_reference_covers_the_cells(reference):
    assert reference["sim"] == "632bfc5"
    assert set(reference["cells"]) == set(gh.DEFAULT_CELLS)
    for games in reference["cells"].values():
        assert len(games) == 8 and all(g["steps"] > 0 and g["enum_calls"] > 0 for g in games)


@pytest.mark.parametrize("cell", ["locust_bf2", "jenner_downtown_sprint",
                                  "jenner_bf2_jumpaction", "urbie_desert"])
def test_games_match_the_reference(reference, cell):
    got = _replay(cell, reference, 2)
    assert gh.compare({"cells": {cell: reference["cells"][cell][:2]}}, {cell: got}) == []


def test_replay_is_deterministic_and_hooks_are_removed(reference):
    import megamek_gym.sim.game_movement as gm
    before = gm.enumerate_moves
    a = _replay("preta_desert", reference, 1)
    b = _replay("preta_desert", reference, 1)
    assert a == b
    assert gm.enumerate_moves is before


def _push_equal_entries_up(q, x):
    """``_java_pq_push`` with equal keys sifted above their parent."""
    xk = x[0] * 1024 + x[1]
    item = (xk, x)
    k = len(q)
    q.append(item)
    while k > 0:
        parent = (k - 1) >> 1
        e = q[parent]
        if xk > e[0]:
            break
        q[k] = e
        k = parent
    q[k] = item


def test_gate_notices_a_java_queue_tie_break(reference, monkeypatch):
    """Princess's search (Java's PriorityQueue order on equal candidates)."""
    monkeypatch.setattr(mv, "_java_pq_push", _push_equal_entries_up)
    got = _replay("locust_bf2", reference, 1)
    assert got[0]["hash"] != reference["cells"]["locust_bf2"][0]["hash"]


def test_gate_notices_an_output_tie_break(reference, monkeypatch):
    """The RL list (equal hexes and success probability: the later path wins)."""
    monkeypatch.setattr(mv, "_is_better_output",
                        lambda hm, psr, ehm, epsr: hm > ehm if hm != ehm else psr >= epsr)
    got = _replay("locust_bf2", reference, 1)
    assert got[0]["hash"] != reference["cells"]["locust_bf2"][0]["hash"]
