"""tools/validation/game_hash.py: the game-log hash gate.

The reference digests (tests/data/game_hashes.json) were recorded on the
unmodified sim at master 632bfc5, before any pathfinder optimisation. A subset
replays here in both forms of the search (the compiled pathfinder, built for
the session by conftest, and the Python body); the full gate is ``game_hash.py
check tests/data/game_hashes.json --jobs 12`` (~1 min). The gate must notice a
changed tie-break in either form: a different read-back order of Princess's
paths, a tie in the walk / run output going the other way (Python body: the
functions patched; compiled form: a copy of _pathfind.c with the tie-break
flipped, built for the test). (On 632bfc5 it also noticed Java's PriorityQueue
sifting equal candidates the other way: 16 of 16 games differ; that sift is now
inlined.)

``tests/data/game_hashes_long.json`` holds the long-game cells
(``game_hash.LONG_CELLS``: a scripted engage-and-survive driver), recorded the
same way on a clean ``git archive 632bfc5`` tree.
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
LONG_REFERENCE = ROOT / "tests" / "data" / "game_hashes_long.json"
_MEGAMEK: list = []


@pytest.fixture(scope="module")
def reference(megamek_dir, megamek_boards_dir):
    _MEGAMEK[:] = [megamek_dir]
    return json.loads(REFERENCE.read_text())


@pytest.fixture(scope="module")
def long_reference(megamek_dir, megamek_boards_dir):
    _MEGAMEK[:] = [megamek_dir]
    return json.loads(LONG_REFERENCE.read_text())


@pytest.fixture(params=["compiled", "python"])
def form(request, monkeypatch):
    if request.param == "compiled":
        request.getfixturevalue("compiled_pathfind")
    else:
        monkeypatch.setattr(mv, "_pathfind", None)
    return request.param


def _replay(cell, reference, n):
    seeds = [g["seed"] for g in reference["cells"][cell][:n]]
    _, got = gh.hash_cell((cell, seeds, _MEGAMEK[0]))
    return got


def test_reference_covers_the_cells(reference):
    assert reference["sim"] == "632bfc5"
    assert set(reference["cells"]) == set(gh.DEFAULT_CELLS)
    for games in reference["cells"].values():
        assert len(games) == 8 and all(g["steps"] > 0 and g["enum_calls"] > 0 for g in games)


@pytest.mark.parametrize("cell", ["locust_bf2", "jenner_downtown_sprint",
                                  "jenner_bf2_jumpaction", "urbie_desert"])
def test_games_match_the_reference(reference, cell, form):
    got = _replay(cell, reference, 2)
    assert gh.compare({"cells": {cell: reference["cells"][cell][:2]}}, {cell: got}) == []


def test_long_reference_covers_the_long_cells(long_reference):
    assert long_reference["sim"] == "632bfc5"
    assert set(long_reference["cells"]) == set(gh.LONG_CELLS)
    steps = sorted(g["steps"] for games in long_reference["cells"].values() for g in games)
    assert len(steps) == 8 * len(gh.LONG_CELLS)
    assert steps[len(steps) // 2] >= 15          # median; the random cells': 6-22
    assert steps.count(40) >= 5                  # games to the 40-round limit


@pytest.mark.parametrize("cell", ["locust_bf2_long", "hbk_downtown_long"])
def test_long_games_match_the_reference(long_reference, cell, form):
    got = _replay(cell, long_reference, 1)
    assert gh.compare({"cells": {cell: long_reference["cells"][cell][:1]}}, {cell: got}) == []


def test_replay_is_deterministic_and_hooks_are_removed(reference):
    import megamek_gym.sim.game_movement as gm
    before = gm.enumerate_moves
    a = _replay("preta_desert", reference, 1)
    b = _replay("preta_desert", reference, 1)
    assert a == b
    assert gm.enumerate_moves is before


def test_gate_notices_a_java_order_tie_break(reference, monkeypatch):
    """Princess's search: the Java HashMap order in which the accepted paths are
    read back (two nodes in one bucket the other way round)."""
    import megamek_gym.sim.princess_paths as pp
    monkeypatch.setattr(mv, "_pathfind", None)      # the Python body: its tie-breaks
    real = mv._java_node_order

    def swapped(nodes):
        order = real(nodes)
        return order[1::2] + order[0::2] if len(order) > 1 else order
    monkeypatch.setattr(mv, "_java_node_order", swapped)
    monkeypatch.setattr(pp, "_java_node_order", swapped)
    got = _replay("locust_bf2", reference, 1)
    assert got[0]["hash"] != reference["cells"]["locust_bf2"][0]["hash"]


def test_gate_notices_an_output_tie_break(reference, monkeypatch):
    """The RL list (equal hexes and success probability: the later path wins)."""
    monkeypatch.setattr(mv, "_pathfind", None)
    monkeypatch.setattr(mv, "_is_better_output",
                        lambda hm, psr, ehm, epsr: hm > ehm if hm != ehm else psr >= epsr)
    got = _replay("locust_bf2", reference, 1)
    assert got[0]["hash"] != reference["cells"]["locust_bf2"][0]["hash"]


# The compiled form's tie-breaks: a copy of _pathfind.c with one flipped
C_PERTURBATIONS = {
    # java.util.PriorityQueue.poll sifting equal keys the other way
    "java_sift": ("        if (item.key <= c->key) break;\n",
                  "        if (item.key < c->key) break;\n"),
    # the walk / run output: a tie goes to the later path
    "output_tie": ("if (x->hm != y->hm ? x->hm > y->hm : x->psr > y->psr)",
                   "if (x->hm != y->hm ? x->hm > y->hm : x->psr >= y->psr)"),
}


@pytest.mark.parametrize("name", sorted(C_PERTURBATIONS))
def test_gate_notices_a_compiled_tie_break(reference, pathfind_module, pathfind_builder,
                                           monkeypatch, tmp_path, name):
    old, new = C_PERTURBATIONS[name]
    src = (ROOT / "megamek_gym" / "sim" / "_pathfind.c").read_text()
    assert src.count(old) == 1
    copy = tmp_path / "_pathfind_perturbed.c"
    copy.write_text(src.replace(old, new))
    perturbed = pathfind_builder(source=copy, tag=name)
    monkeypatch.setattr(mv, "_pathfind", perturbed)
    got = _replay("locust_bf2", reference, 1)
    assert got[0]["hash"] != reference["cells"]["locust_bf2"][0]["hash"]
    monkeypatch.setattr(mv, "_pathfind", pathfind_module)      # the real build: identical
    got = _replay("locust_bf2", reference, 1)
    assert got[0]["hash"] == reference["cells"]["locust_bf2"][0]["hash"]
