"""``java.util.HashMap`` iteration order, tree bins included (TODO T-388):
the sim's mirror (``movement._java_node_order``, and ``_pathfind.c``'s
``java_node_order`` when built) against the order a real JDK 21 ``HashMap``
gave for the same puts (``tools/validation/HashMapOrder.java``).

The fixture ``tests/data/hashmap_order_cases.json.gz``
(``tools/validation/hashmap_order.py record``): every distinct node set of the
default and long ``game_hash`` games whose map treeifies a bin (``real``), plus
synthetic sets forcing 9..40 keys into one bin at capacities 64..2048, tree
splits and untreeifies on later resizes, several tree bins, and controls
without a tree. ``-m jdk`` asks ``java`` again now.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "validation"))

import hashmap_order as ho  # noqa: E402

from megamek_gym.sim import movement as mv  # noqa: E402


@pytest.fixture(scope="module")
def rows():
    return ho.load_fixture()


def _python(keys):
    index = {k: i for i, k in enumerate(keys)}
    return [index[k] for k in mv._java_node_order(dict.fromkeys(keys))]


def test_fixture_covers_tree_bins(rows):
    real = [r for r in rows if r["kind"] == "real"]
    synth = [r for r in rows if r["kind"] == "synthetic"]
    assert real and all(r["treeifies"] for r in real)
    assert sum(r["treeifies"] for r in synth) >= 200
    assert any(not r["treeifies"] for r in synth)       # controls


@pytest.mark.parametrize("kind", ["real", "synthetic"])
def test_python_mirror_equals_java(rows, kind):
    bad = [i for i, r in enumerate(rows) if r["kind"] == kind
           and _python([tuple(k) for k in r["keys"]]) != r["java"]]
    assert not bad, f"{len(bad)} {kind} cases differ from java.util.HashMap: {bad[:10]}"


def test_tree_simulation_equals_java_on_every_case(rows):
    """The whole-table simulation, which the mirror runs only for maps with a
    tree bin, also gives Java's order on the controls (no tree bin)."""
    bad = [i for i, r in enumerate(rows)
           if mv._java_hashmap_tree_order([ho._spread(tuple(k)) for k in r["keys"]]) != r["java"]]
    assert not bad


def test_compiled_mirror_equals_java(rows):
    fn = getattr(mv._pathfind, "java_node_order", None)
    if fn is None:
        pytest.skip(f"compiled pathfinder not in use: {mv.pathfind_status().get('reason')}")
    bad = [i for i, r in enumerate(rows) if list(fn([tuple(k) for k in r["keys"]])) != r["java"]]
    assert not bad, f"{len(bad)} cases differ from java.util.HashMap: {bad[:10]}"


def test_compiled_pathfinder_takes_tree_bins():
    """A real treeified node set: the compiled order is the Python one (the
    pathfinder no longer declines such a search: ``test_pathfind_ext``); two
    keys of one hash in a list bin are no tie."""
    if mv._pathfind is None:
        pytest.skip("compiled pathfinder not in use")
    keys = [tuple(k) for k in ho.load_fixture()[0]["keys"]]
    assert ho._treeifies(keys)
    assert list(mv._pathfind.java_node_order(keys)) == _python(keys)
    tie = [(3, 33, 2), (4, 2, 2)]
    assert mv._pathfind.java_node_order(tie) is not None        # a list bin: fine


def test_equal_hashes_in_a_tree_bin_are_refused():
    """Two keys of one hash code (y 31 apart, x 1 apart: off every supported
    board) in a tree bin would be ordered by identity hash codes in Java: the
    mirror refuses instead of guessing."""
    a, b = (3, 33, 2), (4, 2, 2)
    assert mv._java_hash_coords_facing(*a) == mv._java_hash_coords_facing(*b)

    def bin64(k):
        return ho._spread(k) & 63
    grid = [(x, y, f) for x in range(16) for y in range(17) for f in range(6)]
    same = [k for k in grid if bin64(k) == bin64(a) and k != b][:9]
    fill, seen = [], {bin64(a)}
    for k in grid:
        if len(fill) < 25 and bin64(k) not in seen:
            fill.append(k)
            seen.add(bin64(k))
    keys = fill + same + [a, b]
    with pytest.raises(ValueError, match="identity"):
        mv._java_node_order(dict.fromkeys(keys))
    if mv._pathfind is not None:
        assert mv._pathfind.java_node_order(keys) is None      # the pathfinder declines


@pytest.mark.jdk
def test_live_java_agrees(rows):
    """The stored answers and fresh synthetic sets (another seed) against
    ``java`` now."""
    if not ho.java_available():
        pytest.skip("no java on PATH")
    cases = [[tuple(k) for k in r["keys"]] for r in rows]
    fresh = ho.synthetic_cases(seed=1388)
    answers = ho.java_orders(cases + fresh)
    assert [a for a, _ in answers[:len(rows)]] == [r["java"] for r in rows]
    bad = [i for i, (keys, (order, tie)) in enumerate(zip(fresh, answers[len(rows):]))
           if tie or _python(keys) != order]
    assert not bad
