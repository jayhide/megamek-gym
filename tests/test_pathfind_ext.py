"""The compiled pathfinder (megamek_gym/sim/_pathfind.c) is the Python search.

``movement._facing_bfs_deque`` calls the extension when it is built and runs its
Python body otherwise. Both must return the same objects for every input:
random searches on every supported board, both queues (the RL list's heapq
order, Java's PriorityQueue for Princess's paths), backward passes, a prone
unit's get-up search, blocked hexes, weight limits, several start facings.
Whole games are pinned by tests/test_game_hash.py on whichever form is built.
"""

from __future__ import annotations

import random
from pathlib import Path

import pytest

import megamek_gym.sim.movement as mv
from megamek_gym.sim.board import SUPPORTED_BOARDS

MEGAMEK = Path("../megamek")

built = pytest.mark.skipif(mv._pathfind is None,
                           reason="compiled pathfinder not built (tools/build_pathfind.py)")


@pytest.fixture(scope="module")
def boards():
    from megamek_gym.config import MegaMekConfig
    from megamek_gym.sim.env import MegaMekSimEnv
    out = {}
    for name, info in SUPPORTED_BOARDS.items():
        if not info.embedded and not (MEGAMEK / "megamek" / "data" / "boards").is_dir():
            continue
        out[name] = MegaMekSimEnv._load_board(MegaMekConfig(board=name,
                                                            megamek_dir=str(MEGAMEK)))
    return out


def _both(monkeypatch, *args, **kw):
    acc_c, acc_py = {}, {}
    if kw.get("java_search"):
        kw_c, kw_py = dict(kw, accepted_out=acc_c), dict(kw, accepted_out=acc_py)
    else:
        kw_c = kw_py = kw
    compiled = mv._facing_bfs_deque(*args, **kw_c)
    with monkeypatch.context() as m:
        m.setattr(mv, "_pathfind", None)
        python = mv._facing_bfs_deque(*args, **kw_py)
    return (compiled, acc_c), (python, acc_py)


def _assert_same(a, b):
    (ra, acc_a), (rb, acc_b) = a, b
    for da, db in zip(ra, rb):
        assert list(da.items()) == list(db.items())
        assert all(type(x) is type(y) for va, vb in zip(da.values(), db.values())
                   for x, y in zip(va, vb))
    assert list(acc_a.items()) == list(acc_b.items())
    assert repr(acc_a) == repr(acc_b)


@built
def test_random_searches_match_the_python_body(boards, monkeypatch):
    rng = random.Random(20261126)
    names = sorted(boards)
    for _ in range(400):
        bd = boards[rng.choice(names)]
        sx, sy, sf = rng.randrange(bd.width), rng.randrange(bd.height), rng.randrange(6)
        walk = rng.randint(0, 8)
        run = walk + rng.randint(0, 6)
        java = rng.random() < 0.5
        hjs = rng.random() < 0.2
        kw = dict(free_turns=rng.random() < 0.1, backward=rng.random() < 0.5,
                  blocked_hex=None, has_just_stood=hjs,
                  unit_tonnage=rng.choice([0, 30, 45, 60, 85]), java_search=java,
                  prone_stand_cost=rng.choice([1, 2]) if (java and hjs) else 0)
        if rng.random() < 0.8:
            kw["blocked_hex"] = (min(bd.width - 1, max(0, sx + rng.randint(-4, 4))),
                                 min(bd.height - 1, max(0, sy + rng.randint(-4, 4))))
        if rng.random() < 0.1 and not hjs:
            kw["start_facings"] = rng.sample(range(6), rng.randint(1, 6))
        a, b = _both(monkeypatch, bd, sx, sy, sf, walk, run, rng.randint(2, 12), **kw)
        _assert_same(a, b)


@built
def test_a_path_too_long_for_the_compiled_form_runs_the_python_body(boards, monkeypatch):
    bd = next(iter(boards.values()))
    calls = []
    real = mv._pathfind.facing_bfs_deque

    def spy(*a):
        out = real(*a)
        calls.append(out)
        return out
    monkeypatch.setattr(mv._pathfind, "facing_bfs_deque", spy)
    a, b = _both(monkeypatch, bd, 0, 0, 2, 90, 90, 5, java_search=True)   # paths of 77 hexes
    assert calls == [None]
    _assert_same(a, b)


def test_a_build_from_another_source_is_not_used(monkeypatch):
    import sys
    import types
    fake = types.ModuleType("_megamek_pathfind")
    fake.SOURCE_HASH = "0" * 64
    fake.__file__ = "stale.so"
    monkeypatch.setitem(sys.modules, "_megamek_pathfind", fake)
    monkeypatch.delenv("MEGAMEK_PURE_PYTHON_PATHFIND", raising=False)
    with pytest.warns(RuntimeWarning, match="built from another _pathfind.c"):
        assert mv._load_pathfind() is None
    import hashlib
    fake.SOURCE_HASH = hashlib.sha256(
        Path(mv.__file__).with_name("_pathfind.c").read_bytes()).hexdigest()
    assert mv._load_pathfind() is fake
    monkeypatch.setenv("MEGAMEK_PURE_PYTHON_PATHFIND", "1")
    assert mv._load_pathfind() is None


@built
def test_pure_python_switch(monkeypatch):
    import subprocess
    import sys
    code = "import megamek_gym.sim.movement as m; print(m._pathfind is None)"
    for val, expect in (("1", "True"), ("0", "False")):
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                             env={**__import__("os").environ,
                                  "MEGAMEK_PURE_PYTHON_PATHFIND": val}, check=True)
        assert out.stdout.strip() == expect
