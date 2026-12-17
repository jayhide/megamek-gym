"""The compiled pathfinder (megamek_gym/sim/_pathfind.c) is the Python search.

``movement._facing_bfs_deque`` calls the extension when it is built and runs its
Python body otherwise. Both must return the same objects for every input:
random searches on every supported board, both queues (the RL list's heapq
order, Java's PriorityQueue for Princess's paths), backward passes, a prone
unit's get-up search, blocked hexes, weight limits, several start facings,
free turns; searches pinned to the bridge and the deep-water hexes, and to
synthetic water of depth 3+; every input the compiled form does not reproduce
(off-board start, facings outside 0..5, non-int arguments, odd board tables)
runs the Python body. Whole games are pinned by tests/test_game_hash.py in both
forms.

The session builds the extension into a temp dir (``conftest.build_pathfind_cached``);
these tests skip only when there is no C compiler or no Python headers.
"""

from __future__ import annotations

import os
import random
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import megamek_gym.sim.movement as mv
from megamek_gym.sim.board import SUPPORTED_BOARDS

ROOT = Path(__file__).resolve().parents[1]
BF2 = "Map Set 6/16x17 BattleForce 2"
DOWNTOWN = "Map Set 6/16x17 City (Downtown)"


@pytest.fixture(autouse=True)
def _keep_status():
    saved = dict(mv.PATHFIND_STATUS)
    yield
    mv.PATHFIND_STATUS.clear()
    mv.PATHFIND_STATUS.update(saved)


@pytest.fixture(scope="module")
def boards(megamek_dir, megamek_boards_dir):
    from megamek_gym.config import MegaMekConfig
    from megamek_gym.sim.env import MegaMekSimEnv
    return {name: MegaMekSimEnv._load_board(MegaMekConfig(board=name, megamek_dir=megamek_dir))
            for name in SUPPORTED_BOARDS}


@pytest.fixture
def c_calls(compiled_pathfind, monkeypatch):
    """Counts the compiled module's calls: [answered, declined]."""
    calls = [0, 0]
    real = compiled_pathfind.facing_bfs_deque

    class Spy:
        SOURCE_HASH = compiled_pathfind.SOURCE_HASH

        @staticmethod
        def facing_bfs_deque(*a):
            out = real(*a)
            calls[0 if out is not None else 1] += 1
            return out
    monkeypatch.setattr(mv, "_pathfind", Spy)
    return calls


def _call(*args, **kw):
    """Result (or the exception's type and text) and the accepted paths."""
    acc = {} if kw.pop("want_acc", False) else None
    try:
        out = mv._facing_bfs_deque(*args, **kw, accepted_out=acc)
    except Exception as exc:  # noqa: BLE001 -- the exception is the result
        return ("raised", type(exc).__name__, str(exc)), acc
    return out, acc


def _both(*args, **kw):
    kw.setdefault("want_acc", bool(kw.get("java_search")))
    compiled = _call(*args, **dict(kw))
    saved = mv._pathfind
    mv._pathfind = None
    try:
        python = _call(*args, **dict(kw))
    finally:
        mv._pathfind = saved
    return compiled, python


def _assert_same(a, b):
    (ra, acc_a), (rb, acc_b) = a, b
    if isinstance(ra, tuple) and ra and ra[0] == "raised":
        assert ra == rb
        return
    assert not (isinstance(rb, tuple) and rb and rb[0] == "raised"), rb
    for da, db in zip(ra, rb):
        assert list(da.items()) == list(db.items())
        assert all(type(x) is type(y) for va, vb in zip(da.values(), db.values())
                   for x, y in zip(va, vb))
    assert repr(ra) == repr(rb)
    if acc_a is None:
        assert acc_b is None
        return
    assert list(acc_a.items()) == list(acc_b.items())
    assert repr(acc_a) == repr(acc_b)


def _random_kw(rng, bd, sx, sy, special=()):
    java = rng.random() < 0.5
    hjs = rng.random() < 0.2
    kw = dict(free_turns=rng.random() < 0.1, backward=rng.random() < 0.5,
              blocked_hex=None, has_just_stood=hjs,
              unit_tonnage=rng.choice([0, 20, 30, 45, 60, 85, 110]), java_search=java,
              prone_stand_cost=rng.choice([1, 2]) if (java and hjs) else 0)
    if rng.random() < 0.8:
        if special and rng.random() < 0.4:
            kw["blocked_hex"] = rng.choice(special)
        else:
            kw["blocked_hex"] = (min(bd.width - 1, max(0, sx + rng.randint(-4, 4))),
                                 min(bd.height - 1, max(0, sy + rng.randint(-4, 4))))
    if rng.random() < 0.15 and not hjs:
        kw["start_facings"] = rng.sample(range(6), rng.randint(1, 6))
    return kw


def test_random_searches_match_the_python_body(boards, c_calls):
    rng = random.Random(20261126)
    names = sorted(boards)
    for _ in range(400):
        bd = boards[rng.choice(names)]
        sx, sy, sf = rng.randrange(bd.width), rng.randrange(bd.height), rng.randrange(6)
        walk = rng.randint(0, 8)
        run = walk + rng.randint(0, 6)
        kw = _random_kw(rng, bd, sx, sy)
        a, b = _both(bd, sx, sy, sf, walk, run, rng.randint(2, 12), **kw)
        _assert_same(a, b)
    # the compiled form answered every one, a Woodland search whose path-cost
    # HashMap treeifies a bin (575 nodes) included (java_hashmap_tree_order)
    assert c_calls == [400, 0]


def test_building_steps_match_the_python_body(boards, c_calls):
    """``java_bsteps`` (T-454: Java's building steps in her search, illegal
    roof climbs queued as dead ends) on the boards with buildings, from
    ground starts and others, with and without a blocked hex and its verdict."""
    rng = random.Random(20261216)
    names = sorted(n for n in boards if any(boards[n]._bldg_cf[x][y] > 0
                                            for x in range(boards[n].width)
                                            for y in range(boards[n].height)))
    assert names
    illegal = 0
    for _ in range(300):
        bd = boards[rng.choice(names)]
        sx, sy, sf = rng.randrange(bd.width), rng.randrange(bd.height), rng.randrange(6)
        walk = rng.randint(1, 8)
        run = walk + rng.randint(0, 6)
        kw = _random_kw(rng, bd, sx, sy)
        kw.update(java_search=True, java_bsteps=True, want_acc=True)
        if kw["blocked_hex"] is not None and rng.random() < 0.5:
            kw["blocked_ok"] = rng.random() < 0.5
        a, b = _both(bd, sx, sy, sf, walk, run, rng.randint(2, 12), **kw)
        _assert_same(a, b)
        illegal += sum(1 for v in a[1].values() for e in v if e[8] == 2)
    assert c_calls == [300, 0]
    assert illegal > 0       # the illegal climbs were exercised


def test_an_illegal_roof_climb_is_queued_as_a_dead_end(boards):
    """Downtown, from (8, 16) facing 0 (the Jenner's round-1 trace, Java's
    ``[rl-search]`` log): the step into the 10-level building (8, 15) is
    searched at 1 + 10 MP and kept at its node with no step from it, never an
    output (MoveStep MOVE_ILLEGAL); without ``java_bsteps`` it is not searched."""
    bd = boards["Map Set 6/16x17 City (Downtown)"]
    assert bd.building_elev(8, 15) == 10 and bd.elevation(8, 15) == 0
    acc: dict = {}
    walk, run = mv._facing_bfs_deque(bd, 8, 16, 0, 7, 11, 5, backward=False, blocked_hex=(6, 2),
                                     java_search=True, java_bsteps=True, accepted_out=acc)
    dead = [e for v in acc.values() for e in v if e[8] == 2]
    assert [(e[0], e[1], e[2], e[3], e[6]) for e in dead if (e[0], e[1]) == (8, 15)] == [
        (8, 15, 0, 11, ((8, 15),))]
    assert all((x, y) != (8, 15) for x, y, _f in list(walk) + list(run))
    acc2: dict = {}
    mv._facing_bfs_deque(bd, 8, 16, 0, 7, 11, 5, backward=False, blocked_hex=(6, 2),
                         java_search=True, accepted_out=acc2)
    assert not any(e[8] == 2 for v in acc2.values() for e in v)
    assert (8, 15, 0) not in acc2


def test_blocked_ok_and_force_block_match_the_python_body(boards, c_calls):
    """The caller's verdict on the blocked hex (*blocked_ok*, the level-aware
    stacking check: True = no blocked hex, False = blocked outright, the
    compiled form's ``force_block``; None = the roof rule) on random searches
    of every board, half of them with the blocked hex on a building hex (the
    case the verdict exists for, from a roof half the time: there the roof
    rule lets a step into a taller building) and the rest anywhere near the
    start. Each verdict changes the result of some search (the counts)."""
    rng = random.Random(20261201)
    names = sorted(boards)
    n = 0
    seen = set()
    differs = {True: 0, False: 0}
    for _ in range(360):
        bd = boards[rng.choice(names)]
        bldg = [(x, y) for x in range(bd.width) for y in range(bd.height) if bd._bldg_cf[x][y] > 0]
        sx, sy, sf = rng.randrange(bd.width), rng.randrange(bd.height), rng.randrange(6)
        if bldg and rng.random() < 0.5:
            sx, sy = rng.choice(bldg)       # on a roof: the roof rule may let it in
        if bldg and rng.random() < 0.5:
            near = [h for h in bldg if bd.hex_distance(sx, sy, *h) <= 4]
            kw = _random_kw(rng, bd, sx, sy, special=near or bldg)
            kw["blocked_hex"] = rng.choice(near or bldg)
        else:
            kw = _random_kw(rng, bd, sx, sy)
        ok = rng.choice([None, True, False])
        kw["blocked_ok"] = ok
        seen.add((ok, kw["blocked_hex"] is not None))
        walk = rng.randint(1, 8)
        args = (bd, sx, sy, sf, walk, walk + rng.randint(0, 6), rng.randint(2, 12))
        a, b = _both(*args, **kw)
        _assert_same(a, b)
        n += 1
        if ok is not None and kw["blocked_hex"] is not None:
            # the verdict matters here: the roof rule's search differs
            r, _ = _call(*args, **dict(kw, blocked_ok=None, want_acc=False))
            differs[ok] += repr(r) != repr(a[0])
            n += 1
    # a refused hex the roof rule lets in: from a roof onto a building taller
    # than 2 (calcElevation puts the step on its ground floor) -- every such
    # pair of Downtown, a light unit, both verdicts against the roof rule
    down = boards[DOWNTOWN]
    for x in range(down.width):
        for y in range(down.height):
            if down._bldg_cf[x][y] <= 0:
                continue
            for d in range(6):
                nx, ny = down.neighbor_table[x][y][d]
                if (nx < 0 or down._bldg_cf[nx][ny] <= 0 or down.mp_cost_table[x][y][d] < 0
                        or not mv._building_allows_stacking(down, x, y, nx, ny)):
                    continue
                for ok in (False, True):
                    kw = dict(blocked_hex=(nx, ny), blocked_ok=ok, unit_tonnage=20,
                              java_search=bool(d % 2), backward=False)
                    args = (down, x, y, d, 4, 6, 5)
                    a, b = _both(*args, **kw)
                    _assert_same(a, b)
                    r, _ = _call(*args, **dict(kw, blocked_ok=None, want_acc=False))
                    differs[ok] += repr(r) != repr(a[0])
                    n += 2
    assert differs[True] > 0 and differs[False] > 0, differs
    assert seen == {(o, h) for o in (None, True, False) for h in (True, False)}
    assert c_calls == [n, 0]


def _near(bd, hexes, r):
    out = set()
    for x, y in hexes:
        for dx in range(-r, r + 1):
            for dy in range(-r, r + 1):
                if 0 <= x + dx < bd.width and 0 <= y + dy < bd.height:
                    out.add((x + dx, y + dy))
    return sorted(out)


def test_searches_at_the_bridge_and_deep_water(boards, c_calls):
    """Starts on and around BattleForce 2's bridge (over depth-1 water) and the
    Downtown depth-2 hex, blocked hexes on them, weights around the bridge's CF."""
    rng = random.Random(7)
    cases = []
    bf2, down = boards[BF2], boards[DOWNTOWN]
    bridges = [(x, y) for x in range(bf2.width) for y in range(bf2.height)
               if bf2._bridge_cf[x][y] > 0]
    deep = [(x, y) for x in range(down.width) for y in range(down.height)
            if down._depth[x][y] >= 2]
    assert bridges and deep
    cf = bf2._bridge_cf[bridges[0][0]][bridges[0][1]]
    cases += [(bf2, h, bridges) for h in _near(bf2, bridges, 2)]
    cases += [(down, h, deep) for h in _near(down, deep, 2)]
    n = 0
    for bd, (sx, sy), special in cases:
        for _ in range(6):
            walk = rng.randint(2, 7)
            kw = _random_kw(rng, bd, sx, sy, special)
            if rng.random() < 0.5:
                kw["unit_tonnage"] = cf + rng.choice([-1, 0, 1, 20])
            a, b = _both(bd, sx, sy, rng.randrange(6), walk, walk + rng.randint(0, 5),
                         rng.choice([3, 5, 8, 11]), **kw)
            _assert_same(a, b)
            n += 1
    assert c_calls == [n, 0]


def _deepen(board, hexes_depths):
    """A snapshot of *board* with the water at *hexes_depths* made deeper."""
    from megamek_gym.sim.board import Terrain
    b = board.snapshot()
    for (x, y), d in hexes_depths.items():
        b._depth[x][y] = d
        b._terr[x][y] = int(Terrain.WATER)
    for (x, y) in hexes_depths:
        b._rebuild_cost_entries(x, y)
        for nd in range(6):
            nx, ny = b.neighbor_table[x][y][nd]
            if nx >= 0:
                b._rebuild_cost_entries(nx, ny)
    return b


def test_water_of_depth_three_and_more(boards, c_calls):
    """water_psr_modifier is +1 for every depth >= 3; the compiled form caps the
    depth there. No supported board has such water: a synthetic one, a bridge
    over it included."""
    bf2 = boards[BF2]
    water = [(x, y) for x in range(bf2.width) for y in range(bf2.height)
             if bf2._depth[x][y] == 1 and bf2._bridge_cf[x][y] == 0]
    depths = {h: 3 + i % 3 for i, h in enumerate(water[:12])}
    bridge = next((x, y) for x in range(bf2.width) for y in range(bf2.height)
                  if bf2._bridge_cf[x][y] > 0)
    depths[bridge] = 4
    bd = _deepen(bf2, depths)
    rng = random.Random(3)
    seen_deep = False
    n = 0
    for (sx, sy) in _near(bd, list(depths), 2)[:60]:
        for java in (False, True):
            kw = _random_kw(rng, bd, sx, sy, list(depths))
            kw.update(java_search=java, backward=False, has_just_stood=False,
                      prone_stand_cost=0)
            a, b = _both(bd, sx, sy, rng.randrange(6), 5, 8, 5, **kw)
            _assert_same(a, b)
            n += 1
            deep_mult = mv._PSR_PROBS[5 + mv.water_psr_modifier(3)]
            seen_deep |= any(abs(v[2] - deep_mult) < 1e-12 for v in a[0][0].values())
    assert seen_deep          # some path entered the deep water once
    assert c_calls == [n, 0]


def test_a_path_too_long_for_the_compiled_form_runs_the_python_body(boards, c_calls):
    bd = boards[BF2]
    a, b = _both(bd, 0, 0, 2, 90, 90, 5, java_search=True)   # paths of 77 hexes
    assert c_calls == [0, 1]
    _assert_same(a, b)


@pytest.mark.parametrize("label,args,kw", [
    ("start x = width", (16, 3, 0), {}),
    ("start x far off the board", (40, 3, 0), {}),
    ("start y = height", (3, 17, 0), {}),
    ("start x = -1", (-1, 3, 0), {}),
    ("start y = -1", (3, -1, 0), {}),
    ("facing -1", (3, 3, -1), {}),
    ("facing 6", (3, 3, 6), {}),
    ("start_facings with 7", (3, 3, 0), {"start_facings": [0, 7]}),
    ("start_facings with -1", (3, 3, 0), {"start_facings": [-1, 2]}),
    ("float tonnage", (3, 3, 0), {"unit_tonnage": 30.0}),
    ("bool tonnage", (3, 3, 0), {"unit_tonnage": True}),
    ("float start", (3.0, 3, 0), {}),
    ("huge get-up cost", (3, 3, 0), {"java_search": True, "has_just_stood": True,
                                     "prone_stand_cost": 1 << 40}),
    ("list blocked hex", (3, 3, 0), {"blocked_hex": [4, 3]}),
    ("float blocked hex", (3, 3, 0), {"blocked_hex": (4.0, 3)}),
    ("blocked hex off the board", (3, 3, 0), {"blocked_hex": (99, 99)}),
    ("float piloting", (3, 3, 0), {"piloting": 5.0}),
])
def test_inputs_the_compiled_form_does_not_take_run_the_python_body(
        boards, c_calls, label, args, kw):
    kw = dict(kw)
    walk = kw.pop("walk", 5)
    piloting = kw.pop("piloting", 5)
    a, b = _both(boards[BF2], *args, walk, walk + 3, piloting, **kw)
    _assert_same(a, b)
    if label != "blocked hex off the board":
        assert c_calls[0] == 0, label


def test_numpy_ints_run_the_python_body(boards, c_calls):
    np = pytest.importorskip("numpy")
    a, b = _both(boards[BF2], np.int64(3), 3, 0, 5, 8, 5)
    _assert_same(a, b)
    assert c_calls == [0, 0]


def _odd_board(bd, what):
    b = bd.snapshot()
    if what == "float depth":                 # the reviewer's error-path case
        b._depth = [col[:] for col in b._depth]
        b._depth[8][8] = 1.5
    elif what == "tuple tables":
        b.mp_cost_table = tuple(tuple(tuple(r) for r in col) for col in b.mp_cost_table)
        b._depth = tuple(tuple(col) for col in b._depth)
    elif what == "bool cf":
        b._bldg_cf = [col[:] for col in b._bldg_cf]
        b._bldg_cf[6][6] = True
    elif what == "short depth column":
        b._depth = [col[:] for col in b._depth]
        b._depth[8] = b._depth[8][:5]
    elif what == "neighbour off the grid":
        b.neighbor_table = [[row[:] for row in col] for col in b.neighbor_table]
        b.neighbor_table[6][6][0] = (6, 40)
    elif what == "huge cost":
        b.mp_cost_table = [[row[:] for row in col] for col in b.mp_cost_table]
        b.mp_cost_table[6][6][0] = 1 << 40
    return b


@pytest.mark.parametrize("what", ["float depth", "tuple tables", "bool cf",
                                  "short depth column", "neighbour off the grid",
                                  "huge cost"])
def test_board_tables_the_compiled_form_does_not_reproduce(boards, c_calls, what):
    """Python accepts these (or raises); the compiled form declines and the
    Python body gives its own answer. Tuples are read, not declined."""
    bd = _odd_board(boards[BF2], what)
    for sf in range(6):
        for java in (False, True):
            a, b = _both(bd, 6, 7, sf, 6, 9, 5, java_search=java, unit_tonnage=30)
            _assert_same(a, b)
    if what == "tuple tables":
        assert c_calls == [12, 0]
    else:
        assert c_calls[1] > 0


def test_replaced_mirrored_functions_run_the_python_body(boards, c_calls, monkeypatch):
    """A monkeypatched helper the C code mirrors is honoured (Python body)."""
    real = mv._step_target

    def no_backward_climb(board, nb, cost, elev, bcf, kcf, dep, cx, cy, cf, backward, *rest):
        out = real(board, nb, cost, elev, bcf, kcf, dep, cx, cy, cf, backward, *rest)
        return None if out is not None and out[5] else out   # no backward steps
    bd = boards["Map Set 3/16x17 Desert Mountain 2"]
    plain = _call(bd, 8, 8, 0, 5, 8, 5, backward=True)
    monkeypatch.setattr(mv, "_step_target", no_backward_climb)
    patched = _call(bd, 8, 8, 0, 5, 8, 5, backward=True)
    assert c_calls[0] == 1                                    # only the unpatched call
    assert repr(plain) != repr(patched)


def test_direct_calls_with_bad_arguments_raise(boards, compiled_pathfind):
    """The module's own checks (movement never passes these): ValueError, no
    out-of-bounds read (tests/test_pathfind_ext.py also runs under ASAN in the
    entry's review addendum)."""
    bd = boards[BF2]
    base = [bd.neighbor_table, bd.mp_cost_table, bd.elev_diff_table, bd._bridge_cf,
            bd._bldg_cf, bd._depth, bd.width, bd.height, 3, 3, [0], 0, 5, 8, False, False,
            -1, -1, 0, False, False, False, 0, False, 1.0, 1.0, 1.0]

    def call(**over):
        idx = {"sx": 8, "sy": 9, "facings": 10, "init": 11, "walk": 12, "bx": 16, "by": 17,
               "W": 6, "H": 7}
        args = list(base)
        for k, v in over.items():
            args[idx[k]] = v
        return compiled_pathfind.facing_bfs_deque(*args)
    assert call() is not None
    for over in ({"sx": 16}, {"sx": -1}, {"sy": 17}, {"sy": -1}, {"facings": [-1]},
                 {"facings": [6]}, {"facings": [0, 7]}, {"facings": [True]},
                 {"init": 3}, {"walk": 1 << 25}, {"bx": 99, "by": 3}, {"bx": 3, "by": -1},
                 {"W": 0}, {"W": 5000, "H": 5000}):
        with pytest.raises(ValueError):
            call(**over)
    # the start hex is checked against W / H, the tables against their own size
    assert call(W=40, sx=30) is None


# -- which build is used --------------------------------------------------------

def test_a_build_from_other_sources_is_not_used(monkeypatch):
    import types
    from megamek_gym.sim.pathfind_source import source_fingerprint
    fake = types.ModuleType("_megamek_pathfind")
    fake.SOURCE_HASH = "0" * 64
    fake.BUILD_ROOT = "/elsewhere"
    fake.__file__ = "stale.so"
    monkeypatch.setitem(sys.modules, "_megamek_pathfind", fake)
    monkeypatch.delenv("MEGAMEK_PURE_PYTHON_PATHFIND", raising=False)
    monkeypatch.setenv("MEGAMEK_PATHFIND_WARNED", "")       # restored after the test
    with pytest.warns(RuntimeWarning, match="built from other sources.*/elsewhere"):
        assert mv._load_pathfind() is None
    assert mv.PATHFIND_STATUS["form"] == "python"
    assert os.environ["MEGAMEK_PATHFIND_WARNED"] == "1"
    fake.SOURCE_HASH = source_fingerprint()
    assert mv._load_pathfind() is fake
    assert mv.PATHFIND_STATUS["form"] == "compiled"
    monkeypatch.setenv("MEGAMEK_PURE_PYTHON_PATHFIND", "1")
    assert mv._load_pathfind() is None
    assert "MEGAMEK_PURE_PYTHON_PATHFIND" in mv.PATHFIND_STATUS["reason"]
    monkeypatch.setattr(mv, "_pathfind", mv._load_pathfind())


def test_the_fingerprint_covers_the_mirrored_python(tmp_path):
    """A change to movement.py, board.py or inside.py (whose search and choice
    ``step_search`` / ``choose_paths`` mirror, T-772), not only _pathfind.c,
    makes a build stale."""
    from megamek_gym.sim.pathfind_source import MIRRORED_SOURCES, source_fingerprint
    sim = Path(mv.__file__).parent
    assert set(MIRRORED_SOURCES) == {"_pathfind.c", "movement.py", "board.py", "inside.py"}
    for name in MIRRORED_SOURCES:
        shutil.copy(sim / name, tmp_path / name)
    assert source_fingerprint(tmp_path) == source_fingerprint(sim)
    for name in MIRRORED_SOURCES:
        f = tmp_path / name
        orig = f.read_bytes()
        f.write_bytes(orig + b"\n")
        assert source_fingerprint(tmp_path) != source_fingerprint(sim), name
        f.write_bytes(orig)


def _missing_import(monkeypatch):
    monkeypatch.setitem(sys.modules, "_megamek_pathfind", None)    # import fails
    monkeypatch.delenv("MEGAMEK_PURE_PYTHON_PATHFIND", raising=False)
    monkeypatch.setenv("MEGAMEK_PATHFIND_WARNED", "")       # restored after the test
    monkeypatch.delenv("MEGAMEK_EXPECT_COMPILED_PATHFIND", raising=False)


def test_a_build_for_another_python_warns_once(monkeypatch, tmp_path, recwarn):
    _missing_import(monkeypatch)
    (tmp_path / "_megamek_pathfind.cpython-399-x86_64-linux-gnu.so").write_bytes(b"")
    monkeypatch.setattr(sys, "path", [str(tmp_path)] + sys.path)
    assert mv._load_pathfind() is None
    assert mv._load_pathfind() is None
    msgs = [str(w.message) for w in recwarn if issubclass(w.category, RuntimeWarning)]
    assert len(msgs) == 1 and "cpython-399" in msgs[0]
    assert "cannot be imported" in mv.PATHFIND_STATUS["reason"]
    monkeypatch.setattr(mv, "_pathfind", None)


def test_no_build_is_silent_unless_expected(monkeypatch, recwarn):
    _missing_import(monkeypatch)
    monkeypatch.setattr(mv, "_builds_on_path", lambda: [])
    assert mv._load_pathfind() is None
    assert not [w for w in recwarn if issubclass(w.category, RuntimeWarning)]
    assert mv.PATHFIND_STATUS == {"form": "python",
                                  "reason": "not built (tools/build_pathfind.py)"}
    monkeypatch.setenv("MEGAMEK_EXPECT_COMPILED_PATHFIND", "1")
    with pytest.warns(RuntimeWarning, match="not built"):
        assert mv._load_pathfind() is None
    monkeypatch.setattr(mv, "_pathfind", None)


def _python(code, env_extra, pythonpath):
    env = {k: v for k, v in os.environ.items()
           if not k.startswith("MEGAMEK_") or k == "MEGAMEK_TORCH_THREADS"}
    env.update(env_extra, PYTHONPATH=os.pathsep.join(str(p) for p in pythonpath))
    return subprocess.run([sys.executable, "-W", "always", "-c", code], capture_output=True,
                          text=True, env=env, check=True, cwd=pythonpath[0])


STATUS = ("import megamek_gym.sim.movement as m, json; "
          "print(json.dumps(m.pathfind_status())); print(m.__file__)")


def test_pure_python_switch_and_warning_once_per_process_tree(pathfind_module):
    build_dir = Path(pathfind_module.__file__).parent
    import json
    for val, form in (("1", "python"), ("0", "compiled")):
        out = _python(STATUS, {"MEGAMEK_PURE_PYTHON_PATHFIND": val}, [build_dir, ROOT])
        assert json.loads(out.stdout.splitlines()[0])["form"] == form
        assert out.stdout.splitlines()[1].startswith(str(ROOT))
    # a parent that warned already: a child process stays quiet, same status
    blocked = "import sys; sys.modules['_megamek_pathfind'] = None\n" + STATUS
    out = _python(blocked, {"MEGAMEK_EXPECT_COMPILED_PATHFIND": "1"}, [ROOT])
    assert "compiled pathfinder not used" in out.stderr
    out = _python(blocked, {"MEGAMEK_EXPECT_COMPILED_PATHFIND": "1",
                            "MEGAMEK_PATHFIND_WARNED": "1"}, [ROOT])
    assert "compiled pathfinder not used" not in out.stderr
    assert json.loads(out.stdout.splitlines()[0])["form"] == "python"


DRIFT_OLD = "if step_backward and elev_diff[cx][cy][move_dir] != 0:"
DRIFT_NEW = "if step_backward and elev_diff[cx][cy][move_dir] > 1:  # DRIFT"
SEARCHES = ("import megamek_gym.sim.movement as m, json, sys\n"
            "from megamek_gym.config import MegaMekConfig\n"
            "from megamek_gym.sim.env import MegaMekSimEnv\n"
            "bd = MegaMekSimEnv._load_board(MegaMekConfig("
            "board='Map Set 3/16x17 Desert Mountain 2', megamek_dir=sys.argv[1]))\n"
            "out = [repr(m._facing_bfs_deque(bd, x, y, f, 5, 8, 5, backward=True))"
            " for x in range(2, 14, 3) for y in range(2, 15, 3) for f in range(6)]\n"
            "print(json.dumps([m.pathfind_status(), out]))\n")


def test_a_rule_changed_in_the_python_mirror_is_not_ignored(pathfind_module, tmp_path,
                                                            megamek_dir, megamek_boards_dir):
    """The review's drift scenario: a built module beside a tree whose
    ``_step_target`` changed (here: a copy of the package, as a worktree whose
    _pathfind.c is unchanged would be). The build must not be used, and the
    changed rule must change the searches. A byte-identical copy uses the build."""
    import json
    build_dir = Path(pathfind_module.__file__).parent

    def tree(name, drift):
        t = tmp_path / name
        shutil.copytree(ROOT / "megamek_gym", t / "megamek_gym",
                        ignore=shutil.ignore_patterns("__pycache__"))
        if drift:
            f = t / "megamek_gym" / "sim" / "movement.py"
            src = f.read_text()
            assert src.count(DRIFT_OLD) == 1
            f.write_text(src.replace(DRIFT_OLD, DRIFT_NEW))
        return t

    def run(t):
        out = subprocess.run(
            [sys.executable, "-W", "always", "-c", SEARCHES, megamek_dir],
            capture_output=True, text=True, check=True, cwd=t,
            env={**{k: v for k, v in os.environ.items() if not k.startswith("MEGAMEK_")},
                 "PYTHONPATH": f"{t}{os.pathsep}{build_dir}"})
        status, res = json.loads(out.stdout)
        return status, res, out.stderr

    same_status, same, _ = run(tree("same", False))
    drift_status, drifted, stderr = run(tree("drift", True))
    assert same_status["form"] == "compiled"
    assert drift_status["form"] == "python"
    assert "built from other sources" in drift_status["reason"]
    assert "compiled pathfinder not used" in stderr
    assert sum(a != b for a, b in zip(same, drifted)) > 0       # the change is honoured


# --- second review (2026-11-26) ---------------------------------------------

def test_a_one_shot_start_facings_iterable_is_read_once(boards, c_calls):
    """A generator of start facings is materialised before the compiled form
    sees it: when the compiled form declines (a float facing), the Python body
    gets the same facings, not an exhausted generator."""
    bd = boards[BF2]

    def both(facings):
        compiled = _call(bd, 5, 5, 0, 5, 8, 5, start_facings=(f for f in facings))
        saved = mv._pathfind
        mv._pathfind = None
        try:
            python = _call(bd, 5, 5, 0, 5, 8, 5, start_facings=(f for f in facings))
        finally:
            mv._pathfind = saved
        return compiled, python

    a, b = both((0, 3.0))                      # declined: the Python body's answer
    assert c_calls[0] == 0
    _assert_same(a, b)
    assert a[0][0] == "raised"                 # as with the list [0, 3.0]
    assert a[0] == _call(bd, 5, 5, 0, 5, 8, 5, start_facings=[0, 3.0])[0]
    a, b = both((0, 3))                        # answered by the compiled form
    assert c_calls[0] == 1
    _assert_same(a, b)
    assert repr(a[0]) == repr(_call(bd, 5, 5, 0, 5, 8, 5, start_facings=[0, 3])[0])


def test_a_replaced_turn_limit_or_step_constant_runs_the_python_body(boards, c_calls,
                                                                     monkeypatch):
    """_pathfind.c hard-codes MAXC 3 and the step enum: a changed module value
    is honoured (Python body), and the turn limit does change the search."""
    bd = boards[BF2]
    plain = _call(bd, 6, 7, 0, 6, 9, 5, free_turns=True)
    assert c_calls[0] == 1
    monkeypatch.setattr(mv, "_MAX_CONSEC_TURNS", 1)
    patched = _call(bd, 6, 7, 0, 6, 9, 5, free_turns=True)
    assert c_calls[0] == 1                                    # declined in Python
    saved = mv._pathfind
    mv._pathfind = None
    try:
        python = _call(bd, 6, 7, 0, 6, 9, 5, free_turns=True)
    finally:
        mv._pathfind = saved
    assert repr(patched) == repr(python)
    assert repr(patched) != repr(plain)
    monkeypatch.setattr(mv, "_MAX_CONSEC_TURNS", 3)
    assert not mv._mirrors_replaced(bd)
    monkeypatch.setattr(mv, "_STEP_FORWARD", 11)
    assert mv._mirrors_replaced(bd)


def test_a_board_subclass_overriding_on_bridge_deck_runs_the_python_body(boards, c_calls):
    """``on_bridge_deck`` is mirrored as ``bridge_cf > 0``: a subclass (or an
    instance attribute) overriding it is honoured by the Python body only."""
    from megamek_gym.sim.board import Board

    class NoDecks(Board):
        def on_bridge_deck(self, x, y):
            return False

    bd, bridge = next((b, (x, y)) for b in boards.values() for x in range(b.width)
                      for y in range(b.height) if b._bridge_cf[x][y] > 0)
    plain = bd.snapshot()
    sub = bd.snapshot()
    sub.__class__ = NoDecks
    assert not mv._mirrors_replaced(plain) and mv._mirrors_replaced(sub)
    for f in range(6):
        a, b = _both(sub, *bridge, f, 6, 9, 5, unit_tonnage=30)
        _assert_same(a, b)
    assert c_calls[0] == 0
    inst = bd.snapshot()
    inst.on_bridge_deck = lambda x, y: False
    assert mv._mirrors_replaced(inst)
    _call(plain, *bridge, 0, 6, 9, 5, unit_tonnage=30)
    assert c_calls[0] == 1


def test_require_compiled_if_expected(monkeypatch):
    """MEGAMEK_EXPECT_COMPILED_PATHFIND: the entry points' start check exits
    when the Python body runs, and is silent otherwise."""
    monkeypatch.setattr(mv, "_pathfind", None)
    monkeypatch.delenv("MEGAMEK_EXPECT_COMPILED_PATHFIND", raising=False)
    mv.require_compiled_if_expected()                      # not expected: no check
    monkeypatch.setenv("MEGAMEK_EXPECT_COMPILED_PATHFIND", "0")
    mv.require_compiled_if_expected()
    monkeypatch.setenv("MEGAMEK_EXPECT_COMPILED_PATHFIND", "1")
    monkeypatch.setattr(mv, "PATHFIND_STATUS", {"form": "python", "reason": "not built"})
    with pytest.raises(SystemExit, match="MEGAMEK_EXPECT_COMPILED_PATHFIND.*not built"):
        mv.require_compiled_if_expected()
    monkeypatch.setattr(mv, "PATHFIND_STATUS", {"form": "compiled", "reason": "built"})
    with pytest.raises(SystemExit, match="disabled at run time"):
        mv.require_compiled_if_expected()                  # _pathfind is None
    monkeypatch.setattr(mv, "_pathfind", object())
    mv.require_compiled_if_expected()


def _entry_env(**extra):
    # The workstation variables stay (MEGAMEK_WS=off, MEGAMEK_WS_JOB): eval.py
    # would otherwise become a job of its own and wait for admission behind
    # this very suite (megamek_gym/workstation.py `inside_job`).
    env = {k: v for k, v in os.environ.items()
           if not k.startswith("MEGAMEK_") or k.startswith("MEGAMEK_WS")}
    env.update(PYTHONPATH=str(ROOT), MEGAMEK_EXPECT_COMPILED_PATHFIND="1",
               MEGAMEK_PURE_PYTHON_PATHFIND="1", **extra)
    return env


def test_eval_fails_at_start_when_the_compiled_form_is_expected(tmp_path, megamek_dir):
    out = subprocess.run([sys.executable, str(ROOT / "eval.py"), "--random",
                          "--num-episodes", "1", "--megamek-dir", megamek_dir], capture_output=True, text=True,
                         cwd=tmp_path, env=_entry_env(), timeout=300)
    assert out.returncode == 1, out.stderr[-2000:]
    assert "MEGAMEK_EXPECT_COMPILED_PATHFIND is set" in out.stderr
    assert "MEGAMEK_PURE_PYTHON_PATHFIND set" in out.stderr


def test_train_fails_at_start_when_the_compiled_form_is_expected(tmp_path, megamek_dir,
                                                                 megamek_boards_dir):
    import json
    out = subprocess.run([sys.executable, str(ROOT / "train_ppo.py"), "--num-envs", "1",
                          "--total-timesteps", "64", "--num-steps", "64",
                          "--megamek-dir", megamek_dir],
                         capture_output=True, text=True, cwd=tmp_path, env=_entry_env(),
                         timeout=300)
    assert out.returncode == 1, out.stderr[-2000:]
    assert "MEGAMEK_EXPECT_COMPILED_PATHFIND is set" in out.stderr
    records = list((tmp_path / "runs").glob("*/run.json"))
    assert len(records) == 1
    rec = json.loads(records[0].read_text())
    assert rec["status"] == "crashed" and "MEGAMEK_EXPECT_COMPILED_PATHFIND" in rec["error"]
    assert rec["pathfind"]["form"] == "python"


def _tree_with_builder(tmp_path, name):
    t = tmp_path / name
    shutil.copytree(ROOT / "megamek_gym", t / "megamek_gym",
                    ignore=shutil.ignore_patterns("__pycache__"))
    (t / "tools").mkdir()
    shutil.copy(ROOT / "tools" / "build_pathfind.py", t / "tools" / "build_pathfind.py")
    return t


def test_a_rebuild_after_editing_mirrored_python_takes(pathfind_builder, tmp_path):
    """The reviewer's case: build, edit only movement.py (or board.py, or
    inside.py), rebuild
    into the same directory. setuptools alone skipped that build (the .so newer
    than _pathfind.c) and left the stale module; the rebuild must take, and the
    tree must run the compiled form."""
    import json
    t = _tree_with_builder(tmp_path, "tree")
    lib = tmp_path / "lib"
    env = {k: v for k, v in os.environ.items() if not k.startswith("MEGAMEK_")}
    env["PYTHONPATH"] = f"{t}{os.pathsep}{lib}"

    def build():
        return subprocess.run([sys.executable, str(t / "tools" / "build_pathfind.py"),
                               "--build-lib", str(lib)], capture_output=True, text=True,
                              cwd=t, env=env)

    def status():
        out = subprocess.run([sys.executable, "-W", "always", "-c", STATUS],
                             capture_output=True, text=True, cwd=t, env=env, check=True)
        return json.loads(out.stdout.splitlines()[0])

    assert build().returncode == 0
    assert status()["form"] == "compiled"
    for name in ("movement.py", "board.py", "inside.py"):
        f = t / "megamek_gym" / "sim" / name
        f.write_text(f.read_text() + "\n# edited after the build\n")
        assert status()["form"] == "python"                 # stale until rebuilt
        out = build()
        assert out.returncode == 0, out.stderr
        assert status()["form"] == "compiled", name


def test_a_build_that_leaves_a_stale_module_fails(pathfind_module, tmp_path, monkeypatch):
    """When the compile step does nothing (setuptools skipping it), the build
    exits non-zero instead of leaving a module of other sources in place."""
    t = _tree_with_builder(tmp_path, "tree")
    lib = tmp_path / "lib"
    lib.mkdir()
    shutil.copy(pathfind_module.__file__, lib / Path(pathfind_module.__file__).name)
    f = t / "megamek_gym" / "sim" / "movement.py"
    f.write_text(f.read_text() + "\n# edited\n")
    import setuptools
    monkeypatch.setattr(setuptools, "setup", lambda **kw: None)     # the skipped build
    monkeypatch.syspath_prepend(str(t / "tools"))
    monkeypatch.delitem(sys.modules, "build_pathfind", raising=False)
    import build_pathfind as bp
    assert Path(bp.__file__).parent == t / "tools"
    with pytest.raises(bp.BuildError, match="carries SOURCE_HASH"):
        bp.build(lib, quiet=True)
    tool = str(t / "tools" / "build_pathfind.py")
    out = subprocess.run([sys.executable, "-c",
                          "import sys, setuptools; setuptools.setup = lambda **kw: None; "
                          f"sys.argv = ['b', '--build-lib', {str(lib)!r}]; "
                          f"exec(open({tool!r}).read(), "
                          f"{{'__name__': '__main__', '__file__': {tool!r}}})"],
                         capture_output=True, text=True, cwd=t)
    assert out.returncode == 1 and "carries SOURCE_HASH" in out.stderr
    monkeypatch.delitem(sys.modules, "build_pathfind", raising=False)


def test_the_test_build_cache_is_private_and_keyed_by_compiler_flags(tmp_path, monkeypatch):
    import stat
    import tempfile
    from conftest import _private_cache_dir, pathfind_cache_key
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path))
    d = _private_cache_dir()
    assert d.parent == tmp_path and str(os.getuid()) in d.name
    assert stat.S_IMODE(os.lstat(d).st_mode) == 0o700
    assert _private_cache_dir() == d                       # reused
    d.chmod(0o777)                                         # someone else could write
    with pytest.raises(RuntimeError, match="not a private directory"):
        _private_cache_dir()
    d.rmdir()
    d.symlink_to(tmp_path)                                 # a planted link
    with pytest.raises(RuntimeError, match="not a private directory"):
        _private_cache_dir()
    for k in ("CC", "CFLAGS", "LDFLAGS", "CPPFLAGS", "LDSHARED"):
        monkeypatch.delenv(k, raising=False)
    base = pathfind_cache_key("f" * 64)
    assert pathfind_cache_key("f" * 64) == base
    monkeypatch.setenv("CFLAGS", "-fsanitize=address")
    assert pathfind_cache_key("f" * 64) != base
    monkeypatch.delenv("CFLAGS")
    monkeypatch.setenv("CC", "clang")
    assert pathfind_cache_key("f" * 64) != base
    monkeypatch.delenv("CC")
    assert pathfind_cache_key("f" * 64, tag="x") != base
