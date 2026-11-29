"""Line-of-sight table after a terrain change (no JVM): ``LazyLosTable``
computes each pair on first read and must equal an eager ``LosTable`` built on
the same terrain, on every hex pair and every field, after one collapse, after
a second, and on clones taken before / after; its ``effects`` cache never
serves an entry of another terrain generation; the pristine shared table is
never touched by a game whose terrain changed."""

import random
from pathlib import Path

import numpy as np
import pytest

from megamek_gym.sim.board import Board
from megamek_gym.sim.game import _PRISTINE_LOS_CACHE, Game
from megamek_gym.sim.los import LazyLosTable, LosTable, compute_los, los_effects

# Two buildings far apart on Downtown; LOS (12,0) -> (12,2) runs through (12,1)
FIRST, SECOND = (12, 1), None


@pytest.fixture(scope="module")
def downtown(megamek_dir):
    if megamek_dir is None:
        pytest.skip("--megamek-dir not provided")
    path = Path(megamek_dir) / "megamek/data/boards/Map Set 6/16x17 City (Downtown).board"
    if not path.exists():
        pytest.skip("City (Downtown) board not found")
    return Board.from_file(path)


def _second_building(board: Board) -> tuple[int, int]:
    """A building hex at least 6 hexes from FIRST."""
    for y in range(board.height):
        for x in range(board.width):
            if board.has_building(x, y) and board.hex_distance(x, y, *FIRST) >= 6:
                return x, y
    raise AssertionError("no second building")


def _game(board: Board) -> Game:
    g = Game("Locust LCT-1V", "Locust LCT-1V", rl_start=(0, 0), opp_starts=(15, 16),
             board=board, rng=random.Random(1))
    g.reset(seed=1)
    return g


def _assert_full_equal(table: LosTable, terrain: Board) -> None:
    """Every pair and field of *table* equals an eager build on *terrain*,
    read through the accessors in a mixed order (the first read of a pair is
    has_los, terrain_modifier, has_partial_cover or effects in turn)."""
    ref = LosTable(terrain)
    w, h = terrain.width, terrain.height
    n = w * h
    ref_np = np.asarray(ref._los, dtype=np.bool_).reshape(n, n)
    # a block first (reach.py's read): only its pairs are computed
    rows, cols = np.arange(0, n, 3), np.arange(1, n, 5)
    assert (table.los_block(rows, cols) == ref_np[rows][:, cols]).all()
    i = 0
    for y1 in range(h):
        for x1 in range(w):
            for y2 in range(h):
                for x2 in range(w):
                    flat = (y1 * w + x1) * w * h + y2 * w + x2
                    want = (ref._los[flat], ref._mod[flat], ref._cover[flat])
                    k = i % 4
                    i += 1
                    if k == 0:
                        first = table.has_los(x1, y1, x2, y2) == want[0]
                    elif k == 1:
                        first = table.terrain_modifier(x1, y1, x2, y2) == want[1]
                    elif k == 2:
                        first = table.has_partial_cover(x1, y1, x2, y2) == want[2]
                    else:
                        first = table.effects(x1, y1, terrain.elevation(x1, y1) + 1,
                                              x2, y2, terrain.elevation(x2, y2) + 1) == want
                    assert first, (x1, y1, x2, y2, k)
                    got = (table.has_los(x1, y1, x2, y2), table.terrain_modifier(x1, y1, x2, y2),
                           table.has_partial_cover(x1, y1, x2, y2))
                    assert got == want, (x1, y1, x2, y2)
    every = np.arange(n)
    assert (table.los_block(every, every) == ref_np).all()
    assert table.los_flat() == ref._los
    assert table._mod == ref._mod and table._cover == ref._cover


def _pristine_copy(t: LosTable):
    return list(t._los), list(t._mod), list(t._cover), dict(t._state_cache)


def _assert_pristine_untouched(game: Game, board: Board, before) -> None:
    p = game._pristine_los_table
    assert type(p) is LosTable
    assert p.board is board and board._terrain_generation == 0
    assert _PRISTINE_LOS_CACHE[id(board)][1] is p
    assert (list(p._los), list(p._mod), list(p._cover)) == before[:3]
    # effects entries the pristine table caches are pristine-terrain values
    for (x1, y1, sa, x2, y2, ta, st), v in p._state_cache.items():
        assert v == los_effects(board, x1, y1, sa, x2, y2, ta, st)


def test_collapse_then_second_collapse_and_clone_after(downtown):
    game = _game(downtown)
    pristine = game.los_table
    assert type(pristine) is LosTable and pristine is game._pristine_los_table
    before = _pristine_copy(pristine)
    assert not pristine.has_los(12, 0, 12, 2)

    game.board.collapse_building(*FIRST)
    t1 = game.los_table
    assert isinstance(t1, LazyLosTable) and t1._terrain_generation == 1
    assert t1.board is not game.board          # computes on its own snapshot
    assert t1.has_los(12, 0, 12, 2)
    assert game.los_table is t1                # no rebuild per read
    terrain1 = game.board.snapshot()
    clone = game.clone(seed=3)
    assert clone.los_table is t1               # shared with the clone

    second = _second_building(downtown)
    game.board.collapse_building(*second)
    t2 = game.los_table
    assert isinstance(t2, LazyLosTable) and t2 is not t1 and t2._terrain_generation == 2
    terrain2 = game.board.snapshot()
    # the clone's table is read after the live board changed again: its
    # entries are still those of generation 1
    assert clone.los_table is t1
    _assert_full_equal(t1, terrain1)
    _assert_full_equal(t2, terrain2)
    _assert_pristine_untouched(game, downtown, before)
    game.reset(seed=2)
    assert game.los_table is pristine


def test_clone_before_collapse_and_clone_own_collapse(downtown):
    game = _game(downtown)
    pristine = game.los_table
    before = _pristine_copy(pristine)
    clone = game.clone(seed=5)
    assert clone.los_table is pristine
    game.board.collapse_building(*FIRST)
    assert clone.los_table is pristine         # the clone's terrain did not change
    assert isinstance(game.los_table, LazyLosTable)
    second = _second_building(downtown)
    clone.board.collapse_building(*second)
    ct = clone.los_table
    assert isinstance(ct, LazyLosTable) and ct is not game.los_table
    # same generation number on both boards, different terrain: each table
    # matches its own board
    assert ct._terrain_generation == game.los_table._terrain_generation == 1
    assert compute_los(clone.board, 12, 0, 12, 2) == ct.has_los(12, 0, 12, 2) is False
    assert game.los_table.has_los(12, 0, 12, 2) is True
    _assert_full_equal(ct, clone.board.snapshot())
    _assert_pristine_untouched(game, downtown, before)


def test_effects_cache_per_generation(downtown):
    game = _game(downtown)
    rng = random.Random(7)
    b = game.board
    w, h = b.width, b.height
    # pairs whose line crosses the first building plus a random sample
    pairs = [(12, 0, 12, 2), (12, 2, 12, 0), (11, 0, 13, 2), (12, 0, 12, 3)]
    pairs += [(rng.randrange(w), rng.randrange(h), rng.randrange(w), rng.randrange(h))
              for _ in range(150)]
    keys = []
    for x1, y1, x2, y2 in pairs:
        for ds in (-2, -1, 0, 1):
            for dt in (-1, 0, 1):
                for st in (True, False):
                    keys.append((x1, y1, b.elevation(x1, y1) + 1 + ds,
                                 x2, y2, b.elevation(x2, y2) + 1 + dt, st))
    tables = [game.los_table]
    terrains = [b.snapshot()]
    for k in keys:                             # warm the pristine cache
        tables[0].effects(*k)
    game.board.collapse_building(*FIRST)
    tables.append(game.los_table)
    terrains.append(game.board.snapshot())
    for k in keys:
        tables[1].effects(*k)
    game.board.collapse_building(*_second_building(downtown))
    tables.append(game.los_table)
    terrains.append(game.board.snapshot())
    changed = 0
    for k in keys:
        want = [los_effects(t, *k) for t in terrains]
        changed += want[0] != want[1]
        # read the newest table first, then the older ones again (cached)
        for table, value in reversed(list(zip(tables, want))):
            assert table.effects(*k) == value, k
    assert changed > 0                         # the sample sees the collapse
