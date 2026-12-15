"""Line-of-sight table after a terrain change (no JVM): ``LazyLosTable``
computes each pair on first read and must equal an eager ``LosTable`` built on
the same terrain, on every hex pair and every field, after one collapse, after
a second, and on clones taken before / after; its ``effects`` cache never
serves an entry of another terrain generation; the pristine shared table is
never touched by a game whose terrain changed.

The reference terrain of every full-pair check is built without the code
under test's own copy path: a fresh ``Board.from_file`` with the same
collapses applied (``_fresh``), not ``Board.snapshot()`` of the game's board."""

import random
from pathlib import Path

import numpy as np
import pytest

from megamek_gym.sim.board import Board
from megamek_gym.sim.game import _PRISTINE_LOS_CACHE, Game
from megamek_gym.sim.los import LazyLosTable, LosTable, compute_los, los_effects

# Two buildings far apart on Downtown; LOS (12,0) -> (12,2) runs through (12,1)
FIRST, SECOND = (12, 1), None


def _board_path(megamek_dir, name: str) -> Path:
    if megamek_dir is None:
        pytest.skip("--megamek-dir not provided")
    path = Path(megamek_dir) / "megamek/data/boards/Map Set 6" / name
    if not path.exists():
        pytest.skip(f"{name} not found")
    return path


@pytest.fixture(scope="module")
def downtown_path(megamek_dir):
    return _board_path(megamek_dir, "16x17 City (Downtown).board")


@pytest.fixture(scope="module")
def downtown(downtown_path):
    return Board.from_file(downtown_path)


def _fresh(path: Path, buildings=(), bridges=()) -> Board:
    """The terrain after the given collapses, from the board file: independent
    of ``Board.snapshot()`` and of every board a game holds."""
    b = Board.from_file(path)
    for hx in buildings:
        b.collapse_building(*hx)
    for hx in bridges:
        b.collapse_bridge(*hx)
    return b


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
    assert tuple(table.los_flat()) == ref._los
    assert tuple(table._mod) == ref._mod and tuple(table._cover) == ref._cover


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


def test_collapse_then_second_collapse_and_clone_after(downtown, downtown_path):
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
    terrain1 = _fresh(downtown_path, [FIRST])
    clone = game.clone(seed=3)
    assert clone.los_table is t1               # shared with the clone

    second = _second_building(downtown)
    game.board.collapse_building(*second)
    t2 = game.los_table
    assert isinstance(t2, LazyLosTable) and t2 is not t1 and t2._terrain_generation == 2
    terrain2 = _fresh(downtown_path, [FIRST, second])
    # the clone's table is read after the live board changed again: its
    # entries are still those of generation 1
    assert clone.los_table is t1
    _assert_full_equal(t1, terrain1)
    _assert_full_equal(t2, terrain2)
    _assert_pristine_untouched(game, downtown, before)
    game.reset(seed=2)
    assert game.los_table is pristine


def test_clone_before_collapse_and_clone_own_collapse(downtown, downtown_path):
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
    _assert_full_equal(ct, _fresh(downtown_path, [second]))
    _assert_pristine_untouched(game, downtown, before)


def test_effects_cache_per_generation(downtown, downtown_path):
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
    second = _second_building(downtown)
    tables = [game.los_table]
    terrains = [_fresh(downtown_path), _fresh(downtown_path, [FIRST]),
                _fresh(downtown_path, [FIRST, second])]
    for k in keys:                             # warm the pristine cache
        tables[0].effects(*k)
    game.board.collapse_building(*FIRST)
    tables.append(game.los_table)
    for k in keys:
        tables[1].effects(*k)
    game.board.collapse_building(*second)
    tables.append(game.los_table)
    changed = 0
    for k in keys:
        want = [los_effects(t, *k) for t in terrains]
        changed += want[0] != want[1]
        # read the newest table first, then the older ones again (cached)
        for table, value in reversed(list(zip(tables, want))):
            assert table.effects(*k) == value, k
    assert changed > 0                         # the sample sees the collapse


def test_bridge_collapse_full_pairs(megamek_dir):
    """The same full-pair check after ``collapse_bridge`` (BattleForce 2: its
    bridge hexes), the other event that changes the terrain generation."""
    path = _board_path(megamek_dir, "16x17 BattleForce 2.board")
    board = Board.from_file(path)
    bridges = [(x, y) for x in range(board.width) for y in range(board.height)
               if board._bridge_cf[x][y]]
    assert bridges
    game = _game(board)
    pristine = game.los_table
    before = _pristine_copy(pristine)
    game.board.collapse_bridge(*bridges[0])
    t1 = game.los_table
    assert isinstance(t1, LazyLosTable) and t1._terrain_generation == 1
    _assert_full_equal(t1, _fresh(path, bridges=bridges[:1]))
    if len(bridges) > 1:
        game.board.collapse_bridge(*bridges[-1])
        t2 = game.los_table
        assert t2 is not t1 and t2._terrain_generation == 2
        _assert_full_equal(t2, _fresh(path, bridges=[bridges[0], bridges[-1]]))
    _assert_pristine_untouched(game, board, before)


def test_next_game_reads_the_pristine_table(downtown, downtown_path):
    """Across games: a collapse in game 1, then ``reset`` -- the next game
    (and another Game on the same board) reads the shared pristine table,
    whose board is the pristine board itself and whose entries and effects
    cache are those of the untouched terrain, also after game 2 has read
    through it."""
    game = _game(downtown)
    pristine = game.los_table
    before = _pristine_copy(pristine)
    game.board.collapse_building(*FIRST)
    lazy = game.los_table
    assert isinstance(lazy, LazyLosTable) and lazy.has_los(12, 0, 12, 2)
    for y in range(4):                      # effects off the stored elevations, game 1
        lazy.effects(12, 0, downtown.elevation(12, 0) + 3, 12, y, downtown.elevation(12, y) + 1, False)
    game.reset(seed=2)
    t = game.los_table
    assert t is pristine and type(t) is LosTable
    assert t.board is game._pristine_board is downtown
    assert game.board._terrain_generation == 0 and game.board is not downtown
    assert not t.has_los(12, 0, 12, 2)       # the building stands again
    rng = random.Random(11)
    w, h = downtown.width, downtown.height
    for _ in range(300):                    # game 2 reads effects through the table
        x1, y1, x2, y2 = rng.randrange(w), rng.randrange(h), rng.randrange(w), rng.randrange(h)
        st = rng.random() < 0.5
        sa = downtown.elevation(x1, y1) + rng.choice((0, 1, 2))
        ta = downtown.elevation(x2, y2) + rng.choice((0, 1))
        t.effects(x1, y1, sa, x2, y2, ta, st)
    assert t._state_cache
    pristine_ref = _fresh(downtown_path)
    for (x1, y1, sa, x2, y2, ta, st), v in t._state_cache.items():
        assert v == los_effects(pristine_ref, x1, y1, sa, x2, y2, ta, st)
        assert v == los_effects(downtown, x1, y1, sa, x2, y2, ta, st)
    _assert_pristine_untouched(game, downtown, before)
    other = _game(downtown)
    assert other.los_table is pristine and other._pristine_los_table.board is downtown
