"""The line-of-sight table cache (``los.cached_table_arrays``, no JVM):
a table served from the in-process memo or from the on-disk cache equals the
eager build (``LosTable(board, cache=False)``) on every hex pair and every field
(line of sight, terrain modifier, partial cover; values and types), on boards
with buildings, water, elevation and a bridge; the key moves with any terrain
difference (a collapse, one hex's elevation) and with the source fingerprint;
a corrupt, foreign or truncated file is ignored; a missing, read-only or
disabled cache directory still builds. The shared arrays cannot be written
(tuples), and games on content-equal boards stay equal to the eager build
through collapses, clones and the state cache. Small boards stay off disk; a
read keeps a fingerprint directory from the prune; a stopped builder delays
another for a bounded time only; the lock file is never a followed symlink."""

import os
import time
from pathlib import Path

import pytest

from megamek_gym.sim import los as los_mod
from megamek_gym.sim.board import Board, HexData, Terrain
from megamek_gym.sim.game import Game
from megamek_gym.sim.los import LosTable, los_table_key

REAL_BOARDS = [
    "Map Set 6/16x17 City (Downtown)",       # buildings
    "Map Set 6/16x17 BattleForce 2",         # water
    "Map Set 3/16x17 Desert Mountain 2",     # elevation
]


def _small_board() -> Board:
    """8 x 8 with a building, water of depth 1 and 2, a bridge, woods and hills."""
    hexes = {(x, y): HexData((x * y) % 3, Terrain.CLEAR) for x in range(8) for y in range(8)}
    hexes[(3, 3)] = HexData(0, Terrain.BUILDING, bldg_cf=60, bldg_elev=2, bldg_type=2,
                            bldg_exits=63)
    hexes[(3, 4)] = HexData(0, Terrain.BUILDING, bldg_cf=60, bldg_elev=2, bldg_type=2,
                            bldg_exits=63)
    hexes[(5, 2)] = HexData(0, Terrain.WATER, depth=1)
    hexes[(5, 3)] = HexData(0, Terrain.WATER, depth=2, bridge_cf=40, bridge_elev=2,
                            bridge_exits=9)
    hexes[(1, 5)] = HexData(1, Terrain.HEAVY_WOODS)
    hexes[(2, 5)] = HexData(0, Terrain.LIGHT_WOODS)
    return Board(8, 8, hexes)


@pytest.fixture
def cache_dir(tmp_path, monkeypatch):
    """A private cache directory and an empty in-process memo; every board size
    goes to disk (``_small_board`` is under the default threshold)."""
    d = tmp_path / "los-cache"
    monkeypatch.setenv("MEGAMEK_LOS_CACHE_DIR", str(d))
    monkeypatch.setattr(los_mod, "_TABLE_MEMO", type(los_mod._TABLE_MEMO)())
    monkeypatch.setattr(los_mod, "_TOUCHED_DIRS", set())
    monkeypatch.setattr(los_mod, "_DISK_MIN_HEXES", 0)
    return d


def _assert_same(table: LosTable, ref: LosTable) -> None:
    for field in ("_los", "_mod", "_cover"):
        got, want = getattr(table, field), getattr(ref, field)
        assert got == want, field
        assert [type(v) for v in got] == [type(v) for v in want], field


def _check_board(board: Board, cache_dir: Path) -> None:
    ref = LosTable(board, cache=False)
    first = LosTable(board)              # built, written to disk
    _assert_same(first, ref)
    files = list(cache_dir.rglob("*.los"))
    assert len(files) == 1
    los_mod._TABLE_MEMO.clear()
    from_disk = LosTable(board)          # read from disk
    _assert_same(from_disk, ref)
    from_memo = LosTable(board)          # from the in-process memo
    _assert_same(from_memo, ref)
    assert from_memo._los is from_disk._los
    assert from_memo.board is board


@pytest.mark.parametrize("name", REAL_BOARDS)
def test_cached_equals_eager_real_board(name, megamek_boards_dir, cache_dir):
    board = Board.from_file(Path(megamek_boards_dir) / f"{name}.board")
    _check_board(board, cache_dir)


def test_cached_equals_eager_woodland(cache_dir):
    _check_board(Board.from_embedded(), cache_dir)


def test_cached_equals_eager_constructed(cache_dir):
    _check_board(_small_board(), cache_dir)


def test_cached_equals_eager_after_collapse(cache_dir):
    """A board whose building collapsed keys apart from the pristine one, and
    its table is the eager table of the collapsed terrain."""
    pristine, collapsed = _small_board(), _small_board()
    collapsed.collapse_building(3, 3)
    assert los_table_key(pristine) != los_table_key(collapsed)
    LosTable(pristine)
    _check_board_second(collapsed, cache_dir)


def _check_board_second(board, cache_dir):
    ref = LosTable(board, cache=False)
    _assert_same(LosTable(board), ref)
    los_mod._TABLE_MEMO.clear()
    _assert_same(LosTable(board), ref)


def test_key_moves_with_terrain_and_fingerprint(monkeypatch):
    a, b = _small_board(), _small_board()
    assert los_table_key(a) == los_table_key(b)
    b._elev[0][0] += 1
    assert los_table_key(a) != los_table_key(b)
    c = _small_board()
    c._bldg_basement[3][3] = 1   # any keyed field, not only those LOS reads today
    assert los_table_key(a) != los_table_key(c)
    key = los_table_key(a)
    monkeypatch.setattr(los_mod, "_fingerprint", "another source")
    assert los_table_key(a) != key


def test_fingerprint_covers_sources():
    los_mod._fingerprint = None
    fp = los_mod.los_source_fingerprint()
    assert len(fp) == 64
    assert los_mod.los_source_fingerprint() == fp


def test_bad_files_are_rebuilt(cache_dir):
    board = _small_board()
    ref = LosTable(board, cache=False)
    LosTable(board)
    (path,) = cache_dir.rglob("*.los")
    good = path.read_bytes()
    for bad in (good[:-1], good[:20], b"", good[:-3] + b"\2\2\2",
                good.replace(los_table_key(board), bytes(32), 1)):
        path.write_bytes(bad)
        los_mod._TABLE_MEMO.clear()
        _assert_same(LosTable(board), ref)
    # the rebuild rewrote a valid file
    assert path.read_bytes() == good


def test_foreign_key_file_is_not_read(cache_dir):
    """A file holding another board's table under this board's name is refused
    (the key is stored in the file)."""
    a, b = _small_board(), _small_board()
    b._terr[0][0] = int(Terrain.HEAVY_WOODS)
    LosTable(a)
    LosTable(b)
    pa = los_mod._cache_file(cache_dir, los_table_key(a))
    pb = los_mod._cache_file(cache_dir, los_table_key(b))
    pa.write_bytes(pb.read_bytes())
    los_mod._TABLE_MEMO.clear()
    _assert_same(LosTable(a), LosTable(a, cache=False))


def test_disabled_cache(monkeypatch, tmp_path):
    monkeypatch.setattr(los_mod, "_TABLE_MEMO", type(los_mod._TABLE_MEMO)())
    for off in ("off", "0", ""):
        monkeypatch.setenv("MEGAMEK_LOS_CACHE_DIR", off)
        assert los_mod.los_cache_dir() is None
    board = _small_board()
    _assert_same(LosTable(board), LosTable(board, cache=False))


def test_default_dir_outside_repo(monkeypatch, tmp_path):
    monkeypatch.delenv("MEGAMEK_LOS_CACHE_DIR", raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    assert los_mod.los_cache_dir() == tmp_path / "megamek-gym" / "los"


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores permissions")
def test_read_only_and_missing_dir(monkeypatch, tmp_path):
    monkeypatch.setattr(los_mod, "_TABLE_MEMO", type(los_mod._TABLE_MEMO)())
    ro = tmp_path / "ro"
    ro.mkdir()
    ro.chmod(0o500)
    board = _small_board()
    ref = LosTable(board, cache=False)
    try:
        for d in (ro, ro / "missing" / "deeper"):
            monkeypatch.setenv("MEGAMEK_LOS_CACHE_DIR", str(d))
            los_mod._TABLE_MEMO.clear()
            _assert_same(LosTable(board), ref)
        assert not list(ro.rglob("*"))
    finally:
        ro.chmod(0o700)


def test_game_uses_cached_table(cache_dir):
    """Two Games on content-equal boards share the arrays; a game's table
    reads its own board."""
    b1, b2 = _small_board(), _small_board()
    g1 = Game(board=b1, rl_start=(0, 0), opp_starts=(7, 7))
    g2 = Game(board=b2, rl_start=(0, 0), opp_starts=(7, 7))
    t1, t2 = g1.los_table, g2.los_table
    assert t1._los is t2._los
    assert t1.board is b1 and t2.board is b2


def test_small_boards_stay_off_disk(cache_dir, monkeypatch):
    """Below ``_DISK_MIN_HEXES`` a table is memoized but never written."""
    monkeypatch.setattr(los_mod, "_DISK_MIN_HEXES", 65)
    board = _small_board()
    t1, t2 = LosTable(board), LosTable(_small_board())
    assert t1._los is t2._los
    assert not cache_dir.exists() or not list(cache_dir.rglob("*"))
    monkeypatch.setattr(los_mod, "_DISK_MIN_HEXES", 64)
    los_mod._TABLE_MEMO.clear()
    LosTable(board)
    assert len(list(cache_dir.rglob("*.los"))) == 1


def test_arrays_are_read_only(cache_dir):
    """Built, read from disk, from the memo, or built uncached: every table's
    arrays are tuples, and a write through any of them raises."""
    board = _small_board()
    tables = [LosTable(board, cache=False), LosTable(board)]
    los_mod._TABLE_MEMO.clear()
    tables += [LosTable(board), LosTable(board)]       # from disk, from the memo
    for t in tables:
        for field in ("_los", "_mod", "_cover"):
            arr = getattr(t, field)
            assert type(arr) is tuple, field
            with pytest.raises(TypeError):
                arr[0] = arr[0]
        assert type(t.los_flat()) is tuple


def _all_pairs(t: LosTable) -> list:
    w, h = t._w, t._h
    return [(t.has_los(x1, y1, x2, y2), t.terrain_modifier(x1, y1, x2, y2),
             t.has_partial_cover(x1, y1, x2, y2))
            for y1 in range(h) for x1 in range(w) for y2 in range(h) for x2 in range(w)]


def test_shared_arrays_survive_collapses_clones_state_cache(megamek_boards_dir, cache_dir):
    """Two games on separately loaded Downtown boards share the arrays; after
    collapses in one, a clone of it with further collapses, and state-cache
    and ``los_block`` use on both, the other game's table (and a fresh cached
    table) still equals the eager build on every pair."""
    import numpy as np
    path = Path(megamek_boards_dir) / "Map Set 6/16x17 City (Downtown).board"
    ref = _all_pairs(LosTable(Board.from_file(path), cache=False))
    g1 = Game(board=Board.from_file(path), rl_start=(0, 0), opp_starts=(15, 16))
    g2 = Game(board=Board.from_file(path), rl_start=(0, 0), opp_starts=(15, 16))
    t1, t2 = g1.los_table, g2.los_table
    assert t1._los is t2._los and t1 is not t2
    bhexes = [(x, y) for x in range(16) for y in range(17) if g1.board._bldg_cf[x][y] > 0]
    assert len(bhexes) >= 40
    for x, y in bhexes[:20]:
        g1.board.collapse_building(x, y)
    lazy = g1.los_table
    assert type(lazy).__name__ == "LazyLosTable"
    lazy.los_flat()
    for x1 in range(16):
        for y1 in range(17):
            lazy.effects(x1, y1, 1, 3, 3, 1)
            lazy.los_at(x1, y1, 2, 4, 4, 1)
            t1.effects(x1, y1, 5, 3, 3, 1)
    c = g1.clone(seed=1)
    for x, y in bhexes[20:40]:
        c.board.collapse_building(x, y)
    c.los_table.los_flat()
    t2.effects(0, 0, 5, 3, 3, 1)
    blk = t2.los_block(np.arange(50), np.arange(50))
    blk[:] = ~blk
    assert _all_pairs(t2) == ref
    assert _all_pairs(t1) == ref
    assert _all_pairs(LosTable(Board.from_file(path))) == ref


def test_read_refreshes_fingerprint_dir_for_prune(cache_dir):
    """A fingerprint directory only read from (never written) in the last week
    survives another source version's prune; one untouched for a week goes."""
    board = _small_board()
    LosTable(board)
    (fp_dir,) = [d for d in cache_dir.iterdir() if d.is_dir()]
    week = 8 * 86400
    old = time.time() - week
    os.utime(fp_dir, (old, old))
    stale = cache_dir / "0123456789abcdef"
    stale.mkdir()
    (stale / "x.los").write_bytes(b"old")
    os.utime(stale, (old, old))
    los_mod._TABLE_MEMO.clear()
    LosTable(board)                                 # a read: refreshes fp_dir
    assert time.time() - fp_dir.stat().st_mtime < 3600
    other = cache_dir / "fedcba9876543210"
    other.mkdir()
    los_mod._prune_old_fingerprints(other)
    assert fp_dir.is_dir() and not stale.exists() and other.is_dir()
    # refreshed once per process and directory, not on every read
    os.utime(fp_dir, (old, old))
    los_mod._TABLE_MEMO.clear()
    LosTable(board)
    assert fp_dir.stat().st_mtime == pytest.approx(old)


@pytest.mark.skipif(los_mod.fcntl is None, reason="no flock")
def test_stopped_builder_does_not_hang(cache_dir, monkeypatch):
    """Another holder of the board's lock (a stopped builder) delays a build by
    ``_LOCK_WAIT_S`` at most; the waiter builds for itself and writes nothing."""
    import fcntl
    monkeypatch.setattr(los_mod, "_LOCK_WAIT_S", 0.3)
    board = _small_board()
    path = los_mod._cache_file(cache_dir, los_table_key(board))
    path.parent.mkdir(parents=True)
    with open(path.with_name(path.name + ".lock"), "a+b") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        t0 = time.monotonic()
        table = LosTable(board)
        waited = time.monotonic() - t0
    _assert_same(table, LosTable(board, cache=False))
    assert 0.3 <= waited < 30
    assert not path.exists()
    assert not [p for p in path.parent.iterdir() if p.suffix == ".tmp"]


def test_lock_file_symlink_not_followed(cache_dir, tmp_path):
    """A symlink planted at the lock file's name is not opened through: the
    build goes on without the cache and the link's target is untouched."""
    board = _small_board()
    path = los_mod._cache_file(cache_dir, los_table_key(board))
    path.parent.mkdir(parents=True)
    target = tmp_path / "victim"
    target.write_bytes(b"keep")
    path.with_name(path.name + ".lock").symlink_to(target)
    _assert_same(LosTable(board), LosTable(board, cache=False))
    assert target.read_bytes() == b"keep"
    assert not path.exists()


def test_write_uses_fresh_temp_file(cache_dir, tmp_path):
    """The temp file is created exclusively in the cache directory: a symlink
    at the old fixed temp name is neither followed nor left as the table."""
    board = _small_board()
    path = los_mod._cache_file(cache_dir, los_table_key(board))
    path.parent.mkdir(parents=True)
    target = tmp_path / "victim"
    target.write_bytes(b"keep")
    path.with_name(f".{path.name}.{os.getpid()}.tmp").symlink_to(target)
    LosTable(board)
    assert target.read_bytes() == b"keep"
    los_mod._TABLE_MEMO.clear()
    _assert_same(LosTable(board), LosTable(board, cache=False))
    assert path.is_file() and not path.is_symlink()
