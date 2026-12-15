"""The compiled jump enumeration and move-dict output (megamek_gym/sim/_pathfind.c
``enumerate_jump_moves``, ``build_moves``) are the Python loops of
``movement._enumerate_jump_moves`` and ``movement._build_moves_deque``.

Both forms must return the same list -- the same dicts, key order, value
types and floats bit for bit -- for every input.

Jumps: random jumpers on every supported board (pristine and damaged: gyro /
hip / actuator hits and a destroyed leg change the landing roll, lost jets
the reach), starts in water and on bridge decks and roofs, prone starts (the
get-up step's MP in the jump), an enemy on any hex (a building hex included:
the stacking exception), synthetic deep water and hills.

Ground moves: the results of random searches (every board, pristine and
slowed units, sprint tier, blocked hexes) and whole ``enumerate_moves`` lists
of random game states; result dicts of another shape than the searches'.

Every input the compiled forms do not reproduce (odd tables, non-int
arguments, replaced mirrors) runs the Python loop. Whole games are pinned by
tests/test_game_hash.py in both forms.

Style and fixtures of tests/test_pathfind_ext.py.
"""

from __future__ import annotations

import random

import pytest

import megamek_gym.sim.movement as mv
from megamek_gym.sim.board import SUPPORTED_BOARDS, Board
from megamek_gym.sim.unit import UNIT_TEMPLATES, Location, Unit

BF2 = "Map Set 6/16x17 BattleForce 2"
DOWNTOWN = "Map Set 6/16x17 City (Downtown)"
JUMPERS = [n for n, t in UNIT_TEMPLATES.items() if t.jump_mp > 0]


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
    """Counts the compiled jump enumeration's calls: [answered, declined]."""
    calls = [0, 0]
    real = compiled_pathfind.enumerate_jump_moves

    class Spy:
        SOURCE_HASH = compiled_pathfind.SOURCE_HASH
        facing_bfs_deque = staticmethod(compiled_pathfind.facing_bfs_deque)
        build_moves = staticmethod(compiled_pathfind.build_moves)

        @staticmethod
        def enumerate_jump_moves(*a):
            out = real(*a)
            calls[0 if out is not None else 1] += 1
            return out
    monkeypatch.setattr(mv, "_pathfind", Spy)
    return calls


def _call(unit, board, **kw):
    try:
        return mv._enumerate_jump_moves(unit, board, **kw)
    except Exception as exc:  # noqa: BLE001 -- the exception is the result
        return ("raised", type(exc).__name__, str(exc))


def _both(unit, board, **kw):
    compiled = _call(unit, board, **kw)
    saved = mv._pathfind
    mv._pathfind = None
    try:
        python = _call(unit, board, **kw)
    finally:
        mv._pathfind = saved
    return compiled, python


def _assert_same(compiled, python):
    assert type(compiled) is type(python)
    if isinstance(python, tuple):
        assert compiled == python
        return
    assert len(compiled) == len(python)
    for a, b in zip(compiled, python):
        assert list(a.items()) == list(b.items())
        assert [type(v) for v in a.values()] == [type(v) for v in b.values()]
        assert all(type(x) is type(y) and [type(i) for i in x] == [type(i) for i in y]
                   for x, y in zip(a["path"], b["path"]))
        assert a["success_probability"].hex() == b["success_probability"].hex()
    assert repr(compiled) == repr(python)
    # every dict its own object (the callers write "index" into each)
    assert len({id(m) for m in compiled}) == len(compiled)


def _unit(rng, name, x, y, damage=True):
    u = Unit(UNIT_TEMPLATES[name], 0, 0, x, y)
    u.facing = rng.randrange(6)
    if damage and rng.random() < 0.5:
        r = rng.random()
        if r < 0.3:
            u.gyro_hits = 1
        elif r < 0.5:
            u.hip_hits[rng.randrange(2)] = True
        elif r < 0.7:
            u.leg_actuator_hits[rng.randrange(2)] = rng.randint(1, 2)
        elif r < 0.85:
            u.loc_destroyed[rng.choice([Location.LL, Location.RL])] = True
        if rng.random() < 0.5:
            # lost jets: a shorter reach, in depth-1 water only the torso's count
            for loc in list(u.jump_jets_remaining):
                if rng.random() < 0.4 and u.jump_jets_remaining[loc] > 0:
                    u.jump_jets_remaining[loc] -= 1
    return u


def _random_kw(rng, bd, special=()):
    kw = {}
    if rng.random() < 0.85:
        if special and rng.random() < 0.4:
            kw["enemy_xy"] = rng.choice(special)
        else:
            kw["enemy_xy"] = (rng.randrange(bd.width), rng.randrange(bd.height))
    if rng.random() < 0.25:
        kw["stand_cost"] = rng.choice([1, 2])
    return kw


def test_random_jumps_match_the_python_loop(boards, c_calls):
    rng = random.Random(20261129)
    n = moves = 0
    for name, bd in boards.items():
        structures = [(x, y) for x in range(bd.width) for y in range(bd.height)
                      if bd._bldg_cf[x][y] or bd._bridge_cf[x][y] or bd._depth[x][y]]
        for _ in range(120):
            if structures and rng.random() < 0.4:
                x, y = rng.choice(structures)
            else:
                x, y = rng.randrange(bd.width), rng.randrange(bd.height)
            u = _unit(rng, rng.choice(JUMPERS), x, y)
            kw = _random_kw(rng, bd, structures)
            compiled, python = _both(u, bd, **kw)
            _assert_same(compiled, python)
            n += 1
            moves += len(python)
    assert c_calls[1] == 0 and c_calls[0] > n // 2      # (no reach: the module is not asked)
    assert moves > 100_000


def test_every_start_hex_of_the_paved_and_built_boards(boards, c_calls):
    """Every start hex of BattleForce 2 (the bridge, the lake) and City
    (Downtown) (roofs, buildings too weak to land on), enemy on a neighbouring
    structure hex where there is one: the stacking exception at a roof."""
    for name in (BF2, DOWNTOWN):
        bd = boards[name]
        rng = random.Random(7)
        for x in range(bd.width):
            for y in range(bd.height):
                for jumper in JUMPERS:
                    u = _unit(rng, jumper, x, y, damage=False)
                    near = [h for h in bd.neighbor_table[x][y]
                            if h[0] >= 0 and bd._bldg_elev[h[0]][h[1]] > 0]
                    kw = {"enemy_xy": rng.choice(near)} if near else {}
                    _assert_same(*_both(u, bd, **kw))
    assert c_calls[1] == 0 and c_calls[0] > 500


def _reshaped(board, hexes, depth=None, elev=None):
    b = board.snapshot()
    b._depth = [col[:] for col in b._depth]
    b._elev = [col[:] for col in b._elev]
    for (x, y) in hexes:
        if depth is not None:
            b._depth[x][y] = depth
        if elev is not None:
            b._elev[x][y] = elev
    return b


def test_deep_water_and_hills(boards, c_calls):
    """Synthetic water of depth 1-4 (landing factor: depth 3 for every deeper
    hex; the start's altitude from the bottom; no jump from depth > 1) and a
    ridge higher than the jump clears (the layers stop at it, the hexes behind
    it are reached only around it)."""
    bd = boards["Grasslands BattleMats/32x17 Grasslands C BattleMat"]
    rng = random.Random(3)
    n = 0
    for depth in (1, 2, 3, 4):
        lake = [(x, y) for x in range(4, 9) for y in range(5, 11)]
        b = _reshaped(bd, lake, depth=depth)
        for x, y in [(6, 7), (4, 5), (3, 6), (9, 9), (6, 11)]:
            for jumper in JUMPERS:
                for _ in range(3):
                    u = _unit(rng, jumper, x, y)
                    _assert_same(*_both(u, b, **_random_kw(rng, b, lake)))
                    n += 1
    for height in (3, 6, 9):
        ridge = [(8, y) for y in range(3, 14)]
        b = _reshaped(bd, ridge, elev=height)
        for x, y in [(6, 8), (7, 8), (8, 8), (9, 4), (10, 13)]:
            for jumper in JUMPERS:
                u = _unit(rng, jumper, x, y, damage=False)
                compiled, python = _both(u, b)
                _assert_same(compiled, python)
                n += 1
    # the ridge does cut landings off: fewer than on the flat board
    u = Unit(UNIT_TEMPLATES["Jenner JR7-D"], 0, 0, 7, 8)
    flat = mv._enumerate_jump_moves(u, bd)
    cut = mv._enumerate_jump_moves(u, _reshaped(bd, [(8, y) for y in range(3, 14)], elev=9))
    assert 0 < len(cut) < len(flat)
    assert c_calls[1] == 0 and c_calls[0] >= n // 2


def _jenner(bd, x=7, y=8):
    return Unit(UNIT_TEMPLATES["Jenner JR7-D"], 0, 0, x, y)


class _IntLike(int):
    pass


def test_inputs_the_compiled_form_does_not_take_run_the_python_loop(boards, c_calls):
    import numpy as np
    bd = boards[BF2]
    cases = {
        "enemy list": dict(enemy_xy=[7, 9]),
        "enemy float": dict(enemy_xy=(7.0, 9)),
        "enemy numpy": dict(enemy_xy=(np.int64(7), np.int64(9))),
        "enemy triple": dict(enemy_xy=(7, 9, 0)),
        "stand_cost bool": dict(stand_cost=True),
        "stand_cost float": dict(stand_cost=1.0),
        "stand_cost numpy": dict(stand_cost=np.int64(1)),
    }
    for label, kw in cases.items():
        before = list(c_calls)
        compiled, python = _both(_jenner(bd), bd, **kw)
        _assert_same(compiled, python)
        assert c_calls == before, label
    # an enemy off the board is never equal to a landing hex: the module answers
    before = c_calls[0]
    _assert_same(*_both(_jenner(bd), bd, enemy_xy=(-1, 40)))
    assert c_calls[0] == before + 1
    # start hexes Python indexes its own way (a negative index wraps) or refuses
    for x, y in [(-1, 3), (3, -2), (bd.width, 0), (0, bd.height)]:
        before = list(c_calls)
        compiled, python = _both(_jenner(bd, x, y), bd)
        _assert_same(compiled, python)
        assert c_calls == before, (x, y)
    u = _jenner(bd)
    u.x = np.int64(7)
    before = list(c_calls)
    _assert_same(*_both(u, bd))
    assert c_calls == before
    u = _jenner(bd)
    u.x = _IntLike(7)
    _assert_same(*_both(u, bd))
    assert c_calls == before


def _odd_board(bd, what):
    b = bd.snapshot()
    if what == "float depth":
        b._depth = [[float(v) for v in col] for col in b._depth]
    elif what == "tuple tables":
        b._elev = tuple(tuple(col) for col in b._elev)
        b._bldg_elev = tuple(tuple(col) for col in b._bldg_elev)
    elif what == "bool cf":
        b._bridge_cf = [[bool(v) for v in col] for col in b._bridge_cf]
    elif what == "float elev":
        b._elev = [[float(v) for v in col] for col in b._elev]
    elif what == "huge elev":
        b._elev = [col[:] for col in b._elev]
        b._elev[8][8] = 1 << 40
    elif what == "neighbour lists":
        b.neighbor_table = [[[list(t) for t in row] for row in col]
                            for col in b.neighbor_table]
    elif what == "neighbour off the grid":
        b.neighbor_table = [[list(row) for row in col] for col in b.neighbor_table]
        b.neighbor_table[7][8][0] = (99, 0)
    elif what == "distance tuple":
        b._dist_table = tuple(b._dist_table)
    elif what == "distance floats":
        b._dist_table = [float(v) for v in b._dist_table]
    elif what == "short distance table":
        b._dist_table = b._dist_table[:(8 * b.width + 7) * b._wh + 40]
    elif what == "start at a distance":
        b._dist_table = list(b._dist_table)
        b._dist_table[(8 * b.width + 7) * b._wh + 8 * b.width + 7] = 1
    elif what == "another stride":
        b._wh = b._wh - 1
    elif what in ("negative distance", "huge distance"):
        b._dist_table = list(b._dist_table)
        b._dist_table[(8 * b.width + 7) * b._wh + 8 * b.width + 8] = (
            -1 if what == "negative distance" else 1 << 30)
    elif what == "float elev beside":
        b._elev = [col[:] for col in b._elev]
        b._elev[8][8] = float(b._elev[8][8])
    return b


@pytest.mark.parametrize("what,calls", [
    ("float depth", [0, 1]), ("tuple tables", [1, 0]), ("bool cf", [0, 1]),
    ("float elev", [0, 0]), ("huge elev", [0, 1]), ("neighbour lists", [0, 1]),
    ("neighbour off the grid", [0, 1]), ("distance tuple", [0, 1]),
    ("distance floats", [0, 1]), ("short distance table", [0, 1]),
    ("start at a distance", [0, 1]), ("another stride", [0, 1]),
    ("negative distance", [0, 1]), ("huge distance", [0, 1]), ("float elev beside", [0, 1])])
def test_board_tables_the_compiled_form_does_not_reproduce(boards, c_calls, what, calls):
    """A table the module does not read as the Python loop does makes it
    decline (no exception of its own; *calls*: [answered, declined]): same
    list, or the Python loop's exception. Tuples for lists are read alike by
    both; a float start elevation never reaches the module."""
    bd = _odd_board(boards[BF2], what)
    compiled, python = _both(_jenner(bd), bd, enemy_xy=(8, 9))
    _assert_same(compiled, python)
    assert c_calls == calls, what


def test_replaced_mirrors_run_the_python_loop(boards, c_calls, monkeypatch):
    bd = boards[BF2]
    # beside the lake and the bridge (CF 40: an UrbanMech may land on it)
    u = Unit(UNIT_TEMPLATES["UrbanMech UM-R60"], 0, 0, 3, 6)
    u.gyro_hits = 1
    plain = mv._enumerate_jump_moves(u, bd)
    assert c_calls == [1, 0]

    def changed(patch):
        with monkeypatch.context() as m:
            patch(m)
            out = mv._enumerate_jump_moves(u, bd)
        assert c_calls == [1, 0]            # the module was not asked
        return out

    # rough footing: a landing-roll modifier per hex
    rough = changed(lambda m: m.setattr(mv, "terrain_psr_modifier", lambda b, x, y: (x + y) % 3))
    assert [m["success_probability"] for m in rough] != [m["success_probability"] for m in plain]
    deep = changed(lambda m: m.setattr(mv, "jump_water_psr_modifier", lambda depth: 4))
    assert deep != plain
    # the walking table: mirrored, so the loop runs, but no jump reads it
    assert changed(lambda m: m.setattr(mv, "water_psr_modifier", lambda depth: 4)) == plain
    no_deck = changed(lambda m: m.setattr(Board, "on_bridge_deck", lambda self, x, y: False))
    assert no_deck != plain
    far = changed(lambda m: m.setattr(Board, "hex_distance",
                                      lambda self, a, b, c, d: max(abs(a - c), abs(b - d))))
    assert far != plain

    class Sub(Board):
        def hex_distance(self, x1, y1, x2, y2):
            return max(abs(x1 - x2), abs(y1 - y2))
    sub = bd.snapshot()
    sub.__class__ = Sub
    assert mv._enumerate_jump_moves(u, sub) == far
    inst = bd.snapshot()
    inst.hex_distance = lambda a, b, c, d: max(abs(a - c), abs(b - d))
    assert mv._enumerate_jump_moves(u, inst) == far
    assert c_calls == [1, 0]
    # a replaced search mirror keeps the whole module out
    assert changed(lambda m: m.setattr(mv, "_MAX_CONSEC_TURNS", 1)) == plain


def test_princess_paths_and_the_rl_list_get_the_same_function(boards, c_calls):
    """``princess_paths`` binds ``_enumerate_jump_moves`` at import: the
    function dispatches inside, so her candidate paths take the compiled loop
    too, and a standing unit's RL list carries its moves unchanged."""
    import megamek_gym.sim.princess_paths as pp
    assert pp._enumerate_jump_moves is mv._enumerate_jump_moves
    bd = boards["Map Set 6/16x17 Woodland"]
    u, en = _jenner(bd, 5, 5), _jenner(bd, 9, 9)
    listed = [m for m in mv.enumerate_moves(u, bd, en) if m.get("is_jump")]
    assert c_calls[0] >= 1 and c_calls[1] == 0
    saved = mv._pathfind
    mv._pathfind = None
    try:
        want = [m for m in mv.enumerate_moves(u, bd, en) if m.get("is_jump")]
    finally:
        mv._pathfind = saved
    assert listed == want and repr(listed) == repr(want) and len(want) > 100


def test_direct_calls_with_bad_arguments_raise(boards, compiled_pathfind):
    bd = boards[BF2]

    def call(**over):
        a = dict(nb=bd.neighbor_table, elev=bd._elev, bldg_elev=bd._bldg_elev,
                 bldg_cf=bd._bldg_cf, bridge_cf=bd._bridge_cf, depth=bd._depth,
                 dist=bd._dist_table, W=bd.width, H=bd.height, wh=bd._wh, sx=7, sy=8,
                 reach=5, stand_cost=0, max_alt=5, tonnage=45, ex=-1, ey=-1, ok=False,
                 p0=1.0, p1=1.0, p2=1.0, p3=1.0)
        a.update(over)
        return compiled_pathfind.enumerate_jump_moves(*a.values())

    assert len(call()) > 100
    for over in (dict(sx=-1), dict(sy=bd.height), dict(W=0), dict(W=1 << 12, H=1 << 12),
                 dict(reach=-1), dict(reach=1 << 21), dict(stand_cost=1 << 21),
                 dict(max_alt=1 << 40), dict(tonnage=1 << 21), dict(ex=3, ey=-1),
                 dict(ex=bd.width, ey=0), dict(wh=-1), dict(wh=1 << 21),
                 # each condition of the argument checks on its own
                 dict(H=0), dict(sx=bd.width), dict(sy=-1), dict(stand_cost=-(1 << 21)),
                 dict(max_alt=-(1 << 40)), dict(tonnage=-(1 << 21)), dict(ex=-1, ey=3),
                 dict(ex=0, ey=-1), dict(ex=0, ey=bd.height), dict(ex=-2, ey=-1)):
        with pytest.raises((ValueError, OverflowError)):
            call(**over)
    with pytest.raises(TypeError):
        call(sx="7")
    # a grid larger than the tables: declined, no read out of bounds
    assert call(W=bd.width + 3, H=bd.height + 3) is None
    assert call(sx=bd.width + 1, W=bd.width + 3, H=bd.height) is None


def test_a_board_of_more_than_2_20_hexes_declines_instead_of_raising(
        boards, compiled_pathfind, monkeypatch):
    """The modules raise on a board of more than 2**20 hexes (direct calls,
    above); both wrappers decline it before calling, so the Python body runs."""
    import copy
    big = copy.copy(boards[BF2])
    big.width, big.height = 1025, 1024          # _wh and the tables unchanged
    with pytest.raises(ValueError, match="board size"):
        compiled_pathfind.enumerate_jump_moves(
            big.neighbor_table, big._elev, big._bldg_elev, big._bldg_cf, big._bridge_cf,
            big._depth, big._dist_table, big.width, big.height, big._wh, 7, 8, 5, 0, 5, 45,
            -1, -1, False, 1.0, 1.0, 1.0, 1.0)
    with pytest.raises(ValueError, match="board size"):
        compiled_pathfind.facing_bfs_deque(
            big.neighbor_table, [], [], [], [], big._depth, big.width, big.height, 7, 8,
            [2], 0, 5, 8, 0, 0, -1, -1, 45, 0, 0, 0, 0, 0, 1.0, 1.0, 1.0)
    called = []

    class Refuses:
        SOURCE_HASH = compiled_pathfind.SOURCE_HASH

        def __getattr__(self, name):
            called.append(name)
            return getattr(compiled_pathfind, name)
    monkeypatch.setattr(mv, "_pathfind", Refuses())
    assert mv._compiled_search(big, 7, 8, 2, 5, 8, 5, False, False, None, None, False,
                               45, False, None, 0) is None
    assert mv._compiled_jump_moves(big, 7, 8, 5, 0, 5, 45, None, 5, False) is None
    assert called == []


# ---- ground move dicts (build_moves) ---------------------------------------

@pytest.fixture
def b_calls(compiled_pathfind, monkeypatch):
    """Counts the compiled move-dict output's calls: [answered, declined]."""
    calls = [0, 0]
    real = compiled_pathfind.build_moves

    class Spy:
        SOURCE_HASH = compiled_pathfind.SOURCE_HASH
        facing_bfs_deque = staticmethod(compiled_pathfind.facing_bfs_deque)
        enumerate_jump_moves = staticmethod(compiled_pathfind.enumerate_jump_moves)

        @staticmethod
        def build_moves(*a):
            out = real(*a)
            calls[0 if out is not None else 1] += 1
            return out
    monkeypatch.setattr(mv, "_pathfind", Spy)
    return calls


def _python_form(fn, *args, **kw):
    saved = mv._pathfind
    mv._pathfind = None
    try:
        return fn(*args, **kw)
    finally:
        mv._pathfind = saved


def _assert_same_moves(compiled, python):
    assert type(compiled) is list and type(python) is list
    assert len(compiled) == len(python)
    for a, b in zip(compiled, python):
        assert list(a.items()) == list(b.items())
        assert [type(v) for v in a.values()] == [type(v) for v in b.values()]
        assert a["success_probability"].hex() == b["success_probability"].hex()
    assert repr(compiled) == repr(python)
    assert len({id(m) for m in compiled}) == len(compiled)


def _results(rng, bd, sx, sy, sf, walk, run, backward, blocked):
    return mv._facing_bfs_deque(bd, sx, sy, sf, walk, run, rng.choice([3, 5, 8, 11]),
                                backward=backward, blocked_hex=blocked,
                                unit_tonnage=rng.choice([0, 30, 45, 60]))


def test_move_dicts_of_random_searches_match_the_python_body(boards, b_calls):
    rng = random.Random(1129)
    n = moves = sprints = 0
    for name, bd in boards.items():
        for _ in range(40):
            sx, sy, sf = rng.randrange(bd.width), rng.randrange(bd.height), rng.randrange(6)
            u = Unit(UNIT_TEMPLATES[rng.choice(list(UNIT_TEMPLATES))], 0, 0, sx, sy, sf)
            walk = rng.randint(1, 8)
            run = rng.choice([walk, walk + 1, (walk * 3 + 1) // 2])
            blocked = rng.choice([None, (rng.randrange(bd.width), rng.randrange(bd.height))])
            sprint = rng.random() < 0.3
            fw, fr = _results(rng, bd, sx, sy, sf, walk, run, False, blocked)
            bw, br = _results(rng, bd, sx, sy, sf, walk, run, True, blocked)
            kw = {}
            if sprint:
                # the sprint tier as movement._sprint_outputs makes it: its own
                # search to sprint MP, the paths past run MP; a backward one
                # too (the RL list has none: run-prohibited), for the C loop
                fs = {k: v for k, v in _results(rng, bd, sx, sy, sf, walk, walk * 2,
                                                False, blocked)[1].items() if v[0] > run}
                bs = {k: v for k, v in _results(rng, bd, sx, sy, sf, walk, walk * 2,
                                                True, blocked)[1].items() if v[0] > run}
                kw = dict(fwd_s=fs, bwd_s=bs)
            elif rng.random() < 0.5:
                kw = dict(fwd_s={}, bwd_s={})
            if rng.random() < 0.2:      # the unit is not where the search started
                u.x, u.y, u.facing = rng.randrange(bd.width), rng.randrange(bd.height), 0
            compiled = mv._build_moves_deque(u, fw, fr, bw, br, **kw)
            python = _python_form(mv._build_moves_deque, u, fw, fr, bw, br, **kw)
            _assert_same_moves(compiled, python)
            n += 1
            moves += len(python)
            sprints += sum(1 for m in python if m.get("is_sprint"))
    assert b_calls == [n, 0]
    assert moves > 40_000 and sprints > 500


def test_whole_move_lists_match_the_python_body(boards, b_calls):
    """``enumerate_moves`` of random states (every unit, damaged and prone
    ones too, sprint on and off, an enemy near): the list with the compiled
    searches, jump loop and move-dict output is the pure-Python list."""
    rng = random.Random(42)
    n = 0
    for name, bd in boards.items():
        for _ in range(60):
            uname = rng.choice(list(UNIT_TEMPLATES))
            u = _unit(rng, uname, rng.randrange(bd.width), rng.randrange(bd.height))
            u.prone = rng.random() < 0.15
            u.heat = rng.choice([0, 0, 0, 5, 10, 15])
            en = Unit(UNIT_TEMPLATES[uname], 1, 1, min(bd.width - 1, max(0, u.x + rng.randint(-3, 3))),
                      min(bd.height - 1, max(0, u.y + rng.randint(-3, 3))))
            if (en.x, en.y) == (u.x, u.y):
                continue
            sprint = rng.random() < 0.3
            compiled = mv.enumerate_moves(u, bd, en, allow_sprint=sprint)
            python = _python_form(mv.enumerate_moves, u, bd, en, allow_sprint=sprint)
            assert compiled == python and repr(compiled) == repr(python)
            n += 1
    assert b_calls[1] == 0 and b_calls[0] > n // 2


def _one(bd, **kw):
    u = Unit(UNIT_TEMPLATES["Locust LCT-1V"], 0, 0, 7, 8, 2)
    fw, fr = mv._facing_bfs_deque(bd, 7, 8, 2, 4, 6, 5, **kw)
    bw, br = mv._facing_bfs_deque(bd, 7, 8, 2, 4, 6, 5, backward=True, **kw)
    return u, fw, fr, bw, br


_Key = __import__("collections").namedtuple("_Key", "x y f")


def test_result_dicts_of_another_shape_run_the_python_body(boards, b_calls):
    import collections
    import numpy as np
    bd = boards[BF2]
    u, fw, fr, bw, br = _one(bd)
    key = next(k for k in fr if k in fw)

    def swap(d, k, v):
        out = dict(d)
        out[k] = v
        return out

    cases = {
        "ordered dict": (collections.OrderedDict(fw), fr, bw, br),
        "one key less": ({k: v for k, v in fw.items() if k != key}, fr, bw, br),   # control
        "numpy key": ({(np.int64(k[0]), k[1], k[2]): v for k, v in fw.items()}, fr, bw, br),
        "bool facing": ({(k[0], k[1], bool(k[2]) if k[2] < 2 else k[2]): v
                         for k, v in fw.items()}, fr, bw, br),
        "negative x": (swap(fw, (-1, 3, 0), fw[key]), fr, bw, br),
        "far hex": (swap(fw, (5000, 3, 0), fw[key]), fr, bw, br),
        "facing 6": (swap(fw, (3, 3, 6), fw[key]), fr, bw, br),
        "pair key": (swap(fw, (3, 3), fw[key]), fr, bw, br),
        "result list": (fw, swap(fr, key, list(fr[key])), bw, br),
        "result of six": (fw, swap(fr, key, fr[key] + (0,)), bw, br),
        "float hexes": (fw, swap(fr, key, (fr[key][0], float(fr[key][1])) + fr[key][2:]), bw, br),
        "numpy mp": (swap(fw, key, (np.int64(fw[key][0]),) + fw[key][1:]), fr, bw, br),
        "huge mp": (swap(fw, key, (1 << 70,) + fw[key][1:]), fr, bw, br),
        "none result": (fw, fr, swap(bw, key, None), br),
        "namedtuple key": ({_Key(*k): v for k, v in fw.items()}, fr, bw, br),
        "negative y": (swap(fw, (3, -1, 0), fw[key]), fr, bw, br),
        "far y": (swap(fw, (3, 5000, 0), fw[key]), fr, bw, br),
        "negative facing": (swap(fw, (3, 3, -1), fw[key]), fr, bw, br),
        "wide grid": (swap(fw, (300, 300, 0), fw[key]), fr, bw, br),   # > 2**16 hexes
    }
    for label, dicts in cases.items():
        before = list(b_calls)
        try:
            python = _python_form(mv._build_moves_deque, u, *dicts)
        except Exception as exc:  # noqa: BLE001
            python = (type(exc).__name__, str(exc))
        try:
            compiled = mv._build_moves_deque(u, *dicts)
        except Exception as exc:  # noqa: BLE001
            compiled = (type(exc).__name__, str(exc))
        assert repr(compiled) == repr(python), label
        want = [before[0] + 1, before[1]] if label == "one key less" else [before[0], before[1] + 1]
        assert b_calls == want, label
    # a unit whose position is not an exact int: the module is not asked
    for attr, value in (("x", np.int64(7)), ("y", 8.0), ("facing", True)):
        v = Unit(UNIT_TEMPLATES["Locust LCT-1V"], 0, 0, 7, 8, 2)
        setattr(v, attr, value)
        before = list(b_calls)
        compiled = mv._build_moves_deque(v, fw, fr, bw, br)
        assert b_calls == before
        assert repr(compiled) == repr(_python_form(mv._build_moves_deque, v, fw, fr, bw, br))


def test_a_replaced_emit_runs_the_python_body(boards, b_calls, monkeypatch):
    bd = boards[BF2]
    u, fw, fr, bw, br = _one(bd)
    plain = mv._build_moves_deque(u, fw, fr, bw, br)
    assert b_calls == [1, 0]
    real = mv._emit_walk_run

    def walk_only(moves, key, walk_data, run_data, sprint_data=None, backward=False):
        real(moves, key, walk_data, None, backward=backward)
    monkeypatch.setattr(mv, "_emit_walk_run", walk_only)
    walks = mv._build_moves_deque(u, fw, fr, bw, br)
    assert b_calls == [1, 0]
    assert 0 < len(walks) < len(plain)


def test_build_moves_direct_calls(boards, compiled_pathfind):
    bd = boards[BF2]
    u, fw, fr, bw, br = _one(bd)
    still = {"dest_x": 7}
    out = compiled_pathfind.build_moves(still, 7, 8, 2, fw, fr, {}, bw, br, {})
    assert out[0] is still and len(out) > 100
    # the start may be anywhere (no move is dropped as the stand-still then)
    far = compiled_pathfind.build_moves(still, -5, 1 << 30, 9, fw, fr, {}, bw, br, {})
    assert len(far) == len(out) + sum(1 for d in (fw, bw) if d.get((7, 8, 2), (1,))[0] == 0)
    assert compiled_pathfind.build_moves(still, 7, 8, 2, {}, {}, {}, {}, {}, {}) == [still]
    assert compiled_pathfind.build_moves(still, 7, 8, 2, fw, fr, None, bw, br, {}) is None
    with pytest.raises(TypeError):
        compiled_pathfind.build_moves(still, "7", 8, 2, fw, fr, {}, bw, br, {})
    with pytest.raises(TypeError):
        compiled_pathfind.build_moves(still, 7, 8, 2, fw, fr)


# ---- branches the exhaustive enumeration does not reach --------------------
# (tests/test_pathfind_exhaustive.py, ``-m exhaustive``: every start state of
# the supported boards and units; C branch coverage in the
# 2026-11-26-fast-pathfinding entry, "Exhaustive equivalence")

def test_move_dict_decision_table_every_slot_combination(b_calls):
    """Every combination of the six result slots of one end state -- each
    walk slot absent or (mp 0 / 1, hexes 0 / 1 / 2), each run / sprint slot
    absent or (hexes 0 / 1 / 2) -- with the unit on that end state, on
    another facing of its hex, and at start states off the keys' grid: the
    per-end-state rules of ``_build_moves_deque`` (the stand-still drop, run
    only for more hexes than the walk, sprint only for more than the walk and
    the run kept). The real searches reach only some of these combinations
    (the sprint tier is a search of its own, ``movement._sprint_outputs``, so
    one end state may hold a run and a sprint result); this test takes every
    one of them, those the searches do not reach included."""
    from types import SimpleNamespace
    key = (3, 4, 2)
    walks = [None] + [(mp, hm) for mp in (0, 1) for hm in (0, 1, 2)]
    others = [None] + [(2, hm) for hm in (0, 1, 2)]

    def result(slot, v):
        return {} if v is None else {key: (v[0], v[1], 0.5 + slot / 64, ((3, 4), (slot, 0)), slot)}
    passes = [(w, r, s) for w in walks for r in others for s in others]
    starts = [(3, 4, 2), (3, 4, 5), (-1, 4, 2), (3, -1, 2), (9, 4, 2), (3, 40, 2), (3, 4, 6),
              (3, 4, -1)]
    n = sprints = 0
    for sx, sy, sf in starts:
        u = SimpleNamespace(x=sx, y=sy, facing=sf)
        for fw, fr, fs in passes:
            for bw, br, bs in passes:
                dicts = [result(i, v) for i, v in enumerate((fw, fr, bw, br, fs, bs))]
                kw = dict(fwd_s=dicts[4], bwd_s=dicts[5])
                compiled = mv._build_moves_deque(u, *dicts[:4], **kw)
                python = _python_form(mv._build_moves_deque, u, *dicts[:4], **kw)
                _assert_same_moves(compiled, python)
                n += 1
                sprints += sum(1 for m in python if m.get("is_sprint"))
    assert b_calls == [n, 0] and n == len(starts) * len(passes) ** 2 and sprints > n // 4


def _ringed(bd, x, y, dists, height=40):
    b = bd.snapshot()
    b._elev = [col[:] for col in b._elev]
    for hx in range(b.width):
        for hy in range(b.height):
            if b.hex_distance(x, y, hx, hy) in dists:
                b._elev[hx][hy] = height
    return b


@pytest.mark.parametrize("dists,landings", [((1,), 0), ((2,), 6), ((1, 2), 0), ((3,), 18)])
def test_jump_layers_that_run_out_before_the_reach(boards, c_calls, dists, landings):
    """A ring of hexes higher than the jump clears around the start: the
    layers beyond it are empty (the compiled loop stops early, the Python
    loop builds empty sets) and only the hexes inside the ring are landings."""
    bd = _ringed(boards["Grasslands BattleMats/32x17 Grasslands C BattleMat"], 10, 8, dists)
    u = _jenner(bd, 10, 8)
    compiled, python = _both(u, bd)
    _assert_same(compiled, python)
    assert len({(m["dest_x"], m["dest_y"]) for m in python}) == landings
    assert c_calls == [1, 0]


def _at_distance(bd, x, y, d):
    """The first hex at distance *d* without a building or bridge (one the
    landing loop reads past the collapse test)."""
    return next((hx, hy) for hx in range(bd.width) for hy in range(bd.height)
                if bd.hex_distance(x, y, hx, hy) == d
                and not bd._bldg_cf[hx][hy] and not bd._bridge_cf[hx][hy])


@pytest.mark.parametrize("table,where,value", [
    ("_elev", 1, 1 << 30), ("_elev", 1, -(1 << 30)), ("_bldg_elev", 1, 1 << 30),
    ("_elev", 5, 1 << 30), ("_elev", 5, -(1 << 30)), ("_bldg_elev", 5, 1 << 30),
    ("_bldg_elev", 5, -(1 << 30)), ("neighbor_table", 5, (99, 0))])
def test_values_out_of_range_where_each_loop_reads_them(boards, c_calls, table, where, value):
    """An exact int outside +-2**20 (or a neighbour off the grid) at a hex the
    layers read first (distance 1 of a reach-5 start) or the landing loop reads
    first (distance 5): the module declines there, the Python loop runs."""
    bd = boards[BF2]
    hx, hy = _at_distance(bd, 7, 8, where)
    b = bd.snapshot()
    if table == "neighbor_table":
        b.neighbor_table = [[list(row) for row in col] for col in b.neighbor_table]
        b.neighbor_table[hx][hy][0] = value
    else:
        setattr(b, table, [col[:] for col in getattr(b, table)])
        getattr(b, table)[hx][hy] = value
    _assert_same(*_both(_jenner(b), b))
    assert c_calls == [0, 1]
