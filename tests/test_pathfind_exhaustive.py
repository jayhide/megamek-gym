"""Exhaustive equivalence of the compiled jump enumeration and move-dict output
(megamek_gym/sim/_pathfind.c ``enumerate_jump_moves``, ``build_moves``) with the
Python loops of ``movement._enumerate_jump_moves`` / ``movement._build_moves_deque``
over the finite input space of the supported boards and units.

``-m exhaustive`` (excluded from the default run; ~3 min at ``-n 4``)::

    pytest -m exhaustive -n 4 tests/test_pathfind_exhaustive.py

``MEGAMEK_EXHAUSTIVE_FULL=1`` widens two axes (every board hex as the enemy's;
every walk MP of every unit, sprint on and off, pristine and with a gyro hit):
~19 min at ``-n 4``.

Compared per call: the whole list, as ``marshal.dumps(..., 2)`` -- every dict in
order, its keys in order, value types (int / bool / float / tuple / str) and
floats bit for bit -- and every dict its own object. Each case asserts the
compiled form answered (a declined call would compare the Python loop with
itself).

Jumps. What the compiled loop reads is (board, start hex, reach = jump MP with
terrain - stand cost, stand cost, altitude cap = start altitude + jump MP,
tonnage + 10, enemy hex, the landing-roll probabilities). Enumerated:

- product A: the five supported boards x every start hex x every (jump MP,
  stand cost) with reach > 0 of the two jumpers (Jenner 35 t: jump 1..5 x stand
  cost 0 / 1 / 2; UrbanMech 30 t: jump 1..2 x 0 / 1 / 2; the jump MP set by lost
  jets, all torso jets on both, so it is also the jump MP in depth-1 water) x
  enemy: none, and every hex within reach + 1 of the start (a hex farther away
  is never a landing hex: the same as one at reach + 1). Pristine pilot.
- product B: the same boards, starts and (unit, jump MP, stand cost) x base
  piloting target 2..15 and Java's AUTOMATIC_FAIL / IMPOSSIBLE x landing roll
  (gyro hit) or not, no enemy; plus BattleForce 2 with its lake made depth 3
  and depth 4 (no supported board has water deeper than 2: the compiled loop's
  depth-3+ factor).

The enemy check comes before and independently of the probability in both
loops, so A x B is not crossed. Princess's jump list (no collapse margin,
T-641): product A on Downtown and BattleForce 2, also checked against the RL
list's.

Ground move dicts. ``build_moves`` reads the six search result dicts and the
start state; enumerated: the five boards x every start hex x facing x every
supported unit (pristine, its own walk / run MP) x sprint off / on, the dicts
of the real searches (``_enumerate_standing_moves``). Full: x every walk MP
1..template x sprint x (pristine, gyro hit), plus a hip hit and a lost leg.
"""

from __future__ import annotations

import marshal
import os

import pytest

import megamek_gym.sim.movement as mv
from megamek_gym.sim.board import SUPPORTED_BOARDS
from megamek_gym.sim.unit import (AUTOMATIC_FAIL, IMPOSSIBLE, UNIT_TEMPLATES, Location,
                                  Unit)

pytestmark = pytest.mark.exhaustive

FULL = os.environ.get("MEGAMEK_EXHAUSTIVE_FULL") == "1"
BF2 = "Map Set 6/16x17 BattleForce 2"
JUMPERS = {n: t for n, t in UNIT_TEMPLATES.items() if t.jump_mp > 0}
#: every (unit, jump MP, stand cost) of a jumper with a reach
JUMP_COMBOS = [(n, j, sc) for n, t in JUMPERS.items() for sc in (0, 1, 2)
               for j in range(1, t.jump_mp + 1) if j - sc > 0]
BASES = list(range(2, 16)) + [AUTOMATIC_FAIL, IMPOSSIBLE]
CHUNKS = 4          # start columns x % CHUNKS == k: test items for xdist


def _short(name):
    return name.split("/")[-1].split(" ", 1)[1].replace(" ", "_")


BOARD_CHUNKS = [pytest.param(b, k, id=f"{_short(b)}-{k}")
                for b in SUPPORTED_BOARDS for k in range(CHUNKS)]


@pytest.fixture(scope="module")
def boards(megamek_dir, megamek_boards_dir):
    from megamek_gym.config import MegaMekConfig
    from megamek_gym.sim.env import MegaMekSimEnv
    return {name: MegaMekSimEnv._load_board(MegaMekConfig(board=name, megamek_dir=megamek_dir))
            for name in SUPPORTED_BOARDS}


@pytest.fixture
def spy(compiled_pathfind, monkeypatch):
    """movement on the compiled module, its calls counted: {name: [answered, declined]}."""
    calls = {"enumerate_jump_moves": [0, 0], "build_moves": [0, 0]}

    def counted(name):
        real = getattr(compiled_pathfind, name)

        def f(*a):
            out = real(*a)
            calls[name][0 if out is not None else 1] += 1
            return out
        return staticmethod(f)

    class Spy:
        SOURCE_HASH = compiled_pathfind.SOURCE_HASH
        facing_bfs_deque = staticmethod(compiled_pathfind.facing_bfs_deque)
        enumerate_jump_moves = counted("enumerate_jump_moves")
        build_moves = counted("build_moves")
    monkeypatch.setattr(mv, "_pathfind", Spy)
    return calls


def _python(fn, *a, **kw):
    saved = mv._pathfind
    mv._pathfind = None
    try:
        return fn(*a, **kw)
    finally:
        mv._pathfind = saved


def _same(compiled, python, what):
    if (type(compiled) is not list or marshal.dumps(compiled, 2) != marshal.dumps(python, 2)
            or len({id(m) for m in compiled}) != len(compiled)):
        diff = next((i for i, (a, b) in enumerate(zip(compiled, python))
                     if marshal.dumps(a, 2) != marshal.dumps(b, 2)), None)
        pytest.fail(f"compiled != Python: {what}; lengths {len(compiled)} / {len(python)}, "
                    f"first difference at {diff}: "
                    f"{compiled[diff] if diff is not None else None!r} / "
                    f"{python[diff] if diff is not None else None!r}")


def _jumper(name, x, y, jump):
    """A pristine *name* at (x, y) with *jump* working jets (all torso jets)."""
    u = Unit(UNIT_TEMPLATES[name], 0, 0, x, y)
    left = jump
    for loc in (Location.CT, Location.LT, Location.RT):
        if loc in u.jump_jets_remaining:
            keep = min(left, u.template.jump_jet_locations[loc])
            u.jump_jets_remaining[loc] = keep
            left -= keep
    assert u.jump_mp == jump and left == 0
    return u


def _starts(bd, chunk):
    return [(x, y) for x in range(bd.width) if x % CHUNKS == chunk for y in range(bd.height)]


def _check_jumps(bd, u, sc, enemy, counts, what):
    compiled = mv._enumerate_jump_moves(u, bd, enemy_xy=enemy, stand_cost=sc)
    python = _python(mv._enumerate_jump_moves, u, bd, enemy_xy=enemy, stand_cost=sc)
    _same(compiled, python, what)
    counts[0] += 1
    counts[1] += mv.jump_mp_with_terrain(u, bd) - sc > 0     # the module is asked
    counts[2] += len(python)


@pytest.mark.parametrize("board,chunk", BOARD_CHUNKS)
def test_jumps_every_start_reach_and_enemy_hex(boards, spy, board, chunk):
    """Product A (module docstring)."""
    bd = boards[board]
    hexes = [(x, y) for x in range(bd.width) for y in range(bd.height)]
    counts = [0, 0, 0]
    for x, y in _starts(bd, chunk):
        for name, jump, sc in JUMP_COMBOS:
            u = _jumper(name, x, y, jump)
            reach = jump - sc
            enemies = [None] + [h for h in hexes if FULL
                                or bd.hex_distance(x, y, h[0], h[1]) <= reach + 1]
            for e in enemies:
                _check_jumps(bd, u, sc, e, counts, f"{name} jump {jump} stand {sc} at "
                             f"({x}, {y}) enemy {e}")
    assert spy["enumerate_jump_moves"] == [counts[1], 0]
    assert counts[1] > 0.5 * counts[0] and counts[2] > 30 * counts[0]


def _deepened(bd, depth):
    b = bd.snapshot()
    b._depth = [[depth if v > 0 else 0 for v in col] for col in b._depth]
    return b


@pytest.mark.parametrize("board,chunk", BOARD_CHUNKS + [
    pytest.param(f"{BF2}|deep{d}", k, id=f"BattleForce_2_deep{d}-{k}")
    for d in (3, 4) for k in range(CHUNKS)])
def test_jumps_every_landing_roll(boards, spy, board, chunk):
    """Product B (module docstring)."""
    name, _, deep = board.partition("|deep")
    bd = boards[name] if not deep else _deepened(boards[name], int(deep))
    counts = [0, 0, 0]
    for x, y in _starts(bd, chunk):
        for uname, jump, sc in JUMP_COMBOS:
            for damaged in (False, True):
                for base in BASES:
                    u = _jumper(uname, x, y, jump)
                    u.gyro_hits = int(damaged)
                    u.base_piloting_target = (lambda b=base: b)
                    assert mv.landing_roll_needed(u) is damaged
                    _check_jumps(bd, u, sc, None, counts, f"{uname} jump {jump} stand {sc} "
                                 f"at ({x}, {y}) base {base} damaged {damaged}")
    assert spy["enumerate_jump_moves"] == [counts[1], 0]
    assert counts[1] > 0.5 * counts[0] and counts[2] > 30 * counts[0]


def _ground_units():
    """(label, unit factory(x, y, f), sprint MP or None) of the build_moves product."""
    out = []
    for name, t in UNIT_TEMPLATES.items():
        walks = range(1, t.walk_mp + 1) if FULL else [None]
        for walk in walks:
            for gyro in ((0, 1) if FULL else (0,)):
                for sprint in (False, True):
                    def make(x, y, f, t=t, walk=walk, gyro=gyro):
                        u = Unit(t, 0, 0, x, y, f)
                        if walk is not None:
                            u._mp_walk_override = walk
                        u.gyro_hits = gyro
                        return u
                    out.append((f"{name} walk {walk} gyro {gyro} sprint {sprint}", make, sprint))
        if FULL:
            def hip(x, y, f, t=t):
                u = Unit(t, 0, 0, x, y, f)
                u.hip_hits[0] = True
                return u

            def leg(x, y, f, t=t):
                u = Unit(t, 0, 0, x, y, f)
                u.loc_destroyed[Location.LL] = True
                return u
            out += [(f"{name} hip", hip, True), (f"{name} leg lost", leg, False)]
    return out


@pytest.mark.parametrize("board,chunk", BOARD_CHUNKS)
def test_move_dicts_every_start_state(boards, spy, board, chunk, monkeypatch):
    """Ground move dicts (module docstring): the results of the real searches
    of every start state, through both forms of ``_build_moves_deque``."""
    bd = boards[board]
    real = mv._build_moves_deque
    seen = [0, 0, 0]          # calls, moves, sprint moves
    where = [""]

    def check(unit, *a, **kw):
        compiled = real(unit, *a, **kw)
        python = _python(real, unit, *a, **kw)
        _same(compiled, python, where[0])
        seen[0] += 1
        seen[1] += len(python)
        seen[2] += sum(1 for m in python if m.get("is_sprint"))
        return compiled
    monkeypatch.setattr(mv, "_build_moves_deque", check)
    n = 0
    for x, y in _starts(bd, chunk):
        for f in range(6):
            for label, make, sprint in _ground_units():
                u = make(x, y, f)
                if u.walk_mp <= 0:
                    continue
                where[0] = f"{label} at ({x}, {y}, {f})"
                mv._enumerate_standing_moves(u, bd, enemy_xy=None,
                                             sprint_mp=u.sprint_mp if sprint else None)
                n += 1
    assert seen[0] == n and spy["build_moves"] == [n, 0]
    assert seen[1] > 10 * n and seen[2] > n


#: the supported units' (walk, run) MP pairs
_MP_PAIRS = sorted({(t.walk_mp, t.run_mp) for t in UNIT_TEMPLATES.values()})
_BSTEP_BOARDS = ["Map Set 6/16x17 City (Downtown)", BF2]


def _bstep_starts(bd, chunk):
    """Every start hex of a board with buildings; on the others its bridge
    and water hexes and their neighbours."""
    has_bldg = any(bd._bldg_cf[x][y] > 0 for x in range(bd.width) for y in range(bd.height))
    out = []
    for x, y in _starts(bd, chunk):
        near = [(x, y)] + [bd.neighbor_table[x][y][f] for f in range(6)]
        if has_bldg or any(nx >= 0 and (bd._bridge_cf[nx][ny] > 0 or bd._depth[nx][ny] > 0)
                           for nx, ny in near):
            out.append((x, y))
    return out


@pytest.mark.parametrize("board,chunk", [pytest.param(b, k, id=f"{_short(b)}-{k}")
                                         for b in _BSTEP_BOARDS for k in range(CHUNKS)])
def test_building_steps_every_start(boards, compiled_pathfind, monkeypatch, board, chunk):
    """Her search with Java's building steps (``java_bsteps``, T-454 / T-520;
    no turn on a roof the backward pass backed onto, T-640): every start hex
    of Downtown -- ground, building, water -- and BattleForce 2's bridge and
    water starts, x facing x the supported units' MP pairs x forward /
    backward, compiled against the Python body: results and accepted paths
    equal, and the compiled form answered every call."""
    bd = boards[board]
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
    n = 0
    for x, y in _bstep_starts(bd, chunk):
        for f in range(6):
            for walk, run in _MP_PAIRS:
                for backward in (False, True):
                    kw = dict(backward=backward, java_search=True, java_bsteps=True)
                    acc_c: dict = {}
                    acc_p: dict = {}
                    c = mv._facing_bfs_deque(bd, x, y, f, walk, run, 5, **kw, accepted_out=acc_c)
                    p = _python(mv._facing_bfs_deque, bd, x, y, f, walk, run, 5, **kw, accepted_out=acc_p)
                    what = f"({x}, {y}, {f}) MP {walk}/{run} backward {backward}"
                    assert repr(c) == repr(p), what
                    assert list(acc_c.items()) == list(acc_p.items()), what
                    assert repr(acc_c) == repr(acc_p), what
                    n += 1
    assert n > 0 and calls == [n, 0]


@pytest.mark.parametrize("board,chunk", [pytest.param(b, k, id=f"{_short(b)}-{k}")
                                         for b in _BSTEP_BOARDS for k in range(CHUNKS)])
def test_jumps_without_collapse_margin_every_start(boards, spy, board, chunk):
    """Her jump list (``collapse_margin`` off, T-641): every start hex of
    Downtown and BattleForce 2 (its bridge) x every (jumper, jump MP, stand
    cost) of product A x enemy: none and every hex within reach + 1, compiled
    against the Python loop; and against the RL list's (margin on) from the
    same state: a superset whose extra landings are all on a building or
    bridge whose CF is below the unit's weight + 10, some on every board."""
    bd = boards[board]
    hexes = [(x, y) for x in range(bd.width) for y in range(bd.height)]
    counts = [0, 0, 0]
    extra = 0
    for x, y in _starts(bd, chunk):
        for name, jump, sc in JUMP_COMBOS:
            u = _jumper(name, x, y, jump)
            reach = jump - sc
            weak = u.template.tonnage + 10
            for e in [None] + [h for h in hexes if bd.hex_distance(x, y, h[0], h[1]) <= reach + 1]:
                what = f"{name} jump {jump} stand {sc} at ({x}, {y}) enemy {e}"
                kw = dict(enemy_xy=e, stand_cost=sc, collapse_margin=False)
                compiled = mv._enumerate_jump_moves(u, bd, **kw)
                python = _python(mv._enumerate_jump_moves, u, bd, **kw)
                _same(compiled, python, what)
                counts[0] += 1
                counts[1] += mv.jump_mp_with_terrain(u, bd) - sc > 0
                counts[2] += len(python)
                rl = {(m["dest_x"], m["dest_y"], m["facing"]): m
                      for m in _python(mv._enumerate_jump_moves, u, bd, enemy_xy=e, stand_cost=sc)}
                hers = {(m["dest_x"], m["dest_y"], m["facing"]): m for m in python}
                assert rl.keys() <= hers.keys(), what
                assert all(marshal.dumps(rl[k], 2) == marshal.dumps(hers[k], 2) for k in rl), what
                for hx, hy, _f in hers.keys() - rl.keys():
                    cf = bd._bldg_cf[hx][hy] if bd._bldg_cf[hx][hy] > 0 else bd._bridge_cf[hx][hy]
                    assert 0 < cf < weak, what
                    extra += 1
    assert spy["enumerate_jump_moves"] == [counts[1], 0]
    assert counts[1] > 0.5 * counts[0] and extra > 0


def test_inside_jumps_without_collapse_margin_every_start(boards, spy):
    """Her jumps from inside a building (``inside.jump_moves(collapse_margin=
    False)``, ``princess_paths._inside_paths``; T-641): every Downtown
    building hex x every floor inside (elevation 0 .. height - 1) x every
    (jumper, jump MP, stand cost) of product A, compiled against the Python
    loop; and against the RL list's (margin on) from the same state: a
    superset, the shared landings identical, every extra one on a building
    whose CF is below the unit's weight + 10. The margin changes the list from
    78 of the 133 building hexes (575 of 1,995 ground-floor cases)."""
    from megamek_gym.sim import inside
    from megamek_gym.sim.elevation import in_building
    bd = boards["Map Set 6/16x17 City (Downtown)"]
    cases = changed = 0
    changed_ground, starts_changed = 0, set()
    for x in range(bd.width):
        for y in range(bd.height):
            if bd._bldg_group[x][y] < 0:
                continue
            for elev in range(bd._bldg_elev[x][y]):
                for name, jump, sc in JUMP_COMBOS:
                    u = _jumper(name, x, y, jump)
                    u.place(x, y, elev)
                    assert in_building(u, bd)
                    what = f"{name} jump {jump} stand {sc} inside ({x}, {y}) at {elev}"
                    compiled = inside.jump_moves(u, bd, stand_cost=sc, collapse_margin=False)
                    python = _python(inside.jump_moves, u, bd, stand_cost=sc, collapse_margin=False)
                    _same(compiled, python, what)
                    rl = {(m["dest_x"], m["dest_y"], m["facing"]): m
                          for m in _python(inside.jump_moves, u, bd, stand_cost=sc)}
                    hers = {(m["dest_x"], m["dest_y"], m["facing"]): m for m in python}
                    assert rl.keys() <= hers.keys(), what
                    assert all(marshal.dumps(rl[k], 2) == marshal.dumps(hers[k], 2) for k in rl), what
                    extra = hers.keys() - rl.keys()
                    for hx, hy, _f in extra:
                        assert 0 < bd._bldg_cf[hx][hy] < u.template.tonnage + 10, what
                    cases += 1
                    changed += bool(extra)
                    if extra and elev == 0:
                        changed_ground += 1
                        starts_changed.add((x, y))
    assert spy["enumerate_jump_moves"][0] > 0 and spy["enumerate_jump_moves"][1] == 0
    assert (changed_ground, len(starts_changed)) == (575, 78)
    assert 0 < changed < cases
