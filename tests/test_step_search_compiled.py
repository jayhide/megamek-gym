"""The compiled step search (T-772): ``_pathfind.c``'s ``step_search`` and
``choose_paths`` against the Python bodies of ``inside.search`` and
``inside.best_paths`` / ``inside.sprint_paths``.

Every comparison is of the whole result as ``marshal.dumps(..., 2)``: dict
order, key and value types, floats bit for bit, the order of each node's
accepted paths (Java's queue order decides it). Each case also asserts that
the compiled form answered (a declined call would compare the Python body with
itself).

The fast subset here runs in the unit suite; ``tests/test_step_search_exhaustive.py``
(``-m exhaustive``) runs the full product with the same checker. Also here:
inputs the compiled form does not take, replaced mirrors and declines run the
Python body; direct calls with bad arguments raise; and seeded faults -- a copy
of ``_pathfind.c`` with one rule changed -- are caught by the fast subset.
"""

from __future__ import annotations

import marshal
import random
from pathlib import Path

import pytest

import megamek_gym.sim.inside as ins
import megamek_gym.sim.movement as mv
from megamek_gym.sim.board import (BASEMENT_NONE, BASEMENT_ONE_DEEP_FEET,
                                   BASEMENT_TWO_DEEP_FEET, BASEMENT_TWO_DEEP_HEAD, Board)
from megamek_gym.sim.unit import AUTOMATIC_FAIL, IMPOSSIBLE, UNIT_TEMPLATES, Unit

ROOT = Path(__file__).resolve().parents[1]
DOWNTOWN = "Map Set 6/16x17 City (Downtown)"
BF2 = "Map Set 6/16x17 BattleForce 2"
UNITS = sorted(UNIT_TEMPLATES)


def load_boards(megamek_dir):
    from megamek_gym.config import MegaMekConfig
    from megamek_gym.sim.env import MegaMekSimEnv
    return {name: MegaMekSimEnv._load_board(MegaMekConfig(board=name, megamek_dir=megamek_dir))
            for name in (DOWNTOWN, BF2)}


@pytest.fixture(autouse=True)
def _fresh_step_memo(monkeypatch):
    """The step memo is shared by the whole process: each test starts with an
    empty one, so that what it counts or corrupts does not depend on the
    searches of earlier tests in the same worker."""
    monkeypatch.setattr(ins, "_STEP_MEMOS", {})


@pytest.fixture(scope="module")
def boards(megamek_dir, megamek_boards_dir):
    return load_boards(megamek_dir)


# ---------------------------------------------------------------------------
# Boards, starts and units of the products
# ---------------------------------------------------------------------------

def building_hexes(bd):
    return [(x, y) for x in range(bd.width) for y in range(bd.height) if bd._bldg_cf[x][y] > 0]


def mutated(bd, kind):
    """A Downtown variant (``Board.snapshot``): *collapsed* -- every third
    building hex collapsed (rubble); *basements* -- every building hex's
    basement rolled, cycling through none / one deep / two deep, every
    fourth one collapsed; *cf* -- CF damage: CF 5 (below every unit's weight
    + 10), CF 0 still standing (T-763), CF 1 and the rest untouched, in turn."""
    b = bd.snapshot()
    hexes = building_hexes(b)
    if kind == "collapsed":
        for i, (x, y) in enumerate(hexes):
            if i % 3 == 0:
                b.collapse_building(x, y)
    elif kind == "basements":
        kinds = (BASEMENT_NONE, BASEMENT_ONE_DEEP_FEET, BASEMENT_TWO_DEEP_FEET,
                 BASEMENT_TWO_DEEP_HEAD)
        for i, (x, y) in enumerate(hexes):
            b._bldg_basement[x][y] = kinds[i % len(kinds)]
            b._bldg_basement_collapsed[x][y] = i % 4 == 3
    elif kind == "cf":
        for i, (x, y) in enumerate(hexes):
            cf = b._bldg_cf[x][y]
            b.damage_building(x, y, cf - (5, 0, 1, cf)[i % 4], collapse=False)
    else:
        raise ValueError(kind)
    return b


MUTATIONS = ("collapsed", "basements", "cf")


def start_elevations(bd, x, y):
    """The elevations a mek can start at in (x, y): a building hex's basement
    (once rolled), every floor and its roof; a bridge's deck and the bottom
    under it; the bottom of water; the ground."""
    if bd._bldg_cf[x][y] > 0:
        return list(range(-bd.basement_depth(x, y), bd._bldg_elev[x][y] + 1))
    out = [-bd._depth[x][y]]
    if bd._bridge_cf[x][y] > 0:
        out.append(bd._bridge_elev[x][y])
    return out


def make_unit(name, x, y, f, elev, prone=False, gyro=0, walk=None, piloting=None):
    u = Unit(UNIT_TEMPLATES[name], 0, 0, x, y, f)
    u.place(x, y, elev)
    u.prone = prone
    u.gyro_hits = gyro
    if walk is not None:
        u._mp_walk_override = walk
    if piloting is not None:
        u.base_piloting_target = (lambda p=piloting: p)
    return u


class Enemy:
    """An enemy mek as ``inside.enemy_levels`` reads it."""

    def __init__(self, x, y, elev, prone):
        self.x, self.y, self.elevation, self.prone = x, y, elev, prone
        self.elevation_at = (x, y)
        self.destroyed, self.deployed = False, True


# ---------------------------------------------------------------------------
# The checker: both forms of every search and choice a state makes
# ---------------------------------------------------------------------------

def python_form(fn, *a, **kw):
    saved = mv._pathfind
    mv._pathfind = None
    try:
        return fn(*a, **kw)
    finally:
        mv._pathfind = saved


def same(compiled, python, what):
    if marshal.dumps(compiled, 2) != marshal.dumps(python, 2):
        detail = ""
        if isinstance(python, dict) and isinstance(compiled, dict):
            if list(compiled) != list(python):
                detail = f"keys {list(compiled)[:6]} / {list(python)[:6]}"
            else:
                k = next(k for k in python if marshal.dumps(compiled[k], 2)
                         != marshal.dumps(python[k], 2))
                detail = f"at {k}: {compiled[k]!r} / {python[k]!r}"
        pytest.fail(f"compiled != Python: {what}; {detail}"[:3000])


class Checker:
    """Installs on ``inside``: every ``search``, ``best_paths`` and
    ``sprint_paths`` call is made in both forms and compared; ``counts``:
    calls, compiled answers and declines per function."""

    def __init__(self, monkeypatch):
        self.what = ""
        self.counts = {n: [0, 0, 0] for n in ("search", "best_paths", "sprint_paths")}
        self.real = {n: getattr(ins, n) for n in self.counts}
        self.answers = {"search": [0, 0], "choice": [0, 0]}
        real_cs, real_cc = ins._compiled_search, ins._compiled_choice

        def cs(*a):
            out = real_cs(*a)
            if mv._pathfind is not None:
                self.answers["search"][out is None] += 1
            return out

        def cc(*a):
            out = real_cc(*a)
            if mv._pathfind is not None:
                self.answers["choice"][out is None] += 1
            return out
        monkeypatch.setattr(ins, "_compiled_search", cs)
        monkeypatch.setattr(ins, "_compiled_choice", cc)
        for name in self.counts:
            monkeypatch.setattr(ins, name, self._both(name))

    def _both(self, name):
        real = self.real[name]

        def f(*a, **kw):
            if mv._pathfind is None:            # inside a Python-form comparison
                return real(*a, **kw)
            kind = "search" if name == "search" else "choice"
            before = list(self.answers[kind])
            compiled = real(*a, **kw)
            answered = self.answers[kind][0] - before[0]
            python = python_form(real, *a, **kw)
            same(compiled, python, f"{name} {self.what}")
            c = self.counts[name]
            c[0] += 1
            c[1] += answered
            c[2] += self.answers[kind][1] - before[1]
            return compiled
        return f

    def all_answered(self):
        for name, (n, answered, declined) in self.counts.items():
            assert answered == n and declined == 0, (name, self.counts[name])


def check_state(chk, bd, u, enemies=(), princess=True):
    """Every search and choice of *u*'s RL list (with the sprint tier) and,
    with *princess*, Princess's list from inside, in both forms; and the RL
    list itself (``rl_moves``) the same both ways."""
    chk.what = (f"{u.template.name} at ({u.x}, {u.y}, {u.facing}) elevation {u.elevation} "
                f"prone {u.prone} gyro {u.gyro_hits} walk {u.walk_mp} "
                f"enemies {[(e.x, e.y, e.elevation, e.prone) for e in enemies]}")
    enemies = list(enemies)
    moves = ins.rl_moves(u, bd, enemies, sprint_mp=u.sprint_mp)
    same(moves, python_form(ins.rl_moves, u, bd, enemies, sprint_mp=u.sprint_mp),
         f"rl_moves {chk.what}")
    if princess:
        ins.princess_moves(u, bd, enemies)
    return len(moves)


def run_starts(chk, bd, starts, names, postures=(False, True), facings=range(6), **unit_kw):
    """check_state over starts x units x facings x every start elevation x
    postures; the number of states and of moves."""
    n = moves = 0
    for x, y in starts:
        for elev in start_elevations(bd, x, y):
            for name in names:
                for f in facings:
                    for prone in postures:
                        u = make_unit(name, x, y, f, elev, prone=prone, **unit_kw)
                        if u.walk_mp <= 0:
                            continue
                        moves += check_state(chk, bd, u)
                        n += 1
    return n, moves


def sample(bd, k, stride=23):
    """Every *stride*-th hex of the board, offset *k*: a fast subset that
    still has building, street and water starts."""
    return [(x, y) for x in range(bd.width) for y in range(bd.height)
            if (x * bd.height + y) % stride == k % stride]


# ---------------------------------------------------------------------------
# Fast subset (unit suite)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name", UNITS)
def test_rl_and_princess_lists_of_a_sample_of_starts(boards, compiled_pathfind, monkeypatch,
                                                      name):
    """A sample of Downtown starts (street, water, every floor and roof of a
    building), every facing, standing and prone: every search and choice
    the same both ways, the compiled form answering every call."""
    chk = Checker(monkeypatch)
    bd = boards[DOWNTOWN]
    k = UNITS.index(name)
    starts = sample(bd, 2 * k) + sample(bd, 2 * k + 1)
    n, moves = run_starts(chk, bd, starts, [name], facings=[k % 6, (k + 3) % 6])
    chk.all_answered()
    assert n > 40 and moves > 10 * n
    assert chk.counts["sprint_paths"][0] > 0


@pytest.mark.parametrize("kind", MUTATIONS)
def test_mutated_downtown_sample(boards, compiled_pathfind, monkeypatch, kind):
    """Collapsed buildings, rolled (and collapsed) basements, CF damage."""
    chk = Checker(monkeypatch)
    bd = mutated(boards[DOWNTOWN], kind)
    n, _ = run_starts(chk, bd, sample(bd, 5, stride=17), ["Locust LCT-1V", "Hunchback HBK-4G"],
                      facings=[1, 4])
    chk.all_answered()
    assert n > 40
    if kind == "basements":
        assert any(start_elevations(bd, x, y)[0] < 0 for x, y in building_hexes(bd))


def test_enemies_next_to_the_start(boards, compiled_pathfind, monkeypatch):
    """An enemy mek in each hex next to a sample of starts, at each of its
    elevations, standing and prone (``Compute.isEnemyIn`` per step)."""
    chk = Checker(monkeypatch)
    bd = boards[DOWNTOWN]
    n = blocked = 0
    for x, y in sample(bd, 3, stride=29):
        for elev in start_elevations(bd, x, y):
            u = make_unit("Locust LCT-1V", x, y, (x + y) % 6, elev)
            free = len(python_form(ins.rl_moves, u, bd, []))
            for d in range(6):
                ex, ey = bd.neighbor_table[x][y][d]
                if ex < 0:
                    continue
                for e_elev in start_elevations(bd, ex, ey):
                    for prone in (False, True):
                        e = Enemy(ex, ey, e_elev, prone)
                        got = check_state(chk, bd, u, [e], princess=False)
                        blocked += got < free
                        n += 1
    chk.all_answered()
    assert n > 100 and blocked > 10


def test_piloting_and_damage(boards, compiled_pathfind, monkeypatch):
    """Base piloting 2..15, Java's AUTOMATIC_FAIL and IMPOSSIBLE (every
    probability of the table and off it), a gyro hit, walk MP 1..template."""
    chk = Checker(monkeypatch)
    bd = boards[DOWNTOWN]
    starts = sample(bd, 7, stride=41)
    for p in list(range(2, 16)) + [AUTOMATIC_FAIL, IMPOSSIBLE]:
        run_starts(chk, bd, starts, ["Trebuchet TBT-5S"], postures=(False,), facings=[2],
                   piloting=p)
    for walk in range(1, UNIT_TEMPLATES["Locust LCT-1V"].walk_mp + 1):
        run_starts(chk, bd, starts, ["Locust LCT-1V"], facings=[5], walk=walk, gyro=1)
    chk.all_answered()


def test_random_direct_searches(boards, compiled_pathfind, monkeypatch):
    """``search`` called directly with arguments the lists never give: odd
    own elevations, MP up to 20, every stand cost with and without the
    get-up path, enemy occupants anywhere at random levels; on Downtown and
    on BattleForce 2 (its bridge and water)."""
    chk = Checker(monkeypatch)
    rng = random.Random(772)
    for name, cases in ((DOWNTOWN, 500), (BF2, 150)):
        bd = boards[name]
        for _ in range(cases):
            x, y, f = rng.randrange(bd.width), rng.randrange(bd.height), rng.randrange(6)
            own = rng.choice(start_elevations(bd, x, y) + [rng.randrange(-3, 6)])
            run = rng.randrange(0, 21)
            stand = rng.choice([0, 0, 1, 2, 3])
            occ = {}
            for _ in range(rng.choice([0, 0, 1, 2, 3])):
                occ.setdefault((rng.randrange(bd.width), rng.randrange(bd.height)), []).append(
                    (rng.randrange(-2, 6), rng.randrange(0, 2)))
            pil = rng.choice([rng.randrange(-2, 15), AUTOMATIC_FAIL])
            chk.what = f"{name} ({x}, {y}, {f}) own {own} run {run} stand {stand} occ {occ}"
            acc = ins.search(bd, x, y, f, own, run, run, pil, rng.choice([pil, -10]),
                             backward=rng.random() < 0.4, prone_stand_cost=stand,
                             mover_height=rng.choice([0, 1, 2]),
                             from_get_up=rng.random() < 0.5, occupants=occ)
            walk = rng.randrange(0, run + 1)
            fc = rng.choice([None, 1, 2, 3, 4])
            ins.best_paths(bd, acc, walk, (x, y, f), pil, stand > 0, fc)
            ins.sprint_paths(bd, acc, walk, (x, y, f), pil, stand > 0, fc)
    chk.all_answered()


# ---------------------------------------------------------------------------
# What the compiled form does not take, and replaced mirrors
# ---------------------------------------------------------------------------

def _both_search(bd, *a, **kw):
    c = ins.search(bd, *a, **kw)
    p = python_form(ins.search, bd, *a, **kw)
    same(c, p, f"search {a} {kw}")
    return c


@pytest.fixture
def spied(compiled_pathfind, monkeypatch):
    """{"search": [answered, declined or not asked], "choice": [...]} of the
    calls made with the compiled module loaded."""
    calls = {"search": [0, 0], "choice": [0, 0]}
    real_cs, real_cc = ins._compiled_search, ins._compiled_choice

    def cs(*a):
        out = real_cs(*a)
        if mv._pathfind is not None:
            calls["search"][out is None] += 1
        return out

    def cc(*a):
        out = real_cc(*a)
        if mv._pathfind is not None:
            calls["choice"][out is None] += 1
        return out
    monkeypatch.setattr(ins, "_compiled_search", cs)
    monkeypatch.setattr(ins, "_compiled_choice", cc)
    return calls


def _roof_start(bd):
    return next((x, y) for x, y in building_hexes(bd) if bd._bldg_elev[x][y] >= 2)


def test_a_replaced_rule_of_the_board_side_is_honoured_by_the_compiled_form(
        boards, spied, monkeypatch):
    """``step`` (and through it ``calc_elevation`` / ``step_cost``) is read
    by both forms: a seeded-error control that replaces it changes the
    compiled form's answer too."""
    bd = boards[DOWNTOWN]
    x, y = _roof_start(bd)
    plain = _both_search(bd, x, y, 0, 0, 6, 9, 5, 5)
    real = ins.step

    def no_building_cost(board, *a):
        out = real(board, *a)
        return out if out is None else out[:1] + (1,) + out[2:]
    monkeypatch.setattr(ins, "step", no_building_cost)
    patched = _both_search(bd, x, y, 0, 0, 6, 9, 5, 5)
    assert spied["search"] == [2, 0]
    assert marshal.dumps(plain, 2) != marshal.dumps(patched, 2)
    monkeypatch.setattr(ins, "_floor_rule", False)            # read by step: both forms
    _both_search(bd, x, y, 0, 0, 6, 9, 5, 5)
    assert spied["search"] == [3, 0]


@pytest.mark.parametrize("target,value", [
    ("turn_possible_at", lambda *a: True),
    ("building_roll_target", lambda board, p, x, y, d: p),
    ("distance_roll_mod", lambda d: 0),
    ("_hex_step", None),
    ("TYPE_ROLL_MOD", {1: 0, 2: 0, 3: 0, 4: 0}),
    ("movement.water_psr_modifier", lambda d: 0),
    ("movement._MAX_CONSEC_TURNS", 2),
    ("movement._STEP_PRONE_START", 9),
])
def test_a_replaced_mirror_runs_the_python_search(boards, spied, monkeypatch, target, value):
    bd = boards[DOWNTOWN]
    x, y = _roof_start(bd)
    mod = mv if target.startswith("movement.") else ins
    attr = target.split(".")[-1]
    if value is None:
        real = getattr(mod, attr)
        value = (lambda *a: real(*a))
    monkeypatch.setattr(mod, attr, value)
    _both_search(bd, x, y, 1, 0, 6, 9, 5, 5, prone_stand_cost=2)
    assert spied["search"] == [0, 1]


@pytest.mark.parametrize("target", [
    "_SkidFactors", "skid_probability", "skid_checks", "java_step_distances", "skid_modifier",
    "terrain_psr_modifier", "_java_node_order", "_java_hash_coords_facing",
    "_java_hashmap_capacity", "_java_hashmap_tree_order", "_board_move_sets",
    "inside._skid_factors", "Board.has_pavement", "_SkidFactors.__call__"])
def test_a_replaced_mirror_runs_the_python_choice(boards, spied, monkeypatch, target):
    bd = boards[DOWNTOWN]
    x, y = _roof_start(bd)
    acc = ins.search(bd, x, y, 2, 0, 6, 9, 5, 5)
    if target == "Board.has_pavement":
        real = Board.has_pavement
        monkeypatch.setattr(Board, "has_pavement", lambda self, *a: real(self, *a))
    elif target == "_SkidFactors.__call__":
        real = mv._SkidFactors.__call__
        monkeypatch.setattr(mv._SkidFactors, "__call__", lambda self, *a: real(self, *a))
    elif target == "_SkidFactors":
        monkeypatch.setattr(mv, "_SkidFactors", type("S", (mv._SkidFactors,), {}))
    else:
        mod = ins if target.startswith("inside.") else mv
        attr = target.split(".")[-1]
        real = getattr(mod, attr)
        monkeypatch.setattr(mod, attr, lambda *a, **kw: real(*a, **kw))
    c = ins.best_paths(bd, acc, 6, (x, y, 2), 5, False, 2)
    same(c, python_form(ins.best_paths, bd, acc, 6, (x, y, 2), 5, False, 2), target)
    c = ins.sprint_paths(bd, acc, 6, (x, y, 2), 5, False, 2)
    same(c, python_form(ins.sprint_paths, bd, acc, 6, (x, y, 2), 5, False, 2), target)
    assert spied["choice"] == [0, 2]


def test_a_board_overriding_has_pavement_runs_the_python_choice(boards, spied):
    bd = boards[DOWNTOWN].snapshot()
    x, y = _roof_start(bd)
    acc = ins.search(bd, x, y, 2, 0, 6, 9, 5, 5)
    sub = type("PavedEverywhere", (Board,), {"has_pavement": lambda self, x, y: True})
    bd.__class__ = sub
    same(ins.best_paths(bd, acc, 6, (x, y, 2), 5, False, 2),
         python_form(ins.best_paths, bd, acc, 6, (x, y, 2), 5, False, 2), "subclass")
    bd.__class__ = Board
    bd.has_pavement = lambda x, y: True
    same(ins.best_paths(bd, acc, 6, (x, y, 2), 5, False, 2),
         python_form(ins.best_paths, bd, acc, 6, (x, y, 2), 5, False, 2), "instance")
    assert spied["choice"] == [0, 2]


@pytest.mark.parametrize("label,args,kw", [
    ("float start", (3.0, 3, 0, 0), {}),
    ("bool facing", (3, 3, True, 0), {}),
    ("start off the board", (16, 3, 0, 0), {}),
    ("facing 6", (3, 3, 6, 0), {}),
    ("float own", (3, 3, 0, 0.0), {}),
    ("negative stand cost", (3, 3, 0, 0), {"prone_stand_cost": -1}),
    ("float piloting", (3, 3, 0, 0), {"piloting": 5.0}),
    ("huge piloting", (3, 3, 0, 0), {"piloting": 1 << 41}),
    ("occupants a list", (3, 3, 0, 0), {"occupants": [((4, 3), [(0, 1)])]}),
])
def test_inputs_the_compiled_search_does_not_take(boards, spied, label, args, kw):
    kw = dict(kw)
    run = kw.pop("run", 9)
    piloting = kw.pop("piloting", 5)
    bd = boards[DOWNTOWN]
    if label == "occupants a list":
        # the Python body takes any mapping with .get; the compiled form a dict
        class Occ(list):
            def get(self, k, d=None):
                return dict(self).get(k, d)
        kw["occupants"] = Occ(kw["occupants"])
    try:
        p = python_form(ins.search, bd, *args, 6, run, piloting, 5, **kw)
    except Exception as exc:                   # noqa: BLE001 - the Python body's own error
        with pytest.raises(type(exc)):
            ins.search(bd, *args, 6, run, piloting, 5, **kw)
    else:
        same(ins.search(bd, *args, 6, run, piloting, 5, **kw), p, label)
    assert spied["search"][0] == 0


@pytest.mark.parametrize("label", ["float psr", "list path", "negative bmask", "int illegal",
                                   "off-board entry", "short tuple", "tuple of entries",
                                   "float key", "huge bmask", "float first cost"])
def test_accepted_dicts_the_compiled_choice_declines(boards, spied, label):
    """An accepted dict of another shape than the search gives: the compiled
    choice declines and the Python body gives its own answer (or error)."""
    bd = boards[DOWNTOWN]
    x, y = _roof_start(bd)
    acc = python_form(ins.search, bd, x, y, 0, 0, 6, 9, 5, 5)
    k0 = next(iter(acc))
    e = acc[k0][0]
    fc = 2
    if label == "float psr":
        acc[k0][0] = e[:5] + (1,) + e[6:]
    elif label == "list path":
        acc[k0][0] = e[:6] + (list(e[6]),) + e[7:]
    elif label == "negative bmask":
        acc[k0][0] = e[:7] + (-1,) + e[8:]
    elif label == "huge bmask":
        acc[k0][0] = e[:7] + (1 << 70,) + e[8:]
    elif label == "int illegal":
        acc[k0][0] = e[:9] + (0,) + e[10:]
    elif label == "off-board entry":
        acc[k0][0] = (99,) + e[1:]
    elif label == "short tuple":
        acc[k0][0] = e[:10]
    elif label == "tuple of entries":
        acc[k0] = tuple(acc[k0])
    elif label == "float key":
        acc = {(float(k0[0]),) + k0[1:] if k == k0 else k: v for k, v in acc.items()}
    elif label == "float first cost":
        fc = 2.0
    for fn in (ins.best_paths, ins.sprint_paths):
        try:
            p = python_form(fn, bd, acc, 6, (x, y, 0), 5, False, fc)
        except Exception as exc:               # noqa: BLE001
            with pytest.raises(type(exc)):
                fn(bd, acc, 6, (x, y, 0), 5, False, fc)
        else:
            same(fn(bd, acc, 6, (x, y, 0), 5, False, fc), p, label)
    assert spied["choice"] == [0, 2]


@pytest.mark.parametrize("occ,answers", [
    ({(4, 3): [[0, 1]]}, False),                # a pair that is a list
    ({(4, 3): [(0, 1.0)]}, False),              # a float height
    ({(4, 3): [(0, 1 << 21)]}, False),          # a level out of range
    ({(4, 3): [(0, 1, 2)]}, False),             # a triple
    ({(4, 3): 7}, False),                       # not a sequence
    ({(4.0, 3): [(0, 1)]}, False),              # a float key
    ({(4, 3, 0): [(0, 1)]}, False),             # a key of three
    ({(40, 3): [(0, 1)], (-1, 2): [(0, 1)]}, True),  # keys off the board: never a step's hex
    ({(4, 3): ((0, 1), (2, 0))}, True),         # a tuple of pairs
    ({(4, 3): []}, True),                       # nobody there
])
def test_occupant_tables(boards, spied, occ, answers):
    """Occupant tables of another shape than ``enemy_levels`` gives: the
    compiled search declines (or, for one it reads the same way, answers),
    and the result is the Python body's (or its error)."""
    bd = boards[DOWNTOWN]
    try:
        p = python_form(ins.search, bd, 3, 3, 0, 0, 6, 9, 5, 5, occupants=occ)
    except Exception as exc:                   # noqa: BLE001
        with pytest.raises(type(exc)):
            ins.search(bd, 3, 3, 0, 0, 6, 9, 5, 5, occupants=occ)
    else:
        same(ins.search(bd, 3, 3, 0, 0, 6, 9, 5, 5, occupants=occ), p, repr(occ))
    assert spied["search"] == ([1, 0] if answers else [0, 1])


def test_an_int_pavement_table_is_read_as_its_truth(boards, spied):
    """``Board.has_pavement`` takes the truth of ``_paved``: a table of 0 / 1
    gives the compiled choice the same answer (backward paths read it)."""
    bd = boards[DOWNTOWN].snapshot()
    bd._paved = [[int(v) for v in col] for col in bd._paved]
    n = 0
    for x, y in sample(bd, 4, stride=19):
        acc = python_form(ins.search, bd, x, y, 0, 0, 6, 9, 5, 5, backward=True)
        same(ins.best_paths(bd, acc, 6, (x, y, 0), 5, False, 2),
             python_form(ins.best_paths, bd, acc, 6, (x, y, 0), 5, False, 2), (x, y))
        n += 1
    assert spied["choice"] == [n, 0]


def test_choice_on_a_board_without_pavement(boards, compiled_pathfind, monkeypatch):
    """Downtown with every road taken up (``has_any_pavement`` false: no skid
    factor at all) -- the one board shape the lists never meet, since every
    board with buildings in the pool has roads."""
    bd = boards[DOWNTOWN].snapshot()
    bd._paved = [[False] * bd.height for _ in range(bd.width)]   # shared by snapshots
    assert not any(v > 0 for col in bd._bridge_cf for v in col)
    bd.has_any_pavement = False
    chk = Checker(monkeypatch)
    n = 0
    for x, y in sample(bd, 12, stride=7):
        for own in start_elevations(bd, x, y):
            for backward in (False, True):
                chk.what = f"({x}, {y}) own {own} backward {backward}"
                acc = ins.search(bd, x, y, 1, own, 6, 9, 5, 5, backward=backward)
                ins.best_paths(bd, acc, 6, (x, y, 1), 5, False, 2)
                ins.sprint_paths(bd, acc, 6, (x, y, 1), 5, False, None)
                n += 1
    assert n > 12
    chk.all_answered()


def test_a_path_too_long_for_the_compiled_search(boards, spied):
    """A path of more than MAX_PATH (60) hexes: the Python body runs."""
    bd = boards[BF2]
    _both_search(bd, 0, 0, 2, 0, 90, 90, 5, 5)
    assert spied["search"] == [0, 1]


def _building_roll_start(bd):
    """A building hex whose search (own elevation 0, MP 6 / 9, piloting 4)
    reads building-roll targets, none of them 3..5 (the water-entry and
    backward targets of piloting 4): (x, y, targets)."""
    real = ins.building_roll_target
    seen: set = set()

    def counted(*a):
        t = real(*a)
        seen.add(t)
        return t
    ins.building_roll_target = counted
    try:
        for x, y in building_hexes(bd):
            seen.clear()
            python_form(ins.search, bd, x, y, 0, 0, 6, 9, 4, 4)
            if seen and not seen & {3, 4, 5}:
                return x, y, sorted(seen)
    finally:
        ins.building_roll_target = real
    raise AssertionError("no start reads a building roll")


def test_a_memo_value_or_probability_of_another_shape_declines(boards, spied, monkeypatch):
    bd = boards[DOWNTOWN].snapshot()
    x, y = _roof_start(bd)
    _both_search(bd, x, y, 0, 0, 6, 9, 5, 5)
    shared = ins._step_memo(bd, 0, False, 1)
    key = next(k for k, v in shared.items() if v is not None and k[:2] == (x, y))
    for bad in [shared[key][:8], shared[key][:5] + (1,) + shared[key][6:],
                (99,) + shared[key][1:], shared[key][:3] + (1.0,) + shared[key][4:]]:
        good = shared[key]
        shared[key] = bad
        try:
            p = python_form(ins.search, bd, x, y, 0, 0, 6, 9, 5, 5)
        except Exception as exc:               # noqa: BLE001
            with pytest.raises(type(exc)):
                ins.search(bd, x, y, 0, 0, 6, 9, 5, 5)
        else:
            same(ins.search(bd, x, y, 0, 0, 6, 9, 5, 5), p, repr(bad))
        shared[key] = good
    assert spied["search"] == [1, 4]
    probs = dict(mv._PSR_PROBS)
    probs[5] = 1                                    # an int: the compiled form declines
    monkeypatch.setattr(mv, "_PSR_PROBS", probs)
    _both_search(bd, x, y, 0, 0, 6, 9, 5, 5)
    assert spied["search"] == [1, 5]
    probs[5] = mv._psr_success_prob(5)
    # a start whose search reads building rolls past the water / backward targets
    bx, by, targets = _building_roll_start(bd)
    for t in targets:                               # read only by building rolls
        probs[t] = 1
    _both_search(bd, bx, by, 0, 0, 6, 9, 4, 4)
    assert spied["search"] == [1, 6]
    for t in targets:
        probs[t] = mv._psr_success_prob(t)
    acc = _both_search(bd, x, y, 0, 0, 6, 9, 4, 4)
    assert spied["search"] == [2, 6]
    for t in range(3, 11):              # every skid target of piloting 4 (after the search)
        probs[t] = 1
    for sx, sy in [(x, y) for x in range(bd.width) for y in range(bd.height)
                   if bd.has_pavement(x, y)]:
        acc = python_form(ins.search, bd, sx, sy, 0, 0, 6, 9, 4, 4)
        p = python_form(ins.best_paths, bd, acc, 6, (sx, sy, 0), 4, False, 2)
        same(ins.best_paths(bd, acc, 6, (sx, sy, 0), 4, False, 2), p, "int skid probability")
        if spied["choice"][1]:
            break
    assert spied["choice"][1] == 1


def test_odd_board_tables_decline(boards, spied):
    """A building-type, depth, CF or pavement entry that is not an exact int
    (or bool) where the compiled form reads it: it declines."""
    bd = boards[DOWNTOWN]
    x, y = _roof_start(bd)
    # a backward pass: its skid checks read the pavement table
    base = python_form(ins.search, bd, x, y, 0, 0, 6, 9, 5, 5, backward=True)
    for table in ("_bldg_type", "_bldg_cf", "_depth", "_bridge_cf", "_paved"):
        b = bd.snapshot()
        cols = [col[:] for col in getattr(b, table)]
        for cx in range(b.width):
            for cy in range(b.height):
                v = cols[cx][cy]
                cols[cx][cy] = float(v) if table != "_paved" else (1.0 if v else 0.0)
        setattr(b, table, cols)
        try:
            p = python_form(ins.search, b, x, y, 0, 0, 6, 9, 5, 5, backward=True)
        except Exception as exc:               # noqa: BLE001
            with pytest.raises(type(exc)):
                ins.search(b, x, y, 0, 0, 6, 9, 5, 5, backward=True)
            p = None
        else:
            same(ins.search(b, x, y, 0, 0, 6, 9, 5, 5, backward=True), p, table)
        acc = base
        same(ins.best_paths(b, acc, 6, (x, y, 0), 5, False, 2),
             python_form(ins.best_paths, b, acc, 6, (x, y, 0), 5, False, 2), table)
    assert spied["search"][1] > 0 and spied["choice"][1] > 0


def test_direct_calls_with_bad_arguments_raise(boards, compiled_pathfind):
    bd = boards[DOWNTOWN]
    fn = compiled_pathfind.step_search
    good = [{}, lambda *a: None, {}, dict(mv._PSR_PROBS), bd._bldg_cf, bd._bridge_cf, bd._depth,
            bd._bldg_type, bd.width, bd.height, 3, 3, 0, 0, 9, False, 0, 1, False, True, 2, 5,
            1.0, 1.0, 1.0, 1.0, 1.0]
    assert isinstance(fn(*good), dict)
    for i, v, exc in [(0, [], TypeError), (3, [], TypeError), (1, 3, TypeError),
                      (8, 0, ValueError), (10, -1, ValueError), (12, 6, ValueError),
                      (14, 1 << 21, ValueError), (16, -1, ValueError), (20, -1, ValueError),
                      (21, 1 << 41, ValueError), (9, 1 << 11, ValueError)]:
        args = list(good)
        args[i] = v
        if i == 9:
            args[8] = 1 << 10
        with pytest.raises(exc):
            fn(*args)
    choose = compiled_pathfind.choose_paths
    cgood = [{}, 0, bd.width, bd.height, 6, 3, 3, 0, None, True, bd.neighbor_table,
             frozenset(), bd._paved, bd._bridge_cf, 5, False, dict(mv._PSR_PROBS)]
    assert choose(*cgood) == ({}, {})
    cgood[1] = 1
    assert choose(*cgood) == {}
    for i, v, exc in [(0, [], TypeError), (16, [], TypeError), (11, set(), TypeError),
                      (1, 2, ValueError), (2, 0, ValueError), (5, 16, ValueError),
                      (7, 6, ValueError), (4, 1 << 21, ValueError), (14, 1 << 41, ValueError)]:
        args = list(cgood)
        args[i] = v
        with pytest.raises(exc):
            choose(*args)
    for f, args in ((fn, good), (choose, cgood)):      # an argument short, a string for an int
        with pytest.raises(TypeError):
            f(*args[:-1])
        with pytest.raises(TypeError):
            f(*(args[:2] + ["3"] + args[3:]) if f is choose else (args[:8] + ["3"] + args[9:]))


def test_a_tie_in_a_tree_bin_declines(compiled_pathfind):
    """Two keys of one hash in a treeified bin (tests/test_hashmap_order.py's
    construction): ``choose_paths`` declines as ``java_node_order`` does."""
    a, b = (3, 33, 2), (4, 2, 2)
    assert mv._java_hash_coords_facing(*a) == mv._java_hash_coords_facing(*b)

    def bin64(k):
        h = mv._java_hash_coords_facing(*k) & 0xFFFFFFFF
        return (h ^ (h >> 16)) & 63
    grid = [(x, y, f) for x in range(16) for y in range(17) for f in range(6)]
    same_bin = [k for k in grid if bin64(k) == bin64(a) and k != b][:9]
    fill, seen = [], {bin64(a)}
    for k in grid:
        if len(fill) < 25 and bin64(k) not in seen:
            fill.append(k)
            seen.add(bin64(k))
    keys = fill + same_bin + [a, b]
    acc = {k: [(k[0], k[1], k[2], 1, 1, 1.0, ((k[0], k[1]),), 0, False, False, (0,))]
           for k in keys}
    nb = [[[(-1, -1)] * 6 for _ in range(40)] for _ in range(16)]
    args = [acc, 0, 16, 40, 6, 0, 0, 0, None, False, nb, None, None, None, 5, False,
            dict(mv._PSR_PROBS)]
    assert compiled_pathfind.choose_paths(*args) is None
    args[0] = {k: v for k, v in acc.items() if k != b}
    assert compiled_pathfind.choose_paths(*args) is not None


# ---------------------------------------------------------------------------
# Seeded faults: a copy of _pathfind.c with one rule changed is caught
# ---------------------------------------------------------------------------

#: name -> (the line in _pathfind.c, its wrong form)
C_FAULTS = {
    # no turn on a roof 2 levels above the floor (own elevation 0)
    "turn_floor": ("t_ok = e.bwd ? d == 0 : (-max_change <= d && d <= max_change);",
                   "t_ok = e.bwd ? d == 0 : (-max_change <= d && d < max_change);"),
    # an enemy mek level with the step's top no longer blocks it
    "enemy_in": ("if (st->ne <= lo + oh && st->ne + mover_height >= lo) { blocked = 1; break; }",
                 "if (st->ne <= lo + oh && st->ne + mover_height > lo) { blocked = 1; break; }"),
    # the building roll counts the hexes before the step
    "building_roll": ("distance_roll_mod(new_hm)", "distance_roll_mod(e.hm)"),
    # Java's poll: a tie moves the last entry down (queue order)
    "queue_tie": ("if (last.key <= ch->key) break;", "if (last.key < ch->key) break;"),
    # the get-up step from a prone start at exactly the pass's MP is not queued
    "get_up": ("if (e.mp + stand <= eff_run_mp) {", "if (e.mp + stand < eff_run_mp) {"),
    # the backward elevation-change roll is left out
    "backward_roll": ("if (st->bwd_roll) p *= bwd_p;", "if (0) p *= bwd_p;"),
    # a skid check counts the step itself
    "skid_distance": ("skid_modifier(dist - 1)", "skid_modifier(dist)"),
    # a probability tie goes to the later path
    "choice_tie": ("(e->hm == k->hm && psr > k->psr)", "(e->hm == k->hm && psr >= k->psr)"),
    # no run-prohibition amnesty for the first step
    "amnesty": ("&& e->mp == first_cost;", "&& e->mp == first_cost && 0;"),
}


def _fault_states(chk, bd):
    """The fast subset the faults must be caught by: a sample of starts of
    two units, standing and prone; a prone Locust down to walk MP 2 (the
    get-up at the pass's last MP); a Trebuchet facing each water hex (a first
    step past walk MP, the run-prohibition amnesty); a Hunchback at every
    elevation of a sample of starts with an enemy next to it at each of its
    elevations."""
    run_starts(chk, bd, sample(bd, 0, stride=11), ["Locust LCT-1V", "Trebuchet TBT-5S"],
               facings=[0, 3])
    run_starts(chk, bd, sample(bd, 2, stride=31), ["Locust LCT-1V"], postures=(True,),
               facings=[2], walk=2)
    for wx, wy in [(x, y) for x in range(bd.width) for y in range(bd.height)
                   if bd._depth[x][y] > 0 and bd._bldg_cf[x][y] <= 0]:
        for d in range(6):
            x, y = bd.neighbor_table[wx][wy][d]
            if x >= 0 and bd._depth[x][y] == 0 and bd._bldg_cf[x][y] <= 0:
                check_state(chk, bd, make_unit("Trebuchet TBT-5S", x, y, (d + 3) % 6, 0),
                            princess=False)
    for x, y in sample(bd, 1, stride=13):
        for elev in start_elevations(bd, x, y):
            u = make_unit("Hunchback HBK-4G", x, y, 1, elev)
            for d in range(6):
                ex, ey = bd.neighbor_table[x][y][d]
                if ex >= 0:
                    for e_elev in start_elevations(bd, ex, ey):
                        check_state(chk, bd, u, [Enemy(ex, ey, e_elev, False)], princess=False)


@pytest.mark.parametrize("name", sorted(C_FAULTS))
def test_a_seeded_fault_is_caught(boards, pathfind_builder, monkeypatch, tmp_path, name):
    old, new = C_FAULTS[name]
    src = (ROOT / "megamek_gym" / "sim" / "_pathfind.c").read_text()
    assert src.count(old) == 1, name
    copy = tmp_path / "_pathfind_fault.c"
    copy.write_text(src.replace(old, new))
    monkeypatch.setattr(mv, "_pathfind", pathfind_builder(source=copy, tag=f"t772-{name}"))
    chk = Checker(monkeypatch)
    with pytest.raises(pytest.fail.Exception, match="compiled != Python"):
        _fault_states(chk, boards[DOWNTOWN])
