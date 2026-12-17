"""Exhaustive equivalence of the compiled step search (``_pathfind.c``
``step_search`` / ``choose_paths``, T-772) with the Python bodies of
``inside.search`` / ``inside.best_paths`` / ``inside.sprint_paths``, over the
start states of Downtown, the one supported board with buildings.

``-m exhaustive`` (excluded from the default run)::

    pytest -m exhaustive -n 3 tests/test_step_search_exhaustive.py

The checker is ``tests/test_step_search_compiled.py``'s: every search and
choice a state makes, in both forms, compared whole (``marshal``), the compiled
form answering every call; and the RL list (``rl_moves``) the same both ways.
Each state runs the RL list with the sprint tier (forward, backward and
sprint searches; the walk / run and sprint choices) and Princess's list from
inside (the backward pass to walk MP, the prone start from the empty path).

- A: every supported unit x every Downtown hex x every facing x every
  elevation it can start at there (street, water bottom, every floor, the
  roof) x standing / prone.
- B: the Locust at every hex and facing, at every start elevation, with an
  enemy mek in each neighbouring hex at each of its elevations, standing and
  prone (``Compute.isEnemyIn`` on each step).
- C: mutated Downtown boards (collapsed buildings, rolled and collapsed
  basements -- starts in the basement --, CF damage with weak and CF-0
  standing hexes) x every hex, facing and start elevation x the Locust and
  the Hunchback, standing and prone.
- D: base piloting 2..15, AUTOMATIC_FAIL, IMPOSSIBLE x the Trebuchet at every
  hex and start elevation, facing 0; walk MP 1..template x a gyro hit x the
  Locust, every hex, facing 3, standing and prone.
"""

from __future__ import annotations

import pytest

from megamek_gym.sim.unit import AUTOMATIC_FAIL, IMPOSSIBLE, UNIT_TEMPLATES
from tests.test_step_search_compiled import (DOWNTOWN, MUTATIONS, UNITS, Checker, Enemy,
                                              check_state, load_boards, make_unit, mutated,
                                              run_starts, start_elevations)

pytestmark = pytest.mark.exhaustive

CHUNKS = 4          # start columns x % CHUNKS == k: test items for xdist


@pytest.fixture(scope="module")
def boards(megamek_dir, megamek_boards_dir):
    return load_boards(megamek_dir)


def _starts(bd, chunk):
    return [(x, y) for x in range(bd.width) if x % CHUNKS == chunk for y in range(bd.height)]


@pytest.mark.parametrize("name", UNITS)
@pytest.mark.parametrize("chunk", range(CHUNKS))
def test_a_every_unit_start_facing_elevation_posture(boards, compiled_pathfind, monkeypatch,
                                                     name, chunk):
    chk = Checker(monkeypatch)
    bd = boards[DOWNTOWN]
    n, moves = run_starts(chk, bd, _starts(bd, chunk), [name])
    chk.all_answered()
    assert n > 300 and moves > 10 * n
    assert chk.counts["sprint_paths"][0] > 0


@pytest.mark.parametrize("column", range(16))
def test_b_enemy_in_every_neighbouring_hex(boards, compiled_pathfind, monkeypatch, column):
    """(one item per start column: the longest product)"""
    chk = Checker(monkeypatch)
    bd = boards[DOWNTOWN]
    n = 0
    for x, y in [(column, y) for y in range(bd.height)]:
        for elev in start_elevations(bd, x, y):
            for f in range(6):
                u = make_unit("Locust LCT-1V", x, y, f, elev)
                for d in range(6):
                    ex, ey = bd.neighbor_table[x][y][d]
                    if ex < 0:
                        continue
                    for e_elev in start_elevations(bd, ex, ey):
                        for prone in (False, True):
                            check_state(chk, bd, u, [Enemy(ex, ey, e_elev, prone)],
                                        princess=False)
                            n += 1
    chk.all_answered()
    assert n > 250


@pytest.mark.parametrize("kind", MUTATIONS)
@pytest.mark.parametrize("chunk", range(CHUNKS))
def test_c_mutated_boards(boards, compiled_pathfind, monkeypatch, kind, chunk):
    chk = Checker(monkeypatch)
    bd = mutated(boards[DOWNTOWN], kind)
    n, _ = run_starts(chk, bd, _starts(bd, chunk), ["Locust LCT-1V", "Hunchback HBK-4G"])
    chk.all_answered()
    assert n > 300


@pytest.mark.parametrize("chunk", range(CHUNKS))
def test_d_piloting_walk_mp_and_damage(boards, compiled_pathfind, monkeypatch, chunk):
    chk = Checker(monkeypatch)
    bd = boards[DOWNTOWN]
    starts = _starts(bd, chunk)
    for p in list(range(2, 16)) + [AUTOMATIC_FAIL, IMPOSSIBLE]:
        run_starts(chk, bd, starts, ["Trebuchet TBT-5S"], postures=(False,), facings=[0],
                   piloting=p)
    for walk in range(1, UNIT_TEMPLATES["Locust LCT-1V"].walk_mp + 1):
        for gyro in (0, 1):
            run_starts(chk, bd, starts, ["Locust LCT-1V"], facings=[3], walk=walk, gyro=gyro)
    chk.all_answered()
