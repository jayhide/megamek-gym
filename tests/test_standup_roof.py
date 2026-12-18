"""A prone mek that stands up and then steps onto building roofs (docs/experiments/2026-12-17-t950-standup-roof.md).

Java (megamek ``6463b6e96d``): the GET_UP step sets the entity not prone
before anything else of the move happens (``entity.setProne(false)``,
MovePathHandler.java:3135, then the "getting up" roll in place); a roof step
rolls nothing and checks the building for collapse with the unit on it
(MovePathHandler.java:4828-4853), and the move ends early only when the unit
has fallen (``!wasProne && entity.isProne()``, :5188-5194). Until 2026-12-17 the
sim kept the unit's ``prone`` flag until the end of the move, so its roof step
took the standing-up unit for a fallen one: the move stopped on the first roof
hex with the unit still prone, no roll and no damage ("fell" with no fall).

The list's price of such a move leaves the get-up roll out
(``RLBotClient.getMovePathSuccessProbability`` skips "getting up",
RLBotClient.java:2015-2018), so a stand-up move priced 1.0 does fall on a
failed get-up roll in Java too; that part is Java's own.
"""

from __future__ import annotations

import random

import pytest

from megamek_gym.config import MegaMekConfig
from megamek_gym.sim.elevation import hex_elevation, unit_elevation
from megamek_gym.sim.env import MegaMekSimEnv
from megamek_gym.sim.game import Game
from megamek_gym.sim.movement import enumerate_moves

DOWNTOWN = "Map Set 6/16x17 City (Downtown)"


class Dice(random.Random):
    """2d6 sums in a given order (each split into two dice), then every die a 6."""

    def __new__(cls, sums):
        return super().__new__(cls, 0)

    def __init__(self, sums):
        super().__init__(0)
        self.dice = [d for s in sums for d in (s // 2, s - s // 2)]

    def randint(self, a, b):
        return self.dice.pop(0) if self.dice else b


@pytest.fixture(scope="module")
def board():
    cfg = MegaMekConfig(board=DOWNTOWN, backend="sim")
    cfg.megamek_dir = "../megamek"
    return MegaMekSimEnv._load_board(cfg)


def _game(board, unit_name, me, enemy):
    """A game with the RL unit prone at *me* (x, y, facing) and the opponent
    standing at *enemy*."""
    g = Game(rl_unit_name=unit_name, opponent_unit_names=[unit_name], rl_start=me[:2],
             opp_starts=(enemy[:2],), max_rounds=20, board=board)
    g.reset(seed=0)
    for u, (x, y, f) in ((g.rl_unit, me), (g.opp_unit, enemy)):
        u.place(x, y, hex_elevation(board, x, y))
        u.facing = f
        u.prone = False
    g.rl_unit.prone = True
    return g


def _psrs(info):
    """(reason, target, roll) of every roll recorded in a move's info."""
    return [(f.get("psr_reason"), f.get("psr_target"), f.get("psr_roll"))
            for f in info.get("standup_falls", [])]


def test_javas_locust_stands_up_and_runs_onto_the_roofs(board):
    """Java's record (``runs/java_corpus/6463b6e96d/raw/topup/
    downtown_locust_locust_s0_2.json.gz``, round 7, entity 2, moving first):
    the Locust prone at (0, 12) facing 4 on the street gets up (TN 5, rolled
    6), runs (1, 11), (2, 11), onto the roof of (1, 10) at elevation 2 and
    (0, 10), passes its skid check (TN 4, rolled 4) and ends at (0, 10)
    facing 3 on the roof, standing, 12 MP, a run, ``delta_distance`` 4. The
    list priced the move at 0.916 (the skid check only)."""
    g = _game(board, "Locust LCT-1V", (0, 12, 4), (1, 16, 1))
    u = g.rl_unit
    moves = enumerate_moves(u, board, g.opp_unit)
    i = next(k for k, m in enumerate(moves)
             if (m["dest_x"], m["dest_y"], m["facing"], m["mp_used"]) == (0, 10, 3, 12)
             and tuple(m["path"]) == ((1, 11), (2, 11), (1, 10), (0, 10))
             and not m.get("is_jump"))
    m = moves[i]
    assert list(m["elevations"]) == [0, 0, 2, 2]
    assert m["success_probability"] == pytest.approx(0.916, abs=5e-4)
    g.rng = Dice([6, 4])
    info = g._execute_move(u, moves, i, enemy_xy=(g.opp_unit.x, g.opp_unit.y))
    assert not info["fell"], info
    assert ((u.x, u.y), u.facing, unit_elevation(u, board), u.prone) == ((0, 10), 3, 2, False)
    assert (u.mp_used, u.movement_type, u.moved_hexes) == (12, "run", 4)
    assert g.rng.dice == [], "the sim rolled fewer dice than Java's two rolls"


def test_every_stand_up_roof_move_ends_where_it_was_priced(board):
    """Every ground move of the RL list from a prone start on every street
    and roof hex of Downtown whose path has a roof step, played with every die a 6 (the
    get-up passes, no other roll fails): the unit ends at the move's hex,
    facing and elevation, standing, with its MP (before 2026-12-17: stopped on the
    first roof hex, prone)."""
    g = _game(board, "Trebuchet TBT-5S", (0, 12, 4), (15, 0, 3))
    n = 0
    bad = []
    for x in range(board.width):
        for y in range(board.height):
            if (x, y) == (15, 0):
                continue
            c = g.clone(seed=0)
            u = c.rl_unit
            u.place(x, y, hex_elevation(board, x, y))
            moves = enumerate_moves(u, c.board, c.opp_unit)
            for i, m in enumerate(moves):
                if (m.get("is_jump") or not m.get("elevations")
                        or not any(e > 0 and board._bldg_cf[hx][hy] > 0
                                   for (hx, hy), e in zip(m["path"], m["elevations"]))):
                    continue
                n += 1
                d = c.clone(seed=0)
                d.rng = Dice([])
                du = d.rl_unit
                info = d._execute_move(du, moves, i, enemy_xy=(d.opp_unit.x, d.opp_unit.y))
                got = ((du.x, du.y), du.facing, unit_elevation(du, board), du.prone, du.mp_used)
                exp = ((m["dest_x"], m["dest_y"]), m["facing"], m["elevations"][-1], False,
                       m["mp_used"])
                if got != exp or info["fell"]:
                    bad.append(((x, y), m["path"], got, exp))
    assert n > 100, n
    assert not bad, (len(bad), bad[:3])


def test_stand_up_inside_a_building_then_onto_the_roofs(board):
    """The same from inside a building (``Game._inside_move_steps``, its own
    roof-step collapse check): a prone Locust on the ground floor of every
    Downtown building hex, every ground move of its list with a roof step,
    every die a 6: it ends where the move was priced, standing, with its MP.
    No stored Java decision has such a move (the inside replays of
    ``test_buildings_inside`` walk out onto the street); of the Trebuchet,
    Locust and UrbanMech only the Locust's list from inside has one (406
    moves). Before 2026-12-17 every one stopped on its
    first roof step, prone."""
    from megamek_gym.sim.elevation import in_building
    from megamek_gym.sim.inside import path_elevations
    g = _game(board, "Locust LCT-1V", (0, 12, 4), (15, 0, 3))
    n = 0
    bad = []
    for x in range(board.width):
        for y in range(board.height):
            if board._bldg_cf[x][y] <= 0 or (x, y) == (15, 0):
                continue
            c = g.clone(seed=0)
            u = c.rl_unit
            u.place(x, y, 0)
            assert in_building(u, c.board) and u.prone
            moves = enumerate_moves(u, c.board, c.opp_unit)
            for i, m in enumerate(moves):
                if m.get("is_jump") or not m.get("path"):
                    continue
                elevs = m.get("elevations") or path_elevations(c.board, x, y, 0, tuple(m["path"]))
                if not any(e > 0 and e == board._bldg_elev[hx][hy] and board._bldg_cf[hx][hy] > 0
                           for (hx, hy), e in zip(m["path"], elevs)):
                    continue
                n += 1
                d = c.clone(seed=0)
                d.rng = Dice([])
                du = d.rl_unit
                info = d._execute_move(du, moves, i, enemy_xy=(d.opp_unit.x, d.opp_unit.y))
                got = ((du.x, du.y), du.facing, unit_elevation(du, board), du.prone, du.mp_used)
                exp = ((m["dest_x"], m["dest_y"]), m["facing"], elevs[-1], False, m["mp_used"])
                if got != exp or info["fell"]:
                    bad.append(((x, y), m["path"], got, exp))
    assert n == 406, n
    assert not bad, (len(bad), bad[:3])
