"""The RL list's price of a move against the rolls its execution makes (docs/experiments/2026-12-17-t950-standup-roof.md).

The agent sees each move's ``success_probability`` as an input; Java's is
``RLBotClient.getMovePathSuccessProbability`` (RLBotClient.java:2007-2033):
the product of the odds of the path's piloting rolls (``SharedUtility
.getPSRList``) without the "getting up" roll. Exact by construction, no
statistics: every ground move of the list, from sampled starts (standing and
prone, street, roof and water hexes, a damaged hip), is played with every
piloting die a 1 once the unit is up (its get-up roll passed):

* a move priced 1.0 makes no roll that can fail and ends where it was priced,
  standing, with its MP;
* a move priced below 1.0 makes at least one roll that fails.

The exceptions are Java's own and pinned by count with their cause:

* ``water after get-up``: a prone start's list has no water-entry roll
  (``movement._NO_WATER_ROLL``; Java's number, its path compiled with the
  entity prone), and the server rolls it (the entity is up, MovePathHandler
  .java:3135).
* ``run with damage after get-up``: the roll for running with a damaged hip
  or gyro needs a mek that can fall (``TWRulesPSR.checkRunningWithDamage``:
  ``entity.canFall()``, not prone), so a prone start's list has none, and the
  server rolls it after the steps (MovePathHandler.java:1328), the entity up.
"""

from __future__ import annotations

import collections
import random
from functools import lru_cache

import pytest

from megamek_gym.config import MegaMekConfig
from megamek_gym.sim.elevation import hex_elevation, unit_elevation
from megamek_gym.sim.env import MegaMekSimEnv
from megamek_gym.sim.game import Game
from megamek_gym.sim.game_movement import RUN_DAMAGE_REASON
from megamek_gym.sim.movement import enumerate_moves
from megamek_gym.sim.obs_los import move_ends_prone

BOARDS = {"downtown": "Map Set 6/16x17 City (Downtown)",
          "bf2": "Map Set 6/16x17 BattleForce 2"}


class OneDice(random.Random):
    """Every die a 1: every roll that can fail fails."""

    def randint(self, a, b):
        return a


class SixDice(random.Random):
    def randint(self, a, b):
        return b


@lru_cache(maxsize=None)
def _board(name):
    cfg = MegaMekConfig(board=BOARDS[name], backend="sim")
    cfg.megamek_dir = "../megamek"
    return MegaMekSimEnv._load_board(cfg)


def _game(board_name, unit_name):
    board = _board(board_name)
    g = Game(rl_unit_name=unit_name, opponent_unit_names=["Trebuchet TBT-5S"], rl_start=(0, 0),
             opp_starts=((15, 16),), max_rounds=20, board=board)
    g.reset(seed=0)
    return g


def _starts(g, stride):
    """(x, y, facing, prone, damaged hip) starts: every *stride*-th hex but the opponent's."""
    b = g.board
    k = 0
    for x in range(b.width):
        for y in range(b.height):
            if (x, y) == (g.opp_unit.x, g.opp_unit.y):
                continue
            k += 1
            if k % stride:
                continue
            yield x, y, k % 6, k % 2 == 0, k % 5 == 0


def _play(g, unit_start, moves, i):
    """A clone of *g* after the RL unit plays ``moves[i]`` with every die a 1
    once it is up; returns (clone, the piloting rolls the move made as
    (kind, target, passed), the move's record)."""
    c = g.clone(seed=0)
    rolls = []
    cls = type(c)
    roll, wall, stand = cls._roll_psr, cls._pass_building_wall, cls._stand_up

    def roll_spy(self, unit, modifier=0):
        r = roll(self, unit, modifier)
        rolls.append(("psr", r[1], r[0]))
        return r

    def wall_spy(self, unit, dest, backwards, distance=1):
        r = wall(self, unit, dest, backwards, distance)
        rolls.append(("wall", r["target"], r["passed"]))
        return r

    def stand_six(self, *a, **kw):
        self.rng = SixDice()
        try:
            return stand(self, *a, **kw)
        finally:
            self.rng = OneDice()

    cls._roll_psr, cls._pass_building_wall, cls._stand_up = roll_spy, wall_spy, stand_six
    try:
        c.rng = OneDice()
        info = c._execute_move(c.rl_unit, moves, i, enemy_xy=(c.opp_unit.x, c.opp_unit.y))
    finally:
        cls._roll_psr, cls._pass_building_wall, cls._stand_up = roll, wall, stand
    return c, rolls, info or {}


def _classes(board_name, unit_name, stride):
    g = _game(board_name, unit_name)
    b = g.board
    out = collections.Counter()
    for x, y, f, prone, hip in _starts(g, stride):
        s = g.clone(seed=0)
        u = s.rl_unit
        u.place(x, y, hex_elevation(b, x, y))
        u.facing, u.prone = f, prone
        if hip:
            u.hip_hits[0] = True
        moves = enumerate_moves(u, s.board, s.opp_unit)
        for i, m in enumerate(moves):
            if m.get("is_jump"):
                continue
            p = m.get("success_probability", 1.0)
            c, rolls, info = _play(s, (x, y), moves, i)
            cu = c.rl_unit
            failed = [r for r in rolls if not r[2]]
            out["n"] += 1
            if p >= 1.0:
                out["n priced 1.0"] += 1
                end = ((cu.x, cu.y), cu.facing, unit_elevation(cu, c.board), cu.prone, cu.mp_used)
                exp = ((m["dest_x"], m["dest_y"]), m["facing"],
                       m["elevations"][-1] if m.get("elevations") else hex_elevation(
                           c.board, m["dest_x"], m["dest_y"]),
                       move_ends_prone(s, u, m), m["mp_used"])
                if not failed and end == exp:
                    continue
                reason = info.get("psr_reason")
                if prone and reason == "water_entry":
                    out["water after get-up"] += 1
                elif prone and reason == RUN_DAMAGE_REASON:
                    out["run with damage after get-up"] += 1
                else:
                    out["other: priced 1.0"] += 1
            else:
                out["n priced below 1.0"] += 1
                if not failed:
                    out["other: priced below 1.0, no roll failed"] += 1
    return out


#: (board, unit): the classes of every 11th start (after the 2026-12-17 stand-up fix).
#: Before 2026-12-17 the Downtown Locust had 44 ``other: priced 1.0`` (a stand-up
#: stopped on its first roof step, prone) and 6 fewer ``run with damage after
#: get-up`` (the stop came before that roll): the control.
EXPECTED = {
    ("downtown", "Trebuchet TBT-5S"): {"n": 1561, "n priced 1.0": 1055, "n priced below 1.0": 506,
                                       "run with damage after get-up": 48},
    ("downtown", "Locust LCT-1V"): {"n": 4379, "n priced 1.0": 2355, "n priced below 1.0": 2024,
                                    "run with damage after get-up": 66},
    ("bf2", "Trebuchet TBT-5S"): {"n": 5253, "n priced 1.0": 4902, "n priced below 1.0": 351,
                                  "water after get-up": 56, "run with damage after get-up": 67},
    ("bf2", "Locust LCT-1V"): {"n": 15105, "n priced 1.0": 13633, "n priced below 1.0": 1472,
                               "water after get-up": 298, "run with damage after get-up": 101},
}


@pytest.mark.parametrize("board_name,unit_name", list(EXPECTED))
def test_price_holds_the_rolls_of_the_move(board_name, unit_name):
    got = dict(_classes(board_name, unit_name, stride=11))
    assert got == EXPECTED[(board_name, unit_name)]
