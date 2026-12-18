"""Deployment facings and order as Java's harness deploys (T-880).

Java's harness deploys the units in a deployment phase of its own (round 0):
the teams roll initiative for it (``TWGameManager.rollInitiative``: 2d6 per
team, both reroll on a tie) and the loser deploys first
(``TurnOrdered.generateTurnOrder``, lowest roll first; 1 vs N: the loser's
units all deploy, then the winner's). Then the round-1 initiative is rolled.

- The RL unit (``RLBotClient.fallbackDeploy``) faces the board centre,
  ``Coords(width / 2, height / 2)``, by ``Coords.direction``.
- A Princess unit (``Princess.getDeploymentFacing``) faces the first deployed
  enemy (the RL unit) if it has deployed, else the centre.
- In a dual-bot game (``opponentType rl``) the opponent is an RL bot too and
  faces the centre.

``tests/data/java_deploy_facings.json`` holds every stored Java start
(``tools/validation/deploy_facing_fixture.py``: the 6463b6e96d / 4df46c5cb8
corpus' dual-bot games and the T-083 pilot's games against Princess). The
deployment order is not in the records (the round-0 initiative is overwritten
in the roll log by round 1's), so a Princess row must match one of the two
orders, and the set must show both.
"""
from __future__ import annotations

import json
import random
import re
from pathlib import Path

import pytest

from megamek_gym.sim.deploy import deployment_facings
from megamek_gym.sim.firing import d6
from megamek_gym.sim.game import Game

FIXTURE = Path(__file__).parent / "data" / "java_deploy_facings.json"
TBT = "Trebuchet TBT-5S"


def _rows(mode: str | None = None) -> list[dict]:
    rows = json.loads(FIXTURE.read_text())
    return [r for r in rows if mode is None or r["mode"] == mode]


def _dims(board: str) -> tuple[int, int]:
    m = re.search(r"(\d+)x(\d+)", board)
    return int(m.group(1)), int(m.group(2))


def _facings(r: dict, rl_first: bool, princess: bool) -> tuple[int, int]:
    w, h = _dims(r["board"])
    rl, opps = deployment_facings(w, h, tuple(r["rl"]), [tuple(r["opp"])], rl_first, princess)
    return rl, opps[0]


def test_fixture_covers_both_harness_modes():
    rows = _rows()
    assert sum(r["n"] for r in rows if r["mode"] == "dual") == 1324
    assert sum(r["n"] for r in rows if r["mode"] == "princess") == 100


def test_every_dual_bot_start_faces_the_centre():
    """Both units are RL bots: each faces the board centre, whoever deploys first."""
    bad = [(r, first, _facings(r, first, princess=False))
           for r in _rows("dual") for first in (True, False)
           if _facings(r, first, princess=False) != (r["rl_facing"], r["opp_facing"])]
    assert not bad, bad[:5]


def test_every_princess_start_matches_one_deployment_order():
    """The RL unit faces the centre in every game; Princess faces the RL unit
    in the games it deployed first and the centre in the others. Where the two
    differ, the records show both orders."""
    seen = {True: 0, False: 0}
    bad = []
    for r in _rows("princess"):
        by_order = {first: _facings(r, first, princess=True) for first in (True, False)}
        if any(f[0] != r["rl_facing"] for f in by_order.values()):
            bad.append(("rl", r, by_order))
        orders = [first for first, f in by_order.items() if f[1] == r["opp_facing"]]
        if not orders:
            bad.append(("opp", r, by_order))
        elif len(orders) == 1:
            seen[orders[0]] += r["n"]
    assert not bad, bad[:5]
    # 16 games each way in the pilot (a fair coin: the deployment initiative)
    assert seen == {True: 16, False: 16}


def _reset(rl, opps, rl_first: bool, dual: bool = False, seed: int = 0) -> Game:
    g = Game(rl_unit_name=TBT, opponent_unit_names=[TBT] * len(opps),
             rl_start=tuple(rl), opp_starts=[tuple(o) for o in opps])
    if dual:
        g.opponent_move_source = "legal"
    g._roll_deployment_initiative = lambda: rl_first
    g.reset(seed=seed)
    return g


@pytest.mark.parametrize("mode", ["dual", "princess"])
def test_reset_deploys_every_battleforce2_start_as_java(mode):
    """``Game.reset`` (the default board, BattleForce 2) on every stored
    BattleForce 2 start: the recorded deployment facings, and the units'
    facings when the RL unit is asked first."""
    rows = [r for r in _rows(mode) if r["board"] == "Map Set 6/16x17 BattleForce 2"]
    if mode == "princess":
        # the pilot played Desert Mountain 2: its hexes on this board's
        # 16x17 grid give the rule the same geometry
        rows = _rows("princess")
    assert rows
    bad = []
    for r in rows:
        firsts = (True, False)
        got = {}
        for first in firsts:
            g = _reset(r["rl"], [r["opp"]], first, dual=(mode == "dual"))
            got[first] = tuple(g.deploy_facings)
            if g.rl_moves_first and (g.rl_unit.facing, g.opp_unit.facing) != got[first]:
                bad.append(("unit facings", r, first))
        want = (r["rl_facing"], r["opp_facing"])
        if mode == "dual" and set(got.values()) != {want}:
            bad.append(("dual", r, got))
        if mode == "princess" and want not in got.values():
            bad.append(("princess", r, got))
    assert not bad, bad[:5]


def test_princess_faces_the_rl_unit_only_when_it_deployed_first():
    # (12,16) faces north to the centre (8,8), north-west to the RL unit at (1,1)
    after = _reset((1, 1), [(12, 16)], rl_first=True)
    before = _reset((1, 1), [(12, 16)], rl_first=False)
    assert after.deploy_facings == [2, 5]
    assert before.deploy_facings == [2, 0]
    dual = _reset((1, 1), [(12, 16)], rl_first=True, dual=True)
    assert dual.deploy_facings == [2, 0]


def test_several_opponents_deploy_together():
    """1 vs N: the loser's units all deploy before the winner's
    (``TurnOrdered.generateTurnOrder``), so every Princess unit faces the RL
    unit or every one the centre."""
    opps = [(2, 16), (14, 15)]
    g = _reset((8, 1), opps, rl_first=True)
    assert g.deploy_facings == [3, 0, 0]
    g = _reset((8, 1), opps, rl_first=False)
    assert g.deploy_facings == [3, 1, 5]
    dual = _reset((8, 1), opps, rl_first=True, dual=True)
    assert dual.deploy_facings == [3, 1, 5]


def test_direction_rounds_as_java():
    """``Coords.direction``: ``Math.round`` (half up) on fdlibm's arctangent.
    A unit on the centre hex faces 5 (Java's direction to itself)."""
    assert deployment_facings(16, 17, (8, 8), [(8, 16)], True, True) == (5, [0])
    # two columns, three rows apart: fdlibm's atan sits one ulp below pi/6,
    # direction 0, where the platform's atan gives 1 (firing.java_atan)
    assert deployment_facings(16, 17, (6, 11), [(8, 16)], False, True)[0] == 0


def test_deployment_initiative_is_rolled_before_round_one():
    """The deployment initiative draws 2d6 per side (rerolled on a tie) from
    the game's dice before the round-1 initiative, RL unit first; the lower
    roll deploys first."""
    for seed in range(40):
        g = Game(rl_unit_name=TBT, opponent_unit_names=[TBT])
        g.reset(seed=seed)
        r = random.Random(seed)
        pairs = []
        for _ in range(2):
            while True:
                a, b = d6(2, r), d6(2, r)
                if a != b:
                    pairs.append((a, b))
                    break
        (da, db), (ia, ib) = pairs
        assert g.deploy_initiative == {"rl_roll": da, "opp_roll": db}
        assert g.rl_deploys_first == (da < db)
        assert g._last_initiative == {"rl_roll": ia, "opp_roll": ib}


def test_battleforce2_corner_start_as_java_logs():
    """The (0,0) corner start of dual Locust BattleForce 2 (T-1001), which the
    fixture's corpus has not got: Java's ``fallbackDeploy`` log lines of the
    600 stored outcome-parity games (javaref-6463b6e96d-nowake-t887 rl (0,0) /
    opp (7,16), 200 games; -t1001 swapped, 400) read ``Coords (0, 0) ...
    facing=2`` and ``Coords (7, 16) ... facing=0`` in every game, either client
    (docs/experiments/2026-12-18-t1001-corner-start.md)."""
    for first in (True, False):
        assert deployment_facings(16, 17, (0, 0), [(7, 16)], first, False) == (2, [0])
        assert deployment_facings(16, 17, (7, 16), [(0, 0)], first, False) == (0, [2])
