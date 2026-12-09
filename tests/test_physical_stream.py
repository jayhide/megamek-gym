"""The physical phase's draw order on Java's dice stream (no JVM).

``tests/sim_validation/physical_stream.py`` places each one-attack hit phase of
a stored physical-fixture game (real Princess, ``rngSeed`` set; megamek's
``SeededRandom``) on the stream Java drew it from, playing the sim's own
physical phase from every start the initiative records allow. The games
(``tests/data/physical_stream_games.json.gz``, collected with
``tests/sim_validation/physical_exchange.collect_physical_trace``): four of
``physical_punch_left`` (Princess's right arm destroyed: single left punches),
two of ``physical_punch_right`` and two of ``physical_preta_hunchback``
(kicks).

A single punch draws two to-hit rolls in Java (``pr.roll`` and
``pr.rollRight``, TWGameManager.java:28485, 28591) and resolves a left one on
the first (:11613). The sim draws the same: it places every left-punch phase
but one (round 11 of game 1: no start of its stretch gives Java's critical
roll after the location, under either order -- an unrecorded draw of another
thread, the module docstring). Drawing one roll per punch (the sim before
2026-12-08, the seeded control) places 10 of the 19. Right punches and kicks
do not tell the orders apart (their roll is the last to-hit draw either way):
both place them all, the control's check that the replay is not merely
failing under it.
"""

from __future__ import annotations

import gzip
import json
from contextlib import contextmanager
from pathlib import Path

import pytest

from megamek_gym.sim import game_combat, melee
from megamek_gym.sim.board import BOARD
from megamek_gym.sim.firing import d6
from tests.sim_validation.physical_stream import (
    initiative_chains, java_next_int, java_stream, stream_physical_game,
)

FIXTURE = Path(__file__).parent / "data" / "physical_stream_games.json.gz"


@pytest.fixture(scope="module")
def games():
    with gzip.open(FIXTURE, "rt") as f:
        data = json.load(f)
    assert data["board"] == "Map Set 6/16x17 Woodland"
    return data["games"]


@contextmanager
def one_roll_per_punch():
    """Seeded error: the sim's declaration before 2026-12-08 -- one 2d6 per
    arm that punches."""
    orig = game_combat.declare_physical_attack

    def declare(attacker, target, attack, rng, board=None):
        side = melee.determine_hit_side(attacker, target, board)
        parts = melee.attack_parts(attacker, target, attack["attack_type"],
                                   attack["arm_or_leg_idx"], board)
        for p in parts:
            p["roll"] = d6(2, rng)
        return {"attacker": attacker, "target": target, "attack_type": attack["attack_type"],
                "side": side, "parts": parts}
    game_combat.declare_physical_attack = declare
    try:
        yield
    finally:
        game_combat.declare_physical_attack = orig


# game -> (placed, read, unplaced rounds) under Java's order / the control
EXPECTED = {
    "physical_punch_left_1": ({"punch_left": 4}, {"punch_left": 5}, ["round 11"]),
    "physical_punch_left_2": ({"punch_left": 4}, {"punch_left": 4}, []),
    "physical_punch_left_3": ({"punch_left": 5}, {"punch_left": 5}, []),
    "physical_punch_left_4": ({"punch_left": 5}, {"punch_left": 5}, []),
    "physical_punch_right_1": ({"punch_right": 7}, {"punch_right": 7}, []),
    "physical_punch_right_2": ({"punch_right": 3}, {"punch_right": 3}, []),
    "physical_preta_hunchback_1": ({"kick_left": 3}, {"kick_left": 5}, ["round 2", "round 4"]),
    "physical_preta_hunchback_2": ({"kick_left": 9}, {"kick_left": 9}, []),
}
ONE_ROLL = {
    "physical_punch_left_1": ["round 6", "round 10", "round 13"],
    "physical_punch_left_2": ["round 13"],
    "physical_punch_left_3": ["round 4"],
    "physical_punch_left_4": ["round 5", "round 7", "round 8", "round 9"],
}


def test_java_random():
    """java.util.Random(42): nextInt(6) x 5, nextInt(8), nextInt(11) as Java
    prints them (javac'd one-liner, OpenJDK): 2,3,0,2,0,7,1."""
    s = java_stream(42, 7)
    got = [java_next_int(u, 6) for u in s[:5]] + [java_next_int(s[5], 8), java_next_int(s[6], 11)]
    assert got == [2, 3, 0, 2, 0, 7, 1]


def test_initiative_chains(games):
    """Every chain places every initiative record on the stream as 2d6 pairs."""
    g = games["physical_punch_left_3"]
    stream = java_stream(g["seed"])
    chains = initiative_chains(g["obs"], stream)
    assert chains
    for chain in chains:
        for k, (start, end) in chain.items():
            rolls = [r["roll"] for r in g["obs"][k]["roll_log"]["initiative"]["rolls"]]
            d = [java_next_int(u, 6) + 1 for u in stream[end:end + 2 * len(rolls)]]
            assert [d[2 * i] + d[2 * i + 1] for i in range(len(rolls))] == rolls
            assert start <= end


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_java_order(games, name):
    g = games[name]
    res = stream_physical_game(g["obs"], g["seed"], BOARD)
    placed, read, unplaced = EXPECTED[name]
    assert dict(res.placed) == placed, res.summary()
    assert dict(res.phases) == read, res.summary()
    assert [w for w, _ in res.unplaced] == unplaced, res.summary()


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_one_roll_control(games, name):
    """The seeded error loses left-punch phases and nothing else."""
    g = games[name]
    with one_roll_per_punch():
        res = stream_physical_game(g["obs"], g["seed"], BOARD)
    unplaced = [w for w, _ in res.unplaced]
    if name in ONE_ROLL:
        assert unplaced == ONE_ROLL[name], res.summary()
    else:
        assert unplaced == EXPECTED[name][2], res.summary()


def test_left_punch_totals(games):
    left = [n for n in EXPECTED if "punch_left" in n]
    read = sum(EXPECTED[n][1]["punch_left"] for n in left)
    java = sum(EXPECTED[n][0]["punch_left"] for n in left)
    control = read - sum(len(ONE_ROLL[n]) for n in left)
    assert (java, control, read) == (18, 10, 19)
