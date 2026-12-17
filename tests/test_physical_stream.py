"""The physical phase's draw order on Java's dice stream (no JVM).

``tests/sim_validation/physical_stream.py`` places each one-attack hit phase of
a stored physical-fixture game (real Princess, ``rngSeed`` set; megamek's
``SeededRandom``) on the stream Java drew it from, playing the sim's own
physical phase from every start the initiative records allow. The games
(``tests/data/physical_stream_games.json.gz``, collected with
``tests/sim_validation/physical_exchange.collect_physical_trace`` through
``tools/validation/physical_games.py``; re-collected 2026-12-16 on the merged
upstream Java, megamek ``6463b6e96d``): four of ``physical_punch_left``
(Princess's right arm destroyed: single left punches), two of
``physical_punch_right`` and two of ``physical_preta_hunchback`` (kicks; the
second game ends in round 2 with no one-attack hit phase).

A single punch draws two to-hit rolls in Java (``pr.roll`` and
``pr.rollRight``, TWGameManager.java:28485, 28591) and resolves a left one on
the first (:11613). What the replay shows is an aggregate, not each phase
(the module docstring): a draw order that is not Java's still places a phase
by chance with probability 0.17-0.89 in the windows searched. Java's order
places all 30 left-punch phases; the one-roll order (the sim before
2026-12-08, the seeded control) places 11, about what chance gives (10.54
expected); chance places all 30 with probability ~2e-15
(``test_chance_level``). Right punches (5) and kicks (4) are placed under
both orders: they do not tell the orders apart (their roll is the last to-hit
draw either way), and that both place them is the check that the replay is not
merely failing under the control.

Every phase is placed only with Java's searchlight roll on a torso hit in the
model (TWDamageManager.java:840-866; module docstring): without it round 5 of
``physical_punch_left_1``, round 8 of ``physical_punch_left_3`` and rounds 3
and 4 of ``physical_punch_left_4`` are placed under no order (the roll's two
draws lie between the location and the critical roll); with a searchlight that
never breaks, round 6 of ``physical_punch_left_1``; with one that breaks on
any roll, round 4 of ``physical_punch_left_4``.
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
from tests.sim_validation import physical_stream
from tests.sim_validation.physical_stream import (
    chance_tail, initiative_chains, java_next_int, java_stream, stream_physical_game,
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


# game -> phases read (all placed) under Java's order
EXPECTED = {
    "physical_punch_left_1": {"punch_left": 7},
    "physical_punch_left_2": {"punch_left": 12},
    "physical_punch_left_3": {"punch_left": 8},
    "physical_punch_left_4": {"punch_left": 3},
    "physical_punch_right_1": {"punch_right": 1},
    "physical_punch_right_2": {"punch_right": 4},
    "physical_preta_hunchback_1": {"kick_left": 4},
    "physical_preta_hunchback_2": {},
}
# left-punch phases the one-roll control does not place
ONE_ROLL = {
    "physical_punch_left_1": ["round 3", "round 4", "round 6", "round 7"],
    "physical_punch_left_2": ["round 2", "round 3", "round 5", "round 6", "round 7", "round 8",
                              "round 9", "round 11", "round 12", "round 13"],
    "physical_punch_left_3": ["round 2", "round 7", "round 8", "round 10"],
    "physical_punch_left_4": ["round 2"],
}
# the bound test_chance_level holds chance to
CHANCE_BOUND = 1e-4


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


def _play(games, name):
    g = games[name]
    return stream_physical_game(g["obs"], g["seed"], BOARD)


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_java_order_places_every_phase(games, name):
    res = _play(games, name)
    assert dict(res.phases) == EXPECTED[name], res.summary()
    assert dict(res.placed) == EXPECTED[name], res.summary()
    assert res.unplaced == [], res.summary()


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_one_roll_control(games, name):
    """The seeded error loses left-punch phases and nothing else."""
    with one_roll_per_punch():
        res = _play(games, name)
    assert [w for w, _ in res.unplaced] == ONE_ROLL.get(name, []), res.summary()


def test_chance_level(games):
    """Java's order places more left-punch phases than chance would.

    The chance a draw order that is not Java's reproduces a phase's record
    from one (start, searchlight) pair is measured on the one-roll control: its
    matching pairs over the pairs it tried, every left-punch phase pooled
    (15 / 2,385, about 1 in 159). Each phase, searched over the pairs Java's
    order tried for it (the union over every initiative placement, so the
    best-placement count is bounded), is then placed by chance with
    p = 1 - (1 - q) ** pairs (0.17-0.89; 10.54 expected of 30). The
    probability that chance places as many phases as Java's order does (30)
    is ~2e-15, below CHANCE_BOUND; the control's own 11 is what chance gives:
    within one phase of chance's median (P(chance >= 10) > 1/2 >
    P(chance >= 12); P(chance >= 11) is 0.498).
    Approximations: phases are taken as independent (the windows of adjacent
    rounds overlap in some placements) and q as one rate for every phase (it
    varies with the rolls a record holds)."""
    left = sorted(ONE_ROLL)
    java = {n: _play(games, n) for n in left}
    with one_roll_per_punch():
        wrong = {n: _play(games, n) for n in left}
    tried = sum(w[1] for r in wrong.values() for w in r.windows.values())
    matched = sum(w[2] for r in wrong.values() for w in r.windows.values())
    q = matched / tried
    probs = [1 - (1 - q) ** w[1] for r in java.values() for w in r.windows.values()]
    placed = sum(r.placed["punch_left"] for r in java.values())
    control = sum(r.placed["punch_left"] for r in wrong.values())
    print(f"q = {matched} / {tried}; chance expects {sum(probs):.2f} of {len(probs)}; "
          f"Java's order {placed}, control {control}; "
          f"P(chance >= {placed}) = {chance_tail(probs, placed):.2e}")
    assert (placed, control, len(probs)) == (30, 11, 30)
    assert (matched, tried) == (15, 2385)
    assert chance_tail(probs, placed) < CHANCE_BOUND
    # the control is at chance level: its count within one of chance's median
    assert chance_tail(probs, control - 1) > 0.5 > chance_tail(probs, control + 1)


@contextmanager
def _patched(name, value):
    old = getattr(physical_stream, name)
    setattr(physical_stream, name, value)
    try:
        yield
    finally:
        setattr(physical_stream, name, old)


@pytest.mark.parametrize("patch, unplaced", [
    (("_TORSO", ()), {"physical_punch_left_1": ["round 5"], "physical_punch_left_3": ["round 8"],
                      "physical_punch_left_4": ["round 3", "round 4"]}),
    (("_LIGHT_BREAKS", 13), {"physical_punch_left_1": ["round 6"]}),
    (("_LIGHT_BREAKS", 2), {"physical_punch_left_4": ["round 4"]}),
], ids=["no_searchlight_roll", "searchlight_never_breaks", "searchlight_always_breaks"])
def test_searchlight_controls(games, patch, unplaced):
    """The searchlight roll in the model is what places the torso-hit phases
    (module docstring): without it, or with a searchlight that never / always
    breaks, the phases named go unplaced under Java's order."""
    with _patched(*patch):
        got = {n: [w for w, _ in _play(games, n).unplaced] for n in sorted(EXPECTED)}
    assert {n: v for n, v in got.items() if v} == unplaced
