"""Java's continued movement turn after a failed get-up, on Java's dice (no JVM).

Java gives a unit that fell while getting up a further movement turn while the
MP used are below its run MP read before the fall's damage counts, and applies
that damage first (``entity.applyDamage()``, MovePathHandler.java:1084-1094):
the slots the fall hit are destroyed and a leg it took is gone for the
continued turn's MP, its legal moves and the next attempt's target. The sim
does the same inside ``Game._stand_up`` (``game_movement.continues_after_fall``
then ``Unit.apply_damage_marks``).

Fixture: tests/data/continued_turn_states.json.gz
(``tools/validation/continued_turn_states.py``; dual-bot games of megamek main,
two prone Trebuchets without leg / center-torso armor). Each unit's round-1
stand-up is replayed through ``Game._execute_move`` on Java's records in
``seq`` order (``breach_replay._java_dice``: hit locations, critical rolls with
the slots Java applied, the pilot's rolls) and compared with Java's: every
attempt's target number, the walk / run MP of every continued turn, whether
that turn offers another get-up, and the unit at the end of the round.

Seeded errors: the damage-timing review's mutation 2 (no
``apply_damage_marks`` before a continued turn) and no continued turn at all
must each fail on every fixture event (the actuator, gyro and leg cases).
"""

from __future__ import annotations

import gzip
import json
from functools import lru_cache
from pathlib import Path

import pytest

from megamek_gym.sim.movement import enumerate_moves
from megamek_gym.sim.princess import _hex_direction
from megamek_gym.sim.unit import Unit
from tests.sim_validation import breach_replay as R
from tests.sim_validation.corpus import board_for

FIXTURE = Path(__file__).parent / "data" / "continued_turn_states.json.gz"


@lru_cache(maxsize=1)
def _fixture() -> dict:
    with gzip.open(FIXTURE, "rt") as f:
        return json.load(f)


def _unit(o: dict, eid: int) -> dict | None:
    return next((u for u in o["units"] if u["id"] == eid), None)


def stand_ups(obs: list[dict]) -> list[dict]:
    """Every unit's round-1 stand-up in one game, as Java played it."""
    out = []
    end_i = next(i for i, o in enumerate(obs) if o["round"] == 2)
    for first, o in enumerate(obs):
        eid = o["active"]
        me = _unit(o, eid)
        if o["round"] != 1 or me is None or not me["prone"] or me["mp_used"]:
            continue
        span = range(first + 1, end_i + 1)
        recs = [r for j in span for r in R.unit_records(obs[j]["roll_log"], eid)]
        turns = [obs[j] for j in span if obs[j]["active"] == eid and obs[j]["round"] == 1]
        enemy = next(u for u in o["units"] if u["id"] != eid)
        out.append({"eid": eid, "start": me, "enemy": enemy, "recs": recs, "turns": turns,
                    "end": _unit(obs[end_i], eid), "first_moves": o["moves_here"]})
    return out


def replay(su: dict, board) -> tuple[list[str], dict]:
    """Errors of one stand-up replayed through the sim (empty: Java's)."""
    errors: list[str] = []
    where = f"unit {su['eid']}"
    start, end = su["start"], su["end"]
    unit = R.start_unit({"start": start})
    unit.clear_turn_state()
    game = R._move_game(board, f"{start['chassis']} {start['model']}".strip())
    game.rl_unit = unit
    want = _hex_direction(start["x"], start["y"], su["enemy"]["x"], su["enemy"]["y"])
    java_first = min((m for m in su["first_moves"] if not m["prone"] and m["facing"] == want),
                     key=lambda m: m["mp_used"])
    moves = enumerate_moves(unit, board, game.opp_unit)
    chosen = min((i for i, m in enumerate(moves)
                  if (m["dest_x"], m["dest_y"]) == (unit.x, unit.y) and m["mp_used"] > 0
                  and m["facing"] == java_first["facing"]), key=lambda i: moves[i]["mp_used"])
    stream = R._Stream(su["recs"], errors, where)
    dice = R._Dice(stream)
    dice.unit = unit
    game.rng = dice
    targets, marks = [], []
    o_target, o_marks = game.stand_up_target, unit.apply_damage_marks

    def target(u):
        t = o_target(u)
        targets.append(t)
        return t

    def apply_marks():
        o_marks()
        marks.append((unit.walk_mp, unit.run_mp))

    game.stand_up_target = target
    unit.apply_damage_marks = apply_marks
    try:
        with R._java_dice(stream, dice, {w["name"] for w in start["weapons"]}):
            game._execute_move(unit, moves, chosen, None)
    finally:
        del game.stand_up_target
    del unit.apply_damage_marks
    for kind, rec in stream.q:
        errors.append(f"{where}: Java record the sim did not produce: {kind} {rec}")
    java_attempts = [r for k, r in su["recs"] if k == "psrs" and r["trigger"] == "getting up"]
    jt = [r["target_number"] for r in java_attempts]
    if targets != jt:
        errors.append(f"{where}: get-up targets: sim {targets}, Java {jt}")
    turn_mp = [(_unit(t, su["eid"])["mp_walk"], _unit(t, su["eid"])["mp_run"]) for t in su["turns"]]
    if marks != turn_mp:
        errors.append(f"{where}: walk / run MP of the continued turns: sim {marks}, Java {turn_mp}")
    # each continued turn offers a get-up exactly when the sim tried again
    offered = [any(not m["prone"] for m in t["moves_here"]) for t in su["turns"]]
    tried = [k + 1 < len(targets) for k in range(len(su["turns"]))]
    if offered != tried:
        errors.append(f"{where}: another get-up offered: Java {offered}, sim tried {tried}")
    if bool(unit.prone) != bool(end["prone"]):
        errors.append(f"{where}: prone: sim {unit.prone}, Java {end['prone']}")
    # Java's next round's observation: after the movement phase's applyDamage
    errors += [f"{where}: end: {e}" for e in R.compare_end(unit, end, board)]
    return errors, {"targets": targets, "marks": marks, "falls": sum(not r["passed"] for r in java_attempts)}


def _all():
    board = board_for(_fixture()["meta"]["board"])
    out = []
    for seed, obs in sorted(_fixture()["games"].items(), key=lambda t: int(t[0])):
        for su in stand_ups(obs):
            out.append((seed, su, board))
    return out


def _events(su) -> set[str]:
    """What the stand-up's falls did that the continued turn must show."""
    ev = set()
    for k, r in su["recs"]:
        if k == "crits":
            for n in r["crits_applied"]:
                ev.add({"Upper Leg": "actuator", "Lower Leg": "actuator", "Foot": "actuator",
                        "Hip": "hip"}.get(n, "gyro" if n.endswith("Gyro") else n.lower()))
    if su["end"]["armor"] and any(a["location"] in ("RL", "LL") and a["internal"] < 0
                                  for a in su["end"]["armor"]):
        ev.add("leg destroyed")
    return ev


def test_fixture_covers_the_events():
    """The stored games hold a continued turn after each kind of fall damage:
    leg actuators, the gyro, a leg destroyed; Java's own record of it."""
    seen = set()
    for seed, su, _board in _all():
        if su["turns"]:
            seen |= _events(su)
    assert {"actuator", "gyro", "leg destroyed"} <= seen, seen
    by_seed = {(seed, su["eid"]): su for seed, su, _ in _all()}
    # seed 134: an actuator in a leg; the continued turn walks 4 / runs 6 and
    # the next attempt is at 5 + 1 (Java's base roll). (Seed 53 until
    # 2026-12-16 hit two, walk 3 / run 5 and 5 + 2; no seed of 1-400 on the new
    # Java does: seed-repins entry.)
    su = by_seed[("134", 2)]
    assert [(_unit(t, 2)["mp_walk"], _unit(t, 2)["mp_run"]) for t in su["turns"]] == [(4, 6)]
    assert [r["target_number"] for k, r in su["recs"] if k == "psrs"] == [5, 6]
    # seed 30 (79 until 2026-12-16): the right leg destroyed with 2 MP used: the
    # turn is given (2 < 8, the MP before the damage), at walk / run 1, with no
    # get-up left
    su = by_seed[("30", 2)]
    t = su["turns"][0]
    assert (_unit(t, 2)["mp_walk"], _unit(t, 2)["mp_run"], _unit(t, 2)["mp_used"]) == (1, 1, 2)
    assert not any(not m["prone"] for m in t["moves_here"])
    assert next(a["internal"] for a in _unit(t, 2)["armor"] if a["location"] == "RL") == -3


@pytest.mark.parametrize("case", range(8))
def test_replay_exact(case):
    cases = _all()
    assert len(cases) == 8          # two units per game, four games
    seed, su, board = cases[case]
    errors, _ = replay(su, board)
    assert not errors, f"seed {seed}:\n  " + "\n  ".join(errors)


def test_mutation_no_continued_turn(monkeypatch):
    """Seeded error: no continued turn after a fall (and so no marks). Every
    stand-up with a continued turn after fall damage must then differ."""
    from megamek_gym.sim import game_movement
    monkeypatch.setattr(game_movement, "continues_after_fall", lambda unit, mp: False)
    caught, cases = 0, 0
    for seed, su, board in _all():
        if not (su["turns"] and _events(su) & {"actuator", "gyro", "leg destroyed"}):
            continue
        cases += 1
        errors, _ = replay(su, board)
        caught += bool(errors)
    assert cases >= 4 and caught == cases


def test_mutation_no_marks_before_the_continued_turn(monkeypatch):
    """Seeded error, the review's mutation 2: the turn still given, its
    ``apply_damage_marks`` left out. The actuator / gyro / leg cases differ
    in the next attempt's target, the turn's MP or a get-up Java does not
    offer (removing the two calls from game_movement.py fails
    ``test_replay_exact`` on the same four stand-ups, checked 2026-12-09)."""
    monkeypatch.setattr(Unit, "apply_damage_marks", lambda self: None)
    caught, cases = 0, 0
    for seed, su, board in _all():
        if not (su["turns"] and _events(su) & {"actuator", "gyro", "leg destroyed"}):
            continue
        cases += 1
        errors, _ = replay(su, board)
        caught += bool(errors)
    assert cases >= 4 and caught == cases


@pytest.mark.validation
def test_live_java_games_are_the_fixture(megamek_dir, base_port):
    """The stored games are what megamek plays now (dual-bot games are a
    function of the dice seed): two of them collected live, compared record
    for record."""
    from tools.validation import continued_turn_states as T
    for i, seed in enumerate((134, 30)):
        live = T.slim(T.collect_one(str(megamek_dir), base_port + 20 * i, seed))
        assert live == _fixture()["games"][str(seed)], seed
