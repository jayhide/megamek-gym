"""The stand-up after a mid-move fall, on Java's dice (no JVM).

A unit that falls entering water gets a further movement turn while the MP it
used are below its run MP (MovePathHandler.java:1084-1094); the sim plays that
turn itself (``Game._resolve_movement_psrs``: the recovery), as both bots of
the stored games do: a GET_UP step, ``checkGetUp``'s roll in place
(:2062-2076), and on a failure a fall in place (``doSkillCheckInPlace`` ->
``doEntityFall``, TWGameManager.java:8719-8763) -- new facing, damage, the
pilot's roll -- after which the damage is applied before a further turn.

Java side: the stored hull-breach games (``tests/data/breach_episodes.json.gz``,
``tests/sim_validation/breach_replay.py``). Every pair of one unit's episodes
in which the first is a standing unit's move with a failed water-entry roll
and the second, its continued turn, starts with the "getting up" roll is a
chain: 17 in the fixture, 8 of them a failed get-up. Each chain's move is
handed to ``Game._execute_move`` with the chain's records in ``seq`` order as
the dice (``breach_replay._java_dice``: hit locations, breach rolls, critical
rolls with Java's slots, the pilot's rolls). Checked: the sim's get-up target
and roll are Java's record; for a failed get-up every record of the
continued turn is used and nothing else, and the unit is Java's after it
(``breach_replay.compare_end``: armor, structure, exposure, slots, prone, pilot
hits; plus hex and facing). The sim's further attempt is Java's next turn
(the next log), so the replay stops at one attempt; whether the sim makes
it is compared with whether Java's further turn offered a get-up (the
fixture's ``next_turn``: past the walk MP the get-ups are filtered
``run-prohibited(water-start)``, MoveStep.java:1023-1041).

For a passed get-up Java's bot then walks a path of its own; the sim walks
toward its original destination: only the roll is compared (the sim's walk
held in place).
"""
from __future__ import annotations

import gzip
import json
from collections import Counter, defaultdict
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

import pytest

from megamek_gym.sim import game_movement
from megamek_gym.sim.unit import AUTOMATIC_FAIL, Location
from tests.sim_validation import breach_replay as BR
from tests.sim_validation import corpus as C

FIXTURE = Path(__file__).parent / "data" / "breach_episodes.json.gz"

pytestmark = pytest.mark.skipif(
    not FIXTURE.exists()
    or not (C.REPO.parent / "megamek").exists() and not (C.REPO / "megamek").exists(),
    reason="fixture or the megamek board files are missing")


def _psrs(ep: dict) -> list[dict]:
    return [r for k, r in ep["recs"] if k == "psrs"]


@lru_cache(maxsize=1)
def chains() -> tuple:
    """(move episode, continued-turn episode) pairs: a standing unit's move
    with a failed water-entry roll, then its own continued turn starting with
    the "getting up" roll."""
    with gzip.open(FIXTURE, "rt") as f:
        eps = json.load(f)["episodes"]
    by = defaultdict(list)
    for e in eps:
        by[(e["g"], e["eid"])].append(e)
    out = []
    for seq in by.values():
        seq.sort(key=lambda e: e["i"])
        for a, b in zip(seq, seq[1:]):
            if "move" not in a or a["start"].get("prone"):
                continue
            if not any(BR._DEPTH.fullmatch(r["trigger"]) and not r["passed"] for r in _psrs(a)):
                continue
            pb = _psrs(b)
            if (b["i"] == a["i"] + 1 and b["start"].get("prone") and b["start"].get("mp_used")
                    and pb and pb[0]["trigger"] == "getting up"):
                out.append((a, b))
    return tuple(out)


def _getup_records(b: dict) -> list:
    """The continued turn's records of the get-up: all of them after a
    failure (the fall's), up to the roll itself after a pass."""
    if _psrs(b)[0]["passed"]:
        n = next(i for i, (k, r) in enumerate(b["recs"]) if k == "psrs")
        return b["recs"][:n + 1]
    return b["recs"]


@contextmanager
def _one_attempt(game, targets: list, retry: list, at_turn: dict, java_mp: int, dice,
                 errors: list, residual: list, where: str):
    """The sim's recovery, to its first get-up: the stand-up target is
    recorded, a further attempt (Java's next turn) refused -- the sim's
    decision whether to make one (``water_recovery_get_up``) recorded in
    *retry*, with the MP the sim counts and with Java's MP after the get-up
    (*java_mp*) -- and the walk after a successful stand-up held in place.

    The unit's facing at the get-up is checked against Java's at the start of
    the continued turn (*at_turn*). After a fall on a step of a walk the sim
    falls from the facing the move began with, Java from the step's (a known
    difference of the sim's mid-path fall, docs/TODO.md T-042; the replay
    then takes the fall's die from Java's table side, ``_Dice.facing_lost``):
    the facing is then set to Java's and the case counted in *residual*."""
    o_retry = game_movement.water_recovery_get_up
    o_target = type(game).stand_up_target

    def target(self, unit):
        if not targets and unit.facing != at_turn["facing"]:
            if dice.facing_lost:
                residual.append("facing at the get-up after a fall on a step (T-042)")
                unit.facing = at_turn["facing"]
            else:
                errors.append(f"{where}: facing at the get-up: sim {unit.facing}, "
                              f"Java {at_turn['facing']}")
        t = o_target(self, unit)
        targets.append(t)
        return t

    def walk_in_place(unit, dx, dy, mp, facing, enemy_xy):
        return unit.x, unit.y, facing, 0, 0

    def no_retry(unit, mp_used, stand_cost=2):
        retry.append((mp_used, o_retry(unit, mp_used, stand_cost),
                      o_retry(unit, java_mp, stand_cost)))
        return False

    game_movement.water_recovery_get_up = no_retry
    game.stand_up_target = target.__get__(game)
    game._greedy_walk_toward = walk_in_place
    try:
        yield
    finally:
        game_movement.water_recovery_get_up = o_retry
        del game.stand_up_target
        del game._greedy_walk_toward


def replay_chain(a: dict, b: dict, residual: list | None = None) -> list[str]:
    """Errors of one chain replayed through the sim (empty: Java's); the
    known differences set aside go to *residual*.

    After a failed get-up the sim's decision to try again is compared with
    Java's further turn (``b["next_turn"]``, ``breach_replay.further_turn``):
    the sim goes on when Java gave that turn and its legal list offered a
    get-up (one past the walk MP is filtered ``run-prohibited(water-start)``,
    MoveStep.java:1023-1041)."""
    residual = residual if residual is not None else []
    board = C.board_for(a["board"])
    where = f"{a['g']} obs {a['i']}-{b['i']} unit {a['eid']}"
    errors: list[str] = []
    start = a["start"]
    unit = BR.start_unit(a)
    unit.clear_turn_state()
    game = BR._move_game(board, f"{start['chassis']} {start['model']}".strip())
    game.rl_unit = unit
    recs = a["recs"] + _getup_records(b)
    stream = BR._Stream(recs, errors, where)
    dice = BR._Dice(stream)
    dice.unit, dice.walk = unit, bool(a["move"].get("first_step"))
    game.rng = dice
    names = {w["name"] for w in start["weapons"]}
    lost_before = list(unit.loc_destroyed)
    dhs = unit.template.dhs_slots
    sinks_before = {loc: unit.heat_sink_slots_remaining.get(loc, 0) // dhs
                    + unit.breached_sinks.get(loc, 0) for loc in Location}
    move = dict(a["move"], path=tuple(map(tuple, a["move"]["path"])))
    targets: list[int] = []
    retry: list[tuple] = []
    with BR._java_dice(stream, dice, names), \
            _one_attempt(game, targets, retry, b["start"], b["end"]["mp_used"], dice, errors,
                         residual, where):
        info = game._execute_move(unit, [move], 0, None)
    for kind, rec in stream.q:
        errors.append(f"{where}: Java record the sim did not produce: {kind} {rec}")
    if dice.q:
        errors.append(f"{where}: {len(dice.q)} of Java's dice not used")
    getup = _psrs(b)[0]
    sim_rolls = [r for r in dice.psrs if r["trigger"] == "getting up"]
    if len(targets) != 1 or sim_rolls != [getup]:
        errors.append(f"{where}: get-up attempts: sim {len(targets)} with Java's records "
                      f"{sim_rolls}, Java one: {getup}")
    elif targets[0] < AUTOMATIC_FAIL and targets[0] != getup["target_number"]:
        errors.append(f"{where}: get-up target: sim {targets[0]}, Java {getup['target_number']}")
    if getup["passed"]:
        if not (info or {}).get("stood_up"):
            errors.append(f"{where}: Java stood up, the sim did not")
        return errors
    # the sim's decision on Java's MP must be Java's; on its own MP too
    # unless those differ (the MP of a fall on a step of a walk leave out the
    # turns before the step: a known difference, docs/TODO.md T-047)
    nxt = b.get("next_turn")
    java_go_on = nxt is not None and nxt["get_up_offered"]
    if len(retry) != 1 or retry[0][2] != java_go_on:
        errors.append(f"{where}: a further get-up after the failed one: sim (MP, on its MP, "
                      f"on Java's MP) {retry}, Java's further turn {nxt}")
    elif retry[0][1] != java_go_on:
        if retry[0][0] != b["end"]["mp_used"] and dice.walk:
            residual.append("further get-up on the MP of a fall on a step (T-047)")
        else:
            errors.append(f"{where}: a further get-up after the failed one on the sim's MP "
                          f"{retry[0][0]}: {retry[0][1]}, Java's further turn {nxt}")
    falls = (info or {}).get("standup_falls", [])
    if [(f["psr_target"], f["psr_roll"]) for f in falls] != [(getup["target_number"], getup["roll"])]:
        errors.append(f"{where}: the get-up's falls in the sim's move record: "
                      f"{[(f['psr_target'], f['psr_roll']) for f in falls]}, Java one: "
                      f"{getup['target_number'], getup['roll']}")
    end = b["end"]
    # the GET_UP's MP are used (Java ``mpUsed = step.getMpUsed()``,
    # MovePathHandler.java:2083): what the get-up adds to the MP of the
    # water fall (the fall's own MP on a step of a walk are a known
    # difference, docs/TODO.md T-047)
    if unit.mp_used - info["mp_at_fall"] != end["mp_used"] - a["end"]["mp_used"]:
        errors.append(f"{where}: MP of the get-up: sim {unit.mp_used - info['mp_at_fall']}, "
                      f"Java {end['mp_used'] - a['end']['mp_used']}")
    if (unit.x, unit.y) != (end["x"], end["y"]):
        errors.append(f"{where}: hex: sim {(unit.x, unit.y)}, Java {(end['x'], end['y'])}")
    if not end.get("destroyed") and unit.facing != end["facing"]:
        errors.append(f"{where}: facing: sim {unit.facing}, Java {end['facing']}")
    ep = {"recs": recs, "end": end, "applied": b.get("applied", True)}
    errors += [f"{where}: {e}" for e in BR._end_errors(ep, unit, board, lost_before, sinks_before,
                                                        sim_applies=True)]
    return errors


class TestAgainstJava:
    def test_chains_in_the_fixture(self):
        got = [_psrs(b)[0]["passed"] for _a, b in chains()]
        assert (len(got), got.count(False)) == (17, 8)

    def test_every_chain_is_javas(self):
        residual: list[str] = []
        errors = [e for a, b in chains() for e in replay_chain(a, b, residual)]
        assert not errors, f"{len(errors)} difference(s):\n  " + "\n  ".join(errors[:20])
        assert Counter(residual) == {"facing at the get-up after a fall on a step (T-042)": 11,
                                     "further get-up on the MP of a fall on a step (T-047)": 2}

    def test_further_get_up_is_javas_turn(self):
        """The 8 failed get-ups: Java's further turn offered another get-up
        in 4 (within the walk MP), filtered all of them as
        ``run-prohibited(water-start)`` in 4 (MoveStep.java:1023-1041); the
        sim's ``water_recovery_get_up`` on Java's MP decides the same
        (``replay_chain`` compares each)."""
        failed = [b for _a, b in chains() if not _psrs(b)[0]["passed"]]
        assert [(b["next_turn"]["get_up_offered"], b["next_turn"]["water_start"] > 0)
                for b in failed].count((False, True)) == 4
        assert sum(b["next_turn"]["get_up_offered"] for b in failed) == 4

    def test_control_further_get_up_on_run_mp(self, monkeypatch):
        """Seeded error: a retry within the run MP (the prone-start rule)
        fails the 4 chains Java's water start stopped."""
        monkeypatch.setattr(game_movement, "water_recovery_get_up",
                            lambda unit, mp, stand_cost=2: unit.run_mp - mp >= stand_cost)
        bad = [b for a, b in chains() if any("further get-up" in e for e in replay_chain(a, b))]
        assert len(bad) == 4 and not any(b["next_turn"]["get_up_offered"] for b in bad)

    def test_control_failed_get_up_without_a_fall(self, monkeypatch):
        """Seeded error: the sim's rule until 2026-12-15 (a failed get-up
        leaves the unit down, no fall) fails on every failed get-up."""
        from megamek_gym.sim.game_psr import PsrMixin
        real = PsrMixin._apply_fall

        def no_getup_fall(self, unit, x, y, *a, **kw):
            if (x, y) == (unit.x, unit.y) and unit.prone and unit.standup_attempts:
                return {}
            return real(self, unit, x, y, *a, **kw)
        monkeypatch.setattr(PsrMixin, "_apply_fall", no_getup_fall)
        bad = [b for a, b in chains() if replay_chain(a, b)]
        assert len(bad) == 8 and not any(_psrs(b)[0]["passed"] for b in bad)
