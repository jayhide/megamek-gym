"""A prone mek that cannot move (pilot unconscious, or shut down with MP left)
against a live JVM: upstream MegaMek lets its GET_UP compile (``isInPlaceAction``
skips ``isMovementPossible``, MoveStep.java:3164-3170), and walk MP ignore a
shutdown, so the bridge's search finds the get-up. Its success probability is 0
(the automatic base piloting roll's description is "Pilot unconscious" /
"Reactor shut down", without the "getting up" that RLBotClient.java:1982 skips:
TargetRoll.getDesc returns a finalizer's own text) and the fall-tolerance filter
drops it: the RL list is the stay alone, as the sim's (``movement.enumerate_moves``).

Two states, one game each (seeded games until both occur, coverage.py): an RL
Trebuchet injected at heat 50 shuts down and falls in round 1, then is held
shut down at heat 16 (walk 2 / run 3: ``step_state``), or has its pilot knocked
out (``crew_unconscious``, heat 0) once it has started up again. Per decision: Java's
legal list is the sim's; Java's pre-filter list holds the get-up, dropped by the
PSR filter at probability 0; the sim's get-up target is the automatic base
(``Game.stand_up_target``). A seeded error (the sim offering the get-up) is
caught on the same decisions. Java playing such a get-up (the client's copy of
a unit whose pilot was just knocked out) is pinned on its dice in
``test_val_leg_loss.py::TestPilotingRolls::test_getting_up_target_and_replay``.

Usage:
    poetry run pytest -m validation --megamek-dir=../megamek -n0 tests/test_val_get_up_immobile.py -v
"""
from __future__ import annotations

from pathlib import Path

import pytest

from megamek_gym.sim.board import Board
from megamek_gym.sim.game import Game
from megamek_gym.sim.movement import _psr_success_prob, enumerate_moves
from megamek_gym.sim.unit import AUTOMATIC_FAIL, IMPOSSIBLE, UNIT_TEMPLATES
from tests.sim_validation.reconstruct import reconstruct_unit

pytestmark = pytest.mark.validation

TBT = "Trebuchet TBT-5S"
BOARD = "Map Set 6/16x17 Woodland"
# Port offsets inside the session's span no other trace uses
PORT_OFFSETS = {"shutdown": 191, "unconscious": 192}
SEEDS = range(1, 5)


def _rl(obs):
    return next((u for u in obs.get("units", []) if u["owner"] == 0), None)


def _immobile_prone(obs, kind):
    me = _rl(obs)
    if me is None or obs.get("active_entity_id") != me["id"] or not me["prone"]:
        return False
    if kind == "shutdown":
        return me.get("shutdown") and not me.get("crew_unconscious") and me["mp_run"] > 0
    return me.get("crew_unconscious") and not me.get("shutdown")


def _decisions(trace, kind):
    """(observation the RL unit decided on, unit) for every movement decision of
    a prone unit in *kind*'s state. The collector re-injects ``step_state``
    before each decision; the observation stored is the one after the move, so
    the decision's observation is the injected one the action function saw."""
    return [(o, _rl(o)) for o in trace.decided if _immobile_prone(o, kind)]


def _collect(megamek_dir, port, kind, seed):
    from tests.sim_validation.collector import collect_game_trace

    nbins = len(UNIT_TEMPLATES[TBT].ammo)
    if kind == "shutdown":
        step = {"entities": [{"owner": 0, "heat": 16}]}
    else:
        step = {"entities": [{"owner": 0, "heat": 0, "crew_unconscious": True}]}
    decided = []

    def act(raw, legal):
        decided.append(raw)
        return 0
    trace = collect_game_trace(
        megamek_dir=megamek_dir, port=port, max_rounds=4, rl_unit=TBT, opponent_unit=TBT,
        board=BOARD, rl_fixed_coords=(8, 8), opponent_fixed_coords=(1, 15),
        firing_strategy="none", rng_seed=seed, action_fn=act,
        initial_state={"entities": [{"owner": 0, "heat": 50, "ammo": [0] * nbins}]},
        step_state=step)
    trace.decided = decided
    return trace


@pytest.fixture(scope="module", params=sorted(PORT_OFFSETS))
def immobile_trace(request, megamek_dir, base_port):
    from tests.sim_validation.coverage import collect_until_covered

    kind = request.param
    trace = collect_until_covered(
        f"get_up_immobile_{kind}",
        lambda seed: _collect(megamek_dir, base_port + PORT_OFFSETS[kind], kind, seed), SEEDS,
        lambda tr: [] if _decisions(tr, kind) else [f"a prone {kind} decision"])
    board = Board.from_file(Path(megamek_dir) / "megamek" / "data" / "boards" / (BOARD + ".board"))
    return kind, trace, board


def _sim(obs, me, board):
    unit = reconstruct_unit(me, TBT)
    unit._mp_walk_override = None
    enemy_obs = next(u for u in obs["units"] if u["id"] != me["id"])
    enemy = reconstruct_unit(enemy_obs, TBT)
    game = Game(rl_unit_name=TBT, opponent_unit_names=TBT, board=board)
    game.reset(seed=0)
    return game, unit, enemy


def _key(m):
    return m["dest_x"], m["dest_y"], m["facing"], m["mp_used"]


def test_legal_list_and_get_up_as_java(immobile_trace):
    kind, trace, board = immobile_trace
    decisions = _decisions(trace, kind)
    assert decisions
    for obs, me in decisions:
        game, unit, enemy = _sim(obs, me, board)
        assert unit.prone and unit.immobile
        assert unit.walk_mp == me["mp_walk"] and unit.run_mp == me["mp_run"]
        sim = sorted(_key(m) for m in enumerate_moves(unit, game.board, enemy))
        java = sorted(_key(m) for m in obs["legal_moves"])
        assert sim == java == [(me["x"], me["y"], me["facing"], 0)], (obs["round"], sim, java)
        # Java's search found the get-up; the fall-tolerance filter dropped it
        get_ups = [m for m in obs["pre_filter_legal_moves"] if m["mp_used"] > 0]
        assert get_ups, obs["round"]
        for m in get_ups:
            assert (m["dest_x"], m["dest_y"], m["mp_used"]) == (me["x"], me["y"], 2), m
            assert (m["filter_status"], m["psr_probability"]) == ("psr", 0.0), m
        target = game.stand_up_target(unit)
        assert target == (IMPOSSIBLE if kind == "unconscious" else AUTOMATIC_FAIL)
        assert _psr_success_prob(target) == 0.0


def test_seeded_error_is_caught(immobile_trace):
    """The sim offering the get-up (the immobile state ignored by the list)
    disagrees with Java's list on every decision."""
    kind, trace, board = immobile_trace
    for obs, me in _decisions(trace, kind):
        game, unit, enemy = _sim(obs, me, board)
        unit.shutdown = unit.unconscious = False
        wrong = sorted(_key(m) for m in enumerate_moves(unit, game.board, enemy))
        assert wrong != sorted(_key(m) for m in obs["legal_moves"]), obs["round"]
