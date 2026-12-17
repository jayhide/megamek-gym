"""A prone mek that cannot move (pilot unconscious, or shut down with MP left)
against a live JVM. Upstream MegaMek lets its GET_UP compile (``isInPlaceAction``
skips ``isMovementPossible``, MoveStep.java:3164-3170), and walk MP ignore a
shutdown, so the bridge's search finds the get-up whenever the RL client's copy
of the unit is immobile.

Three states, one game each (seeded games until each occurs, coverage.py): an RL
Trebuchet injected at heat 50 shuts down and falls in round 1, then

* ``shutdown``: is held shut down at heat 16 (walk 2 / run 3: ``step_state``);
* ``unconscious``: has its pilot knocked out (``crew_unconscious``, heat 0) once
  it has started up again, the injection reaching the client's copy too;
* ``autowake``: the same, with 5 pilot hits so the server's wake-up roll
  (11+) mostly fails, read on the observation Java sent *before* each
  re-injection: the pilot is out on the server since the last decision. Played
  twice, with the bridge's ``autoWakePilot`` (RLBotClient.java:715) off (the
  default since 2026-12-17, T-361) and on (kept for a possible mode in which
  AI-run mechs play without pilot mechanics, docs/java-bridge.md); on, it has
  cleared the client copy's flag before the enumeration.

What is pinned live, per decision:

* ``shutdown`` / ``unconscious``: Java's legal list is the sim's, the stay
  alone (``movement.enumerate_moves``). The bridge's pre-filter list holds the
  get-up at success probability 0 (the automatic base's description is "Pilot
  unconscious" / "Reactor shut down", without the "getting up" that
  RLBotClient.java:1982 skips: TargetRoll.getDesc returns a finalizer's own
  text), dropped by the fall-tolerance filter. The shut-down case passed before
  the port as well (unchanged behaviour). ``Game.stand_up_target`` is checked
  against the rule's constants (IMPOSSIBLE / AUTOMATIC_FAIL), not a Java value:
  the bridge reports no target for a get-up it does not play. The IMPOSSIBLE
  target of an unconscious pilot's get-up is pinned against Java's own roll
  record (``rec["target_number"]``) in
  ``test_val_leg_loss.py::TestPilotingRolls::test_getting_up_target_and_replay``,
  on the get-ups Java plays there.
* ``autowake``, option off: Java's list is the sim's, the stay alone.
* ``autowake``, option on (the known difference of that mode): Java's list is
  the sim's list for the unit with a *conscious* pilot (the get-up and every
  path after it), while the sim's list is the stay. A get-up Java is offered
  there is played (MovePathHandler.java:2502 stops at the first illegal step,
  after the GET_UP) at IMPOSSIBLE: +1 heat, a 2d6, a fall, the pilot's
  automatic hit. Both lists are asserted exactly, so the test fails the day
  either side changes. The sim has no such mode (user decision 2026-12-16:
  follow Java, the option off by default and kept).

A seeded error (the sim offering the get-up) is caught on the first two states'
decisions.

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
PORT_OFFSETS = {"shutdown": 191, "unconscious": 192, "autowake": 199, "autowake_off": 186}
SEEDS = range(1, 5)
# autowake: the server's wake-up roll at 11+ or the start-up can still end the state early
AUTOWAKE_SEEDS = range(1, 13)


def _rl(obs):
    return next((u for u in obs.get("units", []) if u["owner"] == 0), None)


def _immobile_prone(obs, kind):
    me = _rl(obs)
    if me is None or obs.get("active_entity_id") != me["id"] or not me["prone"]:
        return False
    if kind == "shutdown":
        return me.get("shutdown") and not me.get("crew_unconscious") and me["mp_run"] > 0
    return me.get("crew_unconscious") and not me.get("shutdown") and me["mp_used"] == 0


def _decisions(trace, kind):
    """(observation the RL unit decided on, unit) for every movement decision of
    a prone unit in *kind*'s state. The collector re-injects ``step_state``
    before each decision; the observation stored is the one after the move, so
    the decision's observation is the injected one the action function saw.
    ``autowake`` reads the stored ones instead: each is Java's observation of
    the next decision as sent before the re-injection, enumerated on the
    auto-woken client copy."""
    if kind.startswith("autowake"):
        return [(s.raw_obs, _rl(s.raw_obs)) for s in trace.steps[1:]
                if _immobile_prone(s.raw_obs, kind)]
    return [(o, _rl(o)) for o in trace.decided if _immobile_prone(o, kind)]


def _collect(megamek_dir, port, kind, seed):
    """*kind* ``autowake`` plays with the bridge's ``autoWakePilot`` on,
    ``autowake_off`` the same game with it off (the default)."""
    from tests.sim_validation.collector import collect_game_trace

    nbins = len(UNIT_TEMPLATES[TBT].ammo)
    if kind == "shutdown":
        step = {"entities": [{"owner": 0, "heat": 16}]}
    elif kind == "unconscious":
        step = {"entities": [{"owner": 0, "heat": 0, "crew_unconscious": True}]}
        # the injection sets the client copy's flag as well: auto-wake plays no part
    else:
        step = {"entities": [{"owner": 0, "heat": 0, "crew_unconscious": True, "crew_hits": 5}]}
    decided = []

    def act(raw, legal):
        decided.append(raw)
        return 0
    trace = collect_game_trace(
        megamek_dir=megamek_dir, port=port, max_rounds=6 if kind.startswith("autowake") else 4,
        rl_unit=TBT, opponent_unit=TBT,
        board=BOARD, rl_fixed_coords=(8, 8), opponent_fixed_coords=(1, 15),
        firing_strategy="none", rng_seed=seed, action_fn=act,
        initial_state={"entities": [{"owner": 0, "heat": 50, "ammo": [0] * nbins}]},
        step_state=step, auto_wake_pilot=kind == "autowake")
    trace.decided = decided
    return trace


@pytest.fixture(scope="module", params=["shutdown", "unconscious"])
def immobile_trace(request, megamek_dir, base_port):
    return _covered(request.param, megamek_dir, base_port)


@pytest.fixture(scope="module", params=["autowake_off", "autowake"])
def autowake_trace(request, megamek_dir, base_port):
    return _covered(request.param, megamek_dir, base_port)


def _covered(kind, megamek_dir, base_port):
    from tests.sim_validation.coverage import collect_until_covered

    trace = collect_until_covered(
        f"get_up_immobile_{kind}",
        lambda seed: _collect(megamek_dir, base_port + PORT_OFFSETS[kind], kind, seed),
        AUTOWAKE_SEEDS if kind.startswith("autowake") else SEEDS,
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


def test_autowake_get_up(autowake_trace):
    """A prone RL unit whose pilot is out on the server. ``autoWakePilot`` off
    (the default, T-361): Java's list is the sim's, the stay alone. On (the
    mode kept for AI-run mechs without pilot mechanics): the known difference,
    Java offers the moves of a conscious pilot (the get-up first) and plays a
    chosen get-up at IMPOSSIBLE, while the sim offers the stay alone. Both
    lists exact in both settings."""
    kind, trace, board = autowake_trace
    decisions = _decisions(trace, kind)
    assert decisions
    for obs, me in decisions:
        game, unit, enemy = _sim(obs, me, board)
        assert unit.prone and unit.unconscious and not unit.shutdown
        java = sorted(_key(m) for m in obs["legal_moves"])
        sim = sorted(_key(m) for m in enumerate_moves(unit, game.board, enemy))
        assert sim == [(me["x"], me["y"], me["facing"], 0)], (obs["round"], sim)
        if kind == "autowake_off":
            assert java == sim, (obs["round"], java)
            continue
        # Java's list: the sim's for the unit the client copy holds (the pilot awake)
        unit.unconscious = False
        awake = sorted(_key(m) for m in enumerate_moves(unit, game.board, enemy))
        unit.unconscious = True
        assert java == awake, (obs["round"], sorted(set(java) - set(awake)),
                               sorted(set(awake) - set(java)))
        # every move but the stay starts with the GET_UP (the unit is prone)
        assert any(m["mp_used"] > 0 for m in obs["legal_moves"]), obs["round"]
        assert game.stand_up_target(unit) == IMPOSSIBLE
