"""A unit with one or both legs destroyed stays in the game (no JVM).

Java behaviour from source and traces (docs/experiments/2026-11-25-leg-rule-removal.md);
the exact Java comparison is tests/test_val_leg_loss.py.
"""

import pytest

from megamek_gym.sim.firing import apply_damage
from megamek_gym.sim.game import Game
from megamek_gym.sim.melee import can_kick
from megamek_gym.sim.movement import enumerate_moves, landing_roll_needed
from megamek_gym.sim.replay_rng import ReplayRng
from megamek_gym.sim.unit import AUTOMATIC_FAIL, Location

HBK, JR7D = "Hunchback HBK-4G", "Jenner JR7-D"

# A reset seed whose round-1 initiative the RL side loses (it moves first): the
# opponent is still on its deployment hex (as in test_get_up_roll.py).
RL_FIRST_SEED = 2


def _game(unit=HBK):
    game = Game(rl_unit_name=unit, opponent_unit_names=unit,
                rl_start=(8, 8), opp_starts=(8, 11))
    game.reset(seed=RL_FIRST_SEED)
    return game


def _lose(unit, *legs):
    """Legs lost in an earlier phase (as Java's applyDamage leaves them)."""
    for leg in legs:
        unit.loc_destroyed[leg] = True
        unit.armor[leg] = [0, 0, 0]
    unit.apply_damage_marks()


class TestMovementPoints:
    def test_one_leg_walk_one_run_one(self):
        """MekWithArms.getRunMP: run = walk once a leg is bad (Java trace:
        walk 1 / run 1 for a Hunchback and a Jenner on one leg)."""
        unit = _game().rl_unit
        _lose(unit, Location.RL)
        assert (unit.walk_mp, unit.run_mp) == (1, 1)

    def test_no_legs_no_mp(self):
        unit = _game().rl_unit
        _lose(unit, Location.RL, Location.LL)
        assert (unit.walk_mp, unit.run_mp) == (0, 0)

    def test_jump_jets_still_count(self):
        """Mek.getJumpMP counts working jets; a leg does not matter (Java
        trace: a Jenner on one leg reports jump 5)."""
        unit = _game(JR7D).rl_unit
        _lose(unit, Location.LL)
        assert unit.jump_mp == 5 and landing_roll_needed(unit)


class TestPilotingTarget:
    def test_destroyed_leg_is_plus_five_in_place_of_its_actuators(self):
        """BipedMek.addEntityBonuses: +5 for a destroyed leg; its actuator hits
        add nothing; the other leg's actuators still count."""
        game = _game()
        unit = game.rl_unit
        unit.leg_actuator_hits = [2, 1]
        unit.hip_hits = [True, False]
        _lose(unit, Location.RL)
        assert game.piloting_target(unit) == 5 + 5 + 1
        assert game.piloting_target(unit, 2) == 5 + 5 + 1 + 2

    def test_both_legs_is_an_automatic_failure(self):
        """A movement check still rolls its 2d6 (doSkillCheckWhileMoving,
        TWGameManager.java:8839-8877; ``Game._roll_psr``)."""
        game = _game()
        unit = game.rl_unit
        _lose(unit, Location.RL, Location.LL)
        assert game.piloting_target(unit) == AUTOMATIC_FAIL
        game.rng = ReplayRng([6, 6])
        assert game._roll_psr(unit, 1) == (False, AUTOMATIC_FAIL, 12)
        assert game.rng.remaining == 0

    def test_leg_lost_this_phase_does_not_count_yet(self):
        """A leg destroyed in this phase is "doomed" in Java, not bad: the
        phase's piloting rolls run before applyDamage."""
        game = _game()
        unit = game.rl_unit
        unit.armor[Location.RL] = [0, 0, 1]
        game.rng = ReplayRng([3, 4] * 4)
        apply_damage(unit, Location.RL, 1, rng=game.rng)
        assert unit.loc_destroyed[Location.RL]
        assert game.piloting_target(unit) == 5
        game.rng = ReplayRng([2, 3])
        assert game._roll_psr(unit, 0) == (True, 5, 5)
        unit.apply_damage_marks()
        assert game.piloting_target(unit) == 10

    def test_damage_roll_on_one_leg(self):
        """_roll_psr carries the destroyed-leg +5 (a 20-damage roll, +1)."""
        game = _game()
        unit = game.rl_unit
        _lose(unit, Location.LL)
        game.rng = ReplayRng([5, 5])
        assert game._roll_psr(unit, 1) == (False, 11, 10)


class TestLegalMoves:
    def test_prone_on_one_leg_stays_or_stands_in_place(self):
        """Java trace: stay prone, or stand in the hex for 1 MP at any facing."""
        game = _game()
        unit = game.rl_unit
        unit.prone = True
        _lose(unit, Location.RL)
        moves = enumerate_moves(unit, game.board, game.opp_unit)
        got = {(m["dest_x"], m["dest_y"], m["facing"], m["mp_used"]) for m in moves}
        assert got == {(unit.x, unit.y, unit.facing, 0)} | {
            (unit.x, unit.y, f, 1) for f in range(6)}

    def test_no_legs_stays(self):
        game = _game()
        unit = game.rl_unit
        unit.prone = True
        _lose(unit, Location.RL, Location.LL)
        moves = enumerate_moves(unit, game.board, game.opp_unit)
        assert [(m["dest_x"], m["dest_y"], m["facing"], m["mp_used"]) for m in moves] == [
            (unit.x, unit.y, unit.facing, 0)]

    def test_legged_jenner_is_offered_no_jump(self):
        """Every landing is a roll at 10 (< the 0.3 fall tolerance)."""
        game = _game(JR7D)
        unit = game.rl_unit
        _lose(unit, Location.LL)
        moves = enumerate_moves(unit, game.board, game.opp_unit)
        assert moves and not any(m.get("is_jump") for m in moves)
        assert max(m["mp_used"] for m in moves) == 1


class TestStandingUp:
    def test_one_attempt_a_round_for_one_mp(self):
        game = _game()
        unit = game.rl_unit
        unit.prone = True
        _lose(unit, Location.RL)
        moves = enumerate_moves(unit, game.board, game.opp_unit)
        stand = next(i for i, m in enumerate(moves) if m["mp_used"] == 1)
        game.rng = ReplayRng([4, 5, 1, 3, 4, 6, 6])   # 9 < 10: fall (direction 1, CT), pilot ok
        info = game._execute_move(unit, moves, stand, (8, 11))
        assert info["psr_target"] == 10 and info["psr_roll"] == 9
        assert unit.prone and unit.standup_attempts == 1 and unit.mp_used == 1

    def test_pass_leaves_it_standing(self):
        game = _game()
        unit = game.rl_unit
        unit.prone = True
        _lose(unit, Location.RL)
        moves = enumerate_moves(unit, game.board, game.opp_unit)
        stand = next(i for i, m in enumerate(moves) if m["mp_used"] == 1 and m["facing"] == 2)
        game.rng = ReplayRng([5, 5])
        game._execute_move(unit, moves, stand, (8, 11))
        # a get-up with 1 run MP is a run (MoveStep.java:2297-2303; Java's
        # firing report in tests/test_val_leg_loss.py: MOVE_RUN)
        assert not unit.prone and unit.facing == 2 and unit.movement_type == "run"


class TestStaysInTheGame:
    def test_prone_with_a_leg_gone_does_not_end_the_game(self):
        game = _game()
        unit = game.rl_unit
        unit.prone = True
        _lose(unit, Location.RL)
        assert not game._check_game_end()
        game.opp_unit.prone = True
        _lose(game.opp_unit, Location.RL, Location.LL)
        assert not game._check_game_end() and not game.opp_unit.destroyed

    def test_the_game_plays_on(self):
        """A full game with the RL unit legless from the start: it lies there and
        the game runs until a unit is destroyed or the round cap."""
        game = _game()
        unit = game.rl_unit
        unit.prone = True
        _lose(unit, Location.RL, Location.LL)
        rounds = 0
        while not (game.terminated or game.truncated):
            game.step(0)                  # the only legal move: stay
            rounds += 1
            if not (game.terminated or game.truncated):
                assert unit.prone and (unit.x, unit.y) == (8, 8) and not unit.destroyed
        assert rounds >= 2
        assert game.truncated or unit.destroyed or game.opp_unit.destroyed


class TestKicks:
    def test_one_legged_unit_cannot_kick(self):
        """KickAttackAction.toHit, KickAttackAction.java:212: "Leg missing"."""
        game = _game()
        unit, opp = game.rl_unit, game.opp_unit
        unit.x, unit.y, unit.facing = 8, 10, 3
        _lose(unit, Location.LL)
        assert not can_kick(unit, opp, game.board)


@pytest.mark.parametrize("unit_name", [HBK, JR7D])
def test_legs_destroyed_by_damage_queue_falls_not_destruction(unit_name):
    game = _game(unit_name)
    unit = game.rl_unit
    for leg in (Location.RL, Location.LL):
        unit.armor[leg] = [0, 0, 1]
    game.rng = ReplayRng([3, 4] * 8)
    apply_damage(unit, Location.RL, 1, rng=game.rng)
    apply_damage(unit, Location.LL, 1, rng=game.rng)
    assert not unit.destroyed
    assert unit.pending_psrs.count(("leg destroyed", None)) == 2
