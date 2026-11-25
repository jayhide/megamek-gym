"""The "getting up" piloting roll and Java's fall rules (no JVM).

Java behavior from traces and source (docs/experiments/2026-11-25-get-up-roll.md);
the exact Java comparison is tests/test_val_get_up.py.
"""

import pytest

from megamek_gym.sim.game import Game
from megamek_gym.sim.movement import enumerate_moves
from megamek_gym.sim.replay_rng import ReplayRng
from megamek_gym.sim.unit import Location

TBT = "Trebuchet TBT-5S"


def _game(unit=TBT):
    game = Game(rl_unit_name=unit, opponent_unit_names=unit,
                rl_start=(14, 1), opp_starts=(1, 15))
    game.reset()
    game.rl_unit.prone = True
    return game


def _total(unit):
    return sum(sum(unit.armor[loc]) for loc in Location)


def _moves(game):
    moves = enumerate_moves(game.rl_unit, game.board, game.opp_unit)
    stay = next(i for i, m in enumerate(moves) if m["mp_used"] == 0)
    stand = next(i for i, m in enumerate(moves)
                 if m["mp_used"] == 2 and m["facing"] == game.rl_unit.facing)
    far = max(range(len(moves)), key=lambda i: moves[i]["mp_used"])
    return moves, stay, stand, far


class TestGetUpRoll:
    def test_staying_prone_rolls_nothing(self):
        game = _game()
        moves, stay, _, _ = _moves(game)
        game.rng = ReplayRng([])
        game._execute_move(game.rl_unit, moves, stay, (1, 15))
        assert game.rl_unit.prone and game.rl_unit.standup_attempts == 0

    def test_pass_on_the_first_attempt_runs_the_chosen_move(self):
        game = _game()
        unit = game.rl_unit
        moves, _, _, far = _moves(game)
        game.rng = ReplayRng([2, 3])                      # 5 vs TN 5: up
        info = game._execute_move(unit, moves, far, (1, 15))
        assert not unit.prone and unit.standup_attempts == 1
        assert (unit.x, unit.y, unit.facing) == (
            moves[far]["dest_x"], moves[far]["dest_y"], moves[far]["facing"])
        assert unit.mp_used == moves[far]["mp_used"] and not info.get("fell")

    def test_fail_then_pass_stands_in_place(self):
        """Java trace getup1: fall (direction 4: left table), 5 damage, second
        attempt of the same round passes; 4 MP used, two attempts."""
        game = _game()
        unit = game.rl_unit
        facing = unit.facing
        before = _total(unit)
        moves, _, stand, _ = _moves(game)
        # fail 4 < 5; fall direction 4; location 2d6 = 9 on the left table; pass 5
        game.rng = ReplayRng([1, 3, 4, 4, 5, 2, 3])
        info = game._execute_move(unit, moves, stand, (1, 15))
        assert info["fell"] and info["stood_up"] and not unit.prone
        assert info["fall_side"] == "left" and info["fall_damage"] == 5
        assert before - _total(unit) == 5
        assert unit.standup_attempts == 2 and unit.mp_used == 4
        assert unit.movement_type == "walk" and unit.moved_hexes == 0
        assert (unit.x, unit.y) == (14, 1)
        assert unit.facing == moves[stand]["facing"] == facing

    def test_three_attempts_make_it_a_run(self):
        """Java trace getup3: two falls, up on the third attempt at 6 MP (> walk 5)."""
        game = _game()
        unit = game.rl_unit
        moves, _, stand, _ = _moves(game)
        game.rng = ReplayRng([1, 3, 1, 2, 3, 1, 2, 2, 3, 4, 4, 5])
        info = game._execute_move(unit, moves, stand, (1, 15))
        assert info["stood_up"] and len(info["standup_falls"]) == 2
        assert unit.standup_attempts == 3 and unit.mp_used == 6
        assert unit.movement_type == "run"

    def test_out_of_mp_stays_down(self):
        """Run MP 8: four attempts (0, 2, 4, 6 MP used), then the turn is over."""
        game = _game()
        unit = game.rl_unit
        moves, _, stand, _ = _moves(game)
        fail = [1, 1, 0, 3, 4]                             # roll 2, forward fall, CT
        game.rng = ReplayRng(fail * 4)
        info = game._execute_move(unit, moves, stand, (1, 15))
        assert unit.prone and not info["stood_up"]
        assert unit.standup_attempts == 4 and unit.mp_used == 8
        assert unit.movement_type == "run" and len(info["standup_falls"]) == 4

    def test_target_number_counts_damage(self):
        game = _game()
        unit = game.rl_unit
        assert game.piloting_target(unit) == 5
        unit.gyro_hits = 1
        unit.hip_hits[0] = True
        unit.leg_actuator_hits[1] = 2
        assert game.piloting_target(unit) == 5 + 3 + 2 + 2
        assert game.piloting_target(_game("Preta C-PRT-O Invictus").rl_unit) == 6

    def test_heat_counts_every_attempt(self):
        from megamek_gym.sim.heat import apply_heat
        game = _game()
        unit = game.rl_unit
        moves, _, stand, _ = _moves(game)
        game.rng = ReplayRng([1, 3, 0, 3, 4, 2, 3])        # fail, pass
        game._execute_move(unit, moves, stand, (1, 15))
        unit.heat = 0
        apply_heat(unit, 0)
        assert unit.heat == 1 + 2                          # walk + two attempts


class TestFallRules:
    @pytest.mark.parametrize("offset,side", [(0, "front"), (1, "right"), (2, "right"),
                                             (3, "rear"), (4, "left"), (5, "left")])
    def test_direction_gives_facing_and_table(self, offset, side):
        game = _game()
        unit = game.rl_unit
        unit.facing = 4
        game.rng = ReplayRng([offset, 3, 4])
        info = game._apply_fall(unit, unit.x, unit.y, 0, 0)
        assert unit.facing == (4 + offset) % 6 and info["fall_side"] == side

    def test_rear_fall_lands_on_rear_armor(self):
        game = _game()
        unit = game.rl_unit
        front, rear, internal = unit.armor[Location.CT]
        game.rng = ReplayRng([3, 3, 4])                    # backward, 7 = CT
        game._apply_fall(unit, unit.x, unit.y, 0, 0)
        assert unit.armor[Location.CT] == [front, rear - 5, internal]

    @pytest.mark.parametrize("name,damage", [
        ("Locust LCT-1V", 2), ("UrbanMech UM-R60", 3), ("Jenner JR7-D", 4),
        ("Preta C-PRT-O Invictus", 5), ("Trebuchet TBT-5S", 5), ("Hunchback HBK-4G", 5)])
    def test_damage_rounds_half_up(self, name, damage):
        game = _game(name)
        game.rng = ReplayRng([0, 3, 4])
        assert game._apply_fall(game.rl_unit, 14, 1, 0, 0)["fall_damage"] == damage

    def test_damage_lands_in_five_point_groups(self):
        game = _game()
        unit = game.rl_unit
        before = {loc: list(unit.armor[loc]) for loc in Location}
        # one level down: 10 damage = 5 on CT (7) + 5 on the RL (5, front table)
        game.rng = ReplayRng([0, 3, 4, 2, 3])
        info = game._apply_fall(unit, unit.x, unit.y, 1, 0)
        assert info["fall_damage"] == 10
        assert before[Location.CT][0] - unit.armor[Location.CT][0] == 5
        assert before[Location.RL][0] - unit.armor[Location.RL][0] == 5


class TestPrincessStaysDown:
    def test_roll_of_ten_or_more_is_not_attempted(self):
        game = _game()
        opp = game.opp_unit
        opp.prone = True
        moves = enumerate_moves(opp, game.board, game.rl_unit)
        stay = next(i for i, m in enumerate(moves) if m["mp_used"] == 0)
        assert game._select_opponent_move(opp, moves, rl_has_moved=True) != stay
        opp.gyro_hits = 1
        opp.hip_hits[0] = True                              # 5 + 3 + 2 = 10
        moves = enumerate_moves(opp, game.board, game.rl_unit)
        stay = next(i for i, m in enumerate(moves) if m["mp_used"] == 0)
        assert game._select_opponent_move(opp, moves, rl_has_moved=True) == stay
