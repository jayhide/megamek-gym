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


# A reset seed whose round-1 initiative the RL side loses (it moves first), so the
# opponent is still on its deployment hex and has not moved (f6983d3: an opponent
# that wins initiative moves before the first observation).
RL_FIRST_SEED = 2


def _game(unit=TBT):
    game = Game(rl_unit_name=unit, opponent_unit_names=unit,
                rl_start=(14, 1), opp_starts=(1, 15))
    game.reset(seed=RL_FIRST_SEED)
    assert game.rl_moves_first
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
        game.rng = ReplayRng([1, 3, 4, 4, 5, 6, 6, 2, 3])   # +6,6: pilot avoids damage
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
        game.rng = ReplayRng([1, 3, 1, 2, 3, 6, 6, 1, 2, 2, 3, 4, 6, 6, 4, 5])
        info = game._execute_move(unit, moves, stand, (1, 15))
        assert info["stood_up"] and len(info["standup_falls"]) == 2
        assert unit.standup_attempts == 3 and unit.mp_used == 6
        assert unit.movement_type == "run"

    def test_fall_record_shape(self):
        """``standup_falls`` holds every failed get-up's fall, the record's
        own fall a copy of the last (``game_movement.move_falls``; the
        recovery after a water fall: tests/test_psr_falls.py)."""
        from megamek_gym.sim.game_movement import move_falls
        game = _game()
        unit = game.rl_unit
        moves, _, stand, _ = _moves(game)
        game.rng = ReplayRng([1, 3, 1, 2, 3, 6, 6, 1, 2, 2, 3, 4, 6, 6, 4, 5])
        info = game._execute_move(unit, moves, stand, (1, 15))
        assert info["stood_up"] and len(info["standup_falls"]) == 2
        assert move_falls(info) == info["standup_falls"]
        assert [f["psr_roll"] for f in move_falls(info)] == [4, 3]
        # down for good: four attempts (8 MP = run MP), four falls
        game = _game()
        unit = game.rl_unit
        moves, _, stand, _ = _moves(game)
        game.stand_up_target = lambda u: 13               # every attempt fails
        info = game._execute_move(unit, moves, stand, (1, 15))
        assert not info["stood_up"] and unit.prone and unit.standup_attempts == 4
        assert len(info["standup_falls"]) == 4
        assert {k: v for k, v in info["standup_falls"][-1].items()} == \
            {k: info[k] for k in info["standup_falls"][-1]}
        assert move_falls(info) == info["standup_falls"]
        assert [f["psr_reason"] for f in move_falls(info)] == ["getting up"] * 4

    def test_damage_is_applied_before_each_continued_turn(self):
        """Java MovePathHandler calls entity.applyDamage() before the continued
        turn after a fall: slots the first fall's criticals hit are destroyed
        for the second, so a later roll on that location transfers inward."""
        from megamek_gym.sim.firing import (
            _apply_critical_choice, critical_pool, critical_transfer_location)
        game = _game()
        unit = game.rl_unit
        moves, _, stand, _ = _moves(game)
        seen = []

        def fall(u, *args, **kwargs):
            if not seen:                                  # first fall: empties the left arm
                while critical_pool(u, Location.LA):
                    _apply_critical_choice(u, Location.LA, *critical_pool(u, Location.LA)[0])
                assert critical_transfer_location(u, Location.LA) == Location.LA
            seen.append((set(u.crit_locs_this_phase), critical_transfer_location(u, Location.LA)))
            u.prone = True
            return {"fall_hex": (u.x, u.y), "fall_damage": 0, "fall_location": 0}

        game._apply_fall = fall
        game.rng = ReplayRng([1, 1, 1, 1, 3, 3])          # fail, fail, up
        info = game._execute_move(unit, moves, stand, (1, 15))
        assert info["stood_up"] and len(info["standup_falls"]) == 2
        assert seen[0] == ({Location.LA}, Location.LA)
        assert seen[1] == (set(), Location.LT)            # hit -> destroyed: the arm transfers

    @staticmethod
    def _hip_fall(hips):
        """A stub fall whose damage hits the hips of the legs in *hips*."""
        from megamek_gym.sim.firing import _apply_critical_choice

        def fall(u, *args, **kwargs):
            for loc in hips:
                if not u.hip_hits[0 if loc == Location.RL else 1]:
                    _apply_critical_choice(u, loc, "system", "hip")
            u.prone = True
            return {"fall_hex": (u.x, u.y), "fall_damage": 0, "fall_location": 0}
        return fall

    def test_next_attempt_needs_the_mp_after_the_damage(self):
        """Java continues the turn after a fall while ``mpUsed < getRunMP()``,
        read before the damage is applied (MovePathHandler.java:1084-1094),
        then applies it; the next GET_UP step is compiled with the MP after it.
        A first fall that hits both hips: the turn goes on (2 < 8), the hips
        count (walk 0), no second attempt (game-hash jenner_bf2_jumpaction
        seed 1000 tried a second one, 2026-12-09)."""
        game = _game()
        unit = game.rl_unit
        moves, _, stand, _ = _moves(game)
        game._apply_fall = self._hip_fall((Location.RL, Location.LL))
        game.rng = ReplayRng([1, 1])
        info = game._execute_move(unit, moves, stand, (1, 15))
        assert unit.prone and not info["stood_up"] and unit.standup_attempts == 1
        assert unit.mp_used == 2 and unit.hip_hit_this_phase == [False, False]
        assert unit.walk_mp == 0

    def test_turn_continues_for_an_unconscious_pilot(self):
        """Java's apply gate is ``continueTurnFromFall`` and
        ``isSelectableThisTurn() && !isDoomed()`` (MovePathHandler.java:
        1084-1094); ``isSelectableThisTurn`` (Entity.java:1992-1995) does not
        read the pilot: a fall that hits a hip and knocks the pilot out still
        gets ``applyDamage`` (the hip is destroyed), and no second attempt."""
        game = _game()
        unit = game.rl_unit
        moves, _, stand, _ = _moves(game)
        hip = self._hip_fall((Location.LL,))

        def fall(u, *a, **kw):
            u.unconscious = True
            return hip(u, *a, **kw)
        game._apply_fall = fall
        game.rng = ReplayRng([1, 1])
        info = game._execute_move(unit, moves, stand, (1, 15))
        assert not info["stood_up"] and unit.standup_attempts == 1 and unit.mp_used == 2
        assert unit.hip_hits[1] and unit.hip_hit_this_phase == [False, False]
        assert unit.has_hip_crit()

    def test_turn_continues_for_a_unit_that_cannot_stand(self):
        """The same for a unit whose GET_UP step the continued turn cannot
        hold (a destroyed gyro, Entity.checkGetUp): the turn is given, so the
        damage is applied; the gyro's slot hit by the fall is destroyed (its
        +3 counts) and nothing is rolled again."""
        from megamek_gym.sim.firing import _apply_critical_choice
        game = _game()
        unit = game.rl_unit
        moves, _, stand, _ = _moves(game)
        unit.gyro_hits = 1
        unit.gyro_hits_this_phase = 0

        def fall(u, *a, **kw):
            _apply_critical_choice(u, Location.CT, "system", "gyro")
            _apply_critical_choice(u, Location.LL, "system", "hip")
            u.prone = True
            return {"fall_hex": (u.x, u.y), "fall_damage": 0, "fall_location": 0}
        game._apply_fall = fall
        game.rng = ReplayRng([1, 1])
        info = game._execute_move(unit, moves, stand, (1, 15))
        assert unit.gyro_hits == 2 and not info["stood_up"] and unit.standup_attempts == 1
        assert unit.gyro_hits_this_phase == 0 and unit.hip_hit_this_phase == [False, False]

    def test_no_turn_after_a_jump_get_up(self):
        """Control: the get-up of a jump gets no further turn
        (``overallMoveType != MOVE_JUMP``), so the fall's hip stays only hit."""
        game = _game("Jenner JR7-D")
        unit = game.rl_unit
        unit.prone = True
        game._apply_fall = self._hip_fall((Location.LL,))
        game.rng = ReplayRng([1, 1])
        info = game._stand_up(unit, {"dest_x": unit.x, "dest_y": unit.y,
                                     "facing": unit.facing}, None, retry=False)
        assert not info["stood_up"] and unit.standup_attempts == 1
        assert unit.hip_hits[1] and unit.hip_hit_this_phase == [False, True]

    def test_damage_of_the_last_fall_waits_when_the_turn_is_over(self):
        """Run MP used up: no further turn, so no ``applyDamage``: the last
        fall's hip is only hit until the phase ends (the base roll of an
        end-of-movement piloting roll does not count it)."""
        game = _game()
        unit = game.rl_unit
        moves, _, stand, _ = _moves(game)
        n = [0]
        hip = self._hip_fall((Location.LL,))

        def fall(u, *a, **kw):
            n[0] += 1
            if n[0] == 4:
                return hip(u, *a, **kw)
            u.prone = True
            return {"fall_hex": (u.x, u.y), "fall_damage": 0, "fall_location": 0}
        game._apply_fall = fall
        game.rng = ReplayRng([1, 1] * 4)
        info = game._execute_move(unit, moves, stand, (1, 15))
        assert unit.standup_attempts == 4 and unit.mp_used == 8 and not info["stood_up"]
        assert unit.hip_hit_this_phase == [False, True] and not unit.has_hip_crit()
        assert unit.base_piloting_target() == unit.template.piloting

    def test_out_of_mp_stays_down(self):
        """Run MP 8: four attempts (0, 2, 4, 6 MP used), then the turn is over."""
        game = _game()
        unit = game.rl_unit
        moves, _, stand, _ = _moves(game)
        fail = [1, 1, 0, 3, 4, 6, 6]                       # roll 2, forward fall, CT, pilot ok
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
        # a hip hit hides the other actuator hits of the same leg
        # (BipedMek.java:324-335)
        unit.leg_actuator_hits[0] = 2
        assert game.piloting_target(unit) == 5 + 3 + 2 + 2
        assert game.piloting_target(_game("Preta C-PRT-O Invictus").rl_unit) == 6

    def test_heat_counts_every_attempt(self):
        from megamek_gym.sim.heat import apply_heat
        game = _game()
        unit = game.rl_unit
        moves, _, stand, _ = _moves(game)
        game.rng = ReplayRng([1, 3, 0, 3, 4, 6, 6, 2, 3])  # fail, pilot ok, pass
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
        game.rng = ReplayRng([offset, 3, 4, 6, 6])
        info = game._apply_fall(unit, unit.x, unit.y, 0, 0)
        assert unit.facing == (4 + offset) % 6 and info["fall_side"] == side

    def test_rear_fall_lands_on_rear_armor(self):
        game = _game()
        unit = game.rl_unit
        front, rear, internal = unit.armor[Location.CT]
        game.rng = ReplayRng([3, 3, 4, 6, 6])              # backward, 7 = CT, pilot ok
        game._apply_fall(unit, unit.x, unit.y, 0, 0)
        assert unit.armor[Location.CT] == [front, rear - 5, internal]

    @pytest.mark.parametrize("name,damage", [
        ("Locust LCT-1V", 2), ("UrbanMech UM-R60", 3), ("Jenner JR7-D", 4),
        ("Preta C-PRT-O Invictus", 5), ("Trebuchet TBT-5S", 5), ("Hunchback HBK-4G", 5)])
    def test_damage_rounds_half_up(self, name, damage):
        game = _game(name)
        game.rng = ReplayRng([0, 3, 4, 6, 6])
        assert game._apply_fall(game.rl_unit, 14, 1, 0, 0)["fall_damage"] == damage

    def test_damage_lands_in_five_point_groups(self):
        game = _game()
        unit = game.rl_unit
        before = {loc: list(unit.armor[loc]) for loc in Location}
        # one level down: 10 damage = 5 on CT (7) + 5 on the RL (5, front table)
        game.rng = ReplayRng([0, 3, 4, 2, 3, 6, 6])
        info = game._apply_fall(unit, unit.x, unit.y, 1, 0)
        assert info["fall_damage"] == 10
        assert before[Location.CT][0] - unit.armor[Location.CT][0] == 5
        assert before[Location.RL][0] - unit.armor[Location.RL][0] == 5


class TestPrincessTriesToStand:
    def test_hard_roll_is_still_attempted(self):
        """Java's Princess does not weigh the get-up roll (PathRanker.java:393)
        and isImmobilized (Princess.java:2526) only orders moves / gates
        ejection: at TN 10 she still picks a move that stands."""
        game = _game()
        opp = game.opp_unit
        opp.prone = True
        opp.gyro_hits = 1
        opp.hip_hits[0] = True                              # 5 + 3 + 2 = 10
        assert game.piloting_target(opp) == 10
        moves = enumerate_moves(opp, game.board, game.rl_unit)
        stay = next(i for i, m in enumerate(moves) if m["mp_used"] == 0)
        plain = _game()
        plain.opp_unit.prone = True
        plain.opp_unit.hip_hits[0] = True                   # same MP, TN 7
        plain_moves = enumerate_moves(plain.opp_unit, plain.board, plain.rl_unit)
        chosen = game._select_opponent_move(opp, moves, rl_has_moved=True)
        assert chosen != stay
        assert chosen == plain._select_opponent_move(
            plain.opp_unit, plain_moves, rl_has_moved=True)


class TestAmmoExplosionWithCase:
    """Java: a unit with CASE never auto-ejects (Game.addEntity); traces 2026-11-25."""

    def _preta(self):
        from megamek_gym.sim.unit import UNIT_TEMPLATES, Unit
        return Unit(UNIT_TEMPLATES["Preta C-PRT-O Invictus"], entity_id=0, owner=0)

    def test_preta_loses_the_torso_and_fights_on(self):
        from megamek_gym.sim.firing import _apply_critical_choice
        unit = self._preta()
        ct = list(unit.armor[Location.CT])
        _apply_critical_choice(unit, Location.LT, "ammo", 0)   # 12 AMS rounds: 24 points
        assert not unit.destroyed
        assert unit.loc_destroyed[Location.LT] and unit.loc_destroyed[Location.LA]
        assert unit.armor[Location.CT] == ct                   # vented, nothing transfers
        assert unit.engine_hits == 2                           # the torso's two engine slots
        assert unit.ams_destroyed and unit.ammo_remaining == [0]

    def test_third_engine_hit_after_the_torso_is_fatal(self):
        from megamek_gym.sim.firing import _apply_critical_choice
        unit = self._preta()
        _apply_critical_choice(unit, Location.LT, "ammo", 0)
        _apply_critical_choice(unit, Location.CT, "system", "engine")
        assert unit.engine_hits == 3 and unit.destroyed

    def test_engine_slots_already_hit_are_not_counted_twice(self):
        from megamek_gym.sim.firing import _apply_critical_choice, critical_pool
        unit = self._preta()
        _apply_critical_choice(unit, Location.LT, "system", "engine")
        assert critical_pool(unit, Location.LT).count(("system", "engine")) == 1
        _apply_critical_choice(unit, Location.LT, "ammo", 0)
        assert unit.engine_hits == 2 and not unit.destroyed

    def test_cook_off_does_not_remove_the_preta(self):
        from megamek_gym.sim.heat import check_overheat
        unit = self._preta()
        unit.heat = 33
        # 4 < 8: explodes; 2 pilot hits, awake; the explosion's roll on the left
        # torso (2: none), CASE holds the rest
        effects = check_overheat(unit, ReplayRng([2, 2, 6, 6, 6, 6, 1, 1]))
        assert effects["ammo_explosion"] and not unit.destroyed
        assert unit.loc_destroyed[Location.LT] and unit.engine_hits == 2

    def test_cook_off_removes_a_unit_without_case(self):
        from megamek_gym.sim.heat import check_overheat
        from megamek_gym.sim.unit import UNIT_TEMPLATES, Unit
        unit = Unit(UNIT_TEMPLATES["Hunchback HBK-4G"], entity_id=0, owner=0)
        unit.heat = 33
        # + pilot awake twice, ejection; the explosion's rolls on the left and the
        # center torso (2s)
        effects = check_overheat(unit, ReplayRng([2, 2, 6, 6, 6, 6, 6, 6, 1, 1, 1, 1]))
        assert effects["ammo_explosion"] and unit.destroyed


class TestLocationDestruction:
    def test_sinks_and_jump_jets_go_with_the_location(self):
        from megamek_gym.sim.firing import _destroy_location
        from megamek_gym.sim.heat import compute_water_heat_bonus
        from megamek_gym.sim.unit import UNIT_TEMPLATES, Unit
        treb = Unit(UNIT_TEMPLATES[TBT], entity_id=0, owner=0)
        treb.loc_destroyed[Location.RL] = True
        _destroy_location(treb, Location.RL)
        assert treb.heat_sinks_destroyed == 2 and treb.heat_capacity == 16   # Java: 18 -> 16
        assert compute_water_heat_bonus(treb, 1) == 2
        jenner = Unit(UNIT_TEMPLATES["Jenner JR7-D"], entity_id=0, owner=0)
        jenner.loc_destroyed[Location.RT] = True
        _destroy_location(jenner, Location.RT)
        # Java: 5 -> 3 from applyDamage on (Mek.getJumpMP counts isOperable
        # jets: hit ones lift until then; tests/test_damage_timing.py)
        assert jenner.jump_mp == 5
        jenner.apply_damage_marks()
        assert jenner.jump_mp == 3

    def test_standard_engine_has_no_side_torso_slots(self):
        from megamek_gym.sim.unit import UNIT_TEMPLATES
        assert {n: t.engine_side_slots for n, t in UNIT_TEMPLATES.items()} == {
            "Trebuchet TBT-5S": 0, "Preta C-PRT-O Invictus": 2, "Hunchback HBK-4G": 0,
            "Locust LCT-1V": 0, "Jenner JR7-D": 0, "UrbanMech UM-R60": 0}


class TestSpentSlots:
    """A crit marks one slot; the item's other slots stay in the pool and do nothing."""

    def test_multi_slot_weapon(self):
        from megamek_gym.sim.firing import _apply_critical_choice, critical_pool
        from megamek_gym.sim.unit import UNIT_TEMPLATES, Unit
        unit = Unit(UNIT_TEMPLATES["Hunchback HBK-4G"], entity_id=0, owner=0)
        assert len(critical_pool(unit, Location.RT)) == 10
        _apply_critical_choice(unit, Location.RT, "weapon", 0)
        pool = critical_pool(unit, Location.RT)
        assert pool == [("spent", "weapon:AC/20")] * 9 and unit.weapon_destroyed[0]
        _apply_critical_choice(unit, Location.RT, *pool[0])
        assert len(critical_pool(unit, Location.RT)) == 8

    def test_double_heat_sink_and_blade(self):
        from megamek_gym.sim.firing import _apply_critical_choice, critical_pool
        unit = TestAmmoExplosionWithCase()._preta()
        _apply_critical_choice(unit, Location.RT, "system", "heat_sink")
        pool = critical_pool(unit, Location.RT)
        assert unit.heat_sinks_destroyed == 1 and unit.heat_capacity == 20
        assert pool.count(("spent", "heat_sink")) == 2 and len(pool) == 4   # + 2 engine
        _apply_critical_choice(unit, Location.RT, "spent", "heat_sink")
        assert unit.heat_sinks_destroyed == 1
        blade = next(i for i, e in enumerate(unit.template.equipment)
                     if e.name == "Retractable Blade")
        _apply_critical_choice(unit, Location.LA, "equipment", blade)
        assert critical_pool(unit, Location.LA).count(
            ("spent", "equipment:Retractable Blade")) == 3


class TestDestroyedGyroTurnsLyingDown:
    """Review finding 2 on 1319558: a prone unit with a destroyed gyro cannot
    get up; a turn in its hex is not a get-up attempt (MoveStep.java:2256-2262).

    Since 2026-11-29 the RL list of such a unit is the stay alone, as Java's
    (its searches start a prone unit with GET_UP, RLBotClient.java:1614-1616,
    so the turn lying down is never built: 108 decisions of the Java state
    corpus, tests/test_legal_list_fixes.py::TestGyroProne). The turns lying
    down are Princess's (her PronePathFinder paths, princess_paths)."""

    def test_the_rl_list_is_the_stay(self):
        game = _game()
        unit = game.rl_unit
        unit.gyro_hits = 2
        moves = enumerate_moves(unit, game.board, game.opp_unit)
        assert [(m["dest_x"], m["dest_y"], m["facing"], m["mp_used"]) for m in moves] == [
            (unit.x, unit.y, unit.facing, 0)]
        game.rng = ReplayRng([])                       # any die roll would raise
        game._execute_move(unit, moves, 0, (1, 15))
        assert unit.prone and unit.standup_attempts == 0

    def test_every_prone_turn_is_a_turn_without_a_roll(self):
        from megamek_gym.sim.princess_paths import candidate_paths
        game = _game()
        unit = game.rl_unit
        unit.gyro_hits = 2
        moves = candidate_paths(unit, game.board, [game.opp_unit])
        assert moves and all((m["dest_x"], m["dest_y"]) == (unit.x, unit.y) for m in moves)
        assert any(m["mp_used"] > 0 for m in moves)
        before = _total(unit)
        for i, m in enumerate(moves):
            unit.facing = 4
            unit.prone = True
            unit.clear_turn_state()
            game.rng = ReplayRng([])                   # any die roll would raise
            game._execute_move(unit, moves, i, (1, 15))
            assert unit.prone and unit.standup_attempts == 0
            assert unit.facing == m["facing"]
        assert _total(unit) == before


class TestCookOffOrderAndBin:
    """Review finding 5 on 1226469 (HeatResolver.java:658 / :797,
    TWGameManager.java:24322-24336)."""

    def test_surviving_preta_still_takes_the_shutdown_roll(self):
        from megamek_gym.sim.heat import check_overheat
        unit = TestAmmoExplosionWithCase()._preta()
        unit.heat = 28
        # shutdown roll first: 3 < TN 10 -> shut down; then ammo: 4 < 8 -> explodes
        # (and the explosion's left-torso roll, 2)
        effects = check_overheat(unit, ReplayRng([1, 2, 2, 2, 6, 6, 6, 6, 1, 1]))
        assert effects == {"shutdown": True, "ammo_explosion": True, "ammo_roll": (8, 4)}
        assert unit.shutdown and not unit.destroyed and unit.loc_destroyed[Location.LT]

    def test_shutdown_is_automatic_at_30(self):
        from megamek_gym.sim.heat import check_overheat
        unit = TestAmmoExplosionWithCase()._preta()
        unit.heat = 33
        unit.ammo_remaining = [0]
        # no shutdown roll; the ammo roll is made with the bin dry
        # (HeatResolver.java:814-854), and nothing can explode
        rng = ReplayRng([1, 1])
        effects = check_overheat(unit, rng)
        assert effects == {"shutdown": True, "ammo_explosion": False, "ammo_roll": (8, 2)}
        assert rng.remaining == 0

    def test_equal_racks_tie_to_the_fuller_bin_and_hit_slots_are_skipped(self):
        from megamek_gym.sim.heat import check_overheat
        from megamek_gym.sim.unit import UNIT_TEMPLATES, Unit
        treb = Unit(UNIT_TEMPLATES[TBT], entity_id=0, owner=0)
        treb.heat = 28
        treb.ammo_remaining = [5, 15]
        check_overheat(treb, ReplayRng([6, 6, 2, 2] + [6, 6] * 3 + [1, 1] * 2))  # + 2 crit rolls          # no shutdown, explodes
        assert treb.ammo_slot_hit == [False, True]
        assert treb.loc_destroyed[treb.template.ammo[1].location]
        treb = Unit(UNIT_TEMPLATES[TBT], entity_id=0, owner=0)
        treb.heat = 28
        treb.ammo_remaining = [5, 15]
        treb.ammo_slot_hit[1] = True                           # a crit already hit that slot
        check_overheat(treb, ReplayRng([6, 6, 2, 2] + [6, 6] * 3 + [1, 1] * 2))  # + 2 crit rolls
        assert treb.loc_destroyed[treb.template.ammo[0].location]


class TestRetryWalkAvoidsOpponents:
    """T-386: after a failed get-up and a passed retry the sim walks the RL
    unit toward its chosen destination with the MP left
    (``Game._stand_up``: a stand-in for the further movement turn Java hands
    back, MovePathHandler.java:1084-1094). In that turn Java's paths obey
    ``MoveStep.isMovementPossible``: no ground step of a mek into a hex with
    an enemy mek (MoveStep.java:4250-4257, ``Compute.isEnemyIn``) -- the rule
    the RL list's search applies (``enumerate_moves``: blocked hexes, the
    stacking end filter). Until the fix ``_move_rl`` passed no enemy hex and
    the walk could end on an opponent's hex (``game_hash`` cell
    ``preta_desert_rlphys_random`` seed 1007: no legal move left)."""

    PRETA, LOCUST = "Preta C-PRT-O Invictus", "Locust LCT-1V"

    def _setup(self, seed):
        # two opponents: the one in the way is the second
        game = Game(rl_unit_name=self.PRETA, opponent_unit_names=[self.LOCUST, self.PRETA],
                    rl_start=(14, 1), opp_starts=[(1, 15), (3, 15)])
        game.reset(seed=RL_FIRST_SEED)
        rl, far, near = game.rl_unit, game.opp_units[0], game.opp_units[1]
        rl.prone = True
        rl.x, rl.y, rl.facing = 2, 3, 0
        far.x, far.y = 12, 12
        near.x, near.y = 2, 2                   # between (2, 3) and (2, 1)
        moves = enumerate_moves(rl, game.board, game.opp_units)
        action = next(i for i, m in enumerate(moves)
                      if (m["dest_x"], m["dest_y"]) == (2, 1) and m["mp_used"] > 0
                      and not m.get("is_jump"))
        import random
        game.rng = random.Random(seed)
        targets = iter([13, 13, 2])             # two failed get-ups, then up
        game.stand_up_target = lambda unit: next(targets)
        return game, moves, action

    def test_never_ends_on_an_opponent(self):
        ended = []
        for seed in range(40):
            game, moves, action = self._setup(seed)
            info, _ = game._move_rl(moves, action)
            if not info.get("stood_up"):
                continue        # a fall's damage ended the turn first
            assert info["mp_spent"] >= 6
            rl = game.rl_unit
            ended.append((rl.x, rl.y))
            assert (rl.x, rl.y) not in {(o.x, o.y) for o in game.opp_units}
            # the only hex nearer (2, 1) is the opponent's: the walk stays put
            assert (rl.x, rl.y) == (2, 3)
        assert len(ended) >= 30
