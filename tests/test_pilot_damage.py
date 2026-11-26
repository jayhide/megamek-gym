"""Pilot damage, consciousness and pilot death (no JVM).

Java's rules (megamek source, file:line in megamek_gym/sim/crew.py and
docs/experiments/2026-11-26-pilot-damage.md): a pilot hit per head hit, per
failed roll to avoid damage in a fall, two per ammo explosion, one or two from
heat with a life-support hit, one from suffocation; a consciousness roll per
new hit (3 / 5 / 7 / 10 / 11), six hits kill; an unconscious pilot rolls to
wake up in the end phase and makes the mek immobile meanwhile. The Java
comparison is tests/test_val_pilot.py (needs a bridge field, see the entry).
"""

import copy

import pytest

from megamek_gym.sim import crew
from megamek_gym.sim.firing import (
    _apply_critical_choice, apply_damage, best_firing_plan, compute_to_hit, declare_fire,
)
from megamek_gym.sim.game import Game
from megamek_gym.sim.heat import attempt_startup, check_overheat
from megamek_gym.sim.melee import physical_options
from megamek_gym.sim.movement import enumerate_moves
from megamek_gym.sim.replay_rng import ReplayRng
from megamek_gym.sim.unit import AUTOMATIC_FAIL, IMPOSSIBLE, UNIT_TEMPLATES, Location, Unit

TBT = "Trebuchet TBT-5S"
HBK = "Hunchback HBK-4G"
PRETA = "Preta C-PRT-O Invictus"
RL_FIRST_SEED = 2       # the RL side loses round-1 initiative (test_get_up_roll.py)


def _unit(name=TBT):
    return Unit(UNIT_TEMPLATES[name], entity_id=0, owner=0)


def _game(unit=TBT, rl_start=(8, 8), opp_start=(8, 9)):
    game = Game(rl_unit_name=unit, opponent_unit_names=unit,
                rl_start=rl_start, opp_starts=(opp_start,))
    game.reset(seed=RL_FIRST_SEED)
    return game


class TestConsciousness:
    def test_targets_per_hit(self):
        assert [crew.consciousness_number(h) for h in range(7)] == [
            2, 3, 5, 7, 10, 11, IMPOSSIBLE]

    def test_one_roll_per_new_hit_against_that_hit(self):
        u = _unit()
        rng = ReplayRng([1, 2, 2, 3])          # 3 >= 3 (1st hit), 5 >= 5 (2nd hit)
        crew.damage_crew(u, 2, rng)
        assert u.pilot_hits == 2 and not u.unconscious and rng.consumed == 4
        rolls = [e for e in u.crew_log if "consciousness" in e]
        assert [(e["consciousness"], e["target"], e["roll"]) for e in rolls] == [
            (1, 3, 3), (2, 5, 5)]

    def test_first_failure_ends_the_rolls(self):
        u = _unit()
        rng = ReplayRng([1, 1])                # 2 < 3: out; no roll for the 2nd hit
        crew.damage_crew(u, 2, rng)
        assert u.unconscious and u.ko_this_round and u.pilot_hits == 2
        assert rng.consumed == 2

    def test_no_roll_while_unconscious_or_destroyed(self):
        u = _unit()
        u.unconscious = True
        crew.damage_crew(u, 1, ReplayRng([]))
        assert u.pilot_hits == 1
        v = _unit()
        v.destroyed = True                     # not targetable (Entity.isTargetable)
        crew.damage_crew(v, 1, ReplayRng([]))
        assert v.pilot_hits == 1 and not v.unconscious

    def test_six_hits_kill_and_destroy(self):
        u = _unit()
        u.pilot_hits = 4
        crew.damage_crew(u, 2, ReplayRng([]))  # no consciousness roll at death
        assert u.crew_dead and u.destroyed and u.pilot_hits == 6
        crew.damage_crew(u, 1, ReplayRng([]))  # a dead crew takes no more
        assert u.pilot_hits == 6

    def test_wake_up_in_the_end_phase_not_the_round_knocked_out(self):
        u = _unit()
        crew.damage_crew(u, 1, ReplayRng([1, 1]))
        assert u.unconscious and u.ko_this_round
        assert crew.wake_up_roll(u, ReplayRng([])) is None     # knocked out this round
        u.clear_turn_state()                                   # Entity.newRound
        assert not u.ko_this_round
        ev = crew.wake_up_roll(u, ReplayRng([1, 1]))           # 2 < 3: stays out
        assert ev["target"] == 3 and not ev["woke"] and u.unconscious
        ev = crew.wake_up_roll(u, ReplayRng([1, 2]))           # 3 >= 3
        assert ev["woke"] and not u.unconscious

    def test_crippled_at_four_hits(self):
        u = _unit()
        u.pilot_hits = 4
        assert u.is_crippled()
        assert not u.is_crippled(pilot_hits=3)


class TestHeadHit:
    def test_head_hit_costs_a_hit_after_the_criticals(self):
        u = _unit()
        # armor absorbs the hit: no critical roll; then the consciousness roll
        rng = ReplayRng([3, 4])
        apply_damage(u, Location.HD, 3, rng=rng)
        assert u.pilot_hits == 1 and rng.consumed == 2 and not u.unconscious

    def test_through_armor_critical_is_rolled_before_the_pilot(self):
        u = _unit()
        rng = ReplayRng([3, 4, 1, 1])          # critical roll 7: none; then 2 < 3: out
        apply_damage(u, Location.HD, 3, rng=rng, is_tac=True)
        assert u.pilot_hits == 1 and u.unconscious and rng.consumed == 4

    def test_destroyed_head_dooms_the_crew_without_a_roll(self):
        u = _unit()
        hp = u.armor[Location.HD][0] + u.armor[Location.HD][2]
        rng = ReplayRng([3, 4])                # the internal damage's critical roll only
        apply_damage(u, Location.HD, hp, rng=rng)
        assert u.destroyed and u.crew_killed and u.pilot_hits == 6
        assert rng.consumed == 2

    def test_other_locations_cost_nothing(self):
        u = _unit()
        apply_damage(u, Location.CT, 3, rng=ReplayRng([]))
        assert u.pilot_hits == 0

    def test_cockpit_critical_kills(self):
        u = _unit()
        _apply_critical_choice(u, Location.HD, "system", "cockpit")
        assert u.destroyed and u.crew_killed and u.cockpit_hits == 1


class TestFall:
    def test_avoid_roll_against_the_failed_target(self):
        game = _game()
        u = game.rl_unit
        # fall direction 0, location 7 (CT, armor), avoid roll 6 < 7 -> hit, awake 4 >= 3
        game.rng = ReplayRng([0, 3, 4, 3, 3, 2, 2])
        info = game._apply_fall(u, u.x, u.y, 0, 0, psr_target=7)
        assert info["pilot_avoid_target"] == 7 and info["pilot_avoid_roll"] == 6
        assert info["pilot_hit"] and u.pilot_hits == 1 and not u.unconscious

    def test_height_adds_a_level_beyond_the_first(self):
        game = _game()
        u = game.rl_unit
        # 2 levels: 15 damage in three 5-point groups, avoid at 5 + 1
        game.rng = ReplayRng([0, 3, 4, 3, 4, 3, 4, 3, 3])
        info = game._apply_fall(u, u.x, u.y, 2, 0, psr_target=5)
        assert info["pilot_avoid_target"] == 6 and not info["pilot_hit"]

    def test_unconscious_pilot_takes_the_hit_without_a_roll(self):
        game = _game()
        u = game.rl_unit
        u.unconscious = True
        game.rng = ReplayRng([0, 3, 4])
        info = game._apply_fall(u, u.x, u.y, 0, 0)
        assert info["pilot_avoid_roll"] is None and u.pilot_hits == 1

    def test_shut_down_mek_takes_the_hit_without_a_roll(self):
        u = _unit()
        u.shutdown = True
        assert crew.fall_avoid_target(u, 8) == IMPOSSIBLE

    def test_automatic_falls_keep_the_pilot_value(self):
        u = _unit()
        u.gyro_hits = 2
        assert crew.fall_avoid_target(u, None) == u.template.piloting + 6
        v = _unit()
        v.loc_destroyed[Location.RL] = v.loc_destroyed[Location.LL] = True
        assert crew.fall_avoid_target(v, AUTOMATIC_FAIL) == v.template.piloting + 10
        w = _unit()
        assert crew.fall_avoid_target(w, None) == w.base_piloting_target()

    def test_knocked_out_in_a_failed_get_up_stays_down(self):
        game = _game()
        u = game.rl_unit
        u.prone = True
        moves = enumerate_moves(u, game.board, game.opp_unit)
        stand = next(i for i, m in enumerate(moves)
                     if m["mp_used"] == 2 and m["facing"] == u.facing)
        # get up 4 < 5: fall dir 0, CT; avoid 2 < 5: hit; consciousness 2 < 3: out
        game.rng = ReplayRng([1, 3, 0, 3, 4, 1, 1, 1, 1])
        info = game._execute_move(u, moves, stand, game.opp_unit.x and (8, 9))
        assert u.prone and u.unconscious and not info["stood_up"]
        assert u.standup_attempts == 1 and game.rng.remaining == 0


class TestPilotingRolls:
    def test_unconscious_cannot_roll(self):
        game = _game()
        u = game.rl_unit
        u.unconscious = True
        game.rng = ReplayRng([])
        assert game._roll_psr(u, 1) == (False, IMPOSSIBLE, None)
        assert u.base_piloting_target() == IMPOSSIBLE

    def test_shut_down_fails_without_dice(self):
        game = _game()
        u = game.rl_unit
        u.shutdown = True
        game.rng = ReplayRng([])
        assert game._roll_psr(u, 0) == (False, AUTOMATIC_FAIL, None)
        assert u.base_piloting_target() == AUTOMATIC_FAIL

    def test_kicked_while_unconscious_falls_and_is_hit(self):
        game = _game()
        u = game.rl_unit
        u.unconscious = True
        u.pending_psrs = [("kicked", 0)]
        game.rng = ReplayRng([0, 3, 4])        # no PSR dice, fall, no avoid roll
        falls = game._resolve_pending_psrs(u)
        assert len(falls) == 1 and u.prone and u.pilot_hits == 1


class TestAmmoExplosion:
    def test_two_hits_then_the_ejection_roll(self):
        u = _unit(HBK)
        # consciousness 3, 5 pass; ejection 2d6
        rng = ReplayRng([2, 2, 3, 3, 6, 6])
        _apply_critical_choice(u, u.template.ammo[0].location, "ammo", 0, rng)
        assert u.pilot_hits == 2 and u.crew_ejected and u.destroyed and rng.remaining == 0

    def test_ejection_miss_by_two_hurts_the_pilot(self):
        u = _unit(HBK)
        # target with no board: 5 + 1 auto - 2 = 4; roll 2 misses by 2 -> 1 hit
        assert crew.ejection_target(u, None) == 4
        rng = ReplayRng([2, 2, 3, 3, 1, 1, 6, 6])
        _apply_critical_choice(u, u.template.ammo[0].location, "ammo", 0, rng)
        assert u.pilot_hits == 3 and rng.remaining == 0      # 3rd hit's roll: 12 >= 7

    def test_ejection_target_terms(self):
        game = _game()
        u = game.rl_unit
        base = crew.ejection_target(u, game.board)
        u.prone = True
        u.unconscious = True
        u.armor[Location.HD][2] -= 2
        assert crew.ejection_target(u, game.board) == base + 5 + 3 + 2

    def test_case_unit_takes_the_hits_and_stays(self):
        u = _unit(PRETA)
        rng = ReplayRng([2, 2, 1, 1])          # 1st hit awake, 2nd: out
        _apply_critical_choice(u, Location.LT, "ammo", 0, rng)
        assert u.pilot_hits == 2 and u.unconscious and not u.destroyed and not u.crew_ejected


class TestHeat:
    def test_life_support_heat(self):
        for heat, hits in ((14, 0), (15, 1), (24, 1), (25, 2)):
            u = _unit()
            u.life_support_hits = 1
            u.heat = heat
            assert crew.life_support_heat_damage(u, ReplayRng([6, 6] * 2)) == hits
            assert u.pilot_hits == hits
        u = _unit()
        u.heat = 30
        assert crew.life_support_heat_damage(u, ReplayRng([])) == 0

    def test_knocked_out_pilot_shuts_down_without_a_roll_or_psr(self):
        u = _unit()
        u.unconscious = True
        u.heat = 15
        calls = []
        effects = check_overheat(u, ReplayRng([]), shutdown_psr=calls.append)
        assert effects["shutdown"] and u.shutdown and calls == []

    def test_knocked_out_pilot_fails_startup_without_a_roll(self):
        u = _unit()
        u.shutdown = True
        u.unconscious = True
        u.heat = 15
        assert attempt_startup(u, ReplayRng([]))["type"] == "startup_failed"
        u.heat = 10                             # below 14 the restart is automatic
        assert attempt_startup(u, ReplayRng([]))["type"] == "startup"

    def test_failed_startup_rolls_no_shutdown(self):
        u = _unit()
        u.shutdown = True
        u.heat = 16
        effects = check_overheat(u, ReplayRng([]), may_shut_down=False)
        assert not effects["shutdown"] and u.shutdown

    def test_shutdown_from_heat_rolls_the_reactor_psr_first(self):
        game = _game()
        u = game.rl_unit
        u.heat = 30
        u.ammo_remaining = [0] * len(u.ammo_remaining)
        seen = []

        def psr(unit):
            seen.append(unit.shutdown)
            return game._reactor_shutdown_psr(unit)
        # PSR 5 + 3 = 8: roll 7 fails; fall dir 0, CT; avoid 6 < 8 -> hit; awake
        game.rng = ReplayRng([3, 4, 0, 3, 4, 3, 3, 2, 2])
        effects = check_overheat(u, game.rng, shutdown_psr=psr)
        assert seen == [False] and effects["shutdown"] and u.shutdown and u.prone
        assert u.pilot_hits == 1 and game.rng.remaining == 0

    def test_prone_mek_shuts_down_without_a_psr(self):
        u = _unit()
        u.prone = True
        u.heat = 30
        u.ammo_remaining = [0] * len(u.ammo_remaining)
        calls = []
        check_overheat(u, ReplayRng([]), shutdown_psr=calls.append)
        assert u.shutdown and calls == []

    def test_ammo_roll_after_a_startup(self):
        """The ammo roll at 19+ is made whether or not the mek restarted
        (HeatResolver.java:813); only the shutdown roll is skipped."""
        game = _game()
        u = game.rl_unit
        u.shutdown = True
        u.heat = 19 + u.heat_capacity + 6       # after dissipation: 19 + 6 water-free
        game.rng = ReplayRng([6, 6, 6, 6])      # startup passes; ammo roll 12: no boom
        game.opp_unit.heat = 0
        u.movement_type = "none"
        events = game._resolve_heat()
        assert any(e["type"] == "startup" for e in events) and game.rng.remaining == 0


class TestEndPhase:
    def test_suffocation_under_water_with_life_support_hit(self):
        game = _game()
        u = game.rl_unit
        u.life_support_hits = 1
        u.prone = True
        game.board._depth[u.x][u.y] = 1
        assert crew.suffocation_check(u, game.board, ReplayRng([6, 6]))
        assert u.pilot_hits == 1
        u.prone = False
        assert not crew.suffocation_check(u, game.board, ReplayRng([]))

    def test_wake_up_rolls_after_the_heat_in_entity_order(self):
        game = _game()
        rl, opp = game.rl_unit, game.opp_unit
        for u in (rl, opp):
            u.unconscious, u.pilot_hits, u.heat = True, 1, 0
        game.rng = ReplayRng([1, 2, 1, 1])      # RL wakes (3 >= 3), Princess's not
        events = game._resolve_end_phase()
        assert [(e["entity_id"], e["woke"]) for e in events] == [
            (rl.entity_id, True), (opp.entity_id, False)]


class TestUnconsciousMek:
    def test_stands_still(self):
        game = _game()
        u = game.rl_unit
        u.unconscious = True
        moves = enumerate_moves(u, game.board, game.opp_unit)
        assert len(moves) == 1 and moves[0]["mp_used"] == 0

    def test_does_not_fire_or_kick(self):
        game = _game()
        u, opp = game.rl_unit, game.opp_unit
        u.unconscious = True
        assert not best_firing_plan(u, opp, game.board, game.los_table).weapons
        assert declare_fire(u, opp, game.board, game.los_table, ReplayRng([])).heat == 0
        assert not physical_options(u, opp, game.board)

    def test_is_easier_to_hit(self):
        game = _game()
        u, opp = game.rl_unit, game.opp_unit
        w = opp.template.weapons[0]
        opp.heat = 24                           # +4 heat: keep the number above the floor of 2
        tn = compute_to_hit(opp, u, w, game.board, game.los_table)
        assert tn - 4 >= 2
        u.unconscious = True
        assert u.immobile
        assert compute_to_hit(opp, u, w, game.board, game.los_table) == tn - 4

    def test_princess_scores_it_as_moved_and_does_not_move_her_own(self):
        game = _game()
        opp = game.opp_unit
        opp.unconscious = True
        pos = (opp.x, opp.y, opp.facing)
        infos = game._move_all_opponents(rl_has_moved=False)
        assert infos == [None] and (opp.x, opp.y, opp.facing) == pos

    def test_immobile_setter_from_fixtures(self):
        u = _unit()
        u.immobile = True
        assert u.unconscious and u.immobile
        u.immobile = False
        assert not u.unconscious

    def test_obs_dict_keys(self):
        u = _unit()
        before = u.to_obs_dict()
        u.pilot_hits = 3
        u.unconscious = True
        after = u.to_obs_dict()
        assert after["crit_state"]["pilot_hits"] == 3 and after["crew_unconscious"]
        assert before["crit_state"]["pilot_hits"] == 0


class TestGame:
    def test_pilot_death_ends_the_game(self):
        game = _game()
        game.rl_unit.pilot_hits = 5
        crew.damage_crew(game.rl_unit, 1, ReplayRng([]))
        assert game._check_game_end() and game.game_outcome == "LOSS"

    def test_both_pilots_dead_is_a_draw(self):
        game = _game()
        for u in (game.rl_unit, game.opp_unit):
            u.pilot_hits = 5
            crew.damage_crew(u, 1, ReplayRng([]))
        assert game._check_game_end() and game.game_outcome == "DRAW"

    def test_clone_copies_the_crew(self):
        game = _game()
        game.rl_unit.pilot_hits = 2
        game.rl_unit.unconscious = True
        c = game.clone(1)
        assert c.rl_unit.pilot_hits == 2 and c.rl_unit.unconscious
        c.rl_unit.pilot_hits = 4
        assert game.rl_unit.pilot_hits == 2

    def test_round_log_snapshots_carry_pilot_state(self):
        game = _game()
        game.rl_unit.pilot_hits = 1
        obs = game._build_observation()
        game.step(0)
        entry = next(e for e in game.round_log if e["round"] == 1)
        assert entry["phase_snapshots"]["post_movement"][0]["crit_state"]["pilot_hits"] == 1
        assert obs is not None


class TestEnv:
    def test_unconscious_rl_unit_is_asked_with_one_move(self):
        """Java's bridge still asks (its auto-wake clears the client copy only);
        the server stands the mek still. The sim env asks with the one legal
        move, standing still."""
        from megamek_gym.sim.env import MegaMekSimEnv
        env = MegaMekSimEnv()
        env.reset(seed=3)
        game = env._game
        game.rl_unit.unconscious = True
        game.rl_unit.ko_this_round = True       # no wake-up in this round's end phase
        obs = game._build_observation()
        assert len(obs["legal_moves"]) == 1 and obs["legal_moves"][0]["mp_used"] == 0
        pos = (game.rl_unit.x, game.rl_unit.y)
        if not game.terminated:
            game.step(0)
            entry = next(e for e in game.round_log if e["round"] == 1)
            assert entry["rl_movement"]["to_pos"] == pos


    def test_pilot_state_is_not_in_the_observation_vector(self):
        """Implemented without an observation change (the user decides what the
        agent sees): the flattened observation ignores pilot hits and
        consciousness."""
        import numpy as np
        from megamek_gym.sim.env import MegaMekSimEnv
        env = MegaMekSimEnv()
        env.reset(seed=3)
        game = env._game
        a = env._flatten(game._build_observation())
        for u in (game.rl_unit, game.opp_unit):
            u.pilot_hits = 3
        b = env._flatten(game._build_observation())
        assert np.array_equal(a, b)
