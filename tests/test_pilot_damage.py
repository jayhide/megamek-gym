"""Pilot damage, consciousness and pilot death (no JVM).

Java's rules (megamek source, file:line in megamek_gym/sim/crew.py and
docs/experiments/2026-11-26-pilot-damage.md): a pilot hit per head hit, per
failed roll to avoid damage in a fall, two per ammo explosion, one or two from
heat with a life-support hit, one from suffocation; a consciousness roll per
new hit (3 / 5 / 7 / 10 / 11), six hits kill; an unconscious pilot rolls to
wake up in the end phase and makes the mek immobile meanwhile. The Java
comparison is tests/test_val_pilot.py (needs a bridge field, see the entry).
"""



from megamek_gym.sim import crew
from megamek_gym.sim.firing import (
    _apply_critical_choice, apply_damage, best_firing_plan, compute_to_hit, declare_fire,
    resolve_volley,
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

    def test_hits_past_six_are_six(self):
        """Damage past the sixth hit leaves 6 (Crew.setDead sets them,
        Crew.java:1209-1215): Java's record of 4 hits + a failed ejection's 3 is
        a total of 6 (melee_trace, 2026-12-18 validation run)."""
        u = _unit()
        u.pilot_hits = 4
        crew.damage_crew(u, 3, ReplayRng([]), "ejection")
        assert u.crew_dead and u.pilot_hits == 6
        assert u.crew_log[-1]["total"] == 6 and u.crew_log[-1]["hits"] == 3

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


class TestAbandonment:
    """A mek destroyed by damage abandons its crew (harness option "ejected
    pilots flee" -> shouldAutoEjectOnDestruction -> abandonEntity): later pilot
    damage in the phase does nothing and rolls no dice. Java trace
    exchange_glass_trebuchet round 1: both Trebuchets lose the center torso,
    then take head hits recorded as crew damage not applied."""

    def _ct_kill(self, u):
        u.armor[Location.CT] = [0, 0, 1]
        apply_damage(u, Location.CT, 1, rng=ReplayRng([3, 4]))   # critical roll 7: none

    def test_center_torso_kill_abandons_and_head_hits_cost_nothing(self):
        u = _unit()
        self._ct_kill(u)
        assert u.destroyed and u.crew_ejected and not u.crew_killed
        rng = ReplayRng([])
        apply_damage(u, Location.HD, 3, rng=rng)
        assert u.pilot_hits == 0 and rng.consumed == 0

    def test_abandoned_crew_is_not_doomed_by_a_cockpit_hit(self):
        u = _unit()
        self._ct_kill(u)
        _apply_critical_choice(u, Location.HD, "system", "cockpit")
        assert u.crew_ejected and not u.crew_killed and u.pilot_hits == 0

    def test_engine_kill_abandons(self):
        u = _unit()
        u.engine_hits = 2
        _apply_critical_choice(u, Location.CT, "system", "engine")
        assert u.destroyed and u.crew_ejected

    def test_doomed_or_dead_crew_does_not_abandon(self):
        u = _unit()
        hp = u.armor[Location.HD][0] + u.armor[Location.HD][2]
        apply_damage(u, Location.HD, hp, rng=ReplayRng([3, 4]))
        assert u.crew_killed and not u.crew_ejected
        v = _unit()
        crew.damage_crew(v, 6, ReplayRng([]))
        v.abandon()
        assert v.crew_dead and not v.crew_ejected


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

    def test_unconscious_pilot_is_an_automatic_fail(self):
        """Upstream records an unconscious pilot's roll as AUTOMATIC_FAIL "Pilot
        unconscious", whatever the fall's roll (TWGameManager.java:25310-25312;
        live: test_val_leg_loss). Its getting-up roll is the base, IMPOSSIBLE."""
        u = _unit()
        u.unconscious = True
        assert crew.fall_avoid_target(u, IMPOSSIBLE) == AUTOMATIC_FAIL
        assert crew.pilot_avoid_fall_damage(u, AUTOMATIC_FAIL, 0, ReplayRng([]))["pilot_hit"]

    def test_shut_down_mek_takes_the_hit_without_a_roll(self):
        u = _unit()
        u.shutdown = True
        assert crew.fall_avoid_target(u, 8) == IMPOSSIBLE

    def test_automatic_bases_keep_the_pilot_value(self):
        """An automatic *base* roll (Entity.getBasePilotingRoll) leaves its pilot
        value after removeAutos: destroyed gyro skill + 6, both legs lost in
        earlier phases skill + 10; a leg lost this phase does not count yet."""
        u = _unit()
        u.gyro_hits = 2
        assert crew.fall_avoid_target(u, None) == u.template.piloting + 6
        v = _unit()
        v.loc_destroyed[Location.RL] = v.loc_destroyed[Location.LL] = True
        assert crew.fall_avoid_target(v, AUTOMATIC_FAIL) == v.template.piloting + 10
        v.locs_lost_this_phase = {Location.LL}
        assert crew.automatic_base_avoid_target(v) is None

    def test_automatic_trigger_avoids_against_the_assembled_roll(self):
        """Java trace legged_standing_trace round 2: a mek on one leg (lost in
        an earlier phase, base 5 + 5) loses the other; the "leg destroyed"
        trigger is AUTOMATIC_FAIL with value 5, so no piloting dice, and the
        pilot avoids at 5 + 5 + 5 = 15 (resolvePilotingRolls ->
        checkPilotAvoidFallDamage -> removeAutos)."""
        game = _game()
        u = game.rl_unit
        u.loc_destroyed[Location.RL] = True
        u.pending_psrs = [("leg destroyed", None)]
        # fall direction 0, CT location 3 + 4, avoid 6 + 6 = 12 < 15 -> hit, awake 2 + 1 = 3 >= 3
        game.rng = ReplayRng([0, 3, 4, 6, 6, 2, 1])
        falls = game._resolve_pending_psrs(u)
        assert game.rng.consumed == 7
        assert len(falls) == 1 and "psr_roll" not in falls[0]
        assert falls[0]["pilot_avoid_target"] == 15 and falls[0]["pilot_hit"]
        assert u.prone and u.pilot_hits == 1

    def test_every_pending_trigger_adds_its_value(self):
        """All the phase's triggers are cumulative: hip (+2) and leg destroyed
        (automatic, +5) give an automatic fall avoided at 5 + 2 + 5 = 12
        (Java: roll_log_trace, "hip actuator hit" AUTOMATIC_FAIL, avoid 12),
        and the first roll in the queue carries the automatic failure even when
        its own trigger is a number: no piloting dice at all."""
        game = _game()
        u = game.rl_unit
        u.pending_psrs = [("hip actuator hit", 2), ("leg destroyed", None)]
        game.rng = ReplayRng([0, 3, 4, 6, 5, 2, 1])  # fall, CT, avoid 11 < 12, awake 3
        falls = game._resolve_pending_psrs(u)
        assert game.rng.consumed == 7 and game.rng.remaining == 0   # no piloting dice
        assert len(falls) == 1 and falls[0]["psr_reason"] == "hip actuator hit"
        assert "psr_roll" not in falls[0]
        assert falls[0]["pilot_avoid_target"] == 12 and falls[0]["pilot_hit"]

    def test_rolled_triggers_share_one_target(self):
        """Kicked (0) and 20+ damage (+1) pending: both rolls are at base + 1
        (each roll appends the other's cumulative modifiers); the first passes
        at 6, the second fails at 5 and the pilot avoids at 6."""
        game = _game()
        u = game.rl_unit
        u.pending_psrs = [("kicked", 0), ("20 damage", 1)]
        game.rng = ReplayRng([3, 3, 2, 3, 0, 3, 4, 3, 3])
        falls = game._resolve_pending_psrs(u)
        assert game.rng.consumed == 9
        assert falls[0]["psr_reason"] == "20 damage"
        assert (falls[0]["psr_target"], falls[0]["psr_roll"]) == (6, 5)
        assert falls[0]["pilot_avoid_target"] == 6 and not falls[0]["pilot_hit"]

    def test_automatic_base_falls_with_the_base_alone(self):
        """A destroyed gyro on a standing mek makes the base roll automatic:
        Java falls with the base (skill + 6), not base + the triggers."""
        game = _game()
        u = game.rl_unit
        u.gyro_hits = 2
        u.pending_psrs = [("gyro destroyed", None), ("20 damage", 1)]
        game.rng = ReplayRng([0, 3, 4, 6, 5])     # avoid 11 >= 11
        falls = game._resolve_pending_psrs(u)
        assert game.rng.consumed == 5 and game.rng.remaining == 0   # no piloting dice
        assert len(falls) == 1 and "psr_roll" not in falls[0]
        assert falls[0]["pilot_avoid_target"] == u.template.piloting + 6
        assert not falls[0]["pilot_hit"] and u.pending_psrs == []

    def test_prone_unit_with_pending_triggers_rolls_nothing(self):
        """Java's resolvePilotingRolls skips a prone mek (it cannot fall): no
        dice, the triggers dropped."""
        game = _game()
        u = game.rl_unit
        u.prone = True
        u.pending_psrs = [("kicked", 0), ("20 damage", 1), ("leg destroyed", None)]
        game.rng = ReplayRng([])
        assert game._resolve_pending_psrs(u) == []
        assert game.rng.consumed == 0 and u.pending_psrs == []

    def test_fall_without_a_roll_uses_the_base(self):
        """A fall without a roll of its own (a bridge collapse) avoids at the
        base roll, an automatic base at its pilot value."""
        w = _unit(HBK)
        assert crew.fall_avoid_target(w, None) == w.template.piloting
        w.gyro_hits = 1                          # destroyed in an earlier phase: +3
        assert crew.fall_avoid_target(w, None) == w.template.piloting + 3
        w.loc_destroyed[Location.RL] = True      # +5, the hip of that leg nothing
        w.hip_hits[0] = True
        assert crew.fall_avoid_target(w, None) == w.template.piloting + 8
        w.gyro_hits = 2                          # destroyed gyro, standing: skill + 6
        assert crew.fall_avoid_target(w, None) == w.template.piloting + 6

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


class TestPilotingBase:
    """Java's base piloting roll (Entity.getBasePilotingRoll + Mek /
    BipedMek.addEntityBonuses) counts *destroyed* critical slots for the +3
    gyro, +2 hip and +1 actuator terms; a slot hit in the current phase is only
    "hit" until Entity.applyDamage ends the phase, so only its trigger counts
    then. Probes of the 2026-11-26 review on a piloting-5 Hunchback, through
    the live path (the critical applied in the phase, the phase's 20+ damage
    trigger, then _resolve_pending_psrs on replayed dice)."""

    def _resolve(self, game, u, dice):
        game.rng = ReplayRng(dice)
        falls = game._resolve_pending_psrs(u)
        assert game.rng.remaining == 0
        return falls

    def _fail_then_avoid(self, game, u, target):
        # piloting 2d6 one below the target -> fall; direction 0; 5 damage: one
        # group, location 3 + 4 (CT); avoid 6 + 6 passes
        lo = target - 1
        a, b = min(6, lo - 1), lo - min(6, lo - 1)
        falls = self._resolve(game, u, [a, b, 0, 3, 4, 6, 6])
        assert len(falls) == 1
        return falls[0]

    def test_hip_hit_this_phase_counts_as_its_trigger_only(self):
        game = _game(HBK)
        u = game.rl_unit
        u.start_damage_phase()
        _apply_critical_choice(u, Location.RL, "system", "hip")
        u.pending_psrs.append(("20 damage", 1))
        assert u.base_piloting_target() == 5              # hip only hit, not destroyed
        f = self._fail_then_avoid(game, u, 8)             # 5 + 2 + 1 (sim was 10)
        assert (f["psr_target"], f["psr_roll"]) == (8, 7)
        assert f["pilot_avoid_target"] == 8

    def test_first_gyro_hit_this_phase(self):
        game = _game(HBK)
        u = game.rl_unit
        u.start_damage_phase()
        _apply_critical_choice(u, Location.CT, "system", "gyro")
        u.pending_psrs.append(("20 damage", 1))
        f = self._fail_then_avoid(game, u, 9)             # 5 + 3 + 1 (sim was 10)
        assert f["psr_target"] == 9 and f["pilot_avoid_target"] == 9

    def test_hip_hit_and_leg_destroyed_same_phase(self):
        game = _game(HBK)
        u = game.rl_unit
        u.start_damage_phase()
        _apply_critical_choice(u, Location.RL, "system", "hip")
        u.armor[Location.RL] = [0, 0, 1]
        apply_damage(u, Location.RL, 1, rng=ReplayRng([3, 4]))   # critical roll 7: none
        assert u.loc_destroyed[Location.RL]
        assert [d for d, _ in u.pending_psrs] == ["hip actuator hit", "leg destroyed"]
        # automatic (no piloting dice): fall direction 0, CT, avoid 6 + 6 < 12 is false
        falls = self._resolve(game, u, [0, 3, 4, 6, 6])
        assert falls[0]["pilot_avoid_target"] == 12        # 5 + 2 + 5 (sim was 14)
        assert "psr_roll" not in falls[0]

    def test_earlier_phase_gyro_hit(self):
        game = _game(HBK)
        u = game.rl_unit
        _apply_critical_choice(u, Location.CT, "system", "gyro")
        u.pending_psrs = []
        u.start_damage_phase()                            # the next phase: destroyed
        assert u.base_piloting_target() == 8
        u.pending_psrs.append(("20 damage", 1))
        f = self._fail_then_avoid(game, u, 9)             # 5 + 3 + 1 (sim was 7)
        assert f["psr_target"] == 9

    def test_actuators_per_leg(self):
        u = _unit(HBK)
        for crit in ("upper_leg", "lower_leg", "foot"):
            _apply_critical_choice(u, Location.LL, "system", crit)
        assert u.base_piloting_target() == 5              # all hit this phase
        u.start_damage_phase()
        assert u.base_piloting_target() == 8              # +1 each, destroyed
        _apply_critical_choice(u, Location.LL, "system", "hip")
        assert u.base_piloting_target() == 8              # hip hit: not yet
        u.start_damage_phase()
        assert u.base_piloting_target() == 7              # hip +2, the rest of the leg nothing
        _apply_critical_choice(u, Location.RL, "system", "foot")
        u.start_damage_phase()
        assert u.base_piloting_target() == 8

    def test_second_gyro_hit_is_automatic_at_once(self):
        """isGyroDestroyed counts hit slots: the second hit makes the base
        automatic in the same phase (fall with skill + 6)."""
        game = _game(HBK)
        u = game.rl_unit
        _apply_critical_choice(u, Location.CT, "system", "gyro")
        u.start_damage_phase()
        u.pending_psrs = []
        _apply_critical_choice(u, Location.CT, "system", "gyro")
        assert u.base_piloting_target() == AUTOMATIC_FAIL
        falls = self._resolve(game, u, [0, 3, 4, 6, 6])
        assert falls[0]["pilot_avoid_target"] == 11

    def test_every_site_uses_the_same_base(self):
        from megamek_gym.sim.game_psr import psr_base_target
        from megamek_gym.sim.melee import _base_piloting_value
        game = _game(HBK)
        u = game.rl_unit
        _apply_critical_choice(u, Location.CT, "system", "gyro")
        _apply_critical_choice(u, Location.RL, "system", "lower_leg")
        u.start_damage_phase()
        assert (psr_base_target(u) == u.base_piloting_target() == game.piloting_target(u)
                == _base_piloting_value(u) == crew.fall_avoid_target(u, None) == 9)

    def test_leg_blown_off_this_phase_adds_its_hip(self):
        """A critical roll of 12 on a leg blows it off: its slots are
        "missing" at once (getBadCriticalSlots counts them), the location is
        bad only from the next phase. Java trace psr_bare_trebuchet round 1:
        base 5 + 2 (Right Leg Hip Actuator destroyed) with the automatic "leg
        destroyed" trigger, avoid 12."""
        game = _game()
        u = game.rl_unit
        u.start_damage_phase()
        u.armor[Location.RL] = [0, 0, 10]      # no armor: 1 point into the structure
        apply_damage(u, Location.RL, 1, rng=ReplayRng([6, 6]))   # critical roll 12: blown off
        assert u.loc_destroyed[Location.RL] and Location.RL in u.blown_off_this_phase
        assert u.base_piloting_target() == 5 + 2
        falls = self._resolve(game, u, [0, 3, 4, 6, 6])            # automatic: no piloting dice
        assert falls[0]["pilot_avoid_target"] == 5 + 2 + 5
        u.start_damage_phase()
        u.prone = False
        assert u.base_piloting_target() == 5 + 5

    def test_sprint_adds_two(self):
        u = _unit(HBK)
        u.movement_type = "sprint"
        assert u.base_piloting_target() == 7


class TestPilotingRolls:
    # A movement check rolls its 2d6 whatever the target (doSkillCheckInPlace /
    # doSkillCheckWhileMoving, TWGameManager.java:8687-8716, 8839-8877); the
    # end-of-phase rolls of resolvePilotingRolls do not (test_prone_... below,
    # TestFall.test_automatic_base_falls_with_the_base_alone).
    def test_unconscious_cannot_pass(self):
        game = _game()
        u = game.rl_unit
        u.unconscious = True
        game.rng = ReplayRng([6, 6])
        assert game._roll_psr(u, 1) == (False, IMPOSSIBLE, 12)
        assert u.base_piloting_target() == IMPOSSIBLE

    def test_shut_down_fails(self):
        game = _game()
        u = game.rl_unit
        u.shutdown = True
        game.rng = ReplayRng([6, 6])
        assert game._roll_psr(u, 0) == (False, AUTOMATIC_FAIL, 12)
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
        # consciousness 3, 5 pass; ejection 2d6; then the explosion's own
        # damage (100 points, armor skipped): the left torso's critical roll
        # (2: none), the rest inward to the center torso, its roll (2)
        rng = ReplayRng([2, 2, 3, 3, 6, 6, 1, 1, 1, 1])
        _apply_critical_choice(u, u.template.ammo[0].location, "ammo", 0, rng)
        assert u.pilot_hits == 2 and u.crew_ejected and u.destroyed and rng.remaining == 0
        assert u.loc_destroyed[Location.LT] and u.loc_destroyed[Location.CT]

    def test_ejection_miss_by_two_hurts_the_pilot(self):
        u = _unit(HBK)
        # target with no board: 5 + 1 auto - 2 = 4; roll 2 misses by 2 -> 1 hit
        assert crew.ejection_target(u, None) == 4
        # (then the explosion's two critical rolls, left and center torso)
        rng = ReplayRng([2, 2, 3, 3, 1, 1, 6, 6, 1, 1, 1, 1])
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
        # 1st hit awake, 2nd: out; then the left torso's critical roll (2:
        # none) and CASE holds the rest
        rng = ReplayRng([2, 2, 1, 1, 1, 1])
        _apply_critical_choice(u, Location.LT, "ammo", 0, rng)
        assert u.pilot_hits == 2 and u.unconscious and not u.destroyed and not u.crew_ejected
        assert rng.remaining == 0 and not u.loc_destroyed[Location.CT]


class TestHeat:
    def test_destroyed_opponent_rolls_nothing_in_the_heat_phase(self):
        """1 v 2: a destroyed opponent at heat 19+ spends no dice (HeatResolver
        skips a destroyed mek, HeatResolver.java:332-335)."""
        game = Game(rl_unit_name=TBT, opponent_unit_names=[TBT, TBT],
                    rl_start=(8, 8), opp_starts=((8, 10), (3, 3)))
        game.reset(seed=RL_FIRST_SEED)
        dead = game.opp_units[0]
        dead.destroyed = True
        dead.heat = 25
        game.rng = ReplayRng([])
        assert game._resolve_heat() == []
        assert dead.heat == 25 and game.rng.consumed == 0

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
        # PSR 5 + 3 = 8: roll 7 fails; fall dir 0, CT; avoid 6 < 8 -> hit; awake;
        # then the ammo roll at 30 (TN 8) with every bin dry: 1 + 1 fails, nothing
        game.rng = ReplayRng([3, 4, 0, 3, 4, 3, 3, 2, 2, 1, 1])
        effects = check_overheat(u, game.rng, shutdown_psr=psr)
        assert seen == [False] and effects["shutdown"] and u.shutdown and u.prone
        assert u.pilot_hits == 1 and game.rng.remaining == 0
        assert effects["ammo_roll"] == (8, 2) and not effects["ammo_explosion"]

    def test_prone_mek_shuts_down_without_a_psr(self):
        u = _unit()
        u.prone = True
        u.heat = 30
        u.ammo_remaining = [0] * len(u.ammo_remaining)
        calls = []
        rng = ReplayRng([6, 6])                 # the ammo roll, dry bins or not
        check_overheat(u, rng, shutdown_psr=calls.append)
        assert u.shutdown and calls == [] and rng.remaining == 0

    def test_ammo_roll_without_an_explosive_bin(self):
        """HeatResolver.java:814-854 rolls at 19+ before explodeAmmoFromHeat
        looks for a bin: a mek with only dry bins (or none) still uses 2d6."""
        u = _unit(HBK)
        u.heat = 19
        u.ammo_remaining = [0] * len(u.ammo_remaining)
        rng = ReplayRng([6, 6, 1, 1])           # shutdown 12 >= 6; ammo 2 < 4: nothing to explode
        effects = check_overheat(u, rng, may_shut_down=True)
        assert rng.remaining == 0 and effects["ammo_roll"] == (4, 2)
        assert not effects["ammo_explosion"] and not u.destroyed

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
        opp.heat = 24                           # +4 heat
        tn = compute_to_hit(opp, u, w, game.board, game.los_table)
        assert tn - 4 >= 2
        u.unconscious = True
        assert u.immobile
        assert compute_to_hit(opp, u, w, game.board, game.los_table) == tn - 4

    def test_number_below_two_is_kept_and_a_two_hits(self):
        """Java carries and reports the to-hit sum unclamped (0, -2 for
        a running attacker next to a prone immobile mek; ``TargetRoll.getValue``,
        TargetRoll.java:103-105, no floor in ComputeToHit) and the dice are still
        rolled: ``bMissed = roll < toHit`` (WeaponHandler.java:1036), so a 2
        hits. Princess's odds are ``Compute.oddsAbove(n <= 2) = 100``."""
        game = _game()
        u, opp = game.rl_unit, game.opp_unit
        opp.movement_type = "run"
        tns = [compute_to_hit(opp, u, w, game.board, game.los_table)
               for w in opp.template.weapons]
        u.prone = True
        u.unconscious = True
        low = [compute_to_hit(opp, u, w, game.board, game.los_table)
               for w in opp.template.weapons]
        assert [t if t is None else t - 6 for t in tns] == low   # -2 prone adjacent, -4 immobile
        assert any(t is not None and t < 2 for t in low)

        class _Ones:
            def randint(self, a, b):
                return a

            def choice(self, seq):
                return seq[0]

        volley = declare_fire(opp, u, game.board, game.los_table, _Ones())
        assert volley.shots and all(s.roll == 2 for s in volley.shots)
        assert any(s.tn < 2 for s in volley.shots)
        res = resolve_volley(volley, game.board, _Ones())
        assert len(res["hits"]) == len(volley.shots)
        for s, h in zip(volley.shots, res["hits"]):
            assert h["hit"] and h["tn"] == s.tn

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
        """Java's bridge still asks, with the stay alone (with its auto-wake on, T-361,
        with a conscious pilot's moves: it clears the client copy only);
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


class _LowRng:
    """Every die its lowest face, every choice its first item."""
    def __init__(self):
        self.calls = 0

    def randint(self, a, b):
        self.calls += 1
        return a

    def choice(self, items):
        self.calls += 1
        return items[0]

    def random(self):
        self.calls += 1
        return 0.0


class TestGameEnd:
    """Java checks victory only in the END phase (TWPhaseEndManager END ->
    victory(); RLGameRunner ends the episode on the VICTORY phase): after a
    kill in the firing phase the survivor still plays the physical, heat and
    end phases, and the outcome is read from the units left after them."""

    def _killed_in_firing(self, game):
        def fire():
            game.opp_unit.destroyed = True
            return {}, [{}]
        game._resolve_firing = fire

    def test_hot_killer_can_still_blow_up_a_draw(self):
        game = _game()
        u = game.rl_unit
        u.heat = 40                                   # 19+: the ammo roll after the kill
        self._killed_in_firing(game)
        game.rng = _LowRng()
        obs = game.step(0)
        assert game.terminated and obs["game_outcome"] == "DRAW"
        assert u.destroyed and game.rng.calls > 0
        entry = game.round_log[-1]
        assert set(entry["phase_snapshots"]) >= {"post_firing", "post_physical", "post_heat"}
        assert any(e.get("type") == "ammo_explosion" for e in entry["heat_events"])

    def test_cool_killer_wins_after_the_heat_phase(self):
        game = _game()
        game.rl_unit.heat = 0
        self._killed_in_firing(game)
        game.rng = _LowRng()
        obs = game.step(0)
        assert game.terminated and obs["game_outcome"] == "WIN"
        assert "post_heat" in game.round_log[-1]["phase_snapshots"]


class TestWaterEntryRoll:
    """The mid-move water-entry roll is Java's ``Entity.checkWaterMove``: the
    base roll + -1 for depth 1 (0 depth 2, +1 deeper), Entity.java:8623-8633;
    the sim rolled it at the base alone (former backlog row "Piloting-roll targets per
    trigger" item 2)."""

    def test_depth_one_is_minus_one(self):
        from megamek_gym.sim.movement import enumerate_moves
        from tools.analysis.princess_start_hexes import load_board
        board, _, _ = load_board("Map Set 6/16x17 BattleForce 2")
        game = Game(rl_unit_name=HBK, opponent_unit_names=HBK, rl_start=(5, 11),
                    opp_starts=((12, 2),), board=board)
        game.reset(seed=RL_FIRST_SEED)
        u = game.rl_unit
        # facing the water (5, 12): a walk (3 MP); at another facing the step is a
        # run after a turn, which Java refuses (MoveStep.java:2329-2338)
        u.x, u.y, u.facing = 5, 11, 3
        moves = enumerate_moves(u, game.board, game.opp_unit)
        wet = [m for m in moves if game.board.water_depth(m["dest_x"], m["dest_y"]) == 1
               and len(m.get("path", ())) == 1 and not m.get("is_jump")]
        assert wet, "no one-hex walk into depth-1 water from (5, 11)"
        game.rng = ReplayRng([1, 3])                     # 4 >= 5 - 1: passes
        assert game._resolve_movement_psrs(u, wet[0], None) is None
        assert game.rng.remaining == 0
        # 3 < 4: falls (CT; its breach roll 1+1 holds; avoid 12)
        # (hull breach, 2026-11-29: a fall into water makes every location wet, so the group's location rolls for a breach before the pilot's roll: 1+1, holds)
        game.rng = ReplayRng([1, 2, 0, 3, 4, 1, 1, 6, 6])
        info = game._resolve_movement_psrs(u, wet[0], None)
        assert info["psr_target"] == 4 and info["pilot_avoid_target"] == 4


class TestHeatPhaseDamageMarks:
    """Java prepares the END phase with resetEntityPhase before the heat
    (TWPhasePreparationManager END, TWGameManager.resetEntityPhase ->
    entity.applyDamage(), damageThisPhase = 0): what the physical phase hit is
    destroyed when the heat phase rolls. Review probe: a hip hit by a kick,
    then a heat shutdown: the reactor-shutdown roll is 5 + 2 (hip) + 3 = 10 in
    Java; the sim rolled it at 8 with the hip still "hit this phase"."""

    def test_reactor_shutdown_roll_counts_a_hip_hit_in_the_physical_phase(self):
        game = _game(HBK)
        u = game.rl_unit
        game.opp_unit.heat = 0
        u.start_damage_phase()                        # the physical phase
        _apply_critical_choice(u, Location.RL, "system", "hip")
        assert u.hip_hit_this_phase[0] and u.base_piloting_target() == 5
        u.pending_psrs = []                           # its roll made (and passed) at the phase's end
        u.heat = 14 + u.heat_capacity                 # 14 after dissipation
        u.ammo_remaining = [0] * len(u.ammo_remaining)
        u.movement_type = "none"
        # shutdown 2 < 4; reactor PSR 9 < 10 falls; direction 0; CT; avoid 12 >= 10
        game.rng = ReplayRng([1, 1, 4, 5, 0, 3, 4, 6, 6])
        events = game._resolve_heat()
        assert game.rng.remaining == 0
        shut = next(e for e in events if e["type"] == "shutdown")
        fall = shut["falls"][0]
        assert (fall["psr_target"], fall["psr_roll"]) == (10, 9)
        assert fall["pilot_avoid_target"] == 10 and u.pilot_hits == 0

    def test_marks_are_applied_before_the_heat(self):
        game = _game(HBK)
        seen = []
        real = game._resolve_end_phase
        u = game.rl_unit
        u.start_damage_phase()
        u.damage_this_phase = 25
        u.locs_lost_this_phase.add(Location.LA)
        u.crit_locs_this_phase.add(Location.RT)
        u.gyro_hits, u.gyro_hits_this_phase = 1, 1
        u.heat = game.opp_unit.heat = 0
        u.movement_type = game.opp_unit.movement_type = "none"

        def end():
            seen.append((u.damage_this_phase, set(u.locs_lost_this_phase),
                         set(u.crit_locs_this_phase), u.gyro_hits_this_phase))
            return real()
        game._resolve_end_phase = end
        game.rng = ReplayRng([])
        game._resolve_heat()
        assert seen == [(0, set(), set(), 0)] and u.base_piloting_target() == 5 + 3


class TestAutomaticMovementChecks:
    """Java's movement checks roll the dice whatever the target
    (doSkillCheckInPlace / doSkillCheckWhileMoving, TWGameManager.java:
    8687-8716 and 8839-8877: only an automatic success, or a prone mek in
    place, skips Crew.rollPilotingSkill), so an automatic failure consumes
    2d6 and fails. The getting-up check (MovePathHandler.java:2062-2075) and
    the landing check (:776-779) go through doSkillCheckInPlace."""

    def test_stand_up_on_an_automatic_target_rolls_and_falls(self):
        game = _game()
        u = game.rl_unit
        u.prone = True
        u.crew_dead = True                             # base AUTOMATIC_FAIL (Entity.java:7880-7884)
        move = {"dest_x": u.x, "dest_y": u.y, "facing": u.facing}
        game.rng = ReplayRng([6, 6, 0, 3, 4, 6, 6])    # 12 fails; fall: direction, CT, avoid
        info = game._stand_up(u, move, None)
        assert game.rng.remaining == 0
        assert info["standup_falls"][0]["psr_target"] == AUTOMATIC_FAIL
        assert info["standup_falls"][0]["psr_roll"] == 12 and not info["stood_up"]

    def test_landing_roll_on_an_automatic_target_rolls_and_falls(self):
        game = _game()
        u = game.rl_unit
        u.gyro_hits = 2                                # destroyed gyro, standing: AUTOMATIC_FAIL
        game.rng = ReplayRng([6, 6, 0, 3, 4, 6, 6])    # 12 fails; direction, CT; avoid 12 >= 5 + 6
        info = game._resolve_jump_landing_psr(u)
        assert game.rng.remaining == 0
        assert (info["psr_target"], info["psr_roll"]) == (AUTOMATIC_FAIL, 12) and u.prone


class TestPathfinderBase:
    """The legal moves' success probability starts from Java's base piloting
    roll: the water-entry check is ``Entity.checkWaterMove`` = getBasePilotingRoll
    + the depth modifier (Entity.java:8623-8657, via SharedUtility.doPSRCheck
    :341), so earlier-phase gyro / hip / actuator slots and the Preta's small
    cockpit count in the RL list's 0.3 filter (RLBotClient
    .getMovePathSuccessProbability) and Princess's 0.75. The probability is
    Java's ``Compute.oddsAbove`` table (91.6 %, not 33/36). The pathfinder used
    the bare skill."""

    @staticmethod
    def _one_hex_wet(unit_name, setup=lambda u: None):
        from tools.analysis.princess_start_hexes import load_board
        board, _, _ = load_board("Map Set 6/16x17 BattleForce 2")
        game = Game(rl_unit_name=unit_name, opponent_unit_names=unit_name, rl_start=(5, 11),
                    opp_starts=((12, 2),), board=board)
        game.reset(seed=RL_FIRST_SEED)
        u = game.rl_unit
        u.x, u.y, u.facing = 5, 11, 3          # facing the water (5, 12): a walk
        setup(u)
        moves = enumerate_moves(u, game.board, game.opp_unit)
        wet = [m for m in moves if game.board.water_depth(m["dest_x"], m["dest_y"]) == 1
               and len(m.get("path", ())) == 1 and not m.get("is_jump")]
        assert wet
        return u, {round(m["success_probability"], 6) for m in wet}

    def test_pristine(self):
        u, probs = self._one_hex_wet(HBK)
        assert u.base_piloting_target() == 5 and probs == {0.916}

    def test_earlier_gyro_hit(self):
        """Base 8: the water step at 7 (58.3 %). At the start facing 1 the
        one-hex wet paths from (5, 11) turn first and cost 5-6 MP > walk 4:
        runs into water past walk MP after a turn, illegal since 2026-12-01
        (the amnesty is the path's first step only, MoveStep.java:824-840 /
        2329-2338), so none is listed, pristine or not. Dry runs carry the
        running-with-damage roll at 8 (41.6 %, checkRunningWithDamage,
        SharedUtility.java:599-601), dry walks none. The wet run with both
        rolls at a legal facing: ``test_earlier_gyro_hit_wet_run``."""
        from tools.analysis.princess_start_hexes import load_board
        board, _, _ = load_board("Map Set 6/16x17 BattleForce 2")
        game = Game(rl_unit_name=HBK, opponent_unit_names=HBK, rl_start=(5, 11),
                    opp_starts=((12, 2),), board=board)
        game.reset(seed=RL_FIRST_SEED)
        u = game.rl_unit
        u.x, u.y = 5, 11
        u.gyro_hits = 1                                # destroyed in an earlier phase
        assert u.base_piloting_target() == 8
        moves = enumerate_moves(u, game.board, game.opp_unit)
        wet = [m for m in moves if game.board.water_depth(m["dest_x"], m["dest_y"]) == 1]
        assert wet == []
        dry_runs = {round(m["success_probability"], 6) for m in moves
                    if m["mp_used"] > u.walk_mp and not m.get("is_jump") and not any(
                        game.board.water_depth(x, y) for x, y in m["path"])}
        dry_walks = {round(m["success_probability"], 6) for m in moves
                     if m["mp_used"] <= u.walk_mp and not any(
                         game.board.water_depth(x, y) for x, y in m["path"])}
        assert dry_runs == {0.416} and dry_walks == {1.0}
        u.gyro_hits = 0
        legal = enumerate_moves(u, game.board, game.opp_unit)
        # pristine, at this facing: no one-hex wet path either -- a turn then the
        # step into water past walk MP is a run into water, illegal (the amnesty is
        # the path's first step only, MoveStep.java:824-840 / 2329-2338; 2026-12-01)
        assert not [m for m in legal if game.board.water_depth(m["dest_x"], m["dest_y"]) == 1
                    and len(m["path"]) == 1]
        u.facing = 3                                   # facing the water: a walk
        legal = enumerate_moves(u, game.board, game.opp_unit)
        assert {round(m["success_probability"], 6) for m in legal
                if game.board.water_depth(m["dest_x"], m["dest_y"]) == 1
                and len(m["path"]) == 1} == {0.916}

    def test_earlier_gyro_hit_wet_run(self):
        """The water roll and the running-with-damage roll on one legal path:
        heat 10 takes the Hunchback's walk MP to 2, so the forward step into
        the water at the start facing (3 MP) is a run under the first-step
        amnesty (MoveStep.java:2329-2338). Pristine: the water roll alone
        (91.6 %), listed as a run; gyro hit: 58.3 % x 41.6 % = 0.2425 < 0.3,
        dropped by the RL list's filter (RLBotClient
        .getMovePathSuccessProbability)."""
        def hot(u):
            u.heat = 10
        u, probs = self._one_hex_wet(HBK, hot)
        assert (u.walk_mp, u.base_piloting_target()) == (2, 5) and probs == {0.916}
        from tools.analysis.princess_start_hexes import load_board
        board, _, _ = load_board("Map Set 6/16x17 BattleForce 2")
        game = Game(rl_unit_name=HBK, opponent_unit_names=HBK, rl_start=(5, 11),
                    opp_starts=((12, 2),), board=board)
        game.reset(seed=RL_FIRST_SEED)
        u = game.rl_unit
        u.x, u.y, u.facing = 5, 11, 3
        u.heat = 10
        moves = enumerate_moves(u, game.board, game.opp_unit)
        wet = [m for m in moves if game.board.water_depth(m["dest_x"], m["dest_y"]) == 1]
        assert [(m["mp_used"], len(m["path"])) for m in wet] == [(3, 1)]
        u.gyro_hits = 1
        assert u.base_piloting_target() == 8
        moves = enumerate_moves(u, game.board, game.opp_unit)
        assert not [m for m in moves if game.board.water_depth(m["dest_x"], m["dest_y"]) == 1]

    def test_earlier_actuator_hit(self):
        def foot(u):
            u.leg_actuator_hits = [1, 0]
        u, probs = self._one_hex_wet(HBK, foot)
        assert u.base_piloting_target() == 6 and probs == {0.833}

    def test_preta_small_cockpit(self):
        u, probs = self._one_hex_wet(PRETA)
        assert u.base_piloting_target() == u.template.piloting + 1
        from megamek_gym.sim.movement import _psr_success_prob
        assert probs == {round(_psr_success_prob(u.template.piloting), 6)}

    def test_automatic_base_is_zero(self):
        from megamek_gym.sim.movement import _PSR_PROBS, water_psr_modifier
        assert _PSR_PROBS.get(AUTOMATIC_FAIL + water_psr_modifier(1), 0.0) == 0.0
        assert _PSR_PROBS.get(IMPOSSIBLE + water_psr_modifier(3), 0.0) == 0.0
        assert _PSR_PROBS[1] == 1.0 and _PSR_PROBS[-3] == 1.0
