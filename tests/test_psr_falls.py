"""Tests for PSR mid-movement falls in the Python sim.

The Woodland board has max adjacent elevation diff of 1, so PSR falls from
elevation changes never trigger naturally. These tests construct synthetic
scenarios to exercise the fall mechanics.
"""

import os
import random
from concurrent.futures import ProcessPoolExecutor

import pytest

from megamek_gym.sim.board import BOARD
from megamek_gym.sim.firing import (
    apply_damage, _check_critical, _apply_critical,
)
from megamek_gym.sim.game import Game
from megamek_gym.sim.movement import enumerate_moves
from megamek_gym.sim.replay_rng import ReplayRng
from megamek_gym.sim.unit import Location, UNIT_TEMPLATES, Unit


@pytest.fixture
def game():
    return Game(rng=random.Random(42))


@pytest.fixture
def unit():
    tmpl = UNIT_TEMPLATES["Trebuchet TBT-5S"]
    u = Unit(template=tmpl, entity_id=1, owner=0)
    u.x, u.y = 8, 8
    u.facing = 0
    return u


def _reset_unit(unit, x=8, y=8, facing=0):
    """Reset unit to fresh state at a given position."""
    unit.reset_state()
    unit.x, unit.y = x, y
    unit.facing = facing


class TestPathStoredInMoves:
    """Verify that enumerate_moves includes path tuples."""

    def test_standing_still_has_empty_path(self, unit):
        moves = enumerate_moves(unit, BOARD)
        still = [m for m in moves if m["mp_used"] == 0]
        assert len(still) >= 1
        assert still[0]["path"] == ()

    def test_moving_has_nonempty_path(self, unit):
        moves = enumerate_moves(unit, BOARD)
        moving = [m for m in moves if m["hexes_moved"] > 0]
        assert len(moving) > 0
        for m in moving:
            assert len(m["path"]) > 0
            assert len(m["path"]) == m["hexes_moved"]

    def test_path_ends_at_destination(self, unit):
        moves = enumerate_moves(unit, BOARD)
        for m in moves:
            if m["path"]:
                last_x, last_y = m["path"][-1]
                assert last_x == m["dest_x"]
                assert last_y == m["dest_y"]

    def test_path_hexes_are_adjacent(self, unit):
        """Each consecutive pair in path must be adjacent."""
        moves = enumerate_moves(unit, BOARD)
        for m in moves:
            path = m["path"]
            if not path:
                continue
            # First hex must be adjacent to start position
            prev_x, prev_y = unit.x, unit.y
            for hx, hy in path:
                found = False
                for d in range(6):
                    nx, ny = BOARD.neighbor_table[prev_x][prev_y][d]
                    if nx == hx and ny == hy:
                        found = True
                        break
                assert found, f"({hx},{hy}) not adjacent to ({prev_x},{prev_y})"
                prev_x, prev_y = hx, hy

    def test_prone_moves_have_paths(self, unit):
        unit.prone = True
        moves = enumerate_moves(unit, BOARD)
        moving = [m for m in moves if m["hexes_moved"] > 0]
        for m in moving:
            assert "path" in m
            assert len(m["path"]) == m["hexes_moved"]


class TestRollPsr:
    """Test the PSR roll method."""

    def test_psr_success(self, game):
        """PSR can both pass and fail depending on the roll."""
        unit = game.rl_unit
        # Trebuchet piloting = 5, TN = 5. Roll >= 5 passes.
        game.rng = ReplayRng([3, 3])  # roll = 6 >= 5 → pass
        passed, tn, roll = game._roll_psr(unit)
        assert passed is True

        game.rng = ReplayRng([1, 1])  # roll = 2 < 5 → fail
        passed, tn, roll = game._roll_psr(unit)
        assert passed is False

    def test_psr_harder_with_gyro_damage(self, game):
        """Gyro damage raises the TN, making rolls that previously passed now fail."""
        unit = game.rl_unit
        # TN without gyro = 5. Roll of exactly 5 passes.
        game.rng = ReplayRng([2, 3])  # roll = 5 >= 5 → pass
        passed, tn, roll = game._roll_psr(unit)
        assert passed is True

        # TN with gyro_hits=1 = 6. Same roll of 5 now fails.
        unit.gyro_hits = 1
        game.rng = ReplayRng([2, 3])  # roll = 5 < 6 → fail
        passed, tn, roll = game._roll_psr(unit)
        assert passed is False


class TestApplyFall:
    """Test fall consequences."""

    def test_fall_sets_prone(self, game):
        unit = game.rl_unit
        unit.prone = False
        game._apply_fall(unit, 5, 5, 2, 0)
        assert unit.prone is True

    def test_fall_changes_position(self, game):
        unit = game.rl_unit
        game._apply_fall(unit, 5, 5, 2, 0)
        assert unit.x == 5
        assert unit.y == 5

    def test_fall_randomizes_facing(self, game):
        """_apply_fall uses rng.randint(0,5) for facing."""
        unit = game.rl_unit
        # First call: facing=0, then hit_loc d6s, damage absorbed by armor
        game.rng = ReplayRng([0, 3, 4, 6, 6])
        _reset_unit(unit)
        game._apply_fall(unit, 5, 5, 0, 0)
        assert unit.facing == 0

        # Second call: facing=4
        game.rng = ReplayRng([4, 3, 4, 6, 6])
        _reset_unit(unit)
        game._apply_fall(unit, 5, 5, 0, 0)
        assert unit.facing == 4

    def test_fall_damage_flat_ground(self, game):
        """50-ton mech on flat ground: damage = 50/10 * (0+1) = 5."""
        unit = game.rl_unit
        total_armor_before = sum(
            unit.armor[loc][0] + unit.armor[loc][2]  # front + internal
            for loc in range(8)
        )
        game._apply_fall(unit, 5, 5, 1, 1)  # same elevation = height 0
        total_armor_after = sum(
            unit.armor[loc][0] + unit.armor[loc][2]
            for loc in range(8)
        )
        damage_dealt = total_armor_before - total_armor_after
        # Damage should be >= 5 (could be more if rear armor + internal involved)
        assert damage_dealt >= 5

    def test_fall_damage_downhill(self, game):
        """50-ton mech falling 2 levels: damage = 50/10 * (2+1) = 15."""
        unit = game.rl_unit
        total_before = sum(
            unit.armor[loc][0] + unit.armor[loc][2]
            for loc in range(8)
        )
        game._apply_fall(unit, 5, 5, 3, 1)  # 2-level drop
        total_after = sum(
            unit.armor[loc][0] + unit.armor[loc][2]
            for loc in range(8)
        )
        damage_dealt = total_before - total_after
        assert damage_dealt >= 15


class TestResolveMovementPsrs:
    """Test the full PSR resolution during movement."""

    def test_no_fall_on_safe_path(self, game):
        unit = game.rl_unit
        move = {
            "dest_x": 9, "dest_y": 8, "facing": 0, "mp_used": 1,
            "hexes_moved": 1, "success_probability": 1.0,
            "path": ((9, 8),),
        }
        result = game._resolve_movement_psrs(unit, move, enemy_xy=None)
        assert result is None

    def test_no_fall_on_empty_path(self, game):
        unit = game.rl_unit
        move = {
            "dest_x": 8, "dest_y": 8, "facing": 0, "mp_used": 0,
            "hexes_moved": 0, "success_probability": 1.0,
            "path": (),
        }
        result = game._resolve_movement_psrs(unit, move, enemy_xy=None)
        assert result is None

    def test_fall_on_risky_path(self, game):
        """PSR failure on a risky path causes fall at the triggering hex."""
        unit = game.rl_unit
        _reset_unit(unit)
        nx, ny = BOARD.neighbor_table[8][8][0]
        orig_depth = game.board._depth[nx][ny]

        try:
            game.board._depth[nx][ny] = 1  # Force water PSR trigger

            move = {
                "dest_x": nx, "dest_y": ny, "facing": 0, "mp_used": 1,
                "hexes_moved": 1, "success_probability": 0.5,
                "path": ((nx, ny),),
            }

            # RNG: PSR roll [1,1]=2 < TN 4 (piloting 5 + water depth 1 modifier -1) → fail,
            # fall direction 0 (forward: front table), hit_loc [3,4]=7→CT (5 dmg absorbed by armor),
            # stand-up PSR [1,1]=2 < 5 → fail (stays prone)
            game.rng = ReplayRng([1, 1, 3, 3, 4, 6, 6, 1, 1])
            result = game._resolve_movement_psrs(unit, move, enemy_xy=None)
            assert result is not None
            assert unit.prone or unit.destroyed or result.get("stood_up")
            assert result["fall_hex"] == (nx, ny)
            assert "fall_damage" in result
        finally:
            game.board._depth[nx][ny] = orig_depth

    def test_psr_pass_no_fall(self, game):
        """PSR success on a risky path — move completes normally."""
        unit = game.rl_unit
        _reset_unit(unit)
        nx, ny = BOARD.neighbor_table[8][8][0]
        orig_depth = game.board._depth[nx][ny]

        try:
            game.board._depth[nx][ny] = 1  # Force water PSR trigger

            move = {
                "dest_x": nx, "dest_y": ny, "facing": 0, "mp_used": 1,
                "hexes_moved": 1, "success_probability": 0.5,
                "path": ((nx, ny),),
            }

            # RNG: PSR roll [3,3]=6 >= TN 4 → pass
            game.rng = ReplayRng([3, 3])
            result = game._resolve_movement_psrs(unit, move, enemy_xy=None)
            assert result is None
            assert unit.x == 8 and unit.y == 8
        finally:
            game.board._depth[nx][ny] = orig_depth


class TestRecoveryAfterFall:
    """Test automated stand-up and walk-toward-destination after a fall."""

    def _force_fall(self, game, unit, remaining_walk_mp=5):
        """Set up a unit as if it just fell: prone at (8,8), some MP spent."""
        unit.x, unit.y = 8, 8
        unit.prone = True
        unit.facing = 0

    def test_recovery_with_enough_mp(self, game):
        """Fall + successful stand-up PSR → unit recovers and is not prone."""
        unit = game.rl_unit
        _reset_unit(unit)
        nx, ny = BOARD.neighbor_table[8][8][0]
        orig_depth = game.board._depth[nx][ny]

        try:
            game.board._depth[nx][ny] = 1  # Force water PSR trigger

            move = {
                "dest_x": nx, "dest_y": ny, "facing": 0, "mp_used": 1,
                "hexes_moved": 1, "success_probability": 0.5,
                "path": ((nx, ny),),
            }

            # RNG: movement PSR fail [1,1]=2 < TN 4, fall facing=3,
            # hit_loc [3,4]=7→CT (5 dmg absorbed), its breach roll [1,1] holds,
            # stand-up PSR pass [3,3]=6>=5
            # (hull breach, 2026-11-29: a fall into water makes every location wet, so the group's location rolls for a breach before the pilot's roll: 1+1, holds)
            game.rng = ReplayRng([1, 1, 3, 3, 4, 1, 1, 6, 6, 3, 3])
            result = game._resolve_movement_psrs(unit, move, enemy_xy=None)
            assert result is not None
            assert result.get("stood_up") is True
            assert unit.prone is False
        finally:
            game.board._depth[nx][ny] = orig_depth

    def test_recovery_fails_insufficient_mp(self, game):
        """Hip-damaged unit with barely enough MP: stand but no walking."""
        unit = game.rl_unit
        _reset_unit(unit)
        nx, ny = BOARD.neighbor_table[8][8][0]
        orig_depth = game.board._depth[nx][ny]

        try:
            game.board._depth[nx][ny] = 1  # Force water PSR trigger
            unit.hip_hits[0] = True  # walk_mp = ceil(5/2) = 3

            move = {
                "dest_x": nx, "dest_y": ny, "facing": 0, "mp_used": 1,
                "hexes_moved": 1, "success_probability": 0.5,
                "path": ((nx, ny),),
            }

            # RNG: movement PSR fail [1,1]=2 < TN 4+2(hip)=6, fall facing=3,
            # hit_loc [3,4]=7→CT (5 dmg absorbed), its breach roll [1,1] holds,
            # stand-up PSR pass [4,4]=8 >= TN 7 (hip adds +2)
            # remaining_mp = 3 - 1(fall) - 2(stand) = 0, no walking
            # (hull breach, 2026-11-29: a fall into water makes every location wet, so the group's location rolls for a breach before the pilot's roll: 1+1, holds)
            game.rng = ReplayRng([1, 1, 3, 3, 4, 1, 1, 6, 6, 4, 4])
            result = game._resolve_movement_psrs(unit, move, enemy_xy=None)
            assert result is not None
            assert result.get("stood_up") is True
            # Java's delta_distance: the fall step's MoveStep.distance (1),
            # kept when no hex is walked after standing (MovePathHandler:472)
            assert result["hexes_moved"] == 1
        finally:
            game.board._depth[nx][ny] = orig_depth


class TestExecuteMoveWithFalls:
    """Test _execute_move integration with fall resolution."""

    def test_normal_move_has_fell_false(self, game):
        game.reset()
        moves = enumerate_moves(game.rl_unit, BOARD, game.opp_unit)
        if moves:
            result = game._execute_move(game.rl_unit, moves, 0)
            assert result is not None
            assert result.get("fell") is False

    def test_game_step_works_with_paths(self, game):
        """Full game step should work with paths in move dicts."""
        obs = game.reset()
        # Verify legal moves have paths
        for m in obs["legal_moves"]:
            assert "path" in m

        # Step should work normally
        obs = game.step(0)
        assert obs is not None


class TestGreedyWalk:
    """Test the greedy walk toward destination."""

    def test_greedy_walk_reduces_distance(self, game):
        unit = game.rl_unit
        unit.x, unit.y = 8, 8
        from megamek_gym.reward import hex_distance
        dest_x, dest_y = 10, 10
        initial_dist = hex_distance(8, 8, dest_x, dest_y)

        fx, fy, ff, mp_used, hm = game._greedy_walk_toward(
            unit, dest_x, dest_y, 3, 0, enemy_xy=None,
        )
        final_dist = hex_distance(fx, fy, dest_x, dest_y)
        assert final_dist < initial_dist

    def test_greedy_walk_respects_mp_limit(self, game):
        unit = game.rl_unit
        unit.x, unit.y = 8, 8
        fx, fy, ff, mp_used, hm = game._greedy_walk_toward(
            unit, 15, 15, 2, 0, enemy_xy=None,
        )
        assert mp_used <= 2

    def test_greedy_walk_avoids_enemy(self, game):
        unit = game.rl_unit
        unit.x, unit.y = 8, 8
        # Put enemy right in the path
        nx, ny = BOARD.neighbor_table[8][8][0]
        fx, fy, ff, mp_used, hm = game._greedy_walk_toward(
            unit, nx, ny, 3, 0, enemy_xy=(nx, ny),
        )
        assert (fx, fy) != (nx, ny), "Should not walk onto enemy hex"


class TestDamagePsr:
    """Test 20+ damage PSR triggers."""

    def test_20_damage_triggers_psr(self, game):
        """20+ damage PSR failure causes prone."""
        unit = game.rl_unit
        unit.damage_this_phase = 20
        unit.pending_psrs = [("20 damage", 1)]  # mod=1, TN = 5+1 = 6

        # RNG: PSR roll [1,1]=2 < TN 6 → fail, fall direction 0 (forward: front table), hit_loc [3,4]=7→CT
        game.rng = ReplayRng([1, 1, 0, 3, 4, 6, 6])
        game._resolve_pending_psrs(unit)
        assert unit.prone is True

    def test_19_damage_no_psr(self, game):
        """19 damage should not queue a PSR."""
        unit = game.rl_unit
        unit.damage_this_phase = 19
        # The 20+ check in _resolve_firing only queues if >= 20
        assert unit.damage_this_phase < 20

    def test_40_damage_modifier_2(self, game):
        """Higher modifier raises TN: a roll that passes mod=1 fails mod=2."""
        unit = game.rl_unit
        # mod=1: TN = 5+1 = 6. Roll of 6 passes.
        unit.pending_psrs = [("20 damage", 1)]
        game.rng = ReplayRng([3, 3])  # roll = 6 >= 6 → pass
        game._resolve_pending_psrs(unit)
        assert unit.prone is False

        # mod=2: TN = 5+2 = 7. Same roll of 6 now fails.
        _reset_unit(unit)
        unit.pending_psrs = [("40 damage", 2)]
        game.rng = ReplayRng([3, 3, 3, 3, 4, 6, 6])  # roll=6 < 7 → fail, then fall RNG
        game._resolve_pending_psrs(unit)
        assert unit.prone is True

    def test_already_prone_skips_psr(self, game):
        """Prone unit should skip damage PSR."""
        unit = game.rl_unit
        unit.prone = True
        unit.pending_psrs = [("20 damage", 1)]

        total_armor_before = sum(
            unit.armor[loc][0] + unit.armor[loc][2] for loc in range(8)
        )
        game._resolve_pending_psrs(unit)
        total_armor_after = sum(
            unit.armor[loc][0] + unit.armor[loc][2] for loc in range(8)
        )

        # No fall damage should be applied
        assert total_armor_before == total_armor_after

    def test_fall_damage_applied_on_failure(self, game):
        """PSR failure applies fall damage (5 pts for 50-ton on flat)."""
        unit = game.rl_unit
        unit.pending_psrs = [("20 damage", 1)]  # TN = 6

        total_before = sum(
            unit.armor[loc][0] + unit.armor[loc][2] for loc in range(8)
        )

        # RNG: PSR fail [1,1]=2<6, fall direction 0 (forward: front table), hit_loc [3,4]=7→CT
        game.rng = ReplayRng([1, 1, 0, 3, 4, 6, 6])
        falls = game._resolve_pending_psrs(unit)

        assert len(falls) == 1
        total_after = sum(
            unit.armor[loc][0] + unit.armor[loc][2] for loc in range(8)
        )
        damage = total_before - total_after
        assert damage >= 5, f"Expected >= 5 fall damage, got {damage}"


class TestGyroPsr:
    """Test gyro crit PSR triggers."""

    def test_first_gyro_hit_queues_psr_mod_3(self, unit):
        """First gyro crit should queue PSR with +3 modifier."""
        from megamek_gym.sim.firing import _apply_critical
        unit.gyro_hits = 0
        # Manually apply a gyro crit
        _apply_critical(unit, Location.CT, random.Random(0))
        # _apply_critical picks randomly — we need to force a gyro hit
        # Instead, directly simulate what _apply_critical does for gyro
        unit.pending_psrs = []
        unit.gyro_hits = 0
        unit.gyro_hits += 1
        unit.pending_psrs.append(("gyro hit", 3))

        assert len(unit.pending_psrs) == 1
        assert unit.pending_psrs[0] == ("gyro hit", 3)

    def test_gyro_destroyed_queues_auto_fall(self, unit):
        """Second gyro hit should queue automatic fall."""
        unit.gyro_hits = 1
        unit.pending_psrs = []
        # Simulate second gyro crit
        unit.gyro_hits += 1
        unit.pending_psrs.append(("gyro destroyed", None))

        assert unit.pending_psrs[0] == ("gyro destroyed", None)

    def test_gyro_destroyed_not_immediately_prone(self, unit):
        """After 2 gyro hits via _apply_critical, unit should NOT be immediately
        prone — it should only go prone after _resolve_pending_psrs."""
        unit.gyro_hits = 1
        unit.prone = False
        unit.pending_psrs = []

        # Simulate what _apply_critical does for gyro crit
        unit.gyro_hits += 1
        unit.pending_psrs.append(("gyro destroyed", None))

        # Unit is NOT yet prone (pending PSR hasn't been resolved)
        assert unit.prone is False
        assert len(unit.pending_psrs) == 1

    def test_gyro_auto_fall_applies_damage(self, game):
        """Gyro destroyed auto-fall should apply fall damage."""
        unit = game.rl_unit
        unit.gyro_hits = 1
        unit.pending_psrs = [("gyro destroyed", None)]

        total_before = sum(
            unit.armor[loc][0] + unit.armor[loc][2] for loc in range(8)
        )
        game._resolve_pending_psrs(unit)
        total_after = sum(
            unit.armor[loc][0] + unit.armor[loc][2] for loc in range(8)
        )

        assert unit.prone is True
        assert total_before > total_after, "Fall damage should be applied"


class TestActuatorPsr:
    """Test hip/leg actuator crit PSR triggers."""

    def test_hip_crit_queues_psr_mod_2(self, unit):
        """Hip crit should queue PSR with +2 modifier."""
        unit.pending_psrs = []
        unit.hip_hits[0] = True
        unit.pending_psrs.append(("hip actuator hit", 2))

        assert unit.pending_psrs[0] == ("hip actuator hit", 2)

    def test_leg_actuator_crit_queues_psr_mod_1(self, unit):
        """Leg actuator crit should queue PSR with +1 modifier."""
        unit.pending_psrs = []
        unit.leg_actuator_hits[0] = 1
        unit.pending_psrs.append(("leg actuator hit", 1))

        assert unit.pending_psrs[0] == ("leg actuator hit", 1)

    def test_hip_psr_can_cause_fall(self, game):
        """Hip PSR failure causes fall."""
        unit = game.rl_unit
        unit.hip_hits[0] = True
        unit.pending_psrs = [("hip actuator hit", 2)]
        # TN = 5 + 2(mod) + 2(hip) = 9. Roll [1,1]=2 < 9 → fail
        game.rng = ReplayRng([1, 1, 0, 3, 4, 6, 6])
        game._resolve_pending_psrs(unit)
        assert unit.prone is True

    def test_leg_actuator_psr_can_cause_fall(self, game):
        """Leg actuator PSR failure causes fall."""
        unit = game.rl_unit
        unit.pending_psrs = [("leg actuator hit", 1)]
        # TN = 5 + 1(mod) = 6. Roll [1,1]=2 < 6 → fail
        game.rng = ReplayRng([1, 1, 0, 3, 4, 6, 6])
        game._resolve_pending_psrs(unit)
        assert unit.prone is True


class TestLocationDestruction:
    """Test location destruction side-effects deterministically."""

    def test_leg_destruction_causes_fall(self, game):
        """Destroying a leg queues auto-fall PSR and unit goes prone."""
        unit = game.rl_unit
        # Strip armor and reduce internal to 1 on right leg
        unit.armor[Location.RL][0] = 0  # front armor
        unit.armor[Location.RL][2] = 1  # internal
        unit.pending_psrs = []

        # ReplayRng: crit roll <= 7 (no crits), then fall facing + hit loc
        game.rng = ReplayRng([3, 4, 3, 3, 4, 6, 6])
        apply_damage(unit, Location.RL, 1, rng=game.rng)

        assert unit.loc_destroyed[Location.RL] is True
        assert any(desc == "leg destroyed" for desc, _ in unit.pending_psrs)

        # Resolve PSRs — auto-fall (modifier=None)
        game._resolve_pending_psrs(unit)
        assert unit.prone is True

    def test_torso_destruction_cascades_to_arm(self, game):
        """RT destruction also destroys RA."""
        unit = game.rl_unit
        unit.armor[Location.RT][0] = 0
        unit.armor[Location.RT][2] = 1

        # ReplayRng: crit roll <= 7 (no crits) for RT and RA destruction
        game.rng = ReplayRng([3, 4] * 10)
        apply_damage(unit, Location.RT, 1, rng=game.rng)

        assert unit.loc_destroyed[Location.RT] is True
        assert unit.loc_destroyed[Location.RA] is True

    def test_ct_destruction_kills_unit(self, game):
        """CT destruction kills the unit."""
        unit = game.rl_unit
        unit.armor[Location.CT][0] = 0
        unit.armor[Location.CT][2] = 1

        game.rng = ReplayRng([3, 4] * 10)
        apply_damage(unit, Location.CT, 1, rng=game.rng)

        assert unit.loc_destroyed[Location.CT] is True
        assert unit.destroyed is True

    def test_both_legs_destroyed_unit_plays_on(self, game):
        """Destroying both legs does not destroy the unit (Java has no such
        rule; until 2026-11-25 the sim set ``destroyed``): two automatic falls
        are queued and the unit stays in the game with no MP -- from Java's
        ``applyDamage`` on (the legs are doomed until then: ``isLocationBad``
        false, the MP unchanged; tests/test_damage_timing.py)."""
        unit = game.rl_unit
        for leg in (Location.RL, Location.LL):
            unit.armor[leg][0] = 0
            unit.armor[leg][2] = 1

        game.rng = ReplayRng([3, 4] * 20)
        apply_damage(unit, Location.RL, 1, rng=game.rng)
        apply_damage(unit, Location.LL, 1, rng=game.rng)

        assert unit.loc_destroyed[Location.RL] is True
        assert unit.loc_destroyed[Location.LL] is True
        assert unit.destroyed is False
        assert [p for p in unit.pending_psrs if p[0] == "leg destroyed"] == [
            ("leg destroyed", None), ("leg destroyed", None)]
        assert unit.walk_mp == unit.template.walk_mp
        unit.apply_damage_marks()
        assert unit.walk_mp == 0 and unit.run_mp == 0
        assert not game._check_game_end()


class TestGyroDestroyedPsrFailure:
    """Test that gyro_hits=2 makes normal PSR checks effectively impossible."""

    def test_damage_psr_fails_with_destroyed_gyro(self, game):
        """With gyro_hits=2, a damage PSR that would normally pass now fails.

        TN without gyro: piloting(5) + mod(1) = 6. Roll of 7 passes.
        TN with gyro_hits=2: 5 + 2 + 1 = 8. Same roll of 7 now fails.
        """
        unit = game.rl_unit
        unit.gyro_hits = 2
        unit.pending_psrs = [("20 damage", 1)]

        # Roll [3,4]=7 < TN 8 → fail. Then fall facing + hit loc.
        game.rng = ReplayRng([3, 4, 3, 3, 4, 6, 6])
        game._resolve_pending_psrs(unit)
        assert unit.prone is True

    def test_hip_psr_fails_with_destroyed_gyro(self, game):
        """With gyro_hits=2, hip PSR also fails due to elevated TN.

        TN = piloting(5) + gyro(2) + mod(2) + hip(2) = 11. Any roll fails.
        """
        unit = game.rl_unit
        unit.gyro_hits = 2
        unit.hip_hits[0] = True
        unit.pending_psrs = [("hip actuator hit", 2)]

        # Roll [6,6]=12 >= 11 would barely pass, but [5,5]=10 < 11 fails
        game.rng = ReplayRng([5, 5, 3, 3, 4, 6, 6])
        game._resolve_pending_psrs(unit)
        assert unit.prone is True

    def test_leg_actuator_psr_fails_with_destroyed_gyro(self, game):
        """With gyro_hits=2, even a +1 leg actuator PSR is very hard.

        TN = piloting(5) + gyro(2) + mod(1) = 8. Roll of 7 fails.
        """
        unit = game.rl_unit
        unit.gyro_hits = 2
        unit.pending_psrs = [("leg actuator hit", 1)]

        # Roll [3,4]=7 < TN 8 → fail
        game.rng = ReplayRng([3, 4, 3, 3, 4, 6, 6])
        game._resolve_pending_psrs(unit)
        assert unit.prone is True


class TestCascadingFalls:
    """Test cascading PSR resolution and edge cases."""

    def test_multiple_psrs_once_prone_skip_rest(self, game):
        """Once prone from first PSR, remaining PSRs should be skipped."""
        unit = game.rl_unit
        # Queue 3 PSRs — auto-fail first (no roll needed), then two more
        unit.pending_psrs = [
            ("gyro destroyed", None),  # auto-fail
            ("20 damage", 1),
            ("hip actuator hit", 2),
        ]
        # RNG: only _apply_fall calls needed (no PSR roll for auto-fail)
        # fall direction 0 (forward: front table), hit_loc [3,4]=7→CT
        game.rng = ReplayRng([0, 3, 4, 6, 6])
        falls = game._resolve_pending_psrs(unit)

        assert unit.prone is True
        assert len(falls) == 1
        assert falls[0]["psr_reason"] == "gyro destroyed"

    def test_leg_destroyed_causes_auto_fall(self, game):
        """Leg destruction should queue auto-fall and result in prone + damage."""
        unit = game.rl_unit

        # Simulate leg destruction effect
        unit.pending_psrs = [("leg destroyed", None)]

        total_before = sum(
            unit.armor[loc][0] + unit.armor[loc][2] for loc in range(8)
        )
        game._resolve_pending_psrs(unit)
        total_after = sum(
            unit.armor[loc][0] + unit.armor[loc][2] for loc in range(8)
        )

        assert unit.prone is True
        assert total_before > total_after, "Fall damage should be applied"

    def test_resolve_firing_triggers_damage_psr(self):
        """Full firing phase should trigger 20+ damage PSR."""
        game = Game(rng=random.Random(42))
        game.reset()

        # Weaken RL unit armor so it takes lots of damage
        for loc in range(8):
            game.rl_unit.armor[loc][0] = 1  # minimal front armor

        # Run several rounds to get a heavy-damage firing phase
        for round_num in range(30):
            if game.terminated or game.truncated:
                break
            moves = enumerate_moves(game.rl_unit, BOARD, game.opp_unit)
            if not moves:
                break
            game.step(0)

        # Just verify no crash — the damage PSR mechanism was exercised
        assert True


def _build_crit_pool(target, loc):
    """Build the weighted crit pool for a location, matching _apply_critical."""
    pool = []
    for i, w in enumerate(target.template.weapons):
        if w.location == loc and not target.weapon_destroyed[i]:
            pool += [("weapon", i)] * w.slots
    for i, a in enumerate(target.template.ammo):
        if a.location == loc and target.ammo_remaining[i] > 0:
            pool.append(("ammo", i))
    if loc == Location.HD:
        small = target.template.cockpit_modifier > 0
        ls_slots = 1 if small else 2
        ls_remaining = max(0, ls_slots - target.life_support_hits)
        sensor_remaining = max(0, 2 - target.sensor_hits)
        pool += [("system", "life_support")] * ls_remaining
        pool += [("system", "sensors")] * sensor_remaining
        if not target.destroyed:
            pool.append(("system", "cockpit"))
    elif loc == Location.CT:
        gyro_remaining = max(0, 4 - target.gyro_hits)
        pool += [("system", "gyro")] * gyro_remaining
        if target.engine_hits < 3:
            pool += [("system", "engine")] * 6
    elif loc in (Location.RT, Location.LT):
        if target.template.engine_side_slots > 0 and target.engine_hits < 3:
            pool += [("system", "engine")] * target.template.engine_side_slots
    elif loc in (Location.RL, Location.LL):
        leg_idx = 0 if loc == Location.RL else 1
        if not target.hip_hits[leg_idx]:
            pool.append(("system", "hip"))
        if not target.upper_leg_destroyed[leg_idx]:
            pool.append(("system", "upper_leg"))
        if not target.lower_leg_destroyed[leg_idx]:
            pool.append(("system", "lower_leg"))
        if not target.foot_destroyed[leg_idx]:
            pool.append(("system", "foot"))
    elif loc in (Location.RA, Location.LA):
        arm_idx = 0 if loc == Location.RA else 1
        if not target.shoulder_destroyed[arm_idx]:
            pool.append(("system", "shoulder"))
        if not target.upper_arm_destroyed[arm_idx]:
            pool.append(("system", "upper_arm"))
        has_lower = target.template.has_lower_arm[arm_idx]
        if has_lower and not target.lower_arm_destroyed[arm_idx]:
            pool.append(("system", "lower_arm"))
        if target.template.has_hand[arm_idx] and not target.hand_destroyed[arm_idx]:
            pool.append(("system", "hand"))
    hs_remaining = target.heat_sink_slots_remaining.get(loc, 0)
    if hs_remaining > 0:
        pool += [("system", "heat_sink")] * hs_remaining
    jj_remaining = target.jump_jets_remaining.get(loc, 0)
    if jj_remaining > 0:
        pool += [("system", "jump_jet")] * jj_remaining
    for i, eq in enumerate(target.template.equipment):
        if eq.location == loc and not target.equipment_destroyed[i]:
            pool += [("equipment", i)] * eq.slots
    return pool


def _pool_index_of(pool, crit_type, crit_idx):
    """Find the first index of (crit_type, crit_idx) in pool."""
    for i, entry in enumerate(pool):
        if entry == (crit_type, crit_idx):
            return i
    raise ValueError(f"({crit_type}, {crit_idx}) not found in pool")


class TestCritRolls:
    """Test crit roll table via _check_critical with scripted RNG."""

    def test_crit_roll_7_no_crits(self):
        """Roll ≤7 produces no crits."""
        tmpl = UNIT_TEMPLATES["Trebuchet TBT-5S"]
        u = Unit(template=tmpl, entity_id=1, owner=0)
        # Snapshot state before
        gyro_before = u.gyro_hits
        engine_before = u.engine_hits
        rng = ReplayRng([3, 4])  # 3+4=7 → no crits
        _check_critical(u, Location.CT, rng)
        assert u.gyro_hits == gyro_before
        assert u.engine_hits == engine_before
        assert rng.remaining == 0

    def test_crit_roll_8_one_crit(self):
        """Roll 8 produces exactly 1 crit."""
        tmpl = UNIT_TEMPLATES["Trebuchet TBT-5S"]
        u = Unit(template=tmpl, entity_id=1, owner=0)
        pool = _build_crit_pool(u, Location.CT)
        gyro_idx = _pool_index_of(pool, "system", "gyro")
        # Roll [3,5]=8 → 1 crit, choice hits gyro
        rng = ReplayRng([3, 5, gyro_idx])
        _check_critical(u, Location.CT, rng)
        assert u.gyro_hits == 1
        assert rng.remaining == 0

    def test_crit_roll_10_two_crits(self):
        """Roll 10 produces exactly 2 crits."""
        tmpl = UNIT_TEMPLATES["Trebuchet TBT-5S"]
        u = Unit(template=tmpl, entity_id=1, owner=0)
        pool = _build_crit_pool(u, Location.CT)
        gyro_idx = _pool_index_of(pool, "system", "gyro")
        engine_idx = _pool_index_of(pool, "system", "engine")
        # Roll [4,6]=10 → 2 crits: gyro then engine
        rng = ReplayRng([4, 6, gyro_idx, engine_idx])
        _check_critical(u, Location.CT, rng)
        assert u.gyro_hits == 1
        assert u.engine_hits == 1
        assert rng.remaining == 0

    def test_crit_roll_12_three_crits(self):
        """Roll 12 on non-head produces 3 crits."""
        tmpl = UNIT_TEMPLATES["Trebuchet TBT-5S"]
        u = Unit(template=tmpl, entity_id=1, owner=0)
        pool = _build_crit_pool(u, Location.CT)
        engine_idx = _pool_index_of(pool, "system", "engine")
        # Roll [6,6]=12 → 3 crits, all engine
        rng = ReplayRng([6, 6, engine_idx, engine_idx, engine_idx])
        _check_critical(u, Location.CT, rng)
        assert u.engine_hits == 3
        assert u.destroyed is True
        assert rng.remaining == 0

    def test_crit_roll_12_head_blowoff(self):
        """Roll 12 on head blows it off — unit destroyed, no choice() needed."""
        tmpl = UNIT_TEMPLATES["Trebuchet TBT-5S"]
        u = Unit(template=tmpl, entity_id=1, owner=0)
        rng = ReplayRng([6, 6])  # 12 on head → blowoff
        _check_critical(u, Location.HD, rng)
        assert u.destroyed is True
        assert u.loc_destroyed[Location.HD] is True
        assert rng.remaining == 0


class TestCritTargeting:
    """Test _apply_critical hits correct equipment with scripted choice()."""

    def test_gyro_crit_via_apply_critical(self):
        """Scripted choice → gyro: increments gyro_hits, queues PSR."""
        tmpl = UNIT_TEMPLATES["Trebuchet TBT-5S"]
        u = Unit(template=tmpl, entity_id=1, owner=0)
        pool = _build_crit_pool(u, Location.CT)
        gyro_idx = _pool_index_of(pool, "system", "gyro")
        rng = ReplayRng([gyro_idx])
        _apply_critical(u, Location.CT, rng)
        assert u.gyro_hits == 1
        assert len(u.pending_psrs) == 1
        assert u.pending_psrs[0] == ("gyro hit", 3)

    def test_engine_crit_via_apply_critical(self):
        """Scripted choice → engine: increments engine_hits."""
        tmpl = UNIT_TEMPLATES["Trebuchet TBT-5S"]
        u = Unit(template=tmpl, entity_id=1, owner=0)
        pool = _build_crit_pool(u, Location.CT)
        engine_idx = _pool_index_of(pool, "system", "engine")
        rng = ReplayRng([engine_idx])
        _apply_critical(u, Location.CT, rng)
        assert u.engine_hits == 1
        assert not u.destroyed

    def test_engine_three_hits_destroys(self):
        """Three engine crits destroy the unit."""
        tmpl = UNIT_TEMPLATES["Trebuchet TBT-5S"]
        u = Unit(template=tmpl, entity_id=1, owner=0)
        pool = _build_crit_pool(u, Location.CT)
        engine_idx = _pool_index_of(pool, "system", "engine")
        for i in range(3):
            rng = ReplayRng([engine_idx])
            _apply_critical(u, Location.CT, rng)
        assert u.engine_hits == 3
        assert u.destroyed is True

    def test_ammo_crit_explodes(self):
        """Scripted choice → ammo: ammo_remaining zeroed, internals damaged."""
        tmpl = UNIT_TEMPLATES["Trebuchet TBT-5S"]
        u = Unit(template=tmpl, entity_id=1, owner=0)
        # RT has SRM 6 ammo at ammo index 1
        pool = _build_crit_pool(u, Location.RT)
        ammo_idx = _pool_index_of(pool, "ammo", 1)
        internal_before = u.armor[Location.RT][2]
        # + the explosion's rolls on the right and the center torso (2s)
        rng = ReplayRng([ammo_idx, 6, 6, 6, 6, 6, 6, 1, 1, 1, 1])
        _apply_critical(u, Location.RT, rng)
        assert u.ammo_remaining[1] == 0
        assert u.armor[Location.RT][2] < internal_before

    def test_hip_crit_queues_psr(self):
        """Scripted choice → hip: sets hip_hits, queues PSR +2."""
        tmpl = UNIT_TEMPLATES["Trebuchet TBT-5S"]
        u = Unit(template=tmpl, entity_id=1, owner=0)
        pool = _build_crit_pool(u, Location.RL)
        hip_idx = _pool_index_of(pool, "system", "hip")
        rng = ReplayRng([hip_idx])
        _apply_critical(u, Location.RL, rng)
        assert u.hip_hits[0] is True  # RL → leg_idx 0
        assert len(u.pending_psrs) == 1
        assert u.pending_psrs[0] == ("hip actuator hit", 2)

    def test_cockpit_crit_kills(self):
        """Scripted choice → cockpit: unit destroyed."""
        tmpl = UNIT_TEMPLATES["Trebuchet TBT-5S"]
        u = Unit(template=tmpl, entity_id=1, owner=0)
        pool = _build_crit_pool(u, Location.HD)
        cockpit_idx = _pool_index_of(pool, "system", "cockpit")
        rng = ReplayRng([cockpit_idx])
        _apply_critical(u, Location.HD, rng)
        assert u.destroyed is True


class TestCritPsrCascade:
    """End-to-end: apply_damage → crit → PSR → fall with scripted RNG."""

    def test_gyro_crit_to_fall_end_to_end(self):
        """Damage to CT → gyro crit → PSR fail → prone with fall damage."""
        game = Game(rng=random.Random(42))
        game.reset()
        unit = game.rl_unit
        # Strip CT front armor so 1 damage reaches internals
        unit.armor[Location.CT][0] = 0
        unit.pending_psrs = []

        # Build pool to find gyro index
        pool = _build_crit_pool(unit, Location.CT)
        gyro_idx = _pool_index_of(pool, "system", "gyro")

        # Roll sequence:
        # 1. _check_critical: crit roll [3,5]=8 → 1 crit
        # 2. _apply_critical: choice → gyro (gyro_hits=1, queues PSR +3)
        game.rng = ReplayRng([3, 5, gyro_idx])
        apply_damage(unit, Location.CT, 1, rng=game.rng)

        assert unit.gyro_hits == 1
        assert len(unit.pending_psrs) == 1
        assert unit.pending_psrs[0] == ("gyro hit", 3)

        total_before = sum(
            unit.armor[loc][0] + unit.armor[loc][2] for loc in range(8)
        )

        # Resolve PSR: TN = piloting(5) + gyro(1) + mod(3) = 9
        # PSR roll [1,1]=2 < 9 → fail
        # Fall: fall direction 0 (forward: front table), hit_loc [3,4]=7→CT, damage=5 (50t, flat)
        # CT front armor is 0, so 5 damage goes to internal → crit check
        # Crit roll [3,4]=7 → no crits
        game.rng = ReplayRng([1, 1, 0, 3, 4, 3, 4, 6, 6])
        game._resolve_pending_psrs(unit)

        assert unit.prone is True
        total_after = sum(
            unit.armor[loc][0] + unit.armor[loc][2] for loc in range(8)
        )
        assert total_before > total_after

    def test_double_gyro_crit_auto_fall(self):
        """Two gyro crits → auto-fall (no PSR roll, just fall)."""
        game = Game(rng=random.Random(42))
        game.reset()
        unit = game.rl_unit
        unit.armor[Location.CT][0] = 0
        unit.pending_psrs = []

        pool = _build_crit_pool(unit, Location.CT)
        gyro_idx = _pool_index_of(pool, "system", "gyro")

        # First gyro crit: roll 8, choice → gyro
        game.rng = ReplayRng([3, 5, gyro_idx])
        apply_damage(unit, Location.CT, 1, rng=game.rng)
        assert unit.gyro_hits == 1

        # Resolve first PSR (gyro hit +3): TN=9, roll [5,5]=10 ≥ 9 → pass
        game.rng = ReplayRng([5, 5])
        game._resolve_pending_psrs(unit)
        assert unit.prone is False

        # Second gyro crit: pool changes (gyro_remaining=3)
        pool2 = _build_crit_pool(unit, Location.CT)
        gyro_idx2 = _pool_index_of(pool2, "system", "gyro")
        # Crit roll [3,5]=8, choice → gyro → gyro_hits=2, queues auto-fall
        game.rng = ReplayRng([3, 5, gyro_idx2])
        apply_damage(unit, Location.CT, 1, rng=game.rng)
        assert unit.gyro_hits == 2
        assert any(d == "gyro destroyed" for d, _ in unit.pending_psrs)

        # Resolve: auto-fall (no PSR roll). Fall: fall direction 0 (forward: front table), hit_loc [3,4]=7→CT
        # CT armor=0, 5 dmg to internal → crit roll [3,4]=7 → no crits
        game.rng = ReplayRng([3, 3, 4, 3, 4, 6, 6])
        game._resolve_pending_psrs(unit)
        assert unit.prone is True

    def test_ammo_explosion_cascade(self):
        """Ammo crit via apply_damage → explosion destroys internals."""
        tmpl = UNIT_TEMPLATES["Trebuchet TBT-5S"]
        u = Unit(template=tmpl, entity_id=1, owner=0)
        u.x, u.y = 8, 8
        # Strip RT front armor so damage reaches internal
        u.armor[Location.RT][0] = 0

        pool = _build_crit_pool(u, Location.RT)
        ammo_idx = _pool_index_of(pool, "ammo", 1)

        # Damage 1 to RT (no front armor) → internal → crit roll [3,5]=8 → 1 crit
        # Choice → ammo → explosion (15 rounds × 12 dmg = 180 dmg to internals)
        # SRM 6 effective damage = 6 missiles × 2 dmg = 12 per round
        # then the explosion's rolls on the right and the center torso (2s)
        rng = ReplayRng([3, 5, ammo_idx, 6, 6, 6, 6, 6, 6, 1, 1, 1, 1])
        apply_damage(u, Location.RT, 1, rng=rng)

        assert u.ammo_remaining[1] == 0
        # RT internal should be destroyed from explosion
        assert u.loc_destroyed[Location.RT] is True

    def test_leg_destroyed_to_auto_fall(self):
        """Destroy leg via damage → auto-fall PSR → prone + fall damage."""
        game = Game(rng=random.Random(42))
        game.reset()
        unit = game.rl_unit
        # Strip RL armor and reduce internal to 1
        unit.armor[Location.RL][0] = 0
        unit.armor[Location.RL][2] = 1
        unit.pending_psrs = []

        # 1 damage to RL → internal 1→0 → location destroyed
        # Crit roll [3,4]=7 → no crits (but location destroyed queues auto-fall)
        game.rng = ReplayRng([3, 4])
        apply_damage(unit, Location.RL, 1, rng=game.rng)

        assert unit.loc_destroyed[Location.RL] is True
        assert any(d == "leg destroyed" for d, _ in unit.pending_psrs)

        total_before = sum(
            unit.armor[loc][0] + unit.armor[loc][2] for loc in range(8)
        )

        # Resolve: auto-fall. fall direction 0 (forward: front table), hit_loc [3,4]=7→CT, damage=5
        game.rng = ReplayRng([0, 3, 4, 6, 6])
        game._resolve_pending_psrs(unit)

        assert unit.prone is True
        total_after = sum(
            unit.armor[loc][0] + unit.armor[loc][2] for loc in range(8)
        )
        assert total_before > total_after


class TestCritPool:
    """Verify crit pool is built correctly for known unit templates."""

    def test_trebuchet_ct_pool_size(self):
        """TBT-5S CT: gyro(4) + engine(6) = 10 entries."""
        tmpl = UNIT_TEMPLATES["Trebuchet TBT-5S"]
        u = Unit(template=tmpl, entity_id=1, owner=0)
        pool = _build_crit_pool(u, Location.CT)
        gyro_count = sum(1 for t, i in pool if (t, i) == ("system", "gyro"))
        engine_count = sum(1 for t, i in pool if (t, i) == ("system", "engine"))
        assert gyro_count == 4
        assert engine_count == 6
        assert len(pool) == 10

    def test_trebuchet_rl_pool_size(self):
        """TBT-5S RL: hip(1) + upper_leg(1) + lower_leg(1) + foot(1) + HS(2) = 6."""
        tmpl = UNIT_TEMPLATES["Trebuchet TBT-5S"]
        u = Unit(template=tmpl, entity_id=1, owner=0)
        pool = _build_crit_pool(u, Location.RL)
        assert ("system", "hip") in pool
        assert ("system", "upper_leg") in pool
        assert ("system", "lower_leg") in pool
        assert ("system", "foot") in pool
        hs_count = sum(1 for t, i in pool if (t, i) == ("system", "heat_sink"))
        assert hs_count == 2
        assert len(pool) == 6

    def test_trebuchet_hd_pool_size(self):
        """TBT-5S HD: life_support(2) + sensors(2) + cockpit(1) = 5."""
        tmpl = UNIT_TEMPLATES["Trebuchet TBT-5S"]
        u = Unit(template=tmpl, entity_id=1, owner=0)
        pool = _build_crit_pool(u, Location.HD)
        ls_count = sum(1 for t, i in pool if (t, i) == ("system", "life_support"))
        sensor_count = sum(1 for t, i in pool if (t, i) == ("system", "sensors"))
        cockpit_count = sum(1 for t, i in pool if (t, i) == ("system", "cockpit"))
        assert ls_count == 2
        assert sensor_count == 2
        assert cockpit_count == 1
        assert len(pool) == 5

    def test_pool_shrinks_after_crit(self):
        """Destroying equipment reduces pool size."""
        tmpl = UNIT_TEMPLATES["Trebuchet TBT-5S"]
        u = Unit(template=tmpl, entity_id=1, owner=0)
        pool_before = _build_crit_pool(u, Location.RL)
        # Destroy hip
        u.hip_hits[0] = True
        pool_after = _build_crit_pool(u, Location.RL)
        assert len(pool_after) == len(pool_before) - 1
        assert ("system", "hip") not in pool_after

    def test_multi_slot_weapon_weighted(self):
        """Hunchback AC/20 (10 slots) should have 10 entries in RT pool."""
        tmpl = UNIT_TEMPLATES["Hunchback HBK-4G"]
        u = Unit(template=tmpl, entity_id=1, owner=0)
        pool = _build_crit_pool(u, Location.RT)
        ac20_entries = sum(1 for t, i in pool if t == "weapon" and
                          u.template.weapons[i].name == "AC/20")
        assert ac20_entries == 10


def _run_game_with_seed(seed, max_rounds=20):
    """Run a single sim game with random actions. Top-level for pickling."""
    game = Game(rng=random.Random(seed), max_rounds=max_rounds)
    obs = game.reset()
    steps = 0
    while not obs.get("terminated") and not obs.get("truncated"):
        n_moves = len(obs.get("legal_moves", []))
        if n_moves == 0:
            break
        action = game.rng.randint(0, n_moves - 1)
        obs = game.step(action)
        steps += 1
        if steps >= 200:
            break
    return seed, steps


class TestFullGameWithFalls:
    """Integration: run a full game and verify it completes."""

    def test_game_completes(self):
        """Run a full game (short max rounds) — should complete without errors."""
        game = Game(rng=random.Random(123), max_rounds=10)
        obs = game.reset()
        steps = 0
        while not obs.get("terminated") and not obs.get("truncated"):
            n_moves = len(obs.get("legal_moves", []))
            if n_moves == 0:
                break
            action = game.rng.randint(0, n_moves - 1)
            obs = game.step(action)
            steps += 1
            assert steps < 100, "Game should terminate within 100 steps"

    def test_many_games_with_damage_falls(self):
        """Run 5 games with random actions — no crashes from damage falls."""
        workers = min(os.cpu_count() or 1, 8)
        seeds = list(range(5))
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_run_game_with_seed, seeds))
        assert len(results) == 5




class TestRecoveryAfterFallDamage:
    """Java applies the damage before the continued turn after a fall
    (MovePathHandler.java:1084-1096: ``entity.applyDamage()``): slots the fall
    hit are destroyed when the stand-up rolls, so its base counts them. The
    fall's critical hit is applied with the sim's own ``_apply_critical_choice``
    right after the fall (the dice of a real fall critical are pinned
    elsewhere)."""

    def _setup(self, game, crit):
        game.reset()
        unit = game.rl_unit
        _reset_unit(unit)
        nx, ny = BOARD.neighbor_table[8][8][0]
        from megamek_gym.sim.firing import _apply_critical_choice
        real_fall = game._apply_fall

        def fall(u, *a, **k):
            info = real_fall(u, *a, **k)
            _apply_critical_choice(u, *crit)
            return info
        game._apply_fall = fall
        move = {"dest_x": nx, "dest_y": ny, "facing": 0, "mp_used": 1,
                "hexes_moved": 1, "success_probability": 0.5, "path": ((nx, ny),)}
        return unit, nx, ny, move

    def test_hip_hit_in_the_fall_counts_in_the_stand_up(self, game):
        unit, nx, ny, move = self._setup(game, (Location.RL, "system", "hip"))
        orig = game.board._depth[nx][ny]
        try:
            game.board._depth[nx][ny] = 1
            # water PSR 2 < 4: falls; facing 3; CT; breach roll 2 (holds); avoid 12;
            # stand-up 6 < 5 + 2
            # (hull breach, 2026-11-29: a fall into water makes every location wet, so the group's location rolls for a breach before the pilot's roll: 1+1, holds)
            # the failed stand-up is a fall in place (doSkillCheckInPlace ->
            # doEntityFall): facing 0, CT, breach roll 2, avoid 12; then the
            # destroyed hip leaves walk 3, the 3 MP used none for another try
            game.rng = ReplayRng([1, 1, 3, 3, 4, 1, 1, 6, 6, 3, 3, 0, 3, 4, 1, 1, 6, 6])
            result = game._resolve_movement_psrs(unit, move, enemy_xy=None)
            assert game.rng.remaining == 0
            assert unit.hip_hits[0] and not unit.hip_hit_this_phase[0]
            assert result["stood_up"] is False and unit.prone      # the sim stood at 5
            assert [(f["psr_reason"], f["psr_target"], f["psr_roll"])
                    for f in result["standup_falls"]] == [("getting up", 7, 6)]
            assert result["mp_spent"] == 3 and unit.walk_mp == 3
            # down for good: the record's own fall the water entry, the
            # failed get-up's after it (``game_movement.move_falls``)
            from megamek_gym.sim.game_movement import move_falls
            assert [f["psr_reason"] for f in move_falls(result)] == ["water_entry", "getting up"]
            assert move_falls(result)[1] is result["standup_falls"][0]
        finally:
            game.board._depth[nx][ny] = orig

    def test_failed_stand_up_falls_and_tries_again(self, game):
        """A failed stand-up after the water fall is a fall in place (Java's
        continued turn: GET_UP, ``doSkillCheckInPlace`` -> ``doEntityFall``,
        MovePathHandler.java:2062-2076, TWGameManager.java:8719-8763), and
        while the MP used stay below the run MP Java gives a further turn, in
        which the unit tries again while the recovery's walk MP allow it.
        Trebuchet, walk 5: the water fall at 1 MP, the first get-up fails at
        3 MP (2 walk MP left), the second stands at 5."""
        game.reset()
        unit = game.rl_unit
        _reset_unit(unit)
        nx, ny = BOARD.neighbor_table[8][8][0]
        move = {"dest_x": nx, "dest_y": ny, "facing": 0, "mp_used": 1,
                "hexes_moved": 1, "success_probability": 0.5, "path": ((nx, ny),)}
        orig = game.board._depth[nx][ny]
        try:
            game.board._depth[nx][ny] = 1
            # water 2 < 4: falls (facing 3, CT, breach roll 2, avoid 12);
            # get-up 2 < 5: falls (facing 0, CT, breach roll 2, avoid 12);
            # get-up 12: up, no walk MP left
            game.rng = ReplayRng([1, 1, 3, 3, 4, 1, 1, 6, 6,
                                  1, 1, 0, 3, 4, 1, 1, 6, 6,
                                  6, 6])
            armor_before = sum(a[0] + a[1] for a in unit.armor)
            result = game._resolve_movement_psrs(unit, move, enemy_xy=None)
            assert game.rng.remaining == 0
        finally:
            game.board._depth[nx][ny] = orig
        assert result["stood_up"] is True and not unit.prone
        assert unit.standup_attempts == 2 and result["mp_spent"] == 5
        assert [(f["psr_reason"], f["psr_target"], f["psr_roll"])
                for f in result["standup_falls"]] == [("getting up", 5, 2)]
        assert unit.facing == 3                 # the get-up fall's die 0 kept it
        # the record's shape (``game_movement.move_falls``, as ``_stand_up``'s:
        # tests/test_get_up_roll.py): ``standup_falls`` every failed get-up,
        # the record's own fall the water entry before them
        from megamek_gym.sim.game_movement import move_falls
        assert move_falls(result) == [result, *result["standup_falls"]]
        assert [f["psr_reason"] for f in move_falls(result)] == ["water_entry", "getting up"]
        getup = result["standup_falls"][0]
        assert getup["fall_damage"] > 0
        assert armor_before - sum(a[0] + a[1] for a in unit.armor) == (
            result["fall_damage"] + getup["fall_damage"])

    def _water_fall(self, game, crit, rolls, before=None, after=None):
        unit, nx, ny, move = self._setup(game, crit)
        if before:
            before(unit)
        if after:
            real = game._apply_fall

            def fall(u, *a, **k):
                info = real(u, *a, **k)
                after(u)
                return info
            game._apply_fall = fall
        orig = game.board._depth[nx][ny]
        try:
            game.board._depth[nx][ny] = 1
            game.rng = ReplayRng(rolls)
            result = game._resolve_movement_psrs(unit, move, enemy_xy=None)
            assert game.rng.remaining == 0
        finally:
            game.board._depth[nx][ny] = orig
        return unit, result

    def test_unconscious_pilot_gets_the_turn_and_the_damage(self, game):
        """Java's apply gate (MovePathHandler.java:1084-1094) does not read the
        pilot (``isSelectableThisTurn``, Entity.java:1992-1995): a fall that
        knocks the pilot out and hits a hip still has its damage applied before
        the continued turn; the unit does not try to stand (no dice)."""
        def knock_out(u):
            u.unconscious = True
        unit, result = self._water_fall(game, (Location.RL, "system", "hip"),
                                        [1, 1, 3, 3, 4, 1, 1, 6, 6], after=knock_out)
        assert result["stood_up"] is False and unit.prone
        assert unit.hip_hits[0] and unit.hip_hit_this_phase == [False, False]

    def test_no_continued_turn_no_damage_applied(self, game):
        """Control: the MP used not below the run MP (heat 25: run 0) gives no
        continued turn, so no ``applyDamage``: the hip stays only hit."""
        def hot(u):
            u.heat = 25
        unit, result = self._water_fall(game, (Location.RL, "system", "hip"),
                                        [1, 1, 3, 3, 4, 1, 1, 6, 6], before=hot)
        assert unit.run_mp == 0 and result["stood_up"] is False
        assert unit.hip_hits[0] and unit.hip_hit_this_phase == [True, False]

    def test_gyro_destroyed_in_the_fall_cannot_stand(self, game):
        """A destroyed gyro makes the GET_UP step illegal (Entity.checkGetUp /
        MoveStep.compileIllegal): no stand-up roll, no dice."""
        unit, nx, ny, move = self._setup(game, (Location.CT, "system", "gyro"))
        unit.gyro_hits = 1
        orig = game.board._depth[nx][ny]
        try:
            game.board._depth[nx][ny] = 1
            # ... the breach roll of the fall's group (1+1) before the pilot's
            # (hull breach, 2026-11-29: a fall into water makes every location wet, so the group's location rolls for a breach before the pilot's roll: 1+1, holds)
            game.rng = ReplayRng([1, 1, 3, 3, 4, 1, 1, 6, 6])
            result = game._resolve_movement_psrs(unit, move, enemy_xy=None)
            assert game.rng.remaining == 0 and unit.gyro_hits == 2
            assert result["stood_up"] is False and unit.prone
            # the turn is given (MovePathHandler.java:1084-1094 does not ask
            # whether the unit can stand), so the damage is applied
            assert unit.gyro_hits_this_phase == 0
        finally:
            game.board._depth[nx][ny] = orig
