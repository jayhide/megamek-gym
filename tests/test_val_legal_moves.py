"""Legal move enumeration cross-validation tests.

Deselected by default; run with:

    poetry run pytest -m validation --megamek-dir ../megamek
"""

from __future__ import annotations

import pytest


@pytest.mark.validation
class TestLegalMovesWalkPatrol:
    """Both mechs walk scripted waypoints; validate legal moves at every step."""

    def test_walk_patrol(self, walk_patrol_trace):
        from tests.sim_validation.test_legal_moves import validate_legal_moves

        trace = walk_patrol_trace
        failures = []
        validated = 0

        for step in trace.steps:
            obs = step.raw_obs
            if obs.get("terminated") or obs.get("truncated"):
                continue
            if not obs.get("legal_moves"):
                continue

            active_id = obs.get("active_entity_id", -1)
            owner = trace.entity_owners.get(active_id, -1)
            if owner < 0:
                continue

            result = validate_legal_moves(obs, owner, step.step_idx,
                                            algorithm="deque")
            if result.skipped_partial_move:
                continue
            validated += 1
            if not result.passed:
                failures.append(
                    f"step {step.step_idx} entity {active_id} at "
                    f"({result.unit_pos[0]},{result.unit_pos[1]},f={result.unit_pos[2]}): "
                    f"{len(result.java_only_hexes)} java-only hexes, "
                    f"{len(result.sim_only_hexes)} sim-only hexes, "
                    f"{len(result.java_only_moves)} java-only moves, "
                    f"{len(result.sim_only_moves)} sim-only moves"
                )

        assert validated > 0, "No movement steps validated"
        assert not failures, (
            f"{len(failures)}/{validated} steps failed.\n"
            + "\n".join(failures[:10])
        )


@pytest.mark.validation
class TestLegalMovesRunPatrol:
    """Both mechs run scripted waypoints; validate legal moves at every step."""

    def test_run_patrol(self, run_patrol_trace):
        from tests.sim_validation.test_legal_moves import validate_legal_moves

        trace = run_patrol_trace
        failures = []
        validated = 0

        for step in trace.steps:
            obs = step.raw_obs
            if obs.get("terminated") or obs.get("truncated"):
                continue
            if not obs.get("legal_moves"):
                continue

            active_id = obs.get("active_entity_id", -1)
            owner = trace.entity_owners.get(active_id, -1)
            if owner < 0:
                continue

            result = validate_legal_moves(obs, owner, step.step_idx,
                                            algorithm="deque")
            if result.skipped_partial_move:
                continue
            validated += 1
            if not result.passed:
                failures.append(
                    f"step {step.step_idx} entity {active_id} at "
                    f"({result.unit_pos[0]},{result.unit_pos[1]},f={result.unit_pos[2]}): "
                    f"{len(result.java_only_hexes)} java-only hexes, "
                    f"{len(result.sim_only_hexes)} sim-only hexes, "
                    f"{len(result.java_only_moves)} java-only moves, "
                    f"{len(result.sim_only_moves)} sim-only moves"
                )

        assert validated > 0, "No movement steps validated"
        assert not failures, (
            f"{len(failures)}/{validated} steps failed.\n"
            + "\n".join(failures[:10])
        )


@pytest.mark.validation
class TestProneMoves:
    """Validate legal moves when the RL unit is prone.

    Uses prone_patrol_trace: a dual-bot trace where the RL unit (owner 0) starts
    prone via inject_state. This guarantees prone steps every run without relying
    on stochastic falls.
    """

    def test_prone_moves(self, prone_patrol_trace):
        from tests.sim_validation.test_legal_moves import (
            validate_legal_moves, diagnose_prone_extras,
        )
        from tests.sim_validation.reconstruct import extract_unit_state

        trace = prone_patrol_trace
        rl_owner = trace.rl_owner_id
        prone_steps = []
        for step in trace.steps:
            raw_obs = step.raw_obs
            if raw_obs.get("terminated") or raw_obs.get("truncated"):
                continue
            if not raw_obs.get("legal_moves"):
                continue
            active_id = raw_obs.get("active_entity_id", -1)
            owner = trace.entity_owners.get(active_id, -1)
            if owner != rl_owner:
                continue  # Only check the prone RL unit
            java_unit = extract_unit_state(raw_obs, owner)
            if java_unit and java_unit.get("prone", False):
                prone_steps.append((step, owner))

        assert prone_steps, (
            "No prone steps found in prone_patrol_trace. "
            "inject_state may not have applied correctly."
        )

        diagnostics = []
        total_sim_only = 0
        steps_with_extras = 0
        java_only_total = 0

        for step, owner in prone_steps:
            result = validate_legal_moves(
                step.raw_obs, owner,
                step_idx=step.step_idx, algorithm="deque",
            )
            if result.skipped_partial_move:
                continue
            if result.sim_only_hexes:
                steps_with_extras += 1
                total_sim_only += len(result.sim_only_hexes)
                diag = diagnose_prone_extras(
                    result, result._sim_moves, result._walk_mp,
                )
                if diag:
                    diagnostics.append(diag)
            java_only_total += len(result.java_only_hexes)

        summary = (
            f"Prone steps: {len(prone_steps)}, "
            f"with extras: {steps_with_extras}, "
            f"total sim-only hexes: {total_sim_only}"
        )
        print(f"\n{summary}")
        for d in diagnostics:
            print(d)

        assert java_only_total == 0, (
            f"{java_only_total} java-only hexes in prone steps "
            f"(Python sim is MISSING moves)"
        )


@pytest.mark.validation
class TestLegalMovesMountainWalkPatrol:
    """Legal moves (walk) on Desert Mountain 2 -- elevation changes, rough terrain."""

    def test_walk_patrol(self, mountain_walk_patrol_trace, megamek_dir):
        from tests.conftest import load_board_for_trace
        from tests.sim_validation.test_legal_moves import validate_legal_moves

        trace = mountain_walk_patrol_trace
        board = load_board_for_trace(trace, megamek_dir)
        failures = []
        validated = 0

        for step in trace.steps:
            obs = step.raw_obs
            if obs.get("terminated") or obs.get("truncated"):
                continue
            if not obs.get("legal_moves"):
                continue

            active_id = obs.get("active_entity_id", -1)
            owner = trace.entity_owners.get(active_id, -1)
            if owner < 0:
                continue

            result = validate_legal_moves(obs, owner, step.step_idx,
                                          algorithm="deque", board=board)
            if result.skipped_partial_move:
                continue
            validated += 1
            if not result.passed:
                failures.append(
                    f"step {step.step_idx} entity {active_id} at "
                    f"({result.unit_pos[0]},{result.unit_pos[1]},f={result.unit_pos[2]}): "
                    f"{len(result.java_only_hexes)} java-only hexes, "
                    f"{len(result.sim_only_hexes)} sim-only hexes, "
                    f"{len(result.java_only_moves)} java-only moves, "
                    f"{len(result.sim_only_moves)} sim-only moves"
                )

        assert validated > 0, "No movement steps validated"
        assert not failures, (
            f"{len(failures)}/{validated} steps failed.\n"
            + "\n".join(failures[:10])
        )


@pytest.mark.validation
class TestLegalMovesMountainRunPatrol:
    """Legal moves (run) on Desert Mountain 2."""

    def test_run_patrol(self, mountain_run_patrol_trace, megamek_dir):
        from tests.conftest import load_board_for_trace
        from tests.sim_validation.test_legal_moves import validate_legal_moves

        trace = mountain_run_patrol_trace
        board = load_board_for_trace(trace, megamek_dir)
        failures = []
        validated = 0

        for step in trace.steps:
            obs = step.raw_obs
            if obs.get("terminated") or obs.get("truncated"):
                continue
            if not obs.get("legal_moves"):
                continue

            active_id = obs.get("active_entity_id", -1)
            owner = trace.entity_owners.get(active_id, -1)
            if owner < 0:
                continue

            result = validate_legal_moves(obs, owner, step.step_idx,
                                          algorithm="deque", board=board)
            if result.skipped_partial_move:
                continue
            validated += 1
            if not result.passed:
                failures.append(
                    f"step {step.step_idx} entity {active_id} at "
                    f"({result.unit_pos[0]},{result.unit_pos[1]},f={result.unit_pos[2]}): "
                    f"{len(result.java_only_hexes)} java-only hexes, "
                    f"{len(result.sim_only_hexes)} sim-only hexes, "
                    f"{len(result.java_only_moves)} java-only moves, "
                    f"{len(result.sim_only_moves)} sim-only moves"
                )

        assert validated > 0, "No movement steps validated"
        assert not failures, (
            f"{len(failures)}/{validated} steps failed.\n"
            + "\n".join(failures[:10])
        )


@pytest.mark.validation
class TestLegalMovesJR7DWalkPatrol:
    """Legal moves for jump-capable Jenner JR7-D -- validates walk/run/jump enumeration."""

    def test_jr7d_walk_patrol(self, jr7d_walk_patrol_trace):
        from tests.sim_validation.test_legal_moves import validate_legal_moves

        trace = jr7d_walk_patrol_trace
        failures = []
        validated = 0
        jr7d_steps = 0

        for step in trace.steps:
            obs = step.raw_obs
            if obs.get("terminated") or obs.get("truncated"):
                continue
            if not obs.get("legal_moves"):
                continue

            active_id = obs.get("active_entity_id", -1)
            owner = trace.entity_owners.get(active_id, -1)
            if owner < 0:
                continue

            # Determine which template the active entity uses
            rl_template = trace.config.rl_unit
            opp_unit = trace.config.opponent_unit
            opp_template = opp_unit[0] if isinstance(opp_unit, list) else opp_unit

            result = validate_legal_moves(
                obs, owner, step.step_idx,
                algorithm="deque",
                rl_template=rl_template,
                opponent_template=opp_template,
            )
            if result.skipped_partial_move:
                continue
            validated += 1

            # Track steps where the JR7-D is the active entity
            unit_dict = None
            for u in obs.get("units", []):
                if u.get("owner") == owner:
                    unit_dict = u
                    break
            if unit_dict and unit_dict.get("mp_jump", 0) > 0:
                jr7d_steps += 1

            if not result.passed:
                failures.append(
                    f"step {step.step_idx} entity {active_id} at "
                    f"({result.unit_pos[0]},{result.unit_pos[1]},f={result.unit_pos[2]}): "
                    f"{len(result.java_only_hexes)} java-only hexes, "
                    f"{len(result.sim_only_hexes)} sim-only hexes, "
                    f"{len(result.java_only_moves)} java-only moves, "
                    f"{len(result.sim_only_moves)} sim-only moves"
                )

        assert validated > 0, "No movement steps validated"
        assert jr7d_steps > 0, "No JR7-D steps validated"
        assert not failures, (
            f"{len(failures)}/{validated} steps failed "
            f"({jr7d_steps} JR7-D steps).\n"
            + "\n".join(failures[:10])
        )


@pytest.mark.validation
class TestStacking:
    """Verify enumerate_moves never produces a move onto the enemy hex."""

    def test_no_stacking_in_legal_moves(self, walk_patrol_trace):
        from megamek_gym.sim.board import BOARD
        from megamek_gym.sim.movement import enumerate_moves
        from tests.sim_validation.reconstruct import reconstruct_unit, extract_unit_state

        trace = walk_patrol_trace
        violations = []
        validated = 0

        for step in trace.steps:
            obs = step.raw_obs
            if obs.get("terminated") or obs.get("truncated"):
                continue
            if not obs.get("legal_moves"):
                continue

            active_id = obs.get("active_entity_id", -1)
            owner = trace.entity_owners.get(active_id, -1)
            if owner < 0:
                continue

            active_unit = extract_unit_state(obs, owner)
            if active_unit is None or active_unit.get("mp_used", 0) > 0:
                continue

            sim_unit = reconstruct_unit(active_unit, "Trebuchet TBT-5S")

            # Find enemy
            sim_enemy = None
            enemy_xy = None
            for u in obs.get("units", []):
                if u.get("owner") != owner:
                    sim_enemy = reconstruct_unit(u, "Trebuchet TBT-5S")
                    enemy_xy = (u["x"], u["y"])
                    break

            if sim_enemy is None or sim_enemy.destroyed:
                continue

            sim_moves = enumerate_moves(sim_unit, BOARD, enemy=sim_enemy)
            validated += 1

            stacking_moves = [
                m for m in sim_moves
                if (m["dest_x"], m["dest_y"]) == enemy_xy
            ]
            if stacking_moves:
                violations.append(
                    f"step {step.step_idx}: {len(stacking_moves)} moves "
                    f"target enemy hex {enemy_xy}"
                )

        assert validated > 0, "No movement steps validated for stacking"
        assert not violations, (
            f"{len(violations)} stacking violations:\n"
            + "\n".join(violations[:10])
        )
