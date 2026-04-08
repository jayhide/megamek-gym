"""Jump move execution cross-validation tests.

Validates that when a jump-capable mech (Jenner JR7-D) preferentially jumps
every turn, the Python sim's legal move enumeration, jump flags, movement type,
and heat generation all match Java MegaMek.

Run with:

    poetry run pytest -m validation --megamek-dir ../megamek -v -k "jump"
"""

from __future__ import annotations

import pytest


@pytest.mark.validation
class TestJumpExecution:
    """Cross-validate jump move execution: legal moves, movement type, heat."""

    def test_jump_legal_moves(self, jr7d_jump_patrol_trace):
        """Legal move sets match and jump flags align between Java and sim."""
        from tests.sim_validation.test_legal_moves import validate_legal_moves
        from tests.sim_validation.reconstruct import extract_unit_state
        from megamek_gym.sim.board import BOARD
        from megamek_gym.sim.movement import enumerate_moves
        from tests.sim_validation.reconstruct import reconstruct_unit
        from tests.sim_validation.test_legal_moves import _match_template

        trace = jr7d_jump_patrol_trace
        rl_template = trace.config.rl_unit
        opp_unit = trace.config.opponent_unit
        opp_template = opp_unit[0] if isinstance(opp_unit, list) else opp_unit

        move_failures = []
        flag_failures = []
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

            # Standard legal move validation (hex + facing exact match)
            result = validate_legal_moves(
                obs, owner, step.step_idx,
                algorithm="deque",
                rl_template=rl_template,
                opponent_template=opp_template,
            )
            if result.skipped_partial_move:
                continue
            validated += 1

            # Track JR7-D steps
            unit_dict = None
            for u in obs.get("units", []):
                if u.get("owner") == owner:
                    unit_dict = u
                    break
            if unit_dict and unit_dict.get("mp_jump", 0) > 0:
                jr7d_steps += 1

            if not result.passed:
                move_failures.append(
                    f"step {step.step_idx} entity {active_id}: "
                    f"{len(result.java_only_hexes)} java-only, "
                    f"{len(result.sim_only_hexes)} sim-only hexes"
                )
                continue  # skip flag comparison if moves don't match

            # Jump flag cross-validation: compare (x, y, facing, jumping)
            java_moves = obs.get("legal_moves", [])
            java_set = {
                (m["dest_x"], m["dest_y"], m["facing"], bool(m.get("jumping", False)))
                for m in java_moves
            }

            # Reconstruct sim moves to get is_jump flags
            java_unit = extract_unit_state(obs, owner)
            if java_unit is None or java_unit.get("mp_used", 0) > 0:
                continue
            active_tmpl = _match_template(java_unit, rl_template, opp_template)
            sim_unit = reconstruct_unit(java_unit, active_tmpl)
            sim_enemy = None
            for u in obs.get("units", []):
                if u.get("owner") != owner:
                    enemy_tmpl = _match_template(u, rl_template, opp_template)
                    sim_enemy = reconstruct_unit(u, enemy_tmpl)
                    break
            sim_moves = enumerate_moves(sim_unit, BOARD, enemy=sim_enemy,
                                        algorithm="deque")
            sim_set = {
                (m["dest_x"], m["dest_y"], m["facing"],
                 bool(m.get("is_jump", False)))
                for m in sim_moves
            }

            java_only_flags = java_set - sim_set
            sim_only_flags = sim_set - java_set
            if java_only_flags or sim_only_flags:
                flag_failures.append(
                    f"step {step.step_idx}: "
                    f"{len(java_only_flags)} java-only, "
                    f"{len(sim_only_flags)} sim-only (x,y,f,jump) tuples"
                )

        assert validated > 0, "No movement steps validated"
        assert jr7d_steps > 0, "No JR7-D steps validated"
        assert not move_failures, (
            f"{len(move_failures)}/{validated} steps failed legal move match.\n"
            + "\n".join(move_failures[:10])
        )
        assert not flag_failures, (
            f"{len(flag_failures)}/{validated} steps had jump flag mismatches.\n"
            + "\n".join(flag_failures[:10])
        )

    def test_jump_moved_field(self, jr7d_jump_patrol_trace):
        """Java firing_report confirms MOVE_JUMP when Jenner jumps."""
        from tests.sim_validation.test_heat import _resolve_fr_keys

        trace = jr7d_jump_patrol_trace
        rl_owner = trace.rl_owner_id
        jump_rounds = 0
        checked_rounds = 0

        for step in trace.steps:
            obs = step.raw_obs
            if obs.get("terminated") or obs.get("truncated"):
                continue

            firing_report = obs.get("firing_report")
            if firing_report is None:
                continue

            entity_key, _ = _resolve_fr_keys(firing_report, rl_owner)
            if entity_key != "rl_entity":
                continue

            entity = firing_report.get(entity_key, {})
            moved = entity.get("moved", "MOVE_NONE")
            checked_rounds += 1
            if moved == "MOVE_JUMP":
                jump_rounds += 1

        print(f"  Checked rounds: {checked_rounds}, MOVE_JUMP: {jump_rounds}")
        assert checked_rounds > 0, "No firing reports found for RL entity"
        assert jump_rounds > 0, (
            f"No MOVE_JUMP rounds found in {checked_rounds} firing reports. "
            "WaypointController prefer_jump may not be selecting jump moves."
        )

    def test_jump_heat_generation(self, jr7d_jump_patrol_trace):
        """Heat arithmetic with jump movement matches Java."""
        from tests.sim_validation.test_heat import validate_heat_generation
        from megamek_gym.sim.unit import UNIT_TEMPLATES

        trace = jr7d_jump_patrol_trace
        jr7d_sinks = UNIT_TEMPLATES["Jenner JR7-D"].heat_sinks
        result = validate_heat_generation(
            trace.steps,
            trace.rl_owner_id,
            heat_sinks=jr7d_sinks,
        )

        print(f"  Rounds validated: {result.rounds_validated}")
        print(f"  Rounds matched:   {result.rounds_matched}")

        if result.mismatches:
            for m in result.mismatches[:5]:
                print(f"  MISMATCH: {m}")

        assert result.rounds_validated > 0, "No heat rounds validated"
        assert result.passed, (
            f"{len(result.mismatches)} heat mismatches. "
            f"First: {result.mismatches[0]}"
        )
