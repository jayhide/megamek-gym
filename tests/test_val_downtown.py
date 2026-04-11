"""Downtown (City) board cross-validation tests.

Validates legal moves, firing, and LOS on City (Downtown) — the only
supported board with buildings (light/medium/heavy/hardened).

Deselected by default; run with:

    poetry run pytest -m validation --megamek-dir ../megamek -k downtown
"""

from __future__ import annotations

import pytest


@pytest.mark.validation
class TestDowntownLegalMoves:
    """Legal move cross-validation on City (Downtown) board with buildings."""

    def test_downtown_walk(self, downtown_walk_trace, megamek_dir):
        """Validates legal moves around buildings with a Trebuchet (50t).

        The Trebuchet cannot enter any downtown buildings (50t > max CF=40),
        so this test covers movement *around* buildings, not *through* them.
        See TestDowntownBuildingMoves for building entry/exit validation.
        """
        from tests.conftest import load_board_for_trace
        from tests.sim_validation.test_legal_moves import (
            validate_legal_moves, format_mismatch_diagnostic,
        )

        trace = downtown_walk_trace
        board = load_board_for_trace(trace, megamek_dir)
        failures = []
        diagnostics = []
        validated = 0
        building_steps = 0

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
                                          board=board)
            if result.skipped_partial_move:
                continue
            validated += 1

            # Track steps where the unit is adjacent to or inside a building
            ux, uy = result.unit_pos[0], result.unit_pos[1]
            if board.has_building(ux, uy):
                building_steps += 1

            if not result.tier2_passed:
                failures.append(
                    f"step {step.step_idx} entity {active_id} at "
                    f"({result.unit_pos[0]},{result.unit_pos[1]},f={result.unit_pos[2]}): "
                    f"{len(result.java_only_hexes)} missing destination hexes"
                )
                diag = format_mismatch_diagnostic(result, obs, board)
                if diag and len(diagnostics) < 3:
                    diagnostics.append(diag)

        print(f"\nDowntown walk: {validated} steps validated, "
              f"{building_steps} in building hexes")
        assert validated > 0, "No movement steps validated"
        assert not failures, (
            f"Tier 2 FAIL: {len(failures)}/{validated} steps have missing destinations.\n"
            + "\n".join(failures[:10])
            + ("\n\nDiagnostics:\n" + "\n\n".join(diagnostics) if diagnostics else "")
        )


@pytest.mark.validation
class TestDowntownDamagedPatrol:
    """Legal moves + firing on Downtown with reduced armor and naive firing."""

    def test_downtown_damaged_legal_moves(self, downtown_damaged_trace, megamek_dir):
        from tests.conftest import load_board_for_trace
        from tests.sim_validation.test_legal_moves import (
            validate_legal_moves, format_mismatch_diagnostic,
        )
        from tests.sim_validation.reconstruct import extract_unit_state, reconstruct_unit

        trace = downtown_damaged_trace
        board = load_board_for_trace(trace, megamek_dir)
        failures = []
        diagnostics = []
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
                                          board=board)
            if result.skipped_partial_move:
                continue
            validated += 1
            if not result.tier2_passed:
                failures.append(
                    f"step {step.step_idx} entity {active_id} at "
                    f"({result.unit_pos[0]},{result.unit_pos[1]},f={result.unit_pos[2]}): "
                    f"{len(result.java_only_hexes)} missing destination hexes"
                )
                # Diagnostic: dump unit state to identify root cause
                java_unit = extract_unit_state(obs, owner)
                if java_unit:
                    su = reconstruct_unit(java_unit, "Trebuchet TBT-5S")
                    java_hexes = {(m["dest_x"], m["dest_y"])
                                  for m in obs.get("legal_moves", [])}
                    all_same_hex = (len(java_hexes) == 1
                                    and java_hexes == {(su.x, su.y)})
                    print(f"\n  DIAG step {step.step_idx}: "
                          f"java={result.java_move_count} sim={result.sim_move_count}"
                          f" all_same_hex={all_same_hex}")
                    print(f"    walk_mp={su.walk_mp} run_mp={su.run_mp}"
                          f" override={getattr(su, '_mp_walk_override', 'UNSET')}"
                          f" java_mp_walk={java_unit.get('mp_walk')}"
                          f" java_mp_run={java_unit.get('mp_run')}")
                    print(f"    gyro={su.gyro_hits} prone={su.prone}"
                          f" shutdown={su.shutdown} heat={su.heat}")
                    print(f"    hip={su.hip_hits} leg_act={su.leg_actuator_hits}")
                    destroyed = [i for i in range(8) if su.loc_destroyed[i]]
                    print(f"    destroyed_locs={destroyed}")

                diag = format_mismatch_diagnostic(result, obs, board)
                if diag and len(diagnostics) < 3:
                    diagnostics.append(diag)

        assert validated > 0, "No movement steps validated"
        assert not failures, (
            f"Tier 2 FAIL: {len(failures)}/{validated} steps have missing destinations.\n"
            + "\n".join(failures[:10])
            + ("\n\nDiagnostics:\n" + "\n\n".join(diagnostics) if diagnostics else "")
        )

    def test_downtown_damaged_firing(self, downtown_damaged_trace, megamek_dir):
        from tests.conftest import load_board_for_trace
        from megamek_gym.sim.los import LosTable
        from tests.sim_validation.test_firing import validate_firing_single_round

        trace = downtown_damaged_trace
        board = load_board_for_trace(trace, megamek_dir)
        los_table = LosTable(board)
        rl_owner_id = trace.rl_owner_id
        assert rl_owner_id >= 0, "Could not determine RL owner ID"

        rounds_with_firing = 0
        fireable_matches = 0
        fireable_total = 0
        tn_matches = 0
        tn_total = 0
        mismatches = []

        for step in trace.steps:
            obs = step.raw_obs
            if obs.get("terminated") or obs.get("truncated"):
                continue
            if not obs.get("firing_report"):
                continue

            rounds_with_firing += 1
            comparisons = validate_firing_single_round(
                obs, rl_owner_id, board=board, los_table=los_table,
            )

            for comp in comparisons:
                if comp.skipped:
                    continue
                fireable_matches += comp.fireable_match_count
                fireable_total += comp.fireable_total
                tn_matches += comp.tn_match_count
                tn_total += comp.tn_total

                for w in comp.weapons:
                    if not w.fireable_match:
                        mismatches.append(
                            f"Round {comp.round_num} {comp.entity_label} "
                            f"{w.weapon_name} loc={w.location}: "
                            f"java_fireable={w.java_can_fire and not w.java_impossible} "
                            f"python_fireable={w.python_can_fire}"
                        )
                    elif w.tn_match is False:
                        mismatches.append(
                            f"Round {comp.round_num} {comp.entity_label} "
                            f"{w.weapon_name}: java_tn={w.java_tn} "
                            f"python_tn={w.python_tn} (delta={w.tn_delta:+d})"
                        )

        print(f"\nDowntown firing: {rounds_with_firing} rounds, "
              f"fireability {fireable_matches}/{fireable_total}, "
              f"TNs {tn_matches}/{tn_total}")

        assert rounds_with_firing > 0, (
            "No rounds with firing_report in downtown damaged trace"
        )
        assert not mismatches, (
            f"{len(mismatches)} mismatches.\n"
            + "\n".join(mismatches[:10])
        )


@pytest.mark.validation
class TestDowntownBuildingMoves:
    """Legal move validation with building entry/exit using Jenner (35t < CF=40)."""

    def test_downtown_building_legal_moves(self, downtown_building_trace, megamek_dir):
        from tests.conftest import load_board_for_trace
        from tests.sim_validation.test_legal_moves import (
            validate_legal_moves, format_mismatch_diagnostic,
        )

        trace = downtown_building_trace
        board = load_board_for_trace(trace, megamek_dir)
        failures = []
        diagnostics = []
        validated = 0
        building_steps = 0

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

            result = validate_legal_moves(
                obs, owner, step.step_idx,
                board=board,
                rl_template="Jenner JR7-D",
                opponent_template="Jenner JR7-D",
            )
            if result.skipped_partial_move:
                continue
            validated += 1

            ux, uy = result.unit_pos[0], result.unit_pos[1]
            if board.has_building(ux, uy):
                building_steps += 1

            if not result.tier2_passed:
                failures.append(
                    f"step {step.step_idx} entity {active_id} at "
                    f"({ux},{uy},f={result.unit_pos[2]}): "
                    f"{len(result.java_only_hexes)} missing destinations"
                )
                diag = format_mismatch_diagnostic(result, obs, board)
                if diag and len(diagnostics) < 3:
                    diagnostics.append(diag)

        print(f"\nDowntown building moves: {validated} steps validated, "
              f"{building_steps} in building hexes")
        assert validated > 0, "No movement steps validated"
        assert building_steps > 0, (
            "No steps inside building hexes — waypoints may not cross buildings"
        )
        assert not failures, (
            f"Tier 2 FAIL: {len(failures)}/{validated} steps have missing destinations.\n"
            + "\n".join(failures[:10])
            + ("\n\nDiagnostics:\n" + "\n\n".join(diagnostics) if diagnostics else "")
        )
