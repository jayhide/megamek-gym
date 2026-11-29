"""Downtown (City) board cross-validation tests.

Validates legal moves, firing, and LOS on City (Downtown) — the only
supported board with buildings (light/medium/heavy/hardened).

Position-based tests probe every hex on the board via inject_state,
comparing Java vs sim legal moves. No game advancement, no PSR risk —
fully deterministic.

Deselected by default; run with:

    poetry run pytest -m validation --megamek-dir ../megamek -k downtown
"""

from __future__ import annotations

import pytest

#: Tier 2 residual of the roof probes: Java (hex, facing) destinations the
#: sim's list lacks, per probe (x, y, facing) and verified cause
#: (``tests/sim_validation/roof_paths.py``). Since 2026-11-29 the RL list's
#: collapse filter is Java's (own mass at the start hex,
#: ``movement._rl_will_building_collapse``) on the one path the sim keeps per
#: end state, as Java filters the one it keeps -- and of the paths with the
#: same MP and hexes moved the sim's is not always Java's: where the sim's
#: begins with a turn in the start hex (``turn``) or comes back through it
#: (``return``) and Java's does not, the end state is dropped here and not
#: there. (The other direction, sim-only, is counted on the Java state corpus:
#: ``tests/test_legal_list_fixes.py`` ``STRUCTURE_LEFT``.) Exact per probe;
#: an end state the cause does not explain comes out as ``unverified: ...``
#: and fails the comparison. Keyed by the other unit's hex: the harness seats
#: the probed unit on either side from run to run (``roof_paths.other_unit_hex``),
#: and both seatings were collected. Trebuchet: 21 in 8 probes / 21 in 9;
#: Jenner: 8 in 2 either way.
ROOF_PATH_IDENTITY = {
    "Trebuchet TBT-5S": {
        (1, 15): {
            (2, 1, 3): {"turn": 4},
            (3, 0, 3): {"turn": 4},
            (3, 11, 3): {"turn": 1},
            (4, 12, 3): {"return": 1},
            (5, 11, 3): {"turn": 1},
            (6, 11, 3): {"turn": 7},
            (11, 15, 3): {"turn": 1},
            (13, 3, 3): {"turn": 2},
        },
        (13, 1): {
            (0, 15, 3): {"turn": 1},
            (2, 1, 3): {"turn": 4},
            (3, 0, 3): {"turn": 4},
            (3, 11, 3): {"turn": 1},
            (4, 12, 3): {"return": 1},
            (5, 11, 3): {"turn": 1},
            (6, 11, 3): {"turn": 7},
            (11, 15, 3): {"turn": 1},
            (13, 3, 3): {"turn": 1},
        },
    },
    "Jenner JR7-D": {
        (1, 15): {(4, 8, 3): {"turn": 4}, (6, 11, 3): {"turn": 4}},
        (13, 1): {(4, 8, 3): {"turn": 4}, (6, 11, 3): {"turn": 4}},
    },
}


def _assert_roof_residual(probes, board, unit, validated, failures, diagnostics):
    """Tier 2 on every probe but the pinned roof probes, and on those the
    missing destinations counted by cause."""
    from tests.sim_validation.roof_paths import java_only_by_cause, other_unit_hex

    pin = ROOF_PATH_IDENTITY[unit][other_unit_hex(probes)]
    got = java_only_by_cause(probes, board, unit, by_mode=False)
    detail = (f"Tier 2: {len(failures)}/{validated} positions have missing destinations.\n"
              + "\n".join(failures[:20])
              + ("\n\nDiagnostics:\n" + "\n\n".join(diagnostics) if diagnostics else ""))
    assert got == pin, f"{got}\n{detail}"
    assert len(failures) == len(pin), detail


@pytest.mark.validation
class TestDowntownTrebuchetPositions:
    """Legal move validation at all Downtown hexes with Trebuchet (50t).

    From the ground the Trebuchet cannot get onto any downtown building
    (light / medium collapse under 50t + 10t margin, heavy / hardened roofs
    are more than 2 levels up).  Building hexes are still probed:
    inject_state places the mech on that hex's roof, and on the heavy
    (CF 90) and hardened (CF 120) blocks it walks roof to roof with no PSR.
    """

    def test_all_positions(self, downtown_trebuchet_probes, megamek_dir):
        from tests.conftest import load_board_for_trace, validate_position_probes

        probes = downtown_trebuchet_probes
        board = load_board_for_trace(probes, megamek_dir)
        validated, failures, diagnostics = validate_position_probes(
            probes, board, "Trebuchet TBT-5S", "Trebuchet TBT-5S",
        )

        print(f"\nDowntown Trebuchet: {validated}/{len(probes.probes)} positions validated")
        assert validated > 0, "No positions validated"
        _assert_roof_residual(probes, board, "Trebuchet TBT-5S", validated, failures, diagnostics)


@pytest.mark.stochastic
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
class TestDowntownJennerPositions:
    """Legal move validation at all Downtown hexes with Jenner (35t, jump 5).

    The Jenner can jump onto building roofs that carry it (35t + 10t
    margin <= CF) and walk roof to roof from there with no PSR.
    inject_state places the mech on the probed hex's roof (climb mode ON).
    """

    def test_all_positions(self, downtown_jenner_probes, megamek_dir):
        from tests.conftest import load_board_for_trace, validate_position_probes

        probes = downtown_jenner_probes
        board = load_board_for_trace(probes, megamek_dir)
        validated, failures, diagnostics = validate_position_probes(
            probes, board, "Jenner JR7-D", "Jenner JR7-D",
        )

        print(f"\nDowntown Jenner: {validated}/{len(probes.probes)} positions validated")
        assert validated > 0, "No positions validated"
        _assert_roof_residual(probes, board, "Jenner JR7-D", validated, failures, diagnostics)
