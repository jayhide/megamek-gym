"""Legal move enumeration cross-validation tests — tiered structure.

Three tiers of validation, in priority order:

  Tier 1 — No Illegal Moves (Critical)
    Every sim-generated (x,y,facing) must be legal in Java.
    Uses inline validate_moves results collected during trace playback.

  Tier 2 — Destination Coverage (Important)
    Sim must reach every hex Java can reach (zero java-only hexes).
    Sim-only hexes are acceptable (their legality is verified by Tier 1).

  Tier 3 — Path Optimality (Nice-to-have)
    Sim paths should not be less optimal (higher MP) than Java's.
    Sim-more-optimal paths are fine. Reports as warning, not hard failure.

Deselected by default; run with:

    poetry run pytest -m validation --megamek-dir ../megamek
"""

from __future__ import annotations

import logging
import warnings

import pytest

from tests.sim_validation.test_legal_moves import validate_legal_moves

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _iter_validated_results(trace, board=None, rl_template="Trebuchet TBT-5S",
                            opponent_template="Trebuchet TBT-5S"):
    """Yield (step, LegalMoveResult) for every non-skipped movement step."""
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
            rl_template=rl_template,
            opponent_template=opponent_template,
        )
        if result.skipped_partial_move:
            continue
        yield step, result


def _check_move_validation(trace, trace_name: str):
    """Assert no illegal sim moves found in a trace's inline validation results."""
    validation = getattr(trace, "move_validation", None)
    if not validation:
        return  # no validation data (e.g. java_trace which is single-bot)

    total_moves = sum(v.total_moves for v in validation)
    total_illegal = sum(len(v.illegal) for v in validation)

    failures = []
    for v in validation:
        if v.illegal:
            failures.append(
                f"step {v.step_idx}: {len(v.illegal)}/{v.total_moves} illegal\n"
                + "\n".join(f"    {d}" for d in v.illegal[:5])
            )

    print(f"\n[{trace_name}] Validated {total_moves} sim moves "
          f"across {len(validation)} steps, {total_illegal} illegal")

    assert not failures, (
        f"[{trace_name}] {total_illegal} illegal sim moves across "
        f"{len(failures)}/{len(validation)} steps:\n"
        + "\n".join(failures[:10])
    )


# ---------------------------------------------------------------------------
# Tier 1 — No Illegal Moves (Critical)
# ---------------------------------------------------------------------------

@pytest.mark.validation
class TestTier1NoIllegalMoves:
    """Every sim-generated move must be legal in Java.

    Uses inline ``validate_moves`` results from Java's pathfinders,
    collected during trace playback. A single illegal move is a hard failure.
    """

    def test_walk_patrol(self, walk_patrol_trace):
        _check_move_validation(walk_patrol_trace, "walk_patrol")

    def test_run_patrol(self, run_patrol_trace):
        _check_move_validation(run_patrol_trace, "run_patrol")

    def test_prone_patrol(self, prone_patrol_trace):
        _check_move_validation(prone_patrol_trace, "prone_patrol")

    def test_mountain_walk(self, mountain_walk_patrol_trace):
        _check_move_validation(mountain_walk_patrol_trace, "mountain_walk")

    def test_mountain_run(self, mountain_run_patrol_trace):
        _check_move_validation(mountain_run_patrol_trace, "mountain_run")

    def test_jr7d_walk(self, jr7d_walk_patrol_trace):
        _check_move_validation(jr7d_walk_patrol_trace, "jr7d_walk")

    def test_jr7d_jump(self, jr7d_jump_patrol_trace):
        _check_move_validation(jr7d_jump_patrol_trace, "jr7d_jump")

    def test_downtown_walk(self, downtown_walk_trace):
        _check_move_validation(downtown_walk_trace, "downtown_walk")

    def test_downtown_building(self, downtown_building_trace):
        _check_move_validation(downtown_building_trace, "downtown_building")


# ---------------------------------------------------------------------------
# Tier 2 — Destination Coverage (Important)
# ---------------------------------------------------------------------------

@pytest.mark.validation
class TestTier2DestinationCoverage:
    """Sim must cover all Java destinations (hexes and facings).

    Zero java-only hexes and zero java-only facings required — the agent
    must not be trained on a subset of available (destination, facing) options.
    Sim-only hexes/facings are acceptable (their legality is verified by Tier 1).
    """

    def _assert_coverage(self, trace, board=None, **kwargs):
        from tests.sim_validation.test_legal_moves import format_mismatch_diagnostic
        failures = []
        diagnostics = []
        validated = 0
        total_sim_only = 0
        for step, result in _iter_validated_results(trace, board=board, **kwargs):
            validated += 1
            total_sim_only += len(result.sim_only_hexes)
            if not result.tier2_passed:
                # Separate java-only hexes from java-only facings at shared hexes
                shared_hex_set = (
                    {(m["dest_x"], m["dest_y"]) for m in result._java_moves}
                    & {(m["dest_x"], m["dest_y"]) for m in result._sim_moves}
                )
                java_only_facing_at_shared = [
                    xyf for xyf in result.java_only_moves
                    if (xyf[0], xyf[1]) in shared_hex_set
                ]
                parts = []
                if result.java_only_hexes:
                    parts.append(
                        f"{len(result.java_only_hexes)} missing hexes"
                    )
                if java_only_facing_at_shared:
                    parts.append(
                        f"{len(java_only_facing_at_shared)} missing facings "
                        f"at shared hexes"
                    )
                failures.append(
                    f"step {step.step_idx} at "
                    f"({result.unit_pos[0]},{result.unit_pos[1]},f={result.unit_pos[2]}): "
                    + ", ".join(parts)
                )
                # Collect rich diagnostics
                if board is not None:
                    diag = format_mismatch_diagnostic(
                        result, step.raw_obs, board)
                    if diag:
                        diagnostics.append(diag)
                    # Dump raw Java move entries for java-only hexes
                    for hx, hy in sorted(result.java_only_hexes):
                        java_entries = [
                            m for m in result._java_moves
                            if m["dest_x"] == hx and m["dest_y"] == hy
                        ]
                        for jm in java_entries:
                            diagnostics.append(
                                f"  RAW java move to ({hx},{hy}): {jm}")
                    # Dump pre_filter entries for java-only hexes
                    pre_filter = step.raw_obs.get(
                        "pre_filter_legal_moves", [])
                    for hx, hy in sorted(result.java_only_hexes):
                        pf_entries = [
                            pf for pf in pre_filter
                            if pf.get("dest_x") == hx
                            and pf.get("dest_y") == hy
                        ]
                        for pf in pf_entries:
                            diagnostics.append(
                                f"  PRE-FILTER ({hx},{hy}): {pf}")
        assert validated > 0, "No movement steps validated"
        if total_sim_only:
            print(f"\n  Info: {total_sim_only} total sim-only hexes "
                  f"across {validated} steps (OK — legal per Tier 1)")
        if diagnostics:
            diag_str = "\n".join(diagnostics)
        else:
            diag_str = ""
        assert not failures, (
            f"Tier 2 FAIL: {len(failures)}/{validated} steps have missing destinations.\n"
            + "\n".join(failures[:10])
            + ("\n\nDiagnostics:\n" + diag_str if diag_str else "")
        )

    def test_walk_patrol(self, walk_patrol_trace):
        self._assert_coverage(walk_patrol_trace)

    def test_run_patrol(self, run_patrol_trace):
        self._assert_coverage(run_patrol_trace)

    def test_prone_patrol(self, prone_patrol_trace):
        """Prone movement: asserts full destination coverage.

        Sim-only hexes are common on prone steps due to has_just_stood
        pathfinding differences; they are tolerated as long as they are
        legal (Tier 1).
        """
        from tests.sim_validation.test_legal_moves import diagnose_prone_extras
        from tests.sim_validation.reconstruct import extract_unit_state

        trace = prone_patrol_trace
        rl_owner = trace.rl_owner_id
        failures = []
        validated = 0
        diagnostics = []

        for step, result in _iter_validated_results(trace):
            active_id = step.raw_obs.get("active_entity_id", -1)
            owner = trace.entity_owners.get(active_id, -1)
            validated += 1
            if not result.tier2_passed:
                parts = []
                if result.java_only_hexes:
                    parts.append(f"{len(result.java_only_hexes)} missing hexes")
                java_only_facing_count = len(result.java_only_moves) - len(result.java_only_hexes) * 6
                # More precise: count java-only facings at shared hexes
                shared_hex_set = (
                    {(m["dest_x"], m["dest_y"]) for m in result._java_moves}
                    & {(m["dest_x"], m["dest_y"]) for m in result._sim_moves}
                )
                java_only_facing_at_shared = [
                    xyf for xyf in result.java_only_moves
                    if (xyf[0], xyf[1]) in shared_hex_set
                ]
                if java_only_facing_at_shared:
                    parts.append(
                        f"{len(java_only_facing_at_shared)} missing facings "
                        f"at shared hexes"
                    )
                failures.append(
                    f"step {step.step_idx} at "
                    f"({result.unit_pos[0]},{result.unit_pos[1]},f={result.unit_pos[2]}): "
                    + ", ".join(parts)
                )
            if owner != rl_owner:
                continue

            # Diagnostic output for prone sim-only hexes
            if result.unit_prone and result.sim_only_hexes:
                diag = diagnose_prone_extras(
                    result, result._sim_moves, result._walk_mp,
                )
                if diag:
                    diagnostics.append(diag)

        assert validated > 0, "No movement steps validated"
        if diagnostics:
            print(f"\nProne sim-only diagnostics ({len(diagnostics)} steps):")
            for d in diagnostics:
                print(d)
        assert not failures, (
            f"Tier 2 FAIL: {len(failures)}/{validated} steps have missing destinations.\n"
            + "\n".join(failures[:10])
        )

    def test_mountain_walk(self, mountain_walk_patrol_trace, megamek_dir):
        from tests.conftest import load_board_for_trace
        board = load_board_for_trace(mountain_walk_patrol_trace, megamek_dir)
        self._assert_coverage(mountain_walk_patrol_trace, board=board)

    def test_mountain_run(self, mountain_run_patrol_trace, megamek_dir):
        from tests.conftest import load_board_for_trace
        board = load_board_for_trace(mountain_run_patrol_trace, megamek_dir)
        self._assert_coverage(mountain_run_patrol_trace, board=board)

    def test_jr7d_walk(self, jr7d_walk_patrol_trace):
        rl_template = jr7d_walk_patrol_trace.config.rl_unit
        opp_unit = jr7d_walk_patrol_trace.config.opponent_unit
        opp_template = opp_unit[0] if isinstance(opp_unit, list) else opp_unit
        self._assert_coverage(
            jr7d_walk_patrol_trace,
            rl_template=rl_template,
            opponent_template=opp_template,
        )

    def test_downtown_walk(self, downtown_walk_trace, megamek_dir):
        from tests.conftest import load_board_for_trace
        board = load_board_for_trace(downtown_walk_trace, megamek_dir)
        self._assert_coverage(downtown_walk_trace, board=board)


# ---------------------------------------------------------------------------
# Tier 3 — Path Optimality (Nice-to-have)
# ---------------------------------------------------------------------------

@pytest.mark.validation
class TestTier3PathOptimality:
    """Sim paths should not be less optimal (higher MP or higher PSR risk).

    Sim-more-optimal (lower MP, still legal) is fine.
    Sim-less-optimal, walk/run classification, or PSR mismatches are warnings.
    """

    def _assert_optimality(self, trace, board=None, **kwargs):
        less_optimal_total = 0
        more_optimal_total = 0
        walk_run_mismatch_total = 0
        psr_mismatch_total = 0
        validated = 0
        for step, result in _iter_validated_results(trace, board=board, **kwargs):
            validated += 1
            less_optimal_total += len(result.sim_less_optimal_paths)
            more_optimal_total += len(result.sim_more_optimal_paths)
            walk_run_mismatch_total += len(result.walk_run_mismatches)
            psr_mismatch_total += len(result.psr_mismatches)

        assert validated > 0, "No movement steps validated"
        if more_optimal_total:
            print(f"\n  Info: {more_optimal_total} sim-more-optimal paths (OK)")
        if less_optimal_total:
            warnings.warn(
                f"{less_optimal_total} sim-less-optimal paths "
                f"across {validated} steps",
                stacklevel=2,
            )
        if walk_run_mismatch_total:
            warnings.warn(
                f"{walk_run_mismatch_total} walk/run classification mismatches "
                f"across {validated} steps",
                stacklevel=2,
            )
        if psr_mismatch_total:
            warnings.warn(
                f"{psr_mismatch_total} PSR probability mismatches "
                f"across {validated} steps",
                stacklevel=2,
            )

    def test_walk_patrol(self, walk_patrol_trace):
        self._assert_optimality(walk_patrol_trace)

    def test_run_patrol(self, run_patrol_trace):
        self._assert_optimality(run_patrol_trace)

    def test_mountain_walk(self, mountain_walk_patrol_trace, megamek_dir):
        from tests.conftest import load_board_for_trace
        board = load_board_for_trace(mountain_walk_patrol_trace, megamek_dir)
        self._assert_optimality(mountain_walk_patrol_trace, board=board)

    def test_mountain_run(self, mountain_run_patrol_trace, megamek_dir):
        from tests.conftest import load_board_for_trace
        board = load_board_for_trace(mountain_run_patrol_trace, megamek_dir)
        self._assert_optimality(mountain_run_patrol_trace, board=board)

    def test_jr7d_walk(self, jr7d_walk_patrol_trace):
        rl_template = jr7d_walk_patrol_trace.config.rl_unit
        opp_unit = jr7d_walk_patrol_trace.config.opponent_unit
        opp_template = opp_unit[0] if isinstance(opp_unit, list) else opp_unit
        self._assert_optimality(
            jr7d_walk_patrol_trace,
            rl_template=rl_template,
            opponent_template=opp_template,
        )


# ---------------------------------------------------------------------------
# Stacking (orthogonal constraint)
# ---------------------------------------------------------------------------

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
