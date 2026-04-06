"""Line of sight cross-validation tests.

Deselected by default; run with:

    poetry run pytest -m validation --megamek-dir ../megamek
"""

from __future__ import annotations

import pytest


@pytest.mark.validation
class TestLosWalkPatrol:
    """Both mechs walk scripted waypoints; validate LOS at every step."""

    def test_los_walk_patrol(self, walk_patrol_trace):
        from megamek_gym.sim.board import BOARD
        from megamek_gym.sim.los import LosTable
        from tests.sim_validation.test_los import validate_los

        trace = walk_patrol_trace
        los_table = LosTable(BOARD)
        total_checks = 0
        all_mismatches = []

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

            result = validate_los(obs, los_table, owner)
            total_checks += result.total_checks
            all_mismatches.extend(result.mismatches)

        assert total_checks > 0, "No LOS checks performed"
        assert not all_mismatches, (
            f"{len(all_mismatches)} LOS mismatches out of {total_checks}. "
            f"First: {all_mismatches[0]}"
        )


@pytest.mark.validation
class TestLosMountainWalkPatrol:
    """LOS validation on Desert Mountain 2 -- high elevation, rough terrain."""

    def test_los_mountain_walk_patrol(self, mountain_walk_patrol_trace, megamek_dir):
        from megamek_gym.sim.los import LosTable
        from tests.conftest import load_board_for_trace
        from tests.sim_validation.test_los import validate_los

        trace = mountain_walk_patrol_trace
        board = load_board_for_trace(trace, megamek_dir)
        los_table = LosTable(board)
        total_checks = 0
        all_mismatches = []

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

            result = validate_los(obs, los_table, owner)
            total_checks += result.total_checks
            all_mismatches.extend(result.mismatches)

        assert total_checks > 0, "No LOS checks performed"
        assert not all_mismatches, (
            f"{len(all_mismatches)} LOS mismatches out of {total_checks}. "
            f"First: {all_mismatches[0]}"
        )
