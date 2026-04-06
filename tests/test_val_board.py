"""Board and terrain cross-validation tests.

Deselected by default; run with:

    poetry run pytest -m validation --megamek-dir ../megamek
"""

from __future__ import annotations

import pytest


@pytest.mark.validation
class TestBoard:
    def test_board(self, java_trace):
        from tests.sim_validation.test_board import validate_board

        first_obs = java_trace.steps[0].raw_obs
        result = validate_board(first_obs)

        assert result.dimension_mismatch is None, (
            f"Board dimension mismatch: {result.dimension_mismatch}"
        )
        assert not result.elevation_mismatches, (
            f"{len(result.elevation_mismatches)} elevation mismatches. "
            f"First: {result.elevation_mismatches[0]}"
        )
        assert not result.terrain_mismatches, (
            f"{len(result.terrain_mismatches)} terrain mismatches. "
            f"First: {result.terrain_mismatches[0]}"
        )


@pytest.mark.validation
class TestBoardMountain:
    def test_board(self, mountain_walk_patrol_trace, megamek_dir):
        from tests.conftest import load_board_for_trace
        from tests.sim_validation.test_board import validate_board

        trace = mountain_walk_patrol_trace
        board = load_board_for_trace(trace, megamek_dir)
        first_obs = trace.steps[0].raw_obs

        result = validate_board(first_obs, board=board)

        assert result.dimension_mismatch is None, (
            f"Board dimension mismatch: {result.dimension_mismatch}"
        )
        assert not result.elevation_mismatches, (
            f"{len(result.elevation_mismatches)} elevation mismatches. "
            f"First: {result.elevation_mismatches[0]}"
        )
        assert not result.terrain_mismatches, (
            f"{len(result.terrain_mismatches)} terrain mismatches. "
            f"First: {result.terrain_mismatches[0]}"
        )
