"""Observation and move feature cross-validation tests.

Deselected by default; run with:

    poetry run pytest -m validation --megamek-dir ../megamek
"""

from __future__ import annotations

import pytest


@pytest.mark.validation
class TestMoveFeatures:
    """Per-move feature cross-validation (distance, weapon arcs) on walk patrol."""

    def test_move_features_walk_patrol(self, walk_patrol_trace):
        from tests.sim_validation.test_move_features import validate_move_features

        trace = walk_patrol_trace
        total_dist = 0
        total_arc = 0
        all_dist_mismatches = []
        all_arc_mismatches = []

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

            result = validate_move_features(obs, owner)
            total_dist += result.distance_checks
            total_arc += result.arc_checks
            all_dist_mismatches.extend(result.distance_mismatches)
            all_arc_mismatches.extend(result.arc_mismatches)

        assert total_dist > 0, "No distance checks performed"
        assert total_arc > 0, "No arc checks performed"
        assert not all_dist_mismatches, (
            f"{len(all_dist_mismatches)} distance mismatches out of {total_dist}. "
            f"First: {all_dist_mismatches[0]}"
        )
        assert not all_arc_mismatches, (
            f"{len(all_arc_mismatches)} arc mismatches out of {total_arc}. "
            f"First: {all_arc_mismatches[0]}"
        )


@pytest.mark.validation
class TestObsFeatures:
    """127-dim observation feature vector end-to-end validation on walk patrol."""

    def test_obs_features_walk_patrol(self, walk_patrol_trace):
        from tests.sim_validation.test_obs_features import validate_obs_features

        trace = walk_patrol_trace
        validated = 0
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

            result = validate_obs_features(obs, owner)
            if result.skipped:
                continue
            validated += 1
            for m in result.mismatches:
                all_mismatches.append(f"step {step.step_idx}: {m}")

        assert validated > 0, "No observation steps validated"
        assert not all_mismatches, (
            f"{len(all_mismatches)} feature mismatches across {validated} steps. "
            f"First: {all_mismatches[0]}"
        )
