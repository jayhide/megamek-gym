"""PSR and fall mechanics cross-validation tests.

Deselected by default; run with:

    poetry run pytest -m validation --megamek-dir ../megamek
"""

from __future__ import annotations

import pytest


@pytest.mark.validation
class TestPSRFalls:
    """Deterministic PSR/fall cross-validation.

    Uses state injection (gyro_hits, hip actuator damage, low armor) to
    create guaranteed fall/PSR scenarios and validates Java state transitions.
    """

    def test_gyro_destroyed_injection(self, gyro_destroyed_trace):
        """Verify gyro_hits=2 injection is reflected in first observation."""
        from tests.sim_validation.reconstruct import extract_crit_state

        trace = gyro_destroyed_trace
        first_obs = trace.steps[0].raw_obs
        for owner_id in (trace.rl_owner_id, 1 - trace.rl_owner_id):
            crit = extract_crit_state(first_obs, owner_id)
            assert crit is not None, f"owner={owner_id}: no crit_state"
            assert crit.get("gyro_hits", 0) == 2, (
                f"owner={owner_id}: gyro_hits={crit.get('gyro_hits')} "
                f"(expected 2 from injection)"
            )

    def test_gyro_destroyed_implies_prone(self, gyro_destroyed_trace):
        """Combat gyro destruction (transition to 2 hits) -> unit falls."""
        from tests.sim_validation.test_psr_falls import (
            validate_gyro_destroyed_implies_prone,
        )

        trace = gyro_destroyed_trace
        for owner_id in (trace.rl_owner_id, 1 - trace.rl_owner_id):
            errors = validate_gyro_destroyed_implies_prone(
                trace.steps, owner_id,
            )
            assert not errors, (
                f"owner={owner_id}: {len(errors)} violations. "
                f"First: {errors[0]}"
            )

    def test_hip_injection(self, hip_damaged_trace):
        """Verify hip_hits injection is reflected in first observation."""
        from tests.sim_validation.reconstruct import extract_crit_state

        trace = hip_damaged_trace
        first_obs = trace.steps[0].raw_obs
        crit = extract_crit_state(first_obs, trace.rl_owner_id)
        assert crit is not None, "no crit_state in first observation"

        rl = crit.get("right_leg", {})
        assert rl.get("hip_hits", 0) == 1, (
            f"right_leg hip_hits={rl.get('hip_hits')} (expected 1 from injection)"
        )

    def test_hip_reduces_mp(self, hip_damaged_trace):
        """Hip hit halves walk MP: ceil(5/2) = 3 for TBT-5S."""
        from tests.sim_validation.test_psr_falls import validate_hip_mp_reduction

        trace = hip_damaged_trace
        errors = validate_hip_mp_reduction(
            trace.steps, trace.rl_owner_id,
            expected_walk_mp=3,
        )
        assert not errors, (
            f"{len(errors)} MP errors. First: {errors[0]}"
        )

    def test_falls_have_triggers(self, damaged_patrol_trace):
        """Every fall in damaged trace has a valid PSR trigger."""
        from tests.sim_validation.test_psr_falls import validate_psr_fall_trace

        trace = damaged_patrol_trace
        result = validate_psr_fall_trace(trace.steps, trace.rl_owner_id)

        print(f"\nPSR/Fall: {result.fall_events} falls, "
              f"{result.stand_events} stand-ups")
        for note in result.notes[:10]:
            print(f"  {note}")

        assert not result.unexplained_falls, (
            f"{len(result.unexplained_falls)} unexplained falls. "
            f"First: {result.unexplained_falls[0]}"
        )

    def test_stand_requires_mp(self, damaged_patrol_trace):
        """Stand-up requires walk_mp >= 2."""
        from tests.sim_validation.test_psr_falls import validate_psr_fall_trace

        trace = damaged_patrol_trace
        result = validate_psr_fall_trace(trace.steps, trace.rl_owner_id)

        assert not result.stand_mp_errors, (
            f"{len(result.stand_mp_errors)} stand-up MP errors. "
            f"First: {result.stand_mp_errors[0]}"
        )

    def test_falls_occurred(self, gyro_destroyed_trace):
        """Liveness: at least 1 fall in the gyro-destroyed trace."""
        from tests.sim_validation.test_psr_falls import validate_psr_fall_trace

        trace = gyro_destroyed_trace
        result = validate_psr_fall_trace(trace.steps, trace.rl_owner_id)

        print(f"\nPSR/Fall liveness: {result.fall_events} falls, "
              f"{result.stand_events} stand-ups")

        assert result.fall_events > 0, (
            "No falls observed despite destroyed gyros and low armor -- "
            "test fixture may not be generating combat"
        )


@pytest.mark.validation
class TestPSRFallsMountain:
    """PSR/fall validation on Desert Mountain 2 -- elevation changes, rough terrain."""

    def test_falls_have_triggers(self, mountain_damaged_patrol_trace):
        """Every fall in damaged trace has a valid PSR trigger."""
        from tests.sim_validation.test_psr_falls import validate_psr_fall_trace

        trace = mountain_damaged_patrol_trace
        result = validate_psr_fall_trace(trace.steps, trace.rl_owner_id)

        print(f"\nMountain PSR/Fall: {result.fall_events} falls, "
              f"{result.stand_events} stand-ups")
        for note in result.notes[:10]:
            print(f"  {note}")

        assert not result.unexplained_falls, (
            f"{len(result.unexplained_falls)} unexplained falls. "
            f"First: {result.unexplained_falls[0]}"
        )

    def test_stand_requires_mp(self, mountain_damaged_patrol_trace):
        """Stand-up requires walk_mp >= 2."""
        from tests.sim_validation.test_psr_falls import validate_psr_fall_trace

        trace = mountain_damaged_patrol_trace
        result = validate_psr_fall_trace(trace.steps, trace.rl_owner_id)

        assert not result.stand_mp_errors, (
            f"{len(result.stand_mp_errors)} stand-up MP errors. "
            f"First: {result.stand_mp_errors[0]}"
        )

    def test_falls_occurred(self, mountain_damaged_patrol_trace):
        """Liveness: mountain terrain + low armor + combat should produce falls."""
        from tests.sim_validation.test_psr_falls import validate_psr_fall_trace

        trace = mountain_damaged_patrol_trace
        result = validate_psr_fall_trace(trace.steps, trace.rl_owner_id)

        print(f"\nMountain PSR/Fall liveness: {result.fall_events} falls, "
              f"{result.stand_events} stand-ups")

        assert result.fall_events > 0, (
            "No falls observed on mountain map despite low armor and naive firing -- "
            "elevation changes and combat should produce falls"
        )

    def test_no_elevation_psr(self, mountain_walk_patrol_trace, megamek_dir):
        """Elevation changes on Desert Mountain 2 must NOT trigger PSR.

        Java only applies elevation PSR on cliff terrain (hasCliffTopTowards).
        Desert Mountain 2 has no cliff terrain, so all moves should have
        success_probability=1.0 (unless they enter water).
        """
        from tests.conftest import load_board_for_trace
        from tests.sim_validation.test_psr_falls import validate_no_elevation_psr

        trace = mountain_walk_patrol_trace
        board = load_board_for_trace(trace, megamek_dir)
        result = validate_no_elevation_psr(
            trace.steps, trace.rl_owner_id, board,
        )

        print(f"\nElevation PSR check: {result['steps_checked']} steps, "
              f"{result['moves_with_elev2']} moves with elev diff >= 2")

        assert result["steps_checked"] > 0, "No movement steps checked"
        assert result["moves_with_elev2"] > 0, (
            "No moves with 2+ elevation change found -- test has no coverage"
        )
        assert not result["errors"], (
            f"{len(result['errors'])} moves have PSR from elevation "
            f"(should be 0 -- no cliff terrain).\n"
            + "\n".join(result["errors"][:10])
        )


@pytest.mark.validation
class TestPSRFallsRollLog:
    """PSR/fall validation using roll_log for precise firing-phase damage attribution.

    Enables 'firing_damage_20plus' trigger classification (previously excluded
    as 'damage_20plus' due to cross-phase ambiguity in observation deltas).
    """

    def test_gyro_destroyed_auto_fall_with_roll_log(self, gyro_destroyed_trace):
        """With gyro_hits=2, any firing-phase PSR trigger must cause a fall."""
        from tests.sim_validation.test_psr_falls import (
            validate_gyro_destroyed_auto_fall_with_roll_log,
        )

        trace = gyro_destroyed_trace
        for owner_id in (trace.rl_owner_id, 1 - trace.rl_owner_id):
            result = validate_gyro_destroyed_auto_fall_with_roll_log(
                trace.steps, owner_id,
            )

            print(f"\nGyro auto-fall (roll_log) owner={owner_id}: "
                  f"{result['standing_with_trigger']} triggers, "
                  f"{result['fell_after_trigger']} falls")

            assert not result["errors"], (
                f"owner={owner_id}: {len(result['errors'])} auto-fall errors.\n"
                + "\n".join(result["errors"][:10])
            )

    def test_falls_have_triggers_with_roll_log(self, damaged_patrol_trace):
        """Every fall has a valid trigger (using roll_log for damage attribution)."""
        from tests.sim_validation.test_psr_falls import (
            validate_psr_fall_trace_with_roll_log,
        )

        trace = damaged_patrol_trace
        result = validate_psr_fall_trace_with_roll_log(
            trace.steps, trace.rl_owner_id,
        )

        print(f"\nPSR/Fall (roll_log): {result.fall_events} falls, "
              f"{result.stand_events} stand-ups")
        for note in result.notes[:10]:
            print(f"  {note}")

        assert not result.unexplained_falls, (
            f"{len(result.unexplained_falls)} unexplained falls.\n"
            + "\n".join(result.unexplained_falls[:10])
        )
