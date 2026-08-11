"""PSR and fall mechanics cross-validation tests.

Stochastic tests — deselected by default; run with:

    poetry run pytest -m stochastic --megamek-dir ../megamek
    poetry run pytest -m stochastic --megamek-dir ../megamek --sweep 10
"""

from __future__ import annotations

import pytest


@pytest.mark.stochastic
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


@pytest.mark.stochastic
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


@pytest.mark.stochastic
class TestPSRFallsRollLog:
    """PSR/fall validation using roll_log for precise firing-phase damage attribution.

    Enables 'firing_damage_20plus' trigger classification (previously excluded
    as 'damage_20plus' due to cross-phase ambiguity in observation deltas).
    """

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


@pytest.mark.stochastic
class TestPsrRollLog:
    """Validate roll_log psrs records: roll vs TN vs passed consistency,
    auto-fail sentinels, and fall-facing attachment."""

    def test_psr_roll_log_gyro(self, gyro_destroyed_trace):
        """Destroyed gyro makes the base PSR an auto-fail: records carry
        roll=-1, passed=False, and a fall facing once the entity drops.

        Consistency-only on the record count: the gyro trace's crippled
        units can trigger Forced Withdrawal and end the game before any
        PSR trigger fires (a guaranteed PSR count is asserted on
        melee_trace in TestPhysicalRollLog instead)."""
        from tests.sim_validation.reconstruct import extract_roll_log
        from tests.sim_validation.test_roll_log import validate_psrs_trace

        result = validate_psrs_trace(gyro_destroyed_trace.steps)
        print(f"\nPSRs (gyro trace): {result.total} records; "
              f"triggers: {sorted(result.seen)}")

        assert not result.errors, (
            f"{len(result.errors)} PSR errors:\n" + "\n".join(result.errors[:10])
        )

        # Any PSR a gyro-destroyed unit does record must be an auto-fail
        # (roll=-1) when its trigger mentions the gyro.
        for step in gyro_destroyed_trace.steps:
            roll_log = extract_roll_log(step.raw_obs)
            if roll_log is None:
                continue
            for psr in roll_log.get("psrs", []):
                if "gyro" in psr["trigger"].lower() and "destroyed" in psr["trigger"].lower():
                    assert psr["roll"] == -1 and not psr["passed"], (
                        f"Destroyed-gyro PSR should auto-fail: {psr}"
                    )

    def test_psr_roll_log_consistency(self, shutdown_patrol_trace, damaged_patrol_trace):
        """Consistency-only pass over traces that can produce rolled PSRs
        (reactor shutdown +3, 20+ damage) without guaranteeing a count."""
        from tests.sim_validation.test_roll_log import validate_psrs_trace

        all_errors = []
        total = 0
        triggers = set()
        for name, trace in [
            ("shutdown_patrol", shutdown_patrol_trace),
            ("damaged_patrol", damaged_patrol_trace),
        ]:
            result = validate_psrs_trace(trace.steps)
            print(f"\nPSRs ({name}): {result.total} records; "
                  f"triggers: {sorted(result.seen)}")
            total += result.total
            triggers.update(result.seen)
            all_errors.extend(result.errors)

        assert not all_errors, (
            f"{len(all_errors)} PSR errors:\n" + "\n".join(all_errors[:10])
        )
