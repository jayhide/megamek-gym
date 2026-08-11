"""Damage and critical hit cross-validation tests.

Stochastic tests — deselected by default; run with:

    poetry run pytest -m stochastic --megamek-dir ../megamek
    poetry run pytest -m stochastic --megamek-dir ../megamek --sweep 10
"""

from __future__ import annotations

import pytest


@pytest.mark.stochastic
class TestDamage:
    """Damage rule validation on stochastic java_trace.

    Validates rules hold when damage occurs, but damage events are not
    guaranteed (depends on Princess firing and hit rolls).
    TestDamageInjected is the deterministic counterpart that guarantees
    damage events via low-armor injection.
    Best with --random-actions to increase combat activity.
    """

    def test_damage(self, java_trace):
        from tests.sim_validation.test_damage import validate_damage_trace

        result = validate_damage_trace(
            java_trace.steps, java_trace.rl_owner_id,
        )
        all_errors = (
            result.consistency_errors
            + result.transfer_errors
            + result.side_effect_errors
        )
        assert not all_errors, (
            f"{len(all_errors)} damage errors. First: {all_errors[0]}"
        )
        if result.total_steps_with_damage == 0:
            print("  NOTE: No damage events in trace -- use --random-actions "
                  "for more combat activity")


@pytest.mark.stochastic
class TestDamageInjected:
    """Validate damage mechanics with deterministic inject_state.

    Uses damaged_patrol_trace: both units start with low armor (RT/LL=2 on RL,
    LT/RL=2 on opponent) and naive firing. Guarantees damage events and
    location destructions every run.
    """

    def test_initial_armor(self, damaged_patrol_trace):
        """Verify inject_state applied the low armor correctly."""
        from tests.sim_validation.reconstruct import extract_unit_state

        trace = damaged_patrol_trace
        rl_owner = trace.rl_owner_id
        assert rl_owner >= 0, "Could not determine RL owner ID"

        # Check the first observation where the RL unit is active
        # (deferred injection applies at the start of each entity's turn)
        for step in trace.steps:
            obs = step.raw_obs
            if obs.get("terminated") or obs.get("truncated"):
                continue
            active_id = obs.get("active_entity_id", -1)
            owner = trace.entity_owners.get(active_id, -1)
            if owner != rl_owner:
                continue

            rl_unit = extract_unit_state(obs, rl_owner)
            assert rl_unit is not None, "No RL unit in observation"

            # Check that armor was reduced on at least some limb locations.
            # RT is location index 2 in BipedMek ordering.
            armor_list = rl_unit.get("armor", [])
            assert len(armor_list) >= 7, "Armor list too short"
            rt_armor = armor_list[2].get("armor", -1)
            rt_internal = armor_list[2].get("internal", -1)
            assert rt_armor <= 0, f"RT armor {rt_armor} > 0 -- inject_state may not have applied"
            assert rt_internal <= 1, f"RT internal {rt_internal} > 1 -- inject_state may not have applied"
            break
        else:
            pytest.fail("No RL movement step found in damaged_patrol_trace")

    def test_damage_consistency(self, damaged_patrol_trace):
        """Validate damage rules and assert damage actually occurred."""
        from tests.sim_validation.test_damage import validate_damage_trace

        trace = damaged_patrol_trace
        result = validate_damage_trace(trace.steps, trace.rl_owner_id)

        all_errors = (
            result.consistency_errors
            + result.transfer_errors
            + result.side_effect_errors
        )
        assert not all_errors, (
            f"{len(all_errors)} damage errors. First: {all_errors[0]}"
        )
        assert result.total_steps_with_damage > 0, (
            "No damage events despite low armor and naive firing"
        )


@pytest.mark.stochastic
class TestDamageVsRollLog:
    """Cross-reference roll_log weapon damage with observed armor deltas.

    Validates that weapon hits recorded in roll_log are reflected as armor
    reduction. Excess damage (observed > weapon) is expected from physical
    attacks, ammo explosions, or fall damage.
    """

    def test_weapon_damage_reflected(self, damaged_patrol_trace):
        """Roll_log weapon damage must not exceed observed armor delta."""
        from tests.sim_validation.test_damage import validate_damage_vs_roll_log

        trace = damaged_patrol_trace
        result = validate_damage_vs_roll_log(trace.steps, trace.rl_owner_id)

        print(f"\nDamage vs roll_log: {result.steps_checked} steps checked, "
              f"weapon_damage={result.weapon_damage_accounted}, "
              f"excess_events={result.excess_damage_events}")

        assert result.steps_checked > 0, (
            "No steps with both roll_log and damage — "
            "trace may lack naive firing"
        )
        assert not result.undercount_errors, (
            f"{len(result.undercount_errors)} undercount errors "
            f"(weapon damage > observed delta).\n"
            + "\n".join(result.undercount_errors[:10])
        )


@pytest.mark.stochastic
class TestCrits:
    """Crit rule validation on stochastic java_trace.

    Validates rules hold when crits occur, but crit events are not
    guaranteed (depends on internal damage from stochastic combat).
    TestCritsInjected is the deterministic counterpart that guarantees
    internal damage via low-armor injection.
    Best with --random-actions --max-rounds 20.
    """

    def test_crits(self, java_trace):
        """Validate crit state consistency across Java game trace."""
        from tests.sim_validation.test_crits import validate_crit_trace

        result = validate_crit_trace(
            java_trace.steps, java_trace.rl_owner_id,
        )
        if result.total_steps == 0:
            pytest.skip("No non-terminal steps in trace")

        all_errors = (
            result.consistency_errors
            + result.side_effect_errors
            + result.mp_errors
        )

        # Print diagnostics
        print(f"\nCrit validation: {result.total_steps} steps, "
              f"{result.crit_events} crit events")
        if result.mp_errors:
            print(f"  MP errors: {len(result.mp_errors)}")
            for err in result.mp_errors[:5]:
                print(f"    {err}")

        assert not result.consistency_errors, (
            f"{len(result.consistency_errors)} consistency errors. "
            f"First: {result.consistency_errors[0]}"
        )
        assert not result.side_effect_errors, (
            f"{len(result.side_effect_errors)} side-effect errors. "
            f"First: {result.side_effect_errors[0]}"
        )
        assert not result.mp_errors, (
            f"{len(result.mp_errors)} MP consistency errors. "
            f"First: {result.mp_errors[0]}"
        )
        if result.crit_events == 0:
            print("  NOTE: No crit events in trace -- use --random-actions "
                  "--max-rounds 20 for more internal damage")


@pytest.mark.stochastic
class TestCritsInjected:
    """Validate crit mechanics with deterministic inject_state.

    Uses damaged_patrol_trace: low armor guarantees internal damage and
    crit rolls occur during combat.
    """

    def test_crits_with_damage(self, damaged_patrol_trace):
        from tests.sim_validation.test_crits import validate_crit_trace

        trace = damaged_patrol_trace
        result = validate_crit_trace(trace.steps, trace.rl_owner_id)

        if result.total_steps == 0:
            pytest.skip("No non-terminal steps in trace")

        print(f"\nCrit validation (injected): {result.total_steps} steps, "
              f"{result.crit_events} crit events")

        assert not result.consistency_errors, (
            f"{len(result.consistency_errors)} consistency errors. "
            f"First: {result.consistency_errors[0]}"
        )
        assert not result.side_effect_errors, (
            f"{len(result.side_effect_errors)} side-effect errors. "
            f"First: {result.side_effect_errors[0]}"
        )
        assert not result.mp_errors, (
            f"{len(result.mp_errors)} MP consistency errors. "
            f"First: {result.mp_errors[0]}"
        )
