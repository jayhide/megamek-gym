"""Distance, to-hit, and firing cross-validation tests.

Deterministic tests run with -m validation; stochastic tests with -m stochastic.

    poetry run pytest -m validation --megamek-dir ../megamek
    poetry run pytest -m stochastic --megamek-dir ../megamek --sweep 10
"""

from __future__ import annotations

import pytest


@pytest.mark.validation
class TestDistancesWalkPatrol:
    """Both mechs walk scripted waypoints; validate distances at every step."""

    def test_distances_walk_patrol(self, walk_patrol_trace):
        from tests.sim_validation.test_to_hit import validate_distances

        trace = walk_patrol_trace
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

            result = validate_distances(obs, owner)
            total_checks += result.distance_checks
            all_mismatches.extend(result.distance_mismatches)

        assert total_checks > 0, "No distance checks performed"
        assert not all_mismatches, (
            f"{len(all_mismatches)} distance mismatches out of {total_checks}. "
            f"First: {all_mismatches[0]}"
        )


@pytest.mark.validation
class TestToHitComponents:
    def test_to_hit_components(self):
        from tests.sim_validation.test_to_hit import validate_to_hit_components

        result = validate_to_hit_components()
        assert not result.component_mismatches, (
            f"{len(result.component_mismatches)} mismatches. "
            f"First: {result.component_mismatches[0]}"
        )


@pytest.mark.validation
class TestFiringPatrol:
    """Scripted waypoints designed for firing validation.

    Units converge to positions with light woods between them at (6,8),
    producing reliable partial cover scenarios alongside standard arc/range
    coverage. Uses a dedicated firing_patrol_trace fixture.
    """

    def test_firing_patrol(self, firing_patrol_trace):
        from megamek_gym.sim.board import BOARD
        from megamek_gym.sim.los import LosTable
        from tests.sim_validation.test_firing import validate_firing_single_round

        trace = firing_patrol_trace
        rl_owner_id = trace.rl_owner_id
        assert rl_owner_id >= 0, "Could not determine RL owner ID"

        board = BOARD
        los_table = LosTable(board)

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
                    if not w.fireable_match and len(mismatches) < 3:
                        fr = obs["firing_report"]
                        entity_key = "rl_entity" if comp.entity_label == "rl" else "opp_entity"
                        weapons_key = f"{comp.entity_label}_weapons"
                        print(f"\n  DEBUG Round {comp.round_num} {comp.entity_label} {w.weapon_name} loc={w.location}:")
                        print(f"    entity state: {fr.get(entity_key)}")
                        for jw in fr.get(weapons_key, []):
                            if jw['location'] == w.location:
                                print(f"    java weapon: {jw}")
                    if not w.fireable_match:
                        java_f = w.java_can_fire and not w.java_impossible
                        mismatches.append(
                            f"Round {comp.round_num} {comp.entity_label} "
                            f"{w.weapon_name} loc={w.location}: "
                            f"java_fireable={java_f} (can_fire={w.java_can_fire} "
                            f"impossible={w.java_impossible} desc=\"{w.java_desc}\") "
                            f"python_fireable={w.python_can_fire}"
                        )
                    elif w.tn_match is False:
                        mismatches.append(
                            f"Round {comp.round_num} {comp.entity_label} "
                            f"{w.weapon_name}: java_tn={w.java_tn} "
                            f"python_tn={w.python_tn} (delta={w.tn_delta:+d}) "
                            f"desc=\"{w.java_desc}\""
                        )

        print(f"\nFiring patrol: {rounds_with_firing} rounds with firing_report, "
              f"fireability {fireable_matches}/{fireable_total}, "
              f"TNs {tn_matches}/{tn_total}")
        if mismatches:
            print(f"\nMISMATCHES ({len(mismatches)}):")
            for m in mismatches:
                print(f"  {m}")

        assert rounds_with_firing > 0, (
            "No rounds with firing_report in firing patrol trace"
        )
        assert fireable_total > 0, (
            "No weapons compared across all firing rounds"
        )
        assert not mismatches, (
            f"{len(mismatches)} mismatches.\n"
            + "\n".join(mismatches[:10])
        )


@pytest.mark.stochastic
class TestFiringDestroyedWeapons:
    """Validate that destroyed weapons correctly show as unfireable.

    Uses weapons_damaged_patrol_trace: RL unit has weapons 0 and 2
    destroyed via inject_state (Medium Lasers in RA and LA on TBT-5S).
    """

    def test_initial_weapons_destroyed(self, weapons_damaged_patrol_trace):
        """Verify inject_state destroyed the right weapons."""
        from tests.sim_validation.reconstruct import extract_unit_state

        trace = weapons_damaged_patrol_trace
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

            weapons = rl_unit.get("weapons", [])
            assert len(weapons) >= 3, f"Expected >= 3 weapons, got {len(weapons)}"
            assert weapons[0].get("destroyed", False), (
                "Weapon 0 should be destroyed after inject_state"
            )
            assert weapons[2].get("destroyed", False), (
                "Weapon 2 should be destroyed after inject_state"
            )
            assert not weapons[1].get("destroyed", False), (
                "Weapon 1 should NOT be destroyed"
            )
            break
        else:
            pytest.fail("No RL movement step found in weapons_damaged_patrol_trace")

    def test_destroyed_weapons_unfireable(self, weapons_damaged_patrol_trace):
        """Verify destroyed weapons have can_fire=false in firing_report."""
        trace = weapons_damaged_patrol_trace
        rl_owner = trace.rl_owner_id

        rounds_checked = 0
        destroyed_unfireable = 0
        destroyed_fireable_errors = []

        for step in trace.steps:
            obs = step.raw_obs
            if obs.get("terminated") or obs.get("truncated"):
                continue
            firing_report = obs.get("firing_report")
            if not firing_report:
                continue

            rl_weapons = firing_report.get("rl_weapons", [])
            if not rl_weapons:
                continue

            rounds_checked += 1
            for jw in rl_weapons:
                if jw.get("destroyed", False):
                    if jw.get("can_fire", True):
                        destroyed_fireable_errors.append(
                            f"round {obs.get('round', '?')}: "
                            f"{jw['weapon_name']} idx={jw['weapon_index']} "
                            f"is destroyed but can_fire=true"
                        )
                    else:
                        destroyed_unfireable += 1

        print(f"\nFiring destroyed weapons: {rounds_checked} rounds checked, "
              f"{destroyed_unfireable} destroyed+unfireable confirmations")

        assert rounds_checked > 0, (
            "No rounds with firing_report in weapons_damaged_patrol_trace"
        )
        assert not destroyed_fireable_errors, (
            f"{len(destroyed_fireable_errors)} errors. "
            f"First: {destroyed_fireable_errors[0]}"
        )
        assert destroyed_unfireable > 0, (
            "No destroyed weapons found in firing_report -- "
            "inject_state may not have persisted to the server"
        )


@pytest.mark.stochastic
class TestFiringRollLogTNs:
    """Cross-validate Python and firing_report TNs against roll_log resolution TNs.

    Three-way comparison: Python compute_to_hit() vs firing_report (pre-firing
    estimate) vs roll_log (actual resolution TN). Uses traces with naive firing.
    """

    def test_roll_log_tns_damaged(self, damaged_patrol_trace):
        from tests.sim_validation.test_firing import validate_firing_vs_roll_log

        trace = damaged_patrol_trace
        result = validate_firing_vs_roll_log(
            trace.steps, trace.rl_owner_id,
        )

        print(f"\nRoll-log TN validation (damaged): "
              f"{result.total_attacks} attacks, "
              f"{result.matched_to_fr} matched to FR, "
              f"FR TNs {result.fr_tn_matches}/{result.fr_tn_total}, "
              f"Python TNs {result.py_tn_matches}/{result.py_tn_total}")

        if result.total_attacks == 0:
            pytest.skip("No weapon attacks in roll_log (short game)")
        assert not result.fr_mismatches, (
            f"{len(result.fr_mismatches)} firing_report vs roll_log TN mismatches.\n"
            + "\n".join(result.fr_mismatches[:10])
        )
        assert not result.py_mismatches, (
            f"{len(result.py_mismatches)} Python vs roll_log TN mismatches.\n"
            + "\n".join(result.py_mismatches[:10])
        )

    def test_roll_log_tns_heated(self, heated_patrol_trace):
        from tests.sim_validation.test_firing import validate_firing_vs_roll_log

        trace = heated_patrol_trace
        result = validate_firing_vs_roll_log(
            trace.steps, trace.rl_owner_id,
        )

        print(f"\nRoll-log TN validation (heated): "
              f"{result.total_attacks} attacks, "
              f"FR TNs {result.fr_tn_matches}/{result.fr_tn_total}, "
              f"Python TNs {result.py_tn_matches}/{result.py_tn_total}")

        assert result.total_attacks > 0, (
            "No weapon attacks in roll_log"
        )
        assert not result.fr_mismatches, (
            f"{len(result.fr_mismatches)} firing_report vs roll_log TN mismatches.\n"
            + "\n".join(result.fr_mismatches[:10])
        )
        assert not result.py_mismatches, (
            f"{len(result.py_mismatches)} Python vs roll_log TN mismatches.\n"
            + "\n".join(result.py_mismatches[:10])
        )


@pytest.mark.stochastic
class TestRollLog:
    """Validate that roll_log weapon attack data is present and consistent."""

    def test_roll_log_weapon_attacks(self, damaged_patrol_trace, heated_patrol_trace):
        """Validate weapon attack roll consistency across multiple traces.

        Uses traces with naive firing (weapons actually fire) to ensure
        roll outcomes (hit/miss) are consistent with to-hit TNs.
        """
        from tests.sim_validation.test_roll_log import validate_roll_log_trace

        total_attacks = 0
        total_consistent = 0
        all_inconsistencies = []

        for name, trace in [
            ("damaged_patrol", damaged_patrol_trace),
            ("heated_patrol", heated_patrol_trace),
        ]:
            result = validate_roll_log_trace(trace.steps, trace.entity_owners)
            print(f"\n{name}: {result.steps_with_roll_log} steps with roll_log, "
                  f"{result.total_weapon_attacks} attacks, "
                  f"{result.hit_miss_consistent} consistent, "
                  f"{result.hit_miss_inconsistent} inconsistent")
            total_attacks += result.total_weapon_attacks
            total_consistent += result.hit_miss_consistent
            all_inconsistencies.extend(result.inconsistencies)

        assert total_attacks > 0, (
            "No weapon attacks recorded in any trace — "
            "check WeaponHandler instrumentation"
        )
        assert not all_inconsistencies, (
            f"{len(all_inconsistencies)} hit/miss inconsistencies:\n"
            + "\n".join(all_inconsistencies[:10])
        )
