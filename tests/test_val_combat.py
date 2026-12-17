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


@pytest.mark.validation
class TestAimedShots:
    """Aimed shots at an immobile target (Princess.java:1086-1093).

    RollLog records the hit of an aimed shot with roll -1 (the location is
    chosen, not rolled). The hit-location validator accepts such a record only
    when the target was immobile at that firing phase and the location is one
    Princess aims at; this trace has them (a shut-down RL unit).
    """

    def test_aimed_shots_accepted_only_at_an_immobile_target(self, aimed_shot_trace):
        import copy

        from tests.sim_validation.test_roll_log import validate_hit_locations_trace

        result = validate_hit_locations_trace(aimed_shot_trace.steps)
        assert not result.errors, "\n".join(result.errors[:10])
        assert "aimed" in result.seen, "no aimed shot in the trace (Princess never fired at the shut-down unit)"

        # Every aimed record was checked against a real firing state: the
        # observation carrying it has the target's state in its firing_report
        # (the terminal one too, since megamek 2026-11-25).
        from tests.sim_validation.test_roll_log import _firing_state
        aimed = [(s, hl) for s in aimed_shot_trace.steps
                 for hl in (s.raw_obs.get("roll_log") or {}).get("hit_locations", [])
                 if hl["roll"] == -1]
        assert aimed and all(_firing_state(s.raw_obs, hl["entity_id"]) is not None
                             for s, hl in aimed)
        # ... and against the location the sim's Princess aims at (not skipped:
        # each record's phase has the armor and the attacks to build it from)
        from tests.sim_validation.test_roll_log import _sim_aimed_location
        assert all(_sim_aimed_location(s.raw_obs, hl, _firing_state(s.raw_obs, hl["entity_id"]))
                   == hl["location"] for s, hl in aimed), aimed

        # Negative control: a -1 on a hit whose target was not immobile is a
        # lost roll, and fails (every aimed record's target flag cleared).
        steps = copy.deepcopy(aimed_shot_trace.steps)
        for s in steps:
            if not any(hl["roll"] == -1 for hl in
                       (s.raw_obs.get("roll_log") or {}).get("hit_locations", [])):
                continue
            fr = s.raw_obs["firing_report"]
            for e in [fr.get("rl_entity")] + list(fr.get("opp_entities") or []):
                if e:
                    e["immobile"] = False
        bad = validate_hit_locations_trace(steps)
        assert any("not immobile" in e for e in bad.errors), bad.errors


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
        # every resolved attack goes through the Python leg too (it never ran
        # until 2026-12-17: Java's weapon_index was read as the template's)
        assert not result.py_unmatched, "\n".join(result.py_unmatched[:10])
        assert result.py_tn_total == result.total_attacks - result.skipped_attacks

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
        # every resolved attack goes through the Python leg too (it never ran
        # until 2026-12-17: Java's weapon_index was read as the template's)
        assert not result.py_unmatched, "\n".join(result.py_unmatched[:10])
        assert result.py_tn_total == result.total_attacks - result.skipped_attacks


@pytest.mark.stochastic
class TestRollLog:
    """Validate that roll_log weapon attack data is present and consistent."""

    def test_roll_log_weapon_attacks(self, damaged_patrol_trace, heated_patrol_trace,
                                     roll_log_trace):
        """Validate weapon attack roll consistency across multiple traces.

        Uses traces with naive firing (weapons actually fire) to ensure
        roll outcomes (hit/miss) are consistent with to-hit TNs. The
        single-bot roll_log_trace guarantees attacks even at seeds where
        the dual-bot patrol traces end quietly (crippled units trigger
        Forced Withdrawal and flee within a few rounds).
        """
        from tests.sim_validation.test_roll_log import validate_roll_log_trace

        total_attacks = 0
        total_consistent = 0
        all_inconsistencies = []

        for name, trace in [
            ("damaged_patrol", damaged_patrol_trace),
            ("heated_patrol", heated_patrol_trace),
            ("roll_log", roll_log_trace),
        ]:
            result = validate_roll_log_trace(trace.steps, getattr(trace, "entity_owners", None))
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

    def test_roll_log_hit_locations(self, roll_log_trace, melee_trace):
        """Exact cross-check of hit location rolls against the sim's tables.

        Every Java hit-location record carries (table, side, roll); the
        resolved location must exactly match the sim's HIT_TABLE_* lookup.
        Aggregates roll_log_trace (weapon fire) and melee_trace (kick/punch
        tables) — a kick lands round 1 in the melee trace, so the combined
        record count is robust across seeds even when a game ends early.
        """
        from tests.sim_validation.test_roll_log import validate_hit_locations_trace

        total = 0
        all_errors = []
        for name, trace in [("roll_log", roll_log_trace), ("melee", melee_trace)]:
            result = validate_hit_locations_trace(trace.steps)
            print(f"\nHit locations ({name}): {result.total} records validated")
            total += result.total
            all_errors.extend(result.errors)

        assert total > 0, (
            "No hit_locations recorded in any trace — check "
            "Mek.innerRollHitLocation instrumentation"
        )
        assert not all_errors, (
            f"{len(all_errors)} hit location errors:\n" + "\n".join(all_errors[:10])
        )

    def test_roll_log_crits(self, roll_log_trace, melee_trace):
        """Validate crit roll → num_crits mapping.

        roll_log_trace zeroes the RL unit's side armor, so Princess hits
        deal internal damage and roll crit determinations while full
        internal structure keeps locations alive. melee_trace contributes
        consistency-only coverage (kick TACs)."""
        from tests.sim_validation.test_roll_log import validate_crits_trace

        total = 0
        all_errors = []
        seen = set()
        for name, trace in [("roll_log", roll_log_trace), ("melee", melee_trace)]:
            result = validate_crits_trace(trace.steps)
            print(f"\nCrits ({name}): {result.total} records validated")
            total += result.total
            seen.update(result.seen)
            all_errors.extend(result.errors)
        print(f"Crits applied: {sorted(seen)[:8]}")

        assert total > 0, (
            "No crits recorded — check TWGameManager.criticalEntity "
            "instrumentation"
        )
        assert not all_errors, (
            f"{len(all_errors)} crit errors:\n" + "\n".join(all_errors[:10])
        )

    def test_roll_log_initiative(self, roll_log_trace, melee_trace):
        """Initiative records: Java's structure (2d6 pairs, tie-reroll) and the
        sim's ``_roll_initiative`` replayed on Java's dice: every die drawn,
        Java's last pair, Java's first mover (``validate_initiative_trace``).
        The stored-record counterpart: tests/test_initiative_java.py."""
        from tests.sim_validation.test_roll_log import validate_initiative_trace

        total = dice = order = 0
        errors = []
        for name, trace in [("roll_log", roll_log_trace), ("melee", melee_trace)]:
            result = validate_initiative_trace(trace.steps)
            print(f"\nInitiative ({name}): {result.total} records, {result.sim_dice} "
                  f"replayed in the sim, {result.sim_order} first movers compared, "
                  f"{result.no_order} without a later movement decision")
            total += result.total
            dice += result.sim_dice
            order += result.sim_order
            errors.extend(result.errors)

        assert total > 0, (
            "No initiative records — check TWGameManager.rollInitiative "
            "instrumentation"
        )
        assert not errors, (
            f"{len(errors)} initiative errors:\n" + "\n".join(errors[:10])
        )
        assert dice == total, f"{dice} of {total} initiative records replayed in the sim"
        assert order > 0, "no first mover compared with the sim"


@pytest.mark.stochastic
class TestPhysicalRollLog:
    """Validate physical attack roll records on the melee trace.

    The melee trace starts the units adjacent with the Princess opponent's
    weapons destroyed, so kicking/punching is her only offense.
    """

    def test_roll_log_physical_attacks(self, melee_trace):
        from tests.sim_validation.test_roll_log import (
            validate_hit_locations_trace,
            validate_physical_attacks_trace,
            validate_psrs_trace,
        )

        result = validate_physical_attacks_trace(melee_trace.steps)
        print(f"\nPhysical attacks: {result.total} records validated; "
              f"types seen: {sorted(result.seen)}")

        assert result.total > 0, (
            "No physical attacks recorded — Princess should kick every round "
            "when adjacent with destroyed weapons"
        )
        assert not result.errors, (
            f"{len(result.errors)} physical attack errors:\n"
            + "\n".join(result.errors[:10])
        )

        # Kick/punch 1d6 hit locations land in hit_locations with
        # table="kick"/"punch" — exact-checked against the sim's tables.
        hl_result = validate_hit_locations_trace(melee_trace.steps)
        assert not hl_result.errors, (
            f"{len(hl_result.errors)} hit location errors in melee trace:\n"
            + "\n".join(hl_result.errors[:10])
        )

        # Kick PSRs are guaranteed here: a round-1 kick either hits (target
        # PSR) or misses (attacker PSR). This is the count-required PSR
        # coverage; crippled-unit traces can end before PSRs trigger.
        psr_result = validate_psrs_trace(melee_trace.steps)
        print(f"PSRs in melee trace: {psr_result.total}; "
              f"triggers: {sorted(psr_result.seen)}")
        assert psr_result.total > 0, (
            "No PSR records — a kick hit forces a target PSR and a kick "
            "miss forces an attacker PSR, so at least one must appear"
        )
        assert not psr_result.errors, (
            f"{len(psr_result.errors)} PSR errors in melee trace:\n"
            + "\n".join(psr_result.errors[:10])
        )
