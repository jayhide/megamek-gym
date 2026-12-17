"""Heat, shutdown, and ammo explosion cross-validation tests.

Stochastic tests are deselected by default; run with:

    poetry run pytest -m stochastic --megamek-dir ../megamek
    poetry run pytest -m stochastic --megamek-dir ../megamek --sweep 10

TestShutdownConsistency uses a deterministic trace (validation marker).
TestAmmoExplosionTN is a unit test (no Java needed) and runs without any marker.
"""

from __future__ import annotations

import pytest


@pytest.mark.stochastic
class TestHeat:
    """Heat rule validation on stochastic java_trace.

    Validates rules hold when heat changes, but changes are not guaranteed
    (depends on weapons firing). TestHeatInjected and TestHeatGeneration
    are the deterministic counterparts.
    Best with --random-actions to increase combat activity.
    """

    def test_heat(self, java_trace):
        from tests.sim_validation.test_heat import validate_heat_trace

        result = validate_heat_trace(
            java_trace.steps, java_trace.rl_owner_id,
        )
        assert not result.dissipation_errors, (
            f"{len(result.dissipation_errors)} heat errors. "
            f"First: {result.dissipation_errors[0]}"
        )
        if result.heat_changes == 0:
            print("  NOTE: No heat changes in trace -- use --random-actions "
                  "for more combat activity")


@pytest.mark.stochastic
class TestHeatInjected:
    """Validate heat mechanics with deterministic inject_state.

    Uses heated_patrol_trace: RL unit starts at heat=15 via inject_state.
    Cross-validates Java's heat MP penalty formula on the first step.
    """

    def test_initial_heat(self, heated_patrol_trace):
        """Verify inject_state applied correctly and Java MP formula matches."""
        from tests.sim_validation.test_heat import validate_initial_heat

        trace = heated_patrol_trace
        rl_owner = trace.rl_owner_id
        assert rl_owner >= 0, "Could not determine RL owner ID"

        # First non-terminal step for the RL unit
        for step in trace.steps:
            obs = step.raw_obs
            if obs.get("terminated") or obs.get("truncated"):
                continue
            active_id = obs.get("active_entity_id", -1)
            owner = trace.entity_owners.get(active_id, -1)
            if owner != rl_owner:
                continue

            errors = validate_initial_heat(
                obs, rl_owner,
                expected_heat=15,
                expected_walk_mp=2,  # base 5 - heat//5 (15//5=3) = 2
            )
            assert not errors, (
                f"Initial heat validation failed: {'; '.join(errors)}"
            )
            break
        else:
            pytest.fail("No RL movement step found in heated_patrol_trace")

    def test_heat_dissipation(self, heated_patrol_trace):
        """Validate heat rules across the trace (dissipation, bounds)."""
        from tests.sim_validation.test_heat import validate_heat_trace

        trace = heated_patrol_trace
        result = validate_heat_trace(trace.steps, trace.rl_owner_id)

        assert result.heat_changes > 0, (
            "No heat changes observed despite starting at heat=15 and naive firing"
        )
        assert not result.dissipation_errors, (
            f"{len(result.dissipation_errors)} heat errors. "
            f"First: {result.dissipation_errors[0]}"
        )


@pytest.mark.stochastic
class TestHeatGeneration:
    """Cross-validate heat arithmetic against Java MegaMek.

    Verifies: expected = max(0, prev_heat + weapon_heat + movement_heat
                             + 5*engine_hits - effective_sinks)
    using weapons_fired_heat from the Java firing report (actual weapon
    heat recorded after the firing phase completes).
    """

    def test_heat_generation_heated(self, heated_patrol_trace):
        """Validate on high-heat trace with naive firing."""
        from tests.sim_validation.test_heat import validate_heat_generation

        trace = heated_patrol_trace
        result = validate_heat_generation(trace.steps, trace.rl_owner_id)

        print(f"\nHeat generation (heated): {result.rounds_validated} rounds, "
              f"{result.rounds_matched} matched, "
              f"{len(result.mismatches)} mismatches, "
              f"{len(result.skips)} skips")
        for m in result.mismatches:
            print(f"  {m}")

        assert result.rounds_validated > 0, (
            "No rounds validated for heat generation"
        )
        assert not result.mismatches, (
            f"{len(result.mismatches)} heat generation mismatches. "
            f"First: {result.mismatches[0]}"
        )

    def test_heat_generation_damaged(self, damaged_patrol_trace):
        """Validate on damaged trace (engine crit heat)."""
        from tests.sim_validation.test_heat import validate_heat_generation

        trace = damaged_patrol_trace
        result = validate_heat_generation(trace.steps, trace.rl_owner_id)

        print(f"\nHeat generation (damaged): {result.rounds_validated} rounds, "
              f"{result.rounds_matched} matched, "
              f"{len(result.mismatches)} mismatches, "
              f"{len(result.skips)} skips")
        for m in result.mismatches:
            print(f"  {m}")

        assert not result.mismatches, (
            f"{len(result.mismatches)} heat generation mismatches. "
            f"First: {result.mismatches[0]}"
            )


@pytest.mark.validation
class TestDoubleHeatSinkCapacity:
    """Heat arithmetic for a unit with double heat sinks (Preta, 11 double).

    Java sinks ``Mek.getHeatCapacity()`` = 2 per double sink (22), not the
    sink count (11). The sim used the count until 2026-11-24
    (docs/experiments/2026-11-24-preta-double-heat-sinks.md). Naive firing
    makes weapon heat independent of the dice (every weapon fires whenever it
    can), and the trace pins its RNG seed, so this runs with the
    deterministic suite. The comparison is exact.
    """

    def test_preta_heat_generation(self, preta_heated_trace):
        from tests.sim_validation.test_heat import validate_heat_generation
        from megamek_gym.sim.unit import UNIT_TEMPLATES

        tmpl = UNIT_TEMPLATES["Preta C-PRT-O Invictus"]
        result = validate_heat_generation(
            preta_heated_trace.steps,
            preta_heated_trace.rl_owner_id,
            heat_sinks=tmpl.heat_sinks,
            sink_capacity=tmpl.heat_sink_capacity,
        )
        print(f"\nPreta heat generation: {result.rounds_validated} rounds, "
              f"{result.rounds_matched} matched, max heat to sink "
              f"{result.max_heat_to_sink}")
        for m in result.mismatches[:5]:
            print(f"  MISMATCH: {m}")

        assert result.rounds_validated > 0, "No rounds validated"
        # The trace must contain a round that tells capacity from count.
        assert result.max_heat_to_sink > tmpl.heat_sinks, (
            f"no round made more heat than the sink count ({tmpl.heat_sinks}); "
            f"the trace cannot separate single from double sinks"
        )
        assert not result.mismatches, (
            f"{len(result.mismatches)} heat generation mismatches for the "
            f"Preta. First: {result.mismatches[0]}"
        )


@pytest.mark.validation
class TestShutdownConsistency:
    """Validate shutdown mechanics consistency in Java traces.

    Uses shutdown_patrol_trace: RL at heat=35, disarmed opponent.
    Verifies shutdown transitions only occur when heat >= 14.

    Inherently probabilistic: with heat=35 (walk), post-dissipation=18,
    shutdown TN=6 -> 27.8% per round, and only 1 round in shutdown zone
    before heat dissipates below threshold. Cannot raise heat further
    without triggering ammo explosion checks (TN=6 at heat 23+).
    The rule validation (shutdown only at heat >= 14) is the primary value;
    observing an actual shutdown is a bonus.
    """

    def test_shutdown(self, shutdown_patrol_trace):
        from tests.sim_validation.test_heat import validate_shutdown_consistency
        from tests.sim_validation.reconstruct import extract_unit_state

        trace = shutdown_patrol_trace
        rl_owner = trace.rl_owner_id
        print(f"\nShutdown trace: {len(trace.steps)} steps, rl_owner={rl_owner}")
        for step in trace.steps[:20]:
            obs = step.raw_obs
            unit = extract_unit_state(obs, rl_owner)
            if unit:
                print(f"  step {step.step_idx} round {obs.get('round')} "
                      f"heat={unit.get('heat')} shutdown={unit.get('shutdown')} "
                      f"destroyed={unit.get('destroyed')}")
            elif obs.get("terminated"):
                print(f"  step {step.step_idx}: TERMINAL "
                      f"outcome={obs.get('game_outcome')}")

        result = validate_shutdown_consistency(trace.steps, trace.rl_owner_id)

        print(f"\nShutdown consistency: {result.total_transitions} transitions, "
              f"{result.shutdown_transitions} shutdowns, "
              f"{result.recovery_transitions} recoveries")

        assert not result.invalid_shutdowns, (
            f"{len(result.invalid_shutdowns)} invalid shutdowns. "
            f"First: {result.invalid_shutdowns[0]}"
        )
        if result.shutdown_transitions == 0:
            print("  NOTE: No shutdown observed (probabilistic -- 27.8% chance)")


@pytest.mark.stochastic
class TestPrincessHeat:
    """Cross-validate Princess heat management for jump-capable mechs."""

    def test_jenner_heat_generation(self, jr7d_heated_trace):
        """Heat arithmetic for Jenner matches Java."""
        from tests.sim_validation.test_heat import validate_heat_generation
        from megamek_gym.sim.unit import UNIT_TEMPLATES

        jr7d_sinks = UNIT_TEMPLATES["Jenner JR7-D"].heat_sinks
        result = validate_heat_generation(
            jr7d_heated_trace.steps,
            jr7d_heated_trace.rl_owner_id,
            heat_sinks=jr7d_sinks,
        )

        print(f"  Rounds validated: {result.rounds_validated}")
        print(f"  Rounds matched:   {result.rounds_matched}")

        if result.mismatches:
            for m in result.mismatches[:5]:
                print(f"  MISMATCH: {m}")

        assert result.passed, (
            f"{len(result.mismatches)} heat generation mismatches for Jenner. "
            f"First: {result.mismatches[0]}"
        )


@pytest.mark.stochastic
class TestWeaponHeatVsRollLog:
    """Cross-validate firing_report.weapons_fired_heat against roll_log heat sum.

    Consistency check between two Java data sources: the aggregate
    weapons_fired_heat recorded by the firing report vs the sum of
    per-weapon heat from individual weapon attacks in roll_log.
    """

    def test_weapon_heat_heated(self, heated_patrol_trace, roll_log_trace):
        from tests.sim_validation.test_heat import validate_weapon_heat_vs_roll_log

        steps_checked = 0
        mismatches = []
        for name, trace in [
            ("heated_patrol", heated_patrol_trace),
            ("roll_log", roll_log_trace),
        ]:
            result = validate_weapon_heat_vs_roll_log(trace.steps, trace.rl_owner_id)
            print(f"\nWeapon heat vs roll_log ({name}): "
                  f"{result.steps_checked} steps, "
                  f"{result.steps_matched} matched")
            steps_checked += result.steps_checked
            mismatches.extend(result.mismatches)

        # roll_log_trace guarantees firing even at seeds where the dual
        # heated patrol ends quietly (units never close to range).
        assert steps_checked > 0, (
            "No steps with both firing_report and roll_log"
        )
        assert not mismatches, (
            f"{len(mismatches)} heat mismatches.\n"
            + "\n".join(mismatches[:10])
        )

    def test_weapon_heat_damaged(self, damaged_patrol_trace):
        from tests.sim_validation.test_heat import validate_weapon_heat_vs_roll_log

        trace = damaged_patrol_trace
        result = validate_weapon_heat_vs_roll_log(trace.steps, trace.rl_owner_id)

        print(f"\nWeapon heat vs roll_log (damaged): "
              f"{result.steps_checked} steps, "
              f"{result.steps_matched} matched")

        if result.steps_checked == 0:
            pytest.skip("No steps with both firing_report and roll_log (short game)")
        assert not result.mismatches, (
            f"{len(result.mismatches)} heat mismatches.\n"
            + "\n".join(result.mismatches[:10])
        )


@pytest.mark.stochastic
class TestHeatRollLog:
    """Validate roll_log heat_checks: exact TN formula recompute from the
    record's own heat value, plus roll/outcome consistency, and the sim leg:
    each rolled TN is the sim's own (``check_overheat`` / ``attempt_startup``
    probed at the record's heat), the sim's outcome on Java's roll Java's.

    shutdown_patrol_trace injects heat 35 → after round-1 dissipation the unit
    sits at 14+ heat, guaranteeing at least one rolled shutdown check; auto
    startup records follow as heat drains.
    """

    def test_heat_checks_shutdown(self, shutdown_patrol_trace):
        from tests.sim_validation.test_roll_log import validate_heat_checks_trace

        result = validate_heat_checks_trace(shutdown_patrol_trace.steps)
        print(f"\nHeat checks (shutdown trace): {result.total} records validated, "
              f"{result.sim_tn} TNs against the sim, {result.sim_auto} automatic")

        assert result.total > 0, (
            "No heat_checks recorded — check HeatResolver instrumentation "
            "(heat 35 injection guarantees a round-1 shutdown check)"
        )
        assert result.sim_tn > 0, "no rolled heat check compared with the sim"
        assert not result.errors, (
            f"{len(result.errors)} heat check errors:\n"
            + "\n".join(result.errors[:10])
        )

    def test_heat_checks_heated(self, heated_patrol_trace):
        """Consistency-only pass — heat 15 dissipates below 14 unless weapons
        fire, so a record count is not guaranteed on this trace."""
        from tests.sim_validation.test_roll_log import validate_heat_checks_trace

        result = validate_heat_checks_trace(heated_patrol_trace.steps)
        print(f"\nHeat checks (heated trace): {result.total} records validated, "
              f"{result.sim_tn} TNs against the sim, {result.sim_auto} automatic")

        assert not result.errors, (
            f"{len(result.errors)} heat check errors:\n"
            + "\n".join(result.errors[:10])
        )


@pytest.mark.validation
class TestHeatChecksAgainstSim:
    """The heat-check records of the validation traces that reach them (heat
    30+ shutdowns, ammunition rolls, startups, a rolled shutdown) through
    ``validate_heat_checks_trace``: Java's TNs against the formula and, the
    sim leg, against the sim's ``check_overheat`` / ``attempt_startup`` probed
    at the record's heat, the sim's outcome on Java's roll, automatic outcomes
    automatic in the sim. Seeded error: shutdown avoided only above the TN
    (validator audit, docs/experiments/2026-12-17-validator-audit.md)."""

    def test_heat_checks_match_sim(self, aimed_shot_trace, dry_hot_trace, hot_kill_trace,
                                   hunchback_cookoff_trace, preta_cookoff_trace):
        from tests.sim_validation.test_roll_log import validate_heat_checks_trace

        total = compared = errors = 0
        msgs = []
        for name, trace in (("aimed_shot", aimed_shot_trace), ("dry_hot", dry_hot_trace),
                            ("hot_kill", hot_kill_trace),
                            ("hunchback_cookoff", hunchback_cookoff_trace),
                            ("preta_cookoff", preta_cookoff_trace)):
            result = validate_heat_checks_trace(trace.steps)
            print(f"\n{name}: {result.total} heat checks, {result.sim_tn} TNs against "
                  f"the sim, {result.sim_auto} automatic")
            total += result.total
            compared += result.sim_tn + result.sim_auto
            errors += len(result.errors)
            msgs.extend(f"{name}: {e}" for e in result.errors)
        assert not msgs, f"{errors} heat check errors:\n" + "\n".join(msgs[:10])
        assert compared > 0 and total > 0, "no heat check compared with the sim"


@pytest.mark.validation
class TestHeatWithLostSinks:
    """T-930: ``validate_heat_generation`` (the sim's heat rules on the unit
    rebuilt after the round, and the hand formula) on every exchange, physical
    and water duel and ``legged_prone_trace``, the traces in which heat sinks
    are lost, exact. Before T-930 the heat check ran on five traces without a
    lost sink in a validated round, and a destroyed sink that kept sinking
    failed one physical-exchange probe only. The validator's reads fixed for
    these traces: the round's start heat from the firing report (heat injected
    after the observation, ``physical_engine_heat``), a prone mek's second arm
    (declared, impossible at resolution: ``psr_bare_trebuchet``,
    ``legged_prone_trace``) and the AMS's shots (``exchange_preta_trebuchet_b``).
    Seeded error: sinks never lost (``heat_sinkhit``) fails it.
    Both units of every duel (owner 1 never ran before T-930)."""

    #: (trace, owner, step) -> to-do of an open sim-vs-Java difference, if any
    KNOWN: dict = {}

    def test_heat_rounds_exact(self, fire_exchange_traces, physical_traces, water_traces,
                               legged_prone_trace):
        from megamek_gym.sim.unit import UNIT_TEMPLATES
        from tests.sim_validation.fire_plan import trace_unit_names
        from tests.sim_validation.test_heat import validate_heat_generation

        traces = {**fire_exchange_traces, **physical_traces, **water_traces,
                  "legged_prone_trace": legged_prone_trace}
        rounds = sim_rounds = lost = bound = 0
        errors = []
        known = set()
        for name, trace in sorted(traces.items()):
            names = trace_unit_names(trace.steps)
            owners = sorted(names) if len(names) > 1 else [trace.rl_owner_id]
            for owner in owners:
                tmpl = UNIT_TEMPLATES[names[owner]]
                r = validate_heat_generation(trace.steps, owner,
                                             heat_sinks=tmpl.heat_sinks,
                                             sink_capacity=tmpl.heat_sink_capacity)
                rounds += r.rounds_validated
                sim_rounds += r.sim_rounds
                lost += r.sink_lost_rounds
                bound += r.sink_bound_rounds
                for m in r.mismatches:
                    key = (name, owner, int(m.split()[1]))
                    if key in self.KNOWN:
                        known.add(key)
                    else:
                        errors.append(f"{name} owner {owner}: {m}")
        print(f"\n{len(traces)} traces: {rounds} rounds, {sim_rounds} through the sim's rules, "
              f"{lost} with a sink lost, {bound} where the lost sink changes the heat, "
              f"open: {sorted(known)}")
        assert not errors, f"{len(errors)} heat mismatches:\n" + "\n".join(errors[:10])
        assert known == set(self.KNOWN), f"open differences now: {sorted(known)}"
        assert sim_rounds == rounds > 0
        assert bound > 0, "no round in which a lost heat sink changes the heat"


# ---------------------------------------------------------------------------
# Ammo explosion TN validation (unit test -- no Java needed)
# ---------------------------------------------------------------------------

class TestAmmoExplosionTN:
    """Verify ammo explosion boundary conditions match BattleTech rules (TW p.153).

    Uses deterministic rigged RNG to test exact roll boundaries:
    - Heat 19-22: explode on roll < 4 (i.e. 3-), safe on 4+
    - Heat 23-27: explode on roll < 6 (i.e. 5-), safe on 6+
    - Heat 28+:   explode on roll < 8 (i.e. 7-), safe on 8+
    - Below 19:   no explosion possible
    """

    def test_no_explosion_below_19(self):
        from tests.sim_validation.test_princess_heat import validate_ammo_explosion_boundary
        result = validate_ammo_explosion_boundary(heat=18, roll=2, should_explode=False)
        assert result["passed"], (
            f"Heat 18, roll 2: expected no explosion, got {result['did_explode']}"
        )

    def test_boundary_heat_19_roll_3_explodes(self):
        from tests.sim_validation.test_princess_heat import validate_ammo_explosion_boundary
        result = validate_ammo_explosion_boundary(heat=19, roll=3, should_explode=True)
        assert result["passed"], (
            f"Heat 19, roll 3: expected explosion={result['should_explode']}, "
            f"got {result['did_explode']}"
        )

    def test_boundary_heat_19_roll_4_safe(self):
        from tests.sim_validation.test_princess_heat import validate_ammo_explosion_boundary
        result = validate_ammo_explosion_boundary(heat=19, roll=4, should_explode=False)
        assert result["passed"], (
            f"Heat 19, roll 4: expected explosion={result['should_explode']}, "
            f"got {result['did_explode']}"
        )

    def test_boundary_heat_23_roll_5_explodes(self):
        from tests.sim_validation.test_princess_heat import validate_ammo_explosion_boundary
        result = validate_ammo_explosion_boundary(heat=23, roll=5, should_explode=True)
        assert result["passed"], (
            f"Heat 23, roll 5: expected explosion={result['should_explode']}, "
            f"got {result['did_explode']}"
        )

    def test_boundary_heat_23_roll_6_safe(self):
        from tests.sim_validation.test_princess_heat import validate_ammo_explosion_boundary
        result = validate_ammo_explosion_boundary(heat=23, roll=6, should_explode=False)
        assert result["passed"], (
            f"Heat 23, roll 6: expected explosion={result['should_explode']}, "
            f"got {result['did_explode']}"
        )

    def test_boundary_heat_28_roll_7_explodes(self):
        from tests.sim_validation.test_princess_heat import validate_ammo_explosion_boundary
        result = validate_ammo_explosion_boundary(heat=28, roll=7, should_explode=True)
        assert result["passed"], (
            f"Heat 28, roll 7: expected explosion={result['should_explode']}, "
            f"got {result['did_explode']}"
        )

    def test_boundary_heat_28_roll_8_safe(self):
        from tests.sim_validation.test_princess_heat import validate_ammo_explosion_boundary
        result = validate_ammo_explosion_boundary(heat=28, roll=8, should_explode=False)
        assert result["passed"], (
            f"Heat 28, roll 8: expected explosion={result['should_explode']}, "
            f"got {result['did_explode']}"
        )
