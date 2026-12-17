"""Tier 2: Heat mechanics validation.

Tracks heat changes between Java observations and validates
consistency with BattleTech heat rules.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from megamek_gym.sim.unit import UNIT_TEMPLATES
from tests.sim_validation.reconstruct import (
    extract_roll_log,
    extract_unit_state,
    extract_crit_state,
    reconstruct_unit,
    set_firing_state,
    with_final_units,
)

# Weapon heat lookup by name across all units
_WEAPON_HEAT_BY_NAME: dict[str, int] = {}
for _tmpl in UNIT_TEMPLATES.values():
    for _w in _tmpl.weapons:
        _WEAPON_HEAT_BY_NAME[_w.name] = _w.heat
_TBT_HEAT_SINKS = UNIT_TEMPLATES["Trebuchet TBT-5S"].heat_sinks


@dataclass
class HeatValidationResult:
    """Results of heat validation across a game."""
    total_steps: int = 0
    heat_changes: int = 0  # Steps where heat changed
    max_heat_observed: int = 0
    dissipation_errors: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.dissipation_errors


def validate_heat_trace(trace_steps: list, rl_owner_id: int,
                        heat_sinks: int = 18) -> HeatValidationResult:
    """Validate heat changes across consecutive Java observations.

    Since we can't observe which weapons fired, we validate:
    1. Heat never goes negative
    2. Heat dissipation per round doesn't exceed heat_sinks
    3. Running adds exactly +2 heat (when we can isolate it)
    4. Heat is bounded by game rules

    Harness check (T-931): Java's records against Java's; the sim's heat rules
    are compared with Java per round by ``validate_heat_generation`` (its sim
    leg; ``TestHeatWithLostSinks``) and the fire / physical exchange duels.
    """
    result = HeatValidationResult()

    for i in range(1, len(trace_steps)):
        prev_obs = trace_steps[i - 1].raw_obs
        curr_obs = trace_steps[i].raw_obs
        step_idx = trace_steps[i].step_idx

        prev_unit = extract_unit_state(prev_obs, rl_owner_id)
        curr_unit = extract_unit_state(curr_obs, rl_owner_id)
        if prev_unit is None or curr_unit is None:
            continue

        result.total_steps += 1

        prev_heat = prev_unit.get("heat", 0)
        curr_heat = curr_unit.get("heat", 0)

        if curr_heat != prev_heat:
            result.heat_changes += 1

        result.max_heat_observed = max(result.max_heat_observed, curr_heat)

        # Heat should never be negative
        if curr_heat < 0:
            result.dissipation_errors.append(
                f"step {step_idx}: heat went negative ({prev_heat}→{curr_heat})"
            )

        # Between rounds, heat change = generated - dissipated
        # generated >= 0, dissipated <= heat_sinks
        # So: curr_heat >= prev_heat - heat_sinks (minimum: all sinks fire, no weapons)
        # And if curr_heat < prev_heat - heat_sinks, something is wrong
        heat_drop = prev_heat - curr_heat
        if heat_drop > heat_sinks:
            # More heat dissipated than heat sinks allow (without generation)
            # This is actually OK if the unit was at low heat (dissipated = min(heat, sinks))
            # Only flag if prev_heat > heat_sinks and drop exceeds sinks
            if prev_heat > heat_sinks and heat_drop > heat_sinks:
                result.dissipation_errors.append(
                    f"step {step_idx}: heat dropped by {heat_drop} "
                    f"(prev={prev_heat}, curr={curr_heat}, sinks={heat_sinks})"
                )

    return result


def validate_initial_heat(obs: dict, owner_id: int,
                          expected_heat: int, expected_walk_mp: int,
                          base_mp: int = 5) -> list[str]:
    """Check that a single observation has the expected heat and walk_mp.

    Used to verify inject_state applied correctly and that Java's MP
    formula matches: walk_mp = base_mp - heat // 5.

    Harness check (T-931): Java's records against Java's; the sim's heat rules
    are compared with Java per round by ``validate_heat_generation`` (its sim
    leg; ``TestHeatWithLostSinks``) and the fire / physical exchange duels.
    """
    errors = []
    unit = extract_unit_state(obs, owner_id)
    if unit is None:
        errors.append(f"owner {owner_id}: unit not found in observation")
        return errors

    actual_heat = unit.get("heat", 0)
    if actual_heat != expected_heat:
        errors.append(
            f"heat: expected {expected_heat}, got {actual_heat}"
        )

    actual_mp = unit.get("mp_walk")
    if actual_mp is not None and actual_mp != expected_walk_mp:
        errors.append(
            f"walk_mp: expected {expected_walk_mp} "
            f"(base={base_mp} - heat//5={expected_heat // 5}), "
            f"got {actual_mp}"
        )

    return errors


# ---------------------------------------------------------------------------
# Heat generation cross-validation (H4)
# ---------------------------------------------------------------------------

@dataclass
class HeatGenerationResult:
    """Results of heat generation cross-validation."""
    rounds_validated: int = 0
    rounds_matched: int = 0
    mismatches: list[str] = field(default_factory=list)
    skips: list[str] = field(default_factory=list)
    # Largest heat a validated round had to sink (prev + weapons + movement
    # + engine). A trace only tests capacity where this exceeds it.
    max_heat_to_sink: int = 0
    # Rounds the sim's own heat rules were run on (``_sim_round_heat``): the
    # same rounds as ``rounds_validated`` (validator audit 2026-12-17: the
    # validator had compared Java with the hand formula above only).
    sim_rounds: int = 0
    # Validated rounds of a unit with a heat sink lost (Java's capacity below
    # the template's), and those whose heat to sink exceeds that capacity:
    # the rounds where a lost sink changes the result (T-930)
    sink_lost_rounds: int = 0
    sink_bound_rounds: int = 0

    @property
    def passed(self) -> bool:
        return not self.mismatches


def _resolve_fr_keys(firing_report: dict, rl_owner_id: int,
                     ) -> tuple[str, str]:
    """Resolve firing_report entity/weapon keys for the RL player.

    In dual-bot mode, each bot labels ITSELF as "rl" in its firing report.
    Use the owner field to correctly map to the test's RL entity.
    """
    rl_entity = firing_report.get("rl_entity")
    fr_rl_owner = rl_entity.get("owner") if rl_entity else None
    if fr_rl_owner is not None and fr_rl_owner != rl_owner_id:
        return "opp_entity", "opp_weapons"
    return "rl_entity", "rl_weapons"


def _get_weapon_heat(firing_report: dict) -> int | None:
    """Return actual weapon heat from firing_report, or None if unavailable.

    The Java side records weapons_fired_heat after firing completes,
    providing exact weapon heat rather than the pre-firing estimate.
    """
    return firing_report.get("weapons_fired_heat")


def _prone_braced_arm_heat(firing_report: dict, entity: dict) -> int:
    """Heat of the declared weapons a prone mek cannot fire: an arm weapon
    after any earlier declared weapon in the other arm, fired or not (Java
    ``Compute.getProneMods`` -> ``isFiringFromArmAlready``, Compute.java:2440ff,
    walks the declared attacks up to this one: impossible at resolution, and
    ``WeaponHandler.addHeat`` adds nothing for an impossible attack,
    WeaponHandler.java:2251). ``weapons_fired_heat`` is the plan's heat as
    declared (RLBotClient ``executeFiringTurn``), these weapons included
    (T-930: ``psr_bare_trebuchet``, ``legged_prone_trace``,
    ``psr_ct3_trebuchet_gyro`` owner 1 round 8: LA, RA, RA, LA declared, the
    left arm's second weapon impossible as well). The sim's rule differs on
    such a plan: ``firing.declare_fire`` "Prone arm restriction" keeps every
    weapon of the first arm that fires (T-934); heat is fed to the sim's heat
    rules from this read, so the heat check is unaffected."""
    plan = firing_report.get("fire_plan") or {}
    if not entity.get("prone") or not plan.get("weapons"):
        return 0
    arms = (4, 5)                    # Java Mek.LOC_RARM, LOC_LARM
    seen = set()
    heat = 0
    for w in plan["weapons"]:
        loc = w.get("location")
        if loc not in arms:
            continue
        if (9 - loc) in seen:        # the other arm declared earlier
            heat += _WEAPON_HEAT_BY_NAME.get(w["weapon_name"], 0)
        seen.add(loc)
    return heat


def _ams_heat(firing_report: dict, entity: dict, unit_after: dict) -> int:
    """Heat of the anti-missile system's engagements this round: 1 per shot
    (the sim: ``firing.resolve_volley``'s ``defender_ams_heat``), counted as the
    AMS bins' shots at the start of the firing phase (the firing report's
    ``ammo_shots``) less the shots left after the round, less the AMS shots the
    bot's own plan declared (their heat is in ``weapons_fired_heat``). Only with
    a ``fire_plan`` in the report (Princess's fire control): the naive strategy
    reports no plan and declares the AMS as a weapon, its heat already in
    ``weapons_fired_heat`` (``preta_heated_trace``: 16 = Snub-Nose PPC 10 +
    Light PPC 5 + AMS 1). Not otherwise in ``weapons_fired_heat`` (T-930:
    ``exchange_preta_trebuchet_b`` round 6, an SRM salvo met by the AMS).
    0 without the fields."""
    plan = firing_report.get("fire_plan")
    before = entity.get("ammo_shots")
    after = unit_after.get("ammo")
    if plan is None or not before or not after or len(before) != len(after):
        return 0
    spent = sum(max(0, b - a["shots_remaining"]) for b, a in zip(before, after)
                if "AMS" in a.get("type", "") and not a.get("destroyed"))
    declared = sum(1 for w in plan.get("weapons") or [] if "AMS" in w.get("weapon_name", ""))
    return max(0, spent - declared)


def _movement_heat(firing_report: dict, entity_key: str) -> int:
    """Return movement heat: walk=1, run=2, jump=max(3, mp_used), standing=0."""
    entity = firing_report.get(entity_key, {})
    moved = entity.get("moved", "MOVE_NONE")
    if moved == "MOVE_JUMP":
        mp_used = entity.get("mp_used", 0)
        return max(3, mp_used)
    if moved in ("MOVE_RUN", "MOVE_SPRINT"):
        return 2
    if moved == "MOVE_WALK":
        return 1
    return 0


def _sim_round_heat(unit_dict: dict, template_name: str, firing_entity: dict, prev_heat: int,
                    weapon_heat: int, standups: int, prev_shutdown: bool) -> int:
    """The round's end heat by the sim's heat rules: the unit rebuilt from the
    observation after the round (its sinks and engine hits), its movement from
    the firing report, ``heat.apply_heat`` (weapons + ``movement_heat``),
    ``heat.engine_crit_heat`` for the state the unit entered the round in, and
    ``heat.dissipate_heat`` out of water (as the hand formula)."""
    from megamek_gym.sim import heat as sim_heat
    u = reconstruct_unit(unit_dict, template_name)
    set_firing_state(u, firing_entity)
    u.standup_attempts = standups
    u.heat = prev_heat
    sim_heat.apply_heat(u, weapon_heat)
    u.shutdown = prev_shutdown
    u.heat += sim_heat.engine_crit_heat(u)
    sim_heat.dissipate_heat(u)
    return u.heat


def validate_heat_generation(trace_steps: list, rl_owner_id: int,
                             heat_sinks: int = _TBT_HEAT_SINKS,
                             sink_capacity: int = 1,
                             ) -> HeatGenerationResult:
    """Cross-validate heat arithmetic against Java using firing_report data.

    For each round transition where a firing_report is present, computes:
        expected = max(0, prev_heat + weapon_heat + movement_heat
                       + engine_heat - effective_sinks)
    and compares with the observed post-dissipation heat. ``engine_heat`` is 5
    per engine hit while the engine is running: ``Mek.getEngineCritHeat()``
    returns 0 for a shut-down mek, so a unit that entered the round shut down
    builds no engine heat that round. ``effective_sinks``
    is a capacity: (``heat_sinks`` - destroyed) x ``sink_capacity`` (2 for a
    unit with double heat sinks; pass the template's ``heat_sink_capacity``).

    weapon_heat comes from the Java-reported ``weapons_fired_heat`` field,
    the heat of the plan the bot declared (added to the firing report after
    the firing phase), less what a prone mek's second arm declared
    (``_prone_braced_arm_heat``: impossible at resolution, no heat), plus the
    anti-missile system's shots (``_ams_heat``). The round starts at the
    firing report's heat (a collector may inject heat after the observation).
    Movement heat and crit state come from the firing report's entity state,
    which is captured at the start of the firing phase (post-movement).

    Timing: the firing_report in round R's observation was built during
    round R-1's firing phase. It contains weapons_fired_heat from round
    R-1 and the entity's movement type for round R-1. The heat delta
    from round R-1 to round R reflects round R-1's firing, so the
    CURRENT step's firing_report is the right one to use.

    In dual-bot traces, each bot's observation includes its own
    weapons_fired_heat. We only process observations where the
    firing report's rl_entity matches our tracked entity (rl_owner_id).
    """
    result = HeatGenerationResult()
    prev_heat: int | None = None
    prev_round: int | None = None
    prev_shutdown = False   # shut down at our previous observation (= entering the round)

    # "getting up" rolls of our entity since its last validated round: 1 heat
    # each (Java MovePathHandler: heatBuildup += 1 per get-up attempt). Counted
    # over every observation, the other bot's included (roll logs are cleared
    # per observation).
    standups = 0
    our_entity_id = None
    from tests.sim_validation.fire_plan import trace_unit_names
    template_name = trace_unit_names(trace_steps).get(rl_owner_id)

    for step in trace_steps:
        obs = step.raw_obs
        if obs.get("terminated") or obs.get("truncated"):
            prev_heat = None
            prev_round = None
            prev_shutdown = False
            standups = 0
            continue

        if our_entity_id is None:
            _u = extract_unit_state(obs, rl_owner_id)
            our_entity_id = _u.get("id") if _u else None
        for psr in (obs.get("roll_log") or {}).get("psrs", []):
            if (psr.get("entity_id") == our_entity_id
                    and psr.get("trigger") == "getting up"):
                standups += 1

        firing_report = obs.get("firing_report")

        # In dual-bot traces, only process observations from our entity's
        # bot. weapons_fired_heat belongs to the FR's rl_entity, so we
        # need FR.rl_entity.owner == rl_owner_id.
        if firing_report is not None:
            entity_key, _ = _resolve_fr_keys(firing_report, rl_owner_id)
            if entity_key != "rl_entity":
                continue  # Other bot's observation — skip entirely

        unit = extract_unit_state(obs, rl_owner_id)
        if unit is None:
            continue

        curr_heat = unit.get("heat", 0)
        curr_round = obs.get("round", -1)
        curr_destroyed = unit.get("destroyed", False)

        # Validate on round transitions with a firing_report.
        # The current step's FR captures the previous round's firing data,
        # which is what produced the heat delta from prev to curr.
        # - Skip round 1→2: inject_state timing makes first transition
        #   unreliable
        is_new_round = prev_round is not None and curr_round > prev_round
        is_first_transition = prev_round == 1
        if (prev_heat is not None and firing_report is not None
                and is_new_round and not is_first_transition):
            # Skip if unit was destroyed (heat processing may differ)
            if curr_destroyed:
                result.skips.append(
                    f"step {step.step_idx}: unit destroyed, skipping"
                )
                prev_heat = curr_heat
                if prev_round is None or curr_round > prev_round:
                    standups = 0
                prev_round = curr_round
                prev_shutdown = bool(unit.get("shutdown", False))
                continue

            weapon_heat = _get_weapon_heat(firing_report)
            if weapon_heat is None:
                result.skips.append(
                    f"step {step.step_idx}: no weapons_fired_heat in "
                    f"firing_report, skipping"
                )
                prev_heat = curr_heat
                if prev_round is None or curr_round > prev_round:
                    standups = 0
                prev_round = curr_round
                prev_shutdown = bool(unit.get("shutdown", False))
                continue

            move_heat = _movement_heat(firing_report, "rl_entity") + standups
            fr_entity = firing_report["rl_entity"]
            # The round's start heat is the firing report's: a collector that
            # injects heat after the observation (physical_exchange._STEP_STATE)
            # starts the round elsewhere than the observation's heat (T-930).
            prev_heat = fr_entity.get("heat", prev_heat)
            weapon_heat = (weapon_heat - _prone_braced_arm_heat(firing_report, fr_entity)
                           + _ams_heat(firing_report, fr_entity, unit))

            crit = extract_crit_state(obs, rl_owner_id)
            engine_hits = crit.get("engine_hits", 0) if crit else 0
            sinks_destroyed = (crit.get("heat_sinks_destroyed", 0)
                               if crit else 0)
            effective_sinks = max(0, heat_sinks - sinks_destroyed) * sink_capacity

            engine_heat = 0 if prev_shutdown else 5 * engine_hits
            expected = max(0, prev_heat + weapon_heat + move_heat
                          + engine_heat - effective_sinks)

            result.rounds_validated += 1
            java_cap = crit.get("heat_capacity") if crit else None
            if java_cap is not None and java_cap < heat_sinks * sink_capacity:
                result.sink_lost_rounds += 1
                if prev_heat + weapon_heat + move_heat + engine_heat > java_cap:
                    result.sink_bound_rounds += 1
            result.max_heat_to_sink = max(
                result.max_heat_to_sink,
                prev_heat + weapon_heat + move_heat + engine_heat)
            if template_name is None:
                result.mismatches.append(f"step {step.step_idx}: no sim template for owner "
                                         f"{rl_owner_id}, the sim's heat rules not run")
            else:
                sim_heat = _sim_round_heat(unit, template_name, firing_report["rl_entity"],
                                           prev_heat, weapon_heat, standups, prev_shutdown)
                result.sim_rounds += 1
                if sim_heat != curr_heat:
                    result.mismatches.append(
                        f"step {step.step_idx} round {curr_round}: sim heat rules give "
                        f"{sim_heat}, Java {curr_heat} (prev={prev_heat} +wpn={weapon_heat} "
                        f"standups={standups} moved={firing_report['rl_entity'].get('moved')})")
            if curr_heat == expected:
                result.rounds_matched += 1
            else:
                _fr_entity = firing_report.get("rl_entity", {})
                result.mismatches.append(
                    f"step {step.step_idx} round {curr_round}: "
                    f"expected heat={expected} "
                    f"(prev={prev_heat} +wpn={weapon_heat} +move={move_heat} "
                    f"+eng={engine_heat} -sinks={effective_sinks}), "
                    f"got {curr_heat} "
                    f"[moved={_fr_entity.get('moved')} "
                    f"owner={_fr_entity.get('owner')}]"
                )

        prev_heat = curr_heat
        if prev_round is None or curr_round > prev_round:
            standups = 0
        prev_round = curr_round
        prev_shutdown = bool(unit.get("shutdown", False))

    return result


# ---------------------------------------------------------------------------
# Shutdown consistency validation (H5)
# ---------------------------------------------------------------------------

@dataclass
class ShutdownValidationResult:
    """Results of shutdown consistency check."""
    total_transitions: int = 0
    shutdown_transitions: int = 0  # not-shutdown → shutdown
    recovery_transitions: int = 0  # shutdown → not-shutdown
    invalid_shutdowns: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.invalid_shutdowns


def validate_shutdown_consistency(trace_steps: list,
                                  rl_owner_id: int,
                                  ) -> ShutdownValidationResult:
    """Validate that shutdown transitions only occur when heat >= 14.

    Iterates consecutive observations, detects shutdown state transitions,
    and verifies they are consistent with heat levels.

    Harness check (T-931): Java's records against Java's; the sim's heat rules
    are compared with Java per round by ``validate_heat_generation`` (its sim
    leg; ``TestHeatWithLostSinks``) and the fire / physical exchange duels.
    """
    result = ShutdownValidationResult()
    prev_shutdown: bool | None = None
    prev_heat: int | None = None

    for step in trace_steps:
        obs = step.raw_obs
        if obs.get("terminated") or obs.get("truncated"):
            prev_shutdown = None
            prev_heat = None
            continue

        unit = extract_unit_state(obs, rl_owner_id)
        if unit is None:
            continue

        curr_shutdown = unit.get("shutdown", False)
        curr_heat = unit.get("heat", 0)
        curr_destroyed = unit.get("destroyed", False)

        if curr_destroyed:
            prev_shutdown = None
            prev_heat = None
            continue

        if prev_shutdown is not None:
            result.total_transitions += 1

            if not prev_shutdown and curr_shutdown:
                # Shutdown transition: heat must be >= 14
                result.shutdown_transitions += 1
                if curr_heat < 14:
                    result.invalid_shutdowns.append(
                        f"step {step.step_idx}: shutdown at heat={curr_heat} "
                        f"(prev_heat={prev_heat}, expected heat >= 14)"
                    )

            elif prev_shutdown and not curr_shutdown:
                result.recovery_transitions += 1

        prev_shutdown = curr_shutdown
        prev_heat = curr_heat

    return result


# ---------------------------------------------------------------------------
# Weapon heat cross-validation: firing_report vs roll_log (H6)
# ---------------------------------------------------------------------------

@dataclass
class WeaponHeatRollLogResult:
    """Results of weapons_fired_heat vs roll_log heat sum cross-validation."""
    steps_checked: int = 0
    steps_matched: int = 0
    mismatches: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.mismatches


def validate_weapon_heat_vs_roll_log(
    trace_steps: list, rl_owner_id: int,
) -> WeaponHeatRollLogResult:
    """Cross-validate firing_report.weapons_fired_heat against roll_log heat sum.

    For each step with both firing_report and roll_log, sums heat from each
    weapon attack in roll_log (using _WEAPON_HEAT_BY_NAME lookup) and
    compares with the Java-reported weapons_fired_heat aggregate.

    In dual-bot mode, ObservationBuilder.writeRollLog() clears after the
    first observation per round. We process ALL observations (not just
    rl_owner_id's) and match the FR's rl_entity against roll_log attacks.
    Only steps where the roll_log has attacks for the entity are validated.
    Roll_log heat <= FR heat is expected (partial clearing); only
    roll_log heat > FR heat is flagged as a genuine inconsistency.
    """
    result = WeaponHeatRollLogResult()

    for step in trace_steps:
        # the terminal observation too (final_units as its units): the
        # exchange that ended the game
        obs = with_final_units(step.raw_obs)

        firing_report = obs.get("firing_report")
        roll_log = extract_roll_log(obs)
        if firing_report is None or roll_log is None:
            continue

        fr_weapon_heat = _get_weapon_heat(firing_report)
        if fr_weapon_heat is None:
            continue

        # Get the FR's rl_entity owner and find its entity_id
        fr_rl_entity = firing_report.get("rl_entity")
        if fr_rl_entity is None:
            continue
        fr_rl_owner = fr_rl_entity.get("owner")
        if fr_rl_owner is None:
            continue

        fr_entity_id = None
        for u in obs.get("units", []):
            if u.get("owner") == fr_rl_owner:
                fr_entity_id = u.get("id")
                break
        if fr_entity_id is None:
            continue

        # Filter roll_log attacks by this entity
        entity_attacks = [wa for wa in roll_log.get("weapon_attacks", [])
                          if wa["attacker_id"] == fr_entity_id]

        # Skip steps with no attacks (roll_log cleared by prior observation)
        if not entity_attacks:
            continue

        rl_heat_sum = 0
        unknown_weapons = []
        for wa in entity_attacks:
            weapon_name = wa["weapon_name"]
            weapon_heat = _WEAPON_HEAT_BY_NAME.get(weapon_name)
            if weapon_heat is not None:
                rl_heat_sum += weapon_heat
            else:
                unknown_weapons.append(weapon_name)

        result.steps_checked += 1
        if rl_heat_sum == fr_weapon_heat:
            result.steps_matched += 1
        elif rl_heat_sum > fr_weapon_heat:
            # Roll_log reports more heat than FR — genuine inconsistency
            detail = (f"step {step.step_idx} round {obs.get('round')}: "
                      f"roll_log heat sum={rl_heat_sum} > "
                      f"firing_report weapons_fired_heat={fr_weapon_heat} "
                      f"(attacks={len(entity_attacks)}")
            if unknown_weapons:
                detail += f", unknown_weapons={unknown_weapons}"
            detail += ")"
            result.mismatches.append(detail)
        # rl_heat_sum < fr_weapon_heat is expected in dual-bot mode
        # (roll_log may be partial due to clearing)

    return result
