"""Validate roll log data from Java dice roll resolution.

Phase 1 (weapon attacks) cross-validates that:
1. roll_log is present in observations (after the first round)
2. Weapon attack outcomes are consistent with to-hit TNs
   (roll >= TN ↔ hit, roll < TN ↔ miss)
3. Weapon attacks reference valid entity IDs

Phase 2 adds validators for the remaining roll types:
- hit_locations: exact cross-check of Java's rolled location against the
  sim's hit tables (normal 2d6 front/left/right/rear, punch/kick 1d6)
- crits: crit-determination roll → num_crits mapping, blow-off markers
- psrs: roll vs TN vs passed consistency, fall facing attachment
- heat_checks: exact TN formula recompute from the record's own heat value
- initiative: 2d6 pairs with tie-reroll structure, and the sim's initiative
  replayed on Java's dice (who moves first)
- physical_attacks: roll vs TN vs hit, hit table + full kick/punch damage
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from megamek_gym.sim.unit import (
    HIT_TABLE_FRONT,
    HIT_TABLE_LEFT,
    HIT_TABLE_RIGHT,
    HIT_TABLE_REAR,
    HIT_TABLE_KICK_FRONT,
    HIT_TABLE_KICK_LEFT,
    HIT_TABLE_KICK_RIGHT,
    HIT_TABLE_KICK_REAR,
    HIT_TABLE_PUNCH_FRONT,
    HIT_TABLE_PUNCH_LEFT,
    HIT_TABLE_PUNCH_RIGHT,
    HIT_TABLE_PUNCH_REAR,
    LOC_NAMES,
    UNIT_TEMPLATES,
)
from tests.sim_validation.reconstruct import extract_roll_log, physical_phase_attacks, with_final_units

# Sim hit tables keyed by (java_table, java_side) — exact lookup targets
NORMAL_TABLES = {
    "front": HIT_TABLE_FRONT,
    "left": HIT_TABLE_LEFT,
    "right": HIT_TABLE_RIGHT,
    "rear": HIT_TABLE_REAR,
}
KICK_TABLES = {
    "front": HIT_TABLE_KICK_FRONT,
    "left": HIT_TABLE_KICK_LEFT,
    "right": HIT_TABLE_KICK_RIGHT,
    "rear": HIT_TABLE_KICK_REAR,
}
PUNCH_TABLES = {
    "front": HIT_TABLE_PUNCH_FRONT,
    "left": HIT_TABLE_PUNCH_LEFT,
    "right": HIT_TABLE_PUNCH_RIGHT,
    "rear": HIT_TABLE_PUNCH_REAR,
}


@dataclass
class RollLogValidationResult:
    """Aggregate validation result across all steps of a trace."""
    steps_with_roll_log: int = 0
    steps_without_roll_log: int = 0
    total_weapon_attacks: int = 0
    hit_miss_consistent: int = 0
    hit_miss_inconsistent: int = 0
    inconsistencies: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return self.hit_miss_inconsistent == 0 and self.steps_with_roll_log > 0


def validate_roll_log_step(raw_obs: dict, step_idx: int) -> list[str]:
    """Validate roll_log data from one observation step.

    Returns a list of error strings (empty = all consistent).
    """
    errors = []
    roll_log = extract_roll_log(raw_obs)
    if roll_log is None:
        return errors  # No roll_log this step (e.g., first round)

    # Get valid entity IDs from the observation
    entity_ids = {u["id"] for u in (raw_obs.get("units") or raw_obs.get("final_units") or [])}

    weapon_attacks = roll_log.get("weapon_attacks", [])
    for i, wa in enumerate(weapon_attacks):
        attacker_id = wa["attacker_id"]
        target_id = wa["target_id"]
        tn = wa["to_hit_tn"]
        roll = wa["to_hit_roll"]
        hit = wa["hit"]

        # Validate entity IDs are known
        if attacker_id not in entity_ids:
            errors.append(
                f"Step {step_idx} attack {i}: unknown attacker_id {attacker_id}"
            )
        if target_id not in entity_ids:
            errors.append(
                f"Step {step_idx} attack {i}: unknown target_id {target_id}"
            )

        # Validate roll range (2d6)
        if not (2 <= roll <= 12):
            errors.append(
                f"Step {step_idx} attack {i}: roll {roll} outside 2d6 range"
            )

        # Validate hit/miss consistency with roll vs TN
        # Note: AUTOMATIC_SUCCESS (-1 in Java) and AUTOMATIC_FAIL (-2) have
        # special TN values. Only validate for normal TNs (2-12).
        if 2 <= tn <= 12:
            expected_hit = roll >= tn
            if hit != expected_hit:
                errors.append(
                    f"Step {step_idx} attack {i}: "
                    f"{wa['weapon_name']} roll={roll} tn={tn} → "
                    f"expected {'hit' if expected_hit else 'miss'} "
                    f"but got {'hit' if hit else 'miss'}"
                )

    return errors


def validate_roll_log_trace(steps: list, entity_owners: dict | None = None) -> RollLogValidationResult:
    """Validate roll_log data across all steps of a game trace.

    Args:
        steps: List of StepTrace or DualStepTrace objects
        entity_owners: Optional entity_id → owner mapping (unused for now)

    Returns:
        Aggregate validation result
    """
    result = RollLogValidationResult()

    for step in steps:
        # the terminal observation too (final_units as its units): the
        # exchange that ended the game
        obs = with_final_units(step.raw_obs)

        roll_log = extract_roll_log(obs)
        if roll_log is None:
            result.steps_without_roll_log += 1
            continue

        result.steps_with_roll_log += 1

        weapon_attacks = roll_log.get("weapon_attacks", [])
        result.total_weapon_attacks += len(weapon_attacks)

        errors = validate_roll_log_step(obs, step.step_idx)
        if errors:
            result.hit_miss_inconsistent += len(errors)
            result.inconsistencies.extend(errors)
        else:
            result.hit_miss_consistent += len(weapon_attacks)

    return result


# ---------------------------------------------------------------------------
# Phase 2 validators
# ---------------------------------------------------------------------------

@dataclass
class Phase2ValidationResult:
    """Count + error aggregate for one Phase 2 roll type across a trace."""
    total: int = 0
    errors: list[str] = field(default_factory=list)
    # Extra observations surfaced for wrapper tests (e.g. PSR trigger strings)
    seen: set = field(default_factory=set)
    # Sim legs (validate_initiative_trace): records replayed through the sim,
    # first movers compared, records without a later movement decision
    sim_dice: int = 0
    sim_order: int = 0
    no_order: int = 0
    # Sim legs (validate_heat_checks_trace): rolled TNs and automatic outcomes
    sim_tn: int = 0
    sim_auto: int = 0


def _iter_roll_log_steps(steps):
    """Yield (step_idx, raw_obs, roll_log) for steps that carry a roll_log."""
    for step in steps:
        obs = step.raw_obs
        roll_log = extract_roll_log(obs)
        if roll_log is None:
            continue
        yield step.step_idx, obs, roll_log


def _tonnage_by_entity_id(raw_obs: dict) -> dict[int, float]:
    """Map entity id → tonnage by matching unit chassis+model to sim templates."""
    result = {}
    for u in raw_obs.get("units", []):
        name = f"{u.get('chassis', '')} {u.get('model', '')}".strip()
        tmpl = UNIT_TEMPLATES.get(name)
        if tmpl is not None:
            result[u["id"]] = tmpl.tonnage
    return result


# Locations a mek shooter aims at (Princess.calculateAimedShotLocation: the head
# only with includeHead = shooter.isInfantry(), never for a mek).
_AIMABLE_LOCATIONS = ("CT", "RT", "LT", "RA", "LA", "RL", "LL")


def _firing_state(obs: dict, entity_id: int) -> dict | None:
    """The entity's state at the firing phase whose rolls this observation
    reports (``firing_report``, built before any weapon fires)."""
    fr = obs.get("firing_report") or {}
    for state in [fr.get("rl_entity")] + list(fr.get("opp_entities") or []):
        if state and state.get("entity_id") == entity_id:
            return state
    return None


def _aimed_shot_errors(obs: dict, hl: dict) -> list[str]:
    """Why a roll -1 hit-location record is not a legal aimed shot ([] if it is).

    Legal: the target was immobile when the phase's shots were declared
    (``firing_report`` ``immobile`` = ``Entity.isImmobile()``: shut down or an
    unconscious pilot), the location is one Princess aims at and was intact at
    that moment (``calculateAimedShotLocation`` skips locations with no internal
    structure), and the rear flag follows the side (``new HitData(aimedLocation,
    side == SIDE_REAR, true)``).
    """
    errors = []
    location = hl["location"]
    if location not in _AIMABLE_LOCATIONS:
        errors.append(f"aimed shot at {location!r}, not a location a mek aims at")
    if hl["rear"] != (hl["side"] == "rear"):
        errors.append(f"aimed shot rear={hl['rear']} from side {hl['side']!r}")
    # A game-ending firing phase's report rides in the terminal observation
    # (RLBotClient passes it to buildTerminalObservation since megamek 2026-11-25).
    state = _firing_state(obs, hl["entity_id"])
    if state is None:
        return errors + [f"roll -1 (aimed shot?) on entity {hl['entity_id']} with "
                         "no firing_report state for it: cannot be an aimed shot"]
    if not state.get("immobile"):
        errors.append(f"roll -1 on entity {hl['entity_id']}, which was not "
                      "immobile at the firing phase: a hit-location roll was lost")
    if location in _AIMABLE_LOCATIONS and state["internal"][LOC_NAMES.index(location)] <= 0:
        errors.append(f"aimed shot at {location}, destroyed before the phase")
    sim_loc = _sim_aimed_location(obs, hl, state)
    if sim_loc is not None and sim_loc != location:
        errors.append(f"aimed shot at {location}, the sim's Princess aims at {sim_loc} "
                      "(firing.aimed_shot_location on the phase-start armor)")
    return errors


def _sim_aimed_location(obs: dict, hl: dict, state: dict) -> str | None:
    """The location the sim's Princess aims at on this target
    (``firing.aimed_shot_location``), on the target's armor and structure at
    the firing phase (``firing_report`` ``armor_front`` / ``armor_rear`` /
    ``internal``) and its weapons, for the aimable weapons the attacker fired
    at it (the roll log's ``weapon_attacks``); None when that cannot be built
    (no armor in the report, no attack record).

    1 v 1 only: every attack record at the target is taken as one shooter's
    (the first record's attacker supplies the template, and the aimable set is
    pooled over all records). With two shooters at one target Java aims per
    shooter on its own plan's weapons; the fixtures that call this are duels."""
    from megamek_gym.sim.firing import aimed_shot_location, can_aim_at_immobile
    from megamek_gym.sim.unit import UNIT_TEMPLATES, Location, Unit
    if "armor_front" not in state:
        return None
    eid = hl["entity_id"]
    units = {u["id"]: u for u in (obs.get("units") or obs.get("final_units") or [])}
    target = units.get(eid)
    attacks = [a for a in (obs.get("roll_log") or {}).get("weapon_attacks", [])
               if a["target_id"] == eid]
    if target is None or not attacks:
        return None
    tmpl = UNIT_TEMPLATES.get(f"{target.get('chassis', '')} {target.get('model', '')}".strip())
    shooter = units.get(attacks[0]["attacker_id"])
    stmpl = shooter and UNIT_TEMPLATES.get(f"{shooter.get('chassis', '')} {shooter.get('model', '')}".strip())
    if tmpl is None or stmpl is None:
        return None
    unit = Unit(tmpl, entity_id=eid, owner=target["owner"])
    for i, w in enumerate(target.get("weapons", [])):
        if i < len(unit.weapon_destroyed):
            unit.weapon_destroyed[i] = bool(w.get("destroyed"))
    for loc in Location:
        unit.armor[loc] = [state["armor_front"][loc], state["armor_rear"][loc], state["internal"][loc]]
        unit.loc_destroyed[loc] = state["internal"][loc] <= 0
    by_name = {w.name: w for w in stmpl.weapons}
    aimable = [by_name[a["weapon_name"]] for a in attacks
               if a["weapon_name"] in by_name and can_aim_at_immobile(by_name[a["weapon_name"]])]
    loc = aimed_shot_location(unit, aimable, hl["side"] == "rear")
    return loc.name if loc is not None else None


def validate_hit_locations_trace(steps) -> Phase2ValidationResult:
    """Exact cross-check of hit location rolls against the sim's hit tables.

    Normal/partial-cover tables roll 2d6; punch/kick tables roll 1d6. For
    table="normal" the resolved location must exactly match the sim's
    HIT_TABLE_{FRONT,LEFT,RIGHT,REAR}[roll]; punch/kick likewise. Partial
    cover records get range/name checks only (Java redirects leg hits to
    the cover — no sim table to compare against).
    """
    result = Phase2ValidationResult()
    for step_idx, obs, roll_log in _iter_roll_log_steps(steps):
        entity_ids = {u["id"] for u in (obs.get("units") or obs.get("final_units") or [])}
        crit_entities = {c["entity_id"] for c in roll_log.get("crits", [])}
        for i, hl in enumerate(roll_log.get("hit_locations", [])):
            result.total += 1
            where = f"Step {step_idx} hit_location {i}"
            table, side = hl["table"], hl["side"]
            roll, location, rear = hl["roll"], hl["location"], hl["rear"]

            if hl["entity_id"] not in entity_ids:
                result.errors.append(f"{where}: unknown entity_id {hl['entity_id']}")
            if location not in LOC_NAMES:
                result.errors.append(f"{where}: unknown location {location!r}")
                continue
            if rear and side != "rear":
                result.errors.append(f"{where}: rear hit from side {side!r}")

            if table in ("normal", "partial_cover") and roll == -1:
                # roll -1 = no die noted: an aimed shot that hit its location
                # (RollLog.completeHitLocation; Mek.innerRollHitLocationImpl
                # returns the aimed location on 6-8 without noting the roll).
                # Princess aims only at an immobile target (Princess.java
                # :1086-1093; no unit here has a targeting computer), so any
                # other -1 is a lost roll and fails.
                aimed_errors = _aimed_shot_errors(obs, hl)
                if aimed_errors:
                    result.errors.extend(f"{where}: {e}" for e in aimed_errors)
                else:
                    result.seen.add("aimed")
                continue
            if table in ("normal", "partial_cover"):
                if not (2 <= roll <= 12):
                    result.errors.append(f"{where}: roll {roll} outside 2d6 range")
                    continue
            elif table in ("punch", "kick"):
                if not (1 <= roll <= 6):
                    result.errors.append(f"{where}: roll {roll} outside 1d6 range")
                    continue
            else:
                result.errors.append(f"{where}: unexpected table {table!r}")
                continue

            sim_tables = {
                "normal": NORMAL_TABLES,
                "punch": PUNCH_TABLES,
                "kick": KICK_TABLES,
            }.get(table)
            if sim_tables is not None:
                sim_table = sim_tables.get(side)
                if sim_table is None:
                    result.errors.append(f"{where}: unexpected side {side!r}")
                    continue
                expected = LOC_NAMES[sim_table[roll]]
                if location != expected:
                    result.errors.append(
                        f"{where}: table={table} side={side} roll={roll} → "
                        f"Java resolved {location}, sim table says {expected}"
                    )
                # TAC: roll of 2 on a normal table grants a guaranteed crit
                # check — a crits record for this entity must appear this step.
                if table == "normal" and roll == 2 and hl["entity_id"] not in crit_entities:
                    result.errors.append(
                        f"{where}: TAC (roll=2) but no crits record for "
                        f"entity {hl['entity_id']} this step"
                    )
    return result


def validate_crits_trace(steps) -> Phase2ValidationResult:
    """Validate crit-determination roll → num_crits mapping (standard rules).

    roll ≤7 → 0 crits; 8-9 → 1; 10-11 → 2; 12+ → 3 crits (torso) or limb/head
    blow-off (marked "<LOC>_blown_off" with num_crits=0). roll=-1 means crits
    were applied without a determination roll (rollNumber=false paths).
    crits_applied may be shorter than num_crits when hittable slots run out.

    Harness check (T-931): Java's critical rolls against the critical table typed
    here; the sim's roll -> number of hits is compared with Java on Java's dice
    by the stored replays (seeded: a 10 giving 1 hit, 56 failures in 12 files).
    """
    result = Phase2ValidationResult()
    for step_idx, obs, roll_log in _iter_roll_log_steps(steps):
        entity_ids = {u["id"] for u in (obs.get("units") or obs.get("final_units") or [])}
        for i, cr in enumerate(roll_log.get("crits", [])):
            result.total += 1
            where = f"Step {step_idx} crit {i}"
            roll, num_crits = cr["roll"], cr["num_crits"]
            applied = cr["crits_applied"]
            result.seen.update(applied)

            if cr["entity_id"] not in entity_ids:
                result.errors.append(f"{where}: unknown entity_id {cr['entity_id']}")
            if cr["location"] not in LOC_NAMES:
                result.errors.append(f"{where}: unknown location {cr['location']!r}")

            blown_off = len(applied) == 1 and applied[0].endswith("_blown_off")
            if blown_off:
                if num_crits != 0:
                    result.errors.append(f"{where}: blow-off with num_crits={num_crits}")
                if roll != -1 and roll < 12:
                    result.errors.append(f"{where}: blow-off on roll {roll} (< 12)")
                continue

            if roll == -1:
                expected = 1  # rollNumber=false applies exactly one crit
            elif roll <= 7:
                expected = 0
            elif roll <= 9:
                expected = 1
            elif roll <= 11:
                expected = 2
            else:
                expected = 3
            if num_crits != expected:
                result.errors.append(
                    f"{where}: roll={roll} → expected {expected} crits, got {num_crits}"
                )
            if len(applied) > max(num_crits, 0):
                result.errors.append(
                    f"{where}: {len(applied)} crits applied > num_crits {num_crits}"
                )
    return result


def validate_psrs_trace(steps) -> Phase2ValidationResult:
    """Validate PSR roll/TN/passed/fall-facing consistency.

    roll=-1 marks an auto-fail (AUTOMATIC_FAIL/IMPOSSIBLE base, e.g. destroyed
    gyro) — passed must be False and the TN sentinel is not range-checked.
    Normal rolls: passed == (roll >= target_number). fall_facing is the
    absolute post-fall facing (0-5) attached when the entity actually falls;
    -1 when passed or when failure didn't cause a fall.

    Harness check (T-931): Java's records against Java's; the sim's PSR target
    numbers are compared with Java's per roll by the fire exchange
    (``fire_exchange`` "roll target sim ... java ..."), the physical exchange
    (``_compare_phase_psrs``) and the breach replay.
    """
    result = Phase2ValidationResult()
    for step_idx, obs, roll_log in _iter_roll_log_steps(steps):
        entity_ids = {u["id"] for u in (obs.get("units") or obs.get("final_units") or [])}
        for i, psr in enumerate(roll_log.get("psrs", [])):
            result.total += 1
            where = f"Step {step_idx} psr {i}"
            roll, tn = psr["roll"], psr["target_number"]
            passed, facing = psr["passed"], psr["fall_facing"]
            result.seen.add(psr["trigger"])

            if psr["entity_id"] not in entity_ids:
                result.errors.append(f"{where}: unknown entity_id {psr['entity_id']}")
            if not psr["trigger"]:
                result.errors.append(f"{where}: empty trigger")

            if roll == -1:
                if passed:
                    result.errors.append(f"{where}: auto-fail marked passed")
            else:
                if not (2 <= roll <= 12):
                    result.errors.append(f"{where}: roll {roll} outside 2d6 range")
                elif passed != (roll >= tn):
                    result.errors.append(
                        f"{where}: trigger={psr['trigger']!r} roll={roll} tn={tn} "
                        f"→ expected {'pass' if roll >= tn else 'fail'}, got "
                        f"{'pass' if passed else 'fail'}"
                    )

            if facing not in (-1, 0, 1, 2, 3, 4, 5):
                result.errors.append(f"{where}: fall_facing {facing} invalid")
            if passed and facing != -1:
                result.errors.append(f"{where}: passed PSR has fall_facing {facing}")
    return result


def _heat_check_unit(obs: dict, entity_id: int):
    """The sim unit of a heat-check record's entity, rebuilt from the
    observation (template by chassis / model); None when the entity is not in
    it. Every ammunition bin full and unhit, the crew active, not shut down:
    the threshold probes below need a bin that can explode and nothing else
    from the state."""
    from tests.sim_validation.fire_plan import unit_name
    from tests.sim_validation.reconstruct import reconstruct_unit

    for u in obs.get("units") or obs.get("final_units") or []:
        if u.get("id") == entity_id and u.get("crit_state") is not None:
            unit = reconstruct_unit(u, unit_name(u))
            unit.ammo_remaining = [b.shots for b in unit.template.ammo]
            unit.ammo_slot_hit = [False] * len(unit.template.ammo)
            unit.shutdown = False
            unit.unconscious = unit.crew_dead = unit.crew_killed = unit.crew_ejected = False
            return unit
    return None


def _sim_heat_probe(unit, heat: int, kind: str, roll: int) -> tuple[bool, int]:
    """One sim heat roll at *heat* on a copy of *unit* with the 2d6 total
    *roll*: ``kind`` "shutdown" (``check_overheat``, the ammunition roll, if
    any, a 12), "ammo" (``check_overheat`` of a mek that may not shut down)
    or "startup" (``attempt_startup`` of a shut-down mek). Returns (the event
    happened, dice drawn)."""
    import copy

    from megamek_gym.sim import heat as sim_heat
    from megamek_gym.sim.replay_rng import ReplayRng

    u = copy.deepcopy(unit)
    u.heat = heat
    if kind == "startup":
        u.shutdown = True
        rng = ReplayRng(_dice_for(roll))
        ev = sim_heat.attempt_startup(u, rng)
        return (ev is not None and ev["type"] == "startup"), rng.consumed
    if kind == "shutdown":
        rng = ReplayRng(_dice_for(roll) + [6, 6])     # the ammunition roll a 12
        eff = sim_heat.check_overheat(u, rng)
        return eff["shutdown"], rng.consumed
    rng = ReplayRng(_dice_for(roll) + [6] * 64)    # 6s: the explosion's own rolls
    eff = sim_heat.check_overheat(u, rng, may_shut_down=False)
    return eff["ammo_explosion"], min(rng.consumed, 2)


def _sim_heat_tn(unit, heat: int, kind: str) -> int | None:
    """The sim's target number for a heat roll at *heat*: the lowest 2d6 total
    that avoids the shutdown / explosion or makes the startup (probed with
    ``_sim_heat_probe`` over 2-12); 13 when none does, None when the sim rolls
    no dice for it."""
    outcomes = {}
    for r in range(2, 13):
        happened, used = _sim_heat_probe(unit, heat, kind, r)
        if used == 0:
            return None
        outcomes[r] = happened if kind == "startup" else not happened
    return next((r for r in range(2, 13) if outcomes[r]), 13)


def validate_heat_checks_trace(steps) -> Phase2ValidationResult:
    """Heat shutdown / startup / ammunition records.

    Java's record against the formula typed here (from the record's own heat):
    - shutdown/startup TN = 4 + ((heat - 14) // 4) * 2, shutdown on roll < TN,
      startup on roll >= TN
    - ammo TN = 4 + 2*(heat>=23) + 2*(heat>=28), explosion on roll < TN
    TN=-1 marks automatic outcomes: startup auto-succeeds below heat 14;
    shutdown is automatic at heat 30+ (or a KO pilot at 14+).

    Sim leg: every rolled TN of the record is the sim's own
    (``heat.check_overheat`` / ``heat.attempt_startup`` on the unit rebuilt from
    the observation, probed at the record's heat for every 2d6 total:
    ``_sim_heat_tn``), the sim's outcome on Java's roll is Java's, and an
    automatic shutdown at 30+ / startup below 14 is automatic in the sim too
    (no dice). ``result.sim_tn`` counts the TNs compared, ``result.sim_auto``
    the automatic outcomes."""
    result = Phase2ValidationResult()
    for step_idx, obs, roll_log in _iter_roll_log_steps(steps):
        entity_ids = {u["id"] for u in (obs.get("units") or obs.get("final_units") or [])}
        for i, hc in enumerate(roll_log.get("heat_checks", [])):
            result.total += 1
            where = f"Step {step_idx} heat_check {i}"
            heat = hc["heat"]

            if hc["entity_id"] not in entity_ids:
                result.errors.append(f"{where}: unknown entity_id {hc['entity_id']}")

            expected_sd_tn = 4 + ((heat - 14) // 4) * 2

            sd_tn, sd_roll = hc["shutdown_tn"], hc["shutdown_roll"]
            if sd_tn >= 0:
                if sd_tn != expected_sd_tn:
                    result.errors.append(
                        f"{where}: heat={heat} shutdown_tn={sd_tn}, "
                        f"formula says {expected_sd_tn}"
                    )
                if not (2 <= sd_roll <= 12):
                    result.errors.append(f"{where}: shutdown_roll {sd_roll} invalid")
                elif hc["shutdown"] != (sd_roll < sd_tn):
                    result.errors.append(
                        f"{where}: shutdown roll={sd_roll} tn={sd_tn} → "
                        f"inconsistent shutdown={hc['shutdown']}"
                    )
            elif hc["shutdown"] and heat < 14:
                result.errors.append(
                    f"{where}: automatic shutdown at heat {heat} (< 14)"
                )

            ammo_tn, ammo_roll = hc["ammo_explosion_tn"], hc["ammo_explosion_roll"]
            if ammo_tn >= 0:
                expected_ammo_tn = 4 + (2 if heat >= 23 else 0) + (2 if heat >= 28 else 0)
                if heat < 19:
                    result.errors.append(f"{where}: ammo check at heat {heat} (< 19)")
                if ammo_tn != expected_ammo_tn:
                    result.errors.append(
                        f"{where}: heat={heat} ammo_tn={ammo_tn}, "
                        f"formula says {expected_ammo_tn}"
                    )
                if not (2 <= ammo_roll <= 12):
                    result.errors.append(f"{where}: ammo_roll {ammo_roll} invalid")
                elif hc["ammo_exploded"] != (ammo_roll < ammo_tn):
                    result.errors.append(
                        f"{where}: ammo roll={ammo_roll} tn={ammo_tn} → "
                        f"inconsistent ammo_exploded={hc['ammo_exploded']}"
                    )
            elif hc["ammo_exploded"]:
                result.errors.append(f"{where}: ammo_exploded without a roll")

            su_tn, su_roll = hc["startup_tn"], hc["startup_roll"]
            if su_tn >= 0:
                if not (14 <= heat < 30):
                    result.errors.append(
                        f"{where}: rolled startup at heat {heat} (outside 14-29)"
                    )
                if su_tn != expected_sd_tn:
                    result.errors.append(
                        f"{where}: heat={heat} startup_tn={su_tn}, "
                        f"formula says {expected_sd_tn}"
                    )
                if not (2 <= su_roll <= 12):
                    result.errors.append(f"{where}: startup_roll {su_roll} invalid")
                elif hc["started_up"] != (su_roll >= su_tn):
                    result.errors.append(
                        f"{where}: startup roll={su_roll} tn={su_tn} → "
                        f"inconsistent started_up={hc['started_up']}"
                    )
            elif hc["started_up"] and heat >= 14:
                result.errors.append(
                    f"{where}: automatic startup at heat {heat} (>= 14)"
                )
            unit = _heat_check_unit(obs, hc["entity_id"])
            if unit is None:
                result.errors.append(f"{where}: entity {hc['entity_id']} not in the observation, "
                                     "no sim leg")
                continue
            for kind, tn_key, roll_key, out_key in (
                    ("shutdown", "shutdown_tn", "shutdown_roll", "shutdown"),
                    ("ammo", "ammo_explosion_tn", "ammo_explosion_roll", "ammo_exploded"),
                    ("startup", "startup_tn", "startup_roll", "started_up")):
                if hc[tn_key] < 0 or not (2 <= hc[roll_key] <= 12):
                    continue
                result.sim_tn += 1
                sim_tn = _sim_heat_tn(unit, heat, kind)
                sim_out, _ = _sim_heat_probe(unit, heat, kind, hc[roll_key])
                java_out = hc[out_key]
                if kind == "ammo":
                    sim_out = sim_out and java_out    # Java: no bin left to explode
                if sim_tn != hc[tn_key] or sim_out != java_out:
                    result.errors.append(
                        f"{where}: heat {heat} {kind}: sim TN {sim_tn}, Java {hc[tn_key]}; "
                        f"roll {hc[roll_key]}: sim {sim_out}, Java {java_out}")
            auto = hc.get("automatic") or ""
            if auto == "shutdown_heat_30":
                result.sim_auto += 1
                happened, used = _sim_heat_probe(unit, heat, "shutdown", 12)
                if not happened or used != (2 if heat >= 19 else 0):
                    result.errors.append(
                        f"{where}: heat {heat}: Java shuts down without a roll; sim "
                        f"shutdown {happened}, {used} dice drawn")
            elif auto == "startup_below_14":
                result.sim_auto += 1
                happened, used = _sim_heat_probe(unit, heat, "startup", 2)
                if not happened or used:
                    result.errors.append(
                        f"{where}: heat {heat}: Java starts up without a roll; sim "
                        f"startup {happened}, {used} dice drawn")
            elif auto:
                result.errors.append(f"{where}: automatic {auto!r} has no sim leg")
    return result


def _dice_for(total: int) -> list[int]:
    """Two d6 faces summing to a recorded 2d6 *total* (the sim reads only the sum)."""
    first = min(6, total - 1)
    return [first, total - first]


def sim_initiative(rolls: list[dict]) -> tuple[int, tuple[int, int], int]:
    """The sim's ``Game._roll_initiative`` on Java's initiative dice.

    *rolls*: a roll log ``initiative.rolls`` list, Java's draws in order (each
    pair: the first player Java rolls for, then the other). The sim draws the
    RL unit's 2d6 first, then the opponent's, and rerolls ties; Java rolls in
    player-id order, and every collector's RL player is player 0, so the sim's
    RL roll is Java's first roll of each pair. Returns (the player id the sim
    lets move first, the sim's final (first player's, second player's) pair,
    the number of d6 the sim drew)."""
    from types import SimpleNamespace

    from megamek_gym.sim.game import Game
    from megamek_gym.sim.replay_rng import ReplayRng

    dice = [d for r in rolls for d in _dice_for(r["roll"])]
    stub = SimpleNamespace(rng=ReplayRng(dice))
    Game._roll_initiative(stub)
    p_first, p_second = rolls[0]["player_id"], rolls[1]["player_id"]
    last = stub._last_initiative
    first = p_first if stub.rl_moves_first else p_second
    return first, (last["rl_roll"], last["opp_roll"]), stub.rng.consumed


def java_first_mover(obs: dict, rolls: list[dict]) -> int | None:
    """The player Java let move first this round, read from a movement
    decision's observation: ``rl_moves_first`` is ``getTurnIndex() == 0`` for
    the client whose unit is active (ObservationBuilder.java:194), so the first
    mover is that unit's owner when it is set and the other player when not
    (Princess games and dual-bot games alike). None when the observation is not
    a movement decision (no ``rl_moves_first`` / ``active_entity_id``)."""
    if "rl_moves_first" not in obs or "active_entity_id" not in obs:
        return None
    if obs.get("phase") not in (None, "MOVEMENT"):
        return None
    owners = {u["id"]: u["owner"] for u in (obs.get("units") or obs.get("final_units") or [])}
    active = owners.get(obs["active_entity_id"])
    if active is None:
        return None
    if obs["rl_moves_first"]:
        return active
    others = {r["player_id"] for r in rolls} - {active}
    return others.pop() if len(others) == 1 else None


def compare_initiative(rolls: list[dict], first_mover: int | None, where: str,
                       result: "Phase2ValidationResult") -> None:
    """Sim leg of one initiative record: the sim's ``_roll_initiative`` on
    Java's dice must draw every die Java rolled (a tie rerolled, the last pair
    untied), end on Java's last pair, and let Java's first mover move first.
    Counts ``sim_dice`` (records replayed) and ``sim_order`` (first movers
    compared)."""
    try:
        first, pair, used = sim_initiative(rolls)
    except (IndexError, ValueError) as e:
        result.errors.append(f"{where}: the sim's initiative does not replay Java's rolls ({e})")
        return
    result.sim_dice += 1
    java_pair = (rolls[-2]["roll"], rolls[-1]["roll"])
    if used != 2 * len(rolls) or pair != java_pair:
        result.errors.append(
            f"{where}: sim drew {used} of Java's {2 * len(rolls)} dice, last pair "
            f"{pair}, Java's {java_pair}")
    if first_mover is not None:
        result.sim_order += 1
        if first != first_mover:
            result.errors.append(
                f"{where}: rolls {[r['roll'] for r in rolls]}: sim moves player "
                f"{first} first, Java player {first_mover}")


def validate_initiative_trace(steps) -> Phase2ValidationResult:
    """Initiative: Java's record checked for structure (2d6 pairs, a tie
    followed by a reroll pair, the final pair untied) and, as the sim leg, the
    sim's ``Game._roll_initiative`` replayed on Java's dice
    (``compare_initiative``): the dice it draws, its final pair and who moves
    first, Java's first mover read from the round's first movement decision
    (``java_first_mover``; an initiative record on an ``INITIATIVE_REPORT``
    observation takes it from the next movement observation of the round).
    ``result.sim_dice`` counts the records replayed, ``result.sim_order`` the
    first movers compared; a record without a later movement decision in its
    round (the trace's last observation, an ``INITIATIVE_REPORT`` of a game cut
    at its round limit) is counted in ``result.no_order``."""
    result = Phase2ValidationResult()
    steps = list(steps)
    for k, (step_idx, obs, roll_log) in enumerate(
            (s.step_idx, s.raw_obs, extract_roll_log(s.raw_obs)) for s in steps):
        if roll_log is None:
            continue
        initiative = roll_log.get("initiative")
        if not initiative:
            continue
        result.total += 1
        where = f"Step {step_idx} initiative"
        rolls = initiative.get("rolls", [])

        if len(rolls) < 2 or len(rolls) % 2 != 0:
            result.errors.append(f"{where}: {len(rolls)} rolls (expected 2 per round)")
            continue
        pairs = [(rolls[j], rolls[j + 1]) for j in range(0, len(rolls), 2)]
        bad = False
        for k2, (a, b) in enumerate(pairs):
            for entry in (a, b):
                if not (2 <= entry["roll"] <= 12):
                    result.errors.append(
                        f"{where}: pair {k2} roll {entry['roll']} outside 2d6 range"
                    )
                    bad = True
            if (a["player_id"], b["player_id"]) != (rolls[0]["player_id"], rolls[1]["player_id"]):
                result.errors.append(f"{where}: pair {k2} players out of Java's roll order")
                bad = True
            if a["player_id"] == b["player_id"]:
                result.errors.append(f"{where}: pair {k2} has duplicate player ids")
                bad = True
            tied = a["roll"] == b["roll"]
            is_last = k2 == len(pairs) - 1
            if tied and is_last:
                result.errors.append(f"{where}: final pair tied at {a['roll']}")
            if not tied and not is_last:
                result.errors.append(
                    f"{where}: pair {k2} untied but reroll pair follows"
                )
        if bad:
            continue
        first_mover = None
        for later in steps[k:]:
            lo = later.raw_obs
            if lo.get("round") != obs.get("round"):
                break
            first_mover = java_first_mover(lo, rolls)
            if first_mover is not None:
                break
        if first_mover is None:
            result.no_order += 1
        compare_initiative(rolls, first_mover, where, result)
    return result


def validate_physical_attacks_trace(steps) -> Phase2ValidationResult:
    """Validate physical attack rolls: hit ↔ roll >= TN, hit table membership,
    full kick floor(t/5) / punch ceil(t/10) damage, and the missed-kick PSR.

    Harness check (T-931): damage from ``tons / 5`` typed here; the sim's punch
    and kick damage (``melee.punch_damage`` / ``kick_damage``) is compared with
    Java's per decision by ``test_princess_melee::test_damage_and_threat_arc``
    (seeded: punch damage tons / 10, caught there) and resolved on Java's dice
    by ``test_physical_replay_games`` and the physical exchange.
    """
    result = Phase2ValidationResult()
    for step_idx, obs, roll_log in _iter_roll_log_steps(steps):
        entity_ids = {u["id"] for u in (obs.get("units") or obs.get("final_units") or [])}
        tonnage = _tonnage_by_entity_id(obs)
        psr_entities = {
            p["entity_id"] for p in roll_log.get("psrs", [])
            if "kick" in p["trigger"].lower()
        }
        # a skid's avoid / charge records (SKID_KINDS) are not physical-phase
        # attacks: tests/test_skid_unit.py replays them
        for i, pa in enumerate(physical_phase_attacks(roll_log)):
            result.total += 1
            where = f"Step {step_idx} physical {i}"
            attack_type = pa["attack_type"]
            tn, roll, hit = pa["to_hit_tn"], pa["to_hit_roll"], pa["hit"]
            result.seen.add(attack_type)

            if pa["attacker_id"] not in entity_ids:
                result.errors.append(f"{where}: unknown attacker_id {pa['attacker_id']}")
            if pa["target_id"] not in entity_ids:
                result.errors.append(f"{where}: unknown target_id {pa['target_id']}")
            if attack_type not in ("punch_left", "punch_right", "kick_left", "kick_right"):
                result.errors.append(f"{where}: unexpected attack_type {attack_type!r}")
                continue

            if not (2 <= roll <= 12):
                result.errors.append(f"{where}: roll {roll} outside 2d6 range")
            elif hit != (roll >= tn):
                result.errors.append(
                    f"{where}: {attack_type} roll={roll} tn={tn} → expected "
                    f"{'hit' if roll >= tn else 'miss'}, got {'hit' if hit else 'miss'}"
                )

            is_kick = attack_type.startswith("kick")
            if hit:
                # Location membership is NOT restricted per attack type: Java
                # picks the hit table by target posture/height (kick vs prone
                # uses the full-body table), and the hit_locations records
                # exact-check whichever table was rolled.
                if pa["hit_location"] not in LOC_NAMES:
                    result.errors.append(
                        f"{where}: {attack_type} hit location "
                        f"{pa['hit_location']!r} unknown"
                    )
                tons = tonnage.get(pa["attacker_id"])
                if tons is not None:
                    expected_dmg = (
                        math.floor(tons / 5) if is_kick else math.ceil(tons / 10)
                    )
                    if pa["damage"] != expected_dmg:
                        result.errors.append(
                            f"{where}: {attack_type} damage {pa['damage']} != "
                            f"{expected_dmg} (tonnage {tons}, undamaged attacker)"
                        )
            else:
                if pa["hit_location"]:
                    result.errors.append(
                        f"{where}: miss with hit_location {pa['hit_location']!r}"
                    )
                if is_kick and pa["attacker_id"] not in psr_entities:
                    result.errors.append(
                        f"{where}: missed kick but no kick PSR for attacker "
                        f"{pa['attacker_id']} this step"
                    )
    return result


@dataclass
class AimDecisionResult:
    """Per weapon hit: did Java aim (bridge ``hit_locations.aimed_location``)
    and at what, against the sim's decision for the same shot."""
    hits: int = 0
    counts: dict = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)


def validate_aim_decisions(steps, board) -> AimDecisionResult:
    """Both directions of Princess's aimed-shot decision, per weapon hit.

    Java: every 2d6 hit-location record carries ``aimed_location`` ("" when
    the attack was not aimed) and ``aim_roll`` (the aimed-shot branch's first
    2d6, ``Mek.innerRollHitLocationImpl``; megamek pilot-bridge logging). The
    attack a record locates is the last ``weapon_attacks`` record before it
    (roll-log ``seq``) at that target.

    Sim, on the firing phase's state (``firing_report``): the RL unit never
    aims (PrincessFireProxy). Princess aims a shot iff the target is immobile,
    it has no partial cover from her (``firing.target_has_partial_cover`` on
    the firing-report positions; Princess.checkForEnhancedTargeting), the
    weapon can aim (``can_aim_at_immobile``) and its to-hit number is at most
    12 (+1 for a shot that can destroy the location), at
    ``firing.aimed_shot_location``. Also checked: the record's table is
    ``partial_cover`` iff the sim gives the target cover (Java sets the
    partial-cover table whenever the to-hit has cover, ComputeTerrainMods.java
    :182-195), and an aimed record's location is the aimed one exactly when
    the aim roll was 6-8.
    """
    from megamek_gym.sim.firing import (
        _TORSOS, can_aim_at_immobile, target_has_partial_cover, weapon_damage_at_range,
    )
    from megamek_gym.sim.los import LosTable
    from megamek_gym.sim.unit import Location
    from tests.sim_validation.fire_plan import unit_name
    from tests.sim_validation.reconstruct import reconstruct_unit, set_firing_state

    res = AimDecisionResult()
    los = LosTable(board)

    def bump(k):
        res.counts[k] = res.counts.get(k, 0) + 1

    for step_idx, obs, log in _iter_roll_log_steps(steps):
        attacks = sorted(log.get("weapon_attacks", []), key=lambda a: a["seq"])
        units = {u["id"]: u for u in (obs.get("units") or obs.get("final_units") or [])}
        # the RL unit: the firing report's (the game's last observation has no
        # active entity, -1: the old T-284, the RL unit's hits read as hers)
        rl_id = ((obs.get("firing_report") or {}).get("rl_entity") or {}).get(
            "entity_id", obs.get("active_entity_id"))
        for hl in log.get("hit_locations", []):
            if hl["table"] not in ("normal", "partial_cover"):
                continue
            # the event this location belongs to: the latest weapon attack at
            # the target, physical attack at it (a skid's charge included: its
            # clusters' location rolls are its own), or fall of it before the
            # record
            events = ([(a["seq"], "weapon", a) for a in attacks if a["target_id"] == hl["entity_id"]]
                      + [(p["seq"], "physical", p) for p in log.get("physical_attacks", [])
                         if p["target_id"] == hl["entity_id"]]
                      + [(p["seq"], "fall", p) for p in log.get("psrs", [])
                         if p["entity_id"] == hl["entity_id"] and not p["passed"]])
            prior = sorted((e for e in events if e[0] < hl["seq"]), key=lambda e: e[0])
            if not prior or prior[-1][1] != "weapon":
                continue                    # a fall's or a physical attack's location roll
            a = prior[-1][2]
            where = f"step {step_idx} round {obs.get('round')} hit {hl}"
            if "aimed_location" not in hl:
                res.errors.append(f"{where}: no aimed_location (megamek pilot-bridge logging)")
                continue
            res.hits += 1
            java_aim = hl["aimed_location"] or None
            if java_aim is not None:
                in_band = 5 < hl["aim_roll"] < 9
                if in_band != (hl["location"] == java_aim and hl["roll"] == -1):
                    res.errors.append(f"{where}: aim roll {hl['aim_roll']} vs location")
            att_state = _firing_state(obs, a["attacker_id"])
            tgt_state = _firing_state(obs, hl["entity_id"])
            if att_state is None or tgt_state is None or a["attacker_id"] not in units \
                    or hl["entity_id"] not in units:
                res.errors.append(f"{where}: no firing-report state to decide from")
                continue
            att = reconstruct_unit(units[a["attacker_id"]], unit_name(units[a["attacker_id"]]))
            set_firing_state(att, att_state)
            tgt = reconstruct_unit(units[hl["entity_id"]], unit_name(units[hl["entity_id"]]))
            set_firing_state(tgt, tgt_state)
            cover = target_has_partial_cover(att, tgt, board, los)
            if cover != (hl["table"] == "partial_cover"):
                res.errors.append(f"{where}: sim cover {cover}, Java table {hl['table']} "
                                  f"(attack {a}; attacker {att_state}; target {tgt_state})")
            w = next((w for w in att.template.weapons if w.name == a["weapon_name"]), None)
            want = None
            if a["attacker_id"] == rl_id:
                bump("rl_hit")
            elif w is None:
                res.errors.append(f"{where}: weapon {a['weapon_name']} not in the template")
                continue
            elif tgt_state.get("immobile") and can_aim_at_immobile(w):
                if cover:
                    bump("immobile_cover")
                else:
                    loc = _sim_aimed_location(obs, hl, tgt_state)
                    if loc is not None:
                        L = Location[loc]
                        rear = hl["side"] == "rear" and L in _TORSOS
                        threshold = (tgt_state["armor_rear" if rear else "armor_front"][L]
                                     + tgt_state["internal"][L])
                        dist = board.hex_distance(att.x, att.y, tgt.x, tgt.y)
                        offset = 1 if weapon_damage_at_range(w, dist) >= threshold else 0
                        if a["to_hit_tn"] <= 12 + offset:
                            want = loc
                    bump("immobile_open")
            elif tgt_state.get("immobile"):
                bump("immobile_missile")
            if java_aim is not None:
                bump("java_aimed")
            if java_aim != want:
                res.errors.append(f"{where}: Java aimed at {java_aim}, the sim's Princess at {want} "
                                  f"(attack {a}, cover {cover}, immobile {tgt_state.get('immobile')})")
    return res
