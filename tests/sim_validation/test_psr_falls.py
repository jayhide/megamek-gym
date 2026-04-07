"""Tier 2: PSR/fall mechanics cross-validation via Java observation traces.

Validates that prone transitions, fall triggers, stand-up conditions, and
movement point reductions from crit damage are consistent with BattleTech
rules. Uses deterministic state injection (gyro_hits, hip actuator damage)
for guaranteed outcomes rather than relying on stochastic dice rolls.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from tests.sim_validation.reconstruct import (
    compute_armor_deltas,
    compute_firing_damage_from_roll_log,
    extract_crit_state,
    extract_unit_state,
)


@dataclass
class PSRFallValidationResult:
    """Results of PSR/fall consistency checks."""
    fall_events: int = 0           # prone transitions (False -> True)
    stand_events: int = 0          # prone transitions (True -> False)
    unexplained_falls: list[str] = field(default_factory=list)
    gyro_destroyed_not_prone: list[str] = field(default_factory=list)
    stand_mp_errors: list[str] = field(default_factory=list)
    damage_formula_errors: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return (not self.unexplained_falls
                and not self.gyro_destroyed_not_prone
                and not self.stand_mp_errors)


def _compute_total_damage(armor_deltas: list[dict]) -> int:
    """Sum all positive damage deltas across all locations."""
    total = 0
    for d in armor_deltas:
        total += max(0, d.get("front_delta", 0))
        total += max(0, d.get("rear_delta", 0))
        total += max(0, d.get("internal_delta", 0))
    return total


def _leg_destroyed_this_step(armor_deltas: list[dict]) -> bool:
    """Check if any leg location was destroyed in this step."""
    for d in armor_deltas:
        loc = d.get("location", "")
        if loc in ("RL", "LL") and d.get("location_destroyed", False):
            return True
    return False


def _classify_fall_trigger(prev_unit: dict, curr_unit: dict,
                           prev_crit: dict | None, curr_crit: dict | None,
                           armor_deltas: list[dict]) -> list[str]:
    """Classify what could have triggered a fall between two observations.

    Returns list of possible trigger reasons (OR logic — multiple can co-occur
    in a single observation step). Empty list means unexplained fall.
    """
    triggers = []

    # 1. Leg destroyed (internal > 0 -> <= 0)
    if _leg_destroyed_this_step(armor_deltas):
        triggers.append("leg_destroyed")

    if prev_crit is None or curr_crit is None:
        return triggers

    # 2. Gyro just destroyed (gyro_hits went from <2 to >=2) — automatic fall
    prev_gyro = prev_crit.get("gyro_hits", 0)
    curr_gyro = curr_crit.get("gyro_hits", 0)
    if prev_gyro < 2 and curr_gyro >= 2:
        triggers.append("gyro_destroyed")

    # 3. New gyro hit (PSR with +3 modifier, may fail)
    if curr_gyro > prev_gyro and curr_gyro < 2:
        triggers.append("new_gyro_hit")

    # 4. 20+ damage in this step (damage PSR)
    total_dmg = _compute_total_damage(armor_deltas)
    if total_dmg >= 20:
        triggers.append("damage_20plus")

    # 5. New hip hit (PSR with +2 modifier)
    for leg_name in ("right_leg", "left_leg"):
        prev_leg = prev_crit.get(leg_name, {})
        curr_leg = curr_crit.get(leg_name, {})
        if curr_leg.get("hip_hits", 0) > prev_leg.get("hip_hits", 0):
            triggers.append(f"hip_hit_{leg_name}")

    # 6. New leg actuator hit (PSR with +1 modifier)
    for leg_name in ("right_leg", "left_leg"):
        prev_leg = prev_crit.get(leg_name, {})
        curr_leg = curr_crit.get(leg_name, {})
        for f in ("upper_leg_hits", "lower_leg_hits", "foot_hits"):
            if curr_leg.get(f, 0) > prev_leg.get(f, 0):
                triggers.append(f"leg_actuator_{leg_name}_{f}")

    return triggers


def validate_gyro_destroyed_implies_prone(
    trace_steps: list, owner_id: int,
) -> list[str]:
    """When gyro_hits transitions from <2 to >=2 in combat, unit must fall.

    This checks that when the gyro becomes destroyed (gyro_hits goes from
    <2 to >=2 between consecutive observations), the unit becomes prone.
    Injected gyro damage (present from step 0) does NOT trigger an immediate
    fall — only combat-induced gyro destruction does.

    Allows one-step lag (fall may appear in next observation).
    """
    errors = []
    pending_check = False
    pending_step = -1

    for i in range(1, len(trace_steps)):
        prev_obs = trace_steps[i - 1].raw_obs
        curr_obs = trace_steps[i].raw_obs

        if curr_obs.get("terminated") or curr_obs.get("truncated"):
            if pending_check:
                errors.append(
                    f"step {pending_step}: gyro just destroyed but unit "
                    f"not prone (end of trace/terminal)"
                )
                pending_check = False
            continue

        curr_unit = extract_unit_state(curr_obs, owner_id)
        if curr_unit is None:
            continue

        is_prone = curr_unit.get("prone", False)
        is_destroyed = curr_unit.get("destroyed", False)

        # Resolve pending check from previous step
        if pending_check:
            if not is_prone and not is_destroyed:
                errors.append(
                    f"step {pending_step}: gyro just destroyed but unit not "
                    f"prone (checked at step {trace_steps[i].step_idx}, "
                    f"still standing)"
                )
            pending_check = False

        # Detect gyro destruction transition (< 2 -> >= 2)
        prev_crit = extract_crit_state(prev_obs, owner_id)
        curr_crit = extract_crit_state(curr_obs, owner_id)
        if prev_crit is None or curr_crit is None:
            continue

        prev_gyro = prev_crit.get("gyro_hits", 0)
        curr_gyro = curr_crit.get("gyro_hits", 0)

        if prev_gyro < 2 and curr_gyro >= 2:
            # Gyro just became destroyed — unit should fall
            if not is_prone and not is_destroyed:
                pending_check = True
                pending_step = trace_steps[i].step_idx

    if pending_check:
        errors.append(
            f"step {pending_step}: gyro just destroyed but unit not prone "
            f"(end of trace)"
        )

    return errors


def validate_gyro_destroyed_auto_fall(
    trace_steps: list, owner_id: int,
) -> dict:
    """For gyro_destroyed_trace: verify that any PSR trigger causes a fall.

    With gyro_hits=2, all PSR checks auto-fail. So if a unit is standing
    and takes damage that would trigger a PSR, it must fall.

    Returns dict with counts for diagnostics.
    """
    result = {
        "standing_with_damage": 0,
        "fell_after_damage": 0,
        "errors": [],
    }

    for i in range(1, len(trace_steps)):
        prev_obs = trace_steps[i - 1].raw_obs
        curr_obs = trace_steps[i].raw_obs

        if curr_obs.get("terminated") or curr_obs.get("truncated"):
            continue

        prev_unit = extract_unit_state(prev_obs, owner_id)
        curr_unit = extract_unit_state(curr_obs, owner_id)
        prev_crit = extract_crit_state(prev_obs, owner_id)
        curr_crit = extract_crit_state(curr_obs, owner_id)

        if prev_unit is None or curr_unit is None:
            continue
        if prev_unit.get("destroyed") or curr_unit.get("destroyed"):
            continue

        prev_prone = prev_unit.get("prone", False)
        curr_prone = curr_unit.get("prone", False)
        gyro_hits = (curr_crit or {}).get("gyro_hits", 0)

        if gyro_hits < 2:
            continue  # Only relevant when gyro is destroyed

        if prev_prone:
            continue  # Already prone, PSR skipped

        # Unit was standing with destroyed gyro — check for actual PSR triggers
        # (events that would cause a PSR check, not just the pre-existing gyro state)
        armor_deltas = compute_armor_deltas(prev_unit, curr_unit)
        total_dmg = _compute_total_damage(armor_deltas)

        triggers = _classify_fall_trigger(
            prev_unit, curr_unit, prev_crit, curr_crit, armor_deltas,
        )
        # Only count triggers that cause a NEW PSR check and are reliably
        # detectable from observation deltas. Exclude:
        # - gyro_destroyed: pre-existing injected state
        # - leg_destroyed: auto-fall (not a PSR check)
        # - damage_20plus: observation deltas span multiple sub-phases,
        #   so total delta may exceed 20 even if no single firing phase did
        psr_triggers = [t for t in triggers
                        if t not in ("leg_destroyed", "gyro_destroyed",
                                     "damage_20plus")]

        if psr_triggers:
            result["standing_with_damage"] += 1
            if curr_prone:
                result["fell_after_damage"] += 1
            else:
                result["errors"].append(
                    f"step {trace_steps[i].step_idx}: gyro_hits=2, standing, "
                    f"PSR triggers={psr_triggers}, dmg={total_dmg}, "
                    f"but unit did NOT fall"
                )

    return result


def _classify_fall_trigger_with_roll_log(
    prev_unit: dict, curr_unit: dict,
    prev_crit: dict | None, curr_crit: dict | None,
    armor_deltas: list[dict],
    curr_obs: dict,
    owner_id: int,
) -> list[str]:
    """Classify fall triggers using roll_log for precise firing-phase damage.

    Same as _classify_fall_trigger() but replaces the ambiguous total-delta
    'damage_20plus' with 'firing_damage_20plus' when roll_log data is
    available, enabling precise single-phase damage attribution.
    """
    triggers = []

    # 1. Leg destroyed
    if _leg_destroyed_this_step(armor_deltas):
        triggers.append("leg_destroyed")

    if prev_crit is None or curr_crit is None:
        return triggers

    # 2. Gyro just destroyed (auto-fall)
    prev_gyro = prev_crit.get("gyro_hits", 0)
    curr_gyro = curr_crit.get("gyro_hits", 0)
    if prev_gyro < 2 and curr_gyro >= 2:
        triggers.append("gyro_destroyed")

    # 3. New gyro hit (PSR with +3)
    if curr_gyro > prev_gyro and curr_gyro < 2:
        triggers.append("new_gyro_hit")

    # 4. Firing-phase damage >= 20 (from roll_log)
    # Only use roll_log when:
    # - armor deltas confirm damage was taken this step
    # - roll_log damage <= observed delta (roll_log is from THIS round)
    # In dual-bot mode, roll_log clearing can cause stale data misattribution.
    total_dmg = _compute_total_damage(armor_deltas)
    unit = extract_unit_state(curr_obs, owner_id)
    target_entity_id = unit["id"] if unit else None
    firing_dmg = None
    if target_entity_id is not None and total_dmg > 0:
        firing_dmg = compute_firing_damage_from_roll_log(curr_obs, target_entity_id)
        if (firing_dmg is not None and firing_dmg >= 20
                and firing_dmg <= total_dmg):
            triggers.append("firing_damage_20plus")

    # Fall back to total-delta check when no usable roll_log
    if firing_dmg is None or firing_dmg > total_dmg:
        if total_dmg >= 20:
            triggers.append("damage_20plus")

    # 5. New hip hit
    for leg_name in ("right_leg", "left_leg"):
        prev_leg = prev_crit.get(leg_name, {})
        curr_leg = curr_crit.get(leg_name, {})
        if curr_leg.get("hip_hits", 0) > prev_leg.get("hip_hits", 0):
            triggers.append(f"hip_hit_{leg_name}")

    # 6. New leg actuator hit
    for leg_name in ("right_leg", "left_leg"):
        prev_leg = prev_crit.get(leg_name, {})
        curr_leg = curr_crit.get(leg_name, {})
        for f in ("upper_leg_hits", "lower_leg_hits", "foot_hits"):
            if curr_leg.get(f, 0) > prev_leg.get(f, 0):
                triggers.append(f"leg_actuator_{leg_name}_{f}")

    return triggers


def validate_gyro_destroyed_auto_fall_with_roll_log(
    trace_steps: list, owner_id: int,
) -> dict:
    """Like validate_gyro_destroyed_auto_fall but uses roll_log for damage triggers.

    With gyro_hits=2, all PSR checks auto-fail. Roll_log enables precise
    firing-phase damage attribution, so 'firing_damage_20plus' can be
    included as a valid PSR trigger (unlike the original which excludes
    'damage_20plus' due to cross-phase ambiguity).

    Allows multi-step lag: in dual-bot mode, both bots receive observations
    per round, so a trigger detected in step N may not produce a visible
    fall until step N+2 (next round's observations). We check up to 2
    subsequent observations for the fall.
    """
    result = {
        "standing_with_trigger": 0,
        "fell_after_trigger": 0,
        "errors": [],
    }
    pending_step = -1
    pending_triggers = []
    pending_countdown = 0  # observations remaining to check

    for i in range(1, len(trace_steps)):
        prev_obs = trace_steps[i - 1].raw_obs
        curr_obs = trace_steps[i].raw_obs

        if curr_obs.get("terminated") or curr_obs.get("truncated"):
            if pending_countdown > 0:
                result["errors"].append(
                    f"step {pending_step}: gyro_hits=2, standing, "
                    f"PSR triggers={pending_triggers}, "
                    f"but unit did NOT fall (end of trace)"
                )
                pending_countdown = 0
            continue

        curr_unit = extract_unit_state(curr_obs, owner_id)
        if curr_unit is None:
            continue

        curr_prone = curr_unit.get("prone", False)
        is_destroyed = curr_unit.get("destroyed", False)

        # Resolve pending check
        if pending_countdown > 0:
            if curr_prone or is_destroyed:
                result["fell_after_trigger"] += 1
                pending_countdown = 0
            else:
                pending_countdown -= 1
                if pending_countdown == 0:
                    result["errors"].append(
                        f"step {pending_step}: gyro_hits=2, standing, "
                        f"PSR triggers={pending_triggers}, "
                        f"but unit did NOT fall "
                        f"(checked through step {trace_steps[i].step_idx})"
                    )

        prev_unit = extract_unit_state(prev_obs, owner_id)
        prev_crit = extract_crit_state(prev_obs, owner_id)
        curr_crit = extract_crit_state(curr_obs, owner_id)

        if prev_unit is None:
            continue
        if prev_unit.get("destroyed") or is_destroyed:
            continue

        prev_prone = prev_unit.get("prone", False)
        gyro_hits = (curr_crit or {}).get("gyro_hits", 0)

        if gyro_hits < 2 or prev_prone:
            continue

        armor_deltas = compute_armor_deltas(prev_unit, curr_unit)
        triggers = _classify_fall_trigger_with_roll_log(
            prev_unit, curr_unit, prev_crit, curr_crit,
            armor_deltas, curr_obs, owner_id,
        )

        # Only count firing_damage_20plus (the new roll_log capability).
        # Crit-based triggers (hip_hit, leg_actuator, etc.) have
        # observation-timing ambiguity in dual-bot mode and are excluded
        # (same issue as the original validate_gyro_destroyed_auto_fall).
        psr_triggers = [t for t in triggers if t == "firing_damage_20plus"]

        if psr_triggers:
            result["standing_with_trigger"] += 1
            if curr_prone:
                result["fell_after_trigger"] += 1
            else:
                # Allow 2-step lag (dual-bot: 2 observations per round)
                pending_countdown = 2
                pending_step = trace_steps[i].step_idx
                pending_triggers = psr_triggers

    if pending_countdown > 0:
        result["errors"].append(
            f"step {pending_step}: gyro_hits=2, standing, "
            f"PSR triggers={pending_triggers}, "
            f"but unit did NOT fall (end of trace)"
        )

    return result


def validate_psr_fall_trace_with_roll_log(
    trace_steps: list, rl_owner_id: int,
) -> PSRFallValidationResult:
    """Like validate_psr_fall_trace but uses roll_log for fall trigger classification."""
    result = PSRFallValidationResult()

    for owner_id in (rl_owner_id, 1 - rl_owner_id):
        gyro_errors = validate_gyro_destroyed_implies_prone(
            trace_steps, owner_id,
        )
        result.gyro_destroyed_not_prone.extend(gyro_errors)

        for i in range(1, len(trace_steps)):
            prev_obs = trace_steps[i - 1].raw_obs
            curr_obs = trace_steps[i].raw_obs

            if curr_obs.get("terminated") or curr_obs.get("truncated"):
                continue

            prev_unit = extract_unit_state(prev_obs, owner_id)
            curr_unit = extract_unit_state(curr_obs, owner_id)
            if prev_unit is None or curr_unit is None:
                continue
            if curr_unit.get("destroyed", False):
                continue

            prev_prone = prev_unit.get("prone", False)
            curr_prone = curr_unit.get("prone", False)

            if not prev_prone and curr_prone:
                result.fall_events += 1

                prev_crit = extract_crit_state(prev_obs, owner_id)
                curr_crit = extract_crit_state(curr_obs, owner_id)
                armor_deltas = compute_armor_deltas(prev_unit, curr_unit)

                triggers = _classify_fall_trigger_with_roll_log(
                    prev_unit, curr_unit, prev_crit, curr_crit,
                    armor_deltas, curr_obs, owner_id,
                )

                if not triggers:
                    result.unexplained_falls.append(
                        f"step {trace_steps[i].step_idx} owner={owner_id}: "
                        f"fell prone with no identifiable trigger "
                        f"(dmg={_compute_total_damage(armor_deltas)}, "
                        f"gyro={curr_crit.get('gyro_hits', '?') if curr_crit else '?'})"
                    )
                else:
                    result.notes.append(
                        f"step {trace_steps[i].step_idx} owner={owner_id}: "
                        f"fall triggered by {triggers}"
                    )

            if prev_prone and not curr_prone:
                result.stand_events += 1

                prev_mp_walk = prev_unit.get("mp_walk", 0)
                if prev_mp_walk < 2:
                    if prev_mp_walk < 1:
                        result.stand_mp_errors.append(
                            f"step {trace_steps[i].step_idx} owner={owner_id}: "
                            f"stood up with mp_walk={prev_mp_walk} (need >= 2)"
                        )

    return result


def validate_hip_mp_reduction(
    trace_steps: list, owner_id: int,
    expected_walk_mp: int = 3,
) -> list[str]:
    """Verify that hip damage reduces walk MP as expected.

    For TBT-5S with one hip hit: ceil(5/2) = 3.
    Checks the first non-terminal observation after injection.
    """
    errors = []

    for step in trace_steps:
        obs = step.raw_obs
        if obs.get("terminated") or obs.get("truncated"):
            continue

        unit = extract_unit_state(obs, owner_id)
        if unit is None:
            continue

        mp_walk = unit.get("mp_walk")
        if mp_walk is None:
            continue

        # Check hip hit is present in crit state
        crit = extract_crit_state(obs, owner_id)
        if crit is None:
            continue

        rl = crit.get("right_leg", {})
        ll = crit.get("left_leg", {})
        has_hip = (rl.get("hip_hits", 0) > 0) or (ll.get("hip_hits", 0) > 0)

        if not has_hip:
            errors.append(
                f"step {step.step_idx}: hip injection not reflected "
                f"in crit_state (rl_hip={rl.get('hip_hits', 0)}, "
                f"ll_hip={ll.get('hip_hits', 0)})"
            )
            break

        # Verify MP reduction (heat may further reduce MP)
        heat = unit.get("heat", 0)
        heat_penalty = heat // 5
        effective_expected = max(0, expected_walk_mp - heat_penalty)

        if mp_walk != effective_expected:
            errors.append(
                f"step {step.step_idx}: mp_walk={mp_walk} but expected "
                f"{effective_expected} (base=5, hip halved to {expected_walk_mp}, "
                f"heat={heat}, heat_penalty={heat_penalty})"
            )

        break  # Only check first observation

    return errors


def validate_psr_fall_trace(
    trace_steps: list, rl_owner_id: int,
) -> PSRFallValidationResult:
    """Validate PSR/fall consistency across all consecutive step pairs.

    Checks both units for:
    - Every fall has a valid trigger
    - Gyro destroyed implies prone
    - Stand-up requires sufficient MP
    """
    result = PSRFallValidationResult()

    for owner_id in (rl_owner_id, 1 - rl_owner_id):
        # Gyro destroyed invariant
        gyro_errors = validate_gyro_destroyed_implies_prone(
            trace_steps, owner_id,
        )
        result.gyro_destroyed_not_prone.extend(gyro_errors)

        # Step-by-step checks
        for i in range(1, len(trace_steps)):
            prev_obs = trace_steps[i - 1].raw_obs
            curr_obs = trace_steps[i].raw_obs

            if curr_obs.get("terminated") or curr_obs.get("truncated"):
                continue

            prev_unit = extract_unit_state(prev_obs, owner_id)
            curr_unit = extract_unit_state(curr_obs, owner_id)
            if prev_unit is None or curr_unit is None:
                continue
            if curr_unit.get("destroyed", False):
                continue

            prev_prone = prev_unit.get("prone", False)
            curr_prone = curr_unit.get("prone", False)

            # Fall detection (not-prone -> prone)
            if not prev_prone and curr_prone:
                result.fall_events += 1

                prev_crit = extract_crit_state(prev_obs, owner_id)
                curr_crit = extract_crit_state(curr_obs, owner_id)
                armor_deltas = compute_armor_deltas(prev_unit, curr_unit)

                triggers = _classify_fall_trigger(
                    prev_unit, curr_unit, prev_crit, curr_crit, armor_deltas,
                )

                if not triggers:
                    result.unexplained_falls.append(
                        f"step {trace_steps[i].step_idx} owner={owner_id}: "
                        f"fell prone with no identifiable trigger "
                        f"(dmg={_compute_total_damage(armor_deltas)}, "
                        f"gyro={curr_crit.get('gyro_hits', '?') if curr_crit else '?'})"
                    )
                else:
                    result.notes.append(
                        f"step {trace_steps[i].step_idx} owner={owner_id}: "
                        f"fall triggered by {triggers}"
                    )

            # Stand-up detection (prone -> not-prone)
            if prev_prone and not curr_prone:
                result.stand_events += 1

                # Check MP was sufficient to stand up
                prev_mp_walk = prev_unit.get("mp_walk", 0)
                if prev_mp_walk < 2:
                    # Edge case: walk_mp=1 allows stand with cost 1
                    if prev_mp_walk < 1:
                        result.stand_mp_errors.append(
                            f"step {trace_steps[i].step_idx} owner={owner_id}: "
                            f"stood up with mp_walk={prev_mp_walk} (need >= 2)"
                        )

    return result


def validate_no_elevation_psr(
    trace_steps: list, rl_owner_id: int,
    board,
    rl_template: str = "Trebuchet TBT-5S",
    opponent_template: str = "Trebuchet TBT-5S",
) -> dict:
    """Verify that elevation changes do NOT produce PSR (no cliff terrain).

    On boards without cliff terrain (e.g., Desert Mountain 2), moves through
    hexes with 2+ level elevation differences should have success_probability
    = 1.0.  Water PSR is still expected where applicable.

    Returns dict with counts and any errors.
    """
    from megamek_gym.sim.movement import enumerate_moves
    from tests.sim_validation.test_legal_moves import _match_template
    from tests.sim_validation.reconstruct import reconstruct_unit

    result = {
        "steps_checked": 0,
        "moves_with_elev2": 0,
        "errors": [],
    }

    for step in trace_steps:
        obs = step.raw_obs
        if obs.get("terminated") or obs.get("truncated"):
            continue
        if not obs.get("legal_moves"):
            continue

        active_id = obs.get("active_entity_id", -1)
        java_unit = None
        owner = -1
        for u in obs.get("units", []):
            if u.get("id") == active_id:
                owner = u.get("owner", -1)
                java_unit = u
                break

        if java_unit is None or owner < 0:
            continue

        # Skip partial-move steps
        if java_unit.get("mp_used", 0) > 0:
            continue

        template_name = _match_template(
            java_unit, rl_template, opponent_template
        )
        sim_unit = reconstruct_unit(java_unit, template_name)

        # Build enemy for stacking
        sim_enemy = None
        for u in obs.get("units", []):
            if u.get("owner") != owner:
                enemy_tmpl = _match_template(
                    u, rl_template, opponent_template
                )
                sim_enemy = reconstruct_unit(u, enemy_tmpl)
                break

        sim_moves = enumerate_moves(sim_unit, board, enemy=sim_enemy)
        result["steps_checked"] += 1

        for m in sim_moves:
            path = m.get("path", ())
            if not path:
                continue

            # Check if any step in the path has elev diff >= 2
            prev_x, prev_y = sim_unit.x, sim_unit.y
            has_elev2 = False
            has_water = False
            for hx, hy in path:
                elev_from = board.elevation(prev_x, prev_y)
                elev_to = board.elevation(hx, hy)
                if abs(elev_from - elev_to) >= 2:
                    has_elev2 = True
                if board._depth[hx][hy] > 0:
                    has_water = True
                prev_x, prev_y = hx, hy

            if has_elev2:
                result["moves_with_elev2"] += 1
                sp = m.get("success_probability", 1.0)
                # Water PSR is still valid, so only flag if there's no water
                if sp < 1.0 and not has_water:
                    result["errors"].append(
                        f"step {step.step_idx}: move to "
                        f"({m['dest_x']},{m['dest_y']})f{m['facing']} "
                        f"has psr={sp:.3f} from elevation (no cliff terrain)"
                    )

    return result
