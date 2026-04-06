"""Validate roll log data from Java weapon attack resolution.

Cross-validates that:
1. roll_log is present in observations (after the first round)
2. Weapon attack outcomes are consistent with to-hit TNs
   (roll >= TN ↔ hit, roll < TN ↔ miss)
3. Weapon attacks reference valid entity IDs
"""

from __future__ import annotations

from dataclasses import dataclass, field

from tests.sim_validation.reconstruct import extract_roll_log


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
    entity_ids = {u["id"] for u in raw_obs.get("units", [])}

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
        obs = step.raw_obs
        if obs.get("terminated") or obs.get("truncated"):
            continue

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
