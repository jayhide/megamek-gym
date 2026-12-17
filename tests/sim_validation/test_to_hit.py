"""Tier 1: To-hit number validation.

Hex distances of the legal-move list against Java's. The to-hit modifier
tables that lived here are a rules table now (tests/test_to_hit_rules_table.py)
and are checked against Java's own to-hit descriptions in
tests/test_to_hit_java.py (T-073).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from megamek_gym.reward import hex_distance


@dataclass
class ToHitValidationResult:
    """Results of to-hit validation."""
    distance_checks: int = 0
    distance_mismatches: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.distance_mismatches


def validate_distances(java_obs: dict, rl_owner_id: int) -> ToHitValidationResult:
    """Cross-validate hex distances from Java legal_moves."""
    result = ToHitValidationResult()

    units = java_obs.get("units", [])
    enemy_unit = None
    for u in units:
        if u.get("owner") != rl_owner_id:
            enemy_unit = u
            break

    if enemy_unit is None:
        return result

    ex = enemy_unit.get("x", -1)
    ey = enemy_unit.get("y", -1)
    if ex < 0 or ey < 0:
        return result

    for move in java_obs.get("legal_moves", []):
        java_dist = move.get("java_dist_to_enemy")
        if java_dist is None or java_dist < 0:
            continue

        dx = move["dest_x"]
        dy = move["dest_y"]
        sim_dist = hex_distance(dx, dy, ex, ey)
        result.distance_checks += 1

        if sim_dist != java_dist:
            idx = move.get("index", "?")
            result.distance_mismatches.append(
                f"move[{idx}] ({dx},{dy})→({ex},{ey}): sim={sim_dist} java={java_dist}"
            )

    return result
