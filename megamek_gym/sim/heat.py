"""Heat tracking, dissipation, and overheat effects."""

from __future__ import annotations

import random
from typing import TYPE_CHECKING

from megamek_gym.sim.firing import d6

if TYPE_CHECKING:
    from megamek_gym.sim.unit import Unit


def apply_heat(unit: Unit, heat_generated: int) -> None:
    """Add heat from weapons fire, movement, stand-up attempts and engine damage."""
    # Movement heat: walking = +1, running = +2, sprinting = +3 (TW p.153 / TacOps)
    # Jump heat: max(3, distance_jumped) — Java Engine.getJumpHeat(movedMP)
    if unit.movement_type == "jump":
        heat_generated += max(3, unit.mp_used)
    elif unit.movement_type == "sprint":
        heat_generated += 3
    elif unit.movement_type == "run":
        heat_generated += 2
    elif unit.movement_type == "walk":
        heat_generated += 1

    # Standing up: +1 heat per attempt, passed or failed (Java
    # MovePathHandler: checkGetUp -> heatBuildup += 1).
    heat_generated += unit.stand_attempts

    # Engine damage: +5 heat per damaged engine slot (fusion only), but only
    # while the engine is running: Mek.getEngineCritHeat() returns 0 for a
    # shut-down mech.  unit.shutdown here is the state the unit entered the
    # round in (shutdown / startup are resolved after heat is applied).
    if not unit.shutdown:
        heat_generated += 5 * unit.engine_hits

    unit.heat += heat_generated


def compute_water_heat_bonus(unit: Unit, water_depth: int) -> int:
    """Compute extra heat dissipation from standing in water.

    Matches Java Mek.sinksUnderwater() + getHeatCapacity():
    - Depth 2+ or prone in depth 1+: all sinks underwater, bonus = min(6, sinks)
    - Standing in depth 1: only leg-mounted sinks, bonus = min(6, leg_sinks)
    - Otherwise: 0
    """
    if water_depth <= 0:
        return 0
    if water_depth >= 2 or unit.prone:
        return min(6, unit.effective_heat_sinks)
    # Standing in depth 1: only leg-mounted heat sinks count
    return min(6, unit.template.leg_heat_sinks)


def dissipate_heat(unit: Unit, water_heat_bonus: int = 0) -> None:
    """Remove heat via heat sinks (end of turn)."""
    sinks = unit.effective_heat_sinks + water_heat_bonus
    unit.heat = max(0, unit.heat - sinks)


def attempt_startup(unit: Unit, rng: random.Random | None = None) -> dict | None:
    """Attempt to restart a shut-down unit.

    Matches Java HeatResolver.resolveHeat() lines 568-645.
    Called after heat dissipation, before the shutdown check.

    Returns an event dict on attempt (success or failure), or None if
    the unit is not shut down or heat is too high to attempt.
    """
    if not unit.shutdown:
        return None

    # Heat >= 30: automatic shutdown threshold, cannot attempt startup
    if unit.heat >= 30:
        return None

    name = f"{unit.template.chassis} {unit.template.model}"

    # Heat < 14: automatic restart (no roll needed)
    if unit.heat < 14:
        unit.shutdown = False
        return {"entity_id": unit.entity_id, "name": name,
                "type": "startup", "auto": True, "heat": unit.heat}

    # Roll for startup: TN = 4 + floor((heat - 14) / 4) * 2
    r = rng or random
    tn = 4 + (((unit.heat - 14) // 4) * 2)
    roll = d6(2, r)
    if roll >= tn:
        unit.shutdown = False
        return {"entity_id": unit.entity_id, "name": name,
                "type": "startup", "roll": roll, "tn": tn, "heat": unit.heat}
    return {"entity_id": unit.entity_id, "name": name,
            "type": "startup_failed", "roll": roll, "tn": tn, "heat": unit.heat}


def check_overheat(unit: Unit, rng: random.Random | None = None) -> dict:
    """Check for overheat effects: shutdown and ammo explosion.

    Returns a dict describing what happened.
    """
    r = rng or random
    effects: dict = {"shutdown": False, "ammo_explosion": False}

    if unit.heat < 14:
        return effects

    # Ammo explosion check (heat >= 19)
    # BattleTech TW p.153: roll 2d6, low rolls trigger explosion.
    # Java's HeatResolver uses roll < tn convention.
    if unit.heat >= 19:
        # Find ammo bins with remaining ammo
        has_ammo = any(a > 0 for a in unit.ammo_remaining)
        if has_ammo:
            if unit.heat >= 28:
                tn = 8   # avoid on 8+, explode on 7- → P = 58.3%
            elif unit.heat >= 23:
                tn = 6   # avoid on 6+, explode on 5- → P = 27.8%
            else:  # 19-22
                tn = 4   # avoid on 4+, explode on 3- → P = 8.3%
            roll = d6(2, r)
            if roll < tn:
                effects["ammo_explosion"] = True
                # Explode all remaining ammo
                for i in range(len(unit.ammo_remaining)):
                    unit.ammo_remaining[i] = 0
                unit.destroyed = True
                return effects

    # Shutdown check (heat >= 14)
    # TNs match Java's HeatResolver: tn = 4 + (((heat - 14) / 4) * 2)
    # Roll >= tn avoids shutdown, so roll < tn triggers it.
    if unit.heat >= 14:
        if unit.heat >= 30:
            tn = 12  # Nearly automatic shutdown
        elif unit.heat >= 26:
            tn = 10
        elif unit.heat >= 22:
            tn = 8
        elif unit.heat >= 18:
            tn = 6
        elif unit.heat >= 14:
            tn = 4  # Very unlikely shutdown
        else:
            return effects

        roll = d6(2, r)
        if roll < tn:
            unit.shutdown = True
            effects["shutdown"] = True

    return effects
