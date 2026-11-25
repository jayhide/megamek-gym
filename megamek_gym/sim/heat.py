"""Heat tracking, dissipation, and overheat effects."""

from __future__ import annotations

import random
from typing import TYPE_CHECKING

from megamek_gym.sim.firing import _ammo_explosion_damage, _apply_critical_choice, d6

if TYPE_CHECKING:
    from megamek_gym.sim.unit import Unit


def apply_heat(unit: Unit, heat_generated: int) -> None:
    """Add heat from weapons fire and movement."""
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

    # Standing up: +1 per attempt, on top of the movement heat (Java trace
    # 2026-11-25: a prone Trebuchet at heat 19 that stands in place ends the
    # round at 3 = 19 + 1 walk + 1 stand-up - 18).
    heat_generated += unit.standup_attempts

    # Engine damage: +5 heat per damaged engine slot (fusion only)
    heat_generated += 5 * unit.engine_hits

    unit.heat += heat_generated


def compute_water_heat_bonus(unit: Unit, water_depth: int) -> int:
    """Compute extra heat dissipation from standing in water.

    Matches Java Mek.sinksUnderwater() + getHeatCapacityWithWater():
    - Depth 2+ or prone in depth 1+: all sinks underwater, bonus = min(6, capacity)
    - Standing in depth 1: only leg-mounted sinks, bonus = min(6, leg capacity)
      (a double sink in a leg counts 2)
    - Otherwise: 0
    """
    if water_depth <= 0:
        return 0
    if water_depth >= 2 or unit.prone:
        return min(6, unit.heat_capacity)
    # Standing in depth 1: only leg-mounted heat sinks count
    # (working ones: a sink lost to a crit or with its leg no longer counts,
    # Java Mek.sinksUnderwater)
    from megamek_gym.sim.unit import Location
    leg_sinks = sum(unit.heat_sink_slots_remaining.get(loc, 0)
                    for loc in (Location.RL, Location.LL)) // unit.template.dhs_slots
    return min(6, leg_sinks * unit.template.heat_sink_capacity)


def dissipate_heat(unit: Unit, water_heat_bonus: int = 0) -> None:
    """Remove heat via heat sinks (end of turn).

    Capacity, not sink count: a double heat sink sinks 2 (Java
    ``HeatResolver``: ``toSink = entity.getHeatCapacityWithWater()``).
    """
    sinks = unit.heat_capacity + water_heat_bonus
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
                # The most destructive bin explodes (Java HeatResolver /
                # explodeAmmoFromHeat), with the consequences of a crit on it:
                # a unit without CASE is out of the game (the pilot ejects), a
                # unit with CASE (the Preta) loses the location and plays on
                # (Java traces 2026-11-25).
                bins = [i for i, n in enumerate(unit.ammo_remaining) if n > 0]
                worst = max(bins, key=lambda i: (
                    unit.ammo_remaining[i] * _ammo_explosion_damage(unit, i)))
                _apply_critical_choice(
                    unit, unit.template.ammo[worst].location, "ammo", worst)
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
