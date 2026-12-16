"""Heat tracking, dissipation, and overheat effects."""

from __future__ import annotations

import random
from typing import TYPE_CHECKING

from megamek_gym.sim.firing import _ammo_explosion_damage, _apply_critical_choice, d6

if TYPE_CHECKING:
    from megamek_gym.sim.unit import Unit


def movement_heat(unit: Unit) -> int:
    """This round's movement and stand-up heat: what Java holds in
    ``Entity.heatBuildup`` from the end of the movement phase
    (``HeatResolver.addMovementHeat``, HeatResolver.java:76-112, called at
    TWPhaseEndManager.java:157; stand-up ``heatBuildup += standingHeat()``,
    MovePathHandler.java:3133, 1 under Total Warfare, TWRulesHeat.java:52)
    until the heat phase. Princess's fire control reads it
    (``firing.heat_tolerance``)."""
    # Movement heat: walking = +1, running = +2, sprinting = +3 (TW p.153 / TacOps)
    # Jump heat: max(3, hexes jumped) — Java Engine.getJumpHeat(movedMP) of
    # Entity.delta_distance (TWGameManager.java:8373), not of the MP used: a
    # jump from prone spends the get-up step's MP too and builds the heat of
    # the hexes jumped (plus the stand-up attempt's, below).
    heat = 0
    if unit.movement_type == "jump":
        heat = max(3, unit.moved_hexes)
    elif unit.movement_type == "sprint":
        heat = 3
    elif unit.movement_type in ("run", "skid"):
        # MOVE_SKID builds the run heat (TWGameManager.java:8368-8371)
        heat = 2
    elif unit.movement_type == "walk":
        heat = 1

    # Standing up: +1 per attempt, on top of the movement heat (Java trace
    # 2026-11-25: a prone Trebuchet at heat 19 that stands in place ends the
    # round at 3 = 19 + 1 walk + 1 stand-up - 18).
    return heat + unit.standup_attempts


def apply_heat(unit: Unit, heat_generated: int) -> None:
    """Add the round's heat from weapons fire, movement and stand-up attempts
    (at the firing phase; the engine's heat is the heat phase's,
    ``engine_crit_heat``)."""
    unit.heat += heat_generated + movement_heat(unit)


def engine_crit_heat(unit: Unit) -> int:
    """Java ``Mek.getEngineCritHeat()`` (Mek.java:1453-1465): +5 per hit engine
    slot (fusion only) while the engine runs, 0 for a shut-down mek. Added in
    the heat phase (``HeatResolver.resolveHeat``, HeatResolver.java:338), so an
    engine hit taken in the physical phase heats the unit in the same round;
    ``unit.shutdown`` there is still the state the unit entered the round in
    (the startup / shutdown rolls come after it)."""
    if unit.shutdown:
        return 0
    return 5 * unit.engine_hits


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
    # (working ones: a sink lost to a crit or with a leg destroyed by damage
    # no longer counts; one in a blown-off leg does, Java Mek.sinksUnderwater
    # skips only destroyed / breached sinks, Mek.java:1650-1652)
    from megamek_gym.sim.unit import Location
    legs = (Location.RL, Location.LL)
    leg_sinks = (sum(unit.heat_sink_slots_remaining.get(loc, 0) for loc in legs)
                 // unit.template.dhs_slots
                 + sum(unit.blown_off_sinks.get(loc, 0) for loc in legs))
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

    # A knocked-out pilot fails the roll it would need, without dice
    # (HeatResolver.java:604-608).
    if not unit.crew_active:
        return {"entity_id": unit.entity_id, "name": name,
                "type": "startup_failed", "auto": True, "heat": unit.heat}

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


def check_overheat(unit: Unit, rng: random.Random | None = None,
                   may_shut_down: bool = True, shutdown_psr=None,
                   board=None) -> dict:
    """Check for overheat effects: shutdown and ammo explosion.

    *may_shut_down*: Java's shutdown branch runs only for a mek that was not
    shut down when its heat was resolved (``else if (heat >= 14 &&
    !isShutDown())``, HeatResolver.java:590 / 675): one that failed its startup
    roll, or stays down at 30+, rolls nothing here. *shutdown_psr* (a callable
    on the unit) resolves the "reactor shutdown" piloting roll (+3) Java adds
    and resolves when a standing mek shuts down from the heat, before it is
    marked shut down (:680-688, :749-756); a pilot knocked out shuts down
    without a roll and without that piloting roll (:691-699). *board* is the
    landing board of an ejection after an ammo explosion.

    Returns a dict describing what happened.
    """
    r = rng or random
    effects: dict = {"shutdown": False, "ammo_explosion": False}

    if unit.heat < 14:
        return effects

    # Shutdown first, then the ammo roll (Java HeatResolver.java:658 and :797),
    # and both happen in the same phase: a unit that survives its ammo
    # explosion (CASE) still shut down or not on the roll before it.
    # TNs: 4 + ((heat - 14) // 4) * 2; roll >= tn avoids. At 30+ the shutdown
    # is automatic, no roll (Java trace 2026-11-25: heat 33, shutdown_tn -1).
    if not may_shut_down or unit.shutdown:
        pass
    elif unit.heat >= 30:
        if shutdown_psr is not None and not unit.prone:
            effects["shutdown_falls"] = shutdown_psr(unit)
        unit.shutdown = True
        effects["shutdown"] = True
    elif not unit.crew_active:
        unit.shutdown = True
        effects["shutdown"] = True
    else:
        tn = 4 + ((unit.heat - 14) // 4) * 2
        roll = d6(2, r)
        if roll < tn:
            if shutdown_psr is not None and not unit.prone:
                effects["shutdown_falls"] = shutdown_psr(unit)
            unit.shutdown = True
            effects["shutdown"] = True

    # Ammo explosion check (heat >= 19): roll 2d6, explode on a roll below
    # the TN (19 -> 4, 23 -> 6, 28 -> 8). Java rolls whatever the mek carries
    # (HeatResolver.java:814-854: the roll comes before explodeAmmoFromHeat
    # looks for a bin); with no bin that can explode a failed roll does
    # nothing (TWGameManager.java:24289-24341).
    if unit.heat >= 19:
        if unit.heat >= 28:
            tn = 8
        elif unit.heat >= 23:
            tn = 6
        else:
            tn = 4
        roll = d6(2, r)
        effects["ammo_roll"] = (tn, roll)
        # Bins that can still explode: shots left and the slot not already hit
        # (TWGameManager.java:24296-24333: getHittableShotsLeft() > 0, !isHit()).
        bins = [i for i, n in enumerate(unit.ammo_remaining)
                if n > 0 and not unit.ammo_slot_hit[i]]
        if roll < tn and bins:
            effects["ammo_explosion"] = True
            # The bin with the most damaging single shot explodes, ties to
            # the most total damage (TWGameManager.java:24320-24333, TW
            # p.160), with the consequences of a crit on it: a unit without
            # CASE is out of the game (the pilot ejects), a unit with CASE
            # (the Preta) loses the location and plays on (Java traces
            # 2026-11-25).
            worst = max(bins, key=lambda i: (
                _ammo_explosion_damage(unit, i),
                unit.ammo_remaining[i] * _ammo_explosion_damage(unit, i)))
            _apply_critical_choice(
                unit, unit.template.ammo[worst].location, "ammo", worst, r, board)

    return effects
