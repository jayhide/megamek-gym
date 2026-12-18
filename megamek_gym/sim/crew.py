"""Pilot damage, consciousness and pilot death: Java's crew rules for a one-pilot mek.

Every function here consumes the game's dice in Java's order; the callers sit
where Java calls ``TWGameManager.damageCrew`` (megamek ``0041b16ef6c``):

- a head hit: one hit per damaged head location (``TWDamageManager.damageMek``,
  ``mods.isHeadHit`` TWDamageManager.java:723-725, applied after the hit's
  critical rolls at :1154-1163; a head destroyed by the hit dooms the crew
  first, :1052-1088, so no roll);
- a fall: the roll to avoid pilot damage after the fall damage
  (``checkPilotAvoidFallDamage`` / ``resolvePilotDamageFromFall``,
  TWGameManager.java:24697-24700, 24762-24858);
- an ammo explosion: two hits before the explosion damage (``explodeEquipment``,
  TWGameManager.java:24240-24268), then, for a unit that auto-ejects, the
  ejection roll (``ejectEntity`` :28752-28838, ``getEjectModifiers`` :29249-29375);
- heat with a life-support hit: 1 hit at heat 15-24, 2 at 25+
  (``HeatResolver.java:864-926``);
- suffocation: under water with a life-support hit, 1 hit in the end phase
  (``checkForSuffocation`` TWGameManager.java:17465-17483).

Consciousness: ``resolveCrewDamage`` (TWGameManager.java:18438-18516) rolls 2d6
once per new hit, target ``Compute.getConsciousnessNumber`` (Compute.java:5478:
3 / 5 / 7 / 10 / 11 for the 1st..5th hit), stopping at the first failure; no
roll for a crew already unconscious or a unit no longer targetable (destroyed).
Six hits kill (``Crew.DEATH``, ``damageCrew`` :18339-18361: the unit is
destroyed, "pilot death"). The wake-up roll (``resolveCrewWakeUp``
:18523-18563) is made in the end phase by every unconscious pilot not knocked
out this round, against the target of its current hit count.
"""

from __future__ import annotations

import random
from typing import TYPE_CHECKING

from megamek_gym.sim.unit import AUTOMATIC_FAIL, IMPOSSIBLE, Location

if TYPE_CHECKING:
    from megamek_gym.sim.board import Board
    from megamek_gym.sim.unit import Unit

#: Crew.DEATH
DEATH = 6


def consciousness_number(hit: int) -> int:
    """Java ``Compute.getConsciousnessNumber`` (Compute.java:5478-5488)."""
    return {0: 2, 1: 3, 2: 5, 3: 7, 4: 10, 5: 11}.get(hit, IMPOSSIBLE)


def _d6x2(rng) -> int:
    return rng.randint(1, 6) + rng.randint(1, 6)


def damage_crew(unit: "Unit", damage: int, rng=None, source: str = "") -> None:
    """Java ``TWGameManager.damageCrew`` for a single-pilot mek.

    Adds ``damage`` hits (none once the crew is dead, killed with the cockpit /
    head, or ejected). At six hits the pilot dies and the unit is destroyed;
    his hits are then 6 whatever the damage took them to (``Crew.setHits`` ->
    ``setDead``, Crew.java:1138-1146, 1209-1215: 4 hits + a failed ejection's
    3 records a total of 6, TWGameManager.java:19102-19103).
    Otherwise the consciousness rolls of ``resolveCrewDamage``: one per new hit
    while the pilot is conscious and the unit still in the game, stopping at
    the first failure (unconscious, knocked out this round).
    """
    if damage < 0:
        return
    if unit.crew_dead or unit.crew_killed or unit.crew_ejected:
        return
    r = rng or random
    before = unit.pilot_hits
    unit.pilot_hits = min(before + damage, DEATH)
    unit.crew_log.append({"source": source, "hits": damage, "total": unit.pilot_hits})
    if unit.pilot_hits >= DEATH:
        unit.crew_dead = True
        unit.unconscious = False
        unit.destroyed = True
        unit.crew_log[-1]["death"] = True
        return
    # resolveCrewDamage: MekWarrior / not targetable / crew not active / no damage
    if unit.destroyed or unit.unconscious or damage == 0:
        return
    for hit in range(before + 1, unit.pilot_hits + 1):
        target = consciousness_number(hit)
        roll = _d6x2(r)
        unit.crew_log.append({"consciousness": hit, "target": target, "roll": roll})
        if roll >= target:
            unit.ko_this_round = False
        else:
            unit.ko_this_round = True
            unit.unconscious = True
            return


def wake_up_roll(unit: "Unit", rng=None) -> dict | None:
    """Java ``resolveCrewWakeUp`` for one unit (end phase): an unconscious
    pilot not knocked out this round rolls 2d6 against the consciousness
    number of its hit count and wakes on a success."""
    if unit.destroyed or not unit.unconscious or unit.ko_this_round:
        return None
    r = rng or random
    target = consciousness_number(unit.pilot_hits)
    roll = _d6x2(r)
    woke = roll >= target
    if woke:
        unit.unconscious = False
    return {"entity_id": unit.entity_id, "type": "wake_up", "target": target,
            "roll": roll, "woke": woke}


def automatic_base_avoid_target(unit: "Unit") -> int | None:
    """The roll to avoid pilot damage when Java's *base* piloting roll is an
    automatic result (``Entity.getBasePilotingRoll``, Entity.java:7874-7951),
    or None when the base roll is a number.

    Java builds these bases as ``PilotingRollData(id, AUTOMATIC_FAIL, value,
    desc)``; ``TargetRoll.removeAutos`` (TargetRoll.java:298-314) strips the
    automatic failure and leaves the pilot value: a destroyed gyro on a
    standing mek skill + 6, both legs destroyed (in earlier phases:
    ``Unit.destroyed_leg_piloting_modifier``) skill + 10, a mek shut down in an
    earlier phase ``IMPOSSIBLE`` (the hit without a roll). An unconscious pilot
    takes the hit without a roll whatever the fall's roll: upstream
    ``checkPilotAvoidFallDamage`` builds it as ``AUTOMATIC_FAIL`` "Pilot
    unconscious" (TWGameManager.java:25310-25312, merged megamek; before the
    merge the base's ``IMPOSSIBLE``). With such a base ``resolvePilotingRolls``
    falls with the base roll alone, not the triggers' modifiers
    (TWGameManager.java:17712-17739)."""
    if unit.unconscious:
        return AUTOMATIC_FAIL
    skill = unit.template.piloting
    if unit.gyro_hits >= 2 and not unit.prone:
        return skill + 6
    if unit.destroyed_leg_piloting_modifier() >= AUTOMATIC_FAIL:
        return skill + 10
    if unit.shutdown:
        return IMPOSSIBLE
    return None


def fall_avoid_target(unit: "Unit", failed_target: int | None) -> int:
    """The roll to avoid pilot damage after a fall (Java ``checkPilotAvoidFallDamage``,
    TWGameManager.java:24764-24821): the failed piloting roll with its
    automatic results removed (``TargetRoll.removeAutos``). Computed from the
    unit's state before the fall.

    For the falls of the end-of-phase piloting rolls (``resolvePilotingRolls``)
    the caller assembles Java's roll itself (``PsrMixin._resolve_pending_psrs``:
    base + every pending trigger's value) and passes it as the avoid target.
    This helper serves a fall after one rolled check (``failed_target``, a
    number) or a fall without a roll of its own (``None``: a bridge collapse,
    which uses the base roll): an automatic base first
    (``automatic_base_avoid_target``), else the failed target, else the base.
    A fall without a roll takes Java's ``getBasePilotingRoll()`` (e.g.
    BuildingCollapseHandler.java:302), which reads ``Entity.moved``: during
    the unit's own move the type it had before the move, so a sprint's +2 is
    not in it (``Unit.java_moved``)."""
    auto = automatic_base_avoid_target(unit)
    if auto is not None:
        return auto
    if failed_target is not None and failed_target < AUTOMATIC_FAIL:
        return failed_target
    base = unit.base_piloting_target(unit.java_moved() if failed_target is None else None)
    return base if base < AUTOMATIC_FAIL else unit.template.piloting


def avoid_target_now(unit: "Unit", avoid_target: int) -> int:
    """The roll to avoid a fall's pilot damage as Java makes it, after the
    fall's damage: ``AUTOMATIC_FAIL`` "Pilot unconscious" whenever the pilot is
    unconscious at that moment (``checkPilotAvoidFallDamage``,
    TWGameManager.java:25309-25312), whatever the roll was assembled from --
    a pilot knocked out earlier in the phase, or by the fall's own damage (an
    ammunition explosion, a failed automatic ejection); else *avoid_target*."""
    return AUTOMATIC_FAIL if unit.unconscious else avoid_target


def pilot_avoid_fall_damage(unit: "Unit", avoid_target: int, fall_height: int,
                            rng=None) -> dict:
    """Java ``checkPilotAvoidFallDamage`` + ``resolvePilotDamageFromFall`` for a
    mek: an unconscious pilot takes the hit (``avoid_target_now``); +1 per
    level fallen beyond the first; ``IMPOSSIBLE`` or ``AUTOMATIC_FAIL`` takes
    the hit without a roll (TWGameManager.java:25322); otherwise 2d6, the hit
    on a roll below the target. Every fall of the sim rolls here (movement,
    skids, displacement, basements, water, the phases' piloting rolls)."""
    r = rng or random
    target = avoid_target_now(unit, avoid_target)
    if target < AUTOMATIC_FAIL and fall_height > 1:
        target += fall_height - 1
    if target >= AUTOMATIC_FAIL:
        roll = None
        hit = True
    else:
        roll = _d6x2(r)
        hit = roll < target
    out = {"pilot_avoid_target": target, "pilot_avoid_roll": roll, "pilot_hit": hit}
    if hit:
        damage_crew(unit, 1, r, "fall")
    return out


def ejection_target(unit: "Unit", board: "Board | None") -> int:
    """Java ``getEjectModifiers`` for an automatic ejection on the ground, normal
    gravity, atmosphere and weather (TWGameManager.java:29249-29375): skill,
    +5 prone, +3 pilot unconscious, +1 automatic ejection, + head internal
    structure lost, and the landing hex (the one behind the mek): water -1,
    rough / rubble 0, light woods +2, heavy woods +3, a building + its height,
    otherwise (clear, or off the board) -2."""
    t = unit.template.piloting
    if unit.prone:
        t += 5
    if unit.unconscious:
        t += 3
    t += 1
    head_lost = unit.template.armor[Location.HD][2] - max(0, unit.armor[Location.HD][2])
    if head_lost > 0:
        t += head_lost
    t += _landing_modifier(unit, board)
    return t


def _landing_modifier(unit: "Unit", board: "Board | None") -> int:
    if board is None:
        return -2
    from megamek_gym.sim.board import Terrain
    nx, ny = board.neighbor_table[unit.x][unit.y][(unit.facing + 3) % 6]
    if nx < 0:
        return -2
    if board.water_depth(nx, ny) > 0:
        return -1
    terr = board.terrain(nx, ny)
    if terr in (Terrain.ROUGH, Terrain.RUBBLE):
        return 0
    if terr == Terrain.LIGHT_WOODS:
        return 2
    if terr == Terrain.HEAVY_WOODS:
        return 3
    if board.has_building(nx, ny) and board.building_elev(nx, ny) > 0:
        return board.building_elev(nx, ny)
    return -2


def auto_eject(unit: "Unit", board: "Board | None", rng=None) -> dict:
    """Java ``ejectEntity(entity, autoEject=true)`` for a mek: the piloting roll
    against ``ejection_target``; a miss by 2 or more costs the pilot
    (target - roll) // 2 hits (``damageCrew`` with its consciousness rolls).
    The unit leaves the game either way."""
    r = rng or random
    target = ejection_target(unit, board)
    roll = _d6x2(r)
    out = {"eject_target": target, "eject_roll": roll}
    if roll < target and target - roll > 1:
        damage_crew(unit, (target - roll) // 2, r, "ejection")
    unit.crew_ejected = True
    unit.destroyed = True
    return out


def suffocation_check(unit: "Unit", board: "Board", rng=None) -> bool:
    """Java ``checkForSuffocation`` (end phase): a mek under water (depth 2+, or
    prone in depth 1; never on a bridge deck) with a life-support hit takes
    one pilot hit."""
    if unit.destroyed or unit.life_support_hits <= 0:
        return False
    if board.on_bridge_deck(unit.x, unit.y):
        return False
    depth = board.water_depth(unit.x, unit.y)
    if depth > 1 or (depth == 1 and unit.prone):
        damage_crew(unit, 1, rng, "suffocation")
        return True
    return False


def life_support_heat_damage(unit: "Unit", rng=None) -> int:
    """Java ``HeatResolver`` (HeatResolver.java:864-926), standard heat rules:
    a mek with a life-support hit takes 1 pilot hit at heat 15-24 and 2 at 25+.
    Returns the hits dealt."""
    if (unit.life_support_hits <= 0 or unit.heat < 15 or unit.crew_dead
            or unit.crew_killed or unit.crew_ejected):
        return 0
    hits = 2 if unit.heat >= 25 else 1
    damage_crew(unit, hits, rng, "heat")
    return hits
