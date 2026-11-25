"""Weapon firing resolution: to-hit, hit location, damage, criticals."""

from __future__ import annotations

import math
import random
from typing import TYPE_CHECKING

from megamek_gym.reward import in_firing_arc_with_twist
from megamek_gym.sim.board import Board
from megamek_gym.sim.los import LosTable
from megamek_gym.sim.unit import (
    TRANSFER_TABLE,
    Location,
    Unit,
    WeaponData,
    cluster_hits,
    weapon_damage_at_range,
    HIT_TABLE_FRONT,
    HIT_TABLE_LEFT,
    HIT_TABLE_RIGHT,
    HIT_TABLE_REAR,
)

if TYPE_CHECKING:
    pass


def d6(n: int = 1, rng: random.Random | None = None) -> int:
    """Roll n d6 dice and return the sum."""
    r = rng or random
    return sum(r.randint(1, 6) for _ in range(n))


def target_movement_modifier(hexes_moved: int, is_jump: bool = False) -> int:
    """TMM based on number of hexes moved (+ jump bonus).

    Java adds +1 TMM when the target jumped (Compute.java:3056).
    """
    if hexes_moved <= 2:
        tmm = 0
    elif hexes_moved <= 4:
        tmm = 1
    elif hexes_moved <= 6:
        tmm = 2
    elif hexes_moved <= 9:
        tmm = 3
    else:
        tmm = 4
    if is_jump:
        tmm += 1
    return tmm


def compute_to_hit(attacker: Unit, target: Unit, weapon: WeaponData,
                   board: Board, los_table: LosTable,
                   twisted_facing: int | None = None) -> int | None:
    """Compute the to-hit target number (2d6 >=).

    Returns None if the shot is impossible.

    Args:
        twisted_facing: If provided, use this as the committed torso twist
            facing (with max_twist=0) for upper-body weapons. Leg weapons
            always use attacker.facing. If None, each weapon independently
            tries all possible twists (backward-compatible default).
    """
    if attacker.destroyed or target.destroyed:
        return None
    if not attacker.deployed or not target.deployed:
        return None
    if attacker.movement_type == "sprint":
        return None  # Cannot fire after sprinting (TacOps)

    dist = board.hex_distance(attacker.x, attacker.y, target.x, target.y)

    # Range check
    if dist > weapon.long_range:
        return None
    if dist < weapon.min_range:
        # Min range penalty (not impossible, but penalized)
        pass

    # LOS check
    if not los_table.has_los(attacker.x, attacker.y, target.x, target.y):
        return None

    # Firing arc check (with torso twist)
    bearing = board.hex_bearing(attacker.x, attacker.y, target.x, target.y)
    if twisted_facing is not None:
        # Committed twist: leg weapons use primary facing, others use twist
        arc_facing = (attacker.facing if weapon.location in (Location.RL, Location.LL)
                      else twisted_facing)
        if not in_firing_arc_with_twist(arc_facing, int(weapon.location), bearing,
                                         max_twist=0):
            return None
    else:
        if not in_firing_arc_with_twist(attacker.facing, int(weapon.location), bearing,
                                         max_twist=max_torso_twist(attacker)):
            return None

    # Base to-hit
    tn = attacker.template.gunnery  # Base gunnery (4)

    # Range modifier
    if dist <= weapon.short_range:
        tn += 0
    elif dist <= weapon.medium_range:
        tn += 2
    elif dist <= weapon.long_range:
        tn += 4

    # Min range penalty
    if weapon.min_range > 0 and dist < weapon.min_range:
        tn += weapon.min_range - dist

    # Attacker movement modifier (sprint cannot fire — caught above)
    if attacker.movement_type == "jump":
        tn += 3  # Java: standard attacker jumped = +3 (Compute.java:2820)
    elif attacker.movement_type == "run":
        tn += 2
    elif attacker.movement_type == "walk":
        tn += 1

    # Target movement modifier (TMM)
    tn += target_movement_modifier(target.moved_hexes,
                                   is_jump=(target.movement_type == "jump"))
    if target.movement_type == "sprint":
        tn -= 1  # Sprint penalty: easier to hit (TacOps)

    # Heat modifier
    tn += attacker.gunnery_modifier

    # Terrain modifier (cached in LOS table)
    tn += los_table.terrain_modifier(attacker.x, attacker.y,
                                     target.x, target.y)

    # Partial cover modifier (+1 when intervening hex elevation provides cover)
    if not target.prone and los_table.has_partial_cover(
            attacker.x, attacker.y, target.x, target.y):
        tn += 1

    # Water partial cover: standing in depth 1+ water provides horizontal cover
    if not target.prone and board.water_depth(target.x, target.y) >= 1:
        tn += 1

    # Attacker prone: leg weapons impossible, arm-destroyed blocks all
    if attacker.prone:
        if weapon.location in (Location.RL, Location.LL):
            return None
        # Standard rules (TAC_OPS_PRONE_FIRE disabled): prone mech needs
        # both arms to brace. If either arm destroyed, all weapons impossible.
        if (attacker.loc_destroyed[Location.RA]
                or attacker.loc_destroyed[Location.LA]):
            return None
        tn += 2

    # Target prone: harder to hit at range, easier up close
    if target.prone:
        if dist <= 1:
            tn -= 2  # Easier to hit prone target adjacent
        else:
            tn += 1  # Harder to hit prone target at range

    # Target immobile: -4 modifier
    if getattr(target, 'immobile', False) or target.shutdown:
        tn -= 4

    # Inert for every supported unit (see UnitTemplate.low_profile)
    if target.template.low_profile:
        tn += 1

    # Arm actuator damage modifier
    tn += attacker.arm_actuator_modifier(weapon.location)

    # Sensor damage modifier (+2 per sensor hit, standard cockpit)
    tn += attacker.sensor_hits * 2

    # Spotting for indirect fire: +1 penalty
    if getattr(attacker, 'spotting', False):
        tn += 1

    # Clamp: 2 always misses, 12 always succeeds
    return max(2, tn)


def determine_hit_side(attacker: Unit, target: Unit, board: Board) -> str:
    """Determine which hit table to use based on relative facing."""
    bearing = board.hex_bearing(target.x, target.y, attacker.x, attacker.y)
    facing_angle = target.facing * 60
    relative = (round(bearing) - facing_angle) % 360

    if relative >= 300 or relative <= 60:
        return "front"
    elif 60 < relative <= 120:
        return "right"
    elif 120 < relative <= 240:
        return "rear"
    else:
        return "left"


def roll_hit_location(side: str, rng: random.Random | None = None) -> tuple[Location, bool]:
    """Roll hit location on the appropriate table.

    Returns (location, is_tac) where is_tac indicates a through-armor critical.
    """
    roll = d6(2, rng)

    if side == "front":
        table = HIT_TABLE_FRONT
    elif side == "left":
        table = HIT_TABLE_LEFT
    elif side == "right":
        table = HIT_TABLE_RIGHT
    else:
        table = HIT_TABLE_REAR

    loc = table[roll]
    is_tac = (roll == 2)

    return loc, is_tac


def max_torso_twist(attacker: Unit) -> int:
    """Hex-sides the unit can torso-twist this firing phase.

    A prone mek cannot twist (Java ``Mek.canChangeSecondaryFacing()``), so its
    upper-body weapons fire along the leg facing only.
    """
    return 0 if attacker.prone else attacker.template.max_torso_twist


# Princess ammo conservation (Java Princess.calcAmmoConservation), default
# behavior settings: hyper-aggression index 5.
_AGGRESSION_INDEX = 5
_NON_AMMO_TO_HIT_THRESHOLD = 0.01  # "just require a 12 or lower TN"


def to_hit_probability(tn: int) -> float:
    """P(2d6 >= tn): Java ``Compute.oddsAbove(tn) / 100``."""
    if tn <= 2:
        return 1.0
    if tn > 12:
        return 0.0
    return sum(1 for a in range(1, 7) for b in range(1, 7) if a + b >= tn) / 36.0


def ammo_conservation_threshold(shots_left: int | None) -> float:
    """Minimum to-hit probability at which Princess fires a weapon.

    ``shots_left`` is the pooled round count of every bin that feeds the weapon
    (None for energy weapons). Port of ``Princess.calcAmmoConservation``: the
    floor rises as the bins drain, so with normal aggression she will not spend
    one of her last 3 rounds on a TN-12 shot or her last round on a TN-11 shot.
    A shot is fired only when its probability is strictly above the threshold.
    """
    if shots_left is None:
        return _NON_AMMO_TO_HIT_THRESHOLD
    a = _AGGRESSION_INDEX
    return max(0.01, 0.6 / ((8 * a) + 4)
               + 4.0 / (4 * (shots_left * shots_left) * (a + 2) + (4 / (a + 1))))


def _find_best_twist(attacker: Unit, target: Unit, weapon_indices: list[int],
                     board: Board) -> int:
    """Find the best torso twist facing to maximize weapons in arc.

    Returns the twist offset (within ±max_torso_twist).
    """
    bearing = board.hex_bearing(attacker.x, attacker.y, target.x, target.y)
    best_twist = 0
    best_count = 0
    max_tw = max_torso_twist(attacker)

    for twist in range(-max_tw, max_tw + 1):
        twisted_facing = (attacker.facing + twist) % 6
        count = 0
        for wi in weapon_indices:
            w = attacker.template.weapons[wi]
            # Leg weapons use primary facing (don't twist with torso)
            check_facing = (attacker.facing if w.location in (Location.RL, Location.LL)
                            else twisted_facing)
            if in_firing_arc_with_twist(check_facing, int(w.location), bearing,
                                         max_twist=0):
                count += 1
        if count > best_count:
            best_count = count
            best_twist = twist

    return best_twist


# ---------------------------------------------------------------------------
# Heat-constrained weapon selection (Princess AI)
# ---------------------------------------------------------------------------

_OVERHEAT_DISUTILITY = 5.0  # Java's FireControl.OVERHEAT_DISUTILITY
_GROUND_HEAT_BUFFER = 5     # Java's calcHeatTolerance() ground unit buffer


def select_weapons_under_heat(attacker: Unit, target: Unit,
                              board: Board, los_table: LosTable) -> list[int]:
    """Select weapons to fire under heat constraints (Princess AI).

    Simplified port of Java's FireControl.calcFiringPlansUnderHeat().
    Computes a heat budget, then greedily selects weapons by damage/heat
    efficiency until the budget is exhausted.

    Returns list of weapon indices to fire.
    """
    # Heat tolerance = heat capacity - current_heat + ground_buffer
    # (Java FireControl.calcHeatTolerance: entity.getHeatCapacity(), so a
    # double heat sink counts 2)
    # Note: at firing time, movement heat hasn't been applied yet (apply_heat
    # runs after firing in game.py), so we must account for pending movement heat.
    pending_movement_heat = 0
    if attacker.movement_type == "jump":
        pending_movement_heat = max(3, attacker.mp_used)
    elif attacker.movement_type == "sprint":
        pending_movement_heat = 3
    elif attacker.movement_type == "run":
        pending_movement_heat = 2
    elif attacker.movement_type == "walk":
        pending_movement_heat = 1
    pending_movement_heat += 5 * attacker.engine_hits

    tolerance = (attacker.heat_capacity
                 - attacker.heat
                 - pending_movement_heat
                 + _GROUND_HEAT_BUFFER)

    # Find all fireable weapons
    fireable = []
    for i, w in enumerate(attacker.template.weapons):
        if attacker.weapon_destroyed[i]:
            continue
        if attacker.loc_destroyed[w.location]:
            continue
        if not attacker.has_ammo_for(i):
            continue
        fireable.append(i)

    if not fireable:
        return []

    # Check which weapons can actually hit the target
    # Use a temporary twist to check to-hit (we don't commit yet)
    dist = board.hex_distance(attacker.x, attacker.y, target.x, target.y)
    candidates = []  # (weapon_index, heat, damage)
    zero_heat = []   # Zero-heat weapons always fire

    for wi in fireable:
        w = attacker.template.weapons[wi]
        tn = compute_to_hit(attacker, target, w, board, los_table)
        if tn is None:
            continue
        # Ammo conservation (and "needs a 12 or lower" for energy weapons): Java's
        # getFullFiringPlan only adds a shot whose hit probability is above the
        # weapon's threshold.
        if to_hit_probability(tn) <= ammo_conservation_threshold(attacker.shots_left_for(wi)):
            continue

        damage = weapon_damage_at_range(w, dist)
        if w.heat == 0:
            zero_heat.append(wi)
        else:
            candidates.append((wi, w.heat, damage))

    # Sort by damage/heat ratio descending (best efficiency first)
    candidates.sort(key=lambda c: c[2] / c[1] if c[1] > 0 else float('inf'),
                    reverse=True)

    selected = list(zero_heat)  # Always include zero-heat weapons
    total_heat = 0

    for wi, heat, damage in candidates:
        if total_heat + heat <= tolerance:
            # Within budget — add weapon
            selected.append(wi)
            total_heat += heat
        else:
            # Over budget — apply overheat disutility check
            overheat = (total_heat + heat) - tolerance
            if damage > _OVERHEAT_DISUTILITY * overheat:
                selected.append(wi)
                total_heat += heat

    return selected


def resolve_firing(attacker: Unit, target: Unit, board: Board,
                   los_table: LosTable,
                   rng: random.Random | None = None,
                   weapon_indices: list[int] | None = None) -> dict:
    """Resolve all weapon fire from attacker to target.

    Fires all weapons that can fire. Returns a summary dict.
    The returned dict includes 'defender_ams_heat' — heat generated on the
    *target* by its AMS firing defensively against incoming cluster weapons.
    """
    r = rng or random
    total_damage = 0
    total_heat = 0
    defender_ams_heat = 0
    hits: list[dict] = []

    arms_fired: set[int] = set()  # 0=RA, 1=LA — arms that fire, can't punch

    empty_result = {"attacker": attacker.entity_id, "target": target.entity_id,
                    "heat_generated": 0, "total_damage": 0, "hits": [],
                    "defender_ams_heat": 0, "arms_fired": set()}

    # Shutdown: cannot fire at all
    if attacker.shutdown:
        return empty_result

    # Sensors destroyed: cannot fire at all
    if attacker.sensor_hits >= 2:
        return empty_result

    # Sprint: cannot fire (TacOps)
    if attacker.movement_type == "sprint":
        return empty_result

    # Compute distance once for variable-damage weapons and AMS
    dist = board.hex_distance(attacker.x, attacker.y, target.x, target.y)

    # Find weapons to fire
    if weapon_indices is not None:
        # Pre-selected subset (e.g., heat-constrained Princess firing)
        fireable = list(weapon_indices)
    else:
        # Default: all fireable weapons
        fireable = []
        for i, w in enumerate(attacker.template.weapons):
            if attacker.weapon_destroyed[i]:
                continue
            if attacker.loc_destroyed[w.location]:
                continue
            if not attacker.has_ammo_for(i):
                continue
            fireable.append(i)

    # Commit to a single torso twist for the entire firing phase
    twist = _find_best_twist(attacker, target, fireable, board)
    committed_facing = (attacker.facing + twist) % 6

    # Prone arm restriction: biped can only fire arm weapons from one arm
    prone_arm_fired: Location | None = None

    for wi in fireable:
        w = attacker.template.weapons[wi]

        tn = compute_to_hit(attacker, target, w, board, los_table,
                            twisted_facing=committed_facing)
        if tn is None:
            continue

        # Prone arm restriction: only one arm can fire, other braces.
        # Check AFTER compute_to_hit so an arm is only claimed when
        # a weapon on it will actually fire (matching Java's
        # isFiringFromArmAlready which checks committed actions).
        if attacker.prone and w.location in (Location.RA, Location.LA):
            if prone_arm_fired is None:
                prone_arm_fired = w.location
            elif prone_arm_fired != w.location:
                continue

        # Track arm usage for punch restriction
        if w.location == Location.RA:
            arms_fired.add(0)
        elif w.location == Location.LA:
            arms_fired.add(1)

        # Fire weapon — accumulate heat
        total_heat += w.heat
        attacker.consume_ammo(wi)

        # Roll to hit
        roll = d6(2, r)

        if roll < tn:
            hits.append({"weapon": w.name, "roll": roll, "tn": tn, "hit": False})
            continue

        # Determine hit side
        side = determine_hit_side(attacker, target, board)
        use_rear = (side == "rear")

        if w.is_cluster:
            # Cluster weapon: determine how many missiles hit
            cluster_roll = d6(2, r)

            # AMS: apply -4 modifier to cluster roll if target has active AMS
            ams_mod = 0
            if (target.template.has_ams
                    and not target.loc_destroyed[target.template.ams_location]
                    and not target.ams_destroyed
                    and target.has_ams_ammo()
                    and not target.shutdown):
                target.consume_ams_ammo()
                ams_mod = -4
                defender_ams_heat += 1

            n_hits = cluster_hits(cluster_roll + ams_mod, w.cluster_size)

            # Apply damage in 5-point groups, each to a separate location
            remaining = n_hits
            while remaining > 0:
                group_damage = min(remaining, 5) * w.damage
                remaining -= min(remaining, 5)

                loc, is_tac = roll_hit_location(side, r)
                dmg_dealt = apply_damage(target, loc, group_damage, use_rear, r,
                                         is_tac=is_tac, board=board)
                total_damage += dmg_dealt

            hits.append({
                "weapon": w.name, "roll": roll, "tn": tn, "hit": True,
                "missiles": n_hits, "damage": n_hits * w.damage,
                "ams_engaged": ams_mod != 0,
            })
        else:
            # Direct fire weapon — use range-dependent damage
            actual_damage = weapon_damage_at_range(w, dist)

            loc, is_tac = roll_hit_location(side, r)
            dmg_dealt = apply_damage(target, loc, actual_damage, use_rear, r,
                                     is_tac=is_tac, board=board)
            total_damage += dmg_dealt

            hits.append({
                "weapon": w.name, "roll": roll, "tn": tn, "hit": True,
                "location": loc.name, "damage": actual_damage,
            })

    return {
        "attacker": attacker.entity_id,
        "target": target.entity_id,
        "heat_generated": total_heat,
        "total_damage": total_damage,
        "hits": hits,
        "defender_ams_heat": defender_ams_heat,
        "arms_fired": arms_fired,
    }


def apply_damage(target: Unit, loc: Location, damage: int,
                 rear: bool = False, rng: random.Random | None = None,
                 is_tac: bool = False, board: Board | None = None) -> int:
    """Apply damage to a specific location, with transfer.

    If is_tac is True, a through-armor critical is guaranteed on the first
    location that takes internal structure damage.

    If *board* is provided and the target is inside a building, the building
    absorbs ceil(CF/10) of the incoming damage (reducing building CF) before
    the remainder reaches the unit.

    Returns total damage actually applied to the unit (excludes building
    absorption).
    """
    r = rng or random

    # Building damage absorption
    if board is not None and board.has_building(target.x, target.y):
        bldg_cf = board.building_cf(target.x, target.y)
        absorption = math.ceil(bldg_cf / 10.0)
        absorbed = min(absorption, damage)
        if absorbed > 0:
            board.damage_building(target.x, target.y, absorbed)
            damage -= absorbed
        if damage <= 0:
            return 0

    total_applied = 0
    remaining = damage
    current_loc = loc
    tac_pending = is_tac  # TAC only applies to initial location

    while remaining > 0 and current_loc is not None:
        if target.loc_destroyed[current_loc]:
            # Location already destroyed — transfer
            current_loc = TRANSFER_TABLE.get(current_loc)
            continue

        # Apply to armor first
        if rear and current_loc in (Location.CT, Location.RT, Location.LT):
            armor_idx = 1  # Rear armor
        else:
            armor_idx = 0  # Front armor

        armor = target.armor[current_loc][armor_idx]
        if armor > 0:
            absorbed = min(armor, remaining)
            target.armor[current_loc][armor_idx] -= absorbed
            remaining -= absorbed
            total_applied += absorbed

        if remaining <= 0:
            break

        # Remaining damage goes to internal structure
        internal = target.armor[current_loc][2]
        if internal > 0:
            absorbed = min(internal, remaining)
            target.armor[current_loc][2] -= absorbed
            remaining -= absorbed
            total_applied += absorbed

            # Critical hit check when internals are damaged
            _check_critical(target, current_loc, r, is_tac=tac_pending)
            tac_pending = False  # TAC consumed on first internal damage

        # Check if location is destroyed
        if target.armor[current_loc][2] <= 0:
            target.loc_destroyed[current_loc] = True
            _destroy_location(target, current_loc)

            # Check for unit destruction
            if current_loc in (Location.CT, Location.HD):
                target.destroyed = True
                return total_applied

            # Transfer remaining damage
            current_loc = TRANSFER_TABLE.get(current_loc)
        else:
            break

    target.damage_this_phase += total_applied
    return total_applied


def _check_critical(target: Unit, loc: Location,
                    rng: random.Random, is_tac: bool = False) -> None:
    """Roll for and apply critical hits when internal structure takes damage.

    Matches Java TW crit table: 8-9=1 crit, 10-11=2, 12=3 (head: blown off).
    Through-armor crits (is_tac=True) guarantee 1 crit without rolling.
    """
    if is_tac:
        _apply_critical(target, loc, rng)
        return

    roll = d6(2, rng)
    if roll <= 7:
        return
    elif roll <= 9:
        num_crits = 1
    elif roll <= 11:
        num_crits = 2
    else:
        # Roll of 12: head blown off, otherwise 3 crits
        if loc == Location.HD:
            target.armor[loc][2] = 0
            target.loc_destroyed[loc] = True
            _destroy_location(target, loc)
            target.destroyed = True
            return
        num_crits = 3

    for _ in range(num_crits):
        _apply_critical(target, loc, rng)


def _ammo_explosion_damage(target: Unit, ammo_idx: int) -> int:
    """Calculate per-round explosion damage for an ammo bin.

    BattleTech rules: each round of ammo explodes for its full weapon damage.
    For cluster weapons (SRM/LRM): rack_size * per_missile_damage.
    For direct-fire weapons: weapon damage per round.
    """
    ammo_bin = target.template.ammo[ammo_idx]
    for w in target.template.weapons:
        if w.name == ammo_bin.weapon_name:
            if w.is_cluster:
                return w.cluster_size * w.damage
            return w.damage
    return 2  # Fallback


def _apply_critical(target: Unit, loc: Location,
                    rng: random.Random) -> None:
    """Apply a critical hit to a random piece of equipment in the location.

    Draws uniformly from ``critical_pool`` (Java rerolls until it lands on a
    hittable slot, which is the same distribution).
    """
    pool = critical_pool(target, loc)

    if not pool:
        return

    choice = rng.choice(pool)
    crit_type, crit_idx = choice
    _apply_critical_choice(target, loc, crit_type, crit_idx)


def critical_pool(target: Unit, loc: Location) -> list[tuple[str, object]]:
    """The hittable critical slots of a location, one entry per slot.

    Matches Java's numbered critical slot table restricted to
    ``CriticalSlot.isHittable()``: each item appears once per slot it occupies,
    so multi-slot equipment (e.g. AC/20 = 10 slots) is proportionally more
    likely to be hit. Cross-validated for every pristine unit against the
    bridge's ``crit_state.crit_slots`` (``validate_unit_template``).
    """
    pool: list[tuple[str, object]] = []

    # --- Weapons: weighted by slots ---
    for i, w in enumerate(target.template.weapons):
        if w.location == loc and not target.weapon_destroyed[i]:
            pool += [("weapon", i)] * w.slots

    # --- Ammo bins: 1 slot each ---
    # The slot stays hittable when the bin has been fired dry (Java
    # CriticalSlot.isHittable() ignores the shot count); it stops being hittable
    # once a crit has landed on it.
    for i, a in enumerate(target.template.ammo):
        if a.location == loc and not target.ammo_slot_hit[i]:
            pool.append(("ammo", i))

    # --- System crits: weighted by slot count from Java's slot table ---
    if loc == Location.HD:
        # Standard cockpit: LS=2, Sensors=2, Cockpit=1
        # Small cockpit (cockpit_modifier=1): LS=1, Sensors=2, Cockpit=1
        small = target.template.cockpit_modifier > 0
        ls_slots = 1 if small else 2
        # Each slot is individually hittable; reduce by hits taken
        ls_remaining = max(0, ls_slots - target.life_support_hits)
        sensor_remaining = max(0, 2 - target.sensor_hits)
        pool += [("system", "life_support")] * ls_remaining
        pool += [("system", "sensors")] * sensor_remaining
        if not target.destroyed:  # cockpit hit = instant death
            pool.append(("system", "cockpit"))
    elif loc == Location.CT:
        # Standard gyro: 4 slots; each hit marks one slot unhittable
        gyro_remaining = max(0, 4 - target.gyro_hits)
        pool += [("system", "gyro")] * gyro_remaining
        # Standard engine in CT: 6 slots, each hittable once
        if target.engine_hits < 3:
            pool += [("system", "engine")] * max(
                0, 6 - target.engine_slot_hits.get(loc, 0))
    elif loc in (Location.RT, Location.LT):
        # Side torso engine slots (0 for standard, 2 for light, 3 for XL)
        if target.template.engine_side_slots > 0 and target.engine_hits < 3:
            pool += [("system", "engine")] * max(
                0, target.template.engine_side_slots
                - target.engine_slot_hits.get(loc, 0))
    elif loc in (Location.RL, Location.LL):
        leg_idx = 0 if loc == Location.RL else 1
        # Each leg actuator is a separate 1-slot entry
        if not target.hip_hits[leg_idx]:
            pool.append(("system", "hip"))
        if not target.upper_leg_destroyed[leg_idx]:
            pool.append(("system", "upper_leg"))
        if not target.lower_leg_destroyed[leg_idx]:
            pool.append(("system", "lower_leg"))
        if not target.foot_destroyed[leg_idx]:
            pool.append(("system", "foot"))
    elif loc in (Location.RA, Location.LA):
        arm_idx = 0 if loc == Location.RA else 1
        if not target.shoulder_destroyed[arm_idx]:
            pool.append(("system", "shoulder"))
        if not target.upper_arm_destroyed[arm_idx]:
            pool.append(("system", "upper_arm"))
        has_lower = target.template.has_lower_arm[arm_idx]
        if has_lower and not target.lower_arm_destroyed[arm_idx]:
            pool.append(("system", "lower_arm"))
        if target.template.has_hand[arm_idx] and not target.hand_destroyed[arm_idx]:
            pool.append(("system", "hand"))

    # --- Heat sinks: per-location crit slots from template ---
    hs_remaining = target.heat_sink_slots_remaining.get(loc, 0)
    if hs_remaining > 0:
        pool += [("system", "heat_sink")] * hs_remaining

    # --- Jump jets: per-location crit slots from template ---
    jj_remaining = target.jump_jets_remaining.get(loc, 0)
    if jj_remaining > 0:
        pool += [("system", "jump_jet")] * jj_remaining

    # --- Equipment (AMS, Retractable Blade, CASE, C3i, etc.) ---
    for i, eq in enumerate(target.template.equipment):
        if eq.location == loc and not target.equipment_destroyed[i]:
            pool += [("equipment", i)] * eq.slots

    # --- Unhit slots of items a crit already destroyed: hittable, no effect ---
    pool += [("spent", label) for label in target.spent_slots.get(loc, [])]

    return pool


def _apply_critical_choice(target: Unit, loc: Location,
                           crit_type: str, crit_idx: object) -> None:
    """Apply the effect of a critical hit on one slot of ``critical_pool``."""
    if crit_type == "spent":
        target.spent_slots[loc].remove(crit_idx)
    elif crit_type == "weapon":
        target.weapon_destroyed[crit_idx] = True
        w = target.template.weapons[crit_idx]
        if w.slots > 1:
            target.spent_slots.setdefault(loc, []).extend(
                [f"weapon:{w.name}"] * (w.slots - 1))
    elif crit_type == "ammo":
        # Ammo explosion!
        ammo_remaining = target.ammo_remaining[crit_idx]
        target.ammo_remaining[crit_idx] = 0
        target.ammo_slot_hit[crit_idx] = True
        if ammo_remaining > 0:
            per_round = _ammo_explosion_damage(target, crit_idx)
            explosion_damage = ammo_remaining * per_round
            # Apply to the location's internals directly
            internal = target.armor[loc][2]
            target.armor[loc][2] = max(0, internal - explosion_damage)
            if target.armor[loc][2] <= 0:
                target.loc_destroyed[loc] = True
                _destroy_location(target, loc)
                if loc in (Location.CT, Location.HD):
                    target.destroyed = True
            # An ammo explosion takes a unit without CASE out of the game
            # whatever the damage: the pilot auto-ejects (Java TWDamageManager:
            # ammoExplosion && mek.isAutoEject() -> ejectEntity). Game.addEntity
            # turns auto-eject off for a unit with CASE anywhere (the Preta): it
            # loses the location (and what goes with it) and plays on, the rest
            # of the damage vented. Java traces 2026-11-25: a Hunchback whose
            # one AC/20 round explodes is removed with its center torso
            # standing; a Preta whose AMS bin explodes loses the left torso and
            # arm, takes 2 engine hits and fights on.
            if target.template.auto_eject:
                target.destroyed = True
    elif crit_type == "system":
        if crit_idx == "engine":
            target.engine_slot_hits[loc] = target.engine_slot_hits.get(loc, 0) + 1
            target.engine_hits += 1
            if target.engine_hits >= 3:
                target.destroyed = True
        elif crit_idx == "gyro":
            target.gyro_hits += 1
            if target.gyro_hits >= 2:
                # Gyro destroyed: automatic fall
                target.pending_psrs.append(("gyro destroyed", None))
            else:
                # First gyro hit: PSR with +3 modifier
                target.pending_psrs.append(("gyro hit", 3))
        elif crit_idx == "hip":
            leg_idx = 0 if loc == Location.RL else 1
            target.hip_hits[leg_idx] = True
            target.pending_psrs.append(("hip actuator hit", 2))
        elif crit_idx == "upper_leg":
            leg_idx = 0 if loc == Location.RL else 1
            target.upper_leg_destroyed[leg_idx] = True
            target.leg_actuator_hits[leg_idx] = min(
                3, target.leg_actuator_hits[leg_idx] + 1)
            target.pending_psrs.append(("leg actuator hit", 1))
        elif crit_idx == "lower_leg":
            leg_idx = 0 if loc == Location.RL else 1
            target.lower_leg_destroyed[leg_idx] = True
            target.leg_actuator_hits[leg_idx] = min(
                3, target.leg_actuator_hits[leg_idx] + 1)
            target.pending_psrs.append(("leg actuator hit", 1))
        elif crit_idx == "foot":
            leg_idx = 0 if loc == Location.RL else 1
            target.foot_destroyed[leg_idx] = True
            target.leg_actuator_hits[leg_idx] = min(
                3, target.leg_actuator_hits[leg_idx] + 1)
            target.pending_psrs.append(("leg actuator hit", 1))
        elif crit_idx == "shoulder":
            arm_idx = 0 if loc == Location.RA else 1
            target.shoulder_destroyed[arm_idx] = True
        elif crit_idx == "upper_arm":
            arm_idx = 0 if loc == Location.RA else 1
            target.upper_arm_destroyed[arm_idx] = True
        elif crit_idx == "lower_arm":
            arm_idx = 0 if loc == Location.RA else 1
            target.lower_arm_destroyed[arm_idx] = True
        elif crit_idx == "hand":
            arm_idx = 0 if loc == Location.RA else 1
            target.hand_destroyed[arm_idx] = True
        elif crit_idx == "cockpit":
            target.destroyed = True  # Pilot killed
        elif crit_idx == "sensors":
            target.sensor_hits += 1
        elif crit_idx == "life_support":
            target.life_support_hits += 1
        elif crit_idx == "heat_sink":
            # Destroy one heat sink; reduce per-location remaining slots
            dhs = target.template.dhs_slots
            target.heat_sink_slots_remaining[loc] = max(
                0, target.heat_sink_slots_remaining.get(loc, 0) - dhs)
            target.heat_sinks_destroyed += 1
            if dhs > 1:
                target.spent_slots.setdefault(loc, []).extend(
                    ["heat_sink"] * (dhs - 1))
        elif crit_idx == "jump_jet":
            target.jump_jets_remaining[loc] = max(
                0, target.jump_jets_remaining.get(loc, 0) - 1)
    elif crit_type == "equipment":
        target.equipment_destroyed[crit_idx] = True
        eq = target.template.equipment[crit_idx]
        if eq.slots > 1:
            target.spent_slots.setdefault(loc, []).extend(
                [f"equipment:{eq.name}"] * (eq.slots - 1))
        eq_name = eq.name
        if eq_name == "AMS":
            target.ams_destroyed = True


def _destroy_location(target: Unit, loc: Location) -> None:
    """Handle effects of a location being destroyed."""
    # Destroy all weapons in this location
    for i, w in enumerate(target.template.weapons):
        if w.location == loc:
            target.weapon_destroyed[i] = True

    # Destroy all ammo in this location (no explosion for already-destroyed)
    for i, a in enumerate(target.template.ammo):
        if a.location == loc:
            target.ammo_remaining[i] = 0
            target.ammo_slot_hit[i] = True

    # Destroy all equipment in this location
    for i, eq in enumerate(target.template.equipment):
        if eq.location == loc:
            target.equipment_destroyed[i] = True
            if eq.name == "AMS":
                target.ams_destroyed = True

    # Heat sinks and jump jets mounted in the location go with it (Java trace
    # 2026-11-25: a Trebuchet losing a leg loses its two sinks, capacity 18 ->
    # 16; a Jenner losing its right torso jumps 3 instead of 5).
    dhs = target.template.dhs_slots
    target.heat_sinks_destroyed += target.heat_sink_slots_remaining.get(loc, 0) // dhs
    target.heat_sink_slots_remaining[loc] = 0
    target.jump_jets_remaining[loc] = 0
    target.spent_slots[loc] = []

    # A side torso takes its engine slots with it: each unhit one is an engine
    # hit (Java trace 2026-11-25: the Preta's light engine goes 0 -> 2 hits when
    # the left torso is destroyed; a third hit destroys the unit).
    if loc in (Location.RT, Location.LT) and target.template.engine_side_slots:
        lost = target.template.engine_side_slots - target.engine_slot_hits.get(loc, 0)
        if lost > 0:
            target.engine_slot_hits[loc] = target.template.engine_side_slots
            target.engine_hits += lost
            if target.engine_hits >= 3:
                target.destroyed = True

    # Leg destruction causes automatic fall
    if loc in (Location.RL, Location.LL):
        target.pending_psrs.append(("leg destroyed", None))

    # If both legs destroyed, mech is destroyed
    if target.loc_destroyed[Location.RL] and target.loc_destroyed[Location.LL]:
        target.destroyed = True

    # Side torso destruction also destroys the corresponding arm
    if loc == Location.RT and not target.loc_destroyed[Location.RA]:
        target.loc_destroyed[Location.RA] = True
        _destroy_location(target, Location.RA)
    elif loc == Location.LT and not target.loc_destroyed[Location.LA]:
        target.loc_destroyed[Location.LA] = True
        _destroy_location(target, Location.LA)
