"""A unit's current Battle Value, as Java's ``MekBVCalculator`` computes it.

Princess weighs her friendly heat map with ``Entity.getBvCalculator()
.retrieveBV()`` (``HeatMap.getTeamWeightAdjustment``), the BV of the unit as
damaged (``Princess.checkMorale`` recalculates it every round), not the base
BV of ``UnitTemplate.bv``. This module ports the calculation for the sim's
six units (``BVCalculator`` / ``HeatTrackingBVCalculator`` /
``MekBVCalculator``, megamek ``f7057d5b41``):

defensive = (current armor x 2.5 + current internal x 1.5 x engine factor
+ tonnage x gyro factor + working AMS (+ its ammo, at most the AMS's BV)
- 15 per explosive ammo slot with usable shots in a location without
protection; at least 1) x (1 + max(running TMM, jumping TMM) / 10);
(a mount counts as Java's ``isDestroyed()``, ``Unit.weapon_mount_destroyed``
/ ``equipment_mount_destroyed``: a critical hit, or a location destroyed by
damage; a blown-off limb's mounts are *missing* and only drop out if a
critical hit had destroyed them first)

offensive = (working weapons by BV, heat-sorted, halved once their heat
reaches 6 + heat capacity - movement heat - 5 per engine hit, + ammo with
usable shots, at most its working weapons' BV, + offensive equipment
+ tonnage) x speed factor;

BV = round((defensive + offensive) x cockpit factor) (gunnery 4 / piloting 5:
skill factor 1; no C3 partner, no TAG). MP for BV ignore heat
(``MPCalculationSetting.BV_CALCULATION``), not damage.

The per-item values are Java's, read from its BV reports of the pristine
units (``EquipmentType.getBV``); ``current_bv`` of a pristine unit is
``UnitTemplate.bv`` for every unit (``tests/test_battle_value.py``), and of
damaged units Java's logged value on every real-Princess decision of the
herding collection (``tests/test_princess_herding.py``).
"""
from __future__ import annotations

import math

from megamek_gym.sim.unit import Location, Unit

# EquipmentType.getBV of a weapon (BV, heat for the heat-sorted sum)
WEAPON_BV: dict[str, tuple[float, float]] = {
    "Medium Laser": (46, 3), "Small Laser": (9, 1), "SRM 6": (59, 4), "SRM 4": (39, 3),
    "AC/20": (178, 7), "AC/10": (123, 3), "Machine Gun": (5, 0),
    "Snub-Nose PPC": (165, 10), "Light PPC": (88, 5),
}
# AmmoType.getBV per bin (the weapon it feeds)
AMMO_BV: dict[str, float] = {
    "SRM 6": 7, "SRM 4": 5, "AC/20": 22, "AC/10": 15, "Machine Gun": 1, "AMS": 11,
}
AMS_BV = 32.0
# MiscType.getBV of offensive equipment (Retractable Blade, 45 t)
OFFENSIVE_EQUIPMENT_BV: dict[str, float] = {"Retractable Blade": 8.625}
# Engine.getBVMultiplier by side-torso engine slots (0 standard, 2 IS light, 3 IS XL)
_ENGINE_FACTOR = {0: 1.0, 2: 0.75, 3: 0.5}
_GYRO_FACTOR = 0.5            # standard gyro
_RUN_HEAT = 2                 # Mek.getRunHeat
_ARMS = (Location.RA, Location.LA)
_ARM_TRANSFER = {Location.RA: Location.RT, Location.LA: Location.LT}


def _jround(v: float) -> int:
    """``Math.round(double)``."""
    return math.floor(v + 0.5)


def _tmm(mp: int, jumping: bool) -> int:
    """``Compute.getTargetMovementModifier(mp, jumping, false, game)``."""
    from megamek_gym.sim.firing import target_movement_modifier
    return target_movement_modifier(mp, jumping) if mp else 0


def bv_walk_mp(u: Unit) -> int:
    """Walk MP for BV: ``Unit.walk_mp`` without the heat reduction."""
    mp = u.template.walk_mp
    legs = hips = act = 0
    for i, loc in enumerate((Location.RL, Location.LL)):
        if u.loc_destroyed[loc]:
            legs += 1
        elif u.hip_hits[i]:
            hips += 1
        else:
            act += u.leg_actuator_hits[i]
    if legs:
        mp = 1 if legs == 1 else 0
    elif hips == 1:
        mp = math.ceil(mp / 2)
    elif hips >= 2:
        mp = 0
    return max(0, mp - act)


_TORSOS = (Location.CT, Location.LT, Location.RT)


def jump_mp_in_water(u: Unit, board=None) -> int:
    """``Mek.getJumpMP`` with its submerged-jets rule (Mek.java:1100-1106,
    not switched off by ``BV_CALCULATION``): a mek below the surface
    (elevation < 0: in water and not on a bridge deck, ``Board
    .on_bridge_deck``) of depth 2 or more has no jump MP, in depth 1 only its
    working torso jets (``torsoJumpJets``); ``Unit.jump_mp`` elsewhere or
    without a board. Java's ``getAnyTypeMaxJumpMP`` (the heat map's move
    weight) reads the same."""
    jump = u.jump_mp
    if board is None or not jump or u.x < 0:
        return jump
    depth = board.water_depth(u.x, u.y)
    if depth <= 0 or board.on_bridge_deck(u.x, u.y):
        return jump
    if depth > 1:
        return 0
    return min(jump, sum(u.jump_jets_remaining.get(loc, 0) for loc in _TORSOS))


def bv_run_mp(u: Unit) -> int:
    walk = bv_walk_mp(u)
    if u.legs_destroyed:
        return walk
    return int(walk * 1.5) + (walk % 2)


def _has_case(u: Unit, loc: Location) -> bool:
    return any(e.name == "CASE" and e.location == loc for e in u.template.equipment)


def _explosive_penalty(u: Unit, loc: Location) -> bool:
    """``MekBVCalculator.hasExplosiveEquipmentPenalty`` (biped, no CASE II)."""
    if loc in _ARMS:
        return not _has_case(u, loc) and _explosive_penalty(u, _ARM_TRANSFER[loc])
    if loc in (Location.RT, Location.LT):
        return not _has_case(u, loc) or u.template.engine_side_slots >= 3
    return True


def _ams_index(u: Unit) -> int:
    return next(j for j, e in enumerate(u.template.equipment) if e.name == "AMS")


def _usable_shots(u: Unit, i: int) -> int:
    """``Mounted.getUsableShotsLeft``: 0 once the bin is destroyed (hit, or its
    location lost)."""
    ab = u.template.ammo[i]
    if u.ammo_slot_hit[i] or u.loc_destroyed[ab.location]:
        return 0
    return u.ammo_remaining[i]


def _weapon_working(u: Unit, i: int) -> bool:
    """``countAsOffensiveWeapon``: not ``isInoperable()`` (destroyed or missing:
    its location lost) and not ``isHit()``."""
    w = u.template.weapons[i]
    return not u.weapon_destroyed[i] and not u.loc_destroyed[w.location]


def current_bv(u: Unit, board=None) -> int:
    """Java ``calculateBV(false, false)`` of the unit in its current state
    (on *board*: its jump MP in water, ``jump_mp_in_water``)."""
    t = u.template
    if u.destroyed:
        return 0
    # --- defensive ---
    armor = internal = 0
    for loc in Location:
        if u.loc_destroyed[loc]:
            continue
        f, r, i = u.armor[loc]
        armor += max(f, 0) + max(r, 0)
        internal += max(i, 0)
    dv = armor * 2.5
    dv += internal * 1.5 * _ENGINE_FACTOR[t.engine_side_slots]
    dv += t.tonnage * _GYRO_FACTOR
    ams_ammo = sum(AMMO_BV["AMS"] for i, ab in enumerate(t.ammo)
                   if ab.weapon_name == "AMS" and _usable_shots(u, i) > 0)
    # countsAsDefensiveEquipment (BVCalculator.java:505): ``isDestroyed()``
    # only (a missing mount of a blown-off location still counts)
    if t.has_ams and not u.equipment_mount_destroyed[_ams_index(u)]:
        dv += AMS_BV
        if ams_ammo > 0:
            dv += min(AMS_BV, ams_ammo)
    for i, ab in enumerate(t.ammo):
        if _usable_shots(u, i) > 0 and _explosive_penalty(u, ab.location):
            dv -= 15
    dv = max(dv, 1.0)
    run, jump = bv_run_mp(u), jump_mp_in_water(u, board)
    dv *= 1 + max(_tmm(run, False), _tmm(jump, True)) / 10.0
    # --- offensive ---
    recs = []
    for i, w in enumerate(t.weapons):
        if _weapon_working(u, i):
            bv, heat = WEAPON_BV[w.name]
            recs.append((bv, heat))
    # HeatTrackingBVCalculator.heatSorter (stable): heat 0 first, then BV
    # descending, equal BV by heat ascending
    import functools

    def cmp(a, b):
        if a[1] == 0 and b[1] > 0:
            return -1
        if a[1] > 0 and b[1] == 0:
            return 1
        if a[1] == 0 and b[1] == 0:
            return 0
        if a[0] == b[0]:
            return (a[1] > b[1]) - (a[1] < b[1])
        return (b[0] > a[0]) - (b[0] < a[0])
    recs.sort(key=functools.cmp_to_key(cmp))
    move_heat = _RUN_HEAT
    if jump > 0 and max(3, jump) > _RUN_HEAT:
        move_heat = max(3, jump)
    efficiency = 6 + u.heat_capacity - move_heat - 5 * u.engine_hits
    ov = 0.0
    exceeded = efficiency <= 0
    heat_sum = 0.0
    for bv, heat in recs:
        heat_sum += heat
        ov += bv / 2 if exceeded else bv
        if heat_sum >= efficiency:
            exceeded = True
    # ammo, capped by the working weapons it feeds (keys in ammo order)
    ammo: dict[str, float] = {}
    for i, ab in enumerate(t.ammo):
        if ab.weapon_name != "AMS" and _usable_shots(u, i) > 0:
            ammo[ab.weapon_name] = ammo.get(ab.weapon_name, 0.0) + AMMO_BV[ab.weapon_name]
    feeds: dict[str, float] = {}
    # assembleAmmo (BVCalculator.java:1202) skips a weapon only if
    # ``isDestroyed()``: hit by a critical or lost with a location destroyed
    # by damage, not one missing with a blown-off limb
    for i, w in enumerate(t.weapons):
        if not u.weapon_mount_destroyed[i] and w.name in AMMO_BV:
            feeds[w.name] = feeds.get(w.name, 0.0) + WEAPON_BV[w.name][0]
    for k, v in ammo.items():
        if k in feeds:
            ov += min(v, feeds[k])
    for j, e in enumerate(t.equipment):
        # processOffensiveEquipment (BVCalculator.java:977): ``misc.isDestroyed()`` only
        if e.name in OFFENSIVE_EQUIPMENT_BV and not u.equipment_mount_destroyed[j]:
            ov += OFFENSIVE_EQUIPMENT_BV[e.name]
    ov += t.tonnage
    speed_mp = run + _jround(jump / 2.0)
    ov *= round_hundredths(math.pow(1 + (speed_mp - 5) / 10.0, 1.2))
    base = dv + ov
    if t.cockpit_modifier:              # small cockpit
        base *= 0.95
    return _jround(_jround(base))


def round_hundredths(v: float) -> float:
    """``Math.round(v * 100.0) / 100.0``."""
    return _jround(v * 100.0) / 100.0
