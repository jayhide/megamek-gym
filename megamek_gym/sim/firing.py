"""Weapon firing resolution: to-hit, hit location, damage, criticals."""

from __future__ import annotations

import math
import random
import struct
from typing import TYPE_CHECKING, NamedTuple

from megamek_gym.reward import in_firing_arc_with_twist
from megamek_gym.sim.board import Board
from megamek_gym.sim.breach import WET, breach_check, on_breached_slot_hit, on_location_destroyed
from megamek_gym.sim.crew import auto_eject, damage_crew
from megamek_gym.sim.los import LosTable, _degree, divided_left_better, java_los, los_in_building
from megamek_gym.sim.elevation import in_building, settle, unit_elevation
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

    Java ``Compute.getTargetMovementModifier``, Total Warfare branch
    (Compute.java:3243-3255): 0-2 hexes 0, 3-4 1, 5-6 2, 7-9 3, 10-17 4,
    18-24 5, 25+ 6; +1 when the target jumped (:3262-3263). No supported unit
    moves 18 hexes (the 18-24 / 25+ rows were missing until T-073).
    """
    if hexes_moved <= 2:
        tmm = 0
    elif hexes_moved <= 4:
        tmm = 1
    elif hexes_moved <= 6:
        tmm = 2
    elif hexes_moved <= 9:
        tmm = 3
    elif hexes_moved <= 17:
        tmm = 4
    elif hexes_moved <= 24:
        tmm = 5
    else:
        tmm = 6
    if is_jump:
        tmm += 1
    return tmm


def target_movement_type_modifier(movement_type: str) -> int:
    """The target's movement-type terms of Java's
    ``Compute.getTargetMovementModifier(Game, int)`` (Compute.java:3192-3201):
    "target skidded" +2, on top of the modifier for the hexes moved before the
    skid (``delta_distance``); "target sprinted" -1 (TacOps). Checked against
    Java's stored to-hit descriptions in ``tests/test_to_hit_java.py``."""
    if movement_type == "skid":
        return 2
    if movement_type == "sprint":
        return -1
    return 0


def compute_to_hit(attacker: Unit, target: Unit, weapon: WeaponData,
                   board: Board, los_table: LosTable,
                   twisted_facing: int | None = None,
                   arms_flipped: bool = False,
                   check_arc: bool = True) -> int | None:
    """Compute the to-hit target number (2d6 >=).

    Returns None if the shot is impossible.

    Args:
        twisted_facing: If provided, use this as the committed torso twist
            facing (with max_twist=0) for upper-body weapons. Leg weapons
            always use attacker.facing. If None, each weapon independently
            tries all possible twists, and flipped arms when the unit can flip
            them (what the unit could do, not what a plan commits to).
        arms_flipped: With ``twisted_facing``: the arms are flipped, so arm
            weapons fire into the rear arc of the torso facing instead of their
            own arc (Java Mek.getWeaponArc with getArmsFlipped()).
        check_arc: False skips the firing-arc test (``twisted_facing`` /
            ``arms_flipped`` are then unused). Nothing else here reads the
            facing, so the result is the number every facing in arc gets: the
            plan search (``_best_plan_for_facing``) computes it once per weapon
            and tests the arc per facing with ``_committed_arc_ok``.
    """
    if attacker.destroyed or target.destroyed:
        return None
    if not attacker.deployed or not target.deployed:
        return None
    if attacker.movement_type == "sprint":
        return None  # Cannot fire after sprinting (TacOps)

    # Java's distance (ComputeToHit.java:499, Compute.getRangeMods :1484):
    # inside one building the elevation difference adds to the range
    dist = effective_distance(attacker, target, board)

    # Range check
    if dist > weapon.long_range:
        return None
    if dist < weapon.min_range:
        # Min range penalty (not impossible, but penalized)
        pass

    # LOS check: drawn between the units' own heights (prone, in water, on a
    # bridge deck; Java LosEffects.calculateLOS)
    has_los, terrain_mod, line_cover = unit_fire_los(attacker, target, board, los_table)
    if not has_los:
        return None

    # Firing arc check (with torso twist and arm flip)
    if not check_arc:
        pass
    elif twisted_facing is not None:
        bearing = board.hex_bearing(attacker.x, attacker.y, target.x, target.y)
        if not _committed_arc_ok(attacker, weapon, bearing, twisted_facing, arms_flipped):
            return None
    else:
        bearing = board.hex_bearing(attacker.x, attacker.y, target.x, target.y)
        if not in_firing_arc_with_twist(attacker.facing, int(weapon.location), bearing,
                                         max_twist=max_torso_twist(attacker)):
            if not (weapon.location in (Location.RA, Location.LA)
                    and can_flip_arms(attacker)
                    and any(_in_weapon_arc((attacker.facing + tw) % 6, weapon.location,
                                           bearing, True)
                            for tw in range(-max_torso_twist(attacker),
                                            max_torso_twist(attacker) + 1))):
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

    # Min range penalty: (min range - distance) + 1 at or inside the minimum range
    # (Java Compute.getRangeMods: "distance <= minRange"), so +1 at exactly the
    # minimum range.
    if weapon.min_range > 0 and dist <= weapon.min_range:
        tn += weapon.min_range - dist + 1

    # Attacker movement modifier (sprint cannot fire — caught above)
    if attacker.movement_type == "jump":
        tn += 3  # Java: standard attacker jumped = +3 (Compute.java:2820)
    elif attacker.movement_type == "skid":
        tn += 3  # "attacker ran and skidded" (Compute.java:2812-2813)
    elif attacker.movement_type == "run":
        tn += 2
    elif attacker.movement_type == "walk":
        tn += 1

    # Target movement modifier (TMM)
    tn += target_movement_modifier(target.moved_hexes,
                                   is_jump=(target.movement_type == "jump"))
    tn += target_movement_type_modifier(target.movement_type)

    # Heat modifier
    tn += attacker.gunnery_modifier

    # Terrain modifier (intervening and target-hex woods)
    tn += terrain_mod

    # Partial cover modifier: one +1 whatever gives the cover (Total Warfare,
    # ``LosEffects.partialCoverModifier`` = 1, LosEffects.java:1176-1186):
    # the line's (an intervening hex next to a standing target as high as its
    # top, LosEffects.java:1486-1497), the short building the target stands
    # in (ComputeToHit.java:694-709: appended only if the modifier rose, so
    # not on top of the line's), or the depth-1 water it stands in
    # (ComputeTerrainMods.java:256-260, 293-295: only when the line gave
    # none; ``water_cover_plus``).
    if (line_cover
            or (board.has_any_building and short_building_cover(target, board))
            or water_cover_plus(attacker, target, weapon, board)):
        tn += 1

    # "target in a building hex": attacker and target inside the same
    # building (Compute.getTargetTerrainModifier, Compute.java:3135-3138,
    # with ComputeToHit's isInSameBuilding, ComputeToHit.java:329)
    if board.has_any_building and in_same_building(attacker, target, board):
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

    # No floor (docs/experiments/2026-12-16-tohit-floor-and-missing-sinks.md):
    # Java's ToHitData carries the sum as it is (TargetRoll.getValue,
    # TargetRoll.java:103-105) and reports it (0, -2); the dice are still
    # rolled and a roll >= the number hits (WeaponHandler.java:1036), so
    # anything below 3 always hits, and Princess's odds are
    # Compute.oddsAbove(n <= 2) = 100 (Compute.java:426-428).
    return tn


def determine_hit_side(attacker: Unit, target: Unit, board: Board) -> str:
    """Which hit table an attack from ``attacker`` uses on ``target``.

    Port of Java ``Entity.sideTable`` for a mek: with ``fa`` the direction the
    attack comes from, in degrees off the target's facing, the rear table is
    the 60 degrees behind it (150 < fa < 210), the right and left tables the 60
    degrees either side of that ((90, 150] and [210, 270)) and the front table
    the remaining 180. Exactly on a boundary (always a line that runs between
    two hexes) the defender chooses the side the line is drawn on
    (``los.divided_left_better``).
    """
    if (attacker.x, attacker.y) == (target.x, target.y):
        return "front"
    fa = (_degree(target.x, target.y, attacker.x, attacker.y)
          + (6 - target.facing) * 60) % 360
    left_better = 2
    if fa % 30 == 0:
        left_better = divided_left_better(board, attacker.x, attacker.y,
                                          target.x, target.y,
                                          unit_elevation(target, board))
    if fa == 90 and left_better == 1:
        return "right"
    if (fa == 150 and left_better == 1) or (fa == 210 and left_better == 0):
        return "rear"
    if fa == 270 and left_better == 0:
        return "left"
    if 90 < fa <= 150:
        return "right"
    if 150 < fa < 210:
        return "rear"
    if 210 <= fa < 270:
        return "left"
    return "front"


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


def _committed_arc_ok(attacker: Unit, weapon: WeaponData, bearing: float,
                      twisted_facing: int, arms_flipped: bool) -> bool:
    """``compute_to_hit``'s arc test for a committed twist: leg weapons fire
    along the primary facing, the others along ``twisted_facing``."""
    arc_facing = (attacker.facing if weapon.location in (Location.RL, Location.LL)
                  else twisted_facing)
    return _in_weapon_arc(arc_facing, weapon.location, bearing, arms_flipped)


def _in_weapon_arc(facing: int, location: Location, bearing: float,
                   arms_flipped: bool) -> bool:
    """Arc test for one committed facing. Flipped arms cover the rear arc
    (Java FacingArc.ARC_REAR: strictly between 120 and 240 degrees off the facing)."""
    if arms_flipped and location in (Location.RA, Location.LA):
        return 120 < (round(bearing) - facing * 60) % 360 < 240
    return in_firing_arc_with_twist(facing, int(location), bearing, max_twist=0)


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


# Java Compute.oddsAbove: P(2d6 >= n) in percent, as the table Java carries
# (truncated to a decimal, e.g. 8.3 for 3/36 and 41.6 for 15/36).
_ODDS_ABOVE = (100.0, 100.0, 100.0, 97.2, 91.6, 83.3, 72.2, 58.3, 41.6, 27.7, 16.6, 8.3, 2.78)


def to_hit_probability(tn: int) -> float:
    """P(2d6 >= tn) as Princess computes it: Java ``Compute.oddsAbove(tn) / 100``.

    Not the exact fraction: Java's table is truncated (58.3 %, 8.3 %, ...), and
    plan utilities are compared on these values.
    """
    if tn <= 2:
        return 1.0
    if tn > 12:
        return 0.0
    return _ODDS_ABOVE[tn] / 100


def ammo_conservation_threshold(shots_left: int | None) -> float:
    """Minimum to-hit probability at which Princess fires a weapon.

    ``shots_left`` is the weapon's share of the pooled rounds of every bin that
    feeds it (``conservation_shots``; None for energy weapons). Port of ``Princess.calcAmmoConservation``: the
    floor rises as the bins drain, so with normal aggression she will not spend
    one of her last 3 rounds on a TN-12 shot or her last round on a TN-11 shot.
    A shot is fired only when its probability is strictly above the threshold.
    """
    if shots_left is None:
        return _NON_AMMO_TO_HIT_THRESHOLD
    a = _AGGRESSION_INDEX
    return max(0.01, 0.6 / ((8 * a) + 4)
               + 4.0 / (4 * (shots_left * shots_left) * (a + 2) + (4 / (a + 1))))


def conservation_shots(attacker: Unit, weapon_idx: int) -> int | None:
    """The round count Princess's ammunition conservation rates a weapon at
    (None for an energy weapon): the pooled usable rounds of every bin that
    feeds it, split among the launchers that draw on them, rounded up
    (``Princess.calcAmmoConservation``, Princess.java:2263-2274, with
    ``countLaunchersSharingAmmo`` :2304-2321: every reloadable ammo weapon of
    the unit that fires the type, destroyed or not). The Trebuchet's two SRM 6
    rate 30 shared rounds as 15 each, the Locust's two machine guns 200 as 100.
    Until the merged Java (T-339) each launcher rated the whole pool."""
    pooled = attacker.shots_left_for(weapon_idx)
    if pooled is None:
        return None
    name = attacker.template.weapons[weapon_idx].name
    launchers = sum(w.name == name for w in attacker.template.weapons)
    return -(-pooled // max(1, launchers))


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
# Fire control (Princess AI): port of Java FireControl.getBestFiringPlan
# ---------------------------------------------------------------------------

_OVERHEAT_DISUTILITY = 5.0  # Java's FireControl.OVERHEAT_DISUTILITY
_GROUND_HEAT_BUFFER = 5     # Java's calcHeatTolerance() ground unit buffer
_DAMAGE_UTILITY = 1.0
_CRITICAL_UTILITY = 10.0
_KILL_UTILITY = 50.0
_TARGET_HP_FRACTION_DEALT_UTILITY = -30.0
_COMMANDER_UTILITY = 0.5
# BehaviorSettings.SELF_PRESERVATION_VALUES: default index 5 (15), highest 30.
_PRESERVATION_SCALING = 30.0 / 15.0
_ROLL_TWO = 0.028                    # WeaponFireInfo: "always the chance of rolling a 2"
_EXPECTED_CRITICAL_HIT_COUNT = 0.611  # ProbabilityCalculator
# ProbabilityCalculator hit-location odds by Location index (HD, CT, RT, LT, RA,
# LA, RL, LL). The front table also serves attacks from the rear.
_HIT_PROB_FRONT = (1 / 36, 7 / 36, 5 / 36, 5 / 36, 5 / 36, 5 / 36, 4 / 36, 4 / 36)
_HIT_PROB_RIGHT = (1 / 36, 5 / 36, 7 / 36, 4 / 36, 7 / 36, 3 / 36, 7 / 36, 3 / 36)
_HIT_PROB_LEFT = (1 / 36, 5 / 36, 4 / 36, 7 / 36, 3 / 36, 7 / 36, 3 / 36, 7 / 36)
# Torso twists in the order Java tries them (FireControl.getValidFacingChanges);
# a twist replaces the untwisted plan only when its utility is strictly higher.
_TWIST_ORDER = (1, -1, 2, -2)


class _Shot(NamedTuple):
    """One weapon of a plan (Java WeaponFireInfo)."""
    weapon: int        # index into template.weapons
    heat: int
    prob: float        # probability to hit
    damage: float      # damage on a hit, as Princess estimates it
    criticals: float   # expected criticals
    kill: float        # probability of destroying the head or center torso
    tn: int = 0        # the to-hit number the plan rates the shot at


class FirePlan(NamedTuple):
    """What a unit fires in one firing phase (Java FiringPlan)."""
    weapons: tuple[int, ...] = ()   # weapon indices in firing order
    twist: int = 0                  # torso twist in hex-sides, signed
    flip_arms: bool = False         # arms flipped to the rear arc
    utility: float = 0.0
    heat: int = 0
    expected_damage: float = 0.0


def can_flip_arms(attacker: Unit) -> bool:
    """Java ``MekWithArms.canFlipArms``: no lower-arm or hand actuator in either
    arm, and not prone. Both arms flip together and then fire into the rear arc."""
    return attacker.template.can_flip_arms and not attacker.prone


def prone_arm_blocked(attacker: Unit, declared: list[int] | tuple[int, ...]) -> list[bool]:
    """Per weapon of ``declared`` (the unit's attacks in the order they were
    declared): whether a prone mek cannot fire it because an attack of its own
    declared earlier is in the other arm, fired or not (Java
    ``Compute.getProneMods`` -> ``isFiringFromArmAlready``, Compute.java:
    2582-2586, 2611-2631: it walks ``game.getActions()`` up to this weapon's
    attack; T-934). Only where that list holds the unit's attacks: when the
    server resolves the phase (``declare_fire``) and in a report made after the
    unit declared (``Game._build_firing_report``), never in a fire plan (the
    planning client's list holds none of its own attacks). The roster's meks
    are bipeds with no split weapons; the rest of the prone rule (leg weapons,
    an arm gone) is the weapon's own to-hit (``compute_to_hit``)."""
    if not attacker.prone:
        return [False] * len(declared)
    arms = (Location.RA, Location.LA)
    seen: set[Location] = set()
    out = []
    for wi in declared:
        loc = attacker.template.weapons[wi].location
        out.append(loc in arms and any(a != loc for a in seen))
        if loc in arms:
            seen.add(loc)
    return out


def heat_tolerance(attacker: Unit) -> int:
    """Heat a plan may build before the overheat penalty applies.

    Java ``FireControl.calcHeatTolerance`` (FireControl.java:2508-2557) in the
    firing phase: capacity - ``predictUnavoidableHeat`` + 5, where
    ``predictUnavoidableHeat`` (FireControl.java:2629-2632) is ``getHeat()`` +
    ``heatBuildup`` (this round's movement and stand-up heat,
    ``heat.movement_heat``) + environmental heat (0 at the harness's
    temperature) + stealth heat (none in the roster) + ``getEngineCritHeat()``
    (5 per engine hit, ``heat.engine_crit_heat``); ``predictedMovementHeat`` is
    0 in the firing phase. A double heat sink counts 2 in the capacity. No
    combat-computer quirk or TSM in the roster. Until 2026-12-16 (the pre-merge
    Java) the tolerance was capacity - getHeat() + 5 (T-212).
    """
    from megamek_gym.sim.heat import engine_crit_heat, movement_heat
    unavoidable = attacker.heat + movement_heat(attacker) + engine_crit_heat(attacker)
    return attacker.heat_capacity - unavoidable + _GROUND_HEAT_BUFFER


def _target_potential_damage_multiplier(target: Unit) -> float:
    """Java FireControl.calcTargetPotentialDamageMultiplier.

    The target's "max damage at range 1" (FireControl.getMaxDamageAtRange): the
    sum over its working weapons with ammo of the weapon type's damage — rack
    size for a cluster weapon, nothing for a variable-damage weapon (its type
    damage is the negative DAMAGE_VARIABLE marker), 2 for a loaded AMS.
    """
    dmg = 0.0
    tmpl = target.template
    for i, w in enumerate(tmpl.weapons):
        # weapon.isCrippled() (FireControl.java:2771): destroyed, breached, dry
        if target.weapon_inoperable(i):
            continue
        if w.damage_short > 0:
            continue
        dmg += w.cluster_size if w.is_cluster else w.damage
    if (tmpl.has_ams and not target.ams_destroyed
            and not target.loc_destroyed[tmpl.ams_location]
            and not target.loc_breached(tmpl.ams_location) and target.has_ams_ammo()):
        dmg += 2
    if dmg == 0.0:
        return 1.0
    return math.log10(_PRESERVATION_SCALING * dmg + 10)


def _damage_direction(attacker: Unit, target: Unit, board: Board) -> int:
    """Direction the damage comes from, as Princess's exact plan sees it.

    Java WeaponFireInfo.calcDamageDirection is (direction from the target to the
    shooter - target facing), but the target state of an exact plan is built by
    ``new EntityState(Targetable)``, whose facing is always 0. So this is the
    absolute hex direction from the target to the shooter (0 north ... 3 south):
    the rear armor is consulted when the shooter is due south of the target,
    whichever way the target faces. Reproduced as is (Java debug log 2026-11-25:
    two Hunchbacks facing each other north-south, the northern one's plan counts
    the southern one's torsos by their rear armor).
    """
    return java_hex_direction(target.x, target.y, attacker.x, attacker.y)


_X_CONST = math.tan(math.pi / 6.0)   # Java IdealHex.X_CONST
_HEX_SIDE = math.pi / 3.0            # Java Coords.HEX_SIDE


# fdlibm s_atan.c coefficients (Java's StrictMath.atan, FdLibm.Atan; Math.atan
# delegates to it, Math.java "atan": StrictMath.atan)
_ATANHI = (4.63647609000806093515e-01, 7.85398163397448278999e-01,
           9.82793723247329054082e-01, 1.57079632679489655800e+00)
_ATANLO = (2.26987774529616870924e-17, 3.06161699786838301793e-17,
           1.39033110312309984516e-17, 6.12323399573676603587e-17)
_AT = (3.33333333333329318027e-01, -1.99999999998764832476e-01,
       1.42857142725034663711e-01, -1.11111104054623557880e-01,
       9.09088713343650656196e-02, -7.69187620504482999495e-02,
       6.66107313738753120669e-02, -5.83357013379057348645e-02,
       4.97687799461593236017e-02, -3.65315727442169155270e-02,
       1.62858201153657823623e-02)


def java_atan(x: float) -> float:
    """Java's ``Math.atan``: fdlibm's ``atan`` (s_atan.c), step for step.

    The platform's ``math.atan`` (glibc) is correctly rounded and fdlibm is
    not: at tan(pi/6) - 1 ulp, the quotient of the hex-direction formula two
    columns and three rows (or one and two half rows) apart, glibc returns
    0.5235987755982988 and Java 0.5235987755982987, which decides
    ``Math.round(radian / HEX_SIDE)`` between directions 1 and 0 (verified
    with OpenJDK 17, ``Coords.direction`` on megamek ``ce1c938d5f``).
    """
    if x != x:
        return x + x
    hx = struct.unpack("<q", struct.pack("<d", x))[0] >> 32
    ix = hx & 0x7FFFFFFF
    if ix >= 0x44100000:                       # |x| >= 2^66
        return _ATANHI[3] + _ATANLO[3] if hx > 0 else -_ATANHI[3] - _ATANLO[3]
    if ix < 0x3FDC0000:                        # |x| < 0.4375
        if ix < 0x3E200000:                    # |x| < 2^-29
            return x
        i = -1
    else:
        x = abs(x)
        if ix < 0x3FF30000:                    # |x| < 1.1875
            if ix < 0x3FE60000:                # 7/16 <= |x| < 11/16
                i, x = 0, (2.0 * x - 1.0) / (2.0 + x)
            else:                              # 11/16 <= |x| < 19/16
                i, x = 1, (x - 1.0) / (x + 1.0)
        elif ix < 0x40038000:                  # |x| < 2.4375
            i, x = 2, (x - 1.5) / (1.0 + 1.5 * x)
        else:                                  # 2.4375 <= |x| < 2^66
            i, x = 3, -1.0 / x
    z = x * x
    w = z * z
    s1 = z * (_AT[0] + w * (_AT[2] + w * (_AT[4] + w * (_AT[6] + w * (_AT[8] + w * _AT[10])))))
    s2 = w * (_AT[1] + w * (_AT[3] + w * (_AT[5] + w * (_AT[7] + w * _AT[9]))))
    if i < 0:
        return x - x * (s1 + s2)
    z = _ATANHI[i] - ((x * (s1 + s2) - _ATANLO[i]) - x)
    return -z if hx < 0 else z


def java_hex_direction(x1: int, y1: int, x2: int, y2: int) -> int:
    """Java ``Coords.direction``: hex direction (0-5) from (x1, y1) to (x2, y2).

    Same floating-point steps as Java (IdealHex centers, ``Coords.radian``,
    ``Math.round``), because the targets that matter sit exactly between two
    directions (e.g. two hexes away, one column over: 210 degrees) and the
    result there is decided by the last bit of the arctangent: Java's
    ``Math.atan`` is fdlibm's (``java_atan``), not the platform's.
    """
    cx1 = x1 * _X_CONST * 3 + _X_CONST * 2
    cy1 = y1 * 2 + (1 if x1 % 2 else 0) + 1
    cx2 = x2 * _X_CONST * 3 + _X_CONST * 2
    cy2 = y2 * 2 + (1 if x2 % 2 else 0) + 1
    if cy1 == cy2:
        r = math.pi / 2 if cx1 < cx2 else math.pi * 1.5
    else:
        r = java_atan((cx2 - cx1) / (cy1 - cy2))
        if cy1 < cy2:
            r = math.fmod(r + math.pi, math.pi * 2)
        if r < 0:
            r += math.pi * 2
    return math.floor(r / _HEX_SIDE + 0.5) % 6


_INNER_LOCATION = {
    Location.RA: Location.RT, Location.LA: Location.LT,
    Location.RL: Location.RT, Location.LL: Location.LT,
    Location.RT: Location.CT, Location.LT: Location.CT,
}


def _criticals_and_kill(target: Unit, damage: float, prob: float,
                        direction: int) -> tuple[float, float]:
    """Expected criticals and kill probability of one shot against a mek
    (Java ``WeaponFireInfo.initDamage``, WeaponFireInfo.java:1158-1242): the
    chance of a 2, then per hit location (a destroyed one passes inward, a
    missing head re-rolls) a full critical chance when the damage on a hit
    destroys the location, a kill when that location is the head or center
    torso, and 0.611 criticals when it breaches the armor. The damage on a hit
    is compared, not the expected damage (``getDamageOnHit() >=`` / ``>``,
    :1230, :1239; the pre-merge Java compared P(hit) x damage with ``>``,
    T-339)."""
    criticals = _ROLL_TWO * _EXPECTED_CRITICAL_HIT_COUNT * prob
    kill = 0.0
    table = (_HIT_PROB_RIGHT if direction == 2
             else _HIT_PROB_LEFT if direction == 4 else _HIT_PROB_FRONT)
    rear = direction == 3
    headless_odds = 0.0
    for i in range(8):
        loc = Location(i)
        while target.loc_destroyed[loc] and loc != Location.CT:
            if loc == Location.HD:
                headless_odds = table[Location.HD]
                break
            loc = _INNER_LOCATION[loc]
        p_loc = table[loc]
        p_loc += p_loc * headless_odds
        front_a, rear_a, internal = target.armor[loc]
        has_rear = target.template.armor[loc][1] > 0
        armor = max(0, rear_a if (rear and has_rear) else front_a)
        internal = max(0, internal)
        if damage >= armor + internal:
            criticals += p_loc * prob
            if loc in (Location.CT, Location.HD):
                kill += p_loc * prob
        elif damage > armor:
            criticals += p_loc * prob * _EXPECTED_CRITICAL_HIT_COUNT
    return criticals, kill


def _make_shot(attacker: Unit, target: Unit, wi: int, board: Board,
               los_table: LosTable, facing: int, flipped: bool,
               dist: int, direction: int) -> _Shot | None:
    """Java WeaponFireInfo.initDamage for one weapon, or None when the shot is
    not added to the full plan (FireControl.getFullFiringPlan).

    The to-hit number is the real one: the fire phase builds every shot with
    ``guess=false`` (FireControl.java:2416-2423), and ``initDamage`` then takes
    ``calcRealToHit`` (WeaponFireInfo.java:1084-1085), the server's
    ComputeToHit, submerged-weapon branch included. Only the path ranker's
    GUESS plans use ``guessToHitModifierForWeapon`` (FireControl.java:1035-1049),
    and the harness's ranker (RLPrincess.useQuickDamageEstimate) uses none."""
    w = attacker.template.weapons[wi]
    bearing = board.hex_bearing(attacker.x, attacker.y, target.x, target.y)
    if not _committed_arc_ok(attacker, w, bearing, facing, flipped):
        return None
    return _make_base_shot(attacker, target, wi, board, los_table, dist, direction)


def _make_base_shot(attacker: Unit, target: Unit, wi: int, board: Board,
                    los_table: LosTable, dist: int, direction: int) -> _Shot | None:
    """``_make_shot`` without the arc test: the shot every torso facing and arm
    flip that has the weapon in arc rates (``compute_to_hit(check_arc=False)``;
    nothing after the arc test reads the facing)."""
    w = attacker.template.weapons[wi]
    tn = compute_to_hit(attacker, target, w, board, los_table, check_arc=False)
    if tn is None:
        return None
    prob = to_hit_probability(tn)
    # Ammo conservation (and "needs a 12 or lower" for energy weapons): only a
    # shot whose hit probability is above the weapon's threshold is added.
    if prob <= ammo_conservation_threshold(conservation_shots(attacker, wi)):
        return None
    # Damage on a hit: a cluster weapon counts the missiles of the 7 row of the
    # cluster table (4 of an SRM 6, 3 of an SRM 4), one point each.
    if w.is_cluster:
        damage = float(cluster_hits(7, w.cluster_size))
    else:
        damage = float(weapon_damage_at_range(w, dist))
    expected = prob * damage
    if expected <= 0.0:
        return None

    criticals, kill = _criticals_and_kill(target, damage, prob, direction)
    return _Shot(wi, w.heat, prob, damage, criticals, kill, tn)


def _plan_utility(shots: list[_Shot], tolerance: int, potential_mult: float,
                  target_hp: int) -> float:
    """Java FireControl.calculateUtility for a 1v1 enemy mek.

    The single enemy is the "commander" (highest initiative bonus among the
    enemies: FireControl.isCommander), so the modifier is 1.5. No damage has been
    assigned to the target by other units.
    """
    heat = sum(s.heat for s in shots)
    overheat = max(0, heat - tolerance)
    expected = sum(s.damage * s.prob for s in shots)
    criticals = sum(s.criticals for s in shots)
    survive = 1.0
    for s in shots:
        survive *= 1 - s.kill
    utility = (_DAMAGE_UTILITY * expected + _CRITICAL_UTILITY * criticals
               + _KILL_UTILITY * (1 - survive))
    utility *= potential_mult
    fraction = expected / target_hp if target_hp > 0 else math.inf
    if fraction >= 0.5:
        utility += _TARGET_HP_FRACTION_DEALT_UTILITY * fraction
    utility *= 1 + _COMMANDER_UTILITY
    utility -= _OVERHEAT_DISUTILITY * overheat
    return utility


def _best_plan_for_facing(attacker: Unit, target: Unit, board: Board,
                          los_table: LosTable, facing: int, tolerance: int,
                          potential_mult: float, target_hp: int, dist: int,
                          direction: int, bearing: float | None = None,
                          base_shots: dict | None = None,
                          plan_memo: dict | None = None,
                          ) -> tuple[list[_Shot], bool, float]:
    """Java FireControl.getBestFiringPlan for one torso facing.

    Returns (shots in plan order, flip_arms, utility). ``base_shots`` (weapon
    index -> ``_make_base_shot``, filled here) shares the arc-free shots between
    the facings and arm flips of one ``best_firing_plan`` call, and
    ``plan_memo`` the heat search's result between the facings whose strike
    (weapons and flip) is the same: the search reads nothing else
    (docs/experiments/2026-12-18-jenner-known-reply-cost.md).
    """
    if bearing is None:
        bearing = board.hex_bearing(attacker.x, attacker.y, target.x, target.y)
    if base_shots is None:
        base_shots = {}

    def util(shots):
        return _plan_utility(shots, tolerance, potential_mult, target_hp)

    def full_plan(flipped: bool) -> list[_Shot]:
        shots = []
        for wi in attacker.template.weapon_fire_order:
            w = attacker.template.weapons[wi]
            # weapon.canFire() (FireControl.java:762, 1137, 2102): a weapon
            # in a breached location cannot (Mounted.java:1212)
            if (attacker.weapon_destroyed[wi] or attacker.loc_destroyed[w.location]
                    or attacker.weapon_breached(wi)
                    or not attacker.has_ammo_for(wi)):
                continue
            if not _committed_arc_ok(attacker, w, bearing, facing, flipped):
                continue
            if wi in base_shots:
                shot = base_shots[wi]
            else:
                shot = base_shots[wi] = _make_base_shot(attacker, target, wi, board,
                                                        los_table, dist, direction)
            if shot is not None:
                shots.append(shot)
        return shots

    # Alpha strike, or the arms-flipped "beta strike" when its utility is higher.
    alpha, flip = full_plan(False), False
    if can_flip_arms(attacker):
        beta = full_plan(True)
        if util(beta) > util(alpha):
            alpha, flip = beta, True
    memo_key = (tuple(s.weapon for s in alpha), flip)
    if plan_memo is not None and memo_key in plan_memo:
        return plan_memo[memo_key]

    # calcFiringPlansUnderHeat: the best plan for every heat level up to the
    # alpha strike's. Each entry is (shots, weapon set, flip flag, utility); a
    # level that only carries the level below forward is a fresh plan and drops
    # the flip flag, as in Java.
    max_heat = max(0, sum(s.heat for s in alpha))
    zero = [s for s in alpha if s.heat == 0]
    best = [(zero, frozenset(s.weapon for s in zero), flip, util(zero))]
    nonzero = [s for s in alpha if s.heat != 0]
    for level in range(1, max_heat + 1):
        cur, cur_set, _, cur_util = best[level - 1]
        cur_flip = False
        for shot in nonzero:
            left = level - shot.heat
            if left < 0 or shot.weapon in best[left][1]:
                continue
            test = best[left][0] + [shot]
            test_util = util(test)
            if test_util > cur_util:
                cur, cur_set, cur_flip, cur_util = (
                    test, best[left][1] | {shot.weapon}, flip, test_util)
        best.append((cur, cur_set, cur_flip, cur_util))

    # getBestFiringPlanUnderHeat: the first heat level with the highest utility,
    # and it has to beat the empty plan.
    chosen, chosen_flip, chosen_util = [], False, util([])
    for shots, _, plan_flip, u in best:
        if chosen_util < u:
            chosen, chosen_flip, chosen_util = shots, plan_flip, u
    if plan_memo is not None:
        plan_memo[memo_key] = (chosen, chosen_flip, chosen_util)
    return chosen, chosen_flip, chosen_util


def best_firing_plan(attacker: Unit, target: Unit,
                     board: Board, los_table: LosTable) -> FirePlan:
    """The plan Princess's fire control picks against one target.

    Port of Java ``FireControl.determineBestFiringPlan`` (exact calculation):
    for the untwisted torso and each legal twist, the best plan under heat
    (``_best_plan_for_facing``); a twist is taken only when its plan's utility is
    strictly higher. Used for the RL unit and the sim Princess alike. An empty
    plan (no weapons) means the unit does not fire.
    """
    # an unconscious pilot cannot fire (ComputeToHitIsImpossible.java:245)
    if (attacker.destroyed or target.destroyed or attacker.shutdown
            or not attacker.crew_active
            or attacker.sensor_hits >= 2 or attacker.movement_type == "sprint"):
        return FirePlan()
    tolerance = heat_tolerance(attacker)
    potential_mult = _target_potential_damage_multiplier(target)
    target_hp = sum(max(0, a[0]) + max(0, a[1]) + max(0, a[2]) for a in target.armor)
    dist = board.hex_distance(attacker.x, attacker.y, target.x, target.y)
    direction = _damage_direction(attacker, target, board)
    bearing = board.hex_bearing(attacker.x, attacker.y, target.x, target.y)
    base_shots: dict[int, _Shot | None] = {}
    plan_memo: dict = {}

    def plan_for(twist: int):
        return _best_plan_for_facing(
            attacker, target, board, los_table, (attacker.facing + twist) % 6,
            tolerance, potential_mult, target_hp, dist, direction, bearing, base_shots, plan_memo)

    shots, flip, utility = plan_for(0)
    twist = 0
    # No twist for a mek that fell this round, even if it is standing again
    # (FireControl.getValidFacingChanges: "!shooter.hasFallen()").
    max_tw = 0 if attacker.fell else max_torso_twist(attacker)
    for tw in _TWIST_ORDER:
        if abs(tw) > max_tw:
            continue
        t_shots, t_flip, t_utility = plan_for(tw)
        if t_utility > utility:
            shots, flip, utility, twist = t_shots, t_flip, t_utility, tw

    expected = sum(s.damage * s.prob for s in shots)
    if not shots or expected <= 0:
        return FirePlan()
    shots = _load_ammo(attacker, target, shots, board, los_table)
    expected = sum(s.damage * s.prob for s in shots)
    if not shots or expected <= 0:
        return FirePlan()
    # FiringPlan.sortPlan: stable, by the weapon type's damage, highest first
    # (per-missile damage for a cluster weapon, the negative "variable" marker
    # for a variable-damage weapon).
    def sort_damage(s: _Shot) -> float:
        w = attacker.template.weapons[s.weapon]
        return -3.0 if w.damage_short > 0 else float(w.damage)
    ordered = sorted(shots, key=lambda s: -sort_damage(s))
    return FirePlan(
        weapons=tuple(s.weapon for s in ordered), twist=twist, flip_arms=flip,
        utility=utility, heat=sum(s.heat for s in shots), expected_damage=expected,
    )


def _load_ammo(attacker: Unit, target: Unit, shots: list[_Shot], board: Board,
               los_table: LosTable) -> list[_Shot]:
    """Java ``FireControl.loadAmmo`` / ``chooseAmmo`` (FireControl.java:3520-3588,
    3603-3642) on the plan in its unsorted order. Each ammo weapon takes one
    round (``shotsPerAttack``: no Ultra or rotary weapon in the roster):

    - from its planned bin, the first bin of its type with a round left (the
      exact plan, ``getFullFiringPlan``, rates every ammo weapon on
      ``Entity.getAmmo(weapon)``, FireControl.java:2417-2419, Entity.java:
      5567-5581, ``isAmmoUsable``; ``getPreferredAmmo`` returns the same bin
      for standard ammunition), if that bin still has a round not promised to
      an earlier weapon of the plan. Not the bin the weapon is linked to: that
      one persists across rounds (``loadWeapon``) but only the guess paths
      (:2058, :2207) plan with it (pinned live:
      ``test_val_fire_plan.TestLinkedBinDoesNotDecide``);
    - otherwise from the first other bin of the type with an unpromised round,
      but only if ``toHitWith`` that bin is at most 12 and its hit chance
      clears the weapon's conservation threshold. ``toHitWith`` is the real
      to-hit number on the unit as it stands before its attacks are sent: the
      torso untwisted, the arms not flipped. So a weapon that the plan's twist
      or flip brings into arc and that has to switch bins is dropped;
    - otherwise it is dropped from the plan (``plan.removeAll``).

    The second SRM 6 of a Trebuchet with one round left is dropped; with one
    round in each bin the second SRM 6 is dropped when the plan twists it into
    arc. The pre-merge Java and the sim before T-339 kept every shot (the server
    then fired the weapon from any bin, or not at all)."""
    tmpl = attacker.template
    taken: dict[int, int] = {}
    kept = []

    def left(b: int) -> int:
        if attacker.bin_breached(b):
            return 0
        return attacker.ammo_remaining[b] - taken.get(b, 0)

    for s in shots:
        w = tmpl.weapons[s.weapon]
        bins = [b for b, ab in enumerate(tmpl.ammo) if ab.weapon_name == w.name]
        if not bins:
            kept.append(s)
            continue
        usable = [b for b in bins if attacker.ammo_remaining[b] > 0
                  and not attacker.bin_breached(b)]
        chosen = None
        if usable and left(usable[0]) >= 1:
            chosen = usable[0]
        else:
            tn = compute_to_hit(attacker, target, w, board, los_table,
                                twisted_facing=attacker.facing, arms_flipped=False)
            threshold = ammo_conservation_threshold(conservation_shots(attacker, s.weapon))
            if tn is not None and tn <= 12 and to_hit_probability(tn) > threshold:
                chosen = next((b for b in usable if left(b) >= 1), None)
        if chosen is None:
            continue
        taken[chosen] = taken.get(chosen, 0) + 1
        kept.append(s)
    return kept


# FireControl.MIN_USEFUL_FIRING_DAMAGE (FireControl.java:98)
MIN_USEFUL_FIRING_DAMAGE = 1.0


def spots_instead_of_firing(plan: FirePlan) -> bool:
    """Whether Princess sends a spot action instead of *plan* (T-340;
    Princess.java:2050-2058): ``getSpotAction`` returns one, the plan's
    expected damage is below ``MIN_USEFUL_FIRING_DAMAGE`` and firing would not
    switch on triple-strength myomer (none in the roster). Only a plan with a
    weapon reaches the test (Princess.java:1938: expected damage > 0). Of
    ``getSpotAction``'s refusals (FireControl.java:3189-3264) none applies to a
    mek with such a plan: it is not spotting yet (``Entity.newRound`` clears
    it), it can spot (active, not sprinting or evading: it could not fire
    otherwise), no haywire pod, its expected damage is under 1.0 and its target
    is in sight (the plan's to-hit numbers need the line of sight). Her only
    enemy is the closest one, so the spotted unit is the target.

    Princess only: the RL unit's fire (``PrincessFireProxy``) never spots."""
    return bool(plan.weapons) and plan.expected_damage < MIN_USEFUL_FIRING_DAMAGE


def select_weapons_under_heat(attacker: Unit, target: Unit,
                              board: Board, los_table: LosTable) -> list[int]:
    """Weapon indices of ``best_firing_plan`` (kept for callers that only need
    the set of weapons)."""
    return list(best_firing_plan(attacker, target, board, los_table).weapons)


class DeclaredShot(NamedTuple):
    """One declared weapon attack: to-hit number and roll fixed at declaration;
    ``aimed_loc`` the location of an aimed shot (``aimed_shot_location``)."""
    weapon_index: int
    tn: int
    roll: int
    aimed_loc: Location | None = None


#: Princess.BIG_GUN_MIN_DAMAGE / BIG_GUN_TYPICAL_RANGE (Princess.java:160-165)
_BIG_GUN_MIN_DAMAGE = 10
_BIG_GUN_TYPICAL_RANGE = 5
_TORSOS = (Location.RT, Location.LT, Location.CT)


def can_aim_at_immobile(weapon: WeaponData) -> bool:
    """Java ``Compute.allowAimedShotWith(weapon, AimingMode.IMMOBILE)``
    (Compute.java:7113-7163) for the sim's weapons: one shot per attack and no
    missile ammunition (SRM / LRM / AMS cannot aim); lasers, PPCs, autocannons
    with standard ammunition and machine guns can."""
    return not weapon.is_cluster


def aimed_shot_location(target: Unit, weapons: list[WeaponData], rear: bool) -> Location | None:
    """The location Java's Princess aims at on an immobile mek
    (``Princess.calculateAimedShotLocation``, Princess.java:1748-1860, with
    ``includeHead`` false: a mek shooter never aims at the head). *weapons* are
    the plan's shots that can aim (``can_aim_at_immobile``); None if there are
    none (``getAimedShotLocation``, Princess.java:1652-1690).

    Candidates in order: an arm that mounts a working "big gun" (10+ damage at
    range 5), the right torso (the left if the right is gone), the left torso,
    the center torso, the right leg (the left if the right is gone), the left
    leg; the pick is the first with the least armor (rear armor on a torso for
    a shot from behind), or with less armor + structure than the pick so far,
    and a torso with no armor left ends the search. Against an immobile target
    Java skips the "will the weapons be effective" check (:1834), so a location
    is always chosen while one has structure."""
    if not weapons:
        return None
    ranked: list[Location] = []
    for wi, w in enumerate(target.template.weapons):
        # ``w.isOperable() && isBigGun(w)`` (Princess.java:1783): not
        # destroyed, missing or breached
        if (target.weapon_destroyed[wi] or target.loc_destroyed[w.location]
                or target.weapon_breached(wi)
                or weapon_damage_at_range(w, _BIG_GUN_TYPICAL_RANGE) < _BIG_GUN_MIN_DAMAGE):
            continue
        for arm in (Location.RA, Location.LA):
            if w.location == arm and arm not in ranked and target.armor[arm][2] > 0:
                ranked.append(arm)

    def internal(loc):
        return target.armor[loc][2]

    if internal(Location.RT) > 0:
        ranked.append(Location.RT)
    elif internal(Location.LT) > 0:
        ranked.append(Location.LT)
    if Location.LT not in ranked and internal(Location.LT) > 0:
        ranked.append(Location.LT)
    ranked.append(Location.CT)
    if internal(Location.RL) > 0:
        ranked.append(Location.RL)
    elif internal(Location.LL) > 0:
        ranked.append(Location.LL)
    if Location.LL not in ranked and internal(Location.LL) > 0:
        ranked.append(Location.LL)

    aim, lowest, destruction = None, 2 ** 31 - 1, 0
    for loc in ranked:
        armor = max(target.armor[loc][1 if (rear and loc in _TORSOS) else 0], 0)
        if internal(loc) > 0 and (lowest > armor or destruction > armor + internal(loc)):
            aim, lowest = loc, armor
            destruction = lowest + internal(loc)
        if lowest == 0 and aim in _TORSOS:
            break
    return aim


class Volley:
    """Every weapon attack one unit declared against one target this phase.

    Java builds a ``WeaponHandler`` per declared attack before any of them is
    resolved (``TWGameManager.resolveOnlyWeaponAttacks``): the to-hit number is
    computed, the to-hit dice are rolled and the round of ammunition is spent in
    the handler's constructor, on the state the phase started with. Damage is
    applied afterwards, handler by handler (``handleAttacks``). A ``Volley`` is
    the sim's record of those handlers for one attacker.
    """

    __slots__ = ("attacker", "target", "twist", "flip_arms", "shots", "heat",
                 "arms_fired", "dist", "side", "cover", "ams_shot", "thru", "table",
                 "cover_hex")

    def __init__(self, attacker: Unit, target: Unit, twist: int, flip_arms: bool,
                 dist: int, side: str, cover: bool = False) -> None:
        self.attacker = attacker
        self.target = target
        self.twist = twist
        self.flip_arms = flip_arms
        self.shots: list[DeclaredShot] = []
        self.heat = 0
        self.arms_fired: set[int] = set()   # 0=RA, 1=LA — arms that fire, can't punch
        self.dist = dist
        self.side = side
        # The target has partial cover from this attacker: hits on its legs
        # strike the cover instead
        self.cover = cover
        # Index into ``shots`` of the attack the target's AMS engages (or None)
        self.ams_shot: int | None = None
        # Java's thruBldg of the line (a building id, -1 none): no absorption
        # by the target's building when the line runs through it
        self.thru = -1
        # hit table: "normal" (the side tables), or Java's HIT_ABOVE /
        # HIT_BELOW for a shot inside a building between different heights
        self.table = "normal"
        # the building hex a hit on the partial cover damages (or None)
        self.cover_hex: tuple[int, int] | None = None


def unit_top(unit: Unit, board: Board) -> tuple[int, int]:
    """(absolute height of the unit's top, its height) as Java's line of sight
    draws a mek (``LosEffects.calculateLOS``, LosEffects.java:642-653: hex
    level + ``getElevation()`` + ``Mek.height()``, 1 standing, 0 prone): on a
    roof, inside a building (prone: at the floor), in a basement, on a bridge
    deck, at the bottom of water. (Until scope step B4 a mek on a building
    hex was drawn standing on the hex surface whatever it did; that
    convention, ``legacy_los_height``, is removed.)"""
    h = 0 if unit.prone else 1
    return board._elev[unit.x][unit.y] + unit_elevation(unit, board) + h, h


def unit_los_full(attacker: Unit, target: Unit, board: Board,
                  los_table: LosTable) -> tuple[bool, int, bool, int]:
    """``unit_los`` and Java's ``thruBldg`` (the building id the whole line
    runs through, -1 for none): when both units are inside a building on the
    line's terms (``los.los_in_building``: their tops below the roof) the line
    is Java's ``LosEffects`` with ``thruBldg`` (``los.java_los``; building
    levels and hexes between them, the attacker's building blocking nothing
    while the line stays in it), else ``LosTable.effects`` at both heights."""
    a_abs, a_h = unit_top(attacker, board)
    t_abs, t_h = unit_top(target, board)
    ax, ay, tx, ty = attacker.x, attacker.y, target.x, target.y
    if (board.has_any_building
            and los_in_building(board, ax, ay, a_abs - board._elev[ax][ay])
            and los_in_building(board, tx, ty, t_abs - board._elev[tx][ty])):
        return los_table.effects_inside(ax, ay, a_abs, a_h, tx, ty, t_abs, t_h)
    los, mod, cover = los_table.effects(ax, ay, a_abs, tx, ty, t_abs, t_h > 0)
    return los, mod, cover, -1


def unit_fire_los(attacker: Unit, target: Unit, board: Board,
                  los_table: LosTable) -> tuple[bool, int, bool]:
    """``unit_los`` as Java's to-hit reads the line: on a divided line the
    side Java takes whole, its woods and its cover together
    (``LosTable.fire_effects``, ``LosEffects.losDivided``). Read by
    ``compute_to_hit`` and the hit table (``target_has_partial_cover``), and
    by the observation under ``obs_los_rule`` + ``obs_divided_java``
    (``unit_los`` given a ``los.JavaSideLos``)."""
    a_abs, a_h = unit_top(attacker, board)
    t_abs, t_h = unit_top(target, board)
    ax, ay, tx, ty = attacker.x, attacker.y, target.x, target.y
    if (board.has_any_building
            and los_in_building(board, ax, ay, a_abs - board._elev[ax][ay])
            and los_in_building(board, tx, ty, t_abs - board._elev[tx][ty])):
        return los_table.effects_inside(ax, ay, a_abs, a_h, tx, ty, t_abs, t_h)[:3]
    return los_table.fire_effects(ax, ay, a_abs, a_h, tx, ty, t_abs, t_h)


def unit_los(attacker: Unit, target: Unit, board: Board,
             los_table: LosTable) -> tuple[bool, int, bool]:
    """(line of sight, intervening-terrain modifier, line partial cover) from
    ``attacker`` to ``target`` at their own heights (``unit_top``: prone one
    level lower, in water at the bottom, on a bridge deck, on a roof, inside
    a building; ``unit_los_full``). Given the observation's
    ``los.JavaSideLos`` view (``Game.obs_los_table`` under
    ``obs_divided_java``) the line is ``unit_fire_los``': on a divided line
    the side Java takes whole (T-023); given a table, either side's cover."""
    if getattr(los_table, "java_side", False):
        return unit_fire_los(attacker, target, board, los_table.table)
    return unit_los_full(attacker, target, board, los_table)[:3]


def in_same_building(attacker: Unit, target: Unit, board: Board) -> bool:
    """Java ``Compute.isInSameBuilding`` (Compute.java:6270-6282): both units
    inside a building (``isInBuilding`` at the entity's own elevation, not its
    top: a standing mek on the ground floor of a one-storey building counts)
    and the two hexes of the same building."""
    if not (in_building(attacker, board) and in_building(target, board)):
        return False
    return board._bldg_group[attacker.x][attacker.y] == board._bldg_group[target.x][target.y]


def effective_distance(attacker: Unit, target: Unit, board: Board) -> int:
    """Java ``Compute.effectiveDistance`` (Compute.java:1978-2079) between two
    meks on the ground: the hex distance, plus the difference of their
    elevations (``getElevation``: above their hexes' surfaces) when both are
    inside the same building (:2068-2073, ``isInSameBuilding``). Read by the
    physical range check (PhysicalAttackAction.java:98), Princess's physical
    target loop (PhysicalCalculator.java:288) and a weapon's range
    (``Compute.effectiveWeaponDistance`` -> ``getRangeMods``, Compute.java:
    1484; ``ComputeToHit``'s distance, ComputeToHit.java:499; the handler's
    ``nRange``, WeaponHandler.java:1872)."""
    d = board.hex_distance(attacker.x, attacker.y, target.x, target.y)
    if board.has_any_building and in_same_building(attacker, target, board):
        d += abs(unit_elevation(attacker, board) - unit_elevation(target, board))
    return d


def short_building_cover(target: Unit, board: Board) -> bool:
    """Java ``WeaponAttackAction.targetInShortCoverBuilding``
    (WeaponAttackAction.java:796-817): a building in the target's hex, the
    target a standing mek (``getHeight() > 0``) and its top at roof level
    (``relHeight() == BLDG_ELEV``: elevation one below the building's height
    -- the ground floor of a level-1 building, the top floor of a taller
    one; TW p.171). ``ComputeToHit`` adds it as horizontal partial cover
    whatever the line (ComputeToHit.java:694-709): +1 to hit (not on top of
    the line's), the partial-cover table, the target's own building takes a
    leg hit."""
    x, y = target.x, target.y
    return (not target.prone and board._bldg_cf[x][y] > 0
            and unit_elevation(target, board) + 1 == board._bldg_elev[x][y])


def water_partial_cover(target: Unit, board: Board) -> bool:
    """The water a mek stands in covers its legs (Java
    ``PartialCover.isInPartialWater``, PartialCover.java:83-93, read at
    ComputeTerrainMods.java:256): a water hex of depth exactly 1, the mek's
    top at the surface (``relHeight() == 0``: not on a bridge deck above it)
    and standing (``height() > 0``)."""
    x, y = target.x, target.y
    return (not target.prone and board.water_depth(x, y) == 1
            and unit_top(target, board)[0] == board.elevation(x, y))


def weapon_submerged(attacker: Unit, weapon: WeaponData) -> bool:
    """Java ``underWater`` of a weapon (ComputeToHit.java:340: its location's
    exposure is WET; ``Unit.loc_status``)."""
    st = getattr(attacker, "loc_status", None)
    return bool(st) and st[int(weapon.location)] == WET


def water_cover_plus(attacker: Unit, target: Unit, weapon: WeaponData, board: Board) -> bool:
    """The water's own +1 "target has partial cover (water)"
    (ComputeTerrainMods.java:256-260, 268-295): the target in partial water
    (``water_partial_cover``) and the weapon not submerged (a submerged one
    takes the partial-cover table and no +1). The caller adds it only when
    the line gave no cover (``addWaterPartial``)."""
    return water_partial_cover(target, board) and not weapon_submerged(attacker, weapon)


def partial_cover_plus(attacker: Unit, target: Unit, board: Board, los_table: LosTable,
                       weapon: WeaponData | None = None) -> bool:
    """Whether ``compute_to_hit`` adds the +1 for partial cover (Java's
    "target has partial cover" / "target has partial cover (water)"): the
    line's cover, the short building the target stands in, or the depth-1
    water it stands in (``water_cover_plus``; with no *weapon*, none
    submerged). The observation's value (``obs_los_rule``): the line is
    ``unit_los``', so on a divided line it is Java's side given the
    observation's ``los.JavaSideLos`` (``obs_divided_java``, as
    ``compute_to_hit``), either side's cover given the table (legacy)."""
    if unit_los(attacker, target, board, los_table)[2]:
        return True
    if board.has_any_building and short_building_cover(target, board):
        return True
    if weapon is None:
        return water_partial_cover(target, board)
    return water_cover_plus(attacker, target, weapon, board)


def target_has_partial_cover(attacker: Unit, target: Unit, board: Board,
                             los_table: LosTable) -> bool:
    """The target has partial cover as seen from the attacker, so leg hits
    strike the cover (Java ``ComputeTerrainMods.java:183-205``,
    ``HIT_PARTIAL_COVER``): the line's cover (the one that also adds +1 to
    hit), the water it stands in (no modifier of its own) or the short
    building it stands in (``short_building_cover``, +1 of its own)."""
    if target.prone:
        return False
    return (unit_fire_los(attacker, target, board, los_table)[2]
            or water_partial_cover(target, board)
            or short_building_cover(target, board))


def cover_building_hex(attacker: Unit, target: Unit, board: Board) -> tuple[int, int] | None:
    """The building hex a hit on the target's partial cover damages (Java
    ``ToHitData.getCoverBuildingPrimary`` / ``getCoverLocPrimary`` read by
    ``WeaponHandler.handlePartialCoverHit``, WeaponHandler.java:1444-1535): the
    target's own hex when it has short-building cover (that ``LosEffects`` is
    added last and always takes the damageable cover, ComputeToHit.java:
    696-706, LosEffects.java:218), else the damageable cover of the line
    (``los.java_los``: the last hex, in line order, that gave the target --
    or the attacker -- cover and holds a building), None when that cover is no
    building (a hill, the water)."""
    if not board.has_any_building:
        return None
    if short_building_cover(target, board):
        return (target.x, target.y)
    a_abs, a_h = unit_top(attacker, board)
    t_abs, t_h = unit_top(target, board)
    jl = java_los(board, attacker.x, attacker.y, a_abs, a_h, target.x, target.y, t_abs, t_h,
                  both_inside=(los_in_building(board, attacker.x, attacker.y,
                                               a_abs - board._elev[attacker.x][attacker.y])
                               and los_in_building(board, target.x, target.y,
                                                   t_abs - board._elev[target.x][target.y])))
    return jl.cover_loc if jl.dmg_cover else None


def inside_hit_table(attacker: Unit, target: Unit, board: Board, thru: int) -> str:
    """The hit table of a shot between two units inside one building
    (ComputeTerrainMods.java:379-393, "elevation differences inside
    building"): with the line's ``thruBldg`` and ``aElev != tElev``, Java's
    hits from above (``aElev > tElev``) or below, else "normal". ``aElev`` is
    the attacker's elevation (``ComputeToHit.attackerLevelForHitTables``,
    ComputeToHit.java:483, 2102-2107: ``getElevation()``, prone or not),
    ``tElev`` the target's (:484): the floors the two stand on, so two meks
    on one floor get the normal table (2d6) and a shot from the floor above
    the hits from above (1d6). The short-building cover is added to the
    line's ``LosEffects`` before this reads it and drops its ``thruBldg``
    (``LosEffects.add``; the cover's has none, ComputeToHit.java:699-709): a
    target with that cover gets the partial-cover table instead."""
    if thru < 0 or short_building_cover(target, board):
        return "normal"
    a_elev = unit_elevation(attacker, board)
    t_elev = unit_elevation(target, board)
    if a_elev == t_elev:
        return "normal"
    return "above" if a_elev > t_elev else "below"


def miss_hits_building(volley: "Volley", board: Board) -> bool:
    """A missed shot damages the target's building (WeaponHandler.java:
    860-864, 531-554: TW p. 171): the target inside a building
    (``Compute.isInBuilding``), not infantry, the attacker at most one hex
    away."""
    # the plain hex distance here (``attackingEntity.getPosition().distance``,
    # WeaponHandler.java:862-864), not the effective one of ``volley.dist``
    a, t = volley.attacker, volley.target
    return board.hex_distance(a.x, a.y, t.x, t.y) <= 1 and in_building(t, board)


def declare_fire(attacker: Unit, target: Unit, board: Board,
                 los_table: LosTable,
                 rng: random.Random | None = None,
                 weapon_indices: list[int] | None = None,
                 twist: int | None = None,
                 flip_arms: bool = False,
                 aim: bool = False) -> Volley:
    """Declare ``attacker``'s weapon fire at ``target``: nothing is damaged.

    For ``weapon_indices`` in the given order (default: every weapon that can
    fire) with the torso twisted by ``twist`` hex-sides and the arms flipped or
    not (a ``FirePlan``; with ``twist=None`` the twist that puts the most of the
    weapons in arc is chosen here): the to-hit number on the current state, the
    to-hit roll, the ammunition spent and the heat. Call it for every unit
    before the first ``resolve_volley`` — weapon fire is simultaneous.

    ``aim``: Java's Princess turns her plan into aimed shots when the target
    is immobile and has no partial cover from her (shut down or an
    unconscious pilot; Princess.java:1054-1137:
    ``checkForEnhancedTargeting`` -> ``getAimedShotLocation`` ->
    ``setAttackAsAimedOrCalled``). Every shot that can aim
    (``can_aim_at_immobile``) and has a to-hit number of 12 or less (13 for a
    shot that can destroy the location; ``SHUTDOWN_MAX_TARGET_NUMBER``) aims at
    ``aimed_shot_location``, chosen on the target's state at declaration; the
    to-hit number is unchanged (aiming at an immobile mek's body: the -4 only,
    Compute.getImmobileMod, Compute.java:1288-1306). The RL unit's fire goes
    through Princess's fire control without this step
    (``PrincessFireProxy.computeFiringActions`` returns the plan's actions as
    they are, PrincessFireProxy.java:107-133), so it never aims.
    """
    r = rng or random
    dist = board.hex_distance(attacker.x, attacker.y, target.x, target.y)

    # Shutdown / pilot unconscious / sensors destroyed / sprinted (TacOps):
    # cannot fire at all ("AttackerNotReady", ComputeToHitIsImpossible.java:245)
    if (attacker.shutdown or not attacker.crew_active or attacker.sensor_hits >= 2
            or attacker.movement_type == "sprint"):
        return Volley(attacker, target, 0, False, dist, "front")
    # Destroyed or undeployed units, either end: nothing to declare
    if (attacker.destroyed or target.destroyed
            or not attacker.deployed or not target.deployed):
        return Volley(attacker, target, 0, False, dist, "front")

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
            if attacker.weapon_breached(i):
                continue
            if not attacker.has_ammo_for(i):
                continue
            fireable.append(i)

    # Commit to a single torso twist for the entire firing phase
    if twist is None:
        twist = _find_best_twist(attacker, target, fireable, board)
    committed_facing = (attacker.facing + twist) % 6
    if weapon_indices is None:
        # what such a unit declares: every weapon that can fire on its own
        # (a declarer never sends an attack its own to-hit calls impossible;
        # the prone arm rule below depends on the list and is not one)
        fireable = [wi for wi in fireable
                    if compute_to_hit(attacker, target, attacker.template.weapons[wi], board,
                                      los_table, twisted_facing=committed_facing,
                                      arms_flipped=flip_arms) is not None]
    # the handler's range (``nRange`` = Compute.effectiveDistance,
    # WeaponHandler.java:1872): damage at range of the shots it resolves
    volley = Volley(attacker, target, twist, flip_arms, effective_distance(attacker, target, board),
                    determine_hit_side(attacker, target, board),
                    cover=target_has_partial_cover(attacker, target, board, los_table))
    if board.has_any_building:
        volley.thru = unit_los_full(attacker, target, board, los_table)[3]
        # the short-building cover is added to the line's LosEffects after
        # ToHitData took its thruBldg (ComputeToHit.java:635 / 705): absorption
        # still sees the line's, the hit table no building (LosEffects.add
        # drops thruBldg, the cover's has none)
        volley.table = inside_hit_table(attacker, target, board, volley.thru)
        if volley.cover:
            volley.cover_hex = cover_building_hex(attacker, target, board)
    # Flipped arms cannot punch this round (Java PunchAttackAction: "arms are flipped")
    if flip_arms:
        volley.arms_fired.update((0, 1))

    blocked = prone_arm_blocked(attacker, fireable)
    for wi, arm_blocked in zip(fireable, blocked):
        w = attacker.template.weapons[wi]

        tn = compute_to_hit(attacker, target, w, board, los_table,
                            twisted_facing=committed_facing, arms_flipped=flip_arms)

        # Every declared attack gets its handler (Weapon.fire,
        # Weapon.java:122-128), whose constructor rolls the to-hit 2d6
        # (WeaponHandler.java:2094-2098), spends the ammunition and marks the
        # weapon used this round (useAmmo -> setDone, :2100-2105, :2186-2188)
        # before the IMPOSSIBLE test drops it: an impossible attack keeps its
        # place in the dice stream and its round, adds no heat (addHeat, :2251)
        # and does not resolve (T-934).
        roll = d6(2, r)
        attacker.consume_ammo(wi)
        # Track arm usage for punch restriction (Entity.weaponFiredFrom:
        # isUsedThisRound)
        if w.location == Location.RA:
            volley.arms_fired.add(0)
        elif w.location == Location.LA:
            volley.arms_fired.add(1)
        if tn is None or arm_blocked:
            continue
        volley.heat += w.heat
        volley.shots.append(DeclaredShot(wi, tn, roll))

    # Princess.checkForEnhancedTargeting (Princess.java:1586-1640): only
    # against an entity without partial cover (``cover != COVER_NONE &&
    # !allowCoverEnhancedTargeting``, the default false, :1475-1477 / :1597;
    # the cover is the plan's first shot's real to-hit's ``getCover()``, set
    # whenever the target has partial cover: the line's or the depth-1 water's,
    # ComputeTerrainMods.java:167-205 = ``volley.cover``), a mek
    # shooter and a mek target (the default type lists), and an immobile target
    # (no sim unit has a targeting computer; the called-shots option is off).
    if aim and target.immobile and not volley.cover and volley.shots:
        weapons = attacker.template.weapons
        aimable = [w for w in (weapons[s.weapon_index] for s in volley.shots)
                   if can_aim_at_immobile(w)]
        loc = aimed_shot_location(target, aimable, volley.side == "rear")
        if loc is not None:
            # Princess.java:1099-1103: armor (rear from behind) + structure of
            # it, ``getArmor`` unclamped: ARMOR_DESTROYED (-3) for armor a hit
            # overflowed (Unit.armor_overshot)
            idx = 1 if (volley.side == "rear" and loc in _TORSOS) else 0
            threshold = ((-3 if target.armor_overshot[loc][idx] else target.armor[loc][idx])
                         + target.armor[loc][2])
            for k, shot in enumerate(volley.shots):
                w = weapons[shot.weapon_index]
                if not can_aim_at_immobile(w):
                    continue
                offset = 1 if weapon_damage_at_range(w, dist) >= threshold else 0
                if shot.tn <= 12 + offset:
                    volley.shots[k] = shot._replace(aimed_loc=loc)

    return volley


# Java Compute.expectedHitsByRackSize (average missiles hitting per rack size)
_EXPECTED_HITS_BY_RACK = (0.0, 1.0, 1.58, 2.0, 2.63, 3.17, 4.0, 4.49, 4.98, 5.47,
                          6.31, 7.23, 8.14, 8.59, 9.04, 9.5, 10.1, 10.8, 11.42,
                          12.1, 12.7)


def ams_active(unit: Unit) -> bool:
    """The unit's anti-missile system can engage (Java Entity.getActiveAMS)."""
    return (unit.template.has_ams
            and not unit.loc_destroyed[unit.template.ams_location]
            and not unit.loc_breached(unit.template.ams_location)   # isReady(): !useless
            and not unit.ams_destroyed
            and unit.has_ams_ammo()
            and not unit.shutdown)


def assign_ams(volleys: list[Volley], board: Board,
               twists: dict[int, int] | None = None) -> None:
    """Assign each defender's AMS to one incoming missile attack.

    Java ``TWGameManager.assignAMS`` / ``Entity.assignAMS``, called after every
    to-hit roll and before any damage: a (non-bay) AMS engages one attack per
    phase — among the missile attacks that hit and whose attacker is in the
    AMS's firing arc (torso twist of the phase applied), the one with the
    highest expected damage (``Compute.getHighestExpectedDamage`` with
    ``assumeHit``: expected hits of the rack × damage per missile), the first
    of equals in attack order. Sets ``Volley.ams_shot``.

    Args:
        volleys: every volley of the phase, in resolution order.
        twists: ``entity_id -> torso twist`` of the defenders this phase
            (default: the twist of the defender's own volley in ``volleys``).
    """
    if twists is None:
        twists = {v.attacker.entity_id: v.twist for v in volleys}
    best: dict[int, tuple[float, Volley, int]] = {}
    for v in volleys:
        v.ams_shot = None
        tgt = v.target
        if not ams_active(tgt):
            continue
        bearing = board.hex_bearing(tgt.x, tgt.y, v.attacker.x, v.attacker.y)
        facing = (tgt.facing + (0 if tgt.prone else twists.get(tgt.entity_id, 0))) % 6
        if not _in_weapon_arc(facing, tgt.template.ams_location, bearing, False):
            continue
        for si, shot in enumerate(v.shots):
            w = v.attacker.template.weapons[shot.weapon_index]
            if not w.is_cluster or shot.roll < shot.tn:
                continue
            rack = min(w.cluster_size, len(_EXPECTED_HITS_BY_RACK) - 1)
            expected = _EXPECTED_HITS_BY_RACK[rack] * w.damage
            cur = best.get(id(tgt))
            if cur is None or expected > cur[0]:
                best[id(tgt)] = (expected, v, si)
    for _, v, si in best.values():
        v.ams_shot = si


_LEGS = (Location.RL, Location.LL)


def cluster_group_size(weapon: WeaponData) -> int:
    """Missiles of a cluster weapon that hit one location together."""
    return 5 if weapon.name.startswith("LRM") else 1


_ABOVE = (Location.LA, Location.LT, Location.CT, Location.RT, Location.RA, Location.HD)
_BELOW = (Location.LL, Location.LL, Location.LT, Location.RT, Location.RL, Location.RL)


def _volley_hit_location(volley: Volley, rng) -> tuple[Location, bool]:
    """A hit's location on the volley's table: the side tables, or Java's
    hits from above / below (``Mek.rollHitLocation``, Mek.java:2350-2405: one
    d6; above 1 LA, 2 LT, 3 CT, 4 RT, 5 RA, 6 head; below 1-2 LL, 3 LT, 4 RT,
    5-6 RL; rear armor from the rear side; no through-armor critical)."""
    if volley.table == "normal":
        return roll_hit_location(volley.side, rng)
    roll = d6(1, rng)
    return (_ABOVE if volley.table == "above" else _BELOW)[roll - 1], False


def building_absorbs(target: Unit, board: Board, thru: int = -1) -> int:
    """What the target's building takes off each hit (Java
    ``WeaponHandler.handle`` / ``handleEntityDamage``, WeaponHandler.java:
    1155-1161, 1617-1628, 1684-1713): ``ceil(phase CF / 10)``
    (``IBuilding.getAbsorption``, the CF the phase started with) when the
    target is inside a building (``Compute.isInBuilding`` at its own
    elevation: ground floor, an upper floor, the basement -- not the roof),
    the line does not run through that building (``thruBldg``: the attacker
    inside it with the whole line in it), and the target does not stick out
    of it (``unitStickingOutOfBuilding``: standing, its base below the hex's
    ceiling and its top at or above it -- the ceiling is Java's absolute
    ``Hex.ceiling()``, level + the building's height, against the unit's
    elevation above the hex: Java's formula, exact on level-0 hexes); else 0."""
    if thru >= 0 or not in_building(target, board):
        return 0
    x, y = target.x, target.y
    e = unit_elevation(target, board)
    if not target.prone:
        ceiling = board._elev[x][y] + board._bldg_elev[x][y]
        if e < ceiling <= e + 1:
            return 0
    return math.ceil(board._bldg_phase_cf[x][y] / 10.0)


def damage_building_at(board: Board, x: int, y: int, damage: int, units) -> None:
    """Java ``TWGameManager.damageBuilding`` on hex (x, y): the CF falls by
    *damage* (no armor on any supported board's buildings; a damage-to-scale
    of 1 for their classes, IBuilding.java:315-320). Java collapses a hex at
    CF 0 only at the end of the phase (``applyBuildingDamage``); the sim's
    firing phase still collapses it at once (scope step B5): a unit of
    *units* in the hex is then re-seated on the rubble, crushed in its
    basement (BuildingCollapseHandler.java:476-483)."""
    if damage <= 0 or board._bldg_cf[x][y] <= 0:
        return
    here = [u for u in units if u is not None and (u.x, u.y) == (x, y)]
    below = [u for u in here if unit_elevation(u, board) < 0]
    if board.damage_building(x, y, damage):
        for u in below:
            u.destroyed = True
        for u in here:
            settle(u, board)


def resolve_volley(volley: Volley, board: Board,
                   rng: random.Random | None = None) -> dict:
    """Apply a declared volley to its target, shot by shot. Returns a summary
    dict (see ``resolve_firing``).

    Nothing about the attacker is looked at: a weapon, arm or whole unit
    destroyed earlier in the phase still delivers what it declared (Java
    ``WeaponHandler.handle`` has no such check; equipment hit in a phase is
    marked destroyed only when the phase ends, ``Entity.applyDamage``). The
    target takes damage as it stands when the shot is resolved, and keeps
    taking it once destroyed.

    Buildings (scope step B4): a hit on a target inside a building loses
    ``building_absorbs`` to the building, cluster group by cluster group; a
    hit on the partial cover damages the cover's building (``Volley.cover_hex``,
    ``WeaponHandler.handlePartialCoverHit``: the group's damage); a shot that
    misses a target inside a building from at most one hex away damages the
    building instead (WeaponHandler.java:860-864, 1236-1257: TW p. 171), its
    hits counted as on a hit -- the cluster roll, and the AMS assigned to it,
    are made (``calcHits`` runs on that miss too).
    """
    r = rng or random
    attacker, target = volley.attacker, volley.target
    total_damage = 0
    defender_ams_heat = 0
    hits: list[dict] = []
    use_rear = (volley.side == "rear")
    units = (attacker, target)

    def cluster_count(si: int, w) -> tuple[int, bool]:
        nonlocal defender_ams_heat
        # Cluster weapon: determine how many missiles hit
        cluster_roll = d6(2, r)
        # AMS: -4 to the cluster roll of the one attack it was assigned to
        ams_mod = 0
        if volley.ams_shot == si:
            target.consume_ams_ammo()
            ams_mod = -4
            defender_ams_heat += 1
        return cluster_hits(cluster_roll + ams_mod, w.cluster_size), ams_mod != 0

    def deliver(loc, dmg, is_tac) -> int:
        absorbs = building_absorbs(target, board, volley.thru) if board.has_any_building else 0
        if absorbs > 0:
            to_bldg = min(absorbs, dmg)
            dmg -= to_bldg
            damage_building_at(board, target.x, target.y, to_bldg, units)
            if dmg <= 0:
                return 0     # the building took the whole shot (no damage, no critical)
        return apply_damage(target, loc, dmg, use_rear, r, is_tac=is_tac, board=board)

    for si, shot in enumerate(volley.shots):
        w = attacker.template.weapons[shot.weapon_index]
        tn, roll = shot.tn, shot.roll

        if roll < tn:
            hits.append({"weapon": w.name, "roll": roll, "tn": tn, "hit": False})
            if board.has_any_building and miss_hits_building(volley, board):
                # TW p. 171: the building takes the shot instead
                if w.is_cluster:
                    n_hits, _ = cluster_count(si, w)
                    dmg = n_hits * w.damage
                else:
                    dmg = weapon_damage_at_range(w, volley.dist)
                damage_building_at(board, target.x, target.y, dmg, units)
                hits[-1]["building_damage"] = dmg
            continue

        if w.is_cluster:
            n_hits, ams_engaged = cluster_count(si, w)

            # LRMs land in groups of 5 missiles, SRMs missile by missile, each
            # group on its own location (Java MissileWeaponHandler /
            # SRMHandler.calculateNumCluster: 5 / 1)
            group = cluster_group_size(w)
            remaining = n_hits
            while remaining > 0:
                group_damage = min(remaining, group) * w.damage
                remaining -= min(remaining, group)

                loc, is_tac = _volley_hit_location(volley, r)
                if volley.cover and loc in _LEGS:
                    # strikes the partial cover (and its building)
                    if volley.cover_hex is not None:
                        damage_building_at(board, *volley.cover_hex, group_damage, units)
                    continue
                total_damage += deliver(loc, group_damage, is_tac)

            hits.append({
                "weapon": w.name, "roll": roll, "tn": tn, "hit": True,
                "missiles": n_hits, "damage": n_hits * w.damage,
                "ams_engaged": ams_engaged,
            })
        else:
            # Direct fire weapon — use range-dependent damage
            actual_damage = weapon_damage_at_range(w, volley.dist)

            loc = None
            if shot.aimed_loc is not None:
                # Mek.innerRollHitLocationImpl (Mek.java:1995-2005): 2d6 first,
                # 6-8 hits the aimed location (rear armor from behind, no
                # through-armor critical); otherwise the normal location roll
                if 5 < d6(2, r) < 9:
                    loc, is_tac = shot.aimed_loc, False
            if loc is None:
                loc, is_tac = _volley_hit_location(volley, r)
            if volley.cover and loc in _LEGS:
                # Java WeaponHandler.handleEntityDamage: with horizontal partial
                # cover a hit located on a leg strikes the cover
                # (Mek.removePartialCoverHits) and does nothing to the unit;
                # a building that gives the cover takes the shot
                # (handlePartialCoverHit)
                if volley.cover_hex is not None:
                    damage_building_at(board, *volley.cover_hex, actual_damage, units)
                hits.append({
                    "weapon": w.name, "roll": roll, "tn": tn, "hit": True,
                    "location": loc.name, "damage": 0, "cover": True,
                })
                continue
            total_damage += deliver(loc, actual_damage, is_tac)

            hits.append({
                "weapon": w.name, "roll": roll, "tn": tn, "hit": True,
                "location": loc.name, "damage": actual_damage,
            })

    return {
        "attacker": attacker.entity_id,
        "target": target.entity_id,
        "heat_generated": volley.heat,
        "total_damage": total_damage,
        "hits": hits,
        "defender_ams_heat": defender_ams_heat,
        "arms_fired": volley.arms_fired,
        "twist": volley.twist,
        "flip_arms": volley.flip_arms,
    }


def resolve_firing(attacker: Unit, target: Unit, board: Board,
                   los_table: LosTable,
                   rng: random.Random | None = None,
                   weapon_indices: list[int] | None = None,
                   twist: int | None = None,
                   flip_arms: bool = False) -> dict:
    """Declare and resolve one unit's weapon fire at one target.

    A single volley on its own (tests, tools). A firing phase with several
    shooters goes through ``declare_fire`` for every unit, ``assign_ams`` and
    then ``resolve_volley`` (``Game._resolve_firing``), because weapon fire is
    simultaneous. Returns a summary dict; 'defender_ams_heat' is the heat
    generated on the *target* by its AMS firing against an incoming missile
    attack.
    """
    volley = declare_fire(attacker, target, board, los_table, rng,
                          weapon_indices=weapon_indices, twist=twist,
                          flip_arms=flip_arms)
    assign_ams([volley], board, twists={})
    return resolve_volley(volley, board, rng)


def has_case(target: Unit, loc: Location) -> bool:
    """Java ``Entity.locationHasCase`` (Entity.java:7128-7136): a CASE mount
    in the location, destroyed or not. Of the sim's units only the Preta has
    one (left torso, MTF ``ISCASE (omnipod)``)."""
    return any(e.name == "CASE" and e.location == loc for e in target.template.equipment)


def apply_damage(target: Unit, loc: Location, damage: int,
                 rear: bool = False, rng: random.Random | None = None,
                 is_tac: bool = False, board: Board | None = None,
                 eject_board: Board | None = None,
                 ammo_explosion: bool = False) -> int:
    """Apply damage to a specific location, with transfer.

    If is_tac is True (location roll of 2) the hit carries a through-armor
    critical chance: one critical-hit roll on the location hit, even when the
    armor absorbs all of the damage.

    *ammo_explosion*: Java's ``damageEntity(.., ammoExplosion=true)`` from
    ``explodeEquipment`` (TWGameManager.java:24358; the caller has made the
    pilot's two hits and the ejection first): the armor is skipped in every
    location of the chain (TWDamageManager.java:3342), the structure takes
    it, each location whose structure is hit rolls its critical hit (:928,
    943, 1152, the location the damage destroys included), what is left moves
    inward unless the location has CASE (:1098-1107), and an explosion that
    destroys the center torso dooms a crew that did not eject (:1083-1087).

    *board*: the board the hit lands on (an automatic ejection's landing).
    What a building absorbs of a hit on a unit inside it is taken off before
    this call (``resolve_volley``; scope step B4: until then every unit on a
    building hex, the roof included, lost ``ceil(current CF / 10)`` here).

    A hit on the head costs the pilot a hit (``crew.damage_crew``, with its
    consciousness rolls) after the location's critical rolls, unless the hit
    destroys the head (Java TWDamageManager.java:723-725, 1052-1088, 1154-1163:
    the crew is doomed first). *eject_board* (default *board*) is the board an
    automatic ejection after an ammo explosion lands on (its piloting roll's
    terrain modifier); falls pass it without *board*, which would add building
    absorption.

    Returns total damage actually applied to the unit.
    """
    r = rng or random
    if eject_board is None:
        eject_board = board

    total_applied = 0
    remaining = damage
    current_loc = loc
    # Critical-hit rolls owed to the location being damaged. A through-armor
    # critical (location roll of 2) is one roll, made whether or not the armor
    # holds; internal damage adds another (Java TWDamageManager: crits = 1 on
    # HitData.EFFECT_CRITICAL, crits++ on internal damage, one
    # criticalEntity roll each).
    crits = 1 if is_tac else 0

    while remaining > 0 and current_loc is not None:
        if target.loc_destroyed[current_loc]:
            # Location already destroyed — transfer. The through-armor chance
            # goes inward with the damage unless the location was lost earlier
            # in this same phase ("cannot transfer a through armor crit if so").
            if current_loc in target.locs_lost_this_phase:
                crits = 0
            inward = TRANSFER_TABLE.get(current_loc)
            if ammo_explosion and inward is not None and has_case(target, current_loc):
                break       # CASE holds the rest, destroyed or not (:1098)
            current_loc = inward
            continue

        # Apply to armor first
        if rear and current_loc in (Location.CT, Location.RT, Location.LT):
            armor_idx = 1  # Rear armor
        else:
            armor_idx = 0  # Front armor

        # an ammunition explosion skips the armor, here and inward
        # (TWDamageManager.applyEntityArmorDamage: ``!ammoExplosion``, :3342)
        armor = 0 if ammo_explosion else target.armor[current_loc][armor_idx]
        if armor > 0:
            # a hit larger than the armor: Java's armor reads ARMOR_DESTROYED
            # (-3) from here on (TWDamageManager.java:3548-3561), exactly
            # used up 0 (:3492-3507); the sim keeps 0 and the flag, which
            # only Princess reads (Unit.armor_overshot)
            if remaining > armor:
                target.armor_overshot[current_loc][armor_idx] = True
            absorbed = min(armor, remaining)
            target.armor[current_loc][armor_idx] -= absorbed
            remaining -= absorbed
            total_applied += absorbed

        # Remaining damage goes to internal structure: a critical roll owed
        # whenever there is structure to hit (TWDamageManager.java:903-943).
        # A location at 0 that is not destroyed yet -- an ammunition bin
        # exploding in the location whose structure the hit has just taken,
        # its critical rolls coming before ``destroyLocation`` (:1152, 1170)
        # -- takes nothing and rolls nothing; the explosion moves on inward.
        if remaining > 0 and target.armor[current_loc][2] > 0:
            internal = target.armor[current_loc][2]
            absorbed = min(internal, remaining)
            target.armor[current_loc][2] -= absorbed
            remaining -= absorbed
            total_applied += absorbed
            crits += 1

        gone = target.armor[current_loc][2] <= 0
        inward = TRANSFER_TABLE.get(current_loc)
        if gone and inward is None:
            # The center torso or the head: the unit is destroyed before the
            # location's critical rolls (TWDamageManager.java:1026-1094, the
            # rolls at :1152). The head dooms the crew; so does a center torso
            # an ammunition explosion takes, unless the unit auto-ejects
            # (:1083-1087: ``ammoExplosion && !autoEject``); then the crew
            # abandons the unit (``abandonEntity``, :1088-1090; a doomed or
            # ejected crew does not, ``Unit.abandon``).
            target.destroyed = True
            if current_loc == Location.HD or (ammo_explosion
                                              and not target.template.auto_eject):
                target.kill_crew()
            target.abandon()
            remaining = 0
        elif gone and ammo_explosion and has_case(target, current_loc):
            remaining = 0       # "Remaining damage prevented by CASE" (:1098-1107)

        # Hull breach check of a location under water: after the damage is
        # marked off, before the location's critical-hit rolls (Java
        # TWDamageManager.java:1146-1152; megamek_gym.sim.breach)
        if target.loc_status[current_loc] > 0:
            breach_check(target, current_loc, r, from_damage=True)

        # Critical hit checks, before the location is marked destroyed
        for _ in range(crits):
            _check_critical(target, current_loc, r, eject_board)
        crits = 0

        if current_loc == Location.HD and not (
                target.armor[Location.HD][2] <= 0 or target.loc_destroyed[Location.HD]):
            # a head hit costs the pilot a hit (:1154-1165; a destroyed head
            # doomed the crew above, or a 12 blew it off in _check_critical)
            damage_crew(target, 1, r, "head hit")

        # Check if location is destroyed
        if target.armor[current_loc][2] <= 0:
            if not target.loc_destroyed[current_loc]:
                target.loc_destroyed[current_loc] = True
                _destroy_location(target, current_loc)
            # Transfer remaining damage
            current_loc = inward
        else:
            break

    # (internal structure taken by an explosion counts as well, :933 / :1009)
    target.damage_this_phase += total_applied
    return total_applied


def _check_critical(target: Unit, loc: Location,
                    rng: random.Random, board: Board | None = None) -> None:
    """Roll for and apply critical hits on a location: once per internal-damage
    event and once for a through-armor critical chance.

    Java ``TWGameManager.criticalEntity`` (TW table): 8-9 = 1 crit, 10-11 = 2,
    12 = 3 on a torso, the limb or head blown off otherwise. The hits land in
    ``critical_transfer_location(target, loc)``: inward when ``loc`` has no
    slot left.
    """
    roll = d6(2, rng)
    if roll <= 7:
        return
    elif roll <= 9:
        num_crits = 1
    elif roll <= 11:
        num_crits = 2
    else:
        # Roll of 12: head or limb blown off, 3 crits on a torso
        if loc == Location.HD:
            # Java blows the head off (TWGameManager.criticalEntity,
            # ``destroyLocation(HD, true)``): armor and structure gone
            # (``_destroy_location``), the head in the blown-off list
            target.loc_destroyed[loc] = True
            target.blown_off_this_phase.add(loc)
            target.blown_off_locs.add(loc)
            _destroy_location(target, loc)
            target.destroyed = True
            target.kill_crew()
            return
        if loc in (Location.RA, Location.LA, Location.RL, Location.LL):
            if not limb_blows_off(target, loc):
                # a leg with no structure left: no critical hit, no blow-off;
                # the damage loop destroys it next (slots hit, not missing)
                return
            # Java Entity.destroyLocation(loc, blownOff=true): the limb is gone
            # with whatever armor and structure it had left (zeroed in
            # ``_destroy_location``); nothing transfers but what the hit itself
            # still carries.
            target.loc_destroyed[loc] = True
            target.blown_off_this_phase.add(loc)
            target.blown_off_locs.add(loc)
            _destroy_location(target, loc)
            return
        num_crits = 3

    # The hits go to the next location inward when this one has nothing left
    # to hit; decided once per roll, after the roll (a 12 on a limb with no
    # slot left still blows the limb off, above).
    loc = critical_transfer_location(target, loc)
    for _ in range(num_crits):
        _apply_critical(target, loc, rng, board)


def limb_blows_off(target: Unit, loc: Location) -> bool:
    """Whether a critical roll of 12 on arm or leg *loc* blows the limb off.

    Java ``TWGameManager.criticalEntity`` (TWGameManager.java:23048-23066,
    23079-23101): an arm always (``destroyLocation(loc, true)``, a no-op on a
    location already destroyed, Entity.java:12487-12489); a leg only while
    ``getInternal(loc) > 0``. The damage loop sets a location's structure to 0
    *before* its critical rolls and destroys it after them
    (TWDamageManager.java:1007, 1032-1043, 1168-1171), so a hit that takes a
    leg's last structure and rolls a 12 leaves it to be destroyed by damage:
    slots hit, not missing (Entity.java:12518-12546) -- no +2 for its hip in
    the phase's piloting rolls (``Unit.base_piloting_target``), its heat sinks
    destroyed rather than kept (``_destroy_location``). Either way the roll
    makes no critical hit. A limb lost earlier is not blown off again."""
    if target.loc_destroyed[loc]:
        return False
    if loc in (Location.RL, Location.LL):
        return target.armor[loc][2] > 0
    return True


def critical_transfer_location(target: Unit, loc: Location) -> Location:
    """The location that takes the critical hits of a roll made on ``loc``.

    Java ``TWGameManager.criticalEntity`` ("transfer criticalSlots, if
    needed"): while ``Entity.canTransferCriticalSlots(loc)`` and the location
    has a transfer location (``Mek.getTransferLocation``: arm / leg -> side
    torso -> center torso; none for the head and the center torso), the hits
    move inward, all of them, with the number the roll gave. A location
    transfers when every critical slot in it that was ever hittable is
    *destroyed*: hit in an earlier phase (``Entity.applyDamage`` turns "hit"
    into "destroyed" when a phase is over), or part of a location destroyed in
    an earlier phase. A slot hit in the current phase is hit, not destroyed:
    the location keeps the roll's hits, and those with no slot left to land on
    are lost (as are the rest of a roll's hits once its own location runs
    out: the transfer is decided before the first one is applied). The chain
    passes through a side torso destroyed in an earlier phase to the center
    torso and stops at one destroyed in this phase.

    A limb blown off (or destroyed by damage) in this phase keeps the hits of a
    later roll of the same damage application: its slots are missing / hit,
    not destroyed (``_destroy_location`` put it in ``crit_locs_this_phase``),
    and ``critical_pool`` has nothing for them.
    """
    while True:
        inward = TRANSFER_TABLE.get(loc)
        if (inward is None or loc in target.crit_locs_this_phase
                or critical_pool(target, loc)):
            return loc
        loc = inward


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
                    rng: random.Random, board: Board | None = None) -> None:
    """Apply a critical hit to a random piece of equipment in the location.

    Draws uniformly from ``critical_pool`` (Java rerolls until it lands on a
    hittable slot, which is the same distribution).
    """
    pool = critical_pool(target, loc)

    if not pool:
        return

    choice = rng.choice(pool)
    crit_type, crit_idx = choice
    _apply_critical_choice(target, loc, crit_type, crit_idx, rng, board)


def critical_pool(target: Unit, loc: Location) -> list[tuple[str, object]]:
    """The hittable critical slots of a location, one entry per slot.

    Matches Java's numbered critical slot table restricted to
    ``CriticalSlot.isHittable()``: each item appears once per slot it occupies,
    so multi-slot equipment (e.g. AC/20 = 10 slots) is proportionally more
    likely to be hit. Cross-validated for every pristine unit against the
    bridge's ``crit_state.crit_slots`` (``validate_unit_template``).

    A destroyed location has none: ``Entity.destroyLocation`` marks every slot
    hit (destroyed by damage) or missing (blown off), Entity.java:12517-12546,
    and neither is hittable (CriticalSlot.java:161-163). A critical roll made
    on it later in the same damage application (the second roll of a hit whose
    first blew the limb off) finds no slot and draws none
    (TWGameManager.java:23179-23186).
    """
    if target.loc_destroyed[loc]:
        return []
    return location_slots(target, loc)


def location_slots(target: Unit, loc: Location) -> list[tuple[str, object]]:
    """``critical_pool`` of *loc* as if the location were standing: its slots
    not hit yet, whether or not the location has been destroyed
    (``_destroy_location`` asks this of the location it is destroying)."""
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
        # the cockpit slot stays hittable until it is hit, the unit destroyed
        # or not (CriticalSlot.isHittable, CriticalSlot.java:161-163)
        if not target.cockpit_hits:
            pool.append(("system", "cockpit"))
    elif loc == Location.CT:
        # Standard gyro: 4 slots; each hit marks one slot unhittable
        gyro_remaining = max(0, 4 - target.gyro_hits)
        pool += [("system", "gyro")] * gyro_remaining
        # Standard engine in CT: 6 slots, each hittable once -- also after the
        # third engine hit has destroyed the unit: Java's slot stays hittable
        # until it is hit (CriticalSlot.isHittable, CriticalSlot.java:161-163;
        # a 12 on the center torso goes on hitting it, Java trace 2026-12-09)
        pool += [("system", "engine")] * max(
            0, 6 - target.engine_slot_hits.get(loc, 0))
    elif loc in (Location.RT, Location.LT):
        # Side torso engine slots (0 for standard, 2 for light, 3 for XL)
        if target.template.engine_side_slots > 0:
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
                           crit_type: str, crit_idx: object,
                           rng: random.Random | None = None,
                           board: Board | None = None) -> None:
    """Apply the effect of a critical hit on one slot of ``critical_pool``.

    *rng* rolls the pilot's dice of an ammo explosion (consciousness, the
    ejection roll; *board* gives the ejection's landing hex)."""
    target.crit_locs_this_phase.add(loc)
    if crit_type == "spent":
        target.spent_slots[loc].remove(crit_idx)
        if crit_idx.startswith("breached:"):
            # a slot of a breached location that no critical hit had landed on
            on_breached_slot_hit(target, loc, crit_idx)
    elif crit_type == "weapon":
        target.weapon_destroyed[crit_idx] = True
        if not target.weapon_mount_destroyed[crit_idx]:
            target.weapons_hit_this_phase.add(crit_idx)     # hit, not destroyed yet
        target.weapon_mount_destroyed[crit_idx] = True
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
            # Java explodeEquipment (TWGameManager.java:24240-24268): two pilot
            # hits (CASE pilot damage option off) before the explosion damage;
            # then damageMek ejects an auto-ejecting pilot (:733-739, the
            # ejection roll) before it allocates the damage.
            damage_crew(target, 2, rng, "ammo explosion")
            if target.template.auto_eject and not target.crew_ejected:
                auto_eject(target, board, rng)
            per_round = _ammo_explosion_damage(target, crit_idx)
            explosion_damage = ammo_remaining * per_round
            # Java damageEntity(en, new HitData(loc), damage, ammoExplosion=true)
            # (TWGameManager.java:24291, 24358): the damage loop of any other
            # damage, armor skipped -- the structure of the bin's location,
            # its critical roll (a chain explosion when it hits another loaded
            # bin), a breach check under water, then inward unless CASE holds
            # it (apply_damage). No location roll, no through-armor critical.
            apply_damage(target, loc, explosion_damage, rng=rng, board=board,
                         ammo_explosion=True)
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
                target.abandon()        # TWGameManager.java:20408-20413
        elif crit_idx == "gyro":
            target.gyro_hits += 1
            target.gyro_hits_this_phase += 1
            if target.gyro_hits >= 2:
                # Gyro destroyed: automatic fall
                target.pending_psrs.append(("gyro destroyed", None))
            else:
                # First gyro hit: PSR with +3 modifier
                target.pending_psrs.append(("gyro hit", 3))
        elif crit_idx == "hip":
            leg_idx = 0 if loc == Location.RL else 1
            target.hip_hits[leg_idx] = True
            target.hip_hit_this_phase[leg_idx] = True
            target.pending_psrs.append(("hip actuator hit", 2))
        elif crit_idx == "upper_leg":
            leg_idx = 0 if loc == Location.RL else 1
            target.upper_leg_destroyed[leg_idx] = True
            target.leg_slots_hit_this_phase[leg_idx].add("upper_leg")
            target.leg_actuator_hits[leg_idx] = min(
                3, target.leg_actuator_hits[leg_idx] + 1)
            target.leg_actuator_hits_this_phase[leg_idx] += 1
            target.pending_psrs.append(("leg actuator hit", 1))
        elif crit_idx == "lower_leg":
            leg_idx = 0 if loc == Location.RL else 1
            target.lower_leg_destroyed[leg_idx] = True
            target.leg_slots_hit_this_phase[leg_idx].add("lower_leg")
            target.leg_actuator_hits[leg_idx] = min(
                3, target.leg_actuator_hits[leg_idx] + 1)
            target.leg_actuator_hits_this_phase[leg_idx] += 1
            target.pending_psrs.append(("leg actuator hit", 1))
        elif crit_idx == "foot":
            leg_idx = 0 if loc == Location.RL else 1
            target.foot_destroyed[leg_idx] = True
            target.leg_slots_hit_this_phase[leg_idx].add("foot")
            target.leg_actuator_hits[leg_idx] = min(
                3, target.leg_actuator_hits[leg_idx] + 1)
            target.leg_actuator_hits_this_phase[leg_idx] += 1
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
            target.cockpit_hits += 1
            target.kill_crew()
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
            if target.jump_jets_remaining.get(loc, 0) > 0:
                # hit: still operable until applyDamage (Unit.jump_mp)
                target.jets_hit_this_phase[loc] = target.jets_hit_this_phase.get(loc, 0) + 1
            target.jump_jets_remaining[loc] = max(
                0, target.jump_jets_remaining.get(loc, 0) - 1)
    elif crit_type == "equipment":
        target.equipment_destroyed[crit_idx] = True
        target.equipment_mount_destroyed[crit_idx] = True
        eq = target.template.equipment[crit_idx]
        if eq.slots > 1:
            target.spent_slots.setdefault(loc, []).extend(
                [f"equipment:{eq.name}"] * (eq.slots - 1))
        eq_name = eq.name
        if eq_name == "AMS":
            target.ams_destroyed = True


def _destroy_location(target: Unit, loc: Location) -> None:
    """Handle effects of a location being destroyed.

    The location's armor, rear armor and structure are gone, whatever the hit
    left of them: Java's ``Entity.destroyLocation`` marks a location destroyed
    by damage ARMOR_DOOMED (armor, rear armor, structure; ARMOR_DESTROYED from
    ``applyDamage`` on, Entity.java:12494-12500, 7418-7422) and a blown-off one
    reads ARMOR_DESTROYED / ARMOR_DOOMED through ``Mek.getArmor`` /
    ``getInternal`` (Mek.java:1771-1776, 6305-6309). Every reader treats those
    sentinels as nothing left (``getTotalArmor`` / ``getTotalInternal`` count
    only positive values, Entity.java:4052-4062, 4157-4165); the sim's form is
    [0, 0, 0] (T-201: the front / rear armor a hit did not use stayed).
    """
    target.armor[loc] = [0, 0, 0]
    target.armor_overshot[loc] = [False, False]
    target.locs_lost_this_phase.add(loc)
    # Java Entity.destroyLocation marks every slot of the location *hit* (not
    # destroyed; that comes when the phase is over).  A slot that was still
    # hittable is now hit this phase, so the location stops critical transfer
    # (canTransferCriticalSlots) until the phase ends; one whose slots were all
    # destroyed in earlier phases passes hits on as before.
    if location_slots(target, loc):
        target.crit_locs_this_phase.add(loc)
    # Java's mounts of a location destroyed by damage are hit (destroyed when
    # the phase ends); those of a blown-off one are missing, not hit, and keep
    # their state: a critical hit before the limb went stays destroyed
    # (Entity.destroyLocation, Entity.java:12519-12553; Unit.weapon_mount_destroyed)
    blown_off = loc in target.blown_off_locs
    # Destroy all weapons in this location
    for i, w in enumerate(target.template.weapons):
        if w.location == loc:
            target.weapon_destroyed[i] = True
            if not blown_off:
                if not target.weapon_mount_destroyed[i]:
                    target.weapons_hit_this_phase.add(i)    # hit, not destroyed yet
                target.weapon_mount_destroyed[i] = True

    # Destroy all ammo in this location (no explosion for already-destroyed)
    for i, a in enumerate(target.template.ammo):
        if a.location == loc:
            target.ammo_remaining[i] = 0
            target.ammo_slot_hit[i] = True

    # Destroy all equipment in this location
    for i, eq in enumerate(target.template.equipment):
        if eq.location == loc:
            target.equipment_destroyed[i] = True
            if not blown_off:
                target.equipment_mount_destroyed[i] = True
            if eq.name == "AMS":
                target.ams_destroyed = True

    # Heat sinks and jump jets mounted in the location go with it (Java trace
    # 2026-11-25: a Trebuchet losing a leg loses its two sinks, capacity 18 ->
    # 16; a Jenner losing its right torso jumps 3 instead of 5). Not the sinks
    # of a blown-off location: Java marks them missing, not hit, and
    # Mek.getHeatCapacity / sinksUnderwater skip only destroyed or breached
    # sinks (Mek.java:1576, 1650): they keep dissipating, in the heat phase,
    # Battle Value and Princess's heat budget alike (Java trace 2026-11-30: a
    # Hunchback whose left leg a kick's 12 blew off stays at 13). Its jump jets
    # are lost either way (Mek.getJumpMP counts Mounted.isOperable mounts:
    # missing is inoperable).
    dhs = target.template.dhs_slots
    working = target.heat_sink_slots_remaining.get(loc, 0) // dhs
    if blown_off:
        if working:
            target.blown_off_sinks[loc] = working
    else:
        target.heat_sinks_destroyed += working
    target.heat_sink_slots_remaining[loc] = 0
    # its jets: hit (operable until applyDamage) by damage, missing at once
    # with a blown-off limb (Mek.getJumpMP's isOperable; DamageTimingObsProbe)
    if blown_off:
        target.jets_hit_this_phase.pop(loc, None)
    elif target.jump_jets_remaining.get(loc, 0):
        target.jets_hit_this_phase[loc] = (target.jets_hit_this_phase.get(loc, 0)
                                           + target.jump_jets_remaining[loc])
    target.jump_jets_remaining[loc] = 0
    target.spent_slots[loc] = []
    on_location_destroyed(target, loc)      # breached sinks / jets of the location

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
                target.abandon()        # TWDamageManager.java:1176-1191

    # Leg destruction causes automatic fall (Mek.destroyLocation queues an
    # automatic-fail "leg destroyed" roll). The unit stays in the game, with
    # one leg or none (Java has no destroyed-legs game end; trace 2026-11-25:
    # a Hunchback with both legs gone lies prone and plays on).
    if loc in (Location.RL, Location.LL):
        target.pending_psrs.append(("leg destroyed", None))

    # Side torso destruction also destroys the corresponding arm: Java blows
    # it off (Entity.destroyLocation's dependent location, Entity.java:12558-
    # 12560, ``destroyLocation(arm, true)``), the same state as an arm blown
    # off by a critical 12 (its armor and structure zeroed by the recursive
    # call, as every destroyed location's).
    arm = {Location.RT: Location.RA, Location.LT: Location.LA}.get(loc)
    if arm is not None and not target.loc_destroyed[arm]:
        target.loc_destroyed[arm] = True
        target.blown_off_this_phase.add(arm)    # setLocationBlownOffThisPhase
        target.blown_off_locs.add(arm)
        _destroy_location(target, arm)
