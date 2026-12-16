"""Princess's physical-attack terms of the path score (Java ``BasicPathRanker``).

Three terms, each a port of the Java code that computes it for one ranked path
(upstream 9ce93f8d46; T-213):

- **her best physical attack** (``my_physical_damage``,
  ``calculateMyPhysicalDamagePotential``, BasicPathRanker.java:823-853): when
  the enemy has moved and the path ends within one hex of it, the best of her
  right kick, her two punches together and each club (``getClubs``: the
  Preta's retractable blade), each a ``PhysicalInfo`` (PhysicalInfo.java:
  252-374) built on FireControl's *guess* of the to-hit number
  (``guessToHitModifierPhysical``, FireControl.java:553-711), not on the
  attack's real legality, at plain expected damage P(hit) x damage (kick
  ``floor(weight / 5)``, punch ``ceil(weight / 10)``, no P > 0.5 gate). It
  goes into the path's damage estimate (``FiringPhysicalDamage.physicalDamage``,
  inside the bravery term and the tie-break's expected damage).
- **the enemy's physical threat** (``their_physical_threat``,
  ``calculateEnemyPhysicalThreat``, :704-742): the same attacks with the roles
  swapped (the enemy as it stands at the path's end state), each priced
  expected damage + expected crits x 30 + expected pilot hits x 100 + kill
  odds x 1000 on the hit table their levels give (``PhysicalHitTable``),
  from the enemy's direction relative to her end facing; added to the expected
  damage taken.
- **the enemy flanking and kicking** (``flank_kick_damage``, ``canFlankAndKick``
  in ``evaluateUnmovedEnemy``, :282-301 / :377-379): when the enemy has not
  moved, ``ceil(weight / 5) * 0.25`` if any of nine (hex, facing) combinations
  behind or beside the path's end is among the enemy's potential end
  positions; added to the expected damage taken.

The guess reads some of its inputs from the units' *current* state, not from
the path, and that is ported as Java has it: the woods along the line of sight
between the units' current hexes (``LosEffects.calculateLOS(game, shooter,
target)``: light + heavy + ultra woods hexes, each 1, on top of the target hex's
woods level). The elevation checks are at absolute levels from the states
(FireControl.java:604-618): the path's end elevation
(``MovePath.getFinalElevation``, ``path_end_elevation``) and stance, the
enemy's own elevation (``Entity.getElevation()``); her own attacks' target is
``EntityState(Targetable)`` (standing, immobile, facing 0). The units' own
elevations are an observation dict's ``elevation`` (Java's observation carries
it; the sim's callers add it, ``obs_with_elevation``), else the elevation a
move puts a unit at in its hex. The woods count draws each unit at its own
elevation on a building hex too (inside, on the roof, in the basement; since
buildings step B4), and through the building when both are inside it
(``los.java_los``).
"""

from __future__ import annotations

import math
from typing import NamedTuple

from megamek_gym.reward import hex_distance as _hex_distance_math, weapon_unusable
from megamek_gym.sim.board import Board, Terrain
from megamek_gym.sim.firing import java_hex_direction, target_movement_modifier, to_hit_probability
from megamek_gym.sim.heat import compute_water_heat_bonus
from megamek_gym.sim.los import (
    _degree, _intervening, _intervening_split, _mek_elevation, _translated, java_los,
    los_in_building,
)
from megamek_gym.sim.unit import LOC_NAMES, Location

_FLANK_DISCOUNT = 0.25    # evaluateUnmovedEnemy's damageDiscount

# Compute.getAttackerMovementModifier (no special pilot abilities)
_ATTACKER_MOVE_MOD = {"none": 0, "walk": 1, "run": 2, "jump": 3, "skid": 3}
_JAVA_MOVE_TYPES = {"MOVE_NONE": "none", "MOVE_WALK": "walk", "MOVE_RUN": "run",
                    "MOVE_JUMP": "jump", "MOVE_SPRINT": "sprint",
                    "MOVE_CAREFUL_STAND": "walk", "MOVE_SKID": "skid"}


# ---------------------------------------------------------------------------
# Unit state read off an observation dict (the sim's ``Unit.to_obs_dict`` or
# a Java observation, which carry the same fields)
# ---------------------------------------------------------------------------

def princess_view(unit) -> dict:
    """``unit.to_obs_dict()`` with the state only Princess reads: the front
    armor Java reads ARMOR_DESTROYED (-3) for, a hit having overflowed it
    (``armor_overshot``: location names; ``Unit.armor_overshot``), which her
    facing bias sums (``princess._armor_bias``), and what her physical
    guesses read off the unit (``arm_state``). Not in ``to_obs_dict``: the
    agent's observation and the rewards read the armor as 0."""
    obs = unit.to_obs_dict()
    obs["armor_overshot"] = [LOC_NAMES[loc] for loc in Location
                             if unit.armor_overshot[loc][0] and not unit.loc_destroyed[loc]]
    # her physical guesses' arms, clubs and locations (``arm_state``, T-213)
    obs.update(arm_state(unit))
    # the hold credit's heat-sink boost (``princess_hold``, T-331): Java's
    # ``DamageProfile`` reads the crew's gunnery, each weapon's heat and
    # cluster rack, ``getHeatCapacity`` and, standing in water,
    # ``getHeatCapacityWithWater`` (the sinks underwater: depth 1 or 2+)
    obs["gunnery"] = unit.template.gunnery
    obs["heat_capacity"] = unit.heat_capacity
    obs["water_bonus_1"] = compute_water_heat_bonus(unit, 1)
    obs["water_bonus_deep"] = compute_water_heat_bonus(unit, 2)
    # the water hazard's fall-contingent breaches (``princess_hazard``, T-334):
    # ``getBasePilotingRoll`` of the unit as it stands
    obs["piloting_target"] = unit.base_piloting_target()
    for wd, w in zip(obs["weapons"], unit.template.weapons):
        wd["heat"] = w.heat
        if w.is_cluster:
            wd["cluster_size"], wd["per_missile"] = w.cluster_size, w.damage
    return obs


def obs_with_elevation(unit, board: Board) -> dict:
    """``princess_view(unit)`` with the unit's own elevation above its hex
    (``elevation.unit_elevation``; Java's observation field ``elevation``),
    which the physical guess reads."""
    from megamek_gym.sim.elevation import unit_elevation
    obs = princess_view(unit)
    obs["elevation"] = unit_elevation(unit, board)
    # what the kick guess reads off the entity (hasHipCrit, hasWorkingSystem:
    # Unit.kick_leg_state), not off Java's observation fields
    obs.update(unit.kick_leg_state())
    return obs


def _own_elevation(obs: dict, board: Board) -> int:
    """The unit's ``Entity.getElevation()``: the observation's ``elevation``,
    else where a move puts a unit in its hex."""
    e = obs.get("elevation")
    return _mek_elevation(board, obs["x"], obs["y"]) if e is None else e


_ARMOR_DOOMED = -2       # IArmorState.ARMOR_DOOMED: destroyed this phase


def _internal(obs: dict, name: str) -> int | None:
    for loc in obs.get("armor", []):
        if loc.get("location") == name:
            return loc.get("internal")
    return None


def _loc_bad(obs: dict, name: str) -> bool:
    """Java ``isLocationBad`` of a leg (Entity.java:4190-4193): destroyed
    before the current phase. The sim's flag (``Unit.leg_bad``), else no
    internal structure left on a Java observation, whose ``internal`` is
    ``getInternal``: ``ARMOR_DOOMED`` (-2) for a location lost this phase,
    which is not bad until ``applyDamage``."""
    key = {"RL": "right_leg", "LL": "left_leg"}[name]
    leg = obs.get("crit_state", {}).get(key, {})
    if "destroyed" in leg:
        return bool(leg["destroyed"])
    for loc in obs.get("armor", []):
        if loc.get("location") == name:
            internal = loc.get("internal", 1)
            return (internal <= 0 and internal != _ARMOR_DOOMED
                    and loc.get("internal_max", 1) > 0)
    return False


def _has_hip_crit(obs: dict) -> bool:
    """Java ``Mek.hasHipCrit``: a leg that is not bad with its hip slot
    destroyed or breached (``getGoodCriticalSlots`` == 0). The sim's
    ``hip_crit`` (``Unit.kick_leg_state``) when the dict has it; else from a
    Java observation's ``getBadCriticalSlots`` (which also counts a missing
    hip, which ``hasHipCrit`` does not)."""
    if "hip_crit" in obs:
        return bool(obs["hip_crit"])
    cs = obs.get("crit_state", {})
    for key, loc in (("right_leg", "RL"), ("left_leg", "LL")):
        if cs.get(key, {}).get("hip_hits", 0) > 0 and not _loc_bad(obs, loc):
            return True
    return False


def _right_leg_mod(obs: dict) -> int:
    """Upper leg +2, lower leg +2, foot +1 for each actuator of the right leg
    that is not working (``hasWorkingSystem``: a slot hit or destroyed, at
    once; a leg destroyed by damage has none working). The sim's
    ``right_leg_damaged`` (``Unit.kick_leg_state``) when the dict has it;
    else a Java observation's slot counts (``getBadCriticalSlots``: from
    ``applyDamage`` on)."""
    if "right_leg_damaged" in obs:
        upper, lower, foot = obs["right_leg_damaged"]
        return 2 * upper + 2 * lower + foot
    if _loc_bad(obs, "RL") or _internal(obs, "RL") == _ARMOR_DOOMED:
        return 5
    leg = obs.get("crit_state", {}).get("right_leg", {})
    return (2 * (leg.get("upper_leg_hits", 0) > 0) + 2 * (leg.get("lower_leg_hits", 0) > 0)
            + (leg.get("foot_hits", 0) > 0))


def _in_weapon_range(obs: dict) -> bool:
    """``guessToHitModifierHelperForAnyAttack``'s range check at distance 1:
    ``Princess.getMaxWeaponRange`` = ``Entity.getMaxWeaponRange``, whose
    "account for physical attacks" floor of 1 applies only when
    ``getEntityType() == ETYPE_MEK`` — false for a ``BipedMek``
    (``ETYPE_MEK | ETYPE_BIPED_MEK``) — so a mek with no ready weapon (every
    weapon destroyed; ``Mounted.isReady`` does not look at ammunition) cannot
    kick in the guess. The loop runs over every ``WeaponMounted``, the AMS
    included (the Preta's Inner Sphere ``ISAMS``, "ISAntiMissileSystem" in
    its MTF: short to extreme range 1, ISAMS.java:66-69): Java's observation
    lists it among the weapons, the sim's carries it as ``ams_ready``."""
    if obs.get("ams_ready"):
        return True
    return any(not weapon_unusable(w, obs) for w in obs.get("weapons", []))


def _movement_type(obs: dict) -> str:
    mt = obs.get("movement_type")
    if mt is None:
        mt = _JAVA_MOVE_TYPES.get(obs.get("moved", "MOVE_NONE"), "none")
    return mt


def _weight(obs: dict) -> float:
    return float(obs.get("tonnage", obs.get("weight", 50)))


def path_movement_type(move: dict, walk_mp: int, unit_obs: dict | None = None) -> str:
    """Java ``MovePath.getLastStepMovementType`` of a sim move. A prone unit
    with 1 run MP that gets up runs (MoveStep.java:2297-2303: a mek with 1 MP
    may stand, as a run)."""
    if move.get("is_sprint"):
        return "sprint"
    if move.get("is_jump"):
        return "jump"
    if move["mp_used"] == 0:
        return "none"
    if (unit_obs is not None and unit_obs.get("prone") and unit_obs.get("mp_run") == 1
            and not path_final_prone(move, unit_obs)):
        return "run"
    return "walk" if move["mp_used"] <= walk_mp else "run"


def path_final_prone(move: dict, unit_obs: dict) -> bool:
    """Java ``MovePath.getFinalProne``: a prone unit stays down on a move that
    spends no MP (the sim's game: also with a destroyed gyro), and on one of
    Princess's prone turns (``princess_paths``: ``"prone": True``)."""
    if not unit_obs.get("prone"):
        return False
    if move.get("prone"):
        return True
    gyro = unit_obs.get("crit_state", {}).get("gyro_hits", 0)
    return move["mp_used"] == 0 or (gyro >= 2 and not move.get("is_jump"))


# ---------------------------------------------------------------------------
# Line of sight: woods counts of LosEffects.calculateLOS
# ---------------------------------------------------------------------------

def _abs_height(board: Board, x: int, y: int, prone: bool, elev: int | None = None) -> int:
    """``hex level + entity elevation + height`` (Mek height 1, prone 0); the
    elevation is the unit's own (*elev*, an observation's) on a building hex
    (inside it, on its roof, in its basement: buildings step B4), else where
    a move puts a unit in the hex."""
    if elev is None or not board.has_building(x, y):
        elev = _mek_elevation(board, x, y)
    return board.elevation(x, y) + elev + (0 if prone else 1)


def _hex_woods(board: Board, hx: int, hy: int, ax: int, ay: int, tx: int, ty: int,
               att_h: int, tgt_h: int) -> tuple[int, int, bool]:
    """(light, heavy, blocked) of one intervening hex (``losForCoords``)."""
    if not board.in_bounds(hx, hy) or (hx, hy) == (ax, ay) or (hx, hy) == (tx, ty):
        return 0, 0, False
    hex_el = board.elevation(hx, hy)
    max_h = max(att_h, tgt_h)
    att_adj = _hex_distance_math(ax, ay, hx, hy) == 1
    tgt_adj = _hex_distance_math(tx, ty, hx, hy) == 1
    total_el = hex_el + (board.building_elev(hx, hy) if board.has_building(hx, hy) else 0)
    blocked = (total_el > max_h or (total_el > att_h and att_adj)
               or (total_el > tgt_h and tgt_adj))
    terrain = board.terrain(hx, hy)
    if terrain not in (Terrain.LIGHT_WOODS, Terrain.HEAVY_WOODS):
        return 0, 0, blocked
    terrain_el = hex_el + 2
    if (terrain_el > max_h or (terrain_el > att_h and att_adj)
            or (terrain_el > tgt_h and tgt_adj)):
        return (1, 0, blocked) if terrain == Terrain.LIGHT_WOODS else (0, 1, blocked)
    return 0, 0, blocked


def los_woods_count(board: Board, ax: int, ay: int, a_prone: bool,
                    tx: int, ty: int, t_prone: bool,
                    a_elev: int | None = None, t_elev: int | None = None) -> int:
    """Intervening light + heavy woods hexes on Java's line of sight from the
    attacker's hex to the target's (``LosEffects.calculateLOS``; the counts
    ``guessToHitModifierHelperForAnyAttack`` adds, each hex 1). A divided line
    takes the side with the larger modifier (``losDivided``: light + 2 x heavy,
    impossible when blocked or over 2), the right side on a tie, and stops
    before the split hexes when the shared hexes alone already block the line.
    No woods when either unit is under water. *a_elev* / *t_elev*: the
    units' own elevations (``_abs_height``); both units inside a building:
    Java's line through it (``los.java_los``, ``thruBldg``)."""
    if (ax, ay) == (tx, ty):
        return 0
    att_h = _abs_height(board, ax, ay, a_prone, a_elev)
    tgt_h = _abs_height(board, tx, ty, t_prone, t_elev)
    if att_h < board.elevation(ax, ay) or tgt_h < board.elevation(tx, ty):
        return 0        # underwater combat: woods are not checked
    if (board.has_any_building
            and los_in_building(board, ax, ay, att_h - board.elevation(ax, ay))
            and los_in_building(board, tx, ty, tgt_h - board.elevation(tx, ty))):
        j = java_los(board, ax, ay, att_h, 0 if a_prone else 1, tx, ty, tgt_h,
                     0 if t_prone else 1, both_inside=True)
        return j.light + j.heavy
    if _degree(ax, ay, tx, ty) % 60 != 30:
        light = heavy = 0
        for hx, hy in _intervening(ax, ay, tx, ty, board.neighbor_table):
            lw, hw, _ = _hex_woods(board, hx, hy, ax, ay, tx, ty, att_h, tgt_h)
            light += lw
            heavy += hw
        return light + heavy
    line = _intervening_split(ax, ay, tx, ty)
    light = heavy = 0
    blocked = False
    for i in range(3, len(line) - 2, 3):
        lw, hw, bl = _hex_woods(board, *line[i], ax, ay, tx, ty, att_h, tgt_h)
        light += lw
        heavy += hw
        blocked = blocked or bl
    if blocked or light + 2 * heavy > 2:
        return light + heavy    # losDivided returns before the split hexes
    sides = [[0, 0, False], [0, 0, False]]
    for i in range(1, len(line) - 2, 3):
        for s in (0, 1):
            lw, hw, bl = _hex_woods(board, *line[i + s], ax, ay, tx, ty, att_h, tgt_h)
            sides[s][0] += lw
            sides[s][1] += hw
            sides[s][2] = sides[s][2] or bl

    def value(side) -> float:
        lw, hw, bl = side
        if bl or lw + 2 * hw > 2:
            return math.inf
        return lw + 2 * hw

    chosen = sides[0] if value(sides[0]) > value(sides[1]) else sides[1]
    return light + heavy + chosen[0] + chosen[1]


# ---------------------------------------------------------------------------
# The unit state the physical guess reads: arms, clubs, locations
# ---------------------------------------------------------------------------

_ARM_LOCS = (Location.RA, Location.LA)     # arm index 0 = right, 1 = left (melee.py's)
# Physical weapons of the supported units (Entity.getClubs: misc with F_CLUB,
# MiscType.java:4152): name -> (ClubAttackAction.getHitModFor,
# ClubAttackAction.getDamageFor as a function of the weight)
_CLUBS = {"Retractable Blade": (-2, lambda w: int(math.ceil(w / 10.0)))}   # ClubAttackAction.java:117-118, 239-245
_WET = 2                                   # ILocationExposureStatus.WET


def _template(obs: dict):
    from megamek_gym.sim.unit import UNIT_TEMPLATES
    return UNIT_TEMPLATES.get(f"{obs.get('chassis', '')} {obs.get('model', '')}")


def arm_state(unit) -> dict:
    """What the punch / club guess reads off the unit itself (Java
    FireControl.guessToHitModifierPhysical, FireControl.java:626-670), in the
    dict ``princess_view`` builds: per arm (0 = right, 1 = left) ``isLocationBad``
    and ``hasWorkingSystem`` of the shoulder, upper arm, lower arm and hand
    (a slot destroyed, or of a location destroyed by damage; a missing
    actuator of the template is not working); the unit's clubs (name,
    location) and its locations' ``isLocationBad`` (the threat's crit loop,
    PhysicalInfo.java:350-358)."""
    t = unit.template
    arms = []
    for i, loc in enumerate(_ARM_LOCS):
        lost = unit.loc_destroyed[loc] and loc not in unit.blown_off_locs
        arms.append([bool(unit.loc_destroyed[loc] and loc not in unit.locs_lost_this_phase),
                     not (unit.shoulder_destroyed[i] or lost),
                     not (unit.upper_arm_destroyed[i] or lost),
                     t.has_lower_arm[i] and not (unit.lower_arm_destroyed[i] or lost),
                     t.has_hand[i] and not (unit.hand_destroyed[i] or lost)])
    return {"arms": arms,
            "clubs": [(e.name, int(e.location)) for e in t.equipment if e.name in _CLUBS],
            "loc_bad": [bool(unit.loc_destroyed[loc] and loc not in unit.locs_lost_this_phase)
                        for loc in Location]}


def _loc_bad_any(obs: dict, i: int) -> bool:
    if "loc_bad" in obs:
        return bool(obs["loc_bad"][i])
    for a in obs.get("armor", []):
        if a.get("location") == LOC_NAMES[i]:
            internal = a.get("internal", 1)
            return internal <= 0 and internal != _ARMOR_DOOMED and a.get("internal_max", 1) > 0
    return False


def _arms(obs: dict) -> list:
    """``arm_state``'s ``arms``; for a dict without it, the template's
    actuators intact (all present for a dict that names no supported unit)
    and the arm's location as the armor reads it."""
    if "arms" in obs:
        return obs["arms"]
    t = _template(obs)
    lower = t.has_lower_arm if t is not None else (True, True)
    hand = t.has_hand if t is not None else (True, True)
    return [[_loc_bad_any(obs, int(loc)), True, True, lower[i], hand[i]]
            for i, loc in enumerate(_ARM_LOCS)]


def _clubs(obs: dict) -> list:
    if "clubs" in obs:
        return obs["clubs"]
    t = _template(obs)
    return [] if t is None else [(e.name, int(e.location)) for e in t.equipment if e.name in _CLUBS]


def _punch_base(obs: dict, arm: int) -> int | None:
    """The punch's own part of the guess (FireControl.java:626-647): impossible
    without the arm or its shoulder, else piloting + 2 upper arm + 2 lower arm
    + 1 hand for each actuator not working. The no-arms quirk is inert
    (quirks off)."""
    bad, shoulder, upper, lower, hand = _arms(obs)[arm]
    if bad or not shoulder:
        return None
    return obs.get("piloting", 5) + 2 * (not upper) + 2 * (not lower) + (not hand)


def _club_parts(obs: dict) -> tuple:
    """((to-hit part, damage) per club): FireControl.java:648-671 (piloting +
    the weapon's modifier + 2 upper / 2 lower arm actuator not working when
    arm-mounted; no arc but the forward one, no arm or extension check) and
    ``ClubAttackAction.getDamageFor`` (halved, integer, when the club's
    location is WET now, ClubAttackAction.java:200-202)."""
    out = []
    w = _weight(obs)
    arms = _arms(obs)
    exposure = {a.get("location"): a.get("exposure", 0) for a in obs.get("armor", [])}
    for name, loc in _clubs(obs):
        mod, dmg = _CLUBS[name]
        base = obs.get("piloting", 5) + mod
        if loc in (int(Location.RA), int(Location.LA)):
            _bad, _sh, upper, lower, _hand = arms[0 if loc == int(Location.RA) else 1]
            base += 2 * (not upper) + 2 * (not lower)
        d = dmg(w)
        if exposure.get(LOC_NAMES[loc], 0) == _WET:
            d //= 2
        out.append((base, d))
    return tuple(out)


def _target_locations(obs: dict) -> tuple:
    """Per location (Mek order HD..LL): (``isLocationBad``, front armor, rear
    armor, internal structure), negative readings (destroyed, n/a) as 0
    (PhysicalInfo.java:363-371; ``Mek.getArmor(loc, rear)``: the rear only
    where the location has one, the torsos)."""
    by = {a.get("location"): a for a in obs.get("armor", [])}
    out = []
    for i, name in enumerate(LOC_NAMES):
        a = by.get(name, {})
        front = max(0, a.get("armor", 0))
        rear = max(0, a.get("rear_armor", 0)) if i in (1, 2, 3) else front
        out.append((_loc_bad_any(obs, i), front, rear, max(0, a.get("internal", 0))))
    return tuple(out)


# ---------------------------------------------------------------------------
# PhysicalInfo's valuation (PhysicalInfo.initDamage, ProbabilityCalculator)
# ---------------------------------------------------------------------------

_ROLL_TWO = 0.028                # PhysicalInfo.java:330
_EXPECTED_CRIT_HITS = 0.611      # ProbabilityCalculator.getExpectedCriticalHitCount
_CRIT_WEIGHT = 30.0              # BasicPathRanker PHYSICAL_CRIT_WEIGHT (:116)
_PILOT_HIT_WEIGHT = 100.0        # PHYSICAL_PILOT_HIT_WEIGHT (:115)
_DESTRUCTION_FACTOR = 1000       # UNIT_DESTRUCTION_FACTOR (:106)
_HEAD, _CT = 0, 1
# Mek.getInnerLocation (Mek.java:499-506)
_INNER = (0, 1, 1, 1, 2, 3, 2, 3)

# ProbabilityCalculator's tables, Mek location order: (front, right side, left side)
_TABLES = {
    "normal": ((1 / 36, 7 / 36, 5 / 36, 5 / 36, 5 / 36, 5 / 36, 4 / 36, 4 / 36),
               (1 / 36, 5 / 36, 7 / 36, 4 / 36, 7 / 36, 3 / 36, 7 / 36, 3 / 36),
               (1 / 36, 5 / 36, 4 / 36, 7 / 36, 3 / 36, 7 / 36, 3 / 36, 7 / 36)),
    "punch": ((1 / 6, 1 / 6, 1 / 6, 1 / 6, 1 / 6, 1 / 6, 0, 0),
              (1 / 6, 1 / 6, 2 / 6, 0, 2 / 6, 0, 0, 0),
              (1 / 6, 1 / 6, 0, 2 / 6, 0, 2 / 6, 0, 0)),
    "kick": ((0, 0, 0, 0, 0, 0, 3 / 6, 3 / 6),
             (0, 0, 0, 0, 0, 0, 1.0, 0),
             (0, 0, 0, 0, 0, 0, 0, 1.0)),
}


def _hit_probability(table: str, direction: int, loc: int) -> float:
    """``ProbabilityCalculator.getHitProbability(hitTable, attackedFromFacing,
    location)``: front table from 5, 0, 1 and 3, the right side from 2, the
    left side otherwise."""
    front, right, left = _TABLES[table]
    if direction in (5, 0, 1, 3):
        return front[loc]
    if direction == 2:
        return right[loc]
    return left[loc]


def threat_value(tn: int | None, dmg: int, table: str, direction: int, locs: tuple) -> float:
    """``physicalThreatValue`` (BasicPathRanker.java:731-742) of one attack:
    ``PhysicalInfo`` (PhysicalInfo.java:252-374; impossible above 12: every
    part 0) expected damage + crits x 30 + pilot hits x 100 + kill odds x
    1000, in Java's operation order; *locs* the target's
    ``_target_locations``."""
    if tn is None or tn > 12:
        return 0.0
    p = to_hit_probability(tn)
    crit = _ROLL_TWO * _EXPECTED_CRIT_HITS * p
    kill = 0.0
    pilot = _hit_probability(table, direction, _HEAD) * p
    for i in range(8):
        hl = i
        while locs[hl][0] and hl != _CT and hl != _HEAD:
            hl = _INNER[hl]
        hp = _hit_probability(table, direction, hl)
        _bad, front, rear, internal = locs[hl]
        armor = rear if direction == 3 else front
        if dmg > armor + internal:
            crit = crit + hp * p
            if hl == _HEAD or hl == _CT:
                kill = kill + hp * p
        elif dmg > armor:
            crit = crit + hp * _EXPECTED_CRIT_HITS * p
    return p * dmg + crit * _CRIT_WEIGHT + pilot * _PILOT_HIT_WEIGHT + kill * _DESTRUCTION_FACTOR


def expected_damage(tn: int | None, dmg: int) -> float:
    """``PhysicalInfo.getExpectedDamage``: P(hit) x damage, 0 when impossible
    (no gate: upstream 9ce93f8d46)."""
    if tn is None or tn > 12:
        return 0.0
    return to_hit_probability(tn) * dmg


# ---------------------------------------------------------------------------
# Per-decision context and the terms
# ---------------------------------------------------------------------------

class PhysicalContext(NamedTuple):
    """What the terms need of one Princess decision."""
    moved: bool                 # enemy evaluated as moved (evaluateMovedEnemy)
    ex: int
    ey: int
    walk_mp: int
    # her attacks at the enemy (target: EntityState(Targetable), standing,
    # immobile, facing 0)
    my_any: int | None          # guessToHitModifierHelperForAnyAttack's path-independent part; None = impossible
    my_kick: int | None         # the right kick's own part (piloting - 2 + leg actuators); None: hip
    my_punch: tuple             # (right, left) punch parts, None = impossible
    my_clubs: tuple             # ((to-hit part, damage), ...)
    my_kick_dmg: int            # floor(weight / 5)
    my_punch_dmg: int           # ceil(weight / 10)
    my_elev: int                # Princess's current elevation above her hex
    tgt_elev: int               # enemy's base level
    # the enemy's attacks at her path end (shooter: EntityState(enemy))
    their_any: int | None
    their_kick: int | None
    their_punch: tuple
    their_clubs: tuple
    their_kick_dmg: int
    their_punch_dmg: int
    their_facing: int           # enemy's secondary facing
    att_elev: int               # enemy's base level
    their_woods_los: int        # woods on the line enemy -> Princess (current hexes)
    my_locs: tuple              # her locations as the enemy's target (_target_locations)
    # the flank kick
    flank_dmg: float
    enemy_ends: frozenset | None


def physical_context(unit_obs: dict, enemy_obs: dict, board: Board, enemy_has_moved: bool,
                     enemy_ends=None) -> PhysicalContext:
    """The decision's constants: everything that does not depend on the path."""
    ux, uy = unit_obs["x"], unit_obs["y"]
    ex, ey = enemy_obs["x"], enemy_obs["y"]
    u_prone = bool(unit_obs.get("prone"))
    e_prone = bool(enemy_obs.get("prone"))
    # EntityState.isImmobile = Entity.isImmobile: shut down or pilot unconscious
    u_immobile = bool(unit_obs.get("shutdown") or unit_obs.get("crew_unconscious"))

    # her attacks: PhysicalInfo(me, EntityState(path), enemy, null): initDamage
    # builds the missing target state as ``new EntityState(getTarget())``,
    # and getTarget() is a Targetable, so the Targetable constructor runs
    # (EntityState.java:71-86): immobile (-4), not prone, facing 0, no
    # movement (no TMM) -- whatever the enemy did.
    my_any: int | None = None
    if _in_weapon_range(unit_obs):
        my_any = -4 + _woods_mod(board, ex, ey, los_woods_count(
            board, ux, uy, u_prone, ex, ey, e_prone,
            _own_elevation(unit_obs, board), _own_elevation(enemy_obs, board)))
    my_kick = None if _has_hip_crit(unit_obs) else (
        unit_obs.get("piloting", 5) - 2 + _right_leg_mod(unit_obs))
    tgt_elev = board.elevation(ex, ey) + _own_elevation(enemy_obs, board)

    # the enemy's attacks: guessToHitModifierPhysical(enemy, EntityState(enemy), me, path);
    # a prone shooter can make none of them (FireControl.java:633, 654, 677)
    their_any: int | None = None
    e_mt = _movement_type(enemy_obs)
    if not e_prone and e_mt in _ATTACKER_MOVE_MOD and _in_weapon_range(enemy_obs):
        their_any = _ATTACKER_MOVE_MOD[e_mt]
        if u_immobile:
            their_any -= 4
    their_kick = None if _has_hip_crit(enemy_obs) else (
        enemy_obs.get("piloting", 5) - 2 + _right_leg_mod(enemy_obs))

    return PhysicalContext(
        moved=enemy_has_moved, ex=ex, ey=ey, walk_mp=unit_obs.get("mp_walk", 0),
        my_any=my_any, my_kick=my_kick,
        my_punch=(_punch_base(unit_obs, 0), _punch_base(unit_obs, 1)),
        my_clubs=_club_parts(unit_obs),
        my_kick_dmg=int(math.floor(_weight(unit_obs) / 5.0)),
        my_punch_dmg=int(math.ceil(_weight(unit_obs) / 10.0)),
        my_elev=_own_elevation(unit_obs, board), tgt_elev=tgt_elev,
        their_any=their_any, their_kick=their_kick,
        their_punch=(_punch_base(enemy_obs, 0), _punch_base(enemy_obs, 1)),
        their_clubs=_club_parts(enemy_obs),
        their_kick_dmg=int(math.floor(_weight(enemy_obs) / 5.0)),
        their_punch_dmg=int(math.ceil(_weight(enemy_obs) / 10.0)),
        their_facing=enemy_obs.get("secondary_facing", enemy_obs.get("facing", 0)),
        att_elev=tgt_elev,
        their_woods_los=los_woods_count(board, ex, ey, e_prone, ux, uy, u_prone,
                                        _own_elevation(enemy_obs, board),
                                        _own_elevation(unit_obs, board)),
        my_locs=_target_locations(unit_obs),
        flank_dmg=math.ceil(_weight(enemy_obs) / 5.0) * _FLANK_DISCOUNT,
        enemy_ends=frozenset(enemy_ends) if enemy_ends is not None else None,
    )


def board_woods_level(board: Board, x: int, y: int) -> int:
    """``hex.terrainLevel(WOODS)``: light 1, heavy 2."""
    t = board.terrain(x, y)
    return 1 if t == Terrain.LIGHT_WOODS else 2 if t == Terrain.HEAVY_WOODS else 0


def _woods_mod(board: Board, x: int, y: int, los_count: int) -> int:
    """The guess's woods modifier: ``targetHex.terrainLevel(WOODS)`` plus the
    intervening woods hexes. ``terrainLevel`` of a hex without woods is
    ``Terrain.LEVEL_NONE`` (Integer.MIN_VALUE), so the sum stays below 1 and
    the line's woods add nothing unless the target hex is wooded."""
    level = board_woods_level(board, x, y)
    return level + los_count if level >= 1 else 0


def _rel_dir(board: Board, x1: int, y1: int, x2: int, y2: int, facing: int) -> int:
    return int(((round(board.hex_bearing(x1, y1, x2, y2)) - facing * 60) % 360) // 60)


def _in_forward_arc(board: Board, x1: int, y1: int, facing: int, x2: int, y2: int) -> bool:
    """``Compute.ARC_FORWARD`` for an adjacent hex: relative angle 300-60."""
    return _rel_dir(board, x1, y1, x2, y2, facing) in (5, 0, 1)


# Arcs of an adjacent hex by relative direction (FacingArc: forward 300-60,
# right arm 300-120, left arm 240-60), arm index 0 = right, 1 = left
_FORWARD = (5, 0, 1)
_ARM_ARC = ((5, 0, 1, 2), (4, 5, 0, 1))


def path_end_elevation(move: dict, unit_obs: dict, own_elev: int, board: Board) -> int:
    """``MovePath.getFinalElevation`` (``EntityState(path).getElevation``):
    ``elevation.move_end_elevation`` on an observation dict -- the move's
    ``end_elevation`` when it carries one, the unit's own (*own_elev*) on a
    ground move that stays in its hex, else where a move puts a mek in the
    destination hex."""
    e = move.get("end_elevation")
    if e is not None:
        return e
    x, y = move["dest_x"], move["dest_y"]
    if (x, y) == (unit_obs["x"], unit_obs["y"]) and not (move.get("is_jump") or move.get("jumping")):
        return own_elev
    return _mek_elevation(board, x, y)


def _hit_table(kind: str, a_base: int, t_base: int, t_height: int) -> str:
    """``PhysicalHitTable.resolve`` (PhysicalHitTable.java:96-160) at absolute
    levels; a standing attacker (a prone one makes no attack): arms at its
    base + 1."""
    if kind == "punch":
        if a_base + 1 == t_base:
            return "normal" if t_height == 0 else "kick"
        return "punch"
    if kind == "club":
        if a_base == t_base:
            return "normal"
        if a_base < t_base:
            return "normal" if t_height == 0 else "kick"
        return "punch"
    if a_base < t_base + t_height:
        return "kick"
    return "punch" if t_height > 0 else "normal"


def _my_attacks(move: dict, unit_obs: dict, ctx: PhysicalContext, board: Board):
    """Her guessed to-hit numbers from the path's end at the enemy
    (``guessToHitModifierPhysical``, FireControl.java:553-711): (right kick,
    (right punch, left punch), (club, ...)), None for an impossible attack;
    None for all when no attack is possible. Elevations at absolute levels,
    the path's end elevation and the enemy's own, both standing
    (``PhysicalHitTable.projectedHeight`` of the states: the target's
    Targetable state is never prone)."""
    dx, dy, f = move["dest_x"], move["dest_y"], move["facing"]
    if ctx.my_any is None or board.hex_distance(dx, dy, ctx.ex, ctx.ey) > 1:
        return None
    mt = path_movement_type(move, ctx.walk_mp, unit_obs)
    if mt == "sprint" or path_final_prone(move, unit_obs):
        return None     # sprinted: automatic failure; prone: no physical attack
    any_ = ctx.my_any + _ATTACKER_MOVE_MOD[mt]
    a_base = path_end_elevation(move, unit_obs, ctx.my_elev, board) + board.elevation(dx, dy)
    t_base, t_top = ctx.tgt_elev, ctx.tgt_elev + 1
    rel = _rel_dir(board, dx, dy, ctx.ex, ctx.ey, f)     # secondary facing = final facing
    arms_reach = t_base <= a_base + 1 <= t_top
    kick = None
    if ctx.my_kick is not None and rel in _FORWARD and t_base <= a_base <= t_top:
        kick = any_ + ctx.my_kick
    punch = tuple(any_ + b if b is not None and arms_reach and rel in _ARM_ARC[i] else None
                  for i, b in enumerate(ctx.my_punch))
    clubs = tuple(any_ + b if arms_reach and rel in _FORWARD else None for b, _d in ctx.my_clubs)
    return kick, punch, clubs, a_base


def _their_attacks(move: dict, unit_obs: dict, ctx: PhysicalContext, board: Board):
    """The enemy's guessed to-hit numbers at the path's end, as
    ``_my_attacks`` (the target state: the path's end, its final prone,
    movement and hexes moved)."""
    dx, dy = move["dest_x"], move["dest_y"]
    if ctx.their_any is None or board.hex_distance(dx, dy, ctx.ex, ctx.ey) > 1:
        return None
    prone = path_final_prone(move, unit_obs)
    t_base = path_end_elevation(move, unit_obs, ctx.my_elev, board) + board.elevation(dx, dy)
    t_height = 0 if prone else 1
    a_base = ctx.att_elev
    mt = path_movement_type(move, ctx.walk_mp, unit_obs)
    any_ = ctx.their_any + target_movement_modifier(move.get("hexes_moved", 0),
                                                    is_jump=(mt == "jump"))
    if mt == "sprint":
        any_ -= 1       # TH_TAR_SPRINT (FireControl.java:433-436)
    any_ += _woods_mod(board, dx, dy, ctx.their_woods_los)
    if prone:
        any_ -= 2       # TH_TAR_PRONE_ADJ
    rel = _rel_dir(board, ctx.ex, ctx.ey, dx, dy, ctx.their_facing)
    arms_reach = t_base <= a_base + 1 <= t_base + t_height
    kick = None
    if ctx.their_kick is not None and rel in _FORWARD and t_base <= a_base <= t_base + t_height:
        kick = any_ + ctx.their_kick
    punch = tuple(any_ + b if b is not None and arms_reach and rel in _ARM_ARC[i] else None
                  for i, b in enumerate(ctx.their_punch))
    clubs = tuple(any_ + b if arms_reach and rel in _FORWARD else None for b, _d in ctx.their_clubs)
    return kick, punch, clubs, t_base, t_height


def my_kick_tn(move: dict, unit_obs: dict, ctx: PhysicalContext, board: Board) -> int | None:
    """Java's guessed to-hit number of Princess's right kick from the path's
    end at the enemy (None: impossible; the dump's ``myTn``)."""
    got = _my_attacks(move, unit_obs, ctx, board)
    return None if got is None else got[0]


def their_kick_tn(move: dict, unit_obs: dict, ctx: PhysicalContext, board: Board) -> int | None:
    """Java's guessed to-hit number of the enemy's right kick at the path's
    end (None: impossible; the dump's ``theirTn``)."""
    got = _their_attacks(move, unit_obs, ctx, board)
    return None if got is None else got[0]


def my_physical_damage(move: dict, unit_obs: dict, ctx: PhysicalContext, board: Board) -> float:
    """``calculateMyPhysicalDamagePotential`` (BasicPathRanker.java:823-853;
    moved enemy, path within one hex): the best of her right kick, both
    punches together and each club, at plain expected damage."""
    if not ctx.moved:
        return 0.0
    got = _my_attacks(move, unit_obs, ctx, board)
    if got is None:
        return 0.0
    kick, (rp, lp), clubs, _a = got
    kick_damage = expected_damage(kick, ctx.my_kick_dmg)
    punch_damage = expected_damage(lp, ctx.my_punch_dmg) + expected_damage(rp, ctx.my_punch_dmg)
    weapon_damage = 0.0
    for tn, (_b, dmg) in zip(clubs, ctx.my_clubs):
        weapon_damage = max(weapon_damage, expected_damage(tn, dmg))
    return max(weapon_damage, max(kick_damage, punch_damage))


def their_physical_threat(move: dict, unit_obs: dict, ctx: PhysicalContext, board: Board) -> float:
    """``calculateEnemyPhysicalThreat`` (BasicPathRanker.java:704-742; moved
    enemy, path within one hex): the enemy's best of its right kick, both
    punches together and each club, each priced by ``threat_value`` against
    her locations, on the hit table its levels give
    (``PhysicalHitTable.resolve``) from the direction of the enemy relative
    to her path's end facing."""
    if not ctx.moved:
        return 0.0
    got = _their_attacks(move, unit_obs, ctx, board)
    if got is None:
        return 0.0
    kick, (rp, lp), clubs, t_base, t_height = got
    dx, dy = move["dest_x"], move["dest_y"]
    direction = (java_hex_direction(dx, dy, ctx.ex, ctx.ey) - move["facing"] + 6) % 6
    a_base, locs = ctx.att_elev, ctx.my_locs
    kick_threat = threat_value(kick, ctx.their_kick_dmg, _hit_table("kick", a_base, t_base, t_height),
                               direction, locs)
    punch_table = _hit_table("punch", a_base, t_base, t_height)
    punch_threat = (threat_value(lp, ctx.their_punch_dmg, punch_table, direction, locs)
                    + threat_value(rp, ctx.their_punch_dmg, punch_table, direction, locs))
    weapon_threat = 0.0
    club_table = _hit_table("club", a_base, t_base, t_height)
    for tn, (_b, dmg) in zip(clubs, ctx.their_clubs):
        weapon_threat = max(weapon_threat, threat_value(tn, dmg, club_table, direction, locs))
    return max(weapon_threat, max(kick_threat, punch_threat))


def flank_kick_damage(move: dict, ctx: PhysicalContext) -> float:
    """``canFlankAndKick`` term of ``evaluateUnmovedEnemy``."""
    if ctx.moved or not ctx.enemy_ends:
        return 0.0
    x, y, f = move["dest_x"], move["dest_y"], move["facing"]
    behind = _translated(x, y, (f + 3) % 6)
    left = _translated(x, y, (f + 2) % 6)
    right = _translated(x, y, (f + 4) % 6)
    ends = ctx.enemy_ends
    for (hx, hy), facings in ((behind, (f, f + 1, f + 5)), (left, (f, f + 4, f + 5)),
                              (right, (f, f + 1, f + 2))):
        for g in facings:
            if (hx, hy, g % 6) in ends:
                return ctx.flank_dmg
    return 0.0
