"""Physical attack (kick/punch) resolution for the sim.

Ports the subset of Java's PhysicalCalculator and KickAttackAction/PunchAttackAction
needed for Princess AI melee decisions in 1v1 combat.

Phase order: movement → firing → **physical** → heat → end.
"""

from __future__ import annotations

import math
import random

from megamek_gym.reward import in_firing_arc
from megamek_gym.sim.board import Board, Terrain
from megamek_gym.sim.los import _degree, _mek_elevation
from megamek_gym.sim.elevation import base_level as _base_level, in_building, unit_elevation
from megamek_gym.sim.firing import (
    apply_damage, d6, determine_hit_side, effective_distance, in_same_building,
    roll_hit_location, target_movement_modifier, to_hit_probability,
)
from megamek_gym.sim.unit import (
    AUTOMATIC_FAIL,
    HIT_TABLE_KICK_FRONT, HIT_TABLE_KICK_LEFT, HIT_TABLE_KICK_REAR,
    HIT_TABLE_KICK_RIGHT, HIT_TABLE_PUNCH_FRONT, HIT_TABLE_PUNCH_LEFT,
    HIT_TABLE_PUNCH_REAR, HIT_TABLE_PUNCH_RIGHT, Location, Unit,
)


def _p_2d6_ge(tn: int) -> float:
    """P(2d6 >= tn) as Princess scores it: Java ``Compute.oddsAbove(tn) / 100``
    (its rounded-percent table, ``firing.to_hit_probability``): certain at 2 or
    below (a kick at a prone target by a unit that stood still is TN 1),
    impossible above 12."""
    return to_hit_probability(tn)


LEFT = 0
RIGHT = 1


# ---------------------------------------------------------------------------
# Eligibility
# ---------------------------------------------------------------------------

def _unit_height(unit: Unit) -> int:
    """Java ``Mek.height()``: 0 for a prone mek, 1 standing."""
    return 0 if unit.prone else 1


def kick_elevation_ok(attacker: Unit, target: Unit, board: Board) -> bool:
    """Java ``KickAttackAction.toHit``: impossible when the attacker's base is
    below the target's base or above its top ("Target elevation not in
    range"), and a prone target only from the same level (``ProneMekKick``;
    with a prone mek's height 0 the first rule already says so). A standing
    target can be kicked on the same level or one level down."""
    a = _base_level(attacker, board)
    t = _base_level(target, board)
    if a < t or a > t + _unit_height(target):
        return False
    if target.prone and t != a:
        return False
    return True


def punch_elevation_ok(attacker: Unit, target: Unit, board: Board) -> bool:
    """Java ``PunchAttackAction.toHitIsImpossible``: the attacker's arms are at
    its base + 1 (``relHeight``); impossible when the target's base is above
    them or its top below them, and a prone target only one level up
    (``ProneMekPunch``; again implied by the first rule). A standing target
    can be punched on the same level or one level up, a prone one only one
    level up -- never on the attacker's own level."""
    arms = _base_level(attacker, board) + 1
    t = _base_level(target, board)
    if t > arms or t + _unit_height(target) < arms:
        return False
    if target.prone and t != arms:
        return False
    return True


def physical_hit_table(attack_type: str, attacker: Unit, target: Unit,
                       board: Board | None) -> str:
    """Hit table of a kick / punch: "kick", "punch" or "normal" (2d6).

    ``PunchAttackAction.toHit`` ("elevation"): arms level with the target's
    base -> the full-body table against a prone target (height 0), the kick
    table against a standing one; otherwise the punch table.
    ``KickAttackAction.toHit`` (KickAttackAction.java:337-343): attacker's base
    below the target's top -> kick table; else a standing target (height > 0,
    i.e. one level down) -> punch table; else (a prone target, height 0) the
    full-body table.
    """
    if board is None:
        if attack_type == "kick":
            return "normal" if target.prone else "kick"
        return "punch"
    if attack_type == "kick":
        a = _base_level(attacker, board)
        top = _base_level(target, board) + _unit_height(target)
        if a < top:
            return "kick"
        return "punch" if _unit_height(target) > 0 else "normal"
    if _base_level(attacker, board) + 1 == _base_level(target, board):
        return "normal" if target.prone else "kick"
    return "punch"


def building_allows_physical(attacker: Unit, target: Unit, board: Board) -> bool:
    """Java ``PhysicalAttackAction.toHitIsImpossible`` (PhysicalAttackAction.
    java:140-151): a target inside a building (``Compute.isInBuilding``: below
    its hex's top, at or above its basement's floor) can be attacked only from
    inside the same building -- "Target is inside building" from outside it,
    "Target is inside different building" from inside another. An attacker
    inside a building may attack a target outside it."""
    if not in_building(target, board):
        return True
    if not in_building(attacker, board):
        return False
    return board._bldg_group[attacker.x][attacker.y] == board._bldg_group[target.x][target.y]


def building_target_levels(board: Board, x: int, y: int) -> tuple[int, int]:
    """(base, top) absolute levels of Java's ``BuildingTarget`` on hex (x, y)
    (BuildingTarget.java:124-133): elevation ``max(-depth, BRIDGE_ELEV)`` (the
    water depth; a building hex has no bridge), height ``BLDG_ELEV - 1``
    ("a height 0 building is a 1-story building")."""
    base = board._elev[x][y] - board._depth[x][y]
    return base, base + max(0, board._bldg_elev[x][y] - 1)


def can_kick_building(attacker: Unit, x: int, y: int, board: Board) -> bool:
    """``KickAttackAction.toHit`` against the ``BuildingTarget`` of hex (x, y)
    (KickAttackAction.java:155-296): one hex away, standing and able
    (``_adjacent_and_able``'s attacker checks), both legs and hips, the hex in
    the forward arc of the leg facing, the attacker's base not below the
    building's base nor above its top ("Target elevation not in range");
    then "Targeting adjacent building": an automatic hit. Not after a sprint
    (``_sprinted``)."""
    if board.hex_distance(attacker.x, attacker.y, x, y) != 1:
        return False
    if attacker.destroyed or attacker.prone or attacker.shutdown or not attacker.crew_active:
        return False
    if _sprinted(attacker):
        return False
    if attacker.loc_destroyed[Location.RL] or attacker.loc_destroyed[Location.LL]:
        return False
    if attacker.hip_hits[0] or attacker.hip_hits[1]:
        return False
    a = _base_level(attacker, board)
    base, top = building_target_levels(board, x, y)
    if a < base or a > top:
        return False
    bearing = board.hex_bearing(attacker.x, attacker.y, x, y)
    return in_firing_arc(attacker.facing, int(Location.CT), bearing)


def can_punch_building(attacker: Unit, x: int, y: int, arm_idx: int, board: Board,
                       arms_fired: set[int] | None = None,
                       secondary_facing: int | None = None,
                       arms_flipped: bool = False) -> bool:
    """``PunchAttackAction.toHit`` against the ``BuildingTarget`` of hex (x, y)
    (PunchAttackAction.java:137-296): the attacker's checks of ``can_punch``
    (arms not flipped, the arm present with its shoulder, no weapon fired from
    it, standing -- a prone mek punches only a tank in its own hex), the arms
    (base + 1) between the building's base and top, the hex in the arm's arc
    of the torso facing; then an automatic hit. Not after a sprint
    (``_sprinted``)."""
    if board.hex_distance(attacker.x, attacker.y, x, y) != 1:
        return False
    if attacker.destroyed or attacker.prone or attacker.shutdown or not attacker.crew_active:
        return False
    if _sprinted(attacker):
        return False
    if arms_flipped or (arms_fired is not None and arm_idx in arms_fired):
        return False
    arm_loc = Location.RA if arm_idx == 0 else Location.LA
    if attacker.loc_destroyed[arm_loc] or attacker.shoulder_destroyed[arm_idx]:
        return False
    arms = _base_level(attacker, board) + 1
    base, top = building_target_levels(board, x, y)
    if base > arms or top < arms:
        return False
    facing = attacker.facing if secondary_facing is None else secondary_facing
    bearing = board.hex_bearing(attacker.x, attacker.y, x, y)
    return in_firing_arc(facing, int(arm_loc), bearing)


def _sprinted(attacker: Unit) -> bool:
    """A unit that sprinted makes no physical attack, on a unit or a building:
    ``Entity.isEligibleForPhysical`` (Entity.java:10943-10946) gives it no
    physical turn, and ``Compute.getAttackerMovementModifier`` makes any
    attack an automatic failure."""
    return attacker.movement_type == "sprint"


def _adjacent_and_able(attacker: Unit, target: Unit, board: Board,
                       buildings: bool = True) -> bool:
    """Checks every physical attack shares: neither unit destroyed, the
    attacker standing, awake and not after a sprint, the target one hex away
    and in range -- ``Compute.effectiveDistance`` at most 1
    (PhysicalAttackAction.java:98): inside one building the elevation
    difference counts (Compute.java:2068-2073), so a unit a floor above or
    below is out of reach --, and (*buildings*) not inside a building the
    attacker is not in (``building_allows_physical``)."""
    # an unconscious pilot makes no physical attack (Entity.isEligibleForPhysical:
    # isActive, skip_ineligible_physical on by default)
    if attacker.destroyed or attacker.prone or attacker.shutdown or not attacker.crew_active:
        return False
    if target.destroyed:
        return False
    if _sprinted(attacker):
        return False
    if board.hex_distance(attacker.x, attacker.y, target.x, target.y) != 1:
        return False
    if effective_distance(attacker, target, board) > 1:
        return False
    return not buildings or building_allows_physical(attacker, target, board)


def can_kick(attacker: Unit, target: Unit, board: Board) -> bool:
    """Whether the attacker can kick the target at all (Java
    ``KickAttackAction.toHit`` impossibility checks, the same for either leg):
    adjacent, standing, both legs present, both hips working, target in the
    forward arc of the leg facing (Mek.getFacing, not the torso), target
    elevation in range (``kick_elevation_ok``)."""
    if not _adjacent_and_able(attacker, target, board):
        return False
    if attacker.loc_destroyed[Location.RL] or attacker.loc_destroyed[Location.LL]:
        return False
    if attacker.hip_hits[0] or attacker.hip_hits[1]:
        return False
    if not _in_forward_arc(attacker, target, board):
        return False
    return kick_elevation_ok(attacker, target, board)


def can_punch(attacker: Unit, target: Unit, arm_idx: int, board: Board,
              arms_fired: set[int] | None = None,
              secondary_facing: int | None = None,
              arms_flipped: bool = False) -> bool:
    """Whether the attacker can punch with the given arm (0=RA, 1=LA).

    Java ``PunchAttackAction.toHitIsImpossible`` / ``toHit``: arms not flipped,
    the arm present, its shoulder working, no weapon fired from it this turn,
    target elevation in range (``punch_elevation_ok``), the attacker standing,
    and the target in the arm's arc (``ARC_RIGHT_ARM`` / ``ARC_LEFT_ARM``) of
    the torso (secondary) facing: *secondary_facing*, the leg facing when not
    given. A missing lower arm or hand does not forbid it (+2 / +1 to-hit and
    half damage instead; the no-arms quirk is inert with quirks off).
    """
    if not _adjacent_and_able(attacker, target, board):
        return False
    if arms_flipped:
        return False
    if arms_fired is not None and arm_idx in arms_fired:
        return False
    arm_loc = Location.RA if arm_idx == 0 else Location.LA
    if attacker.loc_destroyed[arm_loc]:
        return False
    if attacker.shoulder_destroyed[arm_idx]:
        return False
    if not punch_elevation_ok(attacker, target, board):
        return False
    facing = attacker.facing if secondary_facing is None else secondary_facing
    bearing = board.hex_bearing(attacker.x, attacker.y, target.x, target.y)
    return in_firing_arc(facing, int(arm_loc), bearing)


def _in_forward_arc(attacker: Unit, target: Unit, board: Board) -> bool:
    """Target in the attacker's forward arc (Java ``ARC_FORWARD``, leg facing)."""
    bearing = board.hex_bearing(attacker.x, attacker.y, target.x, target.y)
    return in_firing_arc(attacker.facing, int(Location.CT), bearing)


# ---------------------------------------------------------------------------
# To-hit computation
# ---------------------------------------------------------------------------

def _common_modifiers(attacker: Unit, target: Unit, board: Board | None,
                      same_building: bool = True) -> int:
    """Java ``PhysicalAttackAction.setCommonModifiers`` for a mek against a mek:
    attacker movement, target terrain (``Compute.getTargetTerrainModifier``:
    "target in a building hex" +1 when both are inside the same building --
    ``inSameBuilding``, PhysicalAttackAction.java:171, 205; Compute.java:
    3135-3138 -- and woods),
    attacker spotting +1, target immobile -4, target movement, target prone -2
    and water partial cover +1. No cockpit term: the base is plain piloting
    ("Set the base BTH"), so the Preta's small cockpit does not enter a
    physical to-hit. The sim's game sets ``spotting`` when Princess spots
    instead of a trivial shot (T-340); her spot action without a plan is not
    ported (T-057)."""
    tn = _attacker_movement_mod(attacker)
    if getattr(attacker, "spotting", False):
        tn += 1
    if board is not None:
        tn += _target_woods_modifier(target, board)
        if same_building and board.has_any_building and in_same_building(attacker, target, board):
            tn += 1
    if getattr(target, "immobile", False) or target.shutdown:
        tn -= 4
    tn += target_movement_modifier(target.moved_hexes,
                                   is_jump=(target.movement_type == "jump"))
    if target.movement_type == "skid":
        tn += 2     # "target skidded" (Compute.getTargetMovementModifier, Compute.java:2987-2989)
    elif target.movement_type == "sprint":
        tn -= 1     # "target sprinted" (Compute.getTargetMovementModifier, Compute.java:2991-2995)
    if target.prone:
        tn -= 2
    # "target has partial cover": a standing mek at elevation -1 in water
    # whose depth equals its height (depth 1)
    if (board is not None and not target.prone
            and unit_elevation(target, board) == -1
            and board.water_depth(target.x, target.y) == 1):
        tn += 1
    return tn


def _target_woods_modifier(target: Unit, board: Board) -> int:
    """Woods in the target's hex (Java ``getTargetTerrainModifier``): +1 light,
    +2 heavy, unless the unit is above the woods (``relHeight() + 1 >
    foliage_elev``; every supported board's woods have foliage_elev 2, as
    ``los`` assumes)."""
    terrain = board.terrain(target.x, target.y)
    if terrain not in (Terrain.LIGHT_WOODS, Terrain.HEAVY_WOODS):
        return 0
    rel_height = unit_elevation(target, board) + _unit_height(target)
    if rel_height + 1 > 2:
        return 0
    return 1 if terrain == Terrain.LIGHT_WOODS else 2


def compute_kick_tn(attacker: Unit, target: Unit, leg_idx: int,
                    board: Board | None = None) -> int | None:
    """Kick to-hit number for one leg (0=RL, 1=LL): Java
    ``KickAttackAction.toHit``. None if the leg cannot kick.

    Base piloting - 2 (``TWRulesPhysical.getKickModifier``), the common
    modifiers (``_common_modifiers``; terrain only with *board*), +2 / +2 / +1
    for each upper leg / lower leg / foot actuator not working in **either**
    leg, stacking across the legs (``getLegLocs``: both legs of a biped,
    KickAttackAction.java:381-392)."""
    leg_loc = Location.RL if leg_idx == 0 else Location.LL
    if attacker.loc_destroyed[leg_loc]:
        return None
    if attacker.hip_hits[0] or attacker.hip_hits[1]:
        return None
    tn = attacker.template.piloting - 2
    tn += _common_modifiers(attacker, target, board)
    for leg in (0, 1):      # Mek.LOC_RIGHT_LEG, LOC_LEFT_LEG
        if attacker.upper_leg_destroyed[leg]:
            tn += 2
        if attacker.lower_leg_destroyed[leg]:
            tn += 2
        if attacker.foot_destroyed[leg]:
            tn += 1
    return tn


def _lower_arm_working(unit: Unit, arm_idx: int) -> bool:
    return unit.template.has_lower_arm[arm_idx] and not unit.lower_arm_destroyed[arm_idx]


def _hand_working(unit: Unit, arm_idx: int) -> bool:
    return unit.template.has_hand[arm_idx] and not unit.hand_destroyed[arm_idx]


def compute_punch_tn(attacker: Unit, target: Unit, arm_idx: int,
                     board: Board | None = None) -> int | None:
    """Punch to-hit number for one arm (0=RA, 1=LA): Java
    ``PunchAttackAction.toHit``. None if the arm or its shoulder is gone.

    Base piloting, the common modifiers, +2 upper arm actuator destroyed, +2
    lower arm actuator missing or destroyed, +1 hand actuator missing or
    destroyed (cumulative; no claws in the supported units)."""
    arm_loc = Location.RA if arm_idx == 0 else Location.LA
    if attacker.loc_destroyed[arm_loc]:
        return None
    if attacker.shoulder_destroyed[arm_idx]:
        return None
    tn = attacker.template.piloting
    tn += _common_modifiers(attacker, target, board)
    if attacker.upper_arm_destroyed[arm_idx]:
        tn += 2
    if not _lower_arm_working(attacker, arm_idx):
        tn += 2
    if not _hand_working(attacker, arm_idx):
        tn += 1
    return tn


def _attacker_movement_mod(attacker: Unit) -> int:
    """Attacker movement modifier for physical attacks (same as weapons)."""
    if attacker.movement_type in ("jump", "skid"):
        return 3    # "attacker ran and skidded": +3 (Compute.java:2812-2813)
    elif attacker.movement_type == "run":
        return 2
    elif attacker.movement_type == "walk":
        return 1
    return 0


# ---------------------------------------------------------------------------
# Accidental charge of a skid (TWGameManager.processSkid)
# ---------------------------------------------------------------------------

def skid_charge_to_hit(attacker: Unit, target: Unit, board: Board,
                       src: tuple[int, int], att_elevation: int,
                       tgt_elevation: int | None = None,
                       ) -> tuple[int | None, str, str]:
    """To-hit of a skid's accidental charge: Java ``ChargeAttackAction.toHit
    (game, true)`` (ChargeAttackAction.java:87-395) for a mek skidding from
    hex *src* at elevation *att_elevation* (above *src*'s surface) into
    *target*'s hex (*tgt_elevation*: the target's elevation above its hex,
    default ``los._mek_elevation``). Returns (target number, None when impossible; hit table;
    side table of the target).

    - Impossible (:229-232) when the attacker's base is above the target's top
      or its top below the target's base, both read against the target hex's
      level (:151-167: the attacker's elevation + the *target* hex's level,
      off a bridge deck the deck's height taken off; a prone mek's height 0).
      Impossible too (:253-260) when the target is inside a building
      (``Compute.isInBuilding``: below its hex's top, at or above its
      basement's floor) and the attacker is not inside the same building
      (the attacker's elevation read at its own hex *src*). The other checks
      of the action do not reach the sim's units: no friendly fire test for a
      skid (:132), adjacent by construction, a mek target (:212 is skipped for
      a skid).
    - Base piloting skill, "Charge" +0 (:277-280); attacker movement from
      ``entity.moved`` (:283), which is still MOVE_NONE during the skid: the
      move's type is set after ``processSkid`` returns (MovePathHandler.java:
      2588-2607; reset each round, Entity.java:7193-7194), so +0; target
      movement (``Compute.getTargetMovementModifier``: hexes moved, +1 jumped,
      +2 skidded); target terrain (woods; no building modifier: no unit
      inside); attacker spotting +1; piloting differential; target prone -2;
      water partial cover +1; target immobile -4 (:286-339); "unintentional
      charge" +3 (:342-344). Pilot abilities (:346) and evasion are not in the
      harness.
    - Side table ``te.sideTable(src)`` (:354). Hit table (:358-365): the punch
      table against a mek in depth-1 water partial cover, the kick table when
      the attacker is lower than the target (a prone mek's height 0 against a
      standing one), else the full-body table.
    """
    sx, sy = src
    tx, ty = target.x, target.y
    t_level = board.elevation(tx, ty)
    if board.on_bridge_deck(sx, sy) and att_elevation >= board.bridge_elev(sx, sy):
        a_base = att_elevation + t_level - board.bridge_elev(sx, sy)
    else:
        a_base = att_elevation + t_level
    t_elev = _mek_elevation(board, tx, ty) if tgt_elevation is None else tgt_elevation
    if board.on_bridge_deck(tx, ty) and t_elev >= board.bridge_elev(tx, ty):
        t_base = t_elev + t_level - board.bridge_elev(tx, ty)
    else:
        t_base = t_elev + t_level
    side = determine_hit_side(_At(sx, sy), target, board)
    partial = (not target.prone and t_elev == -1 and board.water_depth(tx, ty) == 1)
    if partial:
        table = "punch"
    elif _unit_height(attacker) < _unit_height(target):
        table = "kick"
    else:
        table = "normal"
    if a_base > t_base + _unit_height(target) or a_base + _unit_height(attacker) < t_base:
        # an impossible roll is Java's default ToHitData: full-body table, front
        return None, "normal", "front"
    from megamek_gym.sim.elevation import in_building_at
    if in_building_at(board, t_elev, tx, ty):
        if (not in_building_at(board, att_elevation, sx, sy)
                or board._bldg_group[sx][sy] != board._bldg_group[tx][ty]):
            # "Target is inside building" / "... different building" (:253-260)
            return None, "normal", "front"
    tn = attacker.template.piloting
    # the physical modifiers PhysicalAttackAction shares, without the
    # attacker's movement (MOVE_NONE here, above) and without the building
    # term (the charge's own isInSameBuilding, ChargeAttackAction.java:173,
    # 292, is on the skidding unit; not ported)
    tn += (_common_modifiers(attacker, target, board, same_building=False)
           - _attacker_movement_mod(attacker))
    tn += attacker.template.piloting - target.template.piloting
    tn += 3                                   # "unintentional charge"
    return tn, table, side


class _At:
    """A hex as the attacker's position for ``determine_hit_side``."""
    __slots__ = ("x", "y")

    def __init__(self, x: int, y: int) -> None:
        self.x, self.y = x, y


def charge_damage(attacker: Unit, target: Unit, hexes_moved: int) -> tuple[int, int]:
    """(damage to the target, damage to the attacker) of a charge that hits,
    without TacOps charge damage: ``ChargeAttackAction.getDamageFor`` =
    ceil(attacker tons / 10 x (hexes moved - 1)), 0 hexes counting as 1, and
    ``getDamageTakenBy`` = ceil(target tons / 10); both halved when the
    attacker's center torso is WET (ChargeAttackAction.java:507-557). For a
    skid, hexes moved = ``delta_distance``, the hexes moved before the failed
    step (MovePathHandler.java:2577-2579)."""
    from megamek_gym.sim.breach import WET
    wet = 0.5 if attacker.loc_status[Location.CT] == WET else 1
    hexes_moved = hexes_moved or 1
    to_target = math.ceil((attacker.template.tonnage / 10.0) * (hexes_moved - 1) * wet)
    to_attacker = math.ceil((target.template.tonnage / 10.0) * wet)
    return int(to_target), int(to_attacker)


def roll_charge_location(table: str, side: str, rng: random.Random) -> tuple[Location, bool]:
    """A charge cluster's hit location on *table* ("normal": 2d6 with its
    through-armor critical on a 2; "kick" / "punch": 1d6, none)."""
    if table == "normal":
        return roll_hit_location(side, rng)
    return roll_melee_hit_location(table, side, rng), False


# ---------------------------------------------------------------------------
# Damage
# ---------------------------------------------------------------------------

def _location_wet(unit: Unit, loc: Location, board: Board | None) -> bool:
    """Java ``Entity.getLocationStatus(loc) == WET`` for a mek below the
    surface of a water hex (``TWGameManager.doSetLocationsExposure``): a
    standing mek in depth 1 has wet legs only; a prone mek, or any mek in
    depth 2+, is wet in every location (its ``relHeight()`` is below 0, so the
    head too). Not on a bridge deck (above the water)."""
    if board is None:
        return False
    # the hex's reading, not the unit's elevation: a depth, and a test patches
    # this name (B-step worklist: a unit in a basement is below 0 and dry)
    depth = -_mek_elevation(board, unit.x, unit.y)
    if depth <= 0:
        return False
    if unit.prone or depth >= 2:
        return True
    return loc in (Location.RL, Location.LL)


def kick_damage(attacker: Unit, leg_idx: int, board: Board | None = None) -> int:
    """Kick damage for a specific leg: Java ``KickAttackAction.getDamageFor``
    (KickAttackAction.java:114-191).

    floor(tonnage / 5), halved rounding down for each upper / lower leg
    actuator not working in **either** leg (both legs, right then left), 0 if
    either hip is gone (unreachable: a kick needs both hips), halved rounding
    down when the kicking leg is underwater (``_location_wet``, with *board*),
    at least 1."""
    damage = math.floor(attacker.template.tonnage / 5)
    for leg in (0, 1):      # getLegLocs: Mek.LOC_RIGHT_LEG, LOC_LEFT_LEG
        if attacker.upper_leg_destroyed[leg]:
            damage //= 2
        if attacker.lower_leg_destroyed[leg]:
            damage //= 2
        if attacker.hip_hits[leg]:
            return 0
    leg_loc = Location.RL if leg_idx == 0 else Location.LL
    if _location_wet(attacker, leg_loc, board):
        damage //= 2
    return max(1, damage)


def punch_damage(attacker: Unit, arm_idx: int, board: Board | None = None) -> int:
    """Punch damage for a specific arm: Java ``PunchAttackAction.getDamageFor``
    (PunchAttackAction.java:391-449).

    ceil(tonnage / 10), halved rounding down for the upper arm and again for
    the lower arm actuator not working (a missing lower arm counts: the
    Preta's right arm, the arms of the units without lower arms), 0 with the
    shoulder destroyed (returned before the minimum), halved rounding down
    when the arm is underwater, at least 1."""
    arm_loc = Location.RA if arm_idx == 0 else Location.LA
    damage = math.ceil(attacker.template.tonnage / 10)
    if attacker.upper_arm_destroyed[arm_idx]:
        damage //= 2
    if not _lower_arm_working(attacker, arm_idx):
        damage //= 2
    if attacker.shoulder_destroyed[arm_idx]:
        return 0
    if _location_wet(attacker, arm_loc, board):
        damage //= 2
    return max(1, damage)


# ---------------------------------------------------------------------------
# Hit location
# ---------------------------------------------------------------------------

def roll_melee_hit_location(
    attack_type: str, side: str, rng: random.Random
) -> Location:
    """Roll 1d6 on the appropriate melee hit location table.

    attack_type: "kick" or "punch"
    side: "front", "left", "right", "rear"
    """
    roll = rng.randint(1, 6)
    if attack_type == "kick":
        table = {
            "front": HIT_TABLE_KICK_FRONT,
            "rear": HIT_TABLE_KICK_REAR,
            "left": HIT_TABLE_KICK_LEFT,
            "right": HIT_TABLE_KICK_RIGHT,
        }[side]
    else:  # punch
        table = {
            "front": HIT_TABLE_PUNCH_FRONT,
            "rear": HIT_TABLE_PUNCH_REAR,
            "left": HIT_TABLE_PUNCH_LEFT,
            "right": HIT_TABLE_PUNCH_RIGHT,
        }[side]
    return table[roll]


def _roll_physical_location(table: str, side: str,
                            rng: random.Random) -> tuple[Location, bool]:
    """Roll a kick / punch hit on *table* (``physical_hit_table``, fixed at
    declaration): (location, through-armor critical). Only the full-body
    table (2d6) has a TAC (a 2); the 1d6 kick / punch tables have none."""
    if table == "normal":
        return roll_hit_location(side, rng)
    return roll_melee_hit_location(table, side, rng), False


# ---------------------------------------------------------------------------
# Princess AI: select best physical attack
# ---------------------------------------------------------------------------

def threat_hit_arc(target: Unit, attacker: Unit) -> str:
    """Java ``PhysicalCalculator.getThreatHitArc``: the side of *target* an
    attack from *attacker* comes in on, as Princess scores it (not
    ``Entity.sideTable``): front within 60 degrees of the facing, left
    [240, 300), right (60, 120], rear otherwise."""
    fa = _degree(target.x, target.y, attacker.x, attacker.y) - (target.facing % 6) * 60
    if fa < 0:
        fa += 360
    elif fa >= 360:
        fa -= 360
    if fa >= 300 or fa <= 60:
        return "front"
    if fa >= 240:
        return "left"
    if fa <= 120:
        return "right"
    return "rear"


def punch_through_mod(target: Unit, hit_table: str, side: str,
                      damage: float, group: float) -> float:
    """Java ``PhysicalCalculator.punchThroughMod`` for a mek target: 1 plus a
    bonus for every location of the attacked arc whose current armor a hit of
    ``group`` (then 2 x group, ...) points would get through, halved per
    pass, while the accumulated hits do not exceed ``damage``.

    The location lists are Java's, quirks kept: the full-body table lists the
    right leg twice and no left leg, and takes the rear torso armor for any
    side but the front."""
    if damage <= 0.0 or group <= 0.0:
        return 1.0
    a = target.armor

    def front(loc):
        return a[loc][0]

    def rear(loc):
        return a[loc][1]

    if hit_table == "normal":
        torso = front if side == "front" else rear
        values = [front(Location.HD), torso(Location.CT), torso(Location.RT),
                  torso(Location.LT), front(Location.RA), front(Location.LA),
                  front(Location.RL), front(Location.RL)]
    elif hit_table == "punch":
        if side == "right":
            values = [front(Location.HD), front(Location.CT), front(Location.RT),
                      front(Location.RA)]
        elif side == "left":
            values = [front(Location.HD), front(Location.CT), front(Location.LT),
                      front(Location.LA)]
        elif side == "front":
            values = [front(Location.HD), front(Location.CT), front(Location.RT),
                      front(Location.LT), front(Location.RA), front(Location.LA)]
        else:
            values = [front(Location.HD), rear(Location.CT), rear(Location.RT),
                      rear(Location.LT), front(Location.RA), front(Location.LA)]
    else:  # kick
        values = []
        if side in ("front", "rear", "right"):
            values.append(front(Location.RL))
        if side in ("front", "rear", "left"):
            values.append(front(Location.LL))
    final = 1.0
    base = 0.5
    hit_total = 0.0
    while hit_total <= damage:
        hit_total += group
        for v in values:
            if hit_total > v:
                final += base
        base /= 2.0
    return final


def _base_piloting_value(unit: Unit) -> int:
    """Java ``Entity.getBasePilotingRoll().getValue()`` as the falling-damage
    estimate reads it: no chance (a value above 12) for a shut-down mek or an
    unconscious pilot (``Unit.immobile``: since 2026-11-26 the sim models
    pilot damage; the IMPOSSIBLE of ``base_piloting_target`` too), else
    ``Unit.base_piloting_target`` (gyro, legs and actuators as Java's)."""
    if unit.shutdown or getattr(unit, "immobile", False):
        return AUTOMATIC_FAIL
    return unit.base_piloting_target()


def _falling_damage(odds: float, unit: Unit) -> float:
    """Java ``PhysicalCalculator.calculateFallingDamage``: odds x P(fail the
    base piloting roll) x weight x 0.1."""
    dmg = odds
    dmg *= 1.0 - to_hit_probability(_base_piloting_value(unit))
    dmg *= unit.template.tonnage * 0.1
    return dmg


def _expected_kick(attacker: Unit, target: Unit, leg_idx: int, board: Board,
                   table: str, arc: str) -> tuple[float, int | None]:
    """Java ``PhysicalCalculator.getExpectedKickDamage``: (score, to-hit)."""
    tn = compute_kick_tn(attacker, target, leg_idx, board) if can_kick(
        attacker, target, board) else None
    if tn is None or tn > 12:
        return 0.0, tn
    odds = to_hit_probability(tn)
    coll = _falling_damage(odds, target)
    dmg = odds * kick_damage(attacker, leg_idx, board)
    dmg *= punch_through_mod(target, table, arc, dmg, dmg)
    self_dmg = _falling_damage(1.0 - odds, attacker)
    walk = attacker.walk_mp
    jump = attacker.jump_mp
    if walk > 0:
        self_dmg = self_dmg * math.sqrt((1.0 / walk) + jump)
    else:
        self_dmg = self_dmg * math.sqrt(jump)
    return (dmg + coll) - self_dmg, tn


def _scoring_tables(attacker: Unit, target: Unit, board: Board) -> tuple[str, str]:
    """(punch table, kick table) Princess scores her attacks on
    (``PhysicalCalculator.getBestPhysicalAttack0``, PhysicalCalculator.java:
    448-467, 505-516): the units' absolute levels (``Entity.getElevation()`` +
    the hex level, :451-454), a punch on the kick table when the target stands
    one level above, a kick on the punch table when it stands one level below,
    the normal table for a prone target. Her estimate only: the table an attack
    is resolved on is the rules' (``physical_hit_table``)."""
    if target.prone:
        return "normal", "normal"
    a_lvl = _base_level(attacker, board)
    t_lvl = _base_level(target, board)
    return ("kick" if t_lvl == a_lvl + 1 else "punch",
            "punch" if t_lvl == a_lvl - 1 else "kick")


def physical_options(
    attacker: Unit, target: Unit, board: Board,
    arms_fired: set[int] | None = None,
    secondary_facing: int | None = None,
    arms_flipped: bool = False,
) -> list[dict]:
    """Every attack Princess scores, in Java's order (left punch, right punch,
    both punches, left kick, right kick), each with its to-hit number(s) and
    score (``PhysicalCalculator.getBestPhysicalAttack``). Impossible attacks
    are left out.

    ``expected_damage`` is Princess's score (Java's, what she chooses on);
    ``plain_expected_damage`` is P(hit) x damage of the attack as declared
    (both punches: each arm's own damage), with no punch-through factor or
    fall terms -- what the expected-damage reward reads."""
    out = []
    arc = threat_hit_arc(target, attacker)
    punch_table, kick_table = _scoring_tables(attacker, target, board)

    def punch_tn(arm):
        if not can_punch(attacker, target, arm, board, arms_fired=arms_fired,
                         secondary_facing=secondary_facing, arms_flipped=arms_flipped):
            return None
        return compute_punch_tn(attacker, target, arm, board)

    tn = {RIGHT: punch_tn(0), LEFT: punch_tn(1)}  # keys: Java's arm names
    arm_idx = {LEFT: 1, RIGHT: 0}
    for side in (LEFT, RIGHT):
        if tn[side] is None:
            continue
        dmg = to_hit_probability(tn[side]) * punch_damage(attacker, arm_idx[side], board)
        plain = dmg
        dmg *= punch_through_mod(target, punch_table, arc, dmg, dmg)
        out.append({"attack_type": "punch", "arm_or_leg_idx": arm_idx[side],
                    "tn": tn[side], "expected_damage": dmg,
                    "plain_expected_damage": plain})
    if tn[LEFT] is not None and tn[RIGHT] is not None:
        # Java scores both arms with the left arm's damage
        damage = punch_damage(attacker, 1, board)
        dmg = to_hit_probability(tn[LEFT]) * damage
        dmg += to_hit_probability(tn[RIGHT]) * damage
        dmg *= punch_through_mod(target, punch_table, arc, dmg, dmg / 2.0)
        # The declared attack's own value: each arm's P(hit) x its damage
        plain = (to_hit_probability(tn[LEFT]) * damage
                 + to_hit_probability(tn[RIGHT]) * punch_damage(attacker, 0, board))
        out.append({"attack_type": "double_punch", "arm_or_leg_idx": -1,
                    "tn": (tn[RIGHT], tn[LEFT]), "expected_damage": dmg,
                    "plain_expected_damage": plain})
    for leg in (1, 0):   # Java: KickAttackAction.LEFT, then RIGHT
        dmg, ktn = _expected_kick(attacker, target, leg, board, kick_table, arc)
        if ktn is None:
            continue
        plain = (to_hit_probability(ktn) * kick_damage(attacker, leg, board)
                 if ktn <= 12 else 0.0)
        out.append({"attack_type": "kick", "arm_or_leg_idx": leg, "tn": ktn,
                    "expected_damage": dmg, "plain_expected_damage": plain})
    return out


def attack_parts(attacker: Unit, target: Unit, attack_type: str, arm_or_leg_idx: int,
                 board: Board | None) -> list[dict]:
    """The kicks / punches a declared attack is made of, each with the to-hit
    number, damage and hit table it is declared with (no dice): one part, or
    two for a double punch (left arm, then right: Java's order).
    ``declare_physical_attack`` fixes these at declaration."""
    if attack_type == "double_punch":
        limbs = [(1, "punch"), (0, "punch")]          # LA, RA: Java's order
    else:
        limbs = [(arm_or_leg_idx, attack_type)]
    parts = []
    for idx, kind in limbs:
        if kind == "kick":
            tn = compute_kick_tn(attacker, target, idx, board)
            dmg = kick_damage(attacker, idx, board)
        else:
            tn = compute_punch_tn(attacker, target, idx, board)
            dmg = punch_damage(attacker, idx, board)
        parts.append({"kind": kind, "idx": idx, "tn": tn, "damage": dmg,
                      "table": physical_hit_table(kind, attacker, target, board)})
    return parts


def physical_option_facts(attacker: Unit, target: Unit, option: dict,
                          board: Board) -> dict:
    """One ``physical_options`` entry with the rules facts of the attack as it
    would be declared on this state (no dice): ``side`` (the hit-table side,
    ``determine_hit_side``), ``parts`` (each kick / punch: kind, limb, to-hit
    number, P(hit) (Java's rounded ``Compute.oddsAbove``), damage, hit table),
    ``can_hit`` (every part's to-hit number is 12 or less), and the piloting
    rolls the attack forces: ``target_roll_on_hit`` / ``attacker_roll_on_miss``
    (a kick: the target's roll on a hit unless it is prone -- a prone mek cannot
    fall, Java ``te.canFall()``, TWGameManager.java:12144 -- and the kicker's on
    a miss unless it is prone; modifier 0; ``_resolve_part``; a unit the hit
    destroys rolls nothing). The entry's own keys are kept (``tn``,
    ``expected_damage`` = Princess's score of the option, ``plain_expected_damage``
    = P(hit) x damage)."""
    parts = attack_parts(attacker, target, option["attack_type"],
                         option["arm_or_leg_idx"], board)
    for p in parts:
        p["p_hit"] = to_hit_probability(p["tn"])
    kick = option["attack_type"] == "kick"
    return {**option, "side": determine_hit_side(attacker, target, board),
            "parts": parts, "can_hit": all(p["p_hit"] > 0 for p in parts),
            "target_roll_on_hit": kick and not target.prone,
            "attacker_roll_on_miss": kick and not attacker.prone,
            "building_absorbs": physical_building_absorbs(target, board)}


def physical_building_absorbs(target: Unit, board: Board | None) -> int:
    """What the building of a target inside it takes off a kick / punch that
    hits it (Java ``resolvePunchAttack`` / ``resolveKickAttack``,
    TWGameManager.java:11757-11772, 12066-12082: ``bldg.getAbsorption`` =
    ceil(phase CF / 10), the CF the phase started with, when
    ``Compute.isInBuilding`` holds for the target -- no sticking-out test, unlike
    weapon fire); 0 for a target not inside. Reachable only by the RL unit's
    own attack from inside the same building (``building_allows_physical``):
    Princess attacks the building of a target inside (PhysicalCalculator.java:
    418-424)."""
    if board is None or not in_building(target, board):
        return 0
    return math.ceil(board._bldg_phase_cf[target.x][target.y] / 10.0)


def rl_building_options(
    attacker: Unit, target: Unit, board: Board,
    arms_fired: set[int] | None = None,
    secondary_facing: int | None = None,
    arms_flipped: bool = False,
) -> list[dict]:
    """The RL unit's attacks on the building of an opponent inside it: Java's
    punches and kicks at the ``BuildingTarget`` of the opponent's hex (the
    target Princess substitutes for a unit inside, PhysicalCalculator.java:
    418-424, PhysicalOption.java:101-112), as a player may declare them
    (``PunchAttackAction.toHit`` / ``KickAttackAction.toHit``: every possible
    one an automatic hit, "Targeting adjacent building", PunchAttackAction.
    java:290-296, KickAttackAction.java:289-295; ``can_punch_building`` /
    ``can_kick_building``): left punch, right punch, both punches (Java's
    ``PunchAttackAction.BOTH``: the server takes each arm's to-hit against the
    target, TWGameManager.java:28558-28564, and resolves left then right,
    28654-28661; listed when both arms can), left kick, right kick. From
    outside the building these are the only attacks on such an opponent
    (PhysicalAttackAction.java:140-151); from inside the same building the
    attacks on the unit itself are open too (``physical_options``).

    Each entry has ``building: True``, ``tn`` None (an automatic hit),
    ``plain_expected_damage`` 0 (the building takes the damage) and
    ``expected_damage`` = Princess's score of the attack
    (``building_attack_options``), None for the both-punches attack she does
    not score: she scores it only with the right arm's to-hit against the unit
    (PhysicalCalculator.java:484-496), i.e. from inside the same building;
    None for every attack when she would not consider the target at all (a
    floor above or below inside one building: ``Compute.effectiveDistance`` 2
    or more, PhysicalCalculator.java:287-290). Every attack her rule can pick for this target is in the list (her both
    punches need the left arm able at the building and the right arm able at
    the unit, whose checks on the same hex include the building's)."""
    x, y = target.x, target.y
    scored = {} if effective_distance(attacker, target, board) > 1 else {
        (o["attack_type"], o["arm_or_leg_idx"]): o["expected_damage"]
        for o in building_attack_options(attacker, target, board, arms_fired,
                                         secondary_facing, arms_flipped)}
    able = {arm: can_punch_building(attacker, x, y, arm, board, arms_fired=arms_fired,
                                    secondary_facing=secondary_facing,
                                    arms_flipped=arms_flipped) for arm in (0, 1)}
    out = []

    def add(kind, idx):
        out.append({"attack_type": kind, "arm_or_leg_idx": idx, "tn": None,
                    "building": True, "expected_damage": scored.get((kind, idx)),
                    "plain_expected_damage": 0.0})
    for arm in (1, 0):          # Java: LEFT, then RIGHT
        if able[arm]:
            add("punch", arm)
    if able[0] and able[1]:
        add("double_punch", -1)
    if can_kick_building(attacker, x, y, board):
        for leg in (1, 0):
            add("kick", leg)
    return out


def building_option_facts(attacker: Unit, target: Unit, option: dict,
                          board: Board) -> dict:
    """One ``rl_building_options`` entry with the facts of the attack as
    ``declare_building_attack`` / ``resolve_building_attack_decl`` play it: an
    automatic hit (``parts``: each kick / punch with ``tn`` None, ``p_hit``
    1.0, its damage and no hit table), the damage taken off the CF of the
    building hex ``building_hex`` (CF now: ``building_cf``), no hit on the unit
    (``side`` None), no piloting roll for anyone (TWGameManager.java:
    11721-11743, 12037-12053: ``damageBuilding`` and return), a collapse at
    CF 0 at the phase's end (``Game._apply_building_damage``)."""
    kind = option["attack_type"]
    if kind == "double_punch":
        limbs = [(1, "punch"), (0, "punch")]
    else:
        limbs = [(option["arm_or_leg_idx"], kind)]
    parts = [{"kind": k, "idx": i, "tn": None, "p_hit": 1.0,
              "damage": (kick_damage if k == "kick" else punch_damage)(attacker, i, board),
              "table": None} for i, k in limbs]
    return {**option, "side": None, "parts": parts, "can_hit": True,
            "target_roll_on_hit": False, "attacker_roll_on_miss": False,
            "building_absorbs": 0, "building_hex": (target.x, target.y),
            "building_cf": board._bldg_cf[target.x][target.y]}


def building_attack_options(
    attacker: Unit, target: Unit, board: Board,
    arms_fired: set[int] | None = None,
    secondary_facing: int | None = None,
    arms_flipped: bool = False,
) -> list[dict]:
    """Princess's scores when the target is inside a building
    (``PhysicalCalculator.getBestPhysicalAttack0``, PhysicalCalculator.java:
    418-602): she scores her attacks against a ``BuildingTarget`` on the
    target's hex, from anywhere (inside the same building too), with the
    target unit's armor and fall in the score. Each possible attack hits
    automatically ("Targeting adjacent building": ``Compute.oddsAbove`` of
    ``AUTOMATIC_SUCCESS`` is 100 %), so a punch scores damage x
    ``punchThroughMod``, a kick damage x ``punchThroughMod`` + the target
    unit's expected fall (P(fail its base piloting roll) x weight x 0.1) and
    no fall of her own. Both punches need the right arm's to-hit against the
    *unit* (``odds_a``, :485-486): possible only from inside the same building
    (``building_allows_physical``), at its real to-hit number. Pushes are
    impossible against a building (PushAttackAction.java:118-128); no
    supported unit has a club. ``plain_expected_damage`` is 0: the building
    takes the damage, not the unit (the expected-damage reward's term).
    Options carry ``building: True`` and ``tn`` None (an automatic hit)."""
    out = []
    x, y = target.x, target.y
    arc = threat_hit_arc(target, attacker)
    punch_table, kick_table = _scoring_tables(attacker, target, board)
    able = {arm: can_punch_building(attacker, x, y, arm, board, arms_fired=arms_fired,
                                    secondary_facing=secondary_facing,
                                    arms_flipped=arms_flipped) for arm in (0, 1)}
    for arm in (1, 0):          # Java: LEFT, then RIGHT
        if not able[arm]:
            continue
        dmg = float(punch_damage(attacker, arm, board))
        dmg *= punch_through_mod(target, punch_table, arc, dmg, dmg)
        out.append({"attack_type": "punch", "arm_or_leg_idx": arm, "tn": None,
                    "building": True, "expected_damage": dmg, "plain_expected_damage": 0.0})
    if able[1] and building_allows_physical(attacker, target, board) and can_punch(
            attacker, target, 0, board, arms_fired=arms_fired,
            secondary_facing=secondary_facing, arms_flipped=arms_flipped):
        tn_a = compute_punch_tn(attacker, target, 0, board)
        if tn_a is not None:
            damage = punch_damage(attacker, 1, board)
            dmg = 1.0 * damage + to_hit_probability(tn_a) * damage
            dmg *= punch_through_mod(target, punch_table, arc, dmg, dmg / 2.0)
            out.append({"attack_type": "double_punch", "arm_or_leg_idx": -1, "tn": None,
                        "building": True, "expected_damage": dmg,
                        "plain_expected_damage": 0.0})
    if can_kick_building(attacker, x, y, board):
        for leg in (1, 0):      # Java: KickAttackAction.LEFT, then RIGHT
            coll = _falling_damage(1.0, target)
            dmg = float(kick_damage(attacker, leg, board))
            dmg *= punch_through_mod(target, kick_table, arc, dmg, dmg)
            # the attacker's fall on a miss: calculateFallingDamage(0, from) = 0
            out.append({"attack_type": "kick", "arm_or_leg_idx": leg, "tn": None,
                        "building": True, "expected_damage": dmg + coll,
                        "plain_expected_damage": 0.0})
    return out


def select_best_physical(
    attacker: Unit, target: Unit, rng: random.Random | None = None,
    arms_fired: set[int] | None = None,
    board: Board | None = None,
    secondary_facing: int | None = None,
    arms_flipped: bool = False,
) -> dict | None:
    """Princess's physical attack: port of Java
    ``PhysicalCalculator.getBestPhysicalAttack`` for a mek against a mek.

    Scores (``physical_options``) the left punch, the right punch, both
    punches and the left and right kick, in that order, and keeps the first
    best on a strict ``>``; the left punch is taken whatever its score, so a
    later attack needs more. A punch scores P(hit) x damage x
    ``punch_through_mod``; both punches score both arms' P(hit) x the left
    arm's damage; a kick adds the target's expected fall (P(hit) x P(fail its
    base piloting roll) x weight x 0.1) and subtracts the attacker's own on a
    miss, x sqrt(1 / walk MP + jump MP). P(hit) is Java's rounded
    ``Compute.oddsAbove``. Returns None unless the best score is above 0.

    *arms_fired*: arms (0=RA, 1=LA) that fired a weapon this turn.
    *secondary_facing*: the torso facing the punch arcs are tested on (the
    twist Princess declared in the firing phase); *arms_flipped*: arms flipped
    this turn (no punch). Clubs, pushes and the other attacks of
    ``getBestPhysicalAttack`` are not ported (no supported unit carries a club;
    pushes: see docs/sim-status.md).
    """
    if board is None:
        # The game's board: a fallback to the module's Woodland would score
        # a game on another board silently on the wrong terrain.
        raise ValueError("select_best_physical needs the game's board")
    # "don't consider targets beyond melee range" (PhysicalCalculator.java:
    # 287-290): Compute.effectiveDistance, the elevation difference counted
    # inside one building -- no attack at all, not even on the building
    if effective_distance(attacker, target, board) > 1:
        return None
    options = (building_attack_options(attacker, target, board, arms_fired,
                                       secondary_facing, arms_flipped)
               if in_building(target, board) else
               physical_options(attacker, target, board, arms_fired,
                                secondary_facing, arms_flipped))
    best = None
    best_score = 0.0
    for opt in options:
        left_punch = opt["attack_type"] == "punch" and opt["arm_or_leg_idx"] == 1
        # Java's left punch is scored first and sets bestDmg unconditionally;
        # every later attack must beat it (or 0) strictly.
        if left_punch or opt["expected_damage"] > best_score:
            best, best_score = opt, opt["expected_damage"]
    if best is None or best_score <= 0:
        return None
    return best


# ---------------------------------------------------------------------------
# Resolution
# ---------------------------------------------------------------------------

def resolve_physical_attack(
    attacker: Unit, target: Unit,
    attack: dict, rng: random.Random,
    board: Board | None = None,
) -> dict:
    """Declare and resolve one physical attack chosen by select_best_physical()
    (``declare_physical_attack`` then ``resolve_declared_attack``).

    Returns a result dict with attack details and outcome.
    If *board* is provided, building damage absorption applies to the target.
    """
    return resolve_declared_attack(
        declare_physical_attack(attacker, target, attack, rng, board=board),
        rng, board=board)


def declare_physical_attack(
    attacker: Unit, target: Unit,
    attack: dict, rng: random.Random,
    board: Board | None = None,
) -> dict:
    """Java ``TWGameManager.preTreatPhysicalAttack`` (TWGameManager.java:28473-28640):
    the attack's side and hit tables, to-hit number(s), damage and to-hit
    roll(s) are fixed for every declared attack before any of them resolves
    (``resolvePhysicalAttacks``, :11466-11477), so nothing one attack does
    (a location destroyed, a limb blown off, a pilot knocked out: immobile −4)
    changes another's numbers. A double punch fixes both arms, left first.

    Java's draws: ``pr.roll`` for every attack (:28485), and ``pr.rollRight``
    after it for every punch, a single-arm one too (:28591); a left punch is
    resolved on ``pr.roll``, a right one on ``pr.rollRight`` (:11613). So a
    single punch draws two 2d6 like a double punch and uses one: the first
    for the left arm, the second for the right (pinned on Java's dice stream,
    ``tests/test_physical_stream.py``)."""
    attack_type = attack["attack_type"]
    side = determine_hit_side(attacker, target, board)
    parts = attack_parts(attacker, target, attack_type, attack["arm_or_leg_idx"], board)
    if attack_type == "kick":
        parts[0]["roll"] = d6(2, rng)
    else:
        # pr.roll (left arm), then pr.rollRight (right arm)
        rolls = {1: d6(2, rng), 0: d6(2, rng)}
        for p in parts:
            p["roll"] = rolls[p["idx"]]
    return {"attacker": attacker, "target": target, "attack_type": attack_type,
            "side": side, "parts": parts}


def declare_building_attack(attacker: Unit, target: Unit, attack: dict,
                            rng: random.Random) -> dict:
    """Princess's attack on the building of the unit inside it (an option of
    ``building_attack_options``), declared as Java's server pre-treats it:
    ``preTreatPhysicalAttack`` rolls the attack's 2d6 whatever the to-hit
    number (TWGameManager.java:28485), a punch also the right arm's
    (:28591: a single punch rolls twice, both punches use both), with
    every other declared attack's rolls, before any of them resolves
    (``resolvePhysicalAttacks``, :11466-11477) -- the same draws as an attack
    on a unit (``declare_physical_attack``)."""
    kind = attack["attack_type"]
    rolls = d6(2, rng) if kind == "kick" else (d6(2, rng), d6(2, rng))
    return {"attacker": attacker, "target": target, "attack_type": kind,
            "building": True, "idx": attack["arm_or_leg_idx"], "roll": rolls}


def resolve_building_attack_decl(decl: dict, board: Board) -> dict:
    """A declared building attack resolved (``resolveKickAttack`` /
    ``resolvePunchAttack``, TWGameManager.java:12037-12055, :11721-11743:
    ``damageBuilding``): an automatic hit, the building takes the attack's
    damage -- CF only, no hit on the unit, no piloting roll for anyone; a
    hex at CF 0 collapses on the unit inside at the end of the phase
    (``Game._apply_building_damage``)."""
    attacker, target, kind = decl["attacker"], decl["target"], decl["attack_type"]
    x, y = target.x, target.y
    result = {"attacker": attacker.entity_id, "target": target.entity_id,
              "attack_type": kind, "building": (x, y), "hit": True, "damage": 0,
              "roll": decl["roll"]}
    if kind == "kick":
        result["leg_idx"] = decl["idx"]
        dmg = kick_damage(attacker, decl["idx"], board)
    elif kind == "punch":
        result["arm_idx"] = decl["idx"]
        dmg = punch_damage(attacker, decl["idx"], board)
    else:
        # both arms: the left arm's punch at the building (auto hit), the
        # right arm's at it too (the declared target is the building)
        dmg = punch_damage(attacker, 1, board) + punch_damage(attacker, 0, board)
    board.damage_building(x, y, dmg, collapse=False)
    result["building_damage"] = dmg
    return result


def resolve_declared_attack(decl: dict, rng: random.Random,
                            board: Board | None = None) -> dict:
    """Java ``resolvePhysicalAttack`` on a declared attack (a double punch:
    the left arm, then the right, TWGameManager.java:28600-28607)."""
    attacker, target = decl["attacker"], decl["target"]
    side = decl["side"]
    subs = [(p, _resolve_part(attacker, target, p, side, rng, board))
            for p in decl["parts"]]

    head = {"attacker": attacker.entity_id, "target": target.entity_id}
    if decl["attack_type"] == "double_punch":
        punches = [{"arm_idx": p["idx"], **sub} for p, sub in subs]
        return {**head, "attack_type": "double_punch", "punches": punches,
                "damage": sum(s["damage"] for s in punches)}
    (p, sub), = subs
    key = "leg_idx" if p["kind"] == "kick" else "arm_idx"
    return {**head, "attack_type": p["kind"], key: p["idx"], "roll": sub["roll"],
            "tn": sub["tn"], "hit": sub["hit"], "damage": sub["damage"],
            "location": sub["location"]}


def _resolve_part(attacker: Unit, target: Unit, part: dict, side: str,
                  rng: random.Random, board: Board | None) -> dict:
    """One kick or punch of a declared attack, on its declared to-hit number,
    roll and damage (Java ``resolveKickAttack`` / ``resolvePunchAttack``)."""
    hit = part["roll"] >= part["tn"]
    sub = {"roll": part["roll"], "tn": part["tn"], "hit": hit, "damage": 0, "location": None}
    # A target inside a building (only the RL unit's attack from inside the
    # same building reaches one: Princess attacks the building instead): a miss
    # damages the building by the attack's damage, a hit loses what the
    # building absorbs to it -- a punch's absorbed part goes to the building, a
    # kick's remainder does (Java's code) -- and a hit the building absorbs
    # whole damages nothing on the unit (TWGameManager.java:11702-11713,
    # 11757-11784 punch; 12023-12034, 12066-12093 kick)
    inside = board is not None and in_building(target, board)
    if inside and not hit and part["damage"] > 0:
        board.damage_building(target.x, target.y, part["damage"], collapse=False)
    if hit:
        loc, is_tac = _roll_physical_location(part["table"], side, rng)
        damage = part["damage"]
        if inside:
            to_bldg = min(physical_building_absorbs(target, board), damage)
            damage -= to_bldg
            board.damage_building(target.x, target.y,
                                  damage if part["kind"] == "kick" else to_bldg,
                                  collapse=False)
            sub["building_damage"] = damage if part["kind"] == "kick" else to_bldg
        if damage > 0:
            sub["damage"] = apply_damage(target, loc, damage, rear=side == "rear",
                                         rng=rng, is_tac=is_tac, board=board)
        sub["location"] = loc
    if part["kind"] == "kick":
        if hit:
            # Successful kick forces target PSR (modifier 0)
            if not target.destroyed and not target.prone:
                target.pending_psrs.append(("kicked", 0))
        # Missed kick forces attacker PSR (modifier 0)
        elif not attacker.destroyed and not attacker.prone:
            attacker.pending_psrs.append(("missed kick", 0))
    # No PSR for missed punches or hit punches (standard rules)
    return sub
