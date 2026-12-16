"""Princess AI opponent — ports Java's BasicPathRanker scoring for 1v1.

Implements Java's BasicPathRanker.rankPath() for 1v1:
    utility = -fallMod + braveryMod - aggressionMod + closeRangeIncentive
              - herdingMod - facingMod

The paths it ranks are her own (``princess_paths``: Java's path enumerator
and ``validatePaths``), not the RL legal-move list.

Herding: Java herds to her friendly heat map's hot spot
(``Princess.getFriendlyHotSpot``; none early in a game, then mostly her own
hex), else to her allies' centre (none in 1v1). The game passes that anchor
as ``friends_coords`` (``Game.princess_anchor``: ``princess_heatmap``, the
map weighted by ``princess_morale`` / ``battle_value``); ``score_move``'s
default, the unit's own hex, is for callers without a game.

Components that are always 0 in 1v1 with default settings:
crowding (disabled), self-preservation (no forced withdrawal),
off-board (ground units), movement mod (enemies visible + favorHigherTMM=0).

Among moves of equal utility the order is Java's ``RankedPath.compareTo``
(``select_move`` / ``rank_moves``): more hexes moved, then more expected
damage, then ``tie_break_key`` — a stand-in for Java's ``hashCode()`` key.
"""

from __future__ import annotations

import hashlib
import math
from typing import NamedTuple

from megamek_gym.reward import hex_bearing as _hex_bearing_math, hex_distance as _hex_distance_math
from megamek_gym.reward import weapon_unusable
from megamek_gym.sim.board import Board, Terrain
from megamek_gym.sim.firing import java_hex_direction
from megamek_gym.sim.los import LosTable, compute_los, los_in_building
from megamek_gym.sim.princess_area import ConvexBoardArea, closest_range, in_my_los, java_distance
from megamek_gym.sim.princess_hazard import hazard_context, path_hazard
from megamek_gym.sim.princess_physical import (
    PhysicalContext, _own_elevation, flank_kick_damage, path_movement_type, physical_context,
    their_physical_threat,
)
from megamek_gym.sim.princess_physical import (
    my_physical_damage as my_physical_damage_of,
)
from megamek_gym.sim.princess_hold import position_hold_credit
from megamek_gym.sim.princess_posture import THREAT_CONTACT_RANGE

# Java default behavior settings (all index 5)
_FALL_SHAME = 500.0
_UNIT_DESTRUCTION_FACTOR = 1000.0
_BRAVERY = 1.5
_HYPER_AGGRESSION = 2.5
_FACING_MOD_MULTIPLIER = 50.0
_QUICK_DAMAGE_DISCOUNT = 0.42  # Java's approximate average hit probability
_UNMOVED_DAMAGE_DISCOUNT = 0.25  # Discount for unmoved enemy uncertainty
_FACING_TOLERANCE = 1  # Java's DEFAULT_ALLOW_FACING_TOLERANCE
_HERD_MENTALITY = 1.0  # Default index 5
# The closing incentive's band and weight (BasicPathRanker.java:127-128)
_CLOSE_RANGE_BAND = 12.0
_CLOSE_RANGE_INCENTIVE_WEIGHT = 1.0


def estimated_melee_damage(unit_obs: dict) -> float:
    """Java ``BasicPathRanker.estimatedMeleeDamage`` (BasicPathRanker.java:1156-1161):
    ``floor(weight / 5)`` for a Mek that is not prone and has walk MP
    (``Entity.getWalkMP``: heat and leg damage included, the observation's
    ``mp_walk``), else 0. The unit as it stands before the move: every path
    of a decision reads the same value. Every sim unit is a Mek."""
    if unit_obs.get("prone", False) or unit_obs.get("mp_walk", 0) <= 0:
        return 0.0
    return float(math.floor(float(unit_obs.get("tonnage", unit_obs.get("weight", 50))) / 5.0))


def close_range_incentive(unit_obs: dict, dist: int, melee: float,
                          mine: dict) -> tuple[float, float | None, float | None]:
    """``(incentive, premium, proximity)``: Java
    ``BasicPathRanker.calculateCloseRangeIncentive`` (BasicPathRanker.java:1122-1144,
    upstream ``851338cff2``) for a path ending *dist* hexes from the closest
    enemy (rankPath's ``distToEnemy``, :2101: the path's final hex as listed,
    not the aggression term's 0 -> 2). For 1 <= d < 12: premium = (max damage
    at 1 + *melee*) - max damage at ceil(d) (``getMaxDamageAtRange``, the
    damage-at-range cache, :262-280: ``_sum_weapon_damage``, memoised in
    *mine* by range), proximity = (12 - d) / 11, incentive = premium x
    proximity x 1 when the premium is > 0, else 0; premium and proximity None
    outside the band (as the rank-term dump). Java's operation order. Called at
    :2160-2166 when the unit has no standoff role, does not ignore its damage
    output and is not withdrawing: always for her in the harness.

    The pre-merge Java had no such term: tests replaying old-Java records
    switch it off (``tests/sim_validation/pre_merge.py``, T-350)."""
    if not 1 <= dist < _CLOSE_RANGE_BAND:
        return 0.0, None, None
    v1 = mine.get(1)
    if v1 is None:
        v1 = mine[1] = _sum_weapon_damage(unit_obs, 1)
    vd = mine.get(dist)          # ceil of an int distance
    if vd is None:
        vd = mine[dist] = _sum_weapon_damage(unit_obs, dist)
    premium = (v1 + melee) - vd
    proximity = (_CLOSE_RANGE_BAND - dist) / (_CLOSE_RANGE_BAND - 1)
    if premium <= 0:
        return 0.0, premium, proximity
    return premium * proximity * _CLOSE_RANGE_INCENTIVE_WEIGHT, premium, proximity


# The unmoved-enemy discounts (T-332, upstream 99e21e1ff3 / b1d72fe9f5): hit
# chances at Java's REPRESENTATIVE_TO_HIT 8 (BasicPathRanker.java:168), from
# Compute.oddsAbove's 2d6 table (Compute.java:416-442)
_REPRESENTATIVE_TO_HIT = 8
_ODDS_ABOVE = (100.0, 100.0, 100.0, 97.2, 91.6, 83.3, 72.2, 58.3, 41.6, 27.7, 16.6, 8.3, 2.78, 0)
# Compute.getAttackerMovementModifier (Compute.java:2901-2955) of a mek without
# a dual cockpit, UMUs, jumping / hopping jack or a woods saw, by
# princess_physical.path_movement_type; a sprint is AUTOMATIC_FAIL (None)
_ATTACKER_MOVEMENT_MOD = {"none": 0, "walk": 1, "run": 2, "skid": 3, "jump": 3, "sprint": None}


def odds_above(n: int) -> float:
    """Java ``Compute.oddsAbove(n)`` (2d6, Compute.java:416-442): percent."""
    if n <= 2:
        return 100.0
    if n > 12:
        return 0
    return _ODDS_ABOVE[n]


def attacker_movement_damage_discount(move: dict, unit_obs: dict) -> float:
    """Java ``BasicPathRanker.attackerMovementDamageDiscount``
    (BasicPathRanker.java:400-416): the share of her own damage estimate
    against an unmoved enemy that the path's movement leaves her, the hit
    chance at 8 + attacker movement modifier over the one at 8. The modifier
    is ``Compute.getAttackerMovementModifier`` of the path's last step's
    movement type (``MovePath.getLastStepMovementType``: the path as listed;
    ``princess_physical.path_movement_type``): standing still 1.0, walked
    27.7 / 41.6, ran 16.6 / 41.6, jumped 8.3 / 41.6, sprinted 0.

    The pre-merge Java had no such factor: tests replaying old-Java records
    switch it off (``tests/sim_validation/pre_merge.py`` ``unmoved``, T-350)."""
    if move.get("clipped_from"):
        # A long-range path cut to its legal steps (princess_longrange.clip_move):
        # the listed path ends on an illegal step, MOVE_ILLEGAL (MoveStep.java:1348-1362,
        # 1872), which has no modifier (Compute.java:2928-2952): 1.0
        return 1.0
    return _MOVE_DISCOUNT[path_movement_type(move, unit_obs.get("mp_walk", 0), unit_obs)]


def _move_discount(mod: int | None) -> float:
    """``attackerMovementDamageDiscount``'s value for a modifier (None: a sprint)."""
    if mod is None:
        return 0.0
    if mod <= 0:
        return 1.0
    return odds_above(_REPRESENTATIVE_TO_HIT + mod) / odds_above(_REPRESENTATIVE_TO_HIT)


_MOVE_DISCOUNT = {mt: _move_discount(mod) for mt, mod in _ATTACKER_MOVEMENT_MOD.items()}


class HexCover(NamedTuple):
    """The ``HexProperties`` labels the unmoved estimate reads
    (HexPropertiesMap.java:87-160) and the discount they give."""
    concealment: int        # Compute.getTargetTerrainModifier of a standing reference mek
    concealment_edge: bool  # concealing, with an on-board neighbour that is not
    partial_cover: bool     # water depth exactly 1 (the hex's, whatever stands on it)
    discount: float         # incomingFireTerrainDiscount(HexProperties)


def _terrain_discount(concealment: int, edge: bool, partial: bool) -> float:
    """Java ``BasicPathRanker.incomingFireTerrainDiscount(HexProperties)``
    (BasicPathRanker.java:439-447)."""
    cover = (concealment if edge else 0) + (1 if partial else 0)
    if cover <= 0:
        return 1.0
    return odds_above(_REPRESENTATIVE_TO_HIT + cover) / odds_above(_REPRESENTATIVE_TO_HIT)


def hex_cover(board: Board) -> list[list[HexCover]]:
    """``[x][y]`` -> ``HexCover``: Java ``HexPropertiesMap.of``
    (HexPropertiesMap.java:87-153; built per round per board,
    BasicPathRanker.java:453-461). Concealment is
    ``Compute.getTargetTerrainModifier`` (Compute.java:3303-3436) for a
    reference ``BipedMek`` standing in the hex (elevation 0, height 1): the
    woods level where the foliage reaches above it (``foliage_elev`` >= 2),
    + smoke, an active geyser, industrial, screens. On the sim's boards every
    woods hex is ``woods:1`` / ``woods:2`` with ``foliage_elev:2`` and none has
    the others (audit 2026-12-16), so it is the woods level of the board's
    terrain. The edge: concealing and at least one on-board neighbour with
    concealment 0 (``hasOpenNeighbor``: off-board neighbours skipped). Partial
    cover: the hex's water level is exactly 1. Woods and water never change in
    the sim (no fire), so the labels are built once per board object."""
    got = board.__dict__.get("_princess_hex_cover")
    if got is not None:
        return got
    w, h = board.width, board.height
    conc = [[0] * h for _ in range(w)]
    for x in range(w):
        for y in range(h):
            t = board.terrain(x, y)
            conc[x][y] = 2 if t == Terrain.HEAVY_WOODS else 1 if t == Terrain.LIGHT_WOODS else 0
    out = []
    for x in range(w):
        col = []
        for y in range(h):
            c = conc[x][y]
            edge = c > 0 and any(conc[nx][ny] == 0 for nx, ny in board.neighbors(x, y))
            partial = board.water_depth(x, y) == 1
            col.append(HexCover(c, edge, partial, _terrain_discount(c, edge, partial)))
        out.append(col)
    board._princess_hex_cover = out
    return out


def incoming_fire_terrain_discount(board: Board, x: int, y: int) -> float:
    """Java ``BasicPathRanker.incomingFireTerrainDiscount(MovePath)``
    (BasicPathRanker.java:432-447): the share of an unmoved enemy's damage
    estimate that the cover of her path's end hex (as listed,
    ``path.getFinalCoords``) lets through: woods level on a woods edge, + 1
    at water depth 1, as the hit chance at 8 + that over the one at 8
    (``hex_cover``).

    The pre-merge Java had no such factor: tests replaying old-Java records
    switch it off (``tests/sim_validation/pre_merge.py`` ``unmoved``, T-350)."""
    if not (0 <= x < board.width and 0 <= y < board.height):
        return 1.0      # HexPropertiesMap.at: off-board is NOTHING
    got = board.__dict__.get("_princess_hex_cover")
    return (got or hex_cover(board))[x][y].discount


def _hex_direction(x1: int, y1: int, x2: int, y2: int,
                   board: Board | None = None) -> int:
    """Hex direction (0-5) from (x1,y1) to (x2,y2): the board's bearing
    rounded half to even. Not Java's ``Coords.direction`` where the bearing
    sits on a 30-degree boundary (a hex due west: 4, Java 5); that is
    ``firing.java_hex_direction``, which the facing term uses. Kept for the
    scripted policies and facing guesses that use it."""
    bearing = board.hex_bearing(x1, y1, x2, y2) if board else _hex_bearing_math(x1, y1, x2, y2)
    return round(bearing / 60) % 6


def _armor_bias(unit_obs: dict) -> int:
    """Armor-aware facing bias: +1 to face stronger left side, -1 for right, 0 if equal.

    Java's ``FacingDiffCalculator.getBiasTowardsFacing``
    (FacingDiffCalculator.java:179-196): the sum of ``Entity.getArmor(loc)``
    over the left and the right arm, leg and torso. ``getArmor(loc)`` is
    ``getArmor(loc, false)`` (Entity.java:3944-3946), the **front** armor
    only, and ``IArmorState.ARMOR_DESTROYED`` (-3, IArmorState.java:43) for a
    location that is destroyed (``Entity.applyDamage``, Entity.java:7419-7422)
    or blown off (``Mek.getArmor``, Mek.java:1771-1776), and for a live one
    whose armor a hit overflowed (TWDamageManager.java:3561). The sim's
    destroyed location has structure 0; its overflowed armor reads 0 and is
    listed in ``armor_overshot`` (``princess_physical.obs_with_elevation``,
    ``Unit.armor_overshot``; a Java observation carries the -3 itself).
    """
    left = 0
    right = 0
    overshot = unit_obs.get("armor_overshot", ())
    for loc in unit_obs.get("armor", []):
        name = loc.get("location", "")
        armor = (-3 if loc.get("internal", 1) <= 0 or name in overshot
                 else loc.get("armor", 0))
        if name in ("LA", "LL", "LT"):
            left += armor
        elif name in ("RA", "RL", "RT"):
            right += armor
    if left > right:
        return 1  # Bias counterclockwise (face strong left toward enemy)
    elif right > left:
        return -1  # Bias clockwise (face strong right toward enemy)
    return 0


def _facing_diff(dest_x: int, dest_y: int, dest_facing: int,
                 target_x: int, target_y: int,
                 unit_obs: dict | None = None,
                 board: Board | None = None,
                 bias: int | None = None) -> int:
    """Facing difference after tolerance, Java's ``FacingDiffCalculator``
    (FacingDiffCalculator.java:74-80, 95-105, 154-166).

    The desired facing is ``Coords.direction`` from her end hex to the enemy
    (``firing.java_hex_direction``: IdealHex centres, ``Math.atan``,
    ``Math.round`` half up, Coords.java:388-390, 438-458; a hex due west is
    5, not 4 as the board's rounded bearing gives) plus the armor bias; the
    raw diff (0-3) less the tolerance of 1, at least 0. In 1v1 the hex to
    face (``selectOneCoordsToFace``: the closest enemy when adjacent, else the
    enemies' median) is the enemy's hex either way. *board* is unused (kept
    for the callers).
    """
    desired = java_hex_direction(dest_x, dest_y, target_x, target_y)
    if bias is not None:
        # _armor_bias(unit_obs), when the caller has it
        desired = (desired + bias) % 6
    elif unit_obs is not None:
        desired = (desired + _armor_bias(unit_obs)) % 6
    diff = abs(dest_facing - desired)
    if diff > 3:
        diff = 6 - diff
    return max(0, diff - _FACING_TOLERANCE)


def _sum_weapon_damage(unit_obs: dict, dist: int) -> float:
    """Sum weapon damage for all weapons in range (any ``dist`` >= 0). No LOS check.

    Matches Java's FireControl.getMaxDamageAtRange() which is purely
    range-based (no firing arc, no LOS) and adds ``getDamage()`` only when
    positive: a variable-damage weapon (``DAMAGE_VARIABLE``) adds nothing. Cluster weapons use rackSize
    (missile count), not full effective damage. TACOPS_RANGE (extreme
    range) is disabled by default and not set by RLGameRunner, so only
    long_range is checked.
    """
    # Range 0 (the unmoved-enemy estimate when her end hex is inside the
    # enemy's area) counts every weapon: RangeType.rangeBracket returns
    # RANGE_OUT only beyond long range (RangeType.java:137-153), and the
    # minimum-range bracket is not RANGE_OUT (FireControl.java:2820)
    total = 0.0

    # The AMS is a weapon in Java's list (an AmmoWeapon: ISAMS / CLAMS damage
    # 2 "for manual operation", ranges 0 / 1 / 1 / 1 / 1, ISAMS.java:63-69)
    # and equipment in the sim's: it counts 2 within one hex when it is not
    # crippled (Mounted.isCrippled, Mounted.java:1242-1248: not destroyed or
    # missing, AMS ammunition left)
    if dist <= 1 and unit_obs.get("ams_ready") and unit_obs.get("ams_ammo"):
        total += 2

    for w in unit_obs.get("weapons", []):
        # Java skips weapon.isCrippled(): destroyed (from applyDamage on: a
        # weapon hit this phase still counts), breached, missing
        if weapon_unusable(w, unit_obs):
            continue
        # Out of ammo: Java skips weapon.isCrippled() (destroyed or dry)
        if w.get("out_of_ammo", False):
            continue
        damage = w.get("damage", 0)
        if damage <= 0:
            continue

        # Range check only (Java's getMaxDamageAtRange ignores firing arc)
        long_range = w.get("long_range", 0)
        if dist > long_range:
            continue

        # Variable-damage weapons (the Snub-Nose PPC) count nothing: Java adds
        # WeaponType.getDamage() only when it is > 0, and theirs is
        # DAMAGE_VARIABLE (-3) (FireControl.java:2810-2822)
        if w.get("damage_short", 0) > 0:
            continue

        # Cluster weapons: Java uses rackSize, not full effective damage
        # Our obs dict "damage" is rackSize * perMissileDmg (e.g. SRM-2 = 4)
        # Java's weaponDamage for clusters = rackSize (e.g. SRM-2 = 2)
        name = w.get("name", "")
        if "SRM" in name or "LRM" in name:
            # Extract rack size from name (SRM 2 → 2, LRM 15 → 15)
            parts = name.split()
            try:
                rack_size = int(parts[-1])
                total += rack_size
            except (ValueError, IndexError):
                total += damage
        else:
            total += damage

    return total


def _max_damage_at_range(unit_obs: dict, from_x: int, from_y: int,
                         from_facing: int, target_x: int, target_y: int,
                         board: Board, los_table: LosTable) -> float:
    """Max damage with terrain LOS check. Used by evaluateMovedEnemy path.

    Checks LOS first (returns 0 if blocked), then delegates to
    _sum_weapon_damage for the range-based damage calculation.
    """
    if not los_table.has_los(from_x, from_y, target_x, target_y):
        return 0.0

    dist = board.hex_distance(from_x, from_y, target_x, target_y)
    return _sum_weapon_damage(unit_obs, dist)


def current_height(unit_obs: dict) -> int:
    """Java ``Mek.height()`` of the unit as it stands now: 0 prone, 1
    standing (``getHeight()``, the attacker's ``attackHeight`` in
    ``LosEffects.calculateLOS``)."""
    return 0 if unit_obs.get("prone", False) else 1


def current_rel_height(unit_obs: dict, board: Board) -> int:
    """The unit's height above its hex level as it stands now: Java
    ``Entity.getElevation() + getHeight()`` (``relHeight()``; ``Mek.height()``
    0 prone, 1 standing; LosEffects.java:642-653, the heights ``getCachedLos``
    -> ``calculateLOS`` draws at any hex). The elevation is the unit's own
    (the observation's ``elevation``, ``princess_physical._own_elevation``,
    as the physical guess reads it; where its hex puts a unit when the
    observation has none): minus the water depth on the bottom, the deck on a
    bridge deck, the roof on a roof, 0 on the ground floor of a building, below
    0 in a basement. Until 2026-12-01 it was read off the hex (``los_height``),
    which after buildings step B4 put a unit inside a building on its roof
    (a standing mek on the ground floor of a 4-storey building at 5, not 1)."""
    return _own_elevation(unit_obs, board) + current_height(unit_obs)


def rel_is_table(unit_obs: dict, enemy_obs: dict, board: Board) -> bool:
    """Both units standing on the surface of a dry hex: ``los_as_they_stand``
    from any dry end hex is the sim's standing table (a shortcut of the score;
    the same value).

    The enemy-water clause is not implied by ``rel == 1``: a mek standing on a
    bridge deck at elevation 0 over water (BattleForce 2 (2,6), depth 1) has
    ``current_rel_height`` 1, but Java's table puts it on the hex floor
    (``java_table_los``), not the sim's surface table. On (2,6) the two tables
    happen to agree with every dry hex, so the clause changes no value on the
    supported boards; it keeps the shortcut true wherever they would not. Her
    own hex needs no such clause: the score tests her end hex for water itself.
    Nor is it the table when the enemy stands inside a building of two or
    more storeys (``los_in_building`` at top 1): from an end hex inside a
    building too, Java draws the line with ``thruBldg``
    (``los_as_they_stand``)."""
    ex, ey = enemy_obs["x"], enemy_obs["y"]
    return (current_rel_height(unit_obs, board) == 1 and current_rel_height(enemy_obs, board) == 1
            and not board.water_depth(ex, ey) and not los_in_building(board, ex, ey, 1))


def java_table_los(los_table: LosTable, board: Board, ax: int, ay: int, tx: int, ty: int) -> bool:
    """Java's precomputed line-of-sight table (``LosLookupTable``, built once
    per Princess at her first ``getLosLookupTable`` call, RLPrincess.java:87-92;
    a new Princess every game, RLGameRunner.replacePrincess): a standing mek on each hex's
    *floor* (``LosEffects.prepLosAttackInfo``, LosEffects.java:401-407:
    ``hex.floor() + 1``, ``Hex.floor() = level - depth()``, the water depth;
    a basement counts only with ``depth(true)``, Hex.java:396-411), drawn
    without the water rules (no underwater combat, no land / submerged block:
    the attack info has none of those flags). The sim's ``LosTable`` draws a
    standing mek on the hex *surface*; the two differ only where a hex of the
    pair is water (``compute_los`` at the floor heights, cached on the table).

    Not Java's after a building / bridge collapse: Java's table is never
    rebuilt (the field is set once, RLPrincess.java:88-91), so for the rest of
    the game she ANDs ``calculateLOS`` with the terrain as it was when the
    table was built; this reads *los_table*, the game's table of the current
    terrain (a ``LazyLosTable`` after a collapse). They differ only on pairs
    a collapse opened (old table: no line; current: a line). The observation's
    ``has_los`` has the same caveat (``RLBotClient.getLosTable``, kept across
    resets). docs/TODO.md T-063, "Java LOS tables not rebuilt after a collapse"."""
    if not (board.water_depth(ax, ay) or board.water_depth(tx, ty)):
        return los_table.has_los(ax, ay, tx, ty)
    cache = los_table.__dict__.get("_java_floor_los")
    if cache is None:
        cache = los_table.__dict__["_java_floor_los"] = {}
    key = (ax, ay, tx, ty)
    hit = cache.get(key)
    if hit is None:
        tb = getattr(los_table, "board", board)
        hit = cache[key] = compute_los(
            tb, ax, ay, tx, ty, tb.elevation(ax, ay) - tb.water_depth(ax, ay) + 1,
            tb.elevation(tx, ty) - tb.water_depth(tx, ty) + 1, False)
    return hit


def los_as_they_stand(los_table: LosTable, board: Board,
                      ax: int, ay: int, a_rel: int, tx: int, ty: int, t_rel: int,
                      a_height: int = 1, t_height: int = 1) -> bool:
    """Princess's line of sight in her moved-enemy estimates (Java
    ``BasicPathRanker.getCachedLos``, BasicPathRanker.java:350-375): Java's
    precomputed table (``java_table_los``: standing meks on hex floors), and
    where it has a line ``LosEffects.calculateLOS``
    with each entity's *current* height and elevation at the given hexes
    (LosEffects.java:563-631: the attacker's top at ``getHeight() +
    getElevation() + level``, the target's at ``relHeight() + level``) -- so a
    prone or submerged unit is scored as it lies at every hex, also on the
    paths that stand it up. ``a_rel`` / ``t_rel``: ``current_rel_height``;
    ``a_height`` / ``t_height``: ``current_height``.

    When both tops are inside a building at the given hexes (``los_in_building``
    of ``abs height - level``, LosEffects.java:962-972 / 1016-1026, decided
    on the live *board*: a rolled basement) the line is Java's with
    ``thruBldg`` (``LosTable.effects_inside``, as weapon fire's
    ``firing.unit_los_full``): the building levels or hexes between them,
    the difference of the two bases counted as levels.

    Java memoises the result per (attacker hex, target hex) for one
    ``rankPaths`` call (``PathRankerState.getLosCache``, cleared at its
    start, PathRanker.java:110); with one enemy the two directions never
    share a key with different entities (her fire is keyed (her end hex,
    enemy hex), the enemy's (enemy hex, her end hex); a path onto the enemy's
    hex shares (P, P), symmetric), so the memo returns what is computed
    here."""
    if not java_table_los(los_table, board, ax, ay, tx, ty):
        return False
    a_abs, t_abs = board.elevation(ax, ay) + a_rel, board.elevation(tx, ty) + t_rel
    if (board.has_any_building and (ax, ay) != (tx, ty)
            and los_in_building(board, ax, ay, a_rel)
            and los_in_building(board, tx, ty, t_rel)):
        return los_table.effects_inside(ax, ay, a_abs, a_height, tx, ty, t_abs, t_height)[0]
    if a_rel == 1 and t_rel == 1 and not (board.water_depth(ax, ay) or board.water_depth(tx, ty)):
        return True
    return los_table.los_at(ax, ay, a_abs, tx, ty, t_abs)


# The penalty for ending a sprint inside an enemy's weapon range
# (BasicPathRanker.java:118-120, SPRINT_INTO_THREAT_PENALTY)
_SPRINT_INTO_THREAT_PENALTY = 250.0


def sprint_forfeits_attacks(move: dict) -> bool:
    """Whether the path scores none of her own damage against a moved enemy
    because it sprints (``evaluateMovedEnemy``, BasicPathRanker.java:874-883:
    ``isSprintingPath(pathCopy)``, :929-933, the last step's movement type of
    the clipped copy; no weapon or physical estimate of hers). Against an
    unmoved enemy the same rule is the movement discount's 0
    (``attacker_movement_damage_discount``).

    The pre-merge Java scored a sprint's own damage like any other path's:
    tests replaying old-Java records switch it off
    (``tests/sim_validation/pre_merge.py`` ``sprint_penalty``, T-350)."""
    return bool(move.get("is_sprint"))


def _max_weapon_range(obs: dict) -> int:
    """``Princess.getMaxWeaponRange(enemy, false)`` =
    ``ArtilleryReach.maxWeaponRange`` (ArtilleryReach.java:137-167) of a
    unit's record: the longest long range among its ready weapons
    (``Mounted.isReady``: not destroyed, breached or missing; ammunition not
    looked at), the AMS among them (long range 1); no physical-attack floor
    for a ``BipedMek`` (``getEntityType() == ETYPE_MEK`` is false), no
    artillery among the sim's units, TacOps extreme range off.
    ``princess_paths.max_weapon_range`` on the unit itself."""
    best = 1 if obs.get("ams_ready") else 0
    for w in obs.get("weapons", []):
        if not weapon_unusable(w, obs):
            best = max(best, int(w.get("long_range", 0)))
    return best


def sprint_exposure_penalty(move: dict, enemy_obs: dict, enemy_has_moved: bool,
                            enemy_area: ConvexBoardArea | None) -> float:
    """``calculateSprintExposurePenalty`` (BasicPathRanker.java:1010-1056, on
    ``rankPath``'s clipped copy, :2248-2265): 250 for a sprint path whose end
    hex lies within the enemy's maximum weapon range (``findSprintThreat``,
    :961-989) of where it can fire from -- its hex once it has moved
    (``evaluateAsMoved``), else the point of its movable area closest to her
    end hex (``getClosestCoordsTo``; its hex without an area), the distance
    taken from her end hex (``Coords.distance``). 0 for any other path; no
    forced withdrawal (off on both backends, the behaviour never
    ``ForcedWithdrawal``).

    The pre-merge Java had no such term (``pre_merge.py`` ``sprint_penalty``)."""
    if not move.get("is_sprint"):
        return 0.0
    x, y = move["dest_x"], move["dest_y"]
    fx, fy = enemy_obs["x"], enemy_obs["y"]
    if not enemy_has_moved and enemy_area is not None:
        fx, fy = enemy_area.closest_coords_to(x, y)
    if java_distance(x, y, fx, fy) <= _max_weapon_range(enemy_obs):
        return _SPRINT_INTO_THREAT_PENALTY
    return 0.0


def _approx_closest_range(dest_x: int, dest_y: int,
                          enemy_x: int, enemy_y: int,
                          enemy_run_mp: int,
                          board: Board | None = None) -> int:
    """Approximate range to the closest hex an unmoved enemy can reach.

    Fallback for callers without the enemy's potential end hexes (no game):
    linear approximation max(1, dist - run_mp); not Java's rule (that is the
    convex area of ``princess_area``).
    """
    current_dist = board.hex_distance(dest_x, dest_y, enemy_x, enemy_y) if board else _hex_distance_math(dest_x, dest_y, enemy_x, enemy_y)
    return max(1, current_dist - enemy_run_mp)


def score_move(move: dict, unit_obs: dict, enemy_obs: dict,
               board: Board, board_hexes: list[dict],
               los_table: LosTable,
               enemy_has_moved: bool = True,
               friends_coords: tuple[int, int] | None = ...,
               enemy_reachable_hexes: set[tuple[int, int]] | None = None,
               enemy_reachable_ends: set[tuple[int, int, int]] | None = None) -> float:
    """Princess's utility (Java ``RankedPath.rank``) of ``move``; see
    ``score_move_parts``."""
    return score_move_parts(move, unit_obs, enemy_obs, board, board_hexes, los_table,
                            enemy_has_moved, friends_coords, enemy_reachable_hexes,
                            enemy_reachable_ends)[0]


def score_move_parts(move: dict, unit_obs: dict, enemy_obs: dict,
                     board: Board, board_hexes: list[dict],
                     los_table: LosTable,
                     enemy_has_moved: bool = True,
                     friends_coords: tuple[int, int] | None = ...,
                     enemy_reachable_hexes: set[tuple[int, int]] | None = None,
                     enemy_reachable_ends: set[tuple[int, int, int]] | None = None,
                     phys: PhysicalContext | None = None,
                     enemy_area: ConvexBoardArea | None = None,
                     cache: dict | None = None,
                     hazard: float | None = None,
                     parts: dict | None = None,
                     defend: bool = False,
                     ) -> tuple[float, float]:
    """``(utility, expected_damage)`` of a move: Java's ``RankedPath.rank`` and
    ``RankedPath.expectedDamage`` (``BasicPathRanker.java:1086–1087``: the
    path's maximum damage estimate, own firing + physical damage, the
    ``max_damage_done`` inside the bravery term).

    Score a move using Java Princess's BasicPathRanker formula (1v1 simplified).

    utility = -fallMod + braveryMod - aggressionMod + closeRangeIncentive - herdingMod
              - facingMod

    The closing incentive (``close_range_incentive``) and its square-up
    facing rule are upstream's (T-214, ported 2026-12-16).

    Java uses two code paths depending on whether the enemy has moved:
    - evaluateMovedEnemy (enemy_has_moved=True): Uses actual positions, terrain
      LOS at both units' current height and elevation (``los_as_they_stand``),
      discount=0.42. Includes her best physical attack (kick, punches,
      club) and the enemy's priced physical threat against her when adjacent
      (``princess_physical``, T-213: Java's guessed to-hits from the path's
      end state, BasicPathRanker.java:704-742, 823-853).
    - evaluateUnmovedEnemy (enemy_has_moved=False): Uses the range to the
      closest point of the convex area of the enemy's potential end hexes (0
      inside it: every weapon counts), own damage only when that whole area is
      in her forward arc (``princess_area``; no terrain LOS), NO LOS check
      for enemy damage, discount=0.25. No own physical damage; the enemy's
      flank kick (``canFlankAndKick``) against its potential end positions.

    friends_coords: The herding anchor (Java ``PathRanker.rankPaths``' ally
        centre: the friendly heat map's hot spot, ``Game.princess_anchor``).
        Defaults to the unit's own position (unit_obs x/y), for callers without
        a game; None: no anchor, herding 0.
    enemy_reachable_hexes: The hexes of the enemy's potential end positions
        (Java ``PathEnumerator.getUnitPotentialLocations``: its paths as
        Princess's enumerator finds them, ``princess_paths.candidate_paths``).
        The unmoved path reads their convex area (``princess_area``). Without
        them (callers without a game): range max(1, dist - run_mp), own fire
        always credited -- not Java's rule.
    enemy_reachable_ends: The enemy's potential end positions (x, y, facing)
        (Java ``PathEnumerator.getUnitPotentialLocations``) for the flank-kick
        term of the unmoved path; None: no flank term.
    phys: The decision's ``princess_physical.PhysicalContext`` (computed here
        when not given; ``_order_keys`` builds it once per decision).
    enemy_area: The convex area of *enemy_reachable_hexes*
        (``princess_area.ConvexBoardArea``; built here when not given,
        ``_order_keys`` builds it once per decision).
    cache: The decision's memo (``_order_keys``; same units, enemy and board
        for every move): ``"bias"`` = ``_armor_bias(unit_obs)``, ``"mine"`` /
        ``"theirs"`` = ``_sum_weapon_damage`` by range, ``"area"`` = the
        range to *enemy_area* by hex and her line-of-fire test by hex and
        facing, ``"rel"`` = both units' ``current_rel_height`` and
        ``rel_is_table``, ``"los"`` = both lines of sight by end hex. The values
        are the ones computed without it.
    hazard: The path's hazard (Java ``checkPathForHazards``, the first part
        of the damage she expects to take, BasicPathRanker.java:851-852;
        ``princess_hazard.path_hazard``: the water term), when the caller has
        it (``_order_keys``: one context per decision); computed here when
        not given.
    parts: when given, filled with the score's terms under Java's score-map
        names (``BasicPathRanker.rankPath``; read-only, the score is the
        same): the comparison of ``tests/test_princess_rank_terms.py``.
    defend: her force's combat posture this round is DEFEND
        (``princess_posture``, ``Game.princess_posture``; T-330): no
        aggression term while she stands within 15 hexes of the enemy.
        False (ATTACK) for callers without a game.
    """
    if cache is None:
        cache = {"bias": _armor_bias(unit_obs), "mine": {}, "theirs": {}}
    mine, theirs = cache["mine"], cache["theirs"]
    dest_x = move["dest_x"]
    dest_y = move["dest_y"]
    facing = move["facing"]
    success_prob = move.get("success_probability", 1.0)

    ex = enemy_obs.get("x", -1)
    ey = enemy_obs.get("y", -1)

    if ex < 0 or ey < 0:
        return 0.0, 0.0


    # A path of a list ranked unvalidated that is no legal move is cut to its
    # legal steps (``princess_longrange.clip_move``; "clipped_from": the end
    # hex and facing of the path as listed). Java cuts only the copy it
    # stores: ``BasicPathRanker.rankPath`` clones the path (:833) and
    # ``calculateMovePathPSRDamage(movingUnit, pathCopy)`` (:851) runs
    # ``clipToPossible`` on the clone (SharedUtility.java:219). Three terms
    # still read the path as listed: ``evaluateUnmovedEnemy(enemy, path, ...)``
    # (:891: end hex and facing, the flank kick included), the aggression
    # term's ``distanceToClosestEnemy(movingUnit, path.getFinalCoords(), game)``
    # (:974) and the enemies' median for the facing term (:1001-1002; with one
    # enemy the median is its hex whatever the position). Everything else
    # (``evaluateMovedEnemy``, herding, the facing term's own hex and facing,
    # hexes moved) reads the clipped copy.
    ux, uy, ufacing = move.get("clipped_from") or (dest_x, dest_y, facing)

    # --- fallMod ---
    if success_prob <= 0.0:
        fall_mod = _UNIT_DESTRUCTION_FACTOR
    else:
        fall_mod = (1.0 - success_prob) * _FALL_SHAME

    # --- braveryMod = successProb * maxDamageDone * bravery - expectedDamageTaken ---
    dist_to_enemy = board.hex_distance(ux, uy, ex, ey)

    if enemy_has_moved:
        # === evaluateMovedEnemy path ===
        # Uses actual positions, terrain LOS, discount=0.42
        discount = _QUICK_DAMAGE_DISCOUNT

        # (_max_damage_at_range both ways: line of sight, then the range sum)
        clipped_dist = board.hex_distance(dest_x, dest_y, ex, ey)
        # line of sight at both units' current state (getCachedLos); both
        # standing on dry ground and a dry end hex: the standing table itself
        # (memoised per end hex for the decision, as Java's cache)
        by_end = cache.get("los")
        if by_end is None:
            by_end = cache["los"] = {}
        both = by_end.get((dest_x, dest_y))
        if both is None:
            rel = cache.get("rel")
            if rel is None:
                rel = cache["rel"] = (current_rel_height(unit_obs, board),
                                      current_rel_height(enemy_obs, board),
                                      rel_is_table(unit_obs, enemy_obs, board),
                                      current_height(unit_obs), current_height(enemy_obs))
            if rel[2] and not board.water_depth(dest_x, dest_y):
                both = (los_table.has_los(dest_x, dest_y, ex, ey),
                        los_table.has_los(ex, ey, dest_x, dest_y))
            else:
                both = (los_as_they_stand(los_table, board, dest_x, dest_y, rel[0], ex, ey, rel[1],
                                          rel[3], rel[4]),
                        los_as_they_stand(los_table, board, ex, ey, rel[1], dest_x, dest_y, rel[0],
                                          rel[4], rel[3]))
            by_end[(dest_x, dest_y)] = both
        mine_los, theirs_los = both
        my_firing_damage = 0.0
        if mine_los:
            v = mine.get(clipped_dist)
            if v is None:
                v = mine[clipped_dist] = _sum_weapon_damage(unit_obs, clipped_dist)
            my_firing_damage = v
        my_firing_damage = my_firing_damage * discount

        if phys is None:
            phys = physical_context(unit_obs, enemy_obs, board, True)
        # her best physical attack (calculateMyPhysicalDamagePotential, T-213)
        my_physical_damage = my_physical_damage_of(move, unit_obs, phys, board)
        if sprint_forfeits_attacks(move):
            # a sprint: no own damage of hers (BasicPathRanker.java:874-883)
            my_firing_damage = my_physical_damage = 0.0

        max_damage_done = my_firing_damage + my_physical_damage

        enemy_firing_damage = 0.0
        if theirs_los:
            v = theirs.get(clipped_dist)
            if v is None:
                v = theirs[clipped_dist] = _sum_weapon_damage(enemy_obs, clipped_dist)
            enemy_firing_damage = v
        expected_damage_taken = enemy_firing_damage * discount
        enemy_fire = expected_damage_taken

        # The enemy's physical threat (calculateEnemyPhysicalThreat, T-213),
        # when adjacent
        enemy_phys = their_physical_threat(move, unit_obs, phys, board)
        expected_damage_taken += enemy_phys

    else:
        # === evaluateUnmovedEnemy path (BasicPathRanker.java:324-383) ===
        # Both estimates at the range from her end hex to the closest point
        # of the convex area of the enemy's potential end hexes
        # (getClosestCoordsTo; 0 inside it), discount 0.25, no LOS; her own
        # fire only when the whole area lies in her forward arc as two hex
        # lines through the hex behind her end hex bound it (isInMyLoS), and
        # not after a sprint (:366: the movement discount is 0 for a sprint);
        # hers x the movement discount (:370), the enemy's x the cover
        # discount of her end hex as listed (:375; T-332).
        discount = _UNMOVED_DAMAGE_DISCOUNT

        if enemy_area is None and enemy_reachable_hexes is not None:
            enemy_area = ConvexBoardArea.of_potential_locations(enemy_reachable_hexes, board)
        if enemy_area is not None:
            by_hex = cache.setdefault("area", {})
            if by_hex.get("of") is not enemy_area:
                by_hex.clear()
                by_hex["of"] = enemy_area
            approx_range = by_hex.get((ux, uy))
            if approx_range is None:
                approx_range = by_hex[(ux, uy)] = closest_range(enemy_area, ux, uy)
            # Mek.canChangeSecondaryFacing of her unit as it starts the move:
            # not prone (no unit of the sim has the no-twist quirk; the
            # torso is not yet twisted in the movement phase, Entity.newRound)
            in_arc = by_hex.get((ux, uy, ufacing))
            if in_arc is None:
                in_arc = by_hex[(ux, uy, ufacing)] = in_my_los(
                    enemy_area, ux, uy, ufacing, not unit_obs.get("prone", False))
        else:
            enemy_run_mp = enemy_obs.get("mp_run", 0)
            approx_range = _approx_closest_range(ux, uy, ex, ey, enemy_run_mp, board)
            in_arc = True

        my_firing_damage = 0.0
        if in_arc:
            v = mine.get(approx_range)
            if v is None:
                v = mine[approx_range] = _sum_weapon_damage(unit_obs, approx_range)
            my_firing_damage = v * discount * attacker_movement_damage_discount(move, unit_obs)

        # No own physical damage in evaluateUnmovedEnemy
        max_damage_done = my_firing_damage

        # Enemy damage: unconditional (no LOS check), uses closest-reachable range
        v = theirs.get(approx_range)
        if v is None:
            v = theirs[approx_range] = _sum_weapon_damage(enemy_obs, approx_range)
        expected_damage_taken = v * discount * incoming_fire_terrain_discount(board, ux, uy)
        enemy_fire = expected_damage_taken

        # The enemy flanking and kicking her (canFlankAndKick)
        enemy_phys = 0.0
        if enemy_reachable_ends:
            if phys is None:
                phys = physical_context(unit_obs, enemy_obs, board, False,
                                        enemy_reachable_ends)
            flank_from = move
            if (ux, uy, ufacing) != (dest_x, dest_y, facing):
                flank_from = {"dest_x": ux, "dest_y": uy, "facing": ufacing}
            enemy_phys = flank_kick_damage(flank_from, phys)
            expected_damage_taken += enemy_phys

    # The path's own hazard: Java's expectedDamageTaken starts with it
    # (calculateMovePathPSRDamage, 0 without the leaping option, +
    # checkPathForHazards, :851-852) and adds the enemy's estimate (:939)
    if hazard is None:
        hazard = path_hazard(move, hazard_context(unit_obs, board))
    if hazard:
        expected_damage_taken = hazard + expected_damage_taken

    # A sprint path's own damage is 0 (sprint_forfeits_attacks above; the
    # unmoved estimate's movement discount); the pre-merge Java scored it like
    # any other path's (tests/test_princess_sprint.py, under its switch)
    bravery_mod = success_prob * max_damage_done * _BRAVERY - expected_damage_taken

    # --- closeRangeIncentive (close_range_incentive; T-214) on rankPath's
    # distToEnemy (:2101), before the aggression term's 0 -> 2 ---
    melee = cache.get("melee")
    if melee is None:
        melee = cache["melee"] = estimated_melee_damage(unit_obs)
    close_incentive, close_premium, close_proximity = close_range_incentive(
        unit_obs, dist_to_enemy, melee, mine)

    # --- aggressionMod = distToEnemy * hyperAggression ---
    # Java's distanceToClosestEnemy returns raw hex distance (walkMP modifier
    # is only used for multi-enemy "which is closest" comparison, not the value).
    if dist_to_enemy == 0:
        dist_to_enemy = 2  # Java: minimum 2 for non-infantry at same hex
    # Under DEFEND with her CURRENT distance (not the path's) within contact
    # range: 0 for every path of the pass (calculateAggressionMod,
    # BasicPathRanker.java:1096-1100; T-330)
    if defend and board.hex_distance(unit_obs["x"], unit_obs["y"], ex, ey) <= THREAT_CONTACT_RANGE:
        aggression_mod = 0.0
    else:
        aggression_mod = dist_to_enemy * _HYPER_AGGRESSION

    # --- herdingMod = distToFriends * herdMentality (calculateHerdingMod) ---
    # The anchor: her friendly heat map's hot spot; null (no term) until her
    # first move is in the map and whenever its entries have decayed to 0.
    if friends_coords is ...:
        # Default (callers without a game): the unit's own position
        fx = unit_obs.get("x", -1)
        fy = unit_obs.get("y", -1)
    elif friends_coords is None:
        fx, fy = -1, -1
    else:
        fx, fy = friends_coords

    if fx >= 0 and fy >= 0:
        herding_mod = board.hex_distance(dest_x, dest_y, fx, fy) * _HERD_MENTALITY
    else:
        herding_mod = 0.0

    # --- facingMod = 50 * facingDiff ---
    # Square-up (BasicPathRanker.java:2214-2227, FacingDiffCalculator.java:95-111):
    # while the closing incentive is > 0 and her melee estimate > 0 she faces
    # the closest enemy exactly (no armor bias, tolerance 0), when it is at
    # least one hex from the clipped end hex (findClosestEnemy's minDistance 1,
    # :2205-2208; PathRanker.java:486-490); otherwise the usual rule.
    square_up = close_incentive > 0 and melee > 0
    if square_up and (dest_x, dest_y) != (ex, ey):
        desired = java_hex_direction(dest_x, dest_y, ex, ey)
        diff = abs(facing - desired)
        if diff > 3:
            diff = 6 - diff
        facing_mod = _FACING_MOD_MULTIPLIER * diff
    else:
        facing_mod = _FACING_MOD_MULTIPLIER * _facing_diff(dest_x, dest_y, facing, ex, ey, unit_obs,
                                                           board, cache["bias"])

    # --- positionHoldMod: a path that moves no hex within contact range
    # holds its exchange (calculatePositionHoldMod, BasicPathRanker.java:
    # 2244-2245, 2400-2437; T-331, princess_hold): on the clipped copy's end
    # hex and hexes moved, with the bravery term's inputs and the posture ---
    hold_dist = board.hex_distance(dest_x, dest_y, ex, ey)
    hold_mod, hold_quality, hold_boost = position_hold_credit(
        move, unit_obs, board, hold_dist, success_prob, max_damage_done, expected_damage_taken,
        defend, _HYPER_AGGRESSION)

    # --- sprintExposurePenalty (calculateSprintExposurePenalty) ---
    sprint_penalty = sprint_exposure_penalty(move, enemy_obs, enemy_has_moved, enemy_area)

    # Java's sum order (BasicPathRanker.java:2256-2269; the terms the sim
    # does not have are 0 there in 1v1 and change no value): the sprint
    # penalty after the facing term, then the hold credit (:2266)
    utility = (-fall_mod + bravery_mod - aggression_mod + close_incentive - herding_mod - facing_mod
               - sprint_penalty)
    utility += hold_mod
    if parts is not None:
        parts.update(closeRangeIncentive=close_incentive, rlMelee=melee,
                     rlSquareUp=1.0 if square_up else 0.0)
        if close_premium is not None:
            parts.update(rlClosePremium=close_premium, rlCloseProximity=close_proximity)
        parts.update(successProbability=success_prob, fallMod=fall_mod,
                     damageExpectedPath=hazard or 0.0, myAttackFiring=my_firing_damage,
                     myAttackPhysical=my_physical_damage if enemy_has_moved else 0.0,
                     rlEnemyFire=enemy_fire, rlEnemyPhys=enemy_phys,
                     damageExpectedTotal=expected_damage_taken, braveryMod=bravery_mod,
                     closestEnemyDistance=board.hex_distance(ux, uy, ex, ey),
                     aggressionMod=aggression_mod, mutualSupportMod=herding_mod, facingMod=facing_mod,
                     sprintExposurePenalty=sprint_penalty, utility=utility)
        # T-330: the posture (CombatPosture ordinal) and the gate's distance
        parts.update(combatPosture=1.0 if defend else 0.0,
                     rlCurDist=float(board.hex_distance(unit_obs["x"], unit_obs["y"], ex, ey)))
        # T-332's inputs, on every path (the dump's rlRankTerms): the path as listed
        cov = hex_cover(board)[ux][uy] if board.in_bounds(ux, uy) else HexCover(0, False, False, 1.0)
        parts.update(rlMoveDiscount=attacker_movement_damage_discount(move, unit_obs),
                     rlTerrainDiscount=incoming_fire_terrain_discount(board, ux, uy),
                     rlConcealment=float(cov.concealment),
                     rlConcealmentEdge=1.0 if cov.concealment_edge else 0.0,
                     rlPartialCover=1.0 if cov.partial_cover else 0.0)
        # T-331: quality and credit (0 where it exits early), the boost where
        # the dump logs it (a zero-hex path within contact range), the end
        # hex's water label on the path as listed (HexProperties.heatSink:
        # depth >= 1, HexPropertiesMap.java:124, 136)
        parts.update(positionQuality=hold_quality, positionHoldMod=hold_mod,
                     rlHeatSinkHex=1.0 if board.in_bounds(ux, uy) and board.water_depth(ux, uy) >= 1
                     else 0.0)
        if hold_boost is not None:
            parts["rlHeatSinkBoost"] = hold_boost
    return (utility, max_damage_done)


class TieBreak(NamedTuple):
    """Context of one Princess decision for the last key of Java's path order
    (``tie_break_key``): a per-game seed (``Game.princess_tie_seed``), the
    round and the moving unit's index among the opponents."""
    seed: int
    round: int
    unit: int


def tie_break_key(move: dict, ctx: TieBreak | None) -> int:
    """Stand-in for the last key of Java's ``RankedPath.compareTo``.

    Java (``RankedPath.java:107``) ends the comparison with
    ``hashCode() > 0 ? 1 : -1``: the sign of an identity-based hash (the
    ``MovePath``'s ``MoveStep`` objects), fresh per path and decision, and
    the pick among fully tied paths depends on the order they entered the
    ``TreeSet`` and on its shape. The sim enumerates in a different order, so
    that is not portable. Modelling choice (not Java's rule): a uniform
    random pick among the moves still tied after rank, hexes moved and
    expected damage — the largest of independent 64-bit hashes of the move
    keyed by ``ctx``. It reads no dice (``Game.rng`` is untouched), and the
    same game state gives the same pick, so the reply oracle reproduces the
    live game's choice. The move is identified by its end state and cost, not
    by its hex path: the reply oracle enumerates her moves without the RL unit
    blocking and can hold a different path to the same move. ``ctx=None``: 0
    for every move (the first tied move in enumeration order wins), for
    callers without a game.
    """
    if ctx is None:
        return 0
    ident = (ctx.seed, ctx.round, ctx.unit, move["dest_x"], move["dest_y"], move["facing"],
             move["mp_used"], move.get("hexes_moved", 0), bool(move.get("is_jump")),
             bool(move.get("is_sprint")), move.get("bfs_pass"))
    # Her long-range list (princess_longrange) holds the same end state several
    # times (the clipped path, its decorations at each MP, the similar unit
    # path): each entry is a path of Java's ranked set, so each gets its own
    # hash ("copy": its number among the entries of the same identity). Other
    # lists carry no such key and hash as before.
    if move.get("copy"):
        ident += (move["copy"],)
    digest = hashlib.blake2b(repr(ident).encode(), digest_size=8).digest()
    return int.from_bytes(digest, "big")


def _order_keys(moves: list[dict], unit_obs: dict, enemy_obs: dict,
                board: Board, board_hexes: list[dict], los_table: LosTable,
                enemy_has_moved: bool, friends_coords, enemy_reachable_hexes,
                enemy_reachable_ends=None, defend: bool = False,
                ) -> list[tuple[float, int, float]]:
    """Java's deterministic path-order keys per move (``RankedPath.compareTo``,
    ``RankedPath.java:88–106``): rank, then hexes moved
    (``MovePath.getHexesMoved``: forward / backward steps, not turns or
    getting up; a jump's hexes), then expected damage — larger first.
    *defend*: ``score_move_parts``'."""
    keys = []
    phys = None
    if moves and enemy_obs.get("x", -1) >= 0 and enemy_obs.get("y", -1) >= 0:
        phys = physical_context(unit_obs, enemy_obs, board, enemy_has_moved,
                                enemy_reachable_ends)
    area = None
    if not enemy_has_moved and enemy_reachable_hexes is not None:
        area = ConvexBoardArea.of_potential_locations(enemy_reachable_hexes, board)
    # One score per distinct end state: her long-range list holds the same end
    # state many times (the clipped path, its decorations at each MP, the
    # similar unit paths), and the score reads nothing else of a move (end hex,
    # facing, MP, success probability, sprint / jump / prone, hexes moved, and
    # for a clipped path the end as listed) -- but the path's hazard, which
    # reads its hexes (0 for every path unless she has a location without
    # armor on a board with water: ``princess_hazard.hazard_context``)
    cache = {"bias": _armor_bias(unit_obs), "mine": {}, "theirs": {}}
    hctx = hazard_context(unit_obs, board) if moves else None
    scored: dict = {}
    for m in moves:
        hexes = m.get("hexes_moved", 0)
        hazard = path_hazard(m, hctx) if hctx is not None else 0.0
        ident = (m["dest_x"], m["dest_y"], m["facing"], m["mp_used"],
                 m.get("success_probability", 1.0), m.get("is_sprint", False),
                 m.get("is_jump"), m.get("prone"), hexes, m.get("clipped_from"), hazard,
                 m.get("end_elevation"))
        got = scored.get(ident)
        if got is None:
            got = scored[ident] = score_move_parts(
                m, unit_obs, enemy_obs, board, board_hexes, los_table, enemy_has_moved,
                friends_coords, enemy_reachable_hexes, enemy_reachable_ends, phys, area, cache,
                hazard, defend=defend)
        keys.append((got[0], hexes, got[1]))
    return keys


def rank_moves(moves: list[dict], unit_obs: dict, enemy_obs: dict,
               board: Board, board_hexes: list[dict],
               los_table: LosTable,
               enemy_has_moved: bool = True,
               friends_coords: tuple[int, int] | None = ...,
               enemy_reachable_hexes: set[tuple[int, int]] | None = None,
               tie_break: TieBreak | None = None,
               enemy_reachable_ends: set[tuple[int, int, int]] | None = None,
               defend: bool = False) -> list[int]:
    """Move indices best-first in Java's path order (``PathRanker.rankPaths``'
    reverse-ordered ``TreeSet``): rank, hexes moved, expected damage, then
    ``tie_break_key``; ``rank_moves(...)[0] == select_move(...)``."""
    keys = _order_keys(moves, unit_obs, enemy_obs, board, board_hexes, los_table,
                       enemy_has_moved, friends_coords, enemy_reachable_hexes,
                       enemy_reachable_ends, defend)
    full = [(-r, -h, -d, -tie_break_key(m, tie_break)) for (r, h, d), m in zip(keys, moves)]
    # sorted() is stable: with tie_break=None the first of fully tied moves leads
    return sorted(range(len(moves)), key=lambda i: full[i])


def select_move(moves: list[dict], unit_obs: dict, enemy_obs: dict,
                board: Board, board_hexes: list[dict],
                los_table: LosTable,
                enemy_has_moved: bool = True,
                friends_coords: tuple[int, int] | None = ...,
                enemy_reachable_hexes: set[tuple[int, int]] | None = None,
                tie_break: TieBreak | None = None,
                enemy_reachable_ends: set[tuple[int, int, int]] | None = None,
                keys: list | None = None, defend: bool = False) -> int:
    """Princess's move: the first path of Java's order (``PathRanker.getBestPath``
    = ``TreeSet.first()`` under ``Collections.reverseOrder()``, PathRanker.java:124,
    286): the highest rank, then the most hexes moved, then the most expected
    damage, then ``tie_break_key`` (first in enumeration order without
    ``tie_break``).

    enemy_reachable_hexes: The hexes of the enemy's potential end positions
        when it hasn't moved (``score_move_parts``).
    enemy_reachable_ends: (x, y, facing) of the enemy's potential end
        positions, for the flank-kick term when the enemy hasn't moved
        (``score_move_parts``).
    keys: the moves' order keys when the caller has them already
        (``_order_keys`` of the same arguments: ``Game._opponent_moves``
        computes them to decide which list she ranks).
    """
    if not moves:
        return 0
    if keys is None:
        keys = _order_keys(moves, unit_obs, enemy_obs, board, board_hexes, los_table,
                           enemy_has_moved, friends_coords, enemy_reachable_hexes,
                           enemy_reachable_ends, defend)
    best = max(keys)
    tied = [i for i, k in enumerate(keys) if k == best]
    if len(tied) == 1 or tie_break is None:
        return tied[0]
    # max() keeps the first of equal hashes (moves equal in every identity field)
    return max(tied, key=lambda i: tie_break_key(moves[i], tie_break))
