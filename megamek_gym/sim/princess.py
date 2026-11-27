"""Princess AI opponent — ports Java's BasicPathRanker scoring for 1v1.

Implements Java's BasicPathRanker.rankPath() for 1v1:
    utility = -fallMod + braveryMod - aggressionMod - herdingMod - facingMod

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

from megamek_gym.reward import hex_bearing as _hex_bearing_math, hex_distance as _hex_distance_math, in_firing_arc_with_twist
from megamek_gym.sim.board import Board
from megamek_gym.sim.los import LosTable, compute_terrain_modifier
from megamek_gym.sim.princess_physical import (
    PhysicalContext, flank_kick_damage, my_kick_damage, physical_context, their_kick_damage,
)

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


def _hex_direction(x1: int, y1: int, x2: int, y2: int,
                   board: Board | None = None) -> int:
    """Hex direction (0-5) from (x1,y1) to (x2,y2), matching Java Coords.direction()."""
    bearing = board.hex_bearing(x1, y1, x2, y2) if board else _hex_bearing_math(x1, y1, x2, y2)
    return round(bearing / 60) % 6


def _armor_bias(unit_obs: dict) -> int:
    """Armor-aware facing bias: +1 to face stronger left side, -1 for right, 0 if equal.

    Matches Java's FacingDiffCalculator.getBiasTowardsFacing().
    """
    left = 0
    right = 0
    for loc in unit_obs.get("armor", []):
        name = loc.get("location", "")
        armor = loc.get("armor", 0) + loc.get("rear_armor", 0)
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
                 board: Board | None = None) -> int:
    """Facing difference after tolerance, matching Java's FacingDiffCalculator.

    Raw diff (0-3) has tolerance subtracted and is clamped to >= 0.
    Default tolerance=1 means being off by 1 hexside is free.
    Desired facing includes armor-distribution bias (±1 hexside).
    """
    if dest_x == target_x and dest_y == target_y:
        return 0
    desired = _hex_direction(dest_x, dest_y, target_x, target_y, board)
    if unit_obs is not None:
        desired = (desired + _armor_bias(unit_obs)) % 6
    diff = abs(dest_facing - desired)
    if diff > 3:
        diff = 6 - diff
    return max(0, diff - _FACING_TOLERANCE)


def _sum_weapon_damage(unit_obs: dict, dist: int) -> float:
    """Sum weapon damage for all weapons in range. No LOS check.

    Matches Java's FireControl.getMaxDamageAtRange() which is purely
    range-based (no firing arc, no LOS). Cluster weapons use rackSize
    (missile count), not full effective damage. TACOPS_RANGE (extreme
    range) is disabled by default and not set by RLGameRunner, so only
    long_range is checked.
    """
    if dist <= 0:
        return 0.0

    total = 0.0

    for w in unit_obs.get("weapons", []):
        if w.get("destroyed", False):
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

        # Variable-damage weapons: use range-appropriate damage
        damage_short = w.get("damage_short", 0)
        if damage_short > 0:
            short_r = w.get("short_range", 0)
            med_r = w.get("medium_range", 0)
            if dist <= short_r:
                damage = damage_short
            elif dist <= med_r:
                damage = w.get("damage_medium", 0)
            else:
                damage = w.get("damage_long", 0)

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


def _is_in_forward_arc(dest_x: int, dest_y: int, facing: int,
                       target_x: int, target_y: int,
                       board: Board | None = None) -> bool:
    """Check if target is in forward 240-degree cone (not in rear arc).

    Approximates Java's isInMyLoS for evaluateUnmovedEnemy. Java checks
    whether the enemy's movable area intersects a 240-degree forward cone
    bounded by HexLines from the hex behind the unit. We approximate by
    checking the enemy's current position against the cone.

    For mechs that canChangeSecondaryFacing() (standard mechs), the cone
    extends +-120 degrees from facing (i.e., excludes only the rear 120-degree arc).
    """
    if dest_x == target_x and dest_y == target_y:
        return True
    bearing = board.hex_bearing(dest_x, dest_y, target_x, target_y) if board else _hex_bearing_math(dest_x, dest_y, target_x, target_y)
    facing_angle = facing * 60
    relative = (round(bearing) - facing_angle) % 360
    # Rear arc is the 120-degree zone directly behind: (120, 240) exclusive.
    # Forward cone = everything NOT in rear arc.
    return relative <= 120 or relative >= 240


def _approx_closest_range(dest_x: int, dest_y: int,
                          enemy_x: int, enemy_y: int,
                          enemy_run_mp: int,
                          board: Board | None = None) -> int:
    """Approximate range to the closest hex an unmoved enemy can reach.

    Fallback when enemy reachable hexes aren't available. Uses linear
    approximation: max(1, dist - run_mp). Prefer _closest_reachable_range
    with actual reachable hexes when available.
    """
    current_dist = board.hex_distance(dest_x, dest_y, enemy_x, enemy_y) if board else _hex_distance_math(dest_x, dest_y, enemy_x, enemy_y)
    return max(1, current_dist - enemy_run_mp)


def _closest_reachable_range(dest_x: int, dest_y: int,
                             reachable_hexes: set[tuple[int, int]],
                             board: Board | None = None) -> int:
    """Find actual range to closest hex in the enemy's reachable set.

    Matches Java's ConvexBoardArea.getClosestCoordsTo() but uses exact
    reachable hexes from move enumeration instead of a convex hull.
    Returns 0 if dest is in the reachable set (enemy can reach this hex).
    """
    if board is not None:
        _dist = board._dist_table
        _w = board.width
        _wh = board._wh
        idx1 = (dest_y * _w + dest_x) * _wh
        min_dist = 999
        for rx, ry in reachable_hexes:
            d = _dist[idx1 + ry * _w + rx]
            if d == 0:
                return 0
            if d < min_dist:
                min_dist = d
        return min_dist
    min_dist = 999
    for rx, ry in reachable_hexes:
        d = _hex_distance_math(dest_x, dest_y, rx, ry)
        if d == 0:
            return 0
        if d < min_dist:
            min_dist = d
    return min_dist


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
                     ) -> tuple[float, float]:
    """``(utility, expected_damage)`` of a move: Java's ``RankedPath.rank`` and
    ``RankedPath.expectedDamage`` (``BasicPathRanker.java:1086–1087``: the
    path's maximum damage estimate, own firing + physical damage, the
    ``max_damage_done`` inside the bravery term).

    Score a move using Java Princess's BasicPathRanker formula (1v1 simplified).

    utility = -fallMod + braveryMod - aggressionMod - herdingMod - facingMod

    Java uses two code paths depending on whether the enemy has moved:
    - evaluateMovedEnemy (enemy_has_moved=True): Uses actual positions, terrain
      LOS check, discount=0.42. Includes own physical (kick) damage and the
      enemy's kick against her when adjacent (``princess_physical``: Java's
      guessed kick to-hit from the path's end state, 0 at P(hit) <= 0.5).
    - evaluateUnmovedEnemy (enemy_has_moved=False): Uses closest-reachable-hex
      range, forward arc check for own damage (no terrain LOS), NO LOS check
      for enemy damage, discount=0.25. No own physical damage; the enemy's
      flank kick (``canFlankAndKick``) against its potential end positions.

    friends_coords: The herding anchor (Java ``PathRanker.rankPaths``' ally
        centre: the friendly heat map's hot spot, ``Game.princess_anchor``).
        Defaults to the unit's own position (unit_obs x/y), for callers without
        a game; None: no anchor, herding 0.
    enemy_reachable_hexes: Pre-computed set of (x, y) hexes the enemy can reach.
        Used for closest-range calculation in unmoved path. Falls back to linear
        approximation (max(1, dist - run_mp)) if not provided.
    enemy_reachable_ends: The enemy's potential end positions (x, y, facing)
        (Java ``PathEnumerator.getUnitPotentialLocations``) for the flank-kick
        term of the unmoved path; None: no flank term.
    phys: The decision's ``princess_physical.PhysicalContext`` (computed here
        when not given; ``_order_keys`` builds it once per decision).
    """
    dest_x = move["dest_x"]
    dest_y = move["dest_y"]
    facing = move["facing"]
    mp_used = move["mp_used"]
    success_prob = move.get("success_probability", 1.0)
    is_sprint = move.get("is_sprint", False)

    ex = enemy_obs.get("x", -1)
    ey = enemy_obs.get("y", -1)

    if ex < 0 or ey < 0:
        return 0.0, 0.0

    enemy_facing = enemy_obs.get("facing", 0)

    # --- fallMod ---
    if success_prob <= 0.0:
        fall_mod = _UNIT_DESTRUCTION_FACTOR
    else:
        fall_mod = (1.0 - success_prob) * _FALL_SHAME

    # --- braveryMod = successProb * maxDamageDone * bravery - expectedDamageTaken ---
    dist_to_enemy = board.hex_distance(dest_x, dest_y, ex, ey)

    if enemy_has_moved:
        # === evaluateMovedEnemy path ===
        # Uses actual positions, terrain LOS, discount=0.42
        discount = _QUICK_DAMAGE_DISCOUNT

        my_firing_damage = _max_damage_at_range(
            unit_obs, dest_x, dest_y, facing, ex, ey, board, los_table,
        ) * discount

        if phys is None:
            phys = physical_context(unit_obs, enemy_obs, board, True)
        my_physical_damage = my_kick_damage(move, unit_obs, phys, board)

        max_damage_done = my_firing_damage + my_physical_damage

        enemy_firing_damage = _max_damage_at_range(
            enemy_obs, ex, ey, enemy_facing, dest_x, dest_y, board, los_table,
        )
        expected_damage_taken = enemy_firing_damage * discount

        # The enemy's kick (calculateKickDamagePotential), when adjacent
        expected_damage_taken += their_kick_damage(move, unit_obs, phys, board)

    else:
        # === evaluateUnmovedEnemy path ===
        # Uses closest-reachable-hex range, forward arc check (not LOS),
        # no LOS check for enemy damage, discount=0.25.
        discount = _UNMOVED_DAMAGE_DISCOUNT

        if enemy_reachable_hexes is not None:
            approx_range = _closest_reachable_range(dest_x, dest_y, enemy_reachable_hexes, board)
        else:
            enemy_run_mp = enemy_obs.get("mp_run", 0)
            approx_range = _approx_closest_range(dest_x, dest_y, ex, ey, enemy_run_mp, board)

        # Own damage: forward arc check replaces terrain LOS.
        # Java's isInMyLoS requires the ENTIRE enemy movable area to be within
        # the forward 240° cone. If any reachable hex is in the rear arc,
        # isInMyLoS returns false and own damage = 0.
        my_firing_damage = 0.0
        if enemy_reachable_hexes is not None:
            in_arc = all(
                _is_in_forward_arc(dest_x, dest_y, facing, rx, ry, board)
                for rx, ry in enemy_reachable_hexes
            )
        else:
            in_arc = _is_in_forward_arc(dest_x, dest_y, facing, ex, ey, board)
        if in_arc:
            my_firing_damage = _sum_weapon_damage(
                unit_obs, approx_range,
            ) * discount

        # No own physical damage in evaluateUnmovedEnemy
        max_damage_done = my_firing_damage

        # Enemy damage: unconditional (no LOS check), uses closest-reachable range
        expected_damage_taken = _sum_weapon_damage(enemy_obs, approx_range) * discount

        # The enemy flanking and kicking her (canFlankAndKick)
        if enemy_reachable_ends:
            if phys is None:
                phys = physical_context(unit_obs, enemy_obs, board, False,
                                        enemy_reachable_ends)
            expected_damage_taken += flank_kick_damage(move, phys)

    # Sprint: cannot fire or kick — own damage output is zero
    if is_sprint:
        max_damage_done = 0.0

    bravery_mod = success_prob * max_damage_done * _BRAVERY - expected_damage_taken

    # --- aggressionMod = distToEnemy * hyperAggression ---
    # Java's distanceToClosestEnemy returns raw hex distance (walkMP modifier
    # is only used for multi-enemy "which is closest" comparison, not the value).
    if dist_to_enemy == 0:
        dist_to_enemy = 2  # Java: minimum 2 for non-infantry at same hex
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
    facing_mod = _FACING_MOD_MULTIPLIER * _facing_diff(dest_x, dest_y, facing, ex, ey, unit_obs, board)

    return (-fall_mod + bravery_mod - aggression_mod - herding_mod - facing_mod,
            max_damage_done)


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
    digest = hashlib.blake2b(repr(ident).encode(), digest_size=8).digest()
    return int.from_bytes(digest, "big")


def _order_keys(moves: list[dict], unit_obs: dict, enemy_obs: dict,
                board: Board, board_hexes: list[dict], los_table: LosTable,
                enemy_has_moved: bool, friends_coords, enemy_reachable_hexes,
                enemy_reachable_ends=None,
                ) -> list[tuple[float, int, float]]:
    """Java's deterministic path-order keys per move (``RankedPath.compareTo``,
    ``RankedPath.java:88–106``): rank, then hexes moved
    (``MovePath.getHexesMoved``: forward / backward steps, not turns or
    getting up; a jump's hexes), then expected damage — larger first."""
    keys = []
    phys = None
    if moves and enemy_obs.get("x", -1) >= 0 and enemy_obs.get("y", -1) >= 0:
        phys = physical_context(unit_obs, enemy_obs, board, enemy_has_moved,
                                enemy_reachable_ends)
    for m in moves:
        rank, dmg = score_move_parts(m, unit_obs, enemy_obs, board, board_hexes, los_table,
                                     enemy_has_moved, friends_coords, enemy_reachable_hexes,
                                     enemy_reachable_ends, phys)
        keys.append((rank, m.get("hexes_moved", 0), dmg))
    return keys


def rank_moves(moves: list[dict], unit_obs: dict, enemy_obs: dict,
               board: Board, board_hexes: list[dict],
               los_table: LosTable,
               enemy_has_moved: bool = True,
               friends_coords: tuple[int, int] | None = ...,
               enemy_reachable_hexes: set[tuple[int, int]] | None = None,
               tie_break: TieBreak | None = None,
               enemy_reachable_ends: set[tuple[int, int, int]] | None = None) -> list[int]:
    """Move indices best-first in Java's path order (``PathRanker.rankPaths``'
    reverse-ordered ``TreeSet``): rank, hexes moved, expected damage, then
    ``tie_break_key``; ``rank_moves(...)[0] == select_move(...)``."""
    keys = _order_keys(moves, unit_obs, enemy_obs, board, board_hexes, los_table,
                       enemy_has_moved, friends_coords, enemy_reachable_hexes,
                       enemy_reachable_ends)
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
                enemy_reachable_ends: set[tuple[int, int, int]] | None = None) -> int:
    """Princess's move: the first path of Java's order (``PathRanker.getBestPath``
    = ``TreeSet.first()`` under ``Collections.reverseOrder()``, PathRanker.java:124,
    286): the highest rank, then the most hexes moved, then the most expected
    damage, then ``tie_break_key`` (first in enumeration order without
    ``tie_break``).

    enemy_reachable_hexes: Pre-computed set of (x, y) hexes the enemy can
        reach this turn. Used for accurate closest-range calculation when
        the enemy hasn't moved. Compute from enumerate_moves() on the enemy
        unit. Falls back to linear approximation if not provided.
    enemy_reachable_ends: (x, y, facing) of the enemy's legal moves, for the
        flank-kick term when the enemy hasn't moved (``score_move_parts``).
    """
    if not moves:
        return 0
    keys = _order_keys(moves, unit_obs, enemy_obs, board, board_hexes, los_table,
                       enemy_has_moved, friends_coords, enemy_reachable_hexes,
                       enemy_reachable_ends)
    best = max(keys)
    tied = [i for i, k in enumerate(keys) if k == best]
    if len(tied) == 1 or tie_break is None:
        return tied[0]
    # max() keeps the first of equal hashes (moves equal in every identity field)
    return max(tied, key=lambda i: tie_break_key(moves[i], tie_break))
