"""Line-of-sight computation for hex grids.

Precomputes a LOS table for all hex pairs on the board.
Matches Java MegaMek's LosEffects algorithm: uses geometric hex-line
tracing (ported from IdealHex/Coords.intervening), accumulates woods
points along intervening hexes (with elevation gating), and blocks LOS
when total woods points >= 3.
"""

from __future__ import annotations

import math

from megamek_gym.sim.board import Board, Terrain, _EVEN_COL_DIRS, _ODD_COL_DIRS
from megamek_gym.sim.elevation import hex_elevation


# -- Geometric hex primitives (ported from IdealHex.java / Coords.java) ------

_TAN30 = math.tan(math.pi / 6.0)  # ~0.577350269
_HEX_SIDE = math.pi / 3.0  # 60 degrees in radians

# Vertex offsets relative to hex origin (ox, oy).
# From IdealHex constructor: x[0..5], y[0..5]
_VERTEX_DX = (
    _TAN30,        # v0
    _TAN30 * 3,    # v1
    _TAN30 * 4,    # v2
    _TAN30 * 3,    # v3
    _TAN30,        # v4
    0.0,           # v5
)
_VERTEX_DY = (
    0.0,   # v0
    0.0,   # v1
    1.0,   # v2
    2.0,   # v3
    2.0,   # v4
    1.0,   # v5
)

# Cross-product epsilon matching Java's IdealHex.turns()
_EPS = 0.000001


def _ideal_hex_center(x: int, y: int) -> tuple[float, float]:
    """Continuous-space center of hex (x, y). Matches IdealHex constructor."""
    ox = x * _TAN30 * 3
    oy = y * 2 + (1 if x & 1 else 0)
    return ox + _TAN30 * 2, oy + 1.0


def _is_intersected_by(hx: int, hy: int,
                        x0: float, y0: float,
                        x1: float, y1: float) -> bool:
    """Check if the line from (x0,y0) to (x1,y1) intersects hex (hx,hy).

    Port of IdealHex.isIntersectedBy(). Tests all 6 vertices against the
    line using cross-product sign. If any vertex is STRAIGHT (on the line)
    or has a different sign than the first, the hex is intersected.
    """
    ox = hx * _TAN30 * 3
    oy = hy * 2 + (1 if hx & 1 else 0)

    # Inline cross-product for first vertex
    vx = ox + _VERTEX_DX[0]
    vy = oy + _VERTEX_DY[0]
    cross = (x1 - x0) * (vy - y0) - (vx - x0) * (y1 - y0)
    if cross > _EPS:
        side1 = 1
    elif cross < -_EPS:
        side1 = -1
    else:
        return True  # STRAIGHT

    for i in range(1, 6):
        vx = ox + _VERTEX_DX[i]
        vy = oy + _VERTEX_DY[i]
        cross = (x1 - x0) * (vy - y0) - (vx - x0) * (y1 - y0)
        if cross > _EPS:
            side = 1
        elif cross < -_EPS:
            side = -1
        else:
            return True  # STRAIGHT
        if side != side1:
            return True

    return False


def _radian(x1: int, y1: int, x2: int, y2: int) -> float:
    """Angle in radians from hex (x1,y1) to hex (x2,y2).

    Port of Coords.radian(). Uses IdealHex centers.
    """
    src_cx, src_cy = _ideal_hex_center(x1, y1)
    dst_cx, dst_cy = _ideal_hex_center(x2, y2)

    if src_cy == dst_cy:
        return math.pi / 2.0 if src_cx < dst_cx else math.pi * 1.5

    r = math.atan((dst_cx - src_cx) / (src_cy - dst_cy))
    if src_cy < dst_cy:
        r = (r + math.pi) % (math.pi * 2)
    if r < 0:
        r += math.pi * 2
    return r


def _degree(x1: int, y1: int, x2: int, y2: int) -> int:
    """Integer degree angle from hex (x1,y1) to hex (x2,y2).

    Port of Coords.degree().
    """
    return int(round((180.0 / math.pi) * _radian(x1, y1, x2, y2)))


def _direction(x1: int, y1: int, x2: int, y2: int) -> int:
    """Primary direction (0-5) from hex (x1,y1) to hex (x2,y2).

    Port of Coords.direction().
    """
    return int(round(_radian(x1, y1, x2, y2) / _HEX_SIDE)) % 6


# -- Geometric hex-line tracing (port of Coords.intervening/nextHex) ---------

def _intervening(x1: int, y1: int, x2: int, y2: int,
                 nb_table: list) -> list[tuple[int, int]]:
    """Trace the hex line from (x1,y1) to (x2,y2) using geometric intersection.

    Port of Coords.intervening(src, dest, false). Returns ordered list of
    hex coordinates including endpoints. When the line clips a hex boundary,
    the side neighbors are checked before center (matching Java's priority).
    """
    if x1 == x2 and y1 == y2:
        return [(x1, y1)]

    src_cx, src_cy = _ideal_hex_center(x1, y1)
    dst_cx, dst_cy = _ideal_hex_center(x2, y2)

    center_dir = _direction(x1, y1, x2, y2)
    # Java checks sides first: (center+1)%6 and (center+5)%6, then center
    dirs = [
        (center_dir + 1) % 6,  # right side
        (center_dir + 5) % 6,  # left side
        center_dir,             # center last
    ]

    result = [(x1, y1)]
    cx, cy = x1, y1
    max_iter = abs(x2 - x1) + abs(y2 - y1) + max(abs(x2 - x1), abs(y2 - y1)) + 2
    for _ in range(max_iter):
        if cx == x2 and cy == y2:
            break
        found = False
        for d in dirs:
            nx, ny = nb_table[cx][cy][d]
            if nx < 0:
                continue
            if _is_intersected_by(nx, ny, src_cx, src_cy, dst_cx, dst_cy):
                result.append((nx, ny))
                cx, cy = nx, ny
                found = True
                break
        if not found:
            # Fallback: move in center direction
            nx, ny = nb_table[cx][cy][center_dir]
            if nx >= 0:
                result.append((nx, ny))
                cx, cy = nx, ny
            else:
                break

    return result


# Public alias for use by movement.py (jump intermediate hex checking).
intervening_hexes = _intervening


def _translated(x: int, y: int, d: int) -> tuple[int, int]:
    """The hex next to (x, y) in direction d, on the board or not
    (Java ``Coords.translated``)."""
    dx, dy = (_ODD_COL_DIRS if x & 1 else _EVEN_COL_DIRS)[d]
    return x + dx, y + dy


def _intervening_split(x1: int, y1: int, x2: int, y2: int,
                       nb_table: list | None = None) -> list[tuple[int, int]]:
    """Trace hex line in split mode for divided lines.

    Port of Coords.intervening(src, dest, true). Identical walk to
    _intervening() but with a tiny radian nudge on centerDirection for
    reliable left-before-right ordering. The triplet pattern [side1, side2,
    center, side1, side2, center, ...] emerges naturally from the geometry:
    when the line passes between two hexes, both are intersected and get
    visited consecutively before the algorithm advances to the center hex.

    Like Java's, the list keeps hexes that are **not on the board** (a line
    along the board edge has one side of every pair off it), so the triplet
    stride holds everywhere; consumers score an off-board hex as empty
    (Java ``LosEffects.losForCoords``: "ignore hexes not on board"). Until
    2026-11-25 the walk used the board's neighbour table and dropped them,
    which shifted the stride on edge lines. ``nb_table`` is unused.
    """
    if x1 == x2 and y1 == y2:
        return [(x1, y1)]

    src_cx, src_cy = _ideal_hex_center(x1, y1)
    dst_cx, dst_cy = _ideal_hex_center(x2, y2)

    # Java's split-mode hack: slight radian nudge for left-before-right ordering
    rad = _radian(x1, y1, x2, y2)
    center_dir = int(round(rad + 0.0001 / _HEX_SIDE)) % 6

    dirs = (
        (center_dir + 1) % 6,  # side 1
        (center_dir + 5) % 6,  # side 2
        center_dir,             # center last
    )

    result = [(x1, y1)]
    cx, cy = x1, y1
    max_iter = abs(x2 - x1) + abs(y2 - y1) + max(abs(x2 - x1), abs(y2 - y1)) + 5
    for _ in range(max_iter):
        if cx == x2 and cy == y2:
            break
        for d in dirs:
            nx, ny = _translated(cx, cy, d)
            if _is_intersected_by(nx, ny, src_cx, src_cy, dst_cx, dst_cy):
                break
        else:
            raise RuntimeError("Couldn't find the next hex!")  # as Java's nextHex
        result.append((nx, ny))
        cx, cy = nx, ny

    return result


# -- LOS computation matching Java's LosEffects ------------------------------

def _hex_los_elev(board: Board, hx: int, hy: int, underwater: bool) -> int:
    """The height an intervening hex is drawn at (Java ``losForCoords``,
    ``LosEffects.java:1271``): its surface, or its floor (surface minus water
    depth) in underwater combat."""
    if underwater:
        return board.elevation(hx, hy) - board.water_depth(hx, hy)
    return board.elevation(hx, hy)


def _los_hex_score(board: Board, hx: int, hy: int,
                   src_abs_height: float, tgt_abs_height: float,
                   max_unit_height: float,
                   x1: int, y1: int, x2: int, y2: int,
                   underwater: bool = False) -> tuple[bool, int, int]:
    """Evaluate a single intervening hex for LOS effects.

    Uses actual hex distance for adjacency (matching Java's
    LosEffects.losForCoords which checks attackPos.distance(coords) == 1).
    Returns (hard_blocked, light_woods_count, heavy_woods_count).

    ``underwater``: underwater combat (either unit submerged, Java
    ``ai.underWaterCombat``): hexes are drawn at their floor, a hex without
    water higher than either unit blocks wherever it is on the line, and woods
    do not count (``LosEffects.java:1271, 1360-1366, 1368-1369``).
    """
    if not board.in_bounds(hx, hy):
        return False, 0, 0

    hex_elev = _hex_los_elev(board, hx, hy, underwater)
    attacker_adjacent = board.hex_distance(x1, y1, hx, hy) == 1
    target_adjacent = board.hex_distance(x2, y2, hx, hy) == 1

    # Bare elevation blocking
    if (hex_elev > max_unit_height or
            (attacker_adjacent and hex_elev > src_abs_height) or
            (target_adjacent and hex_elev > tgt_abs_height)):
        return True, 0, 0

    # Building elevation blocking (building top = hex_elev + bldg_elev)
    if board.has_building(hx, hy):
        bldg_top = hex_elev + board.building_elev(hx, hy)
        if (bldg_top > max_unit_height or
                (attacker_adjacent and bldg_top > src_abs_height) or
                (target_adjacent and bldg_top > tgt_abs_height)):
            return True, 0, 0

    if underwater:
        top = hex_elev + (board.building_elev(hx, hy) if board.has_building(hx, hy) else 0)
        if (board.water_depth(hx, hy) <= 0
                and (top > src_abs_height or top > tgt_abs_height)):
            return True, 0, 0
        return False, 0, 0

    terrain = board.terrain(hx, hy)
    light = 0
    heavy = 0
    if terrain in (Terrain.LIGHT_WOODS, Terrain.HEAVY_WOODS):
        terrain_el = hex_elev + 2
        affects = (terrain_el > max_unit_height or
                   (attacker_adjacent and terrain_el > src_abs_height) or
                   (target_adjacent and terrain_el > tgt_abs_height))
        if affects:
            if terrain == Terrain.LIGHT_WOODS:
                light = 1
            else:
                heavy = 1

    return False, light, heavy


def _los_woods_score(board: Board, line: list[tuple[int, int]],
                     src_abs_height: float, tgt_abs_height: float,
                     x1: int, y1: int, x2: int, y2: int,
                     underwater: bool = False) -> int | None:
    """Compute accumulated woods score along a straight hex line.

    Returns None if hard-blocked by elevation. Otherwise returns the total
    woods score (lightWoods + heavyWoods * 2).
    """
    max_unit_height = max(src_abs_height, tgt_abs_height)
    total_distance = len(line) - 1
    if total_distance <= 0:
        return 0

    light_woods = 0
    heavy_woods = 0

    for step_idx, (hx, hy) in enumerate(line):
        # Skip endpoints
        if step_idx == 0 or step_idx == total_distance:
            continue

        blocked, lw, hw = _los_hex_score(
            board, hx, hy, src_abs_height, tgt_abs_height,
            max_unit_height, x1, y1, x2, y2, underwater)
        if blocked:
            return None
        light_woods += lw
        heavy_woods += hw

    return light_woods + heavy_woods * 2


def _los_divided(board: Board, triplets: list[tuple[int, int]],
                 src_abs_height: float, tgt_abs_height: float,
                 x1: int, y1: int, x2: int, y2: int,
                 underwater: bool = False) -> bool:
    """Evaluate divided-line LOS using Java's triplet structure.

    Port of LosEffects.losDivided(). The triplet list from
    _intervening_split has structure:
    - Index 0: source
    - Then groups of 3: [left_split, right_split, non_split]

    For non-split hexes, both paths accumulate equally.
    For split pairs, left path sees left hex, right path sees right hex.
    Final: take worse (higher) accumulated score. If both paths hard-blocked,
    no LOS. If one path hard-blocked, use the other.
    """
    max_unit_height = max(src_abs_height, tgt_abs_height)
    n = len(triplets)

    # Count "real" hexes to determine adjacency
    # The total path length (for adjacency checks) is based on non-duplicate
    # hex count along either path. We approximate using the triplet count:
    # Each group of 3 after src represents one step. Total steps = (n-1)//3
    total_steps = (n - 1) // 3 if n > 1 else 0
    if total_steps <= 0:
        return True

    left_light = 0
    left_heavy = 0
    left_blocked = False
    right_light = 0
    right_heavy = 0
    right_blocked = False

    # Process non-split hexes first (indices 3, 6, 9, ...)
    # Java: for (int i = 3; i < in.size() - 2; i += 3)
    # These affect both paths equally
    for group_idx in range(total_steps):
        non_split_idx = 3 + group_idx * 3
        if non_split_idx >= n - 2:  # Java: i < in.size() - 2
            break
        hx, hy = triplets[non_split_idx]
        if (hx, hy) == (x1, y1) or (hx, hy) == (x2, y2):
            continue

        blocked, lw, hw = _los_hex_score(
            board, hx, hy, src_abs_height, tgt_abs_height,
            max_unit_height, x1, y1, x2, y2, underwater)
        if blocked:
            left_blocked = True
            right_blocked = True
        else:
            left_light += lw
            left_heavy += hw
            right_light += lw
            right_heavy += hw

    # If already fully blocked by non-split hexes, no LOS
    if left_blocked and right_blocked:
        return False

    # Process split pairs (indices 1-2, 4-5, 7-8, ...)
    # Java: for (int i = 1; i < in.size() - 2; i += 3)
    for group_idx in range(total_steps):
        left_idx = 1 + group_idx * 3
        right_idx = 2 + group_idx * 3
        if left_idx >= n - 2:  # Java: i < in.size() - 2
            break

        lhx, lhy = triplets[left_idx]
        rhx, rhy = triplets[right_idx]

        # Left path
        if not left_blocked:
            if (lhx, lhy) != (x1, y1) and (lhx, lhy) != (x2, y2):
                bl, lw, hw = _los_hex_score(
                    board, lhx, lhy, src_abs_height, tgt_abs_height,
                    max_unit_height, x1, y1, x2, y2, underwater)
                if bl:
                    left_blocked = True
                else:
                    left_light += lw
                    left_heavy += hw

        # Right path
        if not right_blocked:
            if (rhx, rhy) != (x1, y1) and (rhx, rhy) != (x2, y2):
                bl, lw, hw = _los_hex_score(
                    board, rhx, rhy, src_abs_height, tgt_abs_height,
                    max_unit_height, x1, y1, x2, y2, underwater)
                if bl:
                    right_blocked = True
                else:
                    right_light += lw
                    right_heavy += hw

    # Java combines: los (non-split) + worse-of(totalLeft, totalRight)
    # The worse side is determined by losModifiers().getValue():
    # - IMPOSSIBLE if blocked or woods score > 2
    # - Otherwise the sum of modifiers (lightWoods + heavyWoods * 2)
    # Then the combined score is checked against the threshold.

    # Compute split-only scores (before combining with non-split)
    left_split_score = left_light + left_heavy * 2 if not left_blocked else None
    right_split_score = right_light + right_heavy * 2 if not right_blocked else None

    # Determine which side is worse (Java: lVal > rVal picks left)
    # None (blocked) is always worse than any numeric score
    if left_split_score is None and right_split_score is None:
        # Both split paths blocked → use either (both blocked)
        worse_light, worse_heavy, worse_blocked = left_light, left_heavy, True
    elif left_split_score is None:
        worse_light, worse_heavy, worse_blocked = left_light, left_heavy, True
    elif right_split_score is None:
        worse_light, worse_heavy, worse_blocked = right_light, right_heavy, True
    elif left_split_score > right_split_score:
        worse_light, worse_heavy, worse_blocked = left_light, left_heavy, False
    else:
        worse_light, worse_heavy, worse_blocked = right_light, right_heavy, False

    # Combine non-split + worse split
    if left_blocked and right_blocked and worse_blocked:
        return False

    # If the non-split portion blocked both paths, no LOS
    total_blocked = (left_blocked and right_blocked)
    if total_blocked:
        return False

    # Combined score = non-split woods + worse-side split woods
    # (non-split already accumulated into both left/right above)
    # Actually, we need the non-split contribution separately.
    # Let's extract: left = non_split + left_split, right = non_split + right_split
    # But we already accumulated non-split into both left and right.
    # So left_light/left_heavy already include non-split.
    # The "worse side" was chosen based on split-only scores though.
    # We need to add the worse split to the non-split base.

    # Recompute: non-split is shared, we need it separately
    # Actually the current code accumulates non-split into BOTH left/right.
    # So the total for each path = non_split + split.
    # Java: los (non-split) + worse(totalLeft, totalRight)
    # = non_split + worse(left_split, right_split)
    # = worse(non_split + left_split, non_split + right_split)
    # Which is the same as max(left_total, right_total).

    left_total = (left_light + left_heavy * 2) if not left_blocked else None
    right_total = (right_light + right_heavy * 2) if not right_blocked else None

    # Defender's choice: pick the worse (higher) side. A blocked path
    # (IMPOSSIBLE in Java) is always worse than any numeric score,
    # so if either path is blocked the defender picks it → no LOS.
    if left_total is None or right_total is None:
        return False
    return max(left_total, right_total) < 3


def compute_los(board: Board, x1: int, y1: int, x2: int, y2: int,
                src_abs: int | None = None, tgt_abs: int | None = None,
                underwater: bool = False) -> bool:
    """Check if there is line of sight between two hexes.

    Matches Java MegaMek's LosEffects algorithm using geometric hex-line
    tracing (ported from IdealHex/Coords.intervening):
    1. Compute degree angle between hex centers
    2. If degree % 60 == 30: divided line — trace with split mode, evaluate
       per-segment taking worse of left/right path
    3. Otherwise: straight line — trace and accumulate woods score
    4. Block if woods score >= 3 or elevation hard-blocks

    Without ``src_abs`` / ``tgt_abs``: standing mechs on the hex surface
    (height = elevation + 1), the precomputed table. The firing path passes
    the units' own heights (``los_height``) and the underwater-combat flag
    (``los_effects``).
    """
    if x1 == x2 and y1 == y2:
        return True

    src_abs_height = board.elevation(x1, y1) + 1.0 if src_abs is None else src_abs
    tgt_abs_height = board.elevation(x2, y2) + 1.0 if tgt_abs is None else tgt_abs

    nb_table = board.neighbor_table
    deg = _degree(x1, y1, x2, y2)
    if deg % 60 == 30:
        triplets = _intervening_split(x1, y1, x2, y2, nb_table)
        return _los_divided(board, triplets, src_abs_height, tgt_abs_height,
                            x1, y1, x2, y2, underwater)
    else:
        line = _intervening(x1, y1, x2, y2, nb_table)
        score = _los_woods_score(board, line, src_abs_height, tgt_abs_height,
                                  x1, y1, x2, y2, underwater)
        if score is None:
            return False
        return score < 3


def _terrain_modifier_for_line(board: Board, line: list[tuple[int, int]],
                                src_abs_height: float, tgt_abs_height: float,
                                x1: int, y1: int, x2: int, y2: int) -> int:
    """Compute terrain to-hit modifier along a straight hex line."""
    max_unit_height = max(src_abs_height, tgt_abs_height)
    total_distance = len(line) - 1
    modifier = 0

    for step_idx, (hx, hy) in enumerate(line):
        if step_idx == 0:
            continue
        if not board.in_bounds(hx, hy):
            continue

        hex_elev = board.elevation(hx, hy)
        terrain = board.terrain(hx, hy)

        if terrain in (Terrain.LIGHT_WOODS, Terrain.HEAVY_WOODS):
            terrain_el = hex_elev + 2
            is_adjacent_to_src = board.hex_distance(x1, y1, hx, hy) == 1
            is_adjacent_to_tgt = board.hex_distance(x2, y2, hx, hy) == 1
            is_target = (step_idx == total_distance)
            affects = (terrain_el > max_unit_height or
                       is_target or
                       (is_adjacent_to_src and terrain_el > src_abs_height) or
                       (is_adjacent_to_tgt and terrain_el > tgt_abs_height))
            if affects:
                modifier += 1 if terrain == Terrain.LIGHT_WOODS else 2

    return modifier


def _terrain_modifier_divided(board: Board, triplets: list[tuple[int, int]],
                               src_abs_height: float, tgt_abs_height: float,
                               x1: int, y1: int, x2: int, y2: int) -> int:
    """Compute terrain modifier for divided lines — take worse of two paths."""
    max_unit_height = max(src_abs_height, tgt_abs_height)
    n = len(triplets)
    total_steps = (n - 1) // 3 if n > 1 else 0
    if total_steps <= 0:
        return 0

    left_mod = 0
    right_mod = 0

    # Non-split hexes (shared by both paths)
    for group_idx in range(total_steps):
        non_split_idx = 3 + group_idx * 3
        if non_split_idx >= n:
            break
        hx, hy = triplets[non_split_idx]
        if (hx, hy) == (x1, y1):
            continue
        if not board.in_bounds(hx, hy):
            continue
        hex_elev = board.elevation(hx, hy)
        terrain = board.terrain(hx, hy)
        if terrain in (Terrain.LIGHT_WOODS, Terrain.HEAVY_WOODS):
            terrain_el = hex_elev + 2
            is_target = ((hx, hy) == (x2, y2))
            # Adjacency is hex distance 1 (Java LosEffects.losForCoords:
            # attackPos.distance(coords) == 1). The hex after the first split
            # pair is two hexes from the attacker: counting it as adjacent
            # (as this did until 2026-11-25, by its position in the list) added
            # +1 for woods no taller than the higher of the two units on a
            # line to a higher target.
            is_adj_src = board.hex_distance(x1, y1, hx, hy) == 1
            is_adj_tgt = board.hex_distance(x2, y2, hx, hy) == 1
            affects = (terrain_el > max_unit_height or
                       is_target or
                       (is_adj_src and terrain_el > src_abs_height) or
                       (is_adj_tgt and terrain_el > tgt_abs_height))
            if affects:
                val = 1 if terrain == Terrain.LIGHT_WOODS else 2
                left_mod += val
                right_mod += val

    # Split pairs
    for group_idx in range(total_steps):
        left_idx = 1 + group_idx * 3
        right_idx = 2 + group_idx * 3
        if right_idx >= n:
            break

        for side_idx, side_mod_ref in [(left_idx, 'left'), (right_idx, 'right')]:
            hx, hy = triplets[side_idx]
            if (hx, hy) == (x1, y1):
                continue
            if not board.in_bounds(hx, hy):
                continue
            is_adj_src = board.hex_distance(x1, y1, hx, hy) == 1
            is_adj_tgt = board.hex_distance(x2, y2, hx, hy) == 1
            hex_elev = board.elevation(hx, hy)
            terrain = board.terrain(hx, hy)
            if terrain in (Terrain.LIGHT_WOODS, Terrain.HEAVY_WOODS):
                terrain_el = hex_elev + 2
                is_target = ((hx, hy) == (x2, y2))
                affects = (terrain_el > max_unit_height or
                           is_target or
                           (is_adj_src and terrain_el > src_abs_height) or
                           (is_adj_tgt and terrain_el > tgt_abs_height))
                if affects:
                    val = 1 if terrain == Terrain.LIGHT_WOODS else 2
                    if side_mod_ref == 'left':
                        left_mod += val
                    else:
                        right_mod += val

    # Defender's choice: take worse (higher) modifier
    return max(left_mod, right_mod)


def compute_terrain_modifier(board: Board, x1: int, y1: int,
                              x2: int, y2: int,
                              src_abs: int | None = None,
                              tgt_abs: int | None = None,
                              underwater: bool = False) -> int:
    """Compute terrain to-hit modifier for firing from (x1,y1) to (x2,y2).

    Counts intervening and target hex woods along the LOS path.
    Each light woods = +1, heavy woods = +2.
    Skips the attacker hex. Includes the target hex.
    For divided lines, takes the worse (higher) modifier of both paths.
    Heights as in ``compute_los``; in underwater combat woods do not count
    (``LosEffects.java:1368-1369``).
    """
    if x1 == x2 and y1 == y2:
        return 0
    if underwater:
        return 0

    src_abs_height = board.elevation(x1, y1) + 1.0 if src_abs is None else src_abs
    tgt_abs_height = board.elevation(x2, y2) + 1.0 if tgt_abs is None else tgt_abs

    nb_table = board.neighbor_table
    deg = _degree(x1, y1, x2, y2)
    if deg % 60 == 30:
        triplets = _intervening_split(x1, y1, x2, y2, nb_table)
        return _terrain_modifier_divided(board, triplets, src_abs_height,
                                          tgt_abs_height, x1, y1, x2, y2)
    else:
        line = _intervening(x1, y1, x2, y2, nb_table)
        return _terrain_modifier_for_line(board, line, src_abs_height,
                                           tgt_abs_height, x1, y1, x2, y2)


_IMPOSSIBLE = 1 << 30


# Elevation of a mek a move puts in hex (x, y), relative to the hex surface:
# ``elevation.hex_elevation`` (for a unit: ``elevation.unit_elevation``).
_mek_elevation = hex_elevation


def divided_left_better(board: Board, ax: int, ay: int, tx: int, ty: int,
                        tgt_elev: int | None = None) -> int:
    """Which side of a divided line is worse for the attacker at (ax, ay)
    shooting at (tx, ty): 1 left, 0 right, 2 neither.

    Port of ``LosEffects.dividedLeftBetter`` as ``Entity.sideTable`` calls it
    when the attack comes in exactly along the boundary between two hit
    tables: the defender picks the side the line is drawn on, and that side
    decides the table. The heights are the ones that call builds its attack
    info with (attacker: hex floor + 1; target: hex floor + its elevation above
    the hex surface: 0 on the ground, minus the depth in water, the roof or
    the bridge deck -- ``Entity.sideTable``: ``srcHex.floor()`` with height 1,
    ``curHex.floor()`` with ``getElevation()``; so a mek standing in depth-1
    water counts two below the surface), and neither end is a mek to it, so no
    cover enters: a side's value is its woods modifier, or impossible when a
    hex blocks the line or the woods add up to more than 2. Hexes of the line
    that are off the board count as empty. *tgt_elev*: the target unit's
    elevation (``elevation.unit_elevation``); None reads its hex's.
    """
    if tgt_elev is None:        # no unit given: where a move puts one
        tgt_elev = hex_elevation(board, tx, ty)
    src_abs = board.elevation(ax, ay) - board.water_depth(ax, ay) + 1
    tgt_abs = board.elevation(tx, ty) - board.water_depth(tx, ty) + tgt_elev
    max_h = max(src_abs, tgt_abs)
    triplets = _intervening_split(ax, ay, tx, ty, board.neighbor_table)

    def value(blocked: bool, light: int, heavy: int) -> int:
        if blocked or light + 2 * heavy > 2:
            return _IMPOSSIBLE
        return light + 2 * heavy

    def score(hx: int, hy: int) -> tuple[bool, int, int]:
        if (hx, hy) in ((ax, ay), (tx, ty)):
            return False, 0, 0
        return _los_hex_score(board, hx, hy, src_abs, tgt_abs, max_h, ax, ay, tx, ty)

    left_total = [False, 0, 0]
    right_total = [False, 0, 0]
    for i in range(1, len(triplets) - 2, 3):
        left, right = score(*triplets[i]), score(*triplets[i + 1])
        total, side = ((left_total, left) if value(*left) > value(*right)
                       else (right_total, right))
        total[0] = total[0] or side[0]
        total[1] += side[1]
        total[2] += side[2]
    lval, rval = value(*left_total), value(*right_total)
    if lval > rval:
        return 1
    if lval < rval:
        return 0
    return 2


def _has_partial_cover_straight(board: Board, line: list[tuple[int, int]],
                                 x1: int, y1: int,
                                 x2: int, y2: int,
                                 src_abs: int, tgt_abs: int,
                                 underwater: bool = False) -> bool:
    """Check for partial cover along a straight LOS line.

    Returns True if an intervening hex adjacent to the target has elevation
    equal to the target's absolute height (Java ``LosEffects.java:1486-1497``:
    ``totalEl == targetAbsHeight && attackAbsHeight <= targetAbsHeight``).
    """
    if src_abs > tgt_abs:
        return False

    total_distance = len(line) - 1
    for step_idx, (hx, hy) in enumerate(line):
        if step_idx == 0 or step_idx == total_distance:
            continue
        if not board.in_bounds(hx, hy):
            continue
        if board.hex_distance(x2, y2, hx, hy) != 1:
            continue
        eff_elev = _hex_los_elev(board, hx, hy, underwater)
        if board.has_building(hx, hy):
            eff_elev += board.building_elev(hx, hy)
        if eff_elev == tgt_abs:
            return True
    return False


def _has_partial_cover_divided(board: Board, triplets: list[tuple[int, int]],
                                x1: int, y1: int,
                                x2: int, y2: int,
                                src_abs: int, tgt_abs: int,
                                underwater: bool = False) -> bool:
    """Check for partial cover along a divided LOS line.

    Defender's choice: cover applies if EITHER path has a qualifying hex.
    """
    if src_abs > tgt_abs:
        return False

    n = len(triplets)
    total_steps = (n - 1) // 3 if n > 1 else 0
    if total_steps <= 0:
        return False

    cover_threshold = tgt_abs

    # Non-split hexes (shared by both paths)
    for group_idx in range(total_steps):
        non_split_idx = 3 + group_idx * 3
        if non_split_idx >= n:
            break
        hx, hy = triplets[non_split_idx]
        if (hx, hy) == (x1, y1) or (hx, hy) == (x2, y2):
            continue
        if not board.in_bounds(hx, hy):
            continue
        eff_elev = _hex_los_elev(board, hx, hy, underwater)
        if board.has_building(hx, hy):
            eff_elev += board.building_elev(hx, hy)
        if board.hex_distance(x2, y2, hx, hy) == 1 and eff_elev == cover_threshold:
            return True

    # Split pairs
    for group_idx in range(total_steps):
        left_idx = 1 + group_idx * 3
        right_idx = 2 + group_idx * 3
        if right_idx >= n:
            break
        for idx in (left_idx, right_idx):
            hx, hy = triplets[idx]
            if (hx, hy) == (x1, y1) or (hx, hy) == (x2, y2):
                continue
            if not board.in_bounds(hx, hy):
                continue
            eff_elev = _hex_los_elev(board, hx, hy, underwater)
            if board.has_building(hx, hy):
                eff_elev += board.building_elev(hx, hy)
            if board.hex_distance(x2, y2, hx, hy) == 1 and eff_elev == cover_threshold:
                return True

    return False


def compute_partial_cover(board: Board, x1: int, y1: int,
                           x2: int, y2: int,
                           src_abs: int | None = None,
                           tgt_abs: int | None = None,
                           underwater: bool = False) -> bool:
    """Check if target at (x2,y2) has partial cover from attacker at (x1,y1).

    Matches Java's LosEffects partial cover: an intervening hex adjacent to
    the target whose top equals the target's absolute height, when the
    attacker is no higher than the target. Heights as in ``compute_los``.
    Does not account for a prone target (``targetHeight > 0``: ``los_effects``
    and the callers of the table check it).
    """
    if x1 == x2 and y1 == y2:
        return False
    if src_abs is None:
        src_abs = board.elevation(x1, y1) + 1
    if tgt_abs is None:
        tgt_abs = board.elevation(x2, y2) + 1

    nb_table = board.neighbor_table
    deg = _degree(x1, y1, x2, y2)
    if deg % 60 == 30:
        triplets = _intervening_split(x1, y1, x2, y2, nb_table)
        return _has_partial_cover_divided(board, triplets, x1, y1, x2, y2,
                                          src_abs, tgt_abs, underwater)
    else:
        line = _intervening(x1, y1, x2, y2, nb_table)
        return _has_partial_cover_straight(board, line, x1, y1, x2, y2,
                                           src_abs, tgt_abs, underwater)


# -- Unit heights and water (Java LosEffects.calculateLOS) -------------------

LAND, IN_WATER, UNDERWATER = 0, 1, 2


def los_height(board: Board, x: int, y: int, prone: bool) -> int:
    """Absolute height of a mek's top in hex (x, y), as Java's line of sight
    draws it (``LosEffects.calculateLOS``, ``LosEffects.java:568, 640-652``:
    hex level + elevation + height, ``Mek.height()`` 1 standing, 0 prone,
    ``Mek.java:1373``). Elevation: the bridge deck on a bridge hex (a mek never
    stands beneath one in the sim: ``Board.on_bridge_deck``), minus the depth
    in water, 0 elsewhere.

    Not ported: a mek on a building hex (Java: on the roof, its own height
    there) is drawn as the precomputed table always drew it, standing on the
    hex surface (level + 1) whether it stands or lies prone -- master's
    behaviour, unchanged here (roofs are out of scope of the water / prone
    port; ``tests/test_water_cover.py::TestRoofUnchanged``).

    The hex form, for a position no unit is in; fire between units reads
    ``elevation.legacy_los_height(unit, board)``, the same convention on the
    unit's own elevation.
    """
    if board.on_bridge_deck(x, y):
        elev = board.bridge_elev(x, y)
    elif board.has_building(x, y):
        return board.elevation(x, y) + 1
    else:
        elev = -board.water_depth(x, y)
    return board.elevation(x, y) + elev + (0 if prone else 1)


def water_status(board: Board, x: int, y: int, abs_height: int) -> int:
    """``LAND``, ``IN_WATER`` (top at the surface) or ``UNDERWATER`` (top
    below it) for a unit whose top is at ``abs_height`` in hex (x, y)
    (``LosEffects.java:667-683``)."""
    if board.water_depth(x, y) <= 0:
        return LAND
    level = board.elevation(x, y)
    if abs_height < level:
        return UNDERWATER
    return IN_WATER if abs_height == level else LAND


def _water_rules(board: Board, x1: int, y1: int, src_abs: int,
                 x2: int, y2: int, tgt_abs: int) -> bool | None:
    """The water rules of ``los_effects``: None when a submerged unit faces
    one on land (no line, ``LosEffects.java:787-793``), else whether the line
    is drawn as underwater combat (either unit submerged)."""
    s_att = water_status(board, x1, y1, src_abs)
    s_tgt = water_status(board, x2, y2, tgt_abs)
    if ((s_att == LAND and s_tgt == UNDERWATER)
            or (s_att == UNDERWATER and s_tgt == LAND)):
        return None
    return s_att == UNDERWATER or s_tgt == UNDERWATER


def los_only(board: Board, x1: int, y1: int, src_abs: int,
             x2: int, y2: int, tgt_abs: int) -> bool:
    """``los_effects(...)[0]`` without the terrain modifier and partial cover:
    the same water rules and the same ``compute_los`` call."""
    underwater = _water_rules(board, x1, y1, src_abs, x2, y2, tgt_abs)
    if underwater is None:
        return False
    return compute_los(board, x1, y1, x2, y2, src_abs, tgt_abs, underwater)


def los_effects(board: Board, x1: int, y1: int, src_abs: int,
                x2: int, y2: int, tgt_abs: int,
                target_standing: bool = True) -> tuple[bool, int, bool]:
    """(line of sight, intervening-terrain modifier, target partial cover)
    from a mek whose top is at ``src_abs`` in (x1, y1) to one at ``tgt_abs``
    in (x2, y2) -- Java ``LosEffects.calculateLos``:

    * a submerged unit has no line to or from one on land
      (``LosEffects.java:787-793``);
    * either submerged: underwater combat, the line drawn on hex floors
      (``_los_hex_score``);
    * cover only for a standing target (``targetHeight > 0``,
      ``LosEffects.java:1491``).
    """
    underwater = _water_rules(board, x1, y1, src_abs, x2, y2, tgt_abs)
    if underwater is None:
        return False, 0, False
    los = compute_los(board, x1, y1, x2, y2, src_abs, tgt_abs, underwater)
    mod = compute_terrain_modifier(board, x1, y1, x2, y2, src_abs, tgt_abs, underwater)
    cover = target_standing and compute_partial_cover(
        board, x1, y1, x2, y2, src_abs, tgt_abs, underwater)
    return los, mod, cover


class LosTable:
    """Precomputed LOS + terrain modifier + partial cover lookup for all hex pairs.

    Built eagerly over every pair: the pristine table of a board, shared by
    every Game on it (``game._PRISTINE_LOS_CACHE``). After a terrain change
    (a collapse) a Game uses a ``LazyLosTable`` instead.
    """

    def __init__(self, board: Board) -> None:
        self.board = board
        self._terrain_generation = board._terrain_generation
        w, h = board.width, board.height
        size = w * h * w * h
        # Parallel flat arrays: LOS boolean + terrain modifier int + partial cover boolean
        self._los = [False] * size
        self._mod = [0] * size
        self._cover = [False] * size
        # los_effects for units off the hex surface (prone, in water, on a
        # bridge deck above it), keyed by both heights (LosTable.effects)
        self._state_cache: dict[tuple, tuple[bool, int, bool]] = {}
        self._w = w
        self._h = h
        self._compute()

    def _compute(self) -> None:
        w, h = self._w, self._h
        board = self.board
        for y1 in range(h):
            for x1 in range(w):
                idx1 = y1 * w + x1
                for y2 in range(h):
                    for x2 in range(w):
                        idx2 = y2 * w + x2
                        flat = idx1 * w * h + idx2
                        self._los[flat] = compute_los(board, x1, y1, x2, y2)
                        self._mod[flat] = compute_terrain_modifier(
                            board, x1, y1, x2, y2
                        )
                        self._cover[flat] = compute_partial_cover(
                            board, x1, y1, x2, y2
                        )

    def has_los(self, x1: int, y1: int, x2: int, y2: int) -> bool:
        idx1 = y1 * self._w + x1
        idx2 = y2 * self._w + x2
        return self._los[idx1 * self._w * self._h + idx2]

    def terrain_modifier(self, x1: int, y1: int, x2: int, y2: int) -> int:
        """Cached terrain to-hit modifier for firing from (x1,y1) to (x2,y2)."""
        idx1 = y1 * self._w + x1
        idx2 = y2 * self._w + x2
        return self._mod[idx1 * self._w * self._h + idx2]

    def effects(self, x1: int, y1: int, src_abs: int, x2: int, y2: int, tgt_abs: int,
                target_standing: bool = True) -> tuple[bool, int, bool]:
        """``los_effects`` for units whose tops are at ``src_abs`` / ``tgt_abs``:
        the precomputed table when both stand on the hex surface (height
        elevation + 1), else computed once and cached."""
        board = self.board
        if (target_standing and src_abs == board.elevation(x1, y1) + 1
                and tgt_abs == board.elevation(x2, y2) + 1):
            flat = (y1 * self._w + x1) * self._w * self._h + y2 * self._w + x2
            return self._los[flat], self._mod[flat], self._cover[flat]
        key = (x1, y1, src_abs, x2, y2, tgt_abs, target_standing)
        hit = self._state_cache.get(key)
        if hit is None:
            hit = los_effects(board, x1, y1, src_abs, x2, y2, tgt_abs, target_standing)
            self._state_cache[key] = hit
        return hit

    def los_at(self, x1: int, y1: int, src_abs: int, x2: int, y2: int, tgt_abs: int) -> bool:
        """``effects(x1, y1, src_abs, x2, y2, tgt_abs)[0]``, the line of sight
        alone: the table when both stand on the hex surface, else
        ``los_only`` (no terrain modifier or cover; about a third of
        ``los_effects``' cost), cached by both heights. Princess's line of
        sight as the units stand (``princess.los_as_they_stand``)."""
        board = self.board
        if src_abs == board.elevation(x1, y1) + 1 and tgt_abs == board.elevation(x2, y2) + 1:
            return self.has_los(x1, y1, x2, y2)
        cache = self.__dict__.get("_los_at_cache")
        if cache is None:
            cache = self.__dict__["_los_at_cache"] = {}
        key = (x1, y1, src_abs, x2, y2, tgt_abs)
        hit = cache.get(key)
        if hit is None:
            hit = cache[key] = los_only(board, x1, y1, src_abs, x2, y2, tgt_abs)
        return hit

    def has_partial_cover(self, x1: int, y1: int, x2: int, y2: int) -> bool:
        """Cached partial cover check for target at (x2,y2) from attacker at (x1,y1)."""
        idx1 = y1 * self._w + x1
        idx2 = y2 * self._w + x2
        return self._cover[idx1 * self._w * self._h + idx2]

    def los_flat(self) -> list:
        """The whole line-of-sight table, flat (index ``(y1 * w + x1) * w * h
        + y2 * w + x2``). Do not mutate."""
        return self._los

    def los_block(self, rows, cols):
        """``has_los`` for every (row hex, column hex) pair as a bool numpy
        array ``(len(rows), len(cols))``; hexes as flat indices ``y * w + x``
        in int arrays (``reach.py``)."""
        import numpy as np
        arr = getattr(self, "_np_los", None)
        if arr is None:
            n = self._w * self._h
            arr = self._np_los = np.asarray(self._los, dtype=np.bool_).reshape(n, n)
        return arr[rows][:, cols]


class LazyLosTable(LosTable):
    """``LosTable`` for a board whose terrain changed (a building or bridge
    collapse): each pair's entries are computed the first time the pair is
    read, with the per-pair functions the eager build uses, instead of all
    ~74k pairs up front (8-15 s on Downtown per collapse).

    The table belongs to one terrain state: it computes against a private
    snapshot of the board taken when it is made (``Board.snapshot``), never
    against the live board, so entries read late -- by the game after a
    further collapse, or by a clone sharing the table (``Game.clone``) after
    the live board changed -- are the ones an eager build at that generation
    would have stored. The ``effects`` cache reads the same snapshot.
    """

    def __init__(self, board: Board) -> None:
        frozen = board.snapshot()
        frozen._terrain_generation = board._terrain_generation
        self.board = frozen
        self._terrain_generation = board._terrain_generation
        w, h = board.width, board.height
        size = w * h * w * h
        # None: pair not computed yet (_los is the flag for all three)
        self._los = [None] * size
        self._mod = [0] * size
        self._cover = [False] * size
        self._state_cache = {}
        self._w = w
        self._h = h
        self._wh = w * h
        self._missing = size
        # numpy mirrors for los_block, made at its first call
        self._np_los = None
        self._np_done = None

    def _fill(self, flat: int, x1: int, y1: int, x2: int, y2: int) -> bool:
        board = self.board
        los = compute_los(board, x1, y1, x2, y2)
        self._mod[flat] = compute_terrain_modifier(board, x1, y1, x2, y2)
        self._cover[flat] = compute_partial_cover(board, x1, y1, x2, y2)
        self._los[flat] = los
        self._missing -= 1
        np_los = self._np_los
        if np_los is not None:
            i, j = divmod(flat, self._wh)
            np_los[i, j] = los
            self._np_done[i, j] = True
        return los

    def has_los(self, x1: int, y1: int, x2: int, y2: int) -> bool:
        w = self._w
        flat = (y1 * w + x1) * self._wh + y2 * w + x2
        v = self._los[flat]
        if v is None:
            v = self._fill(flat, x1, y1, x2, y2)
        return v

    def terrain_modifier(self, x1: int, y1: int, x2: int, y2: int) -> int:
        w = self._w
        flat = (y1 * w + x1) * self._wh + y2 * w + x2
        if self._los[flat] is None:
            self._fill(flat, x1, y1, x2, y2)
        return self._mod[flat]

    def has_partial_cover(self, x1: int, y1: int, x2: int, y2: int) -> bool:
        w = self._w
        flat = (y1 * w + x1) * self._wh + y2 * w + x2
        if self._los[flat] is None:
            self._fill(flat, x1, y1, x2, y2)
        return self._cover[flat]

    def effects(self, x1: int, y1: int, src_abs: int, x2: int, y2: int, tgt_abs: int,
                target_standing: bool = True) -> tuple[bool, int, bool]:
        board = self.board
        if (target_standing and src_abs == board.elevation(x1, y1) + 1
                and tgt_abs == board.elevation(x2, y2) + 1):
            w = self._w
            flat = (y1 * w + x1) * self._wh + y2 * w + x2
            if self._los[flat] is None:
                self._fill(flat, x1, y1, x2, y2)
            return self._los[flat], self._mod[flat], self._cover[flat]
        return super().effects(x1, y1, src_abs, x2, y2, tgt_abs, target_standing)

    def los_block(self, rows, cols):
        """As ``LosTable.los_block``: the pairs of the block not read yet are
        computed first (only those)."""
        import numpy as np
        if self._np_los is None:
            n = self._wh
            self._np_done = np.fromiter((v is not None for v in self._los),
                                        dtype=np.bool_, count=n * n).reshape(n, n)
            self._np_los = np.fromiter((v is True for v in self._los),
                                       dtype=np.bool_, count=n * n).reshape(n, n)
        if self._missing:
            miss = ~self._np_done[rows][:, cols]
            if miss.any():
                n, w = self._wh, self._w
                ri, ci = np.nonzero(miss)
                for i, j in zip(rows[ri].tolist(), cols[ci].tolist()):
                    if self._los[i * n + j] is None:
                        self._fill(i * n + j, i % w, i // w, j % w, j // w)
        return self._np_los[rows][:, cols]

    def los_flat(self) -> list:
        """Every pair computed (same values as an eager build), then the flat
        table."""
        if self._missing:
            w, h = self._w, self._h
            los = self._los
            for y1 in range(h):
                for x1 in range(w):
                    base = (y1 * w + x1) * self._wh
                    for y2 in range(h):
                        for x2 in range(w):
                            flat = base + y2 * w + x2
                            if los[flat] is None:
                                self._fill(flat, x1, y1, x2, y2)
        return self._los
