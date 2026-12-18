"""Line-of-sight computation for hex grids.

Precomputes a LOS table for all hex pairs on the board.
Matches Java MegaMek's LosEffects algorithm: uses geometric hex-line
tracing (ported from IdealHex/Coords.intervening), accumulates woods
points along intervening hexes (with elevation gating), and blocks LOS
when total woods points >= 3.
"""

from __future__ import annotations

import hashlib
import math
import os
import shutil
import tempfile
import time
from array import array
from collections import OrderedDict
from pathlib import Path

try:
    import fcntl
except ImportError:  # not POSIX: concurrent builders each build
    fcntl = None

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
        worse_blocked = True
    elif left_split_score is None:
        worse_blocked = True
    elif right_split_score is None:
        worse_blocked = True
    elif left_split_score > right_split_score:
        worse_blocked = False
    else:
        worse_blocked = False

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
    """Absolute height of the top of a mek a move puts in hex (x, y), as
    Java's line of sight draws it (``LosEffects.calculateLOS``,
    ``LosEffects.java:568, 640-652``: hex level + elevation + height,
    ``Mek.height()`` 1 standing, 0 prone, ``Mek.java:1373``), the elevation
    being ``elevation.hex_elevation``'s: the bridge deck, the roof of a
    building, minus the depth in water, 0 elsewhere.

    The hex form, for a position no unit is in; fire between units reads
    each unit's own elevation (``firing.unit_top``: inside a building, in a
    basement). Until scope step B4 a building hex gave the surface + 1."""
    return board.elevation(x, y) + hex_elevation(board, x, y) + (0 if prone else 1)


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


# -- Units in buildings (Java LosEffects with ``thruBldg``) ------------------

def los_in_building(board: Board, x: int, y: int, rel_height: int) -> bool:
    """Java ``Compute.isInBuilding(game, elevation, coords, boardId)``
    (Compute.java:6328-6346) as ``LosEffects.losStraight`` / ``losDivided``
    call it for the line's two ends (LosEffects.java:962-972, 1016-1026):
    with the unit's top above its hex level (``targetAbsHeight - level``:
    ``relHeight()`` = elevation + height; the attacker's ``attackHeight +
    elevation``), not its base. A building hex, and ``-basementDepth <= rel
    < BLDG_ELEV`` (the basement once rolled). So a standing mek on the ground
    floor of a one-storey building (top at 1) is not inside for the line,
    a prone one (top at 0) is."""
    if board._bldg_cf[x][y] <= 0:
        return False
    return -board.basement_depth(x, y) <= rel_height < board._bldg_elev[x][y]


class JavaLos:
    """The fields of Java's ``LosEffects`` the sim reads, for a ground line
    between two meks with TacOps partial cover and LOS diagramming off (the
    harness's options): woods, building levels or hexes, blocked, the target's
    and the attacker's horizontal cover, ``thruBldg`` (the building the line
    runs through: Java's ``IBuilding``, the sim's ``Board._bldg_group`` id,
    -1 for none) and the damageable cover (``coverLocPrimary`` when its type is
    ``DAMAGABLE_COVER_BUILDING``: the hex of the building a hit on the cover
    damages, else None)."""

    __slots__ = ("blocked", "light", "heavy", "levels", "tcover", "acover",
                 "thru", "dmg_cover", "cover_loc")

    def __init__(self) -> None:
        self.blocked = False
        self.light = 0
        self.heavy = 0
        self.levels = 0
        self.tcover = False
        self.acover = False
        self.thru = -1
        self.dmg_cover = False      # damagableCoverTypePrimary == BUILDING
        self.cover_loc = None       # coverLocPrimary (any type)

    def add(self, other: "JavaLos") -> None:
        """``LosEffects.add`` (LosEffects.java:213-249): the damageable cover
        is taken from *other* when it has one and its target cover is at
        least this one's (compared before the cover bits are merged)."""
        if other.dmg_cover and other.tcover >= self.tcover:
            self.dmg_cover = other.dmg_cover
            self.cover_loc = other.cover_loc
        self.blocked |= other.blocked
        self.light += other.light
        self.heavy += other.heavy
        self.levels += other.levels
        self.tcover |= other.tcover
        self.acover |= other.acover
        if self.thru >= 0 and self.thru != other.thru:
            self.thru = -1

    def value(self) -> int:
        """``losModifiers(game).getValue()`` with partial cover off: impossible
        (``_IMPOSSIBLE``) when blocked, more than 2 building levels or hexes,
        or woods over 2; else woods + levels + 1 for the target's cover."""
        if self.blocked or self.levels > 2 or self.light + 2 * self.heavy > 2:
            return _IMPOSSIBLE
        return self.light + self.levels + 2 * self.heavy + (1 if self.tcover else 0)

    def has_los(self) -> bool:
        """``calculateLos``' ``hasLoS`` (LosEffects.java:817-823): not blocked
        and woods under 3. More than 2 building levels or hexes is no line of
        fire (``losModifiers``: "LOS blocked by building hexes or levels")."""
        return not self.blocked and self.light + 2 * self.heavy < 3 and self.levels <= 2


def _java_los_for_coords(board: Board, cx: int, cy: int, thru: int,
                         ax: int, ay: int, a_abs: int, a_height: int,
                         tx: int, ty: int, t_abs: int, t_height: int) -> JavaLos:
    """``LosEffects.losForCoords`` (LosEffects.java:1228-1528) for one hex of
    a ground line between two meks, not in underwater combat."""
    los = JavaLos()
    if not board.in_bounds(cx, cy):
        return los                  # "ignore hexes not on board"
    gid = board._bldg_group[cx][cy]
    if gid >= 0 and gid == thru:
        los.thru = thru
    if (cx, cy) == (ax, ay) or (cx, cy) == (tx, ty):
        return los
    ga, gt = board._bldg_group[ax][ay], board._bldg_group[tx][ty]
    if ga >= 0 and gt >= 0 and thru >= 0 and ga == gt and thru == ga:
        los.levels += 1             # "+1 for each building hex between the 2 units"
    hex_el = board._elev[cx][cy]
    bldg_el = (board._bldg_elev[cx][cy]
               if los.thru < 0 and board._bldg_cf[cx][cy] > 0 else 0)
    max_h = max(a_abs, t_abs)
    a_adj = board.hex_distance(ax, ay, cx, cy) == 1
    t_adj = board.hex_distance(tx, ty, cx, cy) == 1
    total_el = hex_el + bldg_el
    if total_el > max_h or (total_el > a_abs and a_adj) or (total_el > t_abs and t_adj):
        los.blocked = True
    terrain = board._terr[cx][cy]
    if terrain == Terrain.LIGHT_WOODS or terrain == Terrain.HEAVY_WOODS:
        # every supported board's woods are two levels high (foliage_elev 2)
        el = hex_el + 2
        if el > max_h or (el > a_abs and a_adj) or (el > t_abs and t_adj):
            if terrain == Terrain.LIGHT_WOODS:
                los.light += 1
            else:
                los.heavy += 1
    potential = False
    if t_adj and total_el == t_abs and a_abs <= t_abs and t_height > 0:
        los.tcover = True
        potential = True
    if a_adj and total_el == a_abs and a_abs >= t_abs and a_height > 0:
        los.acover = True
        potential = True
    if potential:
        los.dmg_cover = gid >= 0    # bldg != null (the hex's building)
        los.cover_loc = (cx, cy)
    return los


def java_los(board: Board, ax: int, ay: int, a_abs: int, a_height: int,
             tx: int, ty: int, t_abs: int, t_height: int,
             both_inside: bool | None = None) -> JavaLos:
    """Java ``LosEffects.calculateLos`` between two meks on the ground
    (``losStraight`` / ``losDivided``, LosEffects.java:957-1196), with each
    unit's top at ``*_abs`` and its height (``Mek.height()``: 1 standing, 0
    prone) at ``*_height``, no unit under water.

    What the sim's other line functions leave out and this has: when **both
    units are inside a building** (``los_in_building`` of each end's top
    above its hex level) the line starts as through the attacker's building
    (``thruBldg``) and counts the difference of the two units' base levels as
    building levels (:969-977, 1023-1031); a hex keeps ``thruBldg`` while it
    is of that building (and the building blocks nothing there), the first
    hex that is not -- an off-board one too -- drops it for the rest of the
    line (``LosEffects.add``); every hex of the line between the units
    counts one more level when both are in the same building (:1257-1268);
    more than 2 levels is no line of fire. On a divided line ``thruBldg`` is
    fixed for both split sides after the shared hexes, and the final
    ``thruBldg`` is always none (the sides' totals have none,
    :1053-1195). Without both units inside it gives what ``los_effects``
    gives (``tests/test_buildings_fire.py`` checks it on every pair).

    *both_inside*: whether both ends are inside, decided by the caller on the
    live board (a rolled basement is board state a line-of-sight table's
    terrain snapshot does not follow); None decides it on *board*."""
    los = JavaLos()
    if (ax, ay) == (tx, ty):
        return los
    if both_inside is None:
        both_inside = (los_in_building(board, tx, ty, t_abs - board._elev[tx][ty])
                       and los_in_building(board, ax, ay, a_abs - board._elev[ax][ay]))
    if both_inside:
        los.thru = board._bldg_group[ax][ay]
        los.levels += abs((a_abs - a_height) - (t_abs - t_height))
    args = (ax, ay, a_abs, a_height, tx, ty, t_abs, t_height)
    if _degree(ax, ay, tx, ty) % 60 != 30:
        for cx, cy in _intervening(ax, ay, tx, ty, board.neighbor_table):
            los.add(_java_los_for_coords(board, cx, cy, los.thru, *args))
        return los
    line = _intervening_split(ax, ay, tx, ty)
    for i in range(3, len(line) - 2, 3):
        los.add(_java_los_for_coords(board, *line[i], los.thru, *args))
    if los.value() == _IMPOSSIBLE:
        return los
    left, right = JavaLos(), JavaLos()
    for i in range(1, len(line) - 2, 3):
        left.add(_java_los_for_coords(board, *line[i], los.thru, *args))
        right.add(_java_los_for_coords(board, *line[i + 1], los.thru, *args))
    lv, rv = left.value(), right.value()
    los.add(left if (lv > rv or (lv == rv and left.acover)) else right)
    return los


# -- table cache --------------------------------------------------------------
#
# The eager table is a pure function of the board's terrain and of this module's
# code (with board.py and elevation.py, which it reads through). Building it
# costs seconds (16x17: ~2-5 s, 32x17: ~25-45 s), so finished tables are kept
# by content: in-process (``_TABLE_MEMO``: content-equal boards built by tests
# or several envs share one build) and on disk (``MEGAMEK_LOS_CACHE_DIR``,
# default ``$XDG_CACHE_HOME/megamek-gym/los`` or ``~/.cache/megamek-gym/los``;
# ``off`` disables it), so a new process -- an xdist worker, a training lane's
# env worker -- reads instead of building. The key is a digest of the source
# fingerprint (the three files' bytes) and every per-board field except the
# geometry tables derived from width / height and the cost tables derived
# from the terrain fields, so neither a code change nor a terrain difference
# can hand out a stale table. Files are written atomically (temp file +
# ``os.replace``) under an exclusive lock that also makes concurrent builders
# of one board wait for the first (for at most ``_LOCK_WAIT_S``: then the waiter
# builds for itself without writing, so a stopped builder never hangs a lane);
# any I/O error (a read-only or missing directory) falls back to the build.
# Boards under ``_DISK_MIN_HEXES`` hexes build in well under a second and stay
# in the memo only (tests construct hundreds of distinct small boards). The
# arrays are tuples: shared between every table on content-equal boards, they
# cannot be written through one of them.

_LOS_CACHE_FORMAT = b"MMLOS1\n"
_LOS_CACHE_ENV = "MEGAMEK_LOS_CACHE_DIR"
_TABLE_MEMO_MAX = 32
_TABLE_MEMO: OrderedDict[bytes, tuple[tuple, tuple, tuple]] = OrderedDict()
# Smallest board (width * height) written to disk: 12x12 builds in ~1 s, 10x10
# in ~0.4 s, 8x8 in ~0.15 s, 16x17 in ~5 s (2026-12-15, workstation).
_DISK_MIN_HEXES = 144
# Longest wait for another process's build of the same board (seconds).
_LOCK_WAIT_S = 300.0
# Fingerprint directories whose mtime this process refreshed on a read.
_TOUCHED_DIRS: set[Path] = set()
# Board fields the table does not read beyond what the key already holds:
# derived from width / height (neighbor, distance, bearing tables) or from the
# keyed terrain arrays (movement cost tables, the source HexData dict), and
# the collapse counter (the terrain arrays themselves are keyed).
_UNKEYED_BOARD_FIELDS = frozenset({
    "neighbor_table", "_dist_table", "_bearing_table", "_wh",
    "mp_cost_table", "elev_diff_table", "_hexes", "_terrain_generation",
})
_fingerprint: str | None = None


def los_source_fingerprint() -> str:
    """Digest of the code a table is a function of: this module, ``board.py``
    and ``elevation.py`` (the only modules it imports or reads through)."""
    global _fingerprint
    if _fingerprint is None:
        here = Path(__file__).resolve().parent
        h = hashlib.sha256(_LOS_CACHE_FORMAT)
        for name in ("los.py", "board.py", "elevation.py"):
            h.update(name.encode() + b"\0" + (here / name).read_bytes() + b"\0")
        _fingerprint = h.hexdigest()
    return _fingerprint


def los_table_key(board: Board) -> bytes:
    """The cache key of ``board``'s eager table: source fingerprint plus every
    board field outside ``_UNKEYED_BOARD_FIELDS`` (so a field added to
    ``Board`` later is keyed without anyone remembering to)."""
    fields = sorted((k, v) for k, v in vars(board).items()
                    if k not in _UNKEYED_BOARD_FIELDS)
    h = hashlib.sha256(los_source_fingerprint().encode())
    h.update(repr(fields).encode())
    return h.digest()


def los_cache_dir() -> Path | None:
    """The on-disk cache directory, or None when disabled
    (``MEGAMEK_LOS_CACHE_DIR`` = ``off`` / ``0`` / empty)."""
    env = os.environ.get(_LOS_CACHE_ENV)
    if env is not None:
        if env.strip().lower() in ("", "0", "off", "none", "false"):
            return None
        return Path(env)
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return Path(base) / "megamek-gym" / "los"


def _cache_file(cache_dir: Path, key: bytes) -> Path:
    return cache_dir / los_source_fingerprint()[:16] / (key.hex() + ".los")


def _encode_table(key: bytes, los, mod, cover) -> bytes | None:
    """File body: format tag, key, pair count, SHA-256 of the payload, payload
    (line of sight and cover as 0 / 1 bytes, modifier as signed bytes)."""
    if any(m < -128 or m > 127 for m in mod):
        return None
    payload = bytes(los) + bytes(cover) + array("b", mod).tobytes()
    return b"".join((_LOS_CACHE_FORMAT, key, len(los).to_bytes(8, "little"),
                     hashlib.sha256(payload).digest(), payload))


def _decode_table(data: bytes, key: bytes, n: int) -> tuple[tuple, tuple, tuple] | None:
    """The arrays of a file written by ``_encode_table`` for ``key``, or None
    for anything else (another key or format, a truncated or altered body)."""
    head = len(_LOS_CACHE_FORMAT) + len(key) + 8
    off = head + 32
    if (len(data) != off + 3 * n
            or data[:head] != _LOS_CACHE_FORMAT + key + n.to_bytes(8, "little")
            or hashlib.sha256(data[off:]).digest() != data[head:off]):
        return None
    los, cover = data[off:off + n], data[off + n:off + 2 * n]
    if los.strip(b"\0\1") or cover.strip(b"\0\1"):
        return None
    mod = array("b")
    mod.frombytes(data[off + 2 * n:])
    return tuple(map(bool, los)), tuple(mod.tolist()), tuple(map(bool, cover))


def _read_cached(path: Path, key: bytes, n: int) -> tuple[tuple, tuple, tuple] | None:
    try:
        data = path.read_bytes()
    except OSError:
        return None
    arrays = _decode_table(data, key, n)
    if arrays is not None and path.parent not in _TOUCHED_DIRS:
        # a read keeps the fingerprint directory alive for the prune (which
        # goes by mtime, and only writes would update it): once per process
        _TOUCHED_DIRS.add(path.parent)
        try:
            os.utime(path.parent)
        except OSError:
            pass
    return arrays


def _write_cached(path: Path, data: bytes) -> None:
    """Write through a fresh temp file in the cache directory (``mkstemp``:
    created exclusively, never a pre-existing file or symlink), then rename."""
    try:
        fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    except OSError:
        return
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(tmp, path)
    except OSError:
        try:
            os.unlink(tmp)
        except OSError:
            pass


def _prune_old_fingerprints(fp_dir: Path, max_age_s: float = 7 * 86400) -> None:
    """Drop other fingerprints' directories neither written nor read for a
    week (old code; a read refreshes the mtime, ``_read_cached``)."""
    now = time.time()
    try:
        for d in fp_dir.parent.iterdir():
            if d != fp_dir and d.is_dir() and now - d.stat().st_mtime > max_age_s:
                shutil.rmtree(d, ignore_errors=True)
    except OSError:
        pass


def cached_table_arrays(board: Board, build) -> tuple[tuple, tuple, tuple]:
    """(los, mod, cover) flat tuples of ``board``'s eager table: from the
    in-process memo, else the disk cache, else ``build()`` (stored in both;
    on disk only from ``_DISK_MIN_HEXES`` hexes). Shared between tables."""
    key = los_table_key(board)
    hit = _TABLE_MEMO.get(key)
    if hit is not None:
        _TABLE_MEMO.move_to_end(key)
        return hit
    n = (board.width * board.height) ** 2
    cache_dir = los_cache_dir()
    arrays = None
    if cache_dir is None or board.width * board.height < _DISK_MIN_HEXES:
        arrays = build()
    else:
        path = _cache_file(cache_dir, key)
        arrays = _read_cached(path, key, n)
        if arrays is None:
            arrays = _build_locked(path, key, n, build)
    _TABLE_MEMO[key] = arrays
    if len(_TABLE_MEMO) > _TABLE_MEMO_MAX:
        _TABLE_MEMO.popitem(last=False)
    return arrays


def _acquire(fd: int, wait_s: float) -> bool:
    """Exclusive ``flock`` on ``fd``, waiting at most ``wait_s`` seconds: False
    on the timeout, True when locked or when the file system has no locks
    (the write is atomic anyway)."""
    deadline = time.monotonic() + wait_s
    delay = 0.01
    while True:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except BlockingIOError:
            pass
        except OSError:
            return True
        left = deadline - time.monotonic()
        if left <= 0:
            return False
        time.sleep(min(delay, left))
        delay = min(delay * 2, 0.5)


def _build_locked(path: Path, key: bytes, n: int, build) -> tuple[tuple, tuple, tuple]:
    """Build under an exclusive lock on the cache file's lock, so processes
    starting together on one board (a lane's env workers) build it once;
    without a usable directory, or after waiting ``_LOCK_WAIT_S`` for another
    builder, build without writing."""
    try:
        new_dir = not path.parent.exists()
        path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(path.with_name(path.name + ".lock"),
                     os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0), 0o644)
    except OSError:
        return build()
    if new_dir:
        _prune_old_fingerprints(path.parent)
    try:
        locked = fcntl is None or _acquire(fd, _LOCK_WAIT_S)
        arrays = _read_cached(path, key, n)   # built by another process meanwhile
        if arrays is None:
            arrays = build()
            if locked:
                data = _encode_table(key, *arrays)
                if data is not None:
                    _write_cached(path, data)
    finally:
        os.close(fd)
    return arrays


class LosTable:
    """Precomputed LOS + terrain modifier + partial cover lookup for all hex pairs.

    Built eagerly over every pair: the pristine table of a board, shared by
    every Game on it (``game._PRISTINE_LOS_CACHE``). After a terrain change
    (a collapse) a Game uses a ``LazyLosTable`` instead. The three arrays come
    from the table cache (``cached_table_arrays``: in-process memo, then disk)
    unless ``cache`` is False, which builds them here (the reference build).
    """

    def __init__(self, board: Board, cache: bool = True) -> None:
        self.board = board
        self._terrain_generation = board._terrain_generation
        w, h = board.width, board.height
        # los_effects for units off the hex surface (prone, in water, on a
        # bridge deck above it), keyed by both heights (LosTable.effects)
        self._state_cache: dict[tuple, tuple[bool, int, bool]] = {}
        self._w = w
        self._h = h
        # Parallel flat arrays: LOS boolean + terrain modifier int + partial cover boolean
        # (tuples: the cached ones are shared, so neither path can be written)
        if cache:
            self._los, self._mod, self._cover = cached_table_arrays(
                board, self._compute)
        else:
            self._compute()

    def _compute(self) -> tuple[tuple, tuple, tuple]:
        """Fill the three arrays over every pair (the eager build) and freeze
        them into tuples; returns them."""
        w, h = self._w, self._h
        board = self.board
        size = w * h * w * h
        self._los = [False] * size
        self._mod = [0] * size
        self._cover = [False] * size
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
        self._los, self._mod, self._cover = tuple(self._los), tuple(self._mod), tuple(self._cover)
        return self._los, self._mod, self._cover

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
        sight as the units stand (``princess.los_as_they_stand``, which
        takes ``effects_inside`` instead when both tops are inside a building:
        Java's line with ``thruBldg``, decided on the live board)."""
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

    def fire_effects(self, x1: int, y1: int, a_abs: int, a_height: int,
                     x2: int, y2: int, t_abs: int, t_height: int) -> tuple[bool, int, bool]:
        """``effects`` as Java's to-hit reads the line (``firing.unit_fire_los``):
        on a divided line one side is taken whole, its value counting the
        target's partial cover (``java_los``; ``LosEffects.losDivided``,
        LosEffects.java:1290-1466), so the cover of the side not taken never
        counts and the side taken brings its own woods. ``effects`` (the
        observation's line, the table) takes the worse woods and either side's
        cover. Straight lines, and lines drawn underwater (``java_los`` does
        not model them), are ``effects``. The modifier includes the target
        hex's woods, as ``compute_terrain_modifier``. Cached by both tops and
        heights. The observation's side too: ``JavaSideLos`` (``obs_divided_java``)."""
        if _degree(x1, y1, x2, y2) % 60 != 30:
            return self.effects(x1, y1, a_abs, x2, y2, t_abs, t_height > 0)
        cache = self.__dict__.get("_fire_cache")
        if cache is None:
            cache = self.__dict__["_fire_cache"] = {}
        key = (x1, y1, a_abs, a_height, x2, y2, t_abs, t_height)
        hit = cache.get(key)
        if hit is None:
            board = self.board
            if _water_rules(board, x1, y1, a_abs, x2, y2, t_abs) is not False:
                hit = self.effects(x1, y1, a_abs, x2, y2, t_abs, t_height > 0)
            else:
                jl = java_los(board, x1, y1, a_abs, a_height, x2, y2, t_abs, t_height,
                              both_inside=False)
                t = board._terr[x2][y2]
                tw = 1 if t == Terrain.LIGHT_WOODS else 2 if t == Terrain.HEAVY_WOODS else 0
                hit = (jl.has_los(), jl.light + 2 * jl.heavy + jl.levels + tw, jl.tcover)
            cache[key] = hit
        return hit

    def effects_inside(self, x1: int, y1: int, a_abs: int, a_height: int,
                       x2: int, y2: int, t_abs: int, t_height: int) -> tuple[bool, int, bool, int]:
        """(line of sight, modifier, target partial cover, ``thruBldg``) for
        two units both inside a building (the caller decides it on the live
        board, ``firing.unit_los_full``): Java's line with ``thruBldg``
        (``java_los``); the modifier is the woods, the building levels or
        hexes and, as ``compute_terrain_modifier``, the target hex's woods.
        Cached by both tops and heights in the state cache."""
        key = ("in", x1, y1, a_abs, a_height, x2, y2, t_abs, t_height)
        hit = self._state_cache.get(key)
        if hit is None:
            board = self.board
            jl = java_los(board, x1, y1, a_abs, a_height, x2, y2, t_abs, t_height,
                          both_inside=True)
            t = board._terr[x2][y2]
            tw = 1 if t == Terrain.LIGHT_WOODS else 2 if t == Terrain.HEAVY_WOODS else 0
            hit = (jl.has_los(), jl.light + 2 * jl.heavy + jl.levels + tw, jl.tcover, jl.thru)
            self._state_cache[key] = hit
        return hit

    def has_partial_cover(self, x1: int, y1: int, x2: int, y2: int) -> bool:
        """Cached partial cover check for target at (x2,y2) from attacker at (x1,y1)."""
        idx1 = y1 * self._w + x1
        idx2 = y2 * self._w + x2
        return self._cover[idx1 * self._w * self._h + idx2]

    def los_flat(self) -> tuple:
        """The whole line-of-sight table, flat (index ``(y1 * w + x1) * w * h
        + y2 * w + x2``)."""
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


_DIVIDED_MASKS: dict[tuple[int, int], object] = {}


def divided_mask(w: int, h: int):
    """``(w*h, w*h)`` bool numpy array: the pair's line is divided (bearing an
    odd multiple of 30 degrees, ``_degree % 60 == 30``); geometry only, one
    per board size."""
    m = _DIVIDED_MASKS.get((w, h))
    if m is None:
        import numpy as np
        n = w * h
        m = np.zeros((n, n), dtype=np.bool_)
        for i in range(n):
            x1, y1 = i % w, i // w
            for j in range(n):
                if i != j and _degree(x1, y1, j % w, j // w) % 60 == 30:
                    m[i, j] = True
        _DIVIDED_MASKS[(w, h)] = m
    return m


class JavaSideLos:
    """The observation's view of a ``LosTable`` with Java's divided-line side
    choice (``MegaMekConfig.obs_divided_java``, ``Game.obs_los_table``; T-023).

    On a divided line Java takes one side whole, its woods with the target's
    cover (``LosEffects.losDivided``, LosEffects.java:1290-1466, the
    attacker's cover breaking a tie: ``java_los``), as the fire path already
    reads it (``LosTable.fire_effects``); the table takes the worse woods and
    either side's cover. Here ``has_los`` / ``has_partial_cover`` /
    ``los_block`` are the table's for standing meks on the hex surface with
    that side choice -- Java's ``LosLookupTable`` entry on dry hexes, and the
    line and the "target has partial cover" of Java's to-hit between two
    standing meks there (``tests/test_obs_cover_java.py``, stored Java
    records). The two can differ only on a divided pair whose table cover is
    set (the cover of a side is what makes Java take the other side, a tie
    goes right unless the left has the attacker's cover); those pairs read
    ``fire_effects`` at the surface heights, every other pair the table.

    ``firing.unit_los`` given this view draws the line as
    ``firing.unit_fire_los`` (Java's side at the units' heights; the
    observation under ``obs_los_rule``). Every other attribute is the
    table's, so the fire path reads the same values through it."""

    java_side = True

    def __init__(self, table: LosTable) -> None:
        self.table = table
        self._pairs: dict[int, tuple[bool, bool]] = {}
        self._flips = None          # eager table: {(i, j): los} where the line flips
        # eager table: {flat: (los, cover)} for the pairs Java's side changes, built on first use
        self._over = None
        self._eager = not isinstance(table, LazyLosTable)

    def __getattr__(self, name):
        if name.startswith("__") or name == "table":     # copy / pickle before __init__
            raise AttributeError(name)
        return getattr(self.table, name)

    @classmethod
    def of(cls, table: LosTable) -> "JavaSideLos":
        """The view of *table* (one per table, kept with its other caches)."""
        view = table.__dict__.get("_java_side_view")
        if view is None:
            view = table.__dict__["_java_side_view"] = cls(table)
        return view

    def _overrides(self) -> dict[int, tuple[bool, bool]]:
        """An eager table's pairs whose (line, cover) Java's side changes:
        its divided pairs with cover, read once through ``_divided_pair``."""
        if self._over is None:
            import numpy as np
            t = self.table
            w, n = t._w, t._w * t._h
            over = {}
            for flat in np.flatnonzero(np.asarray(t._cover, dtype=np.bool_)).tolist():
                i, j = divmod(flat, n)
                v = self._divided_pair(i % w, i // w, j % w, j // w)
                if v != (t._los[flat], True):
                    over[flat] = v
            self._over = over
        return self._over

    def pair(self, x1: int, y1: int, x2: int, y2: int) -> tuple[bool, bool]:
        """(line of sight, partial cover of the target at (x2, y2)) for
        standing meks on the hex surface, Java's side on a divided line."""
        if self._eager:
            t = self.table
            w = t._w
            flat = (y1 * w + x1) * w * t._h + y2 * w + x2
            o = (self._over if self._over is not None else self._overrides()).get(flat)
            return o if o is not None else (t._los[flat], t._cover[flat])
        return self._divided_pair(x1, y1, x2, y2)

    def _divided_pair(self, x1: int, y1: int, x2: int, y2: int) -> tuple[bool, bool]:
        t = self.table
        los = t.has_los(x1, y1, x2, y2)
        cover = t.has_partial_cover(x1, y1, x2, y2)
        if not cover or _degree(x1, y1, x2, y2) % 60 != 30:
            return los, cover
        flat = (y1 * t._w + x1) * t._w * t._h + y2 * t._w + x2
        hit = self._pairs.get(flat)
        if hit is None:
            b = t.board
            fl = t.fire_effects(x1, y1, b.elevation(x1, y1) + 1, 1, x2, y2, b.elevation(x2, y2) + 1, 1)
            hit = self._pairs[flat] = (fl[0], fl[2])
        return hit

    def has_los(self, x1: int, y1: int, x2: int, y2: int) -> bool:
        return self.pair(x1, y1, x2, y2)[0]

    def has_partial_cover(self, x1: int, y1: int, x2: int, y2: int) -> bool:
        return self.pair(x1, y1, x2, y2)[1]

    def _eager_flips(self) -> dict[tuple[int, int], bool]:
        """Every pair of an eager table whose line of sight Java's side
        flips, ``{(row hex, column hex): los}`` (a few per board)."""
        if self._flips is None:
            t = self.table
            n = t._w * t._h
            flips = {}
            for flat, (los, _) in self._overrides().items():
                if los != t._los[flat]:
                    flips[divmod(flat, n)] = los
            self._flips = flips
        return self._flips

    def los_block(self, rows, cols):
        """``LosTable.los_block`` with Java's side: the table's block, then
        the pairs whose line Java's side flips (an eager table: its few
        flipped pairs; a ``LazyLosTable``: the block's divided pairs with
        cover, read through ``pair``)."""
        import numpy as np
        t = self.table
        L = t.los_block(rows, cols)
        if not isinstance(t, LazyLosTable):
            flips = self._eager_flips()
            if flips:
                for (i, j), v in flips.items():
                    ri = np.flatnonzero(rows == i)
                    if ri.size:
                        ci = np.flatnonzero(cols == j)
                        if ci.size:
                            L[np.ix_(ri, ci)] = v
            return L
        w, n = t._w, t._wh
        ri, ci = np.nonzero(divided_mask(t._w, t._h)[rows][:, cols])
        for a, b in zip(ri.tolist(), ci.tolist()):
            i, j = int(rows[a]), int(cols[b])
            if t._cover[i * n + j]:
                L[a, b] = self.pair(i % w, i // w, j % w, j // w)[0]
        return L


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
