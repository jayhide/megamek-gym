"""Hex grid board for MegaMek maps.

Coordinate system: odd-column offset (same as MegaMek).
  - x = column, y = row
  - Odd columns are shifted down by half a hex.
  - 6 directions: 0=N, 1=NE, 2=SE, 3=S, 4=SW, 5=NW
"""

from __future__ import annotations

import math
import re
from enum import IntEnum
from pathlib import Path
from typing import NamedTuple


class BoardInfo(NamedTuple):
    """Metadata for a supported board."""
    embedded: bool  # True = bundled in board.py, no megamek_dir needed


SUPPORTED_BOARDS: dict[str, BoardInfo] = {
    "Map Set 6/16x17 Woodland": BoardInfo(embedded=True),
    "Map Set 3/16x17 Desert Mountain 2": BoardInfo(embedded=False),
    "Map Set 6/16x17 BattleForce 2": BoardInfo(embedded=False),
    "Map Set 6/16x17 City (Downtown)": BoardInfo(embedded=False),
    "Grasslands BattleMats/32x17 Grasslands C BattleMat": BoardInfo(embedded=False),
}


class Terrain(IntEnum):
    CLEAR = 0
    LIGHT_WOODS = 1
    HEAVY_WOODS = 2
    WATER = 3       # Passable with depth-dependent MP cost
    ROUGH = 4       # +1 MP to enter, +2 at level 2 (ultra-rough; HexData.rough_level)
    BUILDING = 5    # Roof walkable where reachable (climb mode ON); no entry PSR
    ROAD = 6        # Clear terrain for bipedal mechs (CNN awareness only)
    RUBBLE = 7      # +1 MP to enter; created when buildings collapse


# All terrain types the sim knows how to handle.
SUPPORTED_TERRAINS: set[int] = {int(t) for t in Terrain}


class HexData(NamedTuple):
    elevation: int
    terrain: Terrain
    depth: int = 0        # Water depth (0 for non-water hexes)
    bridge_cf: int = 0    # Bridge construction factor (0 = no bridge)
    bridge_elev: int = 0  # Bridge elevation above ground
    bridge_exits: int = 0  # 6-bit exit bitmask (directions bridge connects)
    bldg_cf: int = 0      # Building construction factor (0 = no building)
    bldg_elev: int = 0    # Building height in levels above ground
    bldg_type: int = 0    # 1=Light, 2=Medium, 3=Heavy, 4=Hardened
    bldg_exits: int = 0   # 6-bit exit bitmask (directions building connects)
    rough_level: int = 0  # rough:N level (1 rough, 2 ultra-rough; 0 = no rough)
    paved: bool = False   # pavement terrain or a paved road (not dirt / gravel)


# Default dimensions (Woodland 16x17) — kept for backward compat
WIDTH = 16
HEIGHT = 17

# Max elevation change per step for bipedal Meks (Mek.getMaxElevationChange())
_MAX_ELEV_CHANGE = 2


def _parse_terrain(terrain_str: str) -> Terrain:
    """Parse a terrain string into a Terrain enum value."""
    if "woods:2" in terrain_str:
        return Terrain.HEAVY_WOODS
    elif "woods:1" in terrain_str:
        return Terrain.LIGHT_WOODS
    elif "water" in terrain_str:
        return Terrain.WATER
    elif "rough" in terrain_str:
        return Terrain.ROUGH
    elif "building:" in terrain_str:
        return Terrain.BUILDING
    elif "road:" in terrain_str:
        return Terrain.ROAD
    return Terrain.CLEAR


def _parse_rough_level(terrain_str: str) -> int:
    """Level of the hex's ``rough`` terrain (1 rough, 2 ultra-rough), 0 if none.

    Java ``Terrain.movementCost`` (Terrain.java:556-564): rough costs a mek
    1 MP extra at level 1 and 2 at level 2. It is the only reader of the level
    for a mek (no piloting modifier, ``Terrain.applyPilotingModifier`` has no
    rough case). The observation's terrain string carries no level (Java
    ``Hex.toString``: "Rough" for both), so the terrain enum stays ROUGH.
    """
    m = re.search(r"(?:^|;)rough:(\d+)", terrain_str)
    if m:
        return int(m.group(1))
    return 1 if "rough" in terrain_str else 0


def _parse_paved(terrain_str: str) -> bool:
    """Does the hex carry pavement of its own: ``pavement`` terrain or a paved
    road. Java ``Hex.hasPavedRoad`` (Hex.java:522-528): a road whose level is
    not dirt (3) or gravel (4) (``Terrains.ROAD_LVL_DIRT`` / ``_GRAVEL``).
    ``Hex.hasPavement`` (Hex.java:511-517) adds a bridge, which the board
    tracks separately because it can collapse (``Board.has_pavement``)."""
    if re.search(r"(?:^|;)pavement(?::|;|$)", terrain_str):
        return True
    m = re.search(r"(?:^|;)road:(\d+)", terrain_str)
    return bool(m) and int(m.group(1)) not in (3, 4)


def _parse_water_depth(terrain_str: str) -> int:
    """Extract water depth from terrain string. Returns 0 for non-water."""
    if "water" not in terrain_str:
        return 0
    # Parse "water:N" — default to 1 if no level specified
    m = re.search(r"water:(\d+)", terrain_str)
    return int(m.group(1)) if m else 1


def _parse_bridge(terrain_str: str) -> tuple[int, int, int]:
    """Extract bridge CF, elevation, and exits from terrain string.

    Returns (bridge_cf, bridge_elev, bridge_exits). All 0 if no bridge.
    Board file format: "bridge:LEVEL:EXITS;bridge_cf:CF;bridge_elev:ELEV"
    """
    if "bridge:" not in terrain_str:
        return 0, 0, 0
    # Parse exits from "bridge:LEVEL:EXITS" (exits is a 6-bit bitmask)
    exits = 0
    m = re.search(r"bridge:\d+:(\d+)", terrain_str)
    if m:
        exits = int(m.group(1))
    # Parse CF from "bridge_cf:N"
    cf = 0
    m = re.search(r"bridge_cf:(\d+)", terrain_str)
    if m:
        cf = int(m.group(1))
    # Parse elevation from "bridge_elev:N"
    elev = 0
    m = re.search(r"bridge_elev:(\d+)", terrain_str)
    if m:
        elev = int(m.group(1))
    return cf, elev, exits


def _parse_building(terrain_str: str) -> tuple[int, int, int, int]:
    """Extract building CF, elevation, type, and exits from terrain string.

    Returns (bldg_cf, bldg_elev, bldg_type, bldg_exits). All 0 if no building.
    Board file format: "bldg_elev:H;building:TYPE:EXITS;bldg_cf:CF"
    """
    if "building:" not in terrain_str:
        return 0, 0, 0, 0
    # Parse type and exits from "building:TYPE:EXITS"
    bldg_type = 0
    exits = 0
    m = re.search(r"building:(\d+):(\d+)", terrain_str)
    if m:
        bldg_type = int(m.group(1))
        exits = int(m.group(2))
    # Parse CF from "bldg_cf:N"
    cf = 0
    m = re.search(r"bldg_cf:(\d+)", terrain_str)
    if m:
        cf = int(m.group(1))
    # Parse elevation from "bldg_elev:N"
    elev = 0
    m = re.search(r"bldg_elev:(\d+)", terrain_str)
    if m:
        elev = int(m.group(1))
    return cf, elev, bldg_type, exits


def _parse_board_data(data: str) -> dict[tuple[int, int], HexData]:
    """Parse hex data from embedded board string (XXYY elevation "terrain")."""
    hexes: dict[tuple[int, int], HexData] = {}
    for line in data.strip().splitlines():
        parts = line.split()
        hex_id = parts[0]
        elev = int(parts[1])
        terrain_str = parts[2] if len(parts) > 2 else ""
        col = int(hex_id[:2]) - 1  # 0-based x
        row = int(hex_id[2:]) - 1  # 0-based y
        b_cf, b_elev, b_exits = _parse_bridge(terrain_str)
        bl_cf, bl_elev, bl_type, bl_exits = _parse_building(terrain_str)
        hexes[(col, row)] = HexData(elev, _parse_terrain(terrain_str),
                                    _parse_water_depth(terrain_str),
                                    b_cf, b_elev, b_exits,
                                    bl_cf, bl_elev, bl_type, bl_exits,
                                    _parse_rough_level(terrain_str),
                                    _parse_paved(terrain_str))
    return hexes


# Direction offsets for odd-column offset hex grid.
# For even columns (x % 2 == 0): neighbors shift
# For odd columns (x % 2 == 1): neighbors shift differently
_EVEN_COL_DIRS = [
    (0, -1),   # 0: N
    (1, -1),   # 1: NE
    (1, 0),    # 2: SE
    (0, 1),    # 3: S
    (-1, 0),   # 4: SW
    (-1, -1),  # 5: NW
]

_ODD_COL_DIRS = [
    (0, -1),   # 0: N
    (1, 0),    # 1: NE
    (1, 1),    # 2: SE
    (0, 1),    # 3: S
    (-1, 1),   # 4: SW
    (-1, 0),   # 5: NW
]


def _build_neighbor_table(width: int, height: int) -> list[list[list[tuple[int, int]]]]:
    """Build precomputed neighbor table: [x][y][d] = (nx, ny).

    Out-of-bounds neighbors stored as (-1, -1).
    """
    return [
        [
            [
                (
                    x + (_EVEN_COL_DIRS[d][0] if x % 2 == 0 else _ODD_COL_DIRS[d][0]),
                    y + (_EVEN_COL_DIRS[d][1] if x % 2 == 0 else _ODD_COL_DIRS[d][1]),
                )
                if (
                    0 <= x + (_EVEN_COL_DIRS[d][0] if x % 2 == 0 else _ODD_COL_DIRS[d][0]) < width
                    and 0 <= y + (_EVEN_COL_DIRS[d][1] if x % 2 == 0 else _ODD_COL_DIRS[d][1]) < height
                )
                else (-1, -1)
                for d in range(6)
            ]
            for y in range(height)
        ]
        for x in range(width)
    ]


def _compute_building_roof_elevations(
    width: int, height: int,
    neighbor_table: list,
    bldg_cf: list[list[int]],
    bldg_elev: list[list[int]],
    bldg_exits: list[list[int]],
) -> list[list[int]]:
    """Compute building-group roof elevations.

    In Java, ``Building.getHeight()`` returns a building-wide constant: all
    hexes in a connected building group share the same height (the max
    ``bldg_elev`` across all hexes in the group).  This function replicates
    that by flood-filling connected building hexes via exit bitmasks and
    setting each hex's roof to the group maximum.

    For non-building hexes, returns 0.
    """
    roof = [[0] * height for _ in range(width)]
    visited = [[False] * height for _ in range(width)]

    for sx in range(width):
        for sy in range(height):
            if visited[sx][sy] or bldg_cf[sx][sy] <= 0:
                continue
            # Flood-fill this building group via exits
            group: list[tuple[int, int]] = []
            max_elev = 0
            stack = [(sx, sy)]
            while stack:
                cx, cy = stack.pop()
                if visited[cx][cy]:
                    continue
                visited[cx][cy] = True
                group.append((cx, cy))
                if bldg_elev[cx][cy] > max_elev:
                    max_elev = bldg_elev[cx][cy]
                # Follow building exits to connected hexes
                exits = bldg_exits[cx][cy]
                for d in range(6):
                    if exits & (1 << d):
                        nx, ny = neighbor_table[cx][cy][d]
                        if nx >= 0 and not visited[nx][ny] and bldg_cf[nx][ny] > 0:
                            # Verify reverse exit exists (bidirectional connection)
                            reverse_d = (d + 3) % 6
                            if bldg_exits[nx][ny] & (1 << reverse_d):
                                stack.append((nx, ny))
            # Set all hexes in the group to the max elevation
            for gx, gy in group:
                roof[gx][gy] = max_elev

    return roof


# Java ``BasementType`` (megamek/common/enums/BasementType.java), by ordinal
# (the value Java writes as the hex's ``BLDG_BASEMENT_TYPE`` terrain level):
# name and depth. UNKNOWN until rolled (``Building.rollBasement``); no
# supported board file sets one.
BASEMENT_UNKNOWN, BASEMENT_NONE = 0, 1
BASEMENT_TWO_DEEP_FEET, BASEMENT_ONE_DEEP_FEET, BASEMENT_ONE_DEEP_NORMAL = 2, 3, 4
BASEMENT_ONE_DEEP_NORMAL_INFANTRY_ONLY, BASEMENT_ONE_DEEP_HEAD, BASEMENT_TWO_DEEP_HEAD = 5, 6, 7
BASEMENT_NAMES = ("UNKNOWN", "NONE", "TWO_DEEP_FEET", "ONE_DEEP_FEET", "ONE_DEEP_NORMAL",
                  "ONE_DEEP_NORMAL_INFANTRY_ONLY", "ONE_DEEP_HEAD", "TWO_DEEP_HEAD")
BASEMENT_DEPTH = (0, 0, 2, 1, 1, 1, 1, 2)


def _building_groups(width: int, height: int, neighbor_table: list,
                     bldg_cf: list[list[int]], bldg_exits: list[list[int]]
                     ) -> tuple[list[list[int]], list[int]]:
    """Java's buildings (``BuildingTerrain`` scans a hex's exits,
    BuildingTerrain.java:138-146): (group id per hex, -1 off a building;
    hexes per group). The connected groups of
    ``_compute_building_roof_elevations``; on City (Downtown) the 27 groups
    are Java's 27 building ids (tests/test_buildings_inside.py)."""
    gid = [[-1] * height for _ in range(width)]
    sizes: list[int] = []
    for sx in range(width):
        for sy in range(height):
            if gid[sx][sy] >= 0 or bldg_cf[sx][sy] <= 0:
                continue
            g = len(sizes)
            n = 0
            stack = [(sx, sy)]
            while stack:
                cx, cy = stack.pop()
                if gid[cx][cy] >= 0:
                    continue
                gid[cx][cy] = g
                n += 1
                exits = bldg_exits[cx][cy]
                for d in range(6):
                    if exits & (1 << d):
                        nx, ny = neighbor_table[cx][cy][d]
                        if (nx >= 0 and gid[nx][ny] < 0 and bldg_cf[nx][ny] > 0
                                and bldg_exits[nx][ny] & (1 << ((d + 3) % 6))):
                            stack.append((nx, ny))
            sizes.append(n)
    return gid, sizes


def _hex_mp_cost(elev_from: int, elev_to: int, terrain_to: int,
                 depth_to: int = 0, on_bridge: bool = False,
                 bldg_type: int = 0, rough_level: int = 1) -> int:
    """Total MP cost to enter a hex from an adjacent hex.

    Returns -1 if the hex is impassable (elevation change > 2).
    Water is passable: depth 1 = +1 MP extra, depth 2+ = +3 MP extra.
    Buildings are passable: extra MP = building type value (Light=1..Hardened=4).
    Rough: +1 MP, ultra-rough (*rough_level* 2) +2 (Terrain.java:556-564).
    If on_bridge=True, the unit walks on the bridge surface (clear terrain cost,
    using bridge elevation for elev diff).
    """
    if abs(elev_to - elev_from) > 2:
        return -1
    cost = 1  # Base
    if not on_bridge:
        if terrain_to == Terrain.WATER:
            if depth_to >= 2:
                cost += 3  # Deep water
            else:
                cost += 1  # Shallow water (depth 1)
        elif terrain_to == Terrain.LIGHT_WOODS:
            cost += 1
        elif terrain_to == Terrain.HEAVY_WOODS:
            cost += 2
        elif terrain_to == Terrain.ROUGH:
            cost += 2 if rough_level == 2 else 1
        elif terrain_to == Terrain.BUILDING and bldg_type > 0:
            # MoveStep.java:2959-2983 — extra MP = building type value
            # Light=1, Medium=2, Heavy=3, Hardened=4
            cost += bldg_type
        elif terrain_to == Terrain.RUBBLE:
            cost += 1  # Java Terrain.java:424 — +1 MP for mechs in rubble
    # Bridge surface is like clear terrain — no extra terrain cost
    cost += abs(elev_to - elev_from)
    return cost


def _build_cost_tables(
    width: int, height: int,
    neighbor_table: list[list[list[tuple[int, int]]]],
    elev: list[list[int]],
    terr: list[list[int]],
    depth: list[list[int]],
    bridge_cf: list[list[int]] | None = None,
    bridge_elev: list[list[int]] | None = None,
    bridge_exits: list[list[int]] | None = None,
    bldg_type: list[list[int]] | None = None,
    bldg_elev: list[list[int]] | None = None,
    rough_level: list[list[int]] | None = None,
) -> tuple[list, list]:
    """Build precomputed MP cost and elevation diff tables.

    mp_cost[x][y][d] = MP cost to enter neighbor in direction d (-1 = impassable, -2 = OOB)
    elev_diff[x][y][d] = abs(elevation diff) to neighbor in direction d (0 if OOB)

    Bridge-aware: if dest hex has a bridge with an exit in the reverse direction,
    treat it as passable clear terrain using bridge surface elevation.
    """
    mp_cost = [[[-2] * 6 for _ in range(height)] for _ in range(width)]
    elev_diff_t = [[[0] * 6 for _ in range(height)] for _ in range(width)]
    for x in range(width):
        for y in range(height):
            for d in range(6):
                nx, ny = neighbor_table[x][y][d]
                if nx < 0:
                    continue  # OOB stays -2
                # Bridge destination: climb mode ON (Java default for Meks)
                # puts the mech on the deck from ANY entry direction — it
                # never wades beneath the bridge.  Exit-matching directions
                # additionally get the pavement-step discount (no terrain
                # cost); non-exit entries still pay the water/terrain cost.
                on_bridge = False
                eff_elev_to = elev[nx][ny]
                if (bridge_cf is not None and bridge_cf[nx][ny] > 0):
                    eff_elev_to = elev[nx][ny] + bridge_elev[nx][ny]
                    # Reverse direction: entering nx,ny from direction d means
                    # the bridge exit at nx,ny must have bit (d+3)%6 set
                    reverse_d = (d + 3) % 6
                    if bridge_exits[nx][ny] & (1 << reverse_d):
                        on_bridge = True
                elif bldg_elev is not None and bldg_elev[nx][ny] > 0:
                    # Building elevation (climb mode ON): entity always on
                    # roof; impassable if elev change > 2
                    eff_elev_to = elev[nx][ny] + bldg_elev[nx][ny]
                elif terr[nx][ny] == Terrain.WATER:
                    # Water entity elevation: mech descends to bottom
                    eff_elev_to = elev[nx][ny] - depth[nx][ny]
                # Source elevation: bridge deck if standing on a bridge hex
                # (climb mode ON — leaving in any direction starts from deck)
                eff_elev_from = elev[x][y]
                if bridge_cf is not None and bridge_cf[x][y] > 0:
                    eff_elev_from = elev[x][y] + bridge_elev[x][y]
                elif bldg_elev is not None and bldg_elev[x][y] > 0:
                    eff_elev_from = elev[x][y] + bldg_elev[x][y]
                elif terr[x][y] == Terrain.WATER:
                    eff_elev_from = elev[x][y] - depth[x][y]
                bt = 0  # Climb mode ON: no building type surcharge
                mp_cost[x][y][d] = _hex_mp_cost(
                    eff_elev_from, eff_elev_to, terr[nx][ny],
                    depth[nx][ny], on_bridge=on_bridge,
                    bldg_type=bt,
                    rough_level=rough_level[nx][ny] if rough_level is not None else 1)
                elev_diff_t[x][y][d] = abs(eff_elev_to - eff_elev_from)
    return mp_cost, elev_diff_t


def _to_cube(x: int, y: int) -> tuple[int, int, int]:
    """Convert odd-q offset coordinates to cube coordinates."""
    q = x
    r = y - (x - (x & 1)) // 2
    s = -q - r
    return q, r, s


def _build_dist_bearing_tables(
    width: int, height: int,
) -> tuple[list[int], list[float]]:
    """Precompute hex distance and bearing for all hex pairs.

    Returns flat arrays indexed by ``(y1 * W + x1) * (W * H) + y2 * W + x2``.
    """
    size = width * height
    dist = [0] * (size * size)
    bearing = [0.0] * (size * size)
    sqrt3 = math.sqrt(3)
    for y1 in range(height):
        for x1 in range(width):
            idx1 = (y1 * width + x1) * size
            q1, r1, s1 = _to_cube(x1, y1)
            px1 = 1.5 * q1
            py1 = sqrt3 * (r1 + q1 / 2.0)
            for y2 in range(height):
                for x2 in range(width):
                    flat = idx1 + y2 * width + x2
                    q2, r2, s2 = _to_cube(x2, y2)
                    dist[flat] = (abs(q1 - q2) + abs(r1 - r2) + abs(s1 - s2)) // 2
                    if x1 == x2 and y1 == y2:
                        bearing[flat] = 0.0
                    else:
                        px2 = 1.5 * q2
                        py2 = sqrt3 * (r2 + q2 / 2.0)
                        bearing[flat] = math.degrees(
                            math.atan2(px2 - px1, -(py2 - py1))
                        ) % 360
    return dist, bearing


class Board:
    """Static hex board with terrain and elevation.

    Precomputes neighbor, MP cost, and elevation diff tables on construction.
    """

    def __init__(self, width: int, height: int,
                 hexes: dict[tuple[int, int], HexData]) -> None:
        self.width = width
        self.height = height
        self._hexes = hexes
        # Flat array access for hot paths (avoids dict lookup + tuple key)
        self._elev = [[0] * height for _ in range(width)]
        self._terr = [[int(Terrain.CLEAR)] * height for _ in range(width)]
        self._depth = [[0] * height for _ in range(width)]
        self._bridge_cf = [[0] * height for _ in range(width)]
        self._bridge_elev = [[0] * height for _ in range(width)]
        self._bridge_exits = [[0] * height for _ in range(width)]
        self._bldg_cf = [[0] * height for _ in range(width)]
        self._bldg_elev = [[0] * height for _ in range(width)]
        self._bldg_type = [[0] * height for _ in range(width)]
        self._bldg_exits = [[0] * height for _ in range(width)]
        self._rough_level = [[0] * height for _ in range(width)]
        self._paved = [[False] * height for _ in range(width)]
        for (x, y), hd in self._hexes.items():
            self._elev[x][y] = hd.elevation
            self._terr[x][y] = int(hd.terrain)
            self._depth[x][y] = hd.depth
            self._bridge_cf[x][y] = hd.bridge_cf
            self._bridge_elev[x][y] = hd.bridge_elev
            self._bridge_exits[x][y] = hd.bridge_exits
            self._bldg_cf[x][y] = hd.bldg_cf
            self._bldg_elev[x][y] = hd.bldg_elev
            self._bldg_type[x][y] = hd.bldg_type
            self._bldg_exits[x][y] = hd.bldg_exits
            self._rough_level[x][y] = hd.rough_level
            self._paved[x][y] = bool(hd.paved)

        # Fast flag: can any hex be pavement (Board.has_pavement)? Fixed at
        # load: a bridge that later collapses leaves the flag set.
        self.has_any_pavement = any(
            self._paved[x][y] or self._bridge_cf[x][y] > 0
            for x in range(width) for y in range(height)
        )

        # Fast flag: does this board have any buildings?
        self.has_any_building = any(
            self._bldg_cf[x][y] > 0
            for x in range(width) for y in range(height)
        )

        # Precomputed tables (formerly module-level globals)
        self.neighbor_table = _build_neighbor_table(width, height)

        # Building-group roof elevation: Java's Building.getHeight() returns a
        # building-wide constant (the same for all hexes in a connected building
        # group).  When hexes in the same building have different bldg_elev
        # values, the entity's elevation is the building-wide height (max
        # bldg_elev across connected hexes), not the per-hex value.  This
        # affects jump altitude calculations.
        self._bldg_roof = _compute_building_roof_elevations(
            width, height, self.neighbor_table,
            self._bldg_cf, self._bldg_elev, self._bldg_exits,
        )
        # Building state beyond the current CF (buildings step B2): the CF at
        # the start of the phase (Java ``Building.getPhaseCF``; ``begin_phase``),
        # the basement type per hex (``BASEMENT_*``; rolled on a unit's first
        # entry below the roof) and whether it collapsed, Java's buildings
        # (``_building_groups``) with their collapsed-hex counts
        # (``Building.getCollapsedHexCount``).
        self._bldg_phase_cf = [col[:] for col in self._bldg_cf]
        self._bldg_basement = [[BASEMENT_UNKNOWN] * height for _ in range(width)]
        self._bldg_basement_collapsed = [[False] * height for _ in range(width)]
        self._bldg_group, self._bldg_group_size = _building_groups(
            width, height, self.neighbor_table, self._bldg_cf, self._bldg_exits)
        self._bldg_group_collapsed = [0] * len(self._bldg_group_size)
        self.mp_cost_table, self.elev_diff_table = _build_cost_tables(
            width, height, self.neighbor_table, self._elev, self._terr,
            self._depth, self._bridge_cf, self._bridge_elev,
            self._bridge_exits, self._bldg_type, self._bldg_elev,
            self._rough_level,
        )
        # Precomputed distance and bearing for all hex pairs (O(1) lookup)
        self._wh = width * height
        self._dist_table, self._bearing_table = _build_dist_bearing_tables(
            width, height,
        )
        # Generation counter: incremented on any terrain mutation (collapse).
        # Used by Game to detect when LOS table needs recomputation.
        self._terrain_generation: int = 0

    @classmethod
    def from_embedded(cls, name: str = "Woodland") -> Board:
        """Load a board from embedded data by name."""
        if name == "Woodland":
            return cls(WIDTH, HEIGHT, _parse_board_data(_BOARD_DATA))
        raise ValueError(f"Unknown embedded board: {name!r}")

    @classmethod
    def from_file(cls, path: str | Path) -> Board:
        """Load a board from a MegaMek .board file.

        Format: header lines (size W H), then hex lines (hex XXYY elev "terrain").
        """
        path = Path(path)
        width = 0
        height = 0
        hexes: dict[tuple[int, int], HexData] = {}
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                if line.startswith("size "):
                    parts = line.split()
                    width = int(parts[1])
                    height = int(parts[2])
                elif line.startswith("hex "):
                    parts = line.split(None, 3)
                    hex_id = parts[1]
                    elev = int(parts[2])
                    terrain_str = parts[3] if len(parts) > 3 else ""
                    # Strip quotes
                    terrain_str = terrain_str.strip('"')
                    col = int(hex_id[:2]) - 1
                    row = int(hex_id[2:]) - 1
                    b_cf, b_elev, b_exits = _parse_bridge(terrain_str)
                    bl_cf, bl_elev, bl_type, bl_exits = _parse_building(terrain_str)
                    hexes[(col, row)] = HexData(elev, _parse_terrain(terrain_str),
                                                _parse_water_depth(terrain_str),
                                                b_cf, b_elev, b_exits,
                                                bl_cf, bl_elev, bl_type, bl_exits,
                                                _parse_rough_level(terrain_str),
                                                _parse_paved(terrain_str))
        if width == 0 or height == 0:
            raise ValueError(f"Board file {path} missing 'size W H' header")
        return cls(width, height, hexes)

    def neighbor(self, x: int, y: int, direction: int) -> tuple[int, int]:
        """Get the neighbor hex in the given direction (0-5).

        Returns (-1, -1) for out-of-bounds neighbors.
        """
        return self.neighbor_table[x][y][direction]

    def neighbors(self, x: int, y: int) -> list[tuple[int, int]]:
        """Get all valid neighbor hexes."""
        row = self.neighbor_table[x][y]
        return [nb for nb in row if nb[0] >= 0]

    def neighbors_with_dir(self, x: int, y: int) -> list[tuple[int, int, int]]:
        """Get all valid neighbor hexes with their direction."""
        row = self.neighbor_table[x][y]
        return [(nb[0], nb[1], d) for d, nb in enumerate(row) if nb[0] >= 0]

    def get(self, x: int, y: int) -> HexData:
        return self._hexes.get((x, y), HexData(0, Terrain.CLEAR))

    def in_bounds(self, x: int, y: int) -> bool:
        return 0 <= x < self.width and 0 <= y < self.height

    def elevation(self, x: int, y: int) -> int:
        return self._elev[x][y]

    def terrain(self, x: int, y: int) -> Terrain:
        return self._terr[x][y]

    def water_depth(self, x: int, y: int) -> int:
        """Water depth at this hex (0 for non-water)."""
        return self._depth[x][y]

    def has_bridge(self, x: int, y: int) -> bool:
        """Check if hex has an intact bridge."""
        return self._bridge_cf[x][y] > 0

    def bridge_cf(self, x: int, y: int) -> int:
        return self._bridge_cf[x][y]

    def bridge_elev(self, x: int, y: int) -> int:
        return self._bridge_elev[x][y]

    def bridge_exits(self, x: int, y: int) -> int:
        return self._bridge_exits[x][y]

    def has_building(self, x: int, y: int) -> bool:
        """Check if hex has a building."""
        return self._bldg_cf[x][y] > 0

    def building_cf(self, x: int, y: int) -> int:
        return self._bldg_cf[x][y]

    def building_elev(self, x: int, y: int) -> int:
        return self._bldg_elev[x][y]

    def building_type(self, x: int, y: int) -> int:
        return self._bldg_type[x][y]

    def building_exits(self, x: int, y: int) -> int:
        return self._bldg_exits[x][y]

    def has_pavement(self, x: int, y: int) -> bool:
        """Java ``Hex.hasPavement`` (Hex.java:511-517): pavement terrain, a
        bridge (while it stands) or a paved road."""
        return self._paved[x][y] or self._bridge_cf[x][y] > 0

    def collapse_bridge(self, x: int, y: int) -> None:
        """Remove bridge from hex and rebuild cost tables for affected hexes."""
        self._bridge_cf[x][y] = 0
        self._bridge_elev[x][y] = 0
        self._bridge_exits[x][y] = 0
        self._terrain_generation += 1
        # Rebuild cost/elev_diff entries for this hex and its neighbors
        self._rebuild_cost_entries(x, y)
        for d in range(6):
            nx, ny = self.neighbor_table[x][y][d]
            if nx >= 0:
                self._rebuild_cost_entries(nx, ny)

    def damage_building(self, x: int, y: int, damage: int, collapse: bool = True) -> bool:
        """Reduce building CF by *damage*. Returns True if building collapsed.
        *collapse* False: only the CF (Java ``damageBuilding``, which neither
        damages the units inside nor checks for a collapse); the caller
        collapses the hex (``Game._check_for_collapse``)."""
        old_cf = self._bldg_cf[x][y]
        if old_cf <= 0:
            return False
        new_cf = max(0, old_cf - damage)
        self._bldg_cf[x][y] = new_cf
        if new_cf <= 0 and collapse:
            return self.collapse_building(x, y)
        return False

    def begin_phase(self) -> None:
        """The phase CF of every building hex is its current CF (Java
        ``applyBuildingDamage`` at every phase end, TWGameManager.java:
        27826-27856, sets ``phaseCF = currentCF``; the sim applies building
        damage at once, so at a phase start the two agree)."""
        for col_p, col_c in zip(self._bldg_phase_cf, self._bldg_cf):
            col_p[:] = col_c

    def basement_depth(self, x: int, y: int) -> int:
        """Depth of the hex's basement once rolled (the hidden part of Java's
        ``Hex.depth(true)``, Hex.java:396-412: 0 while UNKNOWN)."""
        return BASEMENT_DEPTH[self._bldg_basement[x][y]]

    def has_basement_terrain(self, x: int, y: int) -> bool:
        """Does the hex carry Java's ``BLDG_BASEMENT_TYPE`` terrain (added when
        the basement is rolled, BuildingTerrain.java:271-283; removed with the
        building, Board.java:1514-1520)?"""
        return self._bldg_cf[x][y] > 0 and self._bldg_basement[x][y] != BASEMENT_UNKNOWN

    def collapse_building(self, x: int, y: int) -> bool:
        """Remove building from hex and rebuild cost tables for affected hexes."""
        g = self._bldg_group[x][y]
        if g >= 0:
            # Building.removeHex (Building.java:560-565): one more collapsed
            # hex of its building, and the hex is no longer one of its hexes
            self._bldg_group_collapsed[g] += 1
            self._bldg_group = [col[:] for col in self._bldg_group]
            self._bldg_group[x][y] = -1
        self._bldg_phase_cf[x][y] = 0
        self._bldg_basement[x][y] = BASEMENT_UNKNOWN
        self._bldg_basement_collapsed[x][y] = False
        self._bldg_cf[x][y] = 0
        self._bldg_elev[x][y] = 0
        self._bldg_type[x][y] = 0
        self._bldg_exits[x][y] = 0
        self._bldg_roof[x][y] = 0
        self._terr[x][y] = int(Terrain.RUBBLE)
        self._terrain_generation += 1
        self._rebuild_cost_entries(x, y)
        for d in range(6):
            nx, ny = self.neighbor_table[x][y][d]
            if nx >= 0:
                self._rebuild_cost_entries(nx, ny)
        return True

    def _rebuild_cost_entries(self, x: int, y: int) -> None:
        """Rebuild mp_cost_table and elev_diff_table for hex (x, y) in all directions."""
        for d in range(6):
            nx, ny = self.neighbor_table[x][y][d]
            if nx < 0:
                continue
            # Bridge destination: climb mode ON — mech lands on the deck from
            # ANY entry direction; exit-matching entries get the pavement
            # discount (no terrain cost).  See _build_cost_tables.
            on_bridge = False
            eff_elev_to = self._elev[nx][ny]
            if self._bridge_cf[nx][ny] > 0:
                eff_elev_to = self._elev[nx][ny] + self._bridge_elev[nx][ny]
                reverse_d = (d + 3) % 6
                if self._bridge_exits[nx][ny] & (1 << reverse_d):
                    on_bridge = True
            elif self._bldg_elev[nx][ny] > 0:
                # Building elevation (climb mode ON): entity always on roof
                eff_elev_to = self._elev[nx][ny] + self._bldg_elev[nx][ny]
            elif self._terr[nx][ny] == Terrain.WATER:
                # Water entity elevation: mech descends to bottom
                eff_elev_to = self._elev[nx][ny] - self._depth[nx][ny]
            # Source elevation: bridge deck if standing on a bridge hex
            eff_elev_from = self._elev[x][y]
            if self._bridge_cf[x][y] > 0:
                eff_elev_from = self._elev[x][y] + self._bridge_elev[x][y]
            elif self._bldg_elev[x][y] > 0:
                eff_elev_from = self._elev[x][y] + self._bldg_elev[x][y]
            elif self._terr[x][y] == Terrain.WATER:
                eff_elev_from = self._elev[x][y] - self._depth[x][y]
            bt = 0  # Climb mode ON: no building type surcharge
            self.mp_cost_table[x][y][d] = _hex_mp_cost(
                eff_elev_from, eff_elev_to, self._terr[nx][ny],
                self._depth[nx][ny], on_bridge=on_bridge,
                bldg_type=bt, rough_level=self._rough_level[nx][ny])
            self.elev_diff_table[x][y][d] = abs(eff_elev_to - eff_elev_from)

    def on_bridge_deck(self, x: int, y: int) -> bool:
        """True if a mech standing at hex (x, y) is on a bridge deck.

        Climb mode is always ON for Meks (Java default), so entering a
        bridge hex from ANY direction puts the mech on the deck — it never
        wades beneath the bridge.  On the deck there is no water run
        prohibition (MoveStep.java's ``BRIDGE_ELEV == elevation``
        exemption) and no water-entry PSR (``Entity.checkWaterMove``).
        Exit directions only govern the pavement-step MP discount.
        """
        return self._bridge_cf[x][y] > 0

    def movement_cost(self, x: int, y: int) -> int:
        """Extra MP cost for terrain in this hex (added to base cost of 1)."""
        t = self.terrain(x, y)
        if t == Terrain.WATER:
            d = self._depth[x][y]
            return 3 if d >= 2 else 1
        elif t == Terrain.LIGHT_WOODS:
            return 1
        elif t == Terrain.HEAVY_WOODS:
            return 2
        elif t == Terrain.ROUGH:
            return 2 if self._rough_level[x][y] == 2 else 1
        elif t == Terrain.RUBBLE:
            return 1
        elif t == Terrain.BUILDING:
            return 0  # Climb mode ON: entity on roof, no type surcharge
        return 0

    def is_passable(self, x: int, y: int) -> bool:
        """Check if a ground mech can enter this hex."""
        return True  # All terrain types are passable (buildings since v2)

    def hex_distance(self, x1: int, y1: int, x2: int, y2: int) -> int:
        """O(1) hex distance lookup from precomputed table."""
        return self._dist_table[
            (y1 * self.width + x1) * self._wh + y2 * self.width + x2
        ]

    def hex_bearing(self, x1: int, y1: int, x2: int, y2: int) -> float:
        """O(1) hex bearing lookup from precomputed table."""
        return self._bearing_table[
            (y1 * self.width + x1) * self._wh + y2 * self.width + x2
        ]

    def compute_path_costs(self, path: tuple | list,
                           start_x: int, start_y: int) -> list[int]:
        """Compute per-step MP costs for a hex path.

        Given a sequence of (x, y) intermediate hexes (as stored in move dicts),
        returns a list of MP costs, one per step.  Uses the precomputed
        mp_cost_table to find the direction from each hex to the next.
        """
        if not path:
            return []
        costs: list[int] = []
        px, py = start_x, start_y
        for hx, hy in path:
            # Find direction from previous hex to this one
            cost = -1
            for d in range(6):
                nx, ny = self.neighbor_table[px][py][d]
                if nx == hx and ny == hy:
                    cost = self.mp_cost_table[px][py][d]
                    break
            costs.append(max(cost, 1))  # fallback 1 if not found (shouldn't happen)
            px, py = hx, hy
        return costs

    def snapshot(self) -> Board:
        """Create a mutable copy of this board for per-game isolation.

        Shares immutable data (neighbor_table, _hexes) but copies all mutable
        arrays so that terrain mutations (building collapse) don't leak between
        games.  Cost: ~0.08ms for a 16x17 board.
        """
        b = Board.__new__(Board)
        b.width = self.width
        b.height = self.height
        b._hexes = self._hexes  # read-only reference data
        b.neighbor_table = self.neighbor_table  # topology never changes
        b._wh = self._wh
        b._dist_table = self._dist_table      # immutable, shared
        b._bearing_table = self._bearing_table  # immutable, shared
        # Copy 10 mutable 2D arrays
        b._elev = [col[:] for col in self._elev]
        b._terr = [col[:] for col in self._terr]
        b._depth = [col[:] for col in self._depth]
        b._bridge_cf = [col[:] for col in self._bridge_cf]
        b._bridge_elev = [col[:] for col in self._bridge_elev]
        b._bridge_exits = [col[:] for col in self._bridge_exits]
        b._bldg_cf = [col[:] for col in self._bldg_cf]
        b._bldg_elev = [col[:] for col in self._bldg_elev]
        b._bldg_type = [col[:] for col in self._bldg_type]
        b._bldg_exits = [col[:] for col in self._bldg_exits]
        b._bldg_roof = [col[:] for col in self._bldg_roof]
        b._bldg_phase_cf = [col[:] for col in self._bldg_phase_cf]
        b._bldg_basement = [col[:] for col in self._bldg_basement]
        b._bldg_basement_collapsed = [col[:] for col in self._bldg_basement_collapsed]
        b._bldg_group = self._bldg_group        # copied on write (collapse_building)
        b._bldg_group_size = self._bldg_group_size
        b._bldg_group_collapsed = self._bldg_group_collapsed[:]
        b._rough_level = self._rough_level  # never changes (a collapse leaves rubble)
        b._paved = self._paved              # never changes
        b.has_any_pavement = self.has_any_pavement
        # Copy 3D cost tables
        b.mp_cost_table = [[row[:] for row in col] for col in self.mp_cost_table]
        b.elev_diff_table = [[row[:] for row in col] for col in self.elev_diff_table]
        b._terrain_generation = 0
        b.has_any_building = self.has_any_building
        return b

    def to_obs_hexes(self) -> list[dict]:
        """Produce hex list matching Java's ObservationBuilder format.

        Reads from mutable arrays (not _hexes) so that terrain changes
        (building collapse → rubble) are reflected in observations.
        """
        result = []
        for y in range(self.height):
            for x in range(self.width):
                t = self._terr[x][y]
                terrain_str = ""
                if t == Terrain.LIGHT_WOODS:
                    terrain_str = "Light Woods"
                elif t == Terrain.HEAVY_WOODS:
                    terrain_str = "Heavy Woods"
                elif t == Terrain.WATER:
                    terrain_str = "Water"
                elif t == Terrain.ROUGH:
                    terrain_str = "Rough"
                elif t == Terrain.BUILDING:
                    terrain_str = "Building"
                elif t == Terrain.ROAD:
                    terrain_str = "Road"
                elif t == Terrain.RUBBLE:
                    terrain_str = "Rubble"
                hex_dict: dict = {
                    "x": x,
                    "y": y,
                    "elevation": self._elev[x][y],
                    "terrain": terrain_str,
                }
                if self._depth[x][y] > 0:
                    hex_dict["depth"] = self._depth[x][y]
                if self._bridge_cf[x][y] > 0:
                    hex_dict["bridge"] = True
                    hex_dict["bridge_cf"] = self._bridge_cf[x][y]
                if self._bldg_cf[x][y] > 0:
                    hex_dict["bldg_elev"] = self._bldg_elev[x][y]
                    hex_dict["bldg_type"] = self._bldg_type[x][y]
                result.append(hex_dict)
        return result


# Raw board data extracted from Map Set 6/16x17 Woodland.board
# Format per line: XXYY elevation "terrain"
_BOARD_DATA = """\
0101 0 ""
0201 0 ""
0301 0 ""
0401 0 ""
0501 0 ""
0601 0 ""
0701 0 ""
0801 0 ""
0901 0 ""
1001 0 "woods:1;foliage_elev:2"
1101 0 ""
1201 0 ""
1301 0 ""
1401 0 ""
1501 0 ""
1601 0 ""
0102 0 ""
0202 0 ""
0302 0 ""
0402 0 "woods:1;foliage_elev:2"
0502 0 "woods:1;foliage_elev:2"
0602 0 ""
0702 0 ""
0802 0 ""
0902 0 ""
1002 0 ""
1102 0 "woods:1;foliage_elev:2"
1202 0 "woods:1;foliage_elev:2"
1302 0 ""
1402 0 ""
1502 0 ""
1602 0 ""
0103 0 "woods:1;foliage_elev:2"
0203 0 "woods:1;foliage_elev:2"
0303 0 "woods:2;foliage_elev:2"
0403 1 "woods:2;foliage_elev:2"
0503 1 "woods:1;foliage_elev:2"
0603 1 ""
0703 0 ""
0803 0 ""
0903 0 ""
1003 0 ""
1103 0 "woods:1;foliage_elev:2"
1203 0 "woods:1;foliage_elev:2"
1303 0 ""
1403 0 ""
1503 0 ""
1603 0 ""
0104 0 ""
0204 0 "woods:1;foliage_elev:2"
0304 0 "woods:1;foliage_elev:2"
0404 1 "woods:1;foliage_elev:2"
0504 1 ""
0604 2 ""
0704 1 ""
0804 1 ""
0904 0 ""
1004 0 ""
1104 0 ""
1204 0 ""
1304 0 ""
1404 0 ""
1504 0 ""
1604 0 ""
0105 0 ""
0205 0 "woods:1;foliage_elev:2"
0305 0 "woods:1;foliage_elev:2"
0405 1 ""
0505 2 ""
0605 3 ""
0705 2 ""
0805 1 "woods:1;foliage_elev:2"
0905 0 ""
1005 0 ""
1105 0 ""
1205 0 "woods:1;foliage_elev:2"
1305 0 "woods:1;foliage_elev:2"
1405 0 "woods:1;foliage_elev:2"
1505 0 ""
1605 0 ""
0106 0 "woods:1;foliage_elev:2"
0206 0 "woods:1;foliage_elev:2"
0306 0 ""
0406 1 ""
0506 2 ""
0606 2 "woods:1;foliage_elev:2"
0706 2 "woods:2;foliage_elev:2"
0806 1 "woods:1;foliage_elev:2"
0906 0 "woods:1;foliage_elev:2"
1006 0 ""
1106 0 ""
1206 0 ""
1306 0 ""
1406 0 ""
1506 0 ""
1606 0 ""
0107 0 ""
0207 0 ""
0307 1 ""
0407 1 ""
0507 1 ""
0607 1 ""
0707 1 "woods:1;foliage_elev:2"
0807 0 "woods:1;foliage_elev:2"
0907 0 ""
1007 0 ""
1107 0 ""
1207 0 "woods:2;foliage_elev:2"
1307 0 ""
1407 0 ""
1507 0 ""
1607 0 ""
0108 0 ""
0208 0 ""
0308 1 ""
0408 0 ""
0508 0 ""
0608 0 "woods:1;foliage_elev:2"
0708 0 "woods:1;foliage_elev:2"
0808 0 ""
0908 0 ""
1008 0 ""
1108 0 "woods:1;foliage_elev:2"
1208 1 "woods:1;foliage_elev:2"
1308 1 ""
1408 1 ""
1508 0 ""
1608 0 ""
0109 0 ""
0209 0 ""
0309 0 ""
0409 0 ""
0509 0 ""
0609 0 ""
0709 0 "woods:1;foliage_elev:2"
0809 0 ""
0909 0 ""
1009 0 ""
1109 0 ""
1209 0 ""
1309 1 ""
1409 1 ""
1509 1 ""
1609 0 ""
0110 0 ""
0210 0 "woods:1;foliage_elev:2"
0310 0 ""
0410 0 ""
0510 0 ""
0610 0 ""
0710 0 ""
0810 0 ""
0910 0 ""
1010 0 "woods:1;foliage_elev:2"
1110 0 ""
1210 0 ""
1310 0 ""
1410 0 ""
1510 1 ""
1610 0 ""
0111 0 ""
0211 0 ""
0311 0 "woods:1;foliage_elev:2"
0411 0 "woods:1;foliage_elev:2"
0511 0 ""
0611 1 ""
0711 1 ""
0811 1 ""
0911 0 ""
1011 0 "woods:2;foliage_elev:2"
1111 0 "woods:1;foliage_elev:2"
1211 0 "woods:1;foliage_elev:2"
1311 0 ""
1411 0 ""
1511 0 ""
1611 0 ""
0112 0 ""
0212 0 ""
0312 0 "woods:1;foliage_elev:2"
0412 0 "woods:1;foliage_elev:2"
0512 0 "woods:1;foliage_elev:2"
0612 1 ""
0712 1 ""
0812 2 ""
0912 1 ""
1012 0 "woods:1;foliage_elev:2"
1112 0 "woods:1;foliage_elev:2"
1212 0 ""
1312 0 "woods:1;foliage_elev:2"
1412 0 ""
1512 0 ""
1612 0 ""
0113 0 ""
0213 0 ""
0313 0 "woods:1;foliage_elev:2"
0413 1 "woods:2;foliage_elev:2"
0513 1 "woods:1;foliage_elev:2"
0613 2 ""
0713 2 ""
0813 1 ""
0913 1 "woods:1;foliage_elev:2"
1013 0 "woods:1;foliage_elev:2"
1113 0 ""
1213 0 ""
1313 0 ""
1413 0 ""
1513 0 ""
1613 0 ""
0114 0 ""
0214 0 ""
0314 0 "woods:1;foliage_elev:2"
0414 1 "woods:1;foliage_elev:2"
0514 2 "woods:1;foliage_elev:2"
0614 1 ""
0714 1 ""
0814 0 ""
0914 0 ""
1014 0 ""
1114 0 ""
1214 0 ""
1314 0 ""
1414 0 ""
1514 0 ""
1614 0 ""
0115 0 ""
0215 0 ""
0315 0 ""
0415 0 ""
0515 1 ""
0615 0 ""
0715 0 ""
0815 0 ""
0915 0 ""
1015 0 ""
1115 0 ""
1215 0 "woods:1;foliage_elev:2"
1315 0 ""
1415 0 "woods:1;foliage_elev:2"
1515 0 ""
1615 0 ""
0116 0 ""
0216 0 ""
0316 0 ""
0416 0 ""
0516 0 ""
0616 0 ""
0716 0 ""
0816 0 ""
0916 0 ""
1016 0 "woods:1;foliage_elev:2"
1116 0 "woods:1;foliage_elev:2"
1216 0 "woods:1;foliage_elev:2"
1316 0 "woods:2;foliage_elev:2"
1416 0 ""
1516 0 ""
1616 0 ""
0117 0 ""
0217 0 ""
0317 0 ""
0417 0 ""
0517 0 ""
0617 0 ""
0717 0 ""
0817 0 ""
0917 0 ""
1017 0 ""
1117 0 ""
1217 0 ""
1317 0 ""
1417 0 ""
1517 0 ""
1617 0 ""
"""


# Module-level singleton — backward compatibility.
# Code should prefer passing Board instances explicitly.
BOARD = Board.from_embedded("Woodland")

# Backward-compat module-level aliases (delegate to BOARD singleton).
# New code should use board.neighbor_table / board.neighbor() directly.
_NEIGHBOR_TABLE = BOARD.neighbor_table


def neighbor(x: int, y: int, direction: int) -> tuple[int, int]:
    """Get the neighbor hex in the given direction (0-5).

    Returns (-1, -1) for out-of-bounds neighbors.
    Backward-compat wrapper — prefer board.neighbor() on a Board instance.
    """
    return _NEIGHBOR_TABLE[x][y][direction]


def neighbors(x: int, y: int) -> list[tuple[int, int]]:
    """Get all valid neighbor hexes.

    Backward-compat wrapper — prefer board.neighbors() on a Board instance.
    """
    row = _NEIGHBOR_TABLE[x][y]
    return [nb for nb in row if nb[0] >= 0]


def neighbors_with_dir(x: int, y: int) -> list[tuple[int, int, int]]:
    """Get all valid neighbor hexes with their direction.

    Backward-compat wrapper — prefer board.neighbors_with_dir() on a Board instance.
    """
    row = _NEIGHBOR_TABLE[x][y]
    return [(nb[0], nb[1], d) for d, nb in enumerate(row) if nb[0] >= 0]
