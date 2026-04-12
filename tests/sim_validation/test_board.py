"""Tier 1: Board terrain and elevation comparison."""

from __future__ import annotations

from dataclasses import dataclass, field

from megamek_gym.sim.board import BOARD, Board, Terrain


@dataclass
class BoardValidationResult:
    total_hexes: int = 0
    elevation_mismatches: list[str] = field(default_factory=list)
    terrain_mismatches: list[str] = field(default_factory=list)
    dimension_mismatch: str | None = None

    @property
    def passed(self) -> bool:
        return (not self.elevation_mismatches
                and not self.terrain_mismatches
                and self.dimension_mismatch is None)


def _java_terrain_to_sim(terrain_str: str) -> int:
    """Map Java terrain string to sim terrain int value.

    Java sends terrain as "Level: N  Features: Light Woods; foliage_elev(2, 0); "
    Returns int matching Terrain enum values (board stores terrain as int).
    """
    if not terrain_str:
        return int(Terrain.CLEAR)
    ts = terrain_str.lower()
    if "heavy woods" in ts:
        return int(Terrain.HEAVY_WOODS)
    if "light woods" in ts:
        return int(Terrain.LIGHT_WOODS)
    if "water" in ts:
        return int(Terrain.WATER)
    if "rough" in ts:
        return int(Terrain.ROUGH)
    if "building" in ts:
        return int(Terrain.BUILDING)
    if "road" in ts:
        return int(Terrain.ROAD)
    if "rubble" in ts:
        return int(Terrain.RUBBLE)
    return int(Terrain.CLEAR)


def validate_board(java_obs: dict,
                   board: Board | None = None) -> BoardValidationResult:
    """Compare Python sim board against Java board from first observation."""
    if board is None:
        board = BOARD

    result = BoardValidationResult()

    board_data = java_obs.get("board", {})
    java_width = board_data.get("width", 0)
    java_height = board_data.get("height", 0)

    if java_width != board.width or java_height != board.height:
        result.dimension_mismatch = (
            f"sim=({board.width}x{board.height}) java=({java_width}x{java_height})"
        )
        return result

    java_hexes = board_data.get("hexes", [])
    result.total_hexes = len(java_hexes)

    for jh in java_hexes:
        x = jh.get("x", -1)
        y = jh.get("y", -1)
        if x < 0 or y < 0:
            continue

        # Elevation
        java_elev = jh.get("elevation", 0)
        sim_elev = board.elevation(x, y)
        if java_elev != sim_elev:
            result.elevation_mismatches.append(
                f"({x},{y}): sim={sim_elev} java={java_elev}"
            )

        # Terrain
        java_terrain_str = jh.get("terrain", "")
        java_terrain = _java_terrain_to_sim(java_terrain_str)
        sim_terrain = board.terrain(x, y)
        if java_terrain != sim_terrain:
            sim_name = Terrain(sim_terrain).name if sim_terrain in Terrain._value2member_map_ else str(sim_terrain)
            java_name = Terrain(java_terrain).name if java_terrain in Terrain._value2member_map_ else str(java_terrain)
            result.terrain_mismatches.append(
                f"({x},{y}): sim={sim_name} java={java_name} "
                f"(raw='{java_terrain_str}')"
            )

    return result
