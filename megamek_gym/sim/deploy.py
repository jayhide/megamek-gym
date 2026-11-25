"""Deployment zones of the sim env, and the opponent start hexes cut out of them.

``base_zones`` is the plain rule (the two edge strips of the board, no water or
building hexes).  ``MegaMekSimEnv`` then drops hexes a unit can never leave
(``movement.connected_deploy_hexes``) and, by default, the opponent start hexes
listed in ``passive_opponent_starts.json``: hexes from which the sim's Princess
never comes to the fight.

That file is a measurement, not a hand-picked list.  Criterion (per board, unit
and start hex; ``tools/analysis/princess_start_hexes.py``): the unit is played
by Princess from the hex against a copy of itself that stands still on each of
K hexes spread over the opposite zone, 40 rounds; the hex is *passive* when in
at least half of those games the two units never have line of sight to each
other at a firing phase.  A normal start brings her into sight within a few
rounds in every game; from a passive one she walks to a parking hex (or does not
move at all) and stays out of sight for the whole game.  User decision
2026-11-25 (docs/experiments/2026-11-25-passive-opponent-starts.md).
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from megamek_gym.sim.board import Board, Terrain

PASSIVE_STARTS_FILE = Path(__file__).with_name("passive_opponent_starts.json")


def base_zones(board: Board, width: int, height: int,
               axis: str = "ns") -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """The two deployment strips (zone A: north / west, zone B: south / east).

    Depth ``max(2, size // 6)`` rows (``ns``) or columns (``ew``); water and
    building hexes are left out.  Order is fixed (seeded deployments index it).
    """
    def ok(x: int, y: int) -> bool:
        return board.get(x, y).terrain not in (Terrain.WATER, Terrain.BUILDING)

    if axis == "ew":
        depth = max(2, width // 6)
        zone_a = [(x, y) for x in range(depth) for y in range(height) if ok(x, y)]
        zone_b = [(x, y) for x in range(width - depth, width) for y in range(height) if ok(x, y)]
    else:
        depth = max(2, height // 6)
        zone_a = [(x, y) for x in range(width) for y in range(depth) if ok(x, y)]
        zone_b = [(x, y) for x in range(width) for y in range(height - depth, height) if ok(x, y)]
    return zone_a, zone_b


@lru_cache(maxsize=1)
def _passive_table() -> dict:
    if not PASSIVE_STARTS_FILE.exists():
        return {}
    with open(PASSIVE_STARTS_FILE) as f:
        return json.load(f).get("boards", {})


def passive_opponent_starts(board_name: str, unit_name: str) -> frozenset[tuple[int, int]]:
    """Start hexes from which Princess, playing *unit_name* on *board_name*, never
    comes to the fight (measured; empty for a board or unit that was not measured)."""
    hexes = _passive_table().get(board_name, {}).get(unit_name, [])
    return frozenset((int(x), int(y)) for x, y in hexes)


def drop_passive_starts(zone: list[tuple[int, int]], board_name: str,
                        opponent_units: list[str]) -> list[tuple[int, int]]:
    """*zone* without the passive start hexes of any of *opponent_units*.

    Keeps the order of the remaining hexes.  Falls back to the unfiltered zone
    if the filter would leave fewer hexes than there are opponents.
    """
    passive: set[tuple[int, int]] = set()
    for name in opponent_units:
        passive |= passive_opponent_starts(board_name, name)
    if not passive:
        return list(zone)
    kept = [h for h in zone if h not in passive]
    return kept if len(kept) >= max(1, len(opponent_units)) else list(zone)
