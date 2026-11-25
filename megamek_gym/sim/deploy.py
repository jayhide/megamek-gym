"""Deployment zones of the sim env, and the opponent start hexes cut out of them.

``base_zones`` is the plain rule (the two edge strips of the board, no water or
building hexes).  ``MegaMekSimEnv`` then drops hexes a unit can never leave
(``movement.connected_deploy_hexes``) and, by default, the opponent start hexes
listed in ``passive_opponent_starts.json``: hexes from which the sim's Princess
never comes to the fight.

That file is a measurement, not a hand-picked list
(``tools/analysis/princess_start_hexes.py``).  Per board, unit, deployment strip
(north / south / west / east) and start hex, the unit is played by Princess from
the hex against a copy of itself that stands still on each hex of the opposite
strip, 40 rounds, and ``measured`` keeps [no-contact games, games, no-contact
games ending in a Java parking hex] (no contact = no line of sight between the
units at any firing phase).  ``excluded`` holds the hexes the default rule cuts,
per strip: share >= 0.5, a margin of 0.3 to every other hex of the strip, and
Princess parking where Java's was seen to park (only the Downtown cul-de-sac).
Each opponent zone is filtered with its own strip's list for the *opponent's*
unit.  User decision 2026-11-25; review fix the same day
(docs/experiments/2026-11-25-passive-opponent-starts.md, addendum).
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


STRIPS = {"ns": ("north", "south"), "ew": ("west", "east")}
"""Strip names of (zone A, zone B) per deployment axis."""


@lru_cache(maxsize=1)
def _passive_table() -> dict:
    if not PASSIVE_STARTS_FILE.exists():
        return {}
    with open(PASSIVE_STARTS_FILE) as f:
        return json.load(f).get("excluded", {})


def passive_opponent_starts(board_name: str, unit_name: str, strip: str) -> frozenset[tuple[int, int]]:
    """Start hexes of *strip* (north / south / west / east) cut out of the opponent's
    zone when Princess plays *unit_name* on *board_name* (the file's ``excluded``
    lists; empty for a board, unit or strip that has none)."""
    hexes = _passive_table().get(board_name, {}).get(unit_name, {}).get(strip, [])
    return frozenset((int(x), int(y)) for x, y in hexes)


def drop_passive_starts(zone: list[tuple[int, int]], board_name: str,
                        opponent_units: list[str], strip: str) -> list[tuple[int, int]]:
    """*zone* (the deployment strip *strip*) without the passive start hexes of any
    of *opponent_units* on that strip.

    Keeps the order of the remaining hexes.  Falls back to the unfiltered zone
    if the filter would leave fewer hexes than there are opponents.
    """
    passive: set[tuple[int, int]] = set()
    for name in opponent_units:
        passive |= passive_opponent_starts(board_name, name, strip)
    if not passive:
        return list(zone)
    kept = [h for h in zone if h not in passive]
    return kept if len(kept) >= max(1, len(opponent_units)) else list(zone)


def deployment_zones(board: Board, width: int, height: int, axis: str, templates,
                     board_name: str, opponent_units: list[str], exclude_passive: bool) -> dict:
    """Every deployment list of the env: ``rl`` (zone A, zone B) and ``opp`` (the same
    minus the passive opponent starts of each strip when *exclude_passive*)."""
    from megamek_gym.sim.movement import connected_deploy_hexes
    zone_a, zone_b = base_zones(board, width, height, axis)
    # Never deploy a unit where it is walled in for the whole game (City
    # (Downtown): three south-edge hexes behind buildings too weak to enter).
    # A no-op, order included, on open boards.
    zone_a, zone_b = connected_deploy_hexes(list(templates), board, zone_a, zone_b)
    opp_a, opp_b = zone_a, zone_b
    if exclude_passive:
        name_a, name_b = STRIPS[axis]
        opp_a = drop_passive_starts(zone_a, board_name, opponent_units, name_a)
        opp_b = drop_passive_starts(zone_b, board_name, opponent_units, name_b)
    return {"rl": (zone_a, zone_b), "opp": (opp_a, opp_b)}


def zone_summary(zones: dict, axis: str, exclude_passive: bool) -> dict:
    """What a run / eval record keeps of the deployment zones: the flag, the strip
    sizes, the hexes cut per strip and a short hash of every list (two records
    with the same hash drew from the same zones)."""
    import hashlib
    (a, b), (oa, ob) = zones["rl"], zones["opp"]
    name_a, name_b = STRIPS[axis]
    blob = json.dumps([axis, a, b, oa, ob]).encode()
    return {
        "exclude_passive_opponent_starts": bool(exclude_passive),
        "axis": axis,
        "rl_zone_sizes": {name_a: len(a), name_b: len(b)},
        "opp_zone_sizes": {name_a: len(oa), name_b: len(ob)},
        "opp_excluded": {name_a: sorted(set(map(tuple, a)) - set(map(tuple, oa))),
                         name_b: sorted(set(map(tuple, b)) - set(map(tuple, ob)))},
        "hash": hashlib.sha1(blob).hexdigest()[:12],
    }
