"""Deployment zones of the sim env, and the opponent start hexes cut out of them.

``base_zones`` is the plain rule (the two edge strips of the board, no water or
building hexes).  ``MegaMekSimEnv`` then drops hexes a unit can never leave
(``movement.connected_deploy_hexes``) and, by default, the opponent start hexes
listed in ``passive_opponent_starts.json``: hexes from which Princess never
comes to the fight.

That file is a measurement, not a hand-picked list
(``tools/analysis/princess_start_hexes.py``).  Per board, unit, deployment strip
(north / south / west / east) and start hex, the unit is played by the sim's
Princess from the hex against a copy of itself that stands still on each of K
hexes of the opposite strip, 40 rounds (``measured``: [no-contact games, games]);
the starts the sim finds passive are then played by Java's Princess
(``java``: [parked games, Java games]; parked = 40 rounds without line of sight
or damage).  ``excluded`` holds, per strip, the hexes with at least 3 Java games,
two thirds of them parked (user decision 2026-12-16: every City (Downtown)
start from which Java's Princess is shown to park).  Each opponent zone is
filtered with its own strip's list for the *opponent's* unit
(docs/experiments/2026-12-16-recollect-p6-passive-starts.md).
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


def deployment_facings(width: int, height: int, rl_hex: tuple[int, int],
                       opp_hexes: list[tuple[int, int]], rl_deploys_first: bool,
                       princess_opponents: bool = True) -> tuple[int, list[int]]:
    """The facings Java's harness deploys the units with (T-880): the RL unit's
    and each opponent's.

    - The RL unit faces the board centre (``RLBotClient.fallbackDeploy``:
      ``Coords(width / 2, height / 2)``, integer division).
    - A Princess unit faces the RL unit when it has deployed already, else the
      centre (``Princess.getDeploymentFacing``: the first deployed enemy, else
      the centre). In 1 vs N the deployment initiative's loser deploys all its
      units first (``TurnOrdered.generateTurnOrder``), so the opponents face
      the RL unit together or the centre together.
    - In a dual-bot game (*princess_opponents* False: the opponent is an RL
      bot) every unit faces the centre.

    Directions are ``Coords.direction`` (fdlibm's arctangent, ``Math.round``
    half up: 5 on the centre hex itself). Checked against every stored Java
    start: ``tests/test_deploy_facings.py``.
    """
    from megamek_gym.sim.princess_longrange import java_direction
    cx, cy = width // 2, height // 2
    rl_facing = java_direction(*rl_hex, cx, cy)
    target = rl_hex if (princess_opponents and rl_deploys_first) else (cx, cy)
    return rl_facing, [java_direction(*h, *target) for h in opp_hexes]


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
