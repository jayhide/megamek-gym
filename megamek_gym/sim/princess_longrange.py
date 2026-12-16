"""Princess's long-range paths: the list she ranks in ``MoveToContact``.

When none of her ranked paths has expected damage (and she could do damage at
range 1), or none passes ``validatePaths``, Java's Princess ranks another
list (``PathRanker.rankPaths``, PathRanker.java:156-168, :271-273):
``Princess.getMovePathsAndSetNecessaryTargets(mover, true)``
(Princess.java:2929-3029). This module builds that list.

* ``PathEnumerator.updateLongRangePaths`` (PathEnumerator.java:460-560),
  run at the paths' first use after her unit paths are found
  (``getLongRangePathsFor``, :716-729; ``first_use_paths``), on the game as
  it is then: while she is ``Engaged`` (no valid unit path) the destinations
  are every targetable enemy's hex and its six neighbours (a crippled enemy
  is left out, :526-528), under ``MoveToContact`` her enemy heat map's hot
  spots or the far board edge (``contact_destinations``), and
  ``DestructionAwareDestinationPathfinder.findPathToCoords`` searches one
  ground path and one jump path to them (``find_path``): an A* over hexes
  (one path kept per hex) ordered by MP + leveling cost + additional cost +
  distance / level / elevation difference to the *closest* destination
  (``closest_coords``), a facing term breaking near ties, legality judged by
  ``BoardEdgePathFinder.isLegalMove`` (elevation change, weak building /
  bridge), not by the move's own legality. The path runs on past her MP; a
  building hex stepped on by a step that is not a legal move (beyond her run
  MP, in practice) costs ``round(CF / damage at range 1) * run MP`` more
  ("leveling": she would shoot it down, ``BulldozerMovePath``), and a water
  hex a ground step ends in the running speed it forfeits + 1 or 3
  (``MovePathTerrainCost``).
* ``getMovePathsAndSetNecessaryTargets``: the paths sorted by MP + leveling
  + additional cost, then hexes; each clipped to its legal prefix
  (``MovePath.clipToPossible``), followed by its decorations
  (``PathDecorator.decoratePath``: every path a ``LongestPathFinder`` finds
  from the clipped path's prefixes at walk, run and sprint MP) and the unit
  paths that are "similar" (``PathEnumerator.getSimilarUnitPaths``: end
  within 2 hexes of the clipped path's distance to the destination, MP
  within 2 of its MP).

Where the port stops (docs/sim-status.md "Princess AI Fidelity"):

* the leveling target. When the cheapest long-range path needs leveling Java
  adds its first such hex to her fire-control targets (Princess.java:2978-
  2985) and, if a clipped path ends in line of sight of it, returns the unit
  paths instead (:2994-3016). The sim's Princess does not fire at buildings;
  ``long_range_list`` reports the target and the test, and leaves the list
  as Java's when the test fails. With line of sight Java ranks the unit
  paths (``LongRange.unit_paths``).
* ``PathDecorator`` collects the decorations in a ``HashSet<MovePath>``,
  whose order (identity hashes) is not reproducible; the order decides which
  of two paths to the same end state seeds the success-probability cache
  (``PathRanker.getMovePathSuccessProbability``). The sim lists them by
  desired MP ascending, each search in Java's node order.
"""
from __future__ import annotations

import math
from heapq import heappop, heappush
from typing import NamedTuple

from megamek_gym.sim.board import Board
from megamek_gym.sim.elevation import hex_elevation, unit_elevation as _own_elevation
from megamek_gym.sim.firing import _HEX_SIDE, _X_CONST, java_atan
from megamek_gym.sim.movement import _building_allows_stacking
from megamek_gym.sim.princess_heatmap import JavaCoordsMap
from megamek_gym.sim.unit import Unit

CANNOT_LEVEL = -1           # BulldozerMovePath.CANNOT_LEVEL
_INT_MAX = 2 ** 31 - 1

# AeroPathUtil.TURNS (AeroPathUtil.java:62-86): the turn steps tried before
# each forward step, in this order
_TURNS = ("", "R", "RR", "RRR", "LL", "L")


def translated(x: int, y: int, direction: int) -> tuple[int, int]:
    """``Coords.translated``: the neighbour in *direction*, on the board or
    not (``Coords.xInDirection`` / ``yInDirection``)."""
    if direction == 0:
        return x, y - 1
    if direction == 3:
        return x, y + 1
    nx = x + 1 if direction in (1, 2) else x - 1
    if direction in (1, 5):
        return nx, y - ((x + 1) & 1)
    return nx, y + (x & 1)


def java_radian(x1: int, y1: int, x2: int, y2: int) -> float:
    """``Coords.radian`` (Coords.java:438-459) on Java's arctangent."""
    cx1 = x1 * _X_CONST * 3 + _X_CONST * 2
    cy1 = y1 * 2 + (1 if x1 % 2 else 0) + 1
    cx2 = x2 * _X_CONST * 3 + _X_CONST * 2
    cy2 = y2 * 2 + (1 if x2 % 2 else 0) + 1
    if cy1 == cy2:
        return math.pi / 2 if cx1 < cx2 else math.pi * 1.5
    r = java_atan((cx2 - cx1) / (cy1 - cy2))
    if cy1 < cy2:
        r = math.fmod(r + math.pi, math.pi * 2)
    if r < 0:
        r += math.pi * 2
    return r


def java_direction(x1: int, y1: int, x2: int, y2: int) -> int:
    """``Coords.direction`` (Coords.java:388-390)."""
    return math.floor(java_radian(x1, y1, x2, y2) / _HEX_SIDE + 0.5) % 6


def java_degree(x1: int, y1: int, x2: int, y2: int) -> int:
    """``Coords.degree`` (Coords.java:476-478)."""
    return math.floor((180 / math.pi) * java_radian(x1, y1, x2, y2) + 0.5)


def destinations(enemies: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """The destination set of ``updateLongRangePaths`` while she is engaged
    (PathEnumerator.java:414-431): each enemy's hex, then its six neighbours
    (``Coords.allAdjacent`` = ``allAtDistance(1)``, Coords.java:702-704,
    :730-749: from the south-west neighbour's ring walk, i.e. directions 5,
    0, 1, 2, 3, 4), off-board ones included, in the ``HashSet<Coords>``'s
    iteration order."""
    s = JavaCoordsMap()
    for ex, ey in enemies:
        s.put((ex, ey), 0)
        for d in (5, 0, 1, 2, 3, 4):
            s.put(translated(ex, ey, d), 0)
    return s.keys()


def _hash_set(hexes) -> list[tuple[int, int]]:
    """A ``HashSet<Coords>`` filled with *hexes* in this order: its iteration
    order (``JavaCoordsMap``)."""
    s = JavaCoordsMap()
    for h in hexes:
        s.put(tuple(h), 0)
    return s.keys()


def opposite_edge(unit: Unit, board: Board) -> str:
    """``BoardUtilities.determineOppositeEdge`` (BoardUtilities.java:1975-1988)
    for a unit deployed on a given hex (the harness's fixed coordinates set
    ``Board.START_ANY``, which has no opposite: the sim always deploys so):
    the edge opposite the closest one (``getClosestEdge``, :1949-1966; the
    vertical edge on a tie), "N", "S", "E" or "W"."""
    west, east = unit.x, board.width - unit.x
    north, south = unit.y, board.height - unit.y
    if min(west, east) < min(north, south):
        closest = "W" if west < east else "E"
    else:
        closest = "N" if north < south else "S"
    return {"W": "E", "E": "W", "N": "S", "S": "N"}[closest]


def edge_destinations(unit: Unit, board: Board, damage_at_1: float) -> list[tuple[int, int]]:
    """``BoardClusterTracker.getDestinationCoords(mover, opposite edge, true)``
    (BoardClusterTracker.java:129-168): the hexes of the far edge
    (``opposite_edge``) in her board cluster with terrain reduction
    (``board_clusters``, destruction aware), else in the one over bridges;
    ``getIntersectingHexes`` (:436-488) fills a ``HashSet`` column by column."""
    edge = opposite_edge(unit, board)
    w, h = board.width, board.height
    xs = range(w - 1, w) if edge == "E" else range(0, 1) if edge == "W" else range(w)
    ys = range(0, 1) if edge == "N" else range(h - 1, h) if edge == "S" else range(h)
    for bridge_top in (False, True):
        cluster = board_clusters(unit, board, damage_at_1, True, bridge_top).get((unit.x, unit.y))
        hexes = [(x, y) for x in xs for y in ys if cluster is not None and (x, y) in cluster]
        if hexes:
            return _hash_set(hexes)
    return []


def contact_destinations(unit: Unit, board: Board, hot_spots, damage_at_1: float) -> list[tuple[int, int]]:
    """The destination set of ``updateLongRangePaths`` while her behaviour is
    ``MoveToContact`` (PathEnumerator.java:508-521): her enemy heat map's hot
    spots (``princess_heatmap.EnemyHeatMap.hot_spots``, added in their order
    to a ``HashSet``; no waypoint in the harness), or, with none, the far
    board edge (``edge_destinations``).

    Since the upstream merge the long-range paths are built at their first
    use (``PathEnumerator.getLongRangePathsFor``, :716-729; the recalculation
    only marks them pending, :311-312, :407-408), and the first use of a
    ``MoveToContact`` decision comes after ``PathRanker.rankPaths`` set that
    behaviour (PathRanker.java:244-246); before, they were found with her
    unit paths, while she was ``Engaged`` (``destinations``)."""
    if hot_spots:
        return _hash_set(hot_spots)
    return edge_destinations(unit, board, damage_at_1)


def _on_board(board: Board, x: int, y: int) -> bool:
    return 0 <= x < board.width and 0 <= y < board.height


def leveling_cost(board: Board, x: int, y: int, damage_at_1: float, run_mp: int) -> int:
    """``BulldozerMovePath.calculateLevelingCost`` for a biped mek
    (BulldozerMovePath.java:213-285): the MP "wasted" shooting down the
    building of the hex, ``round(current CF / damage at range 1) * run MP``;
    ``CANNOT_LEVEL`` with nothing to level. (Woods above heavy, jungle: none
    on the sim's boards.)"""
    if not _on_board(board, x, y):
        return CANNOT_LEVEL
    cf = board._bldg_cf[x][y]
    if cf <= 0:
        return CANNOT_LEVEL
    if damage_at_1 <= 0:
        # Java: (int) Math.round(cf / 0.0) = (int) Long.MAX_VALUE = -1
        return -1 * run_mp
    return math.floor(cf / damage_at_1 + 0.5) * run_mp


def closest_coords(dests: list[tuple[int, int]], unit: Unit, board: Board,
                   damage_at_1: float) -> tuple[int, int] | None:
    """``DestructionAwareDestinationPathfinder.getClosestCoords`` (:152-175):
    the destination nearest her hex, a hex she would have to level counting
    its leveling cost on top; the first in the set's order on a tie. (A mek's
    ``isLocationProhibited``, Mek.java:4251-4328, is false on the sim's
    terrain: no impassable hex, no woods above heavy.)"""
    best, best_d = None, _INT_MAX
    for x, y in dests:
        if not _on_board(board, x, y):
            continue
        lev = leveling_cost(board, x, y, damage_at_1, unit.run_mp)
        d = board.hex_distance(x, y, unit.x, unit.y) + (lev if lev > CANNOT_LEVEL else 0)
        if d < best_d:
            best, best_d = (x, y), d
    return best


def legal_mp(unit: Unit, sprint: bool) -> int:
    """The most MP a ground step of a legal movement type may have used
    (running not prohibited): run MP; with the TacOps sprinting option on
    (*sprint*) sprint MP — ``MoveStep.compileIllegal``, MoveStep.java:2137-2186:
    past run MP and within sprint MP a step is ``MOVE_SPRINT`` when
    ``isRunAllowed()`` and ``canUseSprint(game)`` (the option, a mek)."""
    return max(unit.run_mp, unit.sprint_mp) if sprint else unit.run_mp


class LongPath(NamedTuple):
    """A ``BulldozerMovePath``: *steps* after the leading ``CLIMB_MODE_ON``
    (``U`` get up, ``L`` / ``R`` turn, ``F`` forward; a jump path: after
    ``START_JUMP``), the hexes entered, and per step (MP used so far, the
    step's own legality — ``MoveStep.getMovementType(false) != MOVE_ILLEGAL``).
    *leveling* / *additional*: the cost maps (hex -> cost), *to_level* the
    hexes to level in path order."""
    steps: str
    path: tuple
    x: int
    y: int
    facing: int
    mp: int
    hexes: int
    step_mp: tuple
    step_legal: tuple
    leveling: tuple
    additional: tuple
    to_level: tuple
    destination: tuple | None
    jumping: bool
    elevation: int

    @property
    def leveling_cost(self) -> int:
        return sum(c for _h, c in self.leveling)

    @property
    def additional_cost(self) -> int:
        return sum(c for _h, c in self.additional)


# A mek's elevation in a hex a path enters, relative to the hex level, with
# climb mode on: ``elevation.hex_elevation`` (the searches' own start reads the
# unit's, ``elevation.unit_elevation``).
unit_elevation = hex_elevation


class _Search:
    """One ``findPathToCoords`` call."""

    def __init__(self, unit: Unit, board: Board, dests, closest, enemy_xy,
                 damage_at_1: float, jump: bool, jump_mp: int, clusters=None,
                 sprint: bool = False):
        self.unit, self.board = unit, board
        # the most MP of a legal ground step: run MP, sprint MP with the TacOps
        # sprinting option on (legal_mp)
        self.top_mp = legal_mp(unit, sprint)
        self.dests = set(dests)
        self.cx, self.cy = closest
        self.enemy_xy = enemy_xy
        self.damage_at_1 = damage_at_1
        self.jump = jump
        self.jump_mp = jump_mp
        self.walk_mp, self.run_mp = unit.walk_mp, unit.run_mp
        self.tonnage = unit.template.tonnage
        self.clusters = clusters
        # CachedEntityState.getJumpMP (getAnyTypeMaxJumpMP: wherever she
        # stands) and MoveStep's getAvailableJumpMP (getJumpMPWithTerrain)
        self.jump_avail = 0
        self.torso_jets = 0
        if jump:
            from megamek_gym.sim.movement import jump_mp_with_terrain
            from megamek_gym.sim.unit import Location
            self.jump_avail = jump_mp_with_terrain(unit, board)
            # Mek.torsoJumpJets (Unit.operable_jets: a jet hit this phase counts)
            self.torso_jets = sum(unit.operable_jets(loc)
                                  for loc in (Location.CT, Location.LT, Location.RT))
        self.start_abs = board._elev[unit.x][unit.y] + _own_elevation(unit, board)
        b = board
        cx, cy = closest
        self.dest_level = b._elev[cx][cy]
        # Entity.elevationOccupied(destHex, ...) for a mek: hex.floor()
        # (Entity.java:3658-3671), an absolute level
        self.dest_floor = b._elev[cx][cy] - b._depth[cx][cy]
        self.dest_bldg = b._bldg_elev[cx][cy]
        self.dest_bridge = b._bridge_elev[cx][cy] if b._bridge_cf[cx][cy] > 0 else 0
        # CachedEntityState.getNumBreachedLegs (CachedEntityState.java:194-211):
        # a biped's legs with no front armor left (destroyed included)
        from megamek_gym.sim.unit import Location
        self.leg_breached = any(unit.armor[loc][0] <= 0 for loc in (Location.LL, Location.RL))

    # -- AStarComparator (DestructionAwareDestinationPathfinder.java:355-398)
    def key(self, n: dict) -> tuple:
        b = self.board
        x, y = n["x"], n["y"]
        h = b.hex_distance(x, y, self.cx, self.cy)
        elev = n["elev"]
        # ShortestPathFinder.getLevelDiff (:219-241): only on the ground
        if elev == 0:
            h += abs(self.dest_level - b._elev[x][y])
        # ShortestPathFinder.getElevationDiff (:248-280): 0 for a jump
        if not self.jump:
            dest_elev = self.dest_floor
            if self.dest_bldg > 0:
                if self.dest_bldg >= elev:
                    dest_elev = elev
            elif self.dest_bridge > 0:
                if self.dest_bridge == elev:
                    dest_elev = elev
            h += abs(elev - dest_elev)
        f = n["mp"] + n["lev_total"] + n["add_total"] + h
        # ShortestPathFinder.getFacingDiff (:170-206); it decides only between
        # paths whose costs differ by less than 4, i.e. it is the second key
        fd = 0
        if not self.jump and (x, y) != (self.cx, self.cy):
            fd = abs(java_direction(x, y, self.cx, self.cy) % 6 - n["facing"])
            if fd > 3:
                fd = 6 - fd
            if java_degree(x, y, self.cx, self.cy) % 60 != 0:
                fd += 1
        return (f, fd, n["hexes"], n["mp"])

    def _mp_legal(self, mp: int, run_blocked: bool, first_forward: bool) -> bool:
        """The MP side of a ground step's movement type
        (MoveStep.compileIllegal, MoveStep.java:2060-2130, :2329-2338)."""
        if mp <= self.walk_mp:
            return True
        if mp <= self.top_mp and not run_blocked:
            return True
        # amnesty for the first step (a forward step, the unit not prone)
        return first_forward and self.walk_mp > 0 and not self.unit.prone

    def _note_illegal(self, n: dict) -> None:
        """``MovePathTerrainCost.forFinalStep`` (MovePathTerrainCost.java:
        62-91) after a ground step that leaves the path not a legal move: the
        hex's leveling cost (``coordLevelingCosts.put``, a map;
        ``coordsToLevel.add``, a list)."""
        x, y = n["x"], n["y"]
        lev = leveling_cost(self.board, x, y, self.damage_at_1, self.run_mp)
        if lev > CANNOT_LEVEL:
            n["lev"] = {**n["lev"], (x, y): lev}
            n["to_level"] = n["to_level"] + ((x, y),)
            n["lev_total"] = sum(n["lev"].values())

    def _wade(self, n: dict, x: int, y: int) -> None:
        """``MovePathTerrainCost.wadingCost`` (:93-117) for a ground step that
        ends in (*x*, *y*), legal or not, turns and the path's first step
        (``CLIMB_MODE_ON``, on her own hex) included: water of depth 1 or
        more costs a walker the running speed it forfeits, max(0, run MP -
        walk MP), plus 1 (depth 1) or 3 (deeper); ``additionalCosts.put``, a
        map. (The pre-merge Java put 1 on an illegal step only.)"""
        depth = self.board._depth[x][y]
        if depth > 0:
            n["add"] = {**n["add"], (x, y): max(0, self.run_mp - self.walk_mp) + (3 if depth >= 2 else 1)}
            n["add_total"] = sum(n["add"].values())

    def start(self) -> dict | None:
        u, b = self.unit, self.board
        n = {"x": u.x, "y": u.y, "facing": u.facing, "mp": 0, "hexes": 0, "steps": "",
             "path": (), "step_mp": (), "step_legal": (), "lev": {}, "add": {},
             "lev_total": 0, "add_total": 0, "to_level": (), "elev": _own_elevation(u, b),
             "run_blocked": False, "legal": True, "stood": False, "moved": False}
        if self.jump:
            # a jump path only for a unit that can jump from where it stands
            # (getJumpMPWithTerrain) and is not prone (:79-88)
            if self.jump_avail <= 0 or u.prone:
                return None
            self._jump_water(n, u.x, u.y)       # addStep(START_JUMP) on the start hex
            return n
        # addStep(CLIMB_MODE_ON): the step's hex is her own
        self._wade(n, u.x, u.y)
        if u.prone:
            # GET_UP: 2 MP, 1 for a unit with 1 run MP (MoveStep GetUpStep);
            # "if we can't even get up, no need to do anything else"
            from megamek_gym.sim.princess_paths import _cannot_stand
            cost = 1 if u.run_mp == 1 else 2
            if _cannot_stand(u) or cost > u.run_mp:
                return None
            n.update(mp=cost, steps="U", step_mp=(cost,), step_legal=(True,), stood=True)
        return n

    def child(self, p: dict, turns: str) -> dict | None:
        """``generateChildNodes`` / ``processChild`` up to the legality tests:
        the parent path, the turn steps, a forward step. None: not a child
        (off the board, or ``isLegalMove`` and the leveling rule reject it)."""
        b = self.board
        n = dict(p)
        steps, step_mp, step_legal = p["steps"], p["step_mp"], p["step_legal"]
        mp, facing = p["mp"], p["facing"]
        x, y = p["x"], p["y"]
        in_enemy_hex = self.enemy_xy is not None and (x, y) == self.enemy_xy and p["moved"]
        for t in turns:
            facing = (facing + 1) % 6 if t == "R" else (facing + 5) % 6
            if not self.jump and not p["stood"]:
                mp += 1                 # a turn: 1 MP; free in a jump and just after standing up
            n["mp"], n["facing"] = mp, facing
            if self.jump:
                # a turn in the air: the movement type of the step before
                legal = step_legal[-1] if step_legal else mp <= self.jump_avail
            else:
                legal = self._mp_legal(mp, n["run_blocked"], False)
                # a turn in the enemy's hex is no legal end (stacking)
                if not (legal and not in_enemy_hex):
                    self._note_illegal(n)
                self._wade(n, x, y)
            steps += t
            step_mp += (mp,)
            step_legal += (legal,)
        nx, ny = translated(x, y, facing)
        if not _on_board(b, nx, ny):
            return None                 # MoveLegalityIndicator.outOfBounds
        d = facing
        cost = b.mp_cost_table[x][y][d]
        src_abs = b._elev[x][y] + p["elev"]     # where a unit stands in the hex it leaves
        dest_rel = unit_elevation(b, nx, ny)
        dest_abs = b._elev[nx][ny] + dest_rel
        change = dest_abs - src_abs
        bldg_cf, bridge_cf = b._bldg_cf[nx][ny], b._bridge_cf[nx][ny]
        weak = (bldg_cf > 0 and bldg_cf < self.tonnage) or (bridge_cf > 0 and bridge_cf < self.tonnage)
        if self.jump:
            mp += 1
            run_blocked = False
            dest_rel = self._jump_elevation(nx, ny)
            dest_abs = b._elev[nx][ny] + dest_rel
            change = dest_abs - src_abs
            hexes = p["hexes"] + 1
            # MoveStep: a jump step while MP used <= getAvailableJumpMP
            # (MoveStep.java:1923-1933); MovePath.performIllegalCheck
            # (:486-507): not more steps than the distance from the start hex
            # to this one, no building higher than start altitude + jump MP;
            # MoveStep.isMovementPossible (:3524-3539): no hex above start
            # altitude + available jump MP
            legal = (mp <= self.jump_avail
                     and hexes <= b.hex_distance(self.unit.x, self.unit.y, nx, ny)
                     and b._elev[nx][ny] + b._bldg_elev[nx][ny] <= self.start_abs + self.jump_mp
                     and dest_abs <= self.start_abs + self.jump_avail)
            step_ok = True
        else:
            if cost < 0:
                # elevation change over 2 either way (Mek.getMaxElevationChange):
                # goingUpTooHigh / goingDownTooLow, which also rules out leveling
                return None
            mp += cost
            wet = b._depth[nx][ny] > 0 and not b.on_bridge_deck(nx, ny)
            run_blocked = n["run_blocked"] or wet
            step_ok = not (self.enemy_xy is not None and (nx, ny) == self.enemy_xy
                           and not _building_allows_stacking(b, self.unit.x, self.unit.y, nx, ny))
            first_forward = not p["steps"] and not turns
            legal = step_ok and self._mp_legal(mp, run_blocked, first_forward)
            if legal and _bridge_run_refused(b, x, y, nx, ny, d, mp, self.walk_mp,
                                             first_forward, (self.unit.x, self.unit.y)):
                # a run onto a bridge deck off its exits: illegal, and every
                # later step with it (all past walk MP: run_blocked does it)
                legal = False
                run_blocked = True
        n.update(x=nx, y=ny, facing=facing, mp=mp, hexes=p["hexes"] + 1, steps=steps + "F",
                 path=p["path"] + ((nx, ny),), step_mp=step_mp + (mp,),
                 step_legal=step_legal + (legal,), elev=dest_rel, run_blocked=run_blocked,
                 legal=legal, stood=False, moved=True)
        if self.jump:
            self._jump_water(n, nx, ny)
            n["mli"] = (change, weak)
            return n
        if not legal:
            self._note_illegal(n)
        self._wade(n, nx, ny)
        n["mli"] = (change, weak)
        return n

    def _jump_water(self, n: dict, x: int, y: int) -> None:
        """``MovePathTerrainCost.jumpIntoWaterCost`` (:119-153) for a jumping path: a hex
        of water that is not a bridge hex costs the jump MP it would take
        away next turn — all of it deeper than 1, all but the torso jets' in
        depth 1."""
        b = self.board
        if b._bridge_cf[x][y] > 0:
            return
        depth = b._depth[x][y]
        if depth == 1:
            # clamped at 0 (MovePathTerrainCost.jumpIntoWaterCost, :141-153)
            extra = max(0, self.jump_mp - self.torso_jets)
        elif depth > 1:
            extra = self.jump_mp
        else:
            return
        n["add"] = {**n["add"], (x, y): extra}
        n["add_total"] = sum(n["add"].values())

    def _jump_elevation(self, x: int, y: int) -> int:
        """A jumping step's elevation in a hex (MoveStep.java:532-603): the
        roof, the bottom of the water, the bridge deck when the jump reaches
        it."""
        return jump_elevation(self.board, x, y, self.start_abs + self.jump_avail)

    def _share_cluster(self, ch: dict) -> bool:
        """``BoardClusterTracker.coordinatesShareCluster`` of the child's hex
        and the closest destination, each at the elevation a unit stands at
        there (DestructionAwareDestinationPathfinder.java:258-274)."""
        b = self.board
        first = (ch["x"], ch["y"])
        second = (self.cx, self.cy)
        e1 = b._elev[first[0]][first[1]] + ch["elev"]
        e2 = standing_level(b, self.cx, self.cy, b._bridge_cf[self.cx][self.cy] > 0)
        if self.clusters is None:
            self.clusters = [board_clusters(self.unit, b, self.damage_at_1, aware, bridges)
                             for bridges in (True, False) for aware in (False, True)]
        for cl in self.clusters:
            c = cl.get(first)
            if c is not None and c.get(first) == e1 and second in c and c[second] == e2:
                return True
        return False

    def run(self) -> LongPath | None:
        start = self.start()
        if start is None:
            return None
        # TreeSet<BulldozerMovePath> under the comparator: one element per
        # key, the first one added; pollFirst = the smallest key
        # (the keys in a heap beside the map: a key is pushed when it enters
        # the map, so the heap holds exactly the map's keys and its top is
        # min(cands))
        cands: dict[tuple, dict] = {self.key(start): start}
        heap = list(cands)
        # every hex the search compares with the enemy's (the popped paths'
        # hexes, the children's): ``find_path``'s memo
        touched = self.touched = {(start["x"], start["y"])}
        shortest: dict[tuple[int, int], tuple] = {(start["x"], start["y"]): self.key(start)}
        best = best_key = None
        maximum = _INT_MAX
        while cands:
            k = heappop(heap)
            cur = cands.pop(k)
            for turns in _TURNS:
                ch = self.child(cur, turns)
                if ch is None:
                    continue
                touched.add((ch["x"], ch["y"]))
                change, weak = ch.pop("mli")
                needs_leveling = bool(ch["lev"])
                if self.jump:
                    # legalJumpMove: in bounds and not too high (jump MP)
                    accept = change <= self.jump_mp
                    if accept and abs(change) > self.jump_mp and not self._share_cluster(ch):
                        continue        # irreversibleJumpDown into another cluster
                else:
                    # underwaterLegBreachCheck (DestructionAwareDestinationPathfinder
                    # .java:281-283, :359-367): with a leg's armor gone a ground
                    # path never steps into water (any depth, bridge hexes too)
                    if self.leg_breached and self.board._depth[ch["x"]][ch["y"]] > 0:
                        continue
                    accept = (not weak) or needs_leveling     # mli.isLegal() || canLevel
                ck = self.key(ch)
                xy = (ch["x"], ch["y"])
                seen = shortest.get(xy)
                if ((seen is None or seen > ck) and accept
                        and ch["mp"] + ch["lev_total"] < maximum):
                    shortest[xy] = ck
                    if ck not in cands:
                        cands[ck] = ch
                        heappush(heap, ck)
            xy = (cur["x"], cur["y"])
            if xy in self.dests and (best is None or best_key > k):
                best, best_key = cur, k
                maximum = cur["mp"] + cur["lev_total"]
        if best is None:
            return None
        return LongPath(best["steps"], best["path"], best["x"], best["y"], best["facing"],
                        best["mp"], best["hexes"], best["step_mp"], best["step_legal"],
                        tuple(best["lev"].items()), tuple(best["add"].items()),
                        best["to_level"], (self.cx, self.cy), self.jump, best["elev"])


def find_path(unit: Unit, board: Board, dests: list[tuple[int, int]],
              enemy_xy: tuple[int, int] | None, damage_at_1: float,
              jump: bool = False, enemy_occupant=None, sprint: bool = False,
              memo: dict | None = None) -> LongPath | None:
    """``DestructionAwareDestinationPathfinder.findPathToCoords`` (:71-144).
    *enemy_occupant*: the enemy on *enemy_xy* as ``movement.stacking_occupant``
    gives it (None: where its hex puts a unit), for ``judged_from_inside``.
    *sprint*: the TacOps sprinting option is on (``legal_mp``: a step within
    sprint MP is a legal move, so the path's leveling costs and the steps
    ``clipToPossible`` keeps reach that far).

    *memo*: a dict the caller keeps for one unit state, board and *sprint*
    (``RoundPaths``: the reply oracle asks for the same search with the enemy
    on many hexes, T-590): ``_enemy_free_search``."""
    if memo is None:
        return _find_path(unit, board, dests, enemy_xy, damage_at_1, jump, enemy_occupant, sprint)
    key = (tuple(dests), damage_at_1, jump)
    got = memo.get(key)
    if got is None:
        got = memo[key] = _enemy_free_search(unit, board, dests, damage_at_1, jump, sprint)
    closest, lp, touched = got
    if closest is None:
        return None
    if not jump and enemy_xy is not None and enemy_xy in touched:
        if leveling_cost(board, enemy_xy[0], enemy_xy[1], damage_at_1, unit.run_mp) > CANNOT_LEVEL:
            lp = _Search(unit, board, dests, closest, enemy_xy, damage_at_1, jump, 0,
                         sprint=sprint).run()
        else:
            lp = _with_enemy(lp, unit, board, enemy_xy)
    return _judged(unit, board, lp, jump, enemy_xy, enemy_occupant)


def _enemy_free_search(unit: Unit, board: Board, dests, damage_at_1: float, jump: bool,
                       sprint: bool) -> tuple:
    """``find_path``'s search with no enemy on the board: (closest
    destination, the path, the hexes the search compared with the enemy's),
    (None, None, None) with no destination.

    The search reads the enemy's hex (``_Search.child``) only on a ground
    path: a step into it is no legal move (stacking), and that step and a
    turn in it add the hex's leveling cost (``_note_illegal``). A jump search
    never reads it, and a ground search compares it only with the hexes it
    visits (*touched*): with the enemy elsewhere it finds this path. With the
    enemy on a visited hex with nothing to level (``CANNOT_LEVEL``) the costs,
    keys and so the search are the same, and the path differs only in the
    legality of its steps into that hex (``_with_enemy``); on a hex with a
    building to level ``find_path`` searches again."""
    closest = closest_coords(dests, unit, board, damage_at_1)
    if closest is None:
        return None, None, None
    s = _Search(unit, board, dests, closest, None, damage_at_1, jump,
                unit.jump_mp if jump else 0, sprint=sprint)
    lp = s.run()
    return closest, lp, getattr(s, "touched", frozenset())


def _with_enemy(lp: LongPath | None, unit: Unit, board: Board,
                enemy_xy: tuple[int, int]) -> LongPath | None:
    """The enemy-free ground path *lp* with the enemy on *enemy_xy*, a hex
    with nothing to level: its steps into that hex are no legal move
    (``_Search.child``: ``step_ok``) unless the building lets both stand."""
    if lp is None or enemy_xy not in lp.path:
        return lp
    if _building_allows_stacking(board, unit.x, unit.y, enemy_xy[0], enemy_xy[1]):
        return lp
    legal = list(lp.step_legal)
    f = 0
    for i, c in enumerate(lp.steps):
        if c == "F":
            if lp.path[f] == enemy_xy:
                legal[i] = False
            f += 1
    return lp._replace(step_legal=tuple(legal))


def _find_path(unit: Unit, board: Board, dests, enemy_xy, damage_at_1: float, jump: bool,
               enemy_occupant, sprint: bool) -> LongPath | None:
    """``find_path`` without a memo."""
    closest = closest_coords(dests, unit, board, damage_at_1)
    if closest is None:
        return None
    lp = _Search(unit, board, dests, closest, enemy_xy, damage_at_1, jump,
                 unit.jump_mp if jump else 0, sprint=sprint).run()
    return _judged(unit, board, lp, jump, enemy_xy, enemy_occupant)


def _judged(unit: Unit, board: Board, lp: LongPath | None, jump: bool, enemy_xy,
            enemy_occupant) -> LongPath | None:
    """The search's path as ``find_path`` returns it (``judged_from_inside``
    for a ground path on a board with buildings)."""
    if lp is not None and not jump and board.has_any_building:
        lp = judged_from_inside(unit, board, lp, _enemy_levels(board, enemy_xy, enemy_occupant))
    return lp


def _enemy_levels(board: Board, enemy_xy, enemy_occupant) -> dict:
    """``Compute.isEnemyIn``'s table (``inside.levels_from_occupants``) of the
    one enemy on *enemy_xy* (``stacking_occupant`` value *enemy_occupant*)."""
    if enemy_xy is None:
        return {}
    from megamek_gym.sim.inside import levels_from_occupants
    return levels_from_occupants(board, {tuple(enemy_xy): [enemy_occupant]})


def judged_from_inside(unit: Unit, board: Board, lp: LongPath,
                       occupants: dict | None = None) -> LongPath:
    """A ground long-range path of a mek inside a building with each step's
    legality as Java compiles it: a step ``isMovementPossible`` refuses at the
    elevation Java gives it (``Compute.isEnemyIn`` with it against
    *occupants*, ``inside.enemy_levels``' table of the enemy where the path was
    found), or ``compileIllegal``'s climb check rejects, compiles to
    MOVE_ILLEGAL (MoveStep.java:2543-2565, 2640-2645) and every later step
    with it (:2648-2653), so ``clip_to_possible`` (``MovePath.clipToPossible``,
    Princess.java:2992) cuts the path before it and the step is never
    executed (``inside.possible_steps``: the steps' elevations as
    ``inside.path_elevations``, buildings step B3). The search that found the
    path does not plan with those elevations (its MP, its leveling costs,
    which path it is: scope step B7); this only judges the steps it found. A
    unit not inside: the path as found."""
    from megamek_gym.sim.elevation import in_building, unit_elevation
    if not in_building(unit, board):
        return lp
    from megamek_gym.sim.inside import possible_steps
    k = possible_steps(board, unit.x, unit.y, unit.facing, unit_elevation(unit, board), lp.steps,
                       occupants)
    if k >= len(lp.steps):
        return lp
    return lp._replace(step_legal=lp.step_legal[:k] + (False,) * (len(lp.steps) - k))


def jump_elevation(board: Board, x: int, y: int, max_abs: int) -> int:
    """A jumping step's elevation in a hex (MoveStep.java:532-603): the roof
    of a building, else the bottom of the water (``Math.max(depth,
    building)``: a hex without a building has no ``BLDG_ELEV`` level), and
    the bridge deck when the jump can reach it (*max_abs*: start altitude +
    available jump MP)."""
    elev = board._bldg_elev[x][y] if board._bldg_cf[x][y] > 0 else -board._depth[x][y]
    if board._bridge_cf[x][y] > 0 and max_abs - board._elev[x][y] >= board._bridge_elev[x][y]:
        elev = max(elev, board._bridge_elev[x][y])
    return elev


def standing_level(board: Board, x: int, y: int, bridge_top: bool) -> int:
    """``BoardEdgePathFinder.calculateUnitElevationInHex`` for a mek
    (BoardEdgePathFinder.java:710-737), an absolute level: the bridge deck
    when *bridge_top*, a building's roof, the bottom of water that has no
    bridge over it, else the hex level."""
    if bridge_top and board._bridge_cf[x][y] > 0:
        return board._elev[x][y] + max(board._bridge_elev[x][y], board._bldg_elev[x][y])
    if board._bldg_cf[x][y] > 0:
        return board._elev[x][y] + board._bldg_elev[x][y]
    if board._depth[x][y] > 0 and board._bridge_cf[x][y] <= 0:
        return board._elev[x][y] - board._depth[x][y]
    return board._elev[x][y]


def board_clusters(unit: Unit, board: Board, damage_at_1: float, destruction_aware: bool,
                   use_bridge_top: bool) -> dict:
    """``BoardClusterTracker.generateClusters`` for a walker
    (BoardClusterTracker.java:227-310): hex -> its cluster (hex -> the level a
    unit stands at). Hexes are joined to the largest cluster among their
    already-visited neighbours within 2 levels, and the others merged into
    it; a building too weak for the unit (``buildingPlowThroughRequired``:
    weight > CF) is left out, or kept when the search may level it."""
    weight = unit.template.tonnage
    clusters: dict = {}

    def plow(x: int, y: int) -> bool:
        cf = board._bldg_cf[x][y]
        return cf > 0 and weight > cf

    def level(x: int, y: int) -> int:
        if (use_bridge_top and board._bridge_cf[x][y] > 0
                and weight <= board._bridge_cf[x][y]):
            return board._elev[x][y] + max(board._bridge_elev[x][y], board._bldg_elev[x][y])
        return standing_level(board, x, y, False)

    for x in range(board.width):
        for y in range(board.height):
            if plow(x, y) and not (destruction_aware and leveling_cost(
                    board, x, y, damage_at_1, unit.run_mp) > CANNOT_LEVEL):
                continue
            mine = level(x, y)
            join = []
            biggest = None
            for d in range(6):
                nb = translated(x, y, d)
                c = clusters.get(nb)
                if c is None:
                    continue
                if abs(level(*nb) - mine) > 2 or plow(*nb):
                    continue
                join.append(nb)
                if biggest is None or len(c) > len(biggest):
                    biggest = c
            if biggest is None:
                clusters[(x, y)] = {(x, y): mine}
            else:
                biggest[(x, y)] = mine
                clusters[(x, y)] = biggest
                for nb in join:
                    old = clusters[nb]
                    if old is biggest:
                        continue
                    for member, lv in list(old.items()):
                        biggest[member] = lv
                        clusters[member] = biggest
    return clusters


# ---------------------------------------------------------------------------
# getMovePathsAndSetNecessaryTargets: the list she ranks
# ---------------------------------------------------------------------------

def sort_long_paths(paths: list[LongPath]) -> list[LongPath]:
    """``bulldozerPaths.sort(new MPCostComparator())`` (Princess.java:2973;
    BulldozerMovePath.java:331-347): MP + leveling + additional cost, then
    hexes moved; a stable sort of [ground, jump]."""
    return sorted(paths, key=lambda p: (p.mp + p.leveling_cost + p.additional_cost, p.hexes))


def clip_to_possible(lp: LongPath, unit: Unit | None = None,
                     enemy_xy: tuple[int, int] | None = None) -> int:
    """``MovePath.clipToPossible`` (MovePath.java:1130-1149): the number of
    leading steps kept, up to the first step whose
    ``getMovementType(isEndStep(step))`` is illegal. A step is an end step
    when every step after it is illegal, judged as an end itself
    (``MoveStep.isEndPos``, MoveStep.java:1285-1316), and an end step must be
    a legal end position (``isLegalEndPos``, :1216-1241): so the path is cut
    back to the last step that is both of a legal movement type and a legal
    place to stop. For a ground path that is the last step of a legal type
    (a step onto the enemy's hex is not one). A jump path's steps over the
    enemy's hex are jump steps but no place to land, and neither is the hex
    it starts from ("can't jump zero hexes"): a jump path cut back to its
    ``START_JUMP`` step is cut to nothing (*unit*, *enemy_xy*: her state and
    the enemy's hex when the path was found; needed for a jump path)."""
    n = 0
    for ok in lp.step_legal:
        if not ok:
            break
        n += 1
    if lp.jumping:
        x, y = unit.x, unit.y
        f = unit.facing
        ends = []
        hexes = 0
        for c in lp.steps[:n]:
            if c == "R":
                f = (f + 1) % 6
            elif c == "L":
                f = (f + 5) % 6
            else:
                x, y = translated(x, y, f)
                hexes += 1
            ends.append(hexes > 0 and (x, y) != enemy_xy)
        while n > 0 and not ends[n - 1]:
            n -= 1
    return n




def _replay(unit: Unit, steps: str) -> tuple[int, int, int, tuple]:
    x, y, f = unit.x, unit.y, unit.facing
    path = []
    for c in steps:
        if c == "R":
            f = (f + 1) % 6
        elif c == "L":
            f = (f + 5) % 6
        elif c == "F":
            x, y = translated(x, y, f)
            path.append((x, y))
    return x, y, f, tuple(path)


class _ListContext:
    """Her unit's values every path of one list is built with (walk / run MP,
    prone, base piloting target, one memo of the skid factors by path): read
    once per list instead of once per path. The values are the unit's own."""
    __slots__ = ("unit", "board", "walk", "run", "prone", "piloting", "_skid", "sprint", "top",
                 "_skid_sprint", "_run_p")

    def __init__(self, unit: Unit, board: Board, sprint: bool = False):
        self.unit, self.board = unit, board
        self.walk, self.run, self.prone = unit.walk_mp, unit.run_mp, unit.prone
        self.piloting = unit.base_piloting_target()
        self._skid = None
        # TacOps sprinting on: steps past run MP within sprint MP are legal
        # (MOVE_SPRINT, legal_mp), their rolls at +2 (movement.sprint_piloting)
        self.sprint = sprint
        self.top = legal_mp(unit, sprint)
        self._skid_sprint = None
        self._run_p = None

    def skid_sprint(self):
        """``skid`` for a sprint: every roll at +2 (``movement.sprint_piloting``)."""
        if self._skid_sprint is None:
            from megamek_gym.sim.movement import _SkidFactors, sprint_piloting
            u = self.unit
            self._skid_sprint = _SkidFactors(self.board, u.x, u.y, u.facing,
                                             sprint_piloting(self.piloting), self.prone,
                                             _paved_hexes(self.board))
        return self._skid_sprint

    def run_p(self, m: dict) -> float:
        """The factor of the roll for running with a damaged gyro / hip in a
        path's success probability (``movement.run_damage_probability``): 1
        for a path within walk MP, the run's roll past it, the sprint's (+2)
        for a sprint."""
        if self._run_p is None:
            from megamek_gym.sim.movement import run_damage_probability
            self._run_p = (run_damage_probability(self.unit, self.board),
                           run_damage_probability(self.unit, self.board, sprint=True)
                           if self.sprint else 1.0)
        if m.get("is_sprint"):
            return self._run_p[1]
        return self._run_p[0] if m["mp_used"] > self.walk else 1.0

    def skid(self):
        """``movement._SkidFactors`` for her start state (a memo by path of
        ``skid_probability``, bit-identical to it)."""
        if self._skid is None:
            from megamek_gym.sim.movement import _SkidFactors
            u = self.unit
            self._skid = _SkidFactors(self.board, u.x, u.y, u.facing, self.piloting, self.prone,
                                      _paved_hexes(self.board))
        return self._skid


def _water_psr(unit: Unit, board: Board, path: tuple,
               piloting: int | None = None) -> tuple[float, bool]:
    """(success probability of the water-entry rolls of the hexes entered,
    whether any is water off a bridge deck) — as her unit paths count it
    (``princess_paths._forgiven_water_psr``: ``movement._step_target``'s
    rolls, each forgiven by ``water_entry_odds``, PathRanker.java:576-626).
    A unit that starts prone makes none (``princess_paths
    .water_roll_piloting``: Java's ``checkWaterMove`` needs ``canFall()``)."""
    from megamek_gym.sim import princess_paths
    if unit.prone or piloting is None:
        piloting = princess_paths.water_roll_piloting(unit)
    wet_any = any(board._depth[hx][hy] > 0 and not board.on_bridge_deck(hx, hy) for hx, hy in path)
    if not wet_any:
        return 1.0, False
    return princess_paths._forgiven_water_psr(path, board, piloting), True


def _mp_legal(unit: Unit, mp: int, run_blocked: bool, first_forward: bool) -> bool:
    """The MP side of a ground step's movement type (MoveStep.compileIllegal,
    MoveStep.java:2060-2130, :2329-2338): within walk MP; within run MP
    unless running is prohibited (water entered); or the amnesty for the
    path's first step when it is a forward step of a unit that is not
    prone."""
    if mp <= unit.walk_mp:
        return True
    if mp <= unit.run_mp and not run_blocked:
        return True
    return first_forward and unit.walk_mp > 0 and not unit.prone


def _bridge_run_refused(board: Board, x: int, y: int, nx: int, ny: int, d: int, mp: int,
                        walk: int, first: bool, start: tuple[int, int]) -> bool:
    """Is a ground step from (*x*, *y*) in direction *d* onto (*nx*, *ny*),
    *mp* used through it, a run onto a bridge deck over water that Java
    refuses ("can't run into water" unless a pavement step:
    ``MoveStep.isMovementPossible``, MoveStep.java:4233-4247)? The step's
    movement type is a run or sprint (past *walk* MP), the hex has water and
    an intact bridge (``movement._board_move_sets``), it is not her start
    hex, not the path's first step (*first*: a forward step with no step
    before it but ``CLIMB_MODE_ON``) and not a pavement step
    (``movement._pavement_step_onto_bridge``). Such a step compiles to
    ``MOVE_ILLEGAL``, and so does every step after it (:3189-3195): the RL list's
    rule (``movement._runs_onto_bridge_off_pavement``) and her unit paths'
    (``princess_paths._longest_paths``); 2026-12-16-port-t601-bridges."""
    if mp <= walk or first or (nx, ny) == start:
        return False
    from megamek_gym.sim.movement import _board_move_sets, _pavement_step_onto_bridge
    bridges = _board_move_sets(board)[3]
    return (nx, ny) in bridges and not _pavement_step_onto_bridge(board, x, y, nx, ny, d)


def _bridge_run_cut(unit: Unit, board: Board, steps: str, step_mp: tuple, walk: int) -> int:
    """The index of the first step of a ground path given by its steps
    (``steps_move``'s form) that ``_bridge_run_refused`` refuses, or
    ``len(steps)``: from it on every step is ``MOVE_ILLEGAL``."""
    from megamek_gym.sim.movement import _board_move_sets
    if not _board_move_sets(board)[3]:
        return len(steps)
    x, y, f = unit.x, unit.y, unit.facing
    for i, c in enumerate(steps):
        if c == "R":
            f = (f + 1) % 6
        elif c == "L":
            f = (f + 5) % 6
        elif c == "F":
            nx, ny = translated(x, y, f)
            if _bridge_run_refused(board, x, y, nx, ny, f, step_mp[i], walk, i == 0,
                                   (unit.x, unit.y)):
                return i
            x, y = nx, ny
    return len(steps)


def _paved_hexes(board: Board) -> set:
    """The hexes ``board.has_pavement`` holds for, kept on the board until its
    terrain changes (a collapse)."""
    got = getattr(board, "_longrange_paved", None)
    if got is None or got[0] != board._terrain_generation:
        got = (board._terrain_generation,
               {(px, py) for px in range(board.width) for py in range(board.height)
                if board.has_pavement(px, py)})
        board._longrange_paved = got
    return got[1]


def steps_move(unit: Unit, board: Board, steps: str, step_mp: tuple, legal: bool,
               tag: dict, ctx: _ListContext | None = None) -> dict:
    """A ground path given by its steps (after ``CLIMB_MODE_ON``; ``U`` get
    up, ``L`` / ``R`` turn, ``F`` forward) and the MP used after each, as a
    move dict of ``princess_paths.candidate_paths``' shape. Its success
    probability: the water-entry rolls and, for a run over pavement, the skid
    rolls, as her other paths (``princess_paths._longest_paths``); the roll
    for running with a damaged gyro / hip is the caller's
    (``long_range_list``)."""
    if ctx is None:
        ctx = _ListContext(unit, board)
    x, y, f, path = _replay(unit, steps)
    mp = step_mp[-1] if step_mp else 0
    psr, wet = _water_psr(unit, board, path, ctx.piloting)
    # a legal path past run MP within sprint MP: a sprint (MOVE_SPRINT,
    # MoveStep.java:2165) -- but only while running is allowed: a step into
    # water prohibits it (MoveStep.java:670-705, kept by every later step),
    # and the sprint branch needs isRunAllowed() as the run branch does. Such
    # a path is legal past walk MP only by the first-step amnesty
    # (MoveStep.java:2329-2338), which makes it MOVE_RUN, not a sprint (as
    # does the amnesty past sprint MP, or with the option off). A sprint path
    # therefore enters no water and has no water roll to make at +2.
    is_sprint = legal and ctx.sprint and ctx.run < mp <= ctx.top and not wet
    if board.has_any_pavement and path and mp > ctx.walk:
        paved = _paved_hexes(board)
        if (unit.x, unit.y) in paved or not paved.isdisjoint(path):
            psr *= (ctx.skid_sprint() if is_sprint else ctx.skid())(path, 0)
    m = {"dest_x": x, "dest_y": y, "facing": f, "mp_used": mp, "hexes_moved": len(path),
         "success_probability": psr, "path": path, "backward_mask": 0, "bfs_pass": "forward",
         "long_range": True, "steps": steps, "step_mp": tuple(step_mp), **tag}
    if is_sprint:
        m["is_sprint"] = True
    if not legal:
        m["illegal"] = True
    return m


def path_move(unit: Unit, board: Board, lp: LongPath, n: int,
              ctx: _ListContext | None = None) -> dict:
    """The first *n* steps of a long-range path as a move dict
    (``steps_move``). A ground long-range path starts with a
    ``CLIMB_MODE_ON`` step on her start hex (``"climb_start"``); a jump path
    clipped to nothing is the empty path."""
    legal = not n or lp.step_legal[n - 1]
    return steps_move(unit, board, lp.steps[:n], lp.step_mp[:n], legal,
                      {} if lp.jumping else {"climb_start": True}, ctx)


def _decoration_search(unit: Unit, board: Board, enemy_xy, steps: str, step_mp: tuple,
                       max_mp: int) -> list[tuple]:
    """``PathDecorator.generatePossiblePaths`` (PathDecorator.java:171-178):
    a forward ``LongestPathFinder`` within *max_mp* started from the path
    *steps* (MP after each step: *step_mp*) instead of the empty path, read
    back with ``getLongestComputedPaths``: per node (hex, facing) the last
    path of its deque, in the path-cost map's order, as ``(steps, step_mp,
    run_blocked at each step)``.

    The same search as ``movement._facing_bfs_deque(java_search=True)``,
    which starts from the unit's state only (``princess_paths
    ._longest_paths``; its notes on Java's queue order, the relaxation and
    the run-prohibited paths apply): candidates leave Java's
    ``PriorityQueue`` by (MP, most hexes), are relaxed against the top of
    their node's deque (``candidateIsWorseThanTopOfStack``), and an accepted
    path queues a turn right, a turn left (never back, at most three one
    way; free until the first hex step after a get-up) and a forward step
    (``movement._step_target``). Here each path also carries its steps, which
    ``MovePath.clipToPossible`` needs when a path that is no legal move is
    ranked (``clip_move``)."""
    from megamek_gym.sim.movement import (
        _MAX_CONSEC_TURNS, _PSR_PROBS, _java_node_order, _java_pq_pop, _java_pq_push,
        _search_cost_table, _step_target,
    )
    b = board
    x, y, f, path = _replay(unit, steps)
    _psr, wet = _water_psr(unit, b, path)
    wets = []
    seen_wet = False
    px, py, pf = unit.x, unit.y, unit.facing
    for c in steps:
        if c == "F":
            px, py = translated(px, py, pf)
            if b._depth[px][py] > 0 and not b.on_bridge_deck(px, py):
                seen_wet = True
        elif c == "R":
            pf = (pf + 1) % 6
        elif c == "L":
            pf = (pf + 5) % 6
        wets.append(seen_wet)
    last, consec = "", 0
    if steps:
        last = steps[-1]
        if last in "LR":
            while consec < len(steps) and steps[-1 - consec] == last:
                consec += 1
    just_stood = steps.startswith("U") and "F" not in steps
    mp0 = step_mp[-1] if step_mp else 0
    piloting = unit.base_piloting_target()
    nb, cost_t, ediff = b.neighbor_table, _search_cost_table(b), b.elev_diff_table
    heap: list = []
    # entry: (mp, -hexes, x, y, facing, last step, turns in a row, just stood,
    #         steps, step_mp, wet flags)
    _java_pq_push(heap, (mp0, -len(path), x, y, f, last, consec, just_stood, steps,
                         tuple(step_mp), tuple(wets)))
    tops: dict = {}
    accepted: dict = {}
    while heap:
        e = _java_pq_pop(heap)
        mp, nhm, cx, cy, cf, lst, cons, js, st, smp, sw = e
        hm = -nhm
        node = (cx, cy, cf)
        top = tops.get(node)
        if top is not None:
            top_mp, top_hm = top
            if top_mp > mp or top_hm > hm or top_hm == hm or top_mp == mp:
                continue
        tops[node] = (mp, hm)
        accepted[node] = e
        t_mp = mp if js else mp + 1
        if lst != "L" and not (lst == "R" and cons >= _MAX_CONSEC_TURNS) and t_mp <= max_mp:
            _java_pq_push(heap, (t_mp, nhm, cx, cy, (cf + 1) % 6, "R",
                                 cons + 1 if lst == "R" else 1, js, st + "R", smp + (t_mp,),
                                 sw + (sw[-1] if sw else False,)))
        if lst != "R" and not (lst == "L" and cons >= _MAX_CONSEC_TURNS) and t_mp <= max_mp:
            _java_pq_push(heap, (t_mp, nhm, cx, cy, (cf + 5) % 6, "L",
                                 cons + 1 if lst == "L" else 1, js, st + "L", smp + (t_mp,),
                                 sw + (sw[-1] if sw else False,)))
        step = _step_target(b, nb, cost_t, ediff, b._bridge_cf, b._bldg_cf, b._depth,
                            cx, cy, cf, False, enemy_xy, unit.x, unit.y, 0, piloting,
                            _PSR_PROBS)
        if step:
            nx, ny, cost, wet_step, _mult, _back = step
            if mp + cost <= max_mp:
                _java_pq_push(heap, (mp + cost, nhm - 1, nx, ny, cf, "F", 0, False, st + "F",
                                     smp + (mp + cost,),
                                     sw + ((sw[-1] if sw else False) or wet_step,)))
    return [(accepted[k][8], accepted[k][9], accepted[k][10]) for k in _java_node_order(accepted)]


def _ground_step_legal(unit: Unit, steps: str, step_mp: tuple, wets: tuple,
                       ctx: _ListContext | None = None) -> tuple:
    """Per step of a ground path: is its movement type legal (``_mp_legal``)."""
    if ctx is None:
        walk, run, prone = unit.walk_mp, unit.run_mp, unit.prone
    else:
        walk, run, prone = ctx.walk, ctx.top, ctx.prone
    # _mp_legal's last clause: the first-step amnesty of a unit that is not prone
    amnesty = walk > 0 and not prone
    out = []
    for i, c in enumerate(steps):
        mp = step_mp[i]
        if mp <= walk or (mp <= run and not wets[i]):
            out.append(True)
        else:
            out.append(amnesty and c == "F" and i == 0)
    return tuple(out)


def _jump_psr(unit: Unit, board: Board, x: int, y: int) -> float:
    """Success probability of a jump's landing rolls, as
    ``movement._enumerate_jump_moves``: landing with a damaged gyro / leg
    (``checkLandingWithDamage``) and landing in water."""
    from megamek_gym.sim.movement import (
        _PSR_PROBS, jump_water_psr_modifier, landing_roll_needed, terrain_psr_modifier,
    )
    base = unit.base_piloting_target()
    p = 1.0
    if landing_roll_needed(unit):
        p = _PSR_PROBS.get(base + terrain_psr_modifier(board, x, y), 0.0)
    depth = board._depth[x][y]
    if depth > 0 and not board.on_bridge_deck(x, y):
        p = p * _PSR_PROBS.get(base + jump_water_psr_modifier(depth), 0.0)
    return p


def _jump_move(unit: Unit, board: Board, x: int, y: int, facing: int, steps: int,
               legal: bool, tag: dict) -> dict:
    m = {"dest_x": x, "dest_y": y, "facing": facing, "mp_used": steps, "hexes_moved": steps,
         "success_probability": _jump_psr(unit, board, x, y),
         "path": ((unit.x, unit.y), (x, y)), "is_jump": True, "long_range": True, **tag}
    if not legal:
        m["illegal"] = True
    return m


def jump_path_move(unit: Unit, board: Board, lp: LongPath, n: int,
                   enemy_xy: tuple[int, int] | None) -> dict:
    """The first *n* steps of a jump long-range path as a jump move dict. A
    legal move when its last step is one (``step_legal``) and its hex a legal
    end (``MoveStep.isLegalEndPos``): at least one hex jumped, not the
    enemy's hex (*enemy_xy*: where the enemy stood when the path was
    found)."""
    steps = lp.steps[:n]
    x, y, f, path = _replay(unit, steps)
    legal = bool(path) and lp.step_legal[n - 1] and (x, y) != enemy_xy
    m = _jump_move(unit, board, x, y, f, len(path), legal, {"steps": steps})
    return m


def decorate_jump(unit: Unit, board: Board, lp: LongPath, n: int,
                  enemy_xy: tuple[int, int] | None) -> list[dict]:
    """``PathDecorator.decorateJumpPath`` (PathDecorator.java:77-106): every
    path a ``LongestPathFinder`` finds from the clipped jump path within her
    jump MP (``CachedEntityState.getJumpMP``), unfiltered.

    A jumping path's MP and hexes moved are both its number of hex steps and
    its turns are free, so the pathfinder's relaxation
    (``candidateIsWorseThanTopOfStack``) keeps, per hex and facing, one path
    for every step count that reaches it and reads back the one with the
    most steps. Such a path is a legal move only when it is as long as the
    distance from her start hex to its end (``MovePath.performIllegalCheck``,
    MovePath.java:486-494) — in practice the hexes exactly her jump MP away,
    or the clipped path's own hex. The search steps through
    ``MoveStep.isMovementPossible``: a step whose movement type is a jump may
    not rise above start altitude + available jump MP (:3524-3539); a step
    that is no legal jump step is held to a walker's two levels, a building
    hex counting as its ground level for a unit that began the move on the
    ground (:3172-3178, :3336-3348).

    Not reproduced: which of several equal candidates (same step count, a
    turn or a hex step) reaches a hex and facing first is Java's queue order;
    here hex steps come before turns. It decides the path's steps, not its
    end, MP or legality.
    """
    from megamek_gym.sim.movement import jump_mp_with_terrain
    b = board
    sx, sy = unit.x, unit.y
    max_mp = unit.jump_mp
    avail = jump_mp_with_terrain(unit, b)
    start_rel = _own_elevation(unit, b)
    start_abs = b._elev[sx][sy] + start_rel
    on_ground = start_rel == 0
    steps0 = lp.steps[:n]
    x0, y0, f0, path0 = _replay(unit, steps0)
    k = len(path0)

    def jelev(x, y):
        return jump_elevation(b, x, y, start_abs + avail)

    def typed_jump(x, y, s) -> bool:
        return (0 < s <= avail and s <= b.hex_distance(sx, sy, x, y)
                and b._elev[x][y] + b._bldg_elev[x][y] <= start_abs + unit.jump_mp
                and b._elev[x][y] + jelev(x, y) <= start_abs + avail)

    def dest_alt(x, y):
        if b._bldg_cf[x][y] > 0 and on_ground and b._bridge_cf[x][y] <= 0:
            return b._elev[x][y] - b._depth[x][y]
        return b._elev[x][y] + jelev(x, y)

    def possible(px, py, x, y, typed: bool) -> bool:
        da = dest_alt(x, y)
        if typed:
            return da <= start_abs + avail
        sa = b._elev[px][py] + jelev(px, py) if (px, py) != (sx, sy) or k else start_abs
        return abs(sa - da) <= 2

    # trailing turns of the start path (the turn limits of NextStepsAdjacencyMap)
    last, consec = "", 0
    if steps0 and steps0[-1] in "LR":
        last = steps0[-1]
        while consec < len(steps0) and steps0[-1 - consec] == last:
            consec += 1
    seed_typed = bool(path0) and lp.step_legal[n - 1]
    # node -> (steps, typed) of its longest path so far
    best: dict[tuple[int, int, int], tuple[int, bool]] = {}
    layer: dict[tuple[int, int, int], tuple[str, int, bool]] = {(x0, y0, f0): (last, consec, seed_typed)}
    s = k
    while layer:
        # turns in the hex (free; never back, at most three one way)
        queue = list(layer.items())
        i = 0
        while i < len(queue):
            (x, y, f), (lst, cons, typed) = queue[i]
            i += 1
            for t, df in (("R", 1), ("L", 5)):
                if lst and lst != t and lst in "LR":
                    continue
                if lst == t and cons >= 3:
                    continue
                node = (x, y, (f + df) % 6)
                if node in layer or not possible(x, y, x, y, typed):
                    continue
                layer[node] = (t, cons + 1 if lst == t else 1, typed)
                queue.append((node, layer[node]))
        for node, (_l, _c, typed) in layer.items():
            best[node] = (s, typed)
        nxt: dict = {}
        if s < max_mp:
            for (x, y, f), (_l, _c, _typed) in layer.items():
                nx, ny = translated(x, y, f)
                if not _on_board(b, nx, ny) or (nx, ny, f) in nxt:
                    continue
                typed = typed_jump(nx, ny, s + 1)
                if possible(x, y, nx, ny, typed):
                    nxt[(nx, ny, f)] = ("F", 0, typed)
        layer = nxt
        s += 1
    out = []
    for (x, y, f), (steps, typed) in best.items():
        legal = typed and steps > 0 and (x, y) != enemy_xy
        out.append(_jump_move(unit, b, x, y, f, steps, legal, {"decoration": max_mp}))
    return out


def desired_mps(unit: Unit) -> list[int]:
    """``PathDecorator.decorateGroundPath``'s MP set (PathDecorator.java:124-
    130) for a mek without MASC: sprint (twice its walk MP, its run MP with a
    hip hit: Mek.getSprintMP, Mek.java:1050-1069), run and walk MP — distinct
    values, ascending (the sim's order: the Java set is a ``HashSet<Integer>``
    feeding a ``HashSet<MovePath>``, whose order is not reproducible)."""
    sprint = unit.sprint_mp     # Unit.has_hip_crit: Mek.hasHipCrit
    return sorted({sprint, unit.run_mp, unit.walk_mp})


def decorate(unit: Unit, board: Board, lp: LongPath, n_clip: int,
             enemy_xy: tuple[int, int] | None, ctx: _ListContext | None = None,
             enemy_occupant=None) -> list[dict]:
    """``PathDecorator.decorateGroundPath`` (PathDecorator.java:112-153): for
    each MP of ``desired_mps`` the clipped path cut back to that MP
    (``clipToDesiredMP``: last steps removed while it uses more) and every
    path a ``LongestPathFinder`` (forward) finds from there within it
    (``_decoration_search``), unfiltered: a path that is no legal move (beyond
    run MP: the sprint-MP search; run-prohibited beyond walk MP) is in the
    list with ``"illegal": True`` (``PathRanker.validatePaths`` drops it,
    PathRanker.java:218-220). *enemy_xy*: the enemy's hex now (the search
    compiles its steps on the current game); *enemy_occupant*: the enemy
    there as ``movement.stacking_occupant`` gives it (None: where its hex
    puts a unit), for ``Compute.isEnemyIn`` on a path from inside."""
    if ctx is None:
        ctx = _ListContext(unit, board)
    out: list[dict] = []
    seeds_seen: set[int] = set()
    tag = {} if lp.jumping else {"climb_start": True}
    # A mek inside a building: the decoration search is the default one,
    # planned without the steps' elevations (scope step B7). Java's
    # ``LongestPathFinder`` never expands a step ``isMovementPossible``
    # refuses (``MovePathLegalityFilter``, MovePathLegalityFilter.java:55-95),
    # so a path through one is not in its results: left out here
    # (``inside.judge_steps`` at Java's elevations, ``Compute.isEnemyIn``
    # with the enemy where it stands now). A step ``compileIllegal``'s climb
    # check rejects is expanded (the filter judges ``isMovementPossible``
    # only) and compiles to MOVE_ILLEGAL with every later step: such a path
    # is listed as illegal (``validatePaths`` drops it).
    own_inside = None
    if board.has_any_building:
        from megamek_gym.sim.elevation import in_building, unit_elevation
        if in_building(unit, board):
            own_inside = unit_elevation(unit, board)
            enemy_lv = _enemy_levels(board, enemy_xy, enemy_occupant)
    for mp in desired_mps(unit):
        n = n_clip
        while n > 0 and lp.step_mp[n - 1] > mp:
            n -= 1
        seed = lp.steps[:n]
        if unit.prone and not seed:
            # the get-up step alone is over this MP: the search starts from
            # the prone unit, which can stay down or turn lying down
            # (NextStepsAdjacencyMap: a prone path's neighbours are its turns
            # and the get-up; princess_paths._prone_paths)
            from megamek_gym.sim.princess_paths import _prone_paths
            for m in _prone_paths(unit, ctx.sprint):
                if m["mp_used"] > mp:
                    continue
                if m["mp_used"] == 0:
                    if n in seeds_seen:
                        continue
                    seeds_seen.add(n)
                out.append(dict(m, long_range=True, decoration=mp, **tag))
            continue
        for steps, step_mp, wets in _decoration_search(unit, board, enemy_xy, seed,
                                                       lp.step_mp[:n], mp):
            # The search's start path is one of its results while nothing
            # longer reaches its node. Java collects the results in a
            # HashSet<MovePath>, and two start paths cut to the same step are
            # equal there (MovePath.equals compares the step lists, and the
            # clones share their MoveStep objects, MovePath.copyFields; a path
            # the search extends holds new steps): it is in the set once.
            if steps == seed:
                if n in seeds_seen:
                    continue
                seeds_seen.add(n)
            climb_illegal = len(steps)
            if own_inside is not None:
                from megamek_gym.sim.inside import judge_steps
                # the start path's steps are compiled already (with the enemy
                # where the long-range path was found): only the new ones
                refused, climb_illegal = judge_steps(board, unit.x, unit.y, unit.facing,
                                                     own_inside, steps, enemy_lv, n)
                if refused < len(steps):
                    continue
            legal = _ground_step_legal(unit, steps, step_mp, wets, ctx)
            # a run onto a bridge deck off its exits (2026-12-16-port-t601-bridges):
            # that step and every one after it
            climb_illegal = min(climb_illegal,
                                _bridge_run_cut(unit, board, steps, step_mp, ctx.walk))
            if climb_illegal < len(steps):
                legal = legal[:climb_illegal] + (False,) * (len(steps) - climb_illegal)
            m = steps_move(unit, board, steps, step_mp, not legal or legal[-1],
                           {"decoration": mp, "step_legal": legal, **tag}, ctx)
            out.append(m)
    return out


def clip_move(unit: Unit, board: Board, m: dict, run_p: float = 1.0,
              ctx: _ListContext | None = None) -> dict | None:
    """``MovePath.clipToPossible`` on a path of the long-range list that is no
    legal move, as the ranker does to every path it scores
    (``SharedUtility.doPSRCheck``, SharedUtility.java:219, on
    ``BasicPathRanker.rankPath``'s copy, :851): the path up to its first step
    of an illegal movement type. Only for the paths that carry their steps
    (the ground decorations); None for another illegal path (``long_range_list``
    notes which).

    Java cuts the copy only (``pathCopy``, BasicPathRanker.java:833; the
    ``RankedPath`` holds it, :1086) and scores three terms on the path as
    listed: the unmoved-enemy estimate (:891), the distance of the aggression
    term (:974) and the enemies' median (:1001). ``"clipped_from"`` keeps the
    listed path's end hex and facing for them (``princess.score_move_parts``)."""
    if not m.get("illegal"):
        return m
    legal = m.get("step_legal")
    if legal is None:
        return None
    n = 0
    for ok in legal:
        if not ok:
            break
        n += 1
    tag = {k: m[k] for k in ("decoration", "climb_start") if k in m}
    c = steps_move(unit, board, m["steps"][:n], m["step_mp"][:n], True,
                   {**tag, "clipped_from": (m["dest_x"], m["dest_y"], m["facing"])}, ctx)
    if ctx is not None:
        c["success_probability"] *= ctx.run_p(c)    # running with a damaged gyro / hip
    elif run_p < 1.0 and c["mp_used"] > unit.walk_mp:
        c["success_probability"] *= run_p
    return c


def similar_unit_paths(unit_paths: list[dict], board: Board, destination: tuple[int, int],
                       pruned: dict) -> list[dict]:
    """``PathEnumerator.getSimilarUnitPaths`` (PathEnumerator.java:598-623):
    her unit paths that end within 2 of the pruned path's distance to the
    long-range path's destination and use within 2 MP of its MP."""
    dx, dy = destination
    dist = board.hex_distance(dx, dy, pruned["dest_x"], pruned["dest_y"])
    return [m for m in unit_paths
            if abs(board.hex_distance(dx, dy, m["dest_x"], m["dest_y"]) - dist) <= 2
            and abs(m["mp_used"] - pruned["mp_used"]) <= 2]


class LongRange(NamedTuple):
    """What ``getMovePathsAndSetNecessaryTargets`` returns for a non-engaged
    unit. *result*: ``"long"`` (the long-range list), ``"nopath"`` (no
    long-range path: her unit paths, behaviour ``NoPathToDestination``) or
    ``"unitpaths"`` (a clipped path ends in sight of the leveling target: her
    unit paths). *paths*: the list to rank. *level_target*: the hex Java adds
    to her fire-control targets, if any. *groups*: per long-range path
    (sorted) ``(path, pruned move, decorations, similar unit paths)``."""
    result: str
    paths: list
    level_target: tuple | None
    groups: list


def long_range_list(unit: Unit, board: Board, long_paths: list[LongPath],
                    unit_paths: list[dict], enemy_xy: tuple[int, int] | None,
                    sees_target=None,
                    calc_enemy_xy: tuple[int, int] | None = None,
                    enemy_occupant=None, sprint: bool = False) -> LongRange:
    """``Princess.getMovePathsAndSetNecessaryTargets`` for a unit that is not
    engaged (Princess.java:2955-3028). *long_paths*: her long-range paths as
    last computed ([ground, jump], None entries left out). *unit_paths*: her
    unit paths (``getUnitPaths``). *enemy_xy*: the enemy's hex now (the
    decorations are searched on the game as it is); *calc_enemy_xy*: its hex
    when the long-range paths were found (default: the same).
    *sees_target(end hex, target hex)*: Java's line-of-sight test from a
    clipped path's end to the leveling target. *enemy_occupant*: the enemy on
    *enemy_xy* (``decorate``). *sprint*: the TacOps sprinting option is on
    (*long_paths* found with it, ``find_path``): the clipped path and the
    decorations past run MP within sprint MP are legal moves, sprints
    (``"is_sprint"``; PathDecorator.java:132 with ``MoveStep.canUseSprint``)."""
    if calc_enemy_xy is None:
        calc_enemy_xy = enemy_xy
    if not long_paths:
        return LongRange("nopath", unit_paths, None, [])
    ordered = sort_long_paths(long_paths)
    level = ordered[0].to_level[0] if ordered[0].leveling else None
    ctx = _ListContext(unit, board, sprint)
    out: list[dict] = []
    groups = []
    for lp in ordered:
        n = clip_to_possible(lp, unit, calc_enemy_xy)
        # a jump path clipped to nothing has lost its START_JUMP step: an
        # empty path, decorated as a ground path (PathDecorator.java:59-70)
        jumping = lp.jumping and n > 0
        if jumping:
            pruned = jump_path_move(unit, board, lp, n, calc_enemy_xy)
        else:
            pruned = path_move(unit, board, lp, n, ctx)
        if level is not None and sees_target is not None \
                and sees_target((pruned["dest_x"], pruned["dest_y"]), level):
            return LongRange("unitpaths", unit_paths, level, groups)
        if jumping:
            deco = decorate_jump(unit, board, lp, n, enemy_xy)
        else:
            deco = decorate(unit, board, lp, n, enemy_xy, ctx, enemy_occupant)
        # "if there is a bad guy in the last step, clip to one step short and
        # see if we can't get around" (PathDecorator.java:95-104, :143-152)
        if n and enemy_xy is not None and (pruned["dest_x"], pruned["dest_y"]) == enemy_xy:
            if jumping:
                deco += decorate_jump(unit, board, lp, n - 1, enemy_xy)
            else:
                deco += decorate(unit, board, lp, n - 1, enemy_xy, ctx, enemy_occupant)
        if not jumping:
            for m in [pruned] + deco:
                rp = ctx.run_p(m)
                if rp < 1.0:
                    m["success_probability"] *= rp
        similar = similar_unit_paths(unit_paths, board, lp.destination, pruned)
        out.append(pruned)
        out += deco
        out += similar
        groups.append((lp, pruned, deco, similar))
    return LongRange("long", out, level, groups)


# ---------------------------------------------------------------------------
# PathRanker.rankPaths: which list she ranks
# ---------------------------------------------------------------------------

def unvalidated_list(unit: Unit, board: Board, paths: list[dict], reached: list[dict],
                     sprint: bool = False) -> list[dict]:
    """The long-range list as the ranker scores it when ``validatePaths``
    passed none of the list before it (PathRanker.java:271-273): every path,
    a path that is no legal move cut to its legal steps (``clip_move``:
    ``BasicPathRanker.rankPath`` scores a copy that ``SharedUtility
    .doPSRCheck`` has run ``clipToPossible`` on), each with the success
    probability the cache gives its key — the first of: a path of the
    validated list that reached the fall check (*reached*, already cached),
    then the paths of this list in order (``getMovePathSuccessProbability``:
    the cache is keyed by the path as listed, and the value is of its clipped
    copy's rolls).

    Not reproduced: an illegal path that does not carry its steps (a jump
    decoration: the jump search here does not keep Java's step order) is
    left out."""
    from megamek_gym.sim.princess_paths import _path_key
    run_p = 1.0     # the context's (ctx.run_p)
    ctx = _ListContext(unit, board, sprint)
    cached: dict = {}
    for m in reached:
        cached.setdefault(_path_key(m), m["success_probability"])
    out = []
    for m in paths:
        c = clip_move(unit, board, m, run_p, ctx)
        if c is None:
            continue
        own = c.get("psr_raw", c["success_probability"])
        p = cached.setdefault(_path_key(m), own)
        if p != c["success_probability"]:
            # the move rolls on the path's own steps (``psr_raw``, validate_paths)
            c = dict(c, success_probability=p, psr_raw=own)
        out.append(c)
    return out


ENGAGED = "Engaged"
MOVE_TO_CONTACT = "MoveToContact"
NO_PATH = "NoPathToDestination"


def first_use_paths(behavior: str, long_paths, contact_paths) -> list:
    """Her long-range paths as their first use finds them
    (``PathEnumerator.getLongRangePathsFor``, PathEnumerator.java:716-729:
    built lazily, with the behaviour the tracker holds then): under
    ``MoveToContact`` *contact_paths()* (hot spots or the far edge,
    ``contact_destinations``) when given, else *long_paths()* (the enemy's
    hex and ring)."""
    if contact_paths is not None and behavior == MOVE_TO_CONTACT:
        return contact_paths()
    return long_paths()


class Choice(NamedTuple):
    """One ``PathRanker.rankPaths`` call, the recursion included. *paths*: the
    list she picks from, *keys*: their order keys (``princess._order_keys``),
    *behavior*: her behaviour when the pick is made (``UnitBehavior``),
    *no_valid*: ``validatePaths`` passed none of her unit paths, *long_range*:
    the last ``LongRange`` built (None: never asked for)."""
    paths: list
    keys: list
    behavior: str
    no_valid: bool
    long_range: LongRange | None


def ranked_list(unit: Unit, board: Board, unit_paths: list[dict],
                enemy_xy: tuple[int, int] | None, long_paths, keys_fn,
                damage_at_1: float, max_range: int | None = None,
                sees_target=None,
                calc_enemy_xy: tuple[int, int] | None = None,
                others: dict | None = None, enemy_occupant=None,
                sprint: bool = False, contact_paths=None) -> Choice:
    """The list Princess picks her move from (``PathRanker.rankPaths``,
    PathRanker.java:100-185, with ``validatePaths``, :187-276).

    Her unit paths that pass ``validatePaths`` are ranked. If none passes, the
    long-range list is ranked as it is (:271-273). If no ranked path has
    expected damage, she could do damage at range 1 and her behaviour is still
    ``Engaged``, it becomes ``MoveToContact`` and the long-range list is
    ranked instead, validated like any list (:156-168; none valid: the list
    as it is). ``getMovePathsAndSetNecessaryTargets`` gives her unit paths
    back when she has no long-range path — her behaviour is then
    ``NoPathToDestination`` (Princess.java:2966-2971), which also stops the
    switch — and when a clipped path sees the leveling target.

    *unit_paths*: ``PathEnumerator.getUnitPaths`` for her
    (``princess_paths``); *enemy_xy*: the closest enemy's hex now;
    *long_paths()*: her long-range paths (``RoundPaths.long_paths``), found
    with the enemy on *calc_enemy_xy* (``RoundPaths.calc_hex``);
    *keys_fn(paths)*: ``(rank, hexes moved, expected damage)`` per path;
    *damage_at_1*: ``FireControl.getMaxDamageAtRange(mover, 1, false,
    false)``; *others*: hex -> total weight of the other units standing there
    (the collapse rule, ``princess_paths.will_building_collapse``);
    *enemy_occupant*: the enemy on *enemy_xy* as
    ``movement.stacking_occupant`` gives it (``decorate``); *sprint*: the
    TacOps sprinting option is on (``long_range_list``; *long_paths()* found
    with it); *contact_paths()*: her long-range paths when they are first
    used under ``MoveToContact`` (``RoundPaths.contact_paths``: the hot spots
    or the far edge, ``contact_destinations``). The paths are built at their
    first use and kept: a list first built while she is ``Engaged`` (no valid
    unit path) is the ring's (*long_paths()*) for the rest of the call. None:
    *long_paths()* in both cases (the pre-merge Java, which found them with
    her unit paths).
    """
    from megamek_gym.sim.princess_paths import validate_paths
    state = {"behavior": ENGAGED, "lr": None}

    def long_list() -> list[dict]:
        # getMovePathsAndSetNecessaryTargets(mover, true); the same inputs
        # give the same list, so it is built once per call of ranked_list
        # (the dicts are shared: neither validation nor ranking edits them)
        lr = state["lr"]
        if lr is None:
            lr = long_range_list(unit, board,
                                 first_use_paths(state["behavior"], long_paths, contact_paths),
                                 unit_paths, enemy_xy, sees_target,
                                 calc_enemy_xy, enemy_occupant, sprint)
        state["lr"] = lr
        if lr.result == "nopath":
            state["behavior"] = NO_PATH
        return lr.paths

    if not unit_paths:
        return Choice([], [], ENGAGED, False, None)
    reached: list = []
    valid = validate_paths(unit_paths, unit, board, enemy_xy, max_range, reached=reached,
                           others=others)
    no_valid = not valid
    if no_valid:
        valid = long_list()
        if state["lr"].result == "long":
            valid = unvalidated_list(unit, board, valid, reached, sprint)
    keys = keys_fn(valid)
    if (not any(k[2] > 0 for k in keys) and damage_at_1 > 0
            and state["behavior"] == ENGAGED):
        state["behavior"] = MOVE_TO_CONTACT
        again = long_list()
        if state["lr"].result == "long":
            # rankPaths(long-range list): validated; none valid: the list as it is
            reached = []
            valid = validate_paths(again, unit, board, enemy_xy, max_range,
                                   long_range=True, reached=reached, others=others)
            if not valid:
                valid = unvalidated_list(unit, board, again, reached, sprint)
            keys = keys_fn(valid)
        # else she got her unit paths back: the same validation and ranking
        # as the first pass, i.e. the list and keys at hand
    return Choice(valid, keys, state["behavior"], no_valid, state["lr"])

