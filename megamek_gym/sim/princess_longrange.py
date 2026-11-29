"""Princess's long-range paths: the list she ranks in ``MoveToContact``.

When none of her ranked paths has expected damage (and she could do damage at
range 1), or none passes ``validatePaths``, Java's Princess ranks another
list (``PathRanker.rankPaths``, PathRanker.java:156-168, :271-273):
``Princess.getMovePathsAndSetNecessaryTargets(mover, true)``
(Princess.java:2929-3029). This module builds that list.

* ``PathEnumerator.updateLongRangePaths`` (PathEnumerator.java:381-446), run
  whenever her unit paths are found (``recalculateMovesForWorker``, :329):
  the destinations are every targetable enemy's hex and its six neighbours
  (a crippled enemy is left out, :418-420), and
  ``DestructionAwareDestinationPathfinder.findPathToCoords`` searches one
  ground path and one jump path to them (``find_path``): an A* over hexes
  (one path kept per hex) ordered by MP + leveling cost + additional cost +
  distance / level / elevation difference to the *closest* destination
  (``closest_coords``), a facing term breaking near ties, legality judged by
  ``BoardEdgePathFinder.isLegalMove`` (elevation change, weak building /
  bridge), not by the move's own legality. The path runs on past her MP; a
  building hex stepped on by a step that is not a legal move (beyond her run
  MP, in practice) costs ``round(CF / damage at range 1) * run MP`` more
  ("leveling": she would shoot it down, ``BulldozerMovePath``).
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
from typing import NamedTuple

from megamek_gym.sim.board import Board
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


def unit_elevation(board: Board, x: int, y: int) -> int:
    """A mek's elevation in a hex, relative to the hex level, with climb mode
    on (the sim's only mode): on the bridge deck, on the roof, on the bottom
    of the water."""
    if board._bridge_cf[x][y] > 0:
        return board._bridge_elev[x][y]
    if board._bldg_elev[x][y] > 0:
        return board._bldg_elev[x][y]
    return -board._depth[x][y]


class _Search:
    """One ``findPathToCoords`` call."""

    def __init__(self, unit: Unit, board: Board, dests, closest, enemy_xy,
                 damage_at_1: float, jump: bool, jump_mp: int, clusters=None):
        self.unit, self.board = unit, board
        self.dests = set(dests)
        self.cx, self.cy = closest
        self.enemy_xy = enemy_xy
        self.damage_at_1 = damage_at_1
        self.jump = jump
        self.jump_mp = jump_mp
        self.walk_mp, self.run_mp = unit.walk_mp, unit.run_mp
        self.tonnage = unit.template.tonnage
        self.clusters = clusters
        b = board
        cx, cy = closest
        self.dest_level = b._elev[cx][cy]
        # Entity.elevationOccupied(destHex, ...) for a mek: hex.floor()
        # (Entity.java:3658-3671), an absolute level
        self.dest_floor = b._elev[cx][cy] - b._depth[cx][cy]
        self.dest_bldg = b._bldg_elev[cx][cy]
        self.dest_bridge = b._bridge_elev[cx][cy] if b._bridge_cf[cx][cy] > 0 else 0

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
        if mp <= self.run_mp and not run_blocked:
            return True
        # amnesty for the first step (a forward step, the unit not prone)
        return first_forward and self.walk_mp > 0 and not self.unit.prone

    def _note_illegal(self, n: dict) -> None:
        """``BulldozerMovePath.addStep`` (:109-138) after a step that leaves
        the path not a legal move: the hex's leveling cost, and 1 more for a
        water hex (a walker's)."""
        x, y = n["x"], n["y"]
        lev = leveling_cost(self.board, x, y, self.damage_at_1, self.run_mp)
        if lev > CANNOT_LEVEL:
            # coordLevelingCosts.put (a map), coordsToLevel.add (a list)
            n["lev"] = {**n["lev"], (x, y): lev}
            n["to_level"] = n["to_level"] + ((x, y),)
            n["lev_total"] = sum(n["lev"].values())
        if self.board._depth[x][y] > 0:
            n["add"] = {**n["add"], (x, y): 1}
            n["add_total"] = sum(n["add"].values())

    def start(self) -> dict | None:
        u, b = self.unit, self.board
        n = {"x": u.x, "y": u.y, "facing": u.facing, "mp": 0, "hexes": 0, "steps": "",
             "path": (), "step_mp": (), "step_legal": (), "lev": {}, "add": {},
             "lev_total": 0, "add_total": 0, "to_level": (), "elev": unit_elevation(b, u.x, u.y),
             "run_blocked": False, "legal": True, "stood": False, "moved": False}
        if self.jump:
            return n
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
                legal = mp <= self.jump_mp
            else:
                legal = self._mp_legal(mp, n["run_blocked"], False)
                # a turn in the enemy's hex is no legal end (stacking)
                if not (legal and not in_enemy_hex):
                    self._note_illegal(n)
            steps += t
            step_mp += (mp,)
            step_legal += (legal,)
        nx, ny = translated(x, y, facing)
        if not _on_board(b, nx, ny):
            return None                 # MoveLegalityIndicator.outOfBounds
        d = facing
        cost = b.mp_cost_table[x][y][d]
        src_abs = b._elev[x][y] + p["elev"]
        dest_rel = unit_elevation(b, nx, ny)
        dest_abs = b._elev[nx][ny] + dest_rel
        change = dest_abs - src_abs
        bldg_cf, bridge_cf = b._bldg_cf[nx][ny], b._bridge_cf[nx][ny]
        weak = (bldg_cf > 0 and bldg_cf < self.tonnage) or (bridge_cf > 0 and bridge_cf < self.tonnage)
        if self.jump:
            mp += 1
            step_ok = True
            legal = mp <= self.jump_mp
            run_blocked = False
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
        n.update(x=nx, y=ny, facing=facing, mp=mp, hexes=p["hexes"] + 1, steps=steps + "F",
                 path=p["path"] + ((nx, ny),), step_mp=step_mp + (mp,),
                 step_legal=step_legal + (legal,), elev=dest_rel, run_blocked=run_blocked,
                 legal=legal, stood=False, moved=True)
        if self.jump:
            # a jump that comes down in water loses jump MP next turn
            # (BulldozerMovePath.addStep :140-158), not over a bridge hex
            if bridge_cf <= 0:
                depth = b._depth[nx][ny]
                extra = None
                if depth == 1:
                    extra = self.jump_mp - self.torso_jets
                elif depth > 1:
                    extra = self.jump_mp
                if extra is not None and n["add"].get((nx, ny)) != extra:
                    n["add"] = dict(n["add"])
                    n["add"][(nx, ny)] = extra
                    n["add_total"] = sum(n["add"].values())
            n["mli"] = (change, weak)
            return n
        if not legal:
            self._note_illegal(n)
        n["mli"] = (change, weak)
        return n

    torso_jets = 0

    def run(self) -> LongPath | None:
        start = self.start()
        if start is None:
            return None
        # TreeSet<BulldozerMovePath> under the comparator: one element per
        # key, the first one added; pollFirst = the smallest key
        cands: dict[tuple, dict] = {self.key(start): start}
        shortest: dict[tuple[int, int], tuple] = {(start["x"], start["y"]): self.key(start)}
        best = best_key = None
        maximum = _INT_MAX
        while cands:
            k = min(cands)
            cur = cands.pop(k)
            for turns in _TURNS:
                ch = self.child(cur, turns)
                if ch is None:
                    continue
                change, weak = ch.pop("mli")
                needs_leveling = bool(ch["lev"])
                if self.jump:
                    # legalJumpMove: in bounds and not too high (jump MP)
                    accept = change <= self.jump_mp
                    if accept and abs(change) > self.jump_mp and not self._share_cluster(ch):
                        continue        # irreversibleJumpDown into another cluster
                else:
                    accept = (not weak) or needs_leveling     # mli.isLegal() || canLevel
                ck = self.key(ch)
                xy = (ch["x"], ch["y"])
                seen = shortest.get(xy)
                if ((seen is None or seen > ck) and accept
                        and ch["mp"] + ch["lev_total"] < maximum):
                    shortest[xy] = ck
                    cands.setdefault(ck, ch)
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

    def _share_cluster(self, ch: dict) -> bool:
        raise NotImplementedError


def find_path(unit: Unit, board: Board, dests: list[tuple[int, int]],
              enemy_xy: tuple[int, int] | None, damage_at_1: float,
              jump: bool = False) -> LongPath | None:
    """``DestructionAwareDestinationPathfinder.findPathToCoords`` (:71-144)."""
    closest = closest_coords(dests, unit, board, damage_at_1)
    if closest is None:
        return None
    return _Search(unit, board, dests, closest, enemy_xy, damage_at_1, jump, 0).run()


# ---------------------------------------------------------------------------
# getMovePathsAndSetNecessaryTargets: the list she ranks
# ---------------------------------------------------------------------------

def sort_long_paths(paths: list[LongPath]) -> list[LongPath]:
    """``bulldozerPaths.sort(new MPCostComparator())`` (Princess.java:2973;
    BulldozerMovePath.java:331-347): MP + leveling + additional cost, then
    hexes moved; a stable sort of [ground, jump]."""
    return sorted(paths, key=lambda p: (p.mp + p.leveling_cost + p.additional_cost, p.hexes))


def clip_to_possible(lp: LongPath) -> int:
    """``MovePath.clipToPossible`` (MovePath.java:1130-1149): the number of
    leading steps kept, up to the first step whose movement type is illegal.
    (The last step of the whole path is also judged as an end position,
    ``getMovementType(isEndStep)``: a ground path's last step is illegal
    already when it ends on the enemy's hex.)"""
    n = 0
    for ok in lp.step_legal:
        if not ok:
            break
        n += 1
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


def _water_psr(unit: Unit, board: Board, path: tuple) -> tuple[float, bool]:
    """(success probability of the water-entry rolls of the hexes entered,
    whether any is water off a bridge deck) — as ``movement._step_target``."""
    from megamek_gym.sim.movement import _PSR_PROBS, water_psr_modifier
    piloting = unit.base_piloting_target()
    p, wet_any = 1.0, False
    for hx, hy in path:
        depth = board._depth[hx][hy]
        if depth > 0 and not board.on_bridge_deck(hx, hy):
            wet_any = True
            p = p * _PSR_PROBS.get(piloting + water_psr_modifier(depth), 0.0)
    return p, wet_any


def _seed(unit: Unit, board: Board, lp: LongPath, n: int) -> tuple:
    """The first *n* steps of *lp* as a ``movement._facing_bfs_deque`` seed."""
    from megamek_gym.sim.movement import (
        _STEP_FORWARD, _STEP_JS_TURN_LEFT, _STEP_JS_TURN_RIGHT, _STEP_NONE,
        _STEP_TURN_LEFT, _STEP_TURN_RIGHT,
    )
    steps = lp.steps[:n]
    x, y, f, path = _replay(unit, steps)
    mp = lp.step_mp[n - 1] if n else 0
    psr, wet = _water_psr(unit, board, path)
    # the trailing turns (MovePath.getEndStepCount) and whether the path is
    # still in the free turns after the get-up (no hex step yet)
    k = 0
    while k < len(steps) and steps[-1 - k] in "LR" and steps[-1 - k] == steps[-1]:
        k += 1
    just_stood = steps.startswith("U") and "F" not in steps
    if not steps:
        last = _STEP_NONE
    elif steps[-1] == "R":
        last = _STEP_JS_TURN_RIGHT if just_stood else _STEP_TURN_RIGHT
    elif steps[-1] == "L":
        last = _STEP_JS_TURN_LEFT if just_stood else _STEP_TURN_LEFT
    else:
        last = _STEP_FORWARD        # a hex step, or the get-up (movement: GET_UP as forward)
    return (mp, len(path), x, y, f, psr, last, k, path, wet, False, 0)


def path_move(unit: Unit, board: Board, lp: LongPath, n: int) -> dict:
    """The first *n* steps of a long-range path as a move dict of
    ``princess_paths.candidate_paths``' shape (``"long_range": True``). Its
    success probability: the water-entry rolls and, for a run over pavement,
    the skid rolls, as her other paths (``princess_paths._longest_paths``);
    the roll for running with a damaged gyro / hip is the caller's
    (``long_range_list``)."""
    from megamek_gym.sim.movement import _SkidFactors
    steps = lp.steps[:n]
    x, y, f, path = _replay(unit, steps)
    mp = lp.step_mp[n - 1] if n else 0
    psr, _wet = _water_psr(unit, board, path)
    if mp > unit.walk_mp and board.has_any_pavement and path:
        paved = {(px, py) for px in range(board.width) for py in range(board.height)
                 if board.has_pavement(px, py)}
        if (unit.x, unit.y) in paved or not paved.isdisjoint(path):
            psr *= _SkidFactors(board, unit.x, unit.y, unit.facing, unit.base_piloting_target(),
                                unit.prone, paved)(path, 0)
    m = {"dest_x": x, "dest_y": y, "facing": f, "mp_used": mp, "hexes_moved": len(path),
         "success_probability": psr, "path": path, "backward_mask": 0, "bfs_pass": "forward",
         "long_range": True, "steps": steps}
    if n and not lp.step_legal[n - 1]:
        m["illegal"] = True
    return m


def desired_mps(unit: Unit) -> list[int]:
    """``PathDecorator.decorateGroundPath``'s MP set (PathDecorator.java:124-
    130) for a mek without MASC: sprint (twice its walk MP, its run MP with a
    hip hit: Mek.getSprintMP, Mek.java:1050-1069), run and walk MP — distinct
    values, ascending (the sim's order: the Java set is a ``HashSet<Integer>``
    feeding a ``HashSet<MovePath>``, whose order is not reproducible)."""
    # Mek.hasHipCrit (Mek.java:680-702): a hip hit in a leg that is still there
    hip = any(unit.hip_hits[i] and not unit.leg_bad(i) for i in range(2))
    sprint = unit.run_mp if hip else unit.walk_mp * 2
    return sorted({sprint, unit.run_mp, unit.walk_mp})


def decorate(unit: Unit, board: Board, lp: LongPath, n_clip: int,
             enemy_xy: tuple[int, int] | None) -> list[dict]:
    """``PathDecorator.decorateGroundPath`` (PathDecorator.java:112-153): for
    each MP of ``desired_mps`` the clipped path cut back to that MP
    (``clipToDesiredMP``: last steps removed while it uses more) and every
    path a ``LongestPathFinder`` (forward) finds from there within it
    (``generatePossiblePaths``), unfiltered. *enemy_xy*: the enemy's hex now
    (the search compiles its steps on the current game)."""
    from megamek_gym.sim.princess_paths import _longest_paths
    out: list[dict] = []
    seeds_seen: set[int] = set()
    for mp in desired_mps(unit):
        n = n_clip
        while n > 0 and lp.step_mp[n - 1] > mp:
            n -= 1
        seed = _seed(unit, board, lp, n)
        found = _longest_paths(unit, board, enemy_xy, False, seed=seed, max_mp=mp)
        for m in found:
            # The search's start path is one of its results while nothing
            # longer reaches its node. Java collects the results in a
            # HashSet<MovePath>, and two start paths cut to the same step are
            # equal there (MovePath.equals compares the step lists, and the
            # clones share their MoveStep objects, MovePath.copyFields; a path
            # the search extends holds new steps): it is in the set once.
            if (m["mp_used"] == seed[0] and m["path"] == seed[8] and m["facing"] == seed[4]
                    and (m["dest_x"], m["dest_y"]) == (seed[2], seed[3])):
                if n in seeds_seen:
                    continue
                seeds_seen.add(n)
            m["long_range"] = True
            m["decoration"] = mp
            out.append(m)
    return out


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
                    sees_target=None) -> LongRange:
    """``Princess.getMovePathsAndSetNecessaryTargets`` for a unit that is not
    engaged (Princess.java:2955-3028). *long_paths*: her long-range paths as
    last computed ([ground, jump], None entries left out). *unit_paths*: her
    unit paths (``getUnitPaths``). *sees_target(end hex, target hex)*:
    Java's line-of-sight test from a clipped path's end to the leveling
    target."""
    from megamek_gym.sim.movement import run_damage_probability
    if not long_paths:
        return LongRange("nopath", unit_paths, None, [])
    ordered = sort_long_paths(long_paths)
    level = ordered[0].to_level[0] if ordered[0].leveling else None
    run_p = run_damage_probability(unit, board)
    out: list[dict] = []
    groups = []
    for lp in ordered:
        n = clip_to_possible(lp)
        pruned = path_move(unit, board, lp, n)
        if level is not None and sees_target is not None \
                and sees_target((pruned["dest_x"], pruned["dest_y"]), level):
            return LongRange("unitpaths", unit_paths, level, groups)
        if lp.jumping:
            raise NotImplementedError("jump long-range path")
        deco = decorate(unit, board, lp, n, enemy_xy)
        if run_p < 1.0:
            for m in [pruned] + deco:
                if m["mp_used"] > unit.walk_mp:
                    m["success_probability"] *= run_p
        similar = similar_unit_paths(unit_paths, board, lp.destination, pruned)
        out.append(pruned)
        out += deco
        out += similar
        groups.append((lp, pruned, deco, similar))
    return LongRange("long", out, level, groups)


# ---------------------------------------------------------------------------
# PathRanker.rankPaths: which list she ranks
# ---------------------------------------------------------------------------

ENGAGED = "Engaged"
MOVE_TO_CONTACT = "MoveToContact"
NO_PATH = "NoPathToDestination"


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
                sees_target=None) -> Choice:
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
    *long_paths()*: her long-range paths (``RoundPaths.long_paths``);
    *keys_fn(paths)*: ``(rank, hexes moved, expected damage)`` per path;
    *damage_at_1*: ``FireControl.getMaxDamageAtRange(mover, 1, false,
    false)``.
    """
    from megamek_gym.sim.princess_paths import validate_paths
    state = {"behavior": ENGAGED, "lr": None}

    def long_list() -> list[dict]:
        # getMovePathsAndSetNecessaryTargets(mover, true)
        lr = long_range_list(unit, board, long_paths(), unit_paths, enemy_xy, sees_target)
        state["lr"] = lr
        if lr.result == "nopath":
            state["behavior"] = NO_PATH
        return lr.paths

    if not unit_paths:
        return Choice([], [], ENGAGED, False, None)
    valid = validate_paths(unit_paths, unit, board, enemy_xy, max_range)
    no_valid = not valid
    if no_valid:
        valid = long_list()
    keys = keys_fn(valid)
    if (not any(k[2] > 0 for k in keys) and damage_at_1 > 0
            and state["behavior"] == ENGAGED):
        state["behavior"] = MOVE_TO_CONTACT
        again = long_list()
        if state["lr"].result == "long":
            # rankPaths(long-range list): validated; none valid: the list as it is
            valid = validate_paths(again, unit, board, enemy_xy, max_range,
                                   long_range=True) or again
            keys = keys_fn(valid)
        # else she got her unit paths back: the same validation and ranking
        # as the first pass, i.e. the list and keys at hand
    return Choice(valid, keys, state["behavior"], no_valid, state["lr"])
