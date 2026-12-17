"""Movement enumeration replicating MegaMek's LongestPathFinder.

Produces legal moves matching the Java bridge's JSON format so that
observation.py can consume them directly.

Uses a faithful port of Java's ``LongestPathFinder`` deque-based relaxation.
A priority queue sorted by (mp ASC, hexes DESC) stores a Pareto-frontier of
(mp, hexes) per ``(x, y, facing)`` node, expanding from every accepted path.
Runs forward and backward passes separately (matching Java's two
``LongestPathFinder`` invocations) and merges results.
"""

from __future__ import annotations

import heapq
import os
import sys
from typing import TYPE_CHECKING

from megamek_gym.sim.board import Board


if TYPE_CHECKING:
    from megamek_gym.sim.unit import Unit

# The compiled pathfinder: megamek_gym/sim/_pathfind.c, the same search as
# _facing_bfs_deque's Python body, built by tools/build_pathfind.py as the
# top-level module _megamek_pathfind. Optional: it is used only when it was built
# from the sources beside this file (pathfind_source.source_fingerprint: the C
# file, this file, board.py and inside.py, whole); a build from other sources is ignored
# with a warning. Without it, or with MEGAMEK_PURE_PYTHON_PATHFIND=1, the Python
# body runs. Both give the same games (tests/test_pathfind_ext.py).
#
# PATHFIND_STATUS says which form this process runs and why (run.json and eval
# records carry it). A fallback warns when the compiled form was expected: a
# _megamek_pathfind file exists on sys.path but could not be used (another
# Python's ABI tag, a failed import, a stale build), or
# MEGAMEK_EXPECT_COMPILED_PATHFIND=1 is set and no module was found. The warning
# is given once per process tree: MEGAMEK_PATHFIND_WARNED is set in the
# environment after it, so env workers (forked: the module is already loaded;
# spawned: they inherit the variable) and subprocesses do not repeat it.
PATHFIND_STATUS: dict = {}


def _builds_on_path() -> list[str]:
    import glob
    found = []
    for d in sys.path:
        try:
            found.extend(sorted(glob.glob(os.path.join(d or ".", "_megamek_pathfind*"))))
        except OSError:
            pass
    return found


def _warn_fallback(reason: str) -> None:
    if os.environ.get("MEGAMEK_PATHFIND_WARNED"):
        return
    os.environ["MEGAMEK_PATHFIND_WARNED"] = "1"
    import warnings
    warnings.warn(f"compiled pathfinder not used, running the Python body: {reason}",
                  RuntimeWarning, stacklevel=3)


def _expect_compiled() -> bool:
    return os.environ.get("MEGAMEK_EXPECT_COMPILED_PATHFIND", "") not in ("", "0")


def _load_pathfind():
    """The compiled module or None; fills PATHFIND_STATUS."""
    PATHFIND_STATUS.clear()
    if os.environ.get("MEGAMEK_PURE_PYTHON_PATHFIND", "") not in ("", "0"):
        PATHFIND_STATUS.update(form="python", reason="MEGAMEK_PURE_PYTHON_PATHFIND set")
        return None
    expect = _expect_compiled()
    try:
        import _megamek_pathfind as mod
    except ImportError as exc:
        found = _builds_on_path()
        if found:
            reason = f"{found[0]} cannot be imported by this Python ({exc})"
        else:
            reason = "not built (tools/build_pathfind.py)"
        PATHFIND_STATUS.update(form="python", reason=reason)
        if found or expect:
            _warn_fallback(reason)
        return None
    from megamek_gym.sim.pathfind_source import source_fingerprint
    try:
        fp = source_fingerprint()
    except OSError as exc:
        reason = f"sources unreadable ({exc})"
        PATHFIND_STATUS.update(form="python", reason=reason, module=mod.__file__)
        _warn_fallback(reason)
        return None
    if getattr(mod, "SOURCE_HASH", None) != fp:
        reason = (f"{mod.__file__} was built from other sources than this tree's "
                  f"_pathfind.c / movement.py / board.py / inside.py (built in "
                  f"{getattr(mod, 'BUILD_ROOT', '?') or '?'}; rebuild with "
                  "tools/build_pathfind.py)")
        PATHFIND_STATUS.update(form="python", reason=reason, module=mod.__file__)
        _warn_fallback(reason)
        return None
    PATHFIND_STATUS.update(form="compiled", reason="built from these sources",
                           module=mod.__file__, build_root=getattr(mod, "BUILD_ROOT", ""),
                           fingerprint=fp[:16])
    return mod


_pathfind = _load_pathfind()


def require_compiled_if_expected() -> None:
    """Exit (``SystemExit``, status 1) when MEGAMEK_EXPECT_COMPILED_PATHFIND is
    set and this process runs the Python body: the long-running entry points
    (train_ppo.py, eval.py) call it at start, so a lane that was meant to run
    the compiled form fails visibly instead of running at a fraction of the
    speed with a warning in its log. Importing the library stays non-fatal."""
    if not _expect_compiled():
        return
    st = pathfind_status()
    if st.get("form") != "compiled":
        raise SystemExit(
            "MEGAMEK_EXPECT_COMPILED_PATHFIND is set but the compiled pathfinder is "
            f"not used: {st.get('reason')} (build it with tools/build_pathfind.py, or "
            "unset the variable to run the Python body)")


def pathfind_status() -> dict:
    """Which form of the search runs: ``{"form": "compiled" | "python",
    "reason": ..., "module": ...}`` (for run records). ``form`` follows a later
    ``_pathfind = None`` (tests)."""
    out = dict(PATHFIND_STATUS)
    if _pathfind is None and out.get("form") == "compiled":
        out.update(form="python", reason="disabled at run time")
    return out


# ---------------------------------------------------------------------------
# Step-type constants for turn constraint tracking in the deque pathfinder
# ---------------------------------------------------------------------------
_STEP_NONE = 0
_STEP_FORWARD = 1
_STEP_TURN_LEFT = 2
_STEP_TURN_RIGHT = 3
_MAX_CONSEC_TURNS = 3

# "Just stood" turn types — free turns after GET_UP, with turn constraints.
# Matching Java's hasJustStood behavior: turns are free as long as no FORWARD
# step has been taken.  The last_step tracks the direction for turn constraints
# (no opposite turn, max 3 consecutive) while the "just stood" flag ensures
# the turn costs 0 MP.  Once a FORWARD step occurs, hasJustStood clears and
# normal turn costs apply.
_STEP_JS_TURN_LEFT = 4   # Free turn left (hasJustStood)
_STEP_JS_TURN_RIGHT = 5  # Free turn right (hasJustStood)
# Java's own search from a prone unit (java_search with prone_stand_cost):
# the empty prone path, and turns made lying down, before the get-up step
_STEP_PRONE_START = 6
_STEP_PRONE_TURN_RIGHT = 7
_STEP_PRONE_TURN_LEFT = 8



# Precomputed MP cost and elevation diff tables are now on Board instances
# (board.mp_cost_table, board.elev_diff_table). The old module-level
# _MP_COST_TABLE and _ELEV_DIFF_TABLE are no longer needed.


# Java Compute.oddsAbove (Compute.java:417-433), in percent: the table Java's
# path success probability multiplies (PathRanker / RLBotClient
# .getMovePathSuccessProbability: oddsAbove(roll) / 100 per piloting roll),
# truncated to a decimal (97.2 for 35/36, 41.6 for 15/36). The fall
# tolerances (the RL list's 0.3, Princess's 0.75) are compared on its
# products; exact fractions put some paths on the other side (four rolls at
# 3 and two at 4: Java 0.7490, exact 0.7507). Same table as
# ``firing._ODDS_ABOVE``.
_JAVA_ODDS_ABOVE = (100.0, 100.0, 100.0, 97.2, 91.6, 83.3, 72.2, 58.3, 41.6, 27.7,
                    16.6, 8.3, 2.78)


def _psr_success_prob(target: int) -> float:
    """Probability of rolling >= target on 2d6 as Java's path success
    probability counts it: ``Compute.oddsAbove(target) / 100``."""
    if target <= 2:
        return 1.0
    if target > 12:
        return 0.0
    return _JAVA_ODDS_ABOVE[target] / 100


# Pre-compute PSR probabilities. Targets of 2 or less always succeed (Java
# Compute.oddsAbove: 100 at n <= 2), and an automatic failure / impossible roll
# (a sentinel base plus any modifier: not in the table) never does (0 above 12).
_PSR_PROBS = {t: _psr_success_prob(t) for t in range(-20, 14)}


def water_psr_modifier(depth: int) -> int:
    """PSR modifier for walking / running into water of given depth.

    Java ``Entity.checkWaterMove(waterLevel, moveType)`` for any movement
    type but a jump: ``TWRulesPSR.getWaterLevelModifier`` (Entity.java:
    9680-9692): depth 1 = -1, depth 2 = 0, depth 3+ = +1. A jump landing in
    water: ``jump_water_psr_modifier``.
    """
    if depth <= 1:
        return -1
    elif depth == 2:
        return 0
    else:
        return 1


def jump_water_psr_modifier(depth: int) -> int:
    """PSR modifier for a jump landing in water of given depth: Java
    ``Entity.checkWaterMove`` with ``MOVE_JUMP`` (Entity.java:9672-9678,
    upstream ``4407c2de2e``): "jumping into depth N water", a flat 0 at every
    depth (BMM p.19; the walking table no longer applies)."""
    return 0


def terrain_psr_modifier(board: Board, x: int, y: int) -> int:
    """PSR modifier for terrain at (x, y), matching Java Terrain.applyPilotingModifier().

    Currently returns 0 for all supported terrain types (clear, woods, water, rough).
    Java adds modifiers for: jungle (+1/+2/+3), rubble (+0/+1), ice (+4),
    swamp (+1/+2), mud (+1), tundra (+1), sand (+1), deep snow (+1), rapids (+2/+3).
    WOODS is NOT in Java's modifier list — only JUNGLE triggers modifiers.
    """
    return 0


#: A base piloting roll under which every water-entry roll of a search is a
#: certain pass (target 2 or less: ``_PSR_PROBS`` 1.0 for each depth modifier):
#: the searches of a unit that starts its move prone. Java's path success
#: probability (``RLBotClient.getMovePathSuccessProbability`` ->
#: ``SharedUtility.getPSRList``) asks ``Entity.checkWaterMove(step, ...)`` for
#: each step, which needs ``canFall()`` (Entity.java:8598-8617), false while
#: the unit lies prone (Mek.java:1365-1367) -- as it does on the client's copy
#: for the whole list. So the number the list reports, compares paths by
#: (``isBetterPath``) and filters at 0.3 has no water-entry roll for a prone
#: start. The roll is made when the move is executed, on Java's server (the
#: unit is up by then, MovePathHandler.java:2071) and in the sim
#: (``Game._resolve_movement_psrs``). The landing of a jump asks the two-
#: argument ``checkWaterMove`` (SharedUtility.java:639), which has no such
#: condition: a prone unit's jump into water keeps its roll in the number.
_NO_WATER_ROLL = -10


#: RLBotClient.FALL_TOLERANCE (RLBotClient.java:111): the RL list drops a path
#: whose success probability is under it (``enumerate_moves``).
_RL_FALL_TOLERANCE = 0.3

#: The RL list on a board with buildings comes from Java's step search with
#: each step's elevation (``inside.rl_moves`` / ``jump_moves``) for every
#: start -- street, roof or inside (T-741). Always True in play; the
#: seeded-error controls of tests/test_java_corpus.py switch it off to bring
#: back the default search from a street or roof start.
_building_step_search = True


def skid_modifier(hexes_before: int) -> int:
    """Java ``Entity.getMovementBeforeSkidPSRModifier`` (Entity.java:8937-8960):
    the piloting modifier of a skid check by the hexes moved before the step
    (no Maneuvering Ace in the sim)."""
    if hexes_before > 24:
        return 6
    if hexes_before > 17:
        return 5
    if hexes_before > 10:
        return 4
    if hexes_before > 7:
        return 2
    if hexes_before > 4:
        return 1
    if hexes_before > 2:
        return 0
    return -1


def skid_checks(board: Board, start_x: int, start_y: int, start_facing: int,
                path, backward_mask: int = 0, just_stood: bool = False
                ) -> list[tuple[int, int, int, int, int]]:
    """The skid checks of a *running* (or sprinting) ground path, in step
    order: ``(hex step index, piloting modifier, facing before the turn,
    hexes moved before the step, facing of the step)``.

    Java ``Entity.checkSkid`` (Entity.java:8468-8530), as called per step by
    ``SharedUtility.getPSRList`` (SharedUtility.java:312-315: the path's
    success probability) and ``MovePathHandler`` (MovePathHandler.java:
    2548-2550: the roll), both with ``distance - 1``:

    - "running & turning on pavement" (Entity.java:8521-8524): the overall
      move is a run or sprint (the caller's condition), the step enters a new
      hex with a facing other than the one the unit had when it entered the
      hex it leaves (``isMoveAndTurn``: ``prevFacing != curFacing`` and a
      changed position, :8509; ``prevFacing`` is only updated on a hex change,
      MovePathHandler.java:3725-3727, and starts as the unit's facing, :354),
      and the previous step was a pavement step. The previous step of such a
      step is a turn, whose pavement flag is ``Hex.hasPavement`` of the hex it
      turns in (``TurnStep.preCompilation``, TurnStep.java:67-70 →
      ``Compute.canMoveOnPavement`` with source = destination,
      Compute.java:6212-6215): pavement, a bridge, or a paved road, whatever
      the hex entered.
    - no check on the first hex step of a unit that has just stood up
      (``prevStep.isHasJustStood()``, :8480-8482: the get-up step and the turns
      after it).
    - modifier: ``getMovementBeforeSkidPSRModifier(distance - 1)``, the hexes
      moved before the step in the current gear (``MoveStep.getDistance``;
      ``java_step_distances``), plus the terrain modifier of the hex left when
      the unit is not travelling along the road (:8486-8490;
      ``terrain_psr_modifier``, 0 for every supported terrain, so the road's
      exits are not read). ``adjustDifficultTerrainPSRModifier`` (:8528) reads
      quirks only (off in the harness).

    Jumps make no check (:8475-8477); the ice branches have no supported
    terrain.
    """
    if not path:
        return []
    # A check is made only in a hex the path leaves (the start, every hex but
    # the last) when it is paved: a path that leaves no paved hex has none,
    # and most paths on a paved board do not (no output change: the loop below
    # would find none either).
    has_pavement = board.has_pavement
    if not has_pavement(start_x, start_y):
        for j in range(len(path) - 1):
            if has_pavement(*path[j]):
                break
        else:
            return []
    nb_table = board.neighbor_table
    dists = None
    out = []
    px, py, pf = start_x, start_y, start_facing
    for i, (hx, hy) in enumerate(path):
        row = nb_table[px][py]
        d = 0
        while d < 6 and row[d] != (hx, hy):
            d += 1
        if d == 6:          # not adjacent (never from the pathfinders)
            px, py = hx, hy
            continue
        f = (d + 3) % 6 if backward_mask >> i & 1 else d
        if f != pf and board.has_pavement(px, py) and not (i == 0 and just_stood):
            if dists is None:
                dists = java_step_distances(len(path), backward_mask)
            before = dists[i] - 1
            out.append((i, skid_modifier(before) + terrain_psr_modifier(board, px, py),
                        pf, before, f))
        px, py, pf = hx, hy, f
    return out


def skid_probability(board: Board, start_x: int, start_y: int, start_facing: int,
                     path, backward_mask: int, piloting: int,
                     just_stood: bool = False) -> float:
    """Probability that a running path passes all its skid checks: the factor
    they add to Java's path success probability (``Compute.oddsAbove`` per
    roll, as the other rolls: ``_PSR_PROBS``). *piloting*: the unit's base
    piloting roll (``Unit.base_piloting_target``)."""
    p = 1.0
    for _i, mod, _pf, _before, _f in skid_checks(board, start_x, start_y, start_facing,
                                           path, backward_mask, just_stood):
        p *= _PSR_PROBS.get(piloting + mod, 0.0)
    return p


class _SkidFactors:
    """``skid_probability`` of the paths from one start, memoised by path.

    A forward path (no backward step) is its prefix plus one hex step, and
    its checks are the prefix's plus at most one at the last step (Java's
    ``distance - 1`` there is the prefix's length when no step went
    backwards, ``java_step_distances``): so the factor is the prefix's times
    that step's odds, multiplied in the same order as ``skid_probability``
    multiplies them (bit-identical). Each memo entry is ``(factor, facing of
    the last hex step)``; *paved* is the set of hexes ``board.has_pavement``
    holds for. A path with a backward step goes to ``skid_probability``."""

    __slots__ = ("board", "start", "start_facing", "piloting", "just_stood",
                 "paved", "memo", "other")

    def __init__(self, board, start_x, start_y, start_facing, piloting, just_stood, paved):
        self.board = board
        self.start = (start_x, start_y)
        self.start_facing = start_facing
        self.piloting = piloting
        self.just_stood = just_stood
        self.paved = paved
        self.memo: dict = {(): (1.0, start_facing)}
        self.other: dict = {}

    def __call__(self, path, bmask: int) -> float:
        if bmask:
            key = (path, bmask)
            p = self.other.get(key)
            if p is None:
                p = self.other[key] = skid_probability(
                    self.board, self.start[0], self.start[1], self.start_facing,
                    path, bmask, self.piloting, self.just_stood)
            return p
        memo = self.memo
        e = memo.get(path)
        if e is not None:
            return e[0]
        k = len(path) - 1
        while k > 0 and path[:k] not in memo:
            k -= 1
        p, pf = memo[path[:k]]
        nb_table = self.board.neighbor_table
        paved = self.paved
        for n in range(k, len(path)):
            # hex step n: from the hex left (the start or path[n - 1])
            left = path[n - 1] if n else self.start
            row = nb_table[left[0]][left[1]]
            hx = path[n]
            d = 0
            while d < 6 and row[d] != hx:
                d += 1
            if d < 6:
                if d != pf and left in paved and not (n == 0 and self.just_stood):
                    mod = skid_modifier(n) + terrain_psr_modifier(self.board, *left)
                    p *= _PSR_PROBS.get(self.piloting + mod, 0.0)
                pf = d
            memo[path[:n + 1]] = (p, pf)
        return p


def _pavement_step_onto_bridge(board: Board, px: int, py: int, bx: int, by: int,
                               d: int) -> bool:
    """Java ``Compute.canMoveOnPavement`` (Compute.java:6204-6243) for a ground
    step from (px, py) in direction *d* onto the bridge hex (bx, by), climb
    mode on: the source is pavement, or has a paved road or a bridge deck
    leading to the destination, and the destination has a bridge exit (or a
    paved road) toward the source or is pavement.

    The sim's board keeps a hex's paved flag (pavement or a paved road,
    ``Board._paved``), not its road's exits, so a paved-road hex counts as
    leading to every neighbour. On BattleForce 2, the one supported board with
    a bridge over water, the two road hexes at the bridge's exits do lead
    onto it; a board with any other such bridge is refused until its roads
    are checked (``_water_bridges``)."""
    r = (d + 3) % 6
    onto = bool(board._bridge_exits[bx][by] & (1 << r)) or board._paved[bx][by]
    off = board._paved[px][py] or (board._bridge_cf[px][py] > 0
                                  and bool(board._bridge_exits[px][py] & (1 << d)))
    return bool(onto and off)


#: Bridges over water whose paved neighbours were checked against the board
#: file: (board width, height, x, y, exit mask). The stand-in of
#: ``_pavement_step_onto_bridge`` (a paved hex leads to every neighbour) is
#: exact there. BattleForce 2: (2, 6), exits 1 and 4, road hexes (3, 5) and
#: (1, 6) lead onto it and no other neighbour is paved
#: (tests/test_legal_list_fixes.py ``TestBridgeEntry.test_fixture``).
_CHECKED_WATER_BRIDGES = frozenset({(16, 17, 2, 6, (1 << 1) | (1 << 4))})


def _water_bridges(board: Board) -> set:
    """The intact bridge hexes over water (the hexes
    ``_runs_onto_bridge_off_pavement`` rules on). Raises on a bridge the
    pavement stand-in was not checked on, unless no neighbour of it is paved
    and it carries no road itself (then the stand-in asserts nothing)."""
    out = set()
    for x in range(board.width):
        cf_col, depth_col = board._bridge_cf[x], board._depth[x]
        for y in range(board.height):
            if cf_col[y] > 0 and depth_col[y] > 0:
                out.add((x, y))
                exits = board._bridge_exits[x][y]
                if (board.width, board.height, x, y, exits) in _CHECKED_WATER_BRIDGES:
                    continue
                if board._paved[x][y] or any(
                        nx >= 0 and board._paved[nx][ny]
                        for nx, ny in board.neighbor_table[x][y]):
                    raise NotImplementedError(
                        f"bridge over water at ({x}, {y}) with a paved hex at or beside it: "
                        "the sim keeps no road exits, and the run-onto-a-bridge rule "
                        "(_pavement_step_onto_bridge) takes a paved hex to lead to every "
                        "neighbour -- checked on BattleForce 2 (2, 6) only. Check this "
                        "board's roads against Compute.canMoveOnPavement and add the bridge "
                        "to _CHECKED_WATER_BRIDGES, or port the road exits.")
    return out


def _board_move_sets(board: Board) -> tuple:
    """``(terrain generation, paved hexes, structure hexes, bridges over
    water)`` of *board*: the board facts the RL list reads on every call --
    the hexes ``Board.has_pavement`` holds for (frozenset), the building and
    bridge hexes (tuple, in column order; their CF is read when used: damage
    changes it) and ``_water_bridges`` (frozenset).

    Kept on the board and rebuilt when its terrain generation changes (a
    collapse: ``Board.collapse_building`` / ``collapse_bridge`` -- the only
    events that change any of the three). ``Board.snapshot()`` copies no
    cache, so a snapshot (``Game.clone``, a game's own board) builds its own
    from its own arrays."""
    gen = board._terrain_generation
    cached = board.__dict__.get("_move_sets")
    if cached is not None and cached[0] == gen:
        return cached
    hexes = [(x, y) for x in range(board.width) for y in range(board.height)]
    bldg_cf, bridge_cf = board._bldg_cf, board._bridge_cf
    cached = (gen,
              frozenset(h for h in hexes if board.has_pavement(*h)),
              tuple(h for h in hexes if bldg_cf[h[0]][h[1]] or bridge_cf[h[0]][h[1]]),
              frozenset(_water_bridges(board)))
    board._move_sets = cached
    return cached


#: Mek.getMaxElevationChange (Mek.java:3523-3529) for a biped / quad mek
_MEK_MAX_ELEVATION_CHANGE = 2


def _deck_water_steps(board: Board) -> tuple:
    """The ground steps ``(x, y, direction)`` from an intact bridge deck into
    a water hex without a bridge that leave a mek at an invalid elevation, so
    Java's search never takes them.

    ``MoveStep.compileMove`` sets the step's elevation with
    ``Entity.calcElevation`` (Entity.java:2317-2479; climb mode on, as the
    RL bridge and Princess move): from the deck (elevation ``BRIDGE_ELEV``) the
    deck hex's water depth is added and the next hex's subtracted
    (:2384-2407), then, the current hex holding a bridge and the next none,
    the "bridge" is level 0 of the next hex, and when its surface is within
    ``getMaxElevationChange`` of the deck climb mode puts the unit there,
    elevation 0 (:2459-2476). A mek in water is valid only on the bottom
    (``Entity.isElevationValid``, :2670-2774: ``assumedAlt == hex.floor()``),
    so ``MoveStep.isMovementPossible`` refuses the step (MoveStep.java:3726)
    and ``MovePathLegalityFilter`` (MovePathLegalityFilter.java:79-80) drops
    the path in the search, before it can claim a node -- in the
    ``LongestPathFinder`` of the RL list (``newInstanceOfLongestPath``,
    LongestPathFinder.java:87-95; RLBotClient.java:1816) and of Princess's
    candidate paths and her path decorator (PathDecorator.java:174-181).
    On BattleForce 2: the deck (2, 6) to the water at (2, 5) and (2, 7).

    Kept on the board per terrain generation (a collapse removes a bridge)."""
    gen = board._terrain_generation
    cached = board.__dict__.get("_deck_water")
    if cached is not None and cached[0] == gen:
        return cached[1]
    steps = []
    bridge_cf, depth, elev, belev = board._bridge_cf, board._depth, board._elev, board._bridge_elev
    for x in range(board.width):
        for y in range(board.height):
            if bridge_cf[x][y] <= 0:
                continue
            for d, (nx, ny) in enumerate(board.neighbor_table[x][y]):
                if nx < 0 or bridge_cf[nx][ny] > 0 or depth[nx][ny] <= 0:
                    continue
                to_depth = depth[nx][ny]
                if abs(elev[nx][ny] - (elev[x][y] + belev[x][y])) <= _MEK_MAX_ELEVATION_CHANGE:
                    e = 0                              # climb mode: onto the "bridge" at 0
                else:
                    e = belev[x][y] + depth[x][y] - to_depth
                if e != -to_depth:                     # not on the bottom
                    steps.append((x, y, d))
    steps = tuple(steps)
    board._deck_water = (gen, steps)
    return steps


def _search_cost_table(board: Board) -> list:
    """The MP cost table the searches step on: ``board.mp_cost_table`` with
    the steps Java's legality filter drops in the search
    (``_deck_water_steps``) set to -1, no step -- the board's own table where
    there is none (every board without a bridge next to water). A copy of the
    changed rows only, made per call: the board's table is never changed (it
    is read elsewhere for MP: ``princess_longrange``'s pathfinder, which has no
    such filter, the move execution)."""
    steps = _deck_water_steps(board)
    table = board.mp_cost_table
    if not steps:
        return table
    table = list(table)
    for x, y, d in steps:
        if table[x] is board.mp_cost_table[x]:
            table[x] = list(table[x])
        col = table[x]
        if col[y] is board.mp_cost_table[x][y]:
            col[y] = list(col[y])
        col[y][d] = -1
    return table


#: ``_building_step_table`` entry of a step its rule leaves to the board's own
#: (``_step_target``): not into a building hex, or from water / a bridge deck
_BSTEP_REGULAR = -3


def _building_step_table(board: Board) -> tuple:
    """``(steps, tall)`` of *board* for the Java-order search of a unit that
    starts its move at elevation 0 on plain ground (``java_bsteps``: Princess's
    unit paths, ``princess_paths._longest_paths``; T-454).

    Java's search (``LongestPathFinder`` with ``MovePathLegalityFilter``) pushes
    every step ``MoveStep.isMovementPossible`` allows, legal or not, and a
    path's legality is read only after the search (``isMoveLegal``). For a
    building hex (no bridge) that check takes the hex's *floor* as the step's
    destination altitude while the unit itself stands at elevation 0 with climb
    mode on (MoveStep.java:3920-3932), whereas the step's compiled elevation
    puts a Mek on the roof whenever it stands at its current hex's building
    level (``Entity.calcElevation``, Entity.java:2930-2932: from the ground or
    from a roof). So, from a hex on the ground or a roof:

    - into a building hex whose floor is within 2 levels of the unit: possible;
      the step costs 1 MP plus the climb to the roof (MoveStep
      ``calcMovementCostFor``), and with a climb over 2 levels it is illegal
      (MoveStep.java:2999-3034): such a path is searched, takes its node and
      is dropped afterwards; nothing follows it (from a roof over 2 levels no
      step is possible, below);
    - a backward step into a building hex needs the same floor altitude as the
      unit's (MoveStep.java:3975-3988), so it is possible from the ground onto
      a low roof (no elevation change by that check) and never from a roof;
    - on a roof more than 2 levels above its floor every step drops further
      than 2 levels by that check: no step from it (*tall*).

    *steps*[x][y][d]: for a step in direction *d* from (x, y): ``_BSTEP_REGULAR``
    (not one of these), -1 (no step), else ``cost * 4 + 2 * illegal + back_ok``
    (*back_ok*: possible as a backward step). Kept on the board per terrain
    generation, as ``_board_move_sets``."""
    gen = board._terrain_generation
    cached = board.__dict__.get("_bstep_table")
    if cached is not None and cached[0] == gen:
        return cached[1], cached[2]
    width, height = board.width, board.height
    nb = board.neighbor_table
    bldg_cf, bridge_cf, depth = board._bldg_cf, board._bridge_cf, board._depth
    steps = [[[_BSTEP_REGULAR] * 6 for _ in range(height)] for _ in range(width)]
    tall = [[0] * height for _ in range(width)]
    for x in range(width):
        for y in range(height):
            if depth[x][y] > 0 or bridge_cf[x][y] > 0:
                continue
            here = board.elevation(x, y)
            if bldg_cf[x][y] > 0:
                tall[x][y] = int(board.building_elev(x, y) > _MEK_MAX_ELEVATION_CHANGE)
                here += board.building_elev(x, y)
            row = steps[x][y]
            for d in range(6):
                nx, ny = nb[x][y][d]
                if nx < 0 or bldg_cf[nx][ny] <= 0 or bridge_cf[nx][ny] > 0:
                    continue
                floor = board.elevation(nx, ny)
                if abs(floor - here) > _MEK_MAX_ELEVATION_CHANGE:
                    row[d] = -1
                    continue
                climb = floor + board.building_elev(nx, ny) - here
                row[d] = ((1 + abs(climb)) * 4 + 2 * (climb > _MEK_MAX_ELEVATION_CHANGE)
                          + (floor == here))
    board._bstep_table = (gen, steps, tall)
    return steps, tall


def _runs_into_water(board: Board, start_facing: int, facing: int, data: tuple,
                     first_cost: int | None) -> bool:
    """True when a run output of the search (*data*: ``(mp, hexes, psr, path,
    backward_mask)``, its MP past walk MP) is illegal by Java's water-run rule.

    A step into a water hex that is not a bridge deck makes the path run
    prohibited from there on (MoveStep.java:692-706, inherited by every later
    step, :900), and a step past walk MP while running is prohibited is
    ``MOVE_ILLEGAL`` (:2137: no RUN), as is every step after it (:2649-2652).
    The one amnesty is the path's first ``MoveStep`` when it is a forward step
    (:2329-2338, ``isFirstStep``: the first step of the path, not the first
    hex step -- a turn before it is a step, :824-840), never for a prone unit
    (its path starts with GET_UP). So a run past walk MP through water is
    legal only as a single forward step at the start facing whose MP is the
    step's cost (*first_cost*: None for a prone start).

    The default search caps a path at walk MP after water, but gives the
    amnesty to the first hex step whatever turns came before it
    (``_facing_bfs_deque``, ``not path``), so its outputs hold runs that turn
    and then step into water past walk MP: illegal (Java's exhaustive step
    search reaches none of those end states legally,
    tests/test_rl_list_legality.py). No supported board has pavement or a
    road in a water hex (Java's pavement exemption, ``isPavementStep``, never
    applies there; the searches' "wet" ignores it too)."""
    mp, _hm, _psr, path, bmask = data
    depth = board._depth
    if not any(depth[x][y] > 0 and not board.on_bridge_deck(x, y) for x, y in path):
        return False
    return not (len(path) == 1 and facing == start_facing and bmask == 0 and mp == first_cost)


def _runs_onto_bridge_off_pavement(board: Board, bridges: set, start_x: int, start_y: int,
                                   start_facing: int, path, walk_mp: int,
                                   just_stood: bool) -> bool:
    """True when a forward path makes a step Java rules out with "can't run
    into water unless hovering, naval, first step, using a bridge, or fly"
    (``MoveStep.isMovementPossible``, MoveStep.java:3455-3475) at a bridge:
    a step whose movement type is a run (MP used through the step above walk
    MP; a sprint likewise) into a hex with water that is not the unit's own
    hex, not the first step of the path and not a pavement step. A step onto
    a bridge over water is a pavement step only from the pavement, road or
    deck at one of the bridge's exits (``_pavement_step_onto_bridge``); from
    any other side the unit still climbs onto the deck (the sim's and Java's
    climb mode), so the run prohibition of a water hex does not apply
    (MoveStep.java:690-706: not at the deck's elevation) -- within walk MP
    the step is legal, and the unit may run on -- but as a run the step
    itself is illegal, and every step after it (:2649-2652).

    (A step into open water is the search's own business: it stops a run
    there, ``_facing_bfs_deque`` "wet".) *bridges*: the intact bridge hexes
    over water. *walk_mp* and the MP counted here are the search's (after the
    get-up step of a prone start, whose turns before the first hex step are
    free and whose first hex step is never the path's first step)."""
    nb = board.neighbor_table
    cost = board.mp_cost_table
    px, py, pf = start_x, start_y, start_facing
    mp = 0
    for k, (hx, hy) in enumerate(path):
        row = nb[px][py]
        d = 0
        while d < 6 and row[d] != (hx, hy):
            d += 1
        if d == 6:                      # not adjacent (never from the search)
            return False
        turns = min((d - pf) % 6, (pf - d) % 6)
        if not (k == 0 and just_stood):
            mp += turns
        mp += cost[px][py][d]
        if ((hx, hy) in bridges and mp > walk_mp and (hx, hy) != (start_x, start_y)
                and not (k == 0 and turns == 0 and not just_stood)
                and not _pavement_step_onto_bridge(board, px, py, hx, hy, d)):
            return True
        px, py, pf = hx, hy, d
    return False


def _search_outputs(board: Board, start_x: int, start_y: int, start_facing: int,
                    walk_mp: int, run_mp: int, piloting: int,
                    prone_stand_cost: int = 0, run_floor: float = 0.0,
                    search_piloting: int | None = None,
                    **kw) -> tuple[dict, dict]:
    """``_facing_bfs_deque``'s ``(best_walk, best_run)`` for the RL list's
    forward pass, with the skid checks in the run paths' success probability.

    A path above walk MP is a run (``MovePath.getLastStepMovementType``, the
    ``overallMoveType`` of ``SharedUtility.getPSRList``), and only a run rolls
    for turning on pavement, so the search (which carries one probability per
    path, whatever its final MP) is left alone and the outputs are chosen
    here from its accepted paths with the skid factor in: Java's
    ``RLBotClient.addWalkAndRunPaths`` / ``isBetterPath`` compare
    ``getMovePathSuccessProbability`` of the whole path (more hexes, then the
    higher probability, ties to the first read), in the search's read-back
    order. A board without pavement has no check and takes the search's own
    outputs; the backward pass has no run path (walk MP cap) and never comes
    here.

    Which path a move carries now decides its skid checks, and of two paths
    with the same MP and hexes the one that leaves the queue first is the one
    a node keeps. So on a paved board the paths come from the search in Java's
    own queue order (``java_search``, as Princess's candidate paths), with
    Java's legality rule on its accepted paths (``MovePath.isMoveLegal``: a
    run-prohibited path beyond walk MP is illegal but for the first-step
    amnesty, as ``princess_paths._longest_paths``). That search is not Java's
    list at every water hex (docs/sim-status.md "Princess's candidate
    paths"), and the RL list must not lose a Java move, so an end state it
    does not reach keeps the path of the default search (the superset the RL
    list was built on). Likewise where the Java-order path of an end state
    would fall under the caller's fall tolerance (*run_floor*: 0.3 over the
    probability of the running-with-damage roll) and the default search's
    path to it would not, the default's is kept, and failing that the best
    run path to the end state that either search accepted and that passes:
    with a damaged gyro one skid check decides, and a move Java offers must
    not be dropped for the path it happens to carry here (``test_val_bf2.py``
    ``TestBF2FallToleranceOnTheBase``). No other path is made up for an end
    state neither search accepts a passing run path to: Java's list
    (``RLBotClient.enumerateLegalMoves``) drops a path under the tolerance and
    has no fallback, so with a damaged gyro 8 Java end states (5 of the 84
    probes there) are missing from the sim's list, where Java's path has no
    skid check and the sim's node holds another path with the same MP and
    hexes, read first in its queue order (a turned-path fallback, a path to
    the hex at another facing plus turns in place, was tried and removed on
    review: not Java's, and it added run variants Java does not offer).
    Measured against Java's own paths (``path_steps`` of its legal moves,
    tests/test_val_skid.py): the rule is exact on every Java path; the path
    the sim carries is Java's for most variants, not all.

    *search_piloting*: the base the searches' water-entry rolls are counted
    from when it is not *piloting* (a prone start: ``_NO_WATER_ROLL``); the
    skid checks always read *piloting*.
    """
    if search_piloting is None:
        search_piloting = piloting
    just_stood = bool(kw.get("has_just_stood"))
    first_cost = None
    fx, _fy = board.neighbor_table[start_x][start_y][start_facing]
    if fx >= 0 and not just_stood:
        first_cost = board.mp_cost_table[start_x][start_y][start_facing]
    if run_mp <= walk_mp:
        return _facing_bfs_deque(board, start_x, start_y, start_facing,
                                 walk_mp, run_mp, search_piloting, **kw)
    if not board.has_any_pavement:
        walk, run = _facing_bfs_deque(board, start_x, start_y, start_facing,
                                      walk_mp, run_mp, search_piloting, **kw)
        # Java's water-run rule on the outputs (_runs_into_water): exact after
        # the choice, as no legal run path ends where an illegal one does
        bad = [key for key, data in run.items()
               if _runs_into_water(board, start_facing, key[2], data, first_cost)]
        for key in bad:
            del run[key]
        return walk, run

    # The skid factor of a run path (skid_probability), computed once per path
    # within this call (the board does not change during it): the same path is
    # read at every facing it is accepted at and by both searches, and a path
    # is its parent's plus one hex. A path that neither starts in nor enters a
    # paved hex has no check (factor 1, nothing to look up).
    _gen, paved, _structures, bridges = _board_move_sets(board)
    start_paved = (start_x, start_y) in paved
    skid_factor = _SkidFactors(board, start_x, start_y, start_facing, piloting,
                               just_stood, paved)
    # intact bridges over water: a run may enter them only as a pavement step
    # (_runs_onto_bridge_off_pavement). Order, not Java's: Java's search keeps
    # such a path, lets it compete for its end state (addWalkAndRunPaths,
    # RLBotClient.java:1643-1674) and drops the end state when it wins
    # (isMoveLegal, :1527-1575); here the path is ruled out BEFORE the choice,
    # so the end state keeps the next best path. Measured on the Java state
    # corpus 2026-11-29 (BattleForce 2, 4,143 decisions) with the rule after
    # the choice instead: 86 fewer sim-only (hex, facing), 11 more Java-only
    # (8 states, the path a move carries), mask exact 3,501 -> 3,518; the 12
    # end states Java rules out and the sim lists (test_legal_list_fixes.py
    # BRIDGE_RULED_OUT_LISTED) stay 12. Kept before the choice: no Java
    # destination is lost for it (decision rule of the legal-list review).

    # A run path's factor, per path object: its skid factor; _NO_PAVEMENT when
    # it touches no paved hex (the probability is left as it is); _BRIDGE_RUN
    # for a run onto a bridge off the pavement (the path is ruled out). All
    # three read the path alone -- start, unit and board are fixed in this
    # call -- and the records of one path at each facing it ends with share
    # one tuple, in both forms of the search, so the pavement and bridge
    # tests are made once per path, not once per record. Both searches'
    # records live to the end of the call (an id is not reused). A path with
    # a backward step (none in a forward pass) is worked out by value, as
    # before, and has no bridge rule.
    run_factor: dict = {}
    better = _is_better_output
    inline = better is _IS_BETTER_OUTPUT    # not replaced at run time (tests do)

    def outputs(accepted: dict, java: bool, done_walk, done_run,
                safe: dict | None, lost: set | None = None) -> tuple[dict, dict]:
        """The best walk / run path per end state among *accepted*, read in
        Java's order. *done_walk* / *done_run*: end states whose walk / run
        output is not wanted (their records are passed over). *safe*: takes
        per end state the best run path that passes *run_floor*. *lost*:
        takes the end states whose best run path, read with the paths the
        water-run rule rules out, is one of those."""
        best_walk: dict = {}
        best_run: dict = {}
        best_any: dict = {}             # (hexes, psr, ruled out) with the ruled-out paths
        for jkey in _java_node_order(accepted):
            # (forward pass: a node is its end state, _facing_bfs_deque "jnode")
            if forward and jkey in done_walk and jkey in done_run:
                continue
            for cx, cy, cf, mp, hm, psr, path, bmask, run_blocked in accepted[jkey]:
                out_key = (cx, cy, cf)
                if mp > walk_mp:
                    if out_key in done_run:
                        continue
                    # Java's water-run rule (MovePath.isMoveLegal): a run-prohibited
                    # path past walk MP is illegal but for the first-step amnesty --
                    # on both searches' records (_runs_into_water: the default
                    # search's amnesty also covers a first hex step after turns)
                    ruled_out = run_blocked and not (
                        len(path) == 1 and cf == start_facing and bmask == 0
                        and mp == first_cost)
                    if ruled_out and lost is None:
                        continue
                    if bmask:
                        if start_paved or not paved.isdisjoint(path):
                            psr *= skid_factor(path, bmask)
                    else:
                        f = run_factor.get(id(path))
                        if f is None:
                            if (bridges and not bridges.isdisjoint(path)
                                    and _runs_onto_bridge_off_pavement(
                                        board, bridges, start_x, start_y, start_facing, path,
                                        walk_mp, just_stood)):
                                f = _BRIDGE_RUN
                            elif start_paved or not paved.isdisjoint(path):
                                f = skid_factor(path, 0)
                            else:
                                f = _NO_PAVEMENT
                            run_factor[id(path)] = f
                        if f < 0.0:
                            continue
                        if f <= 1.0:
                            psr *= f
                    if lost is not None:
                        a = best_any.get(out_key)
                        if a is None or better(hm, psr, a[0], a[1]):
                            best_any[out_key] = (hm, psr, ruled_out)
                        if ruled_out:
                            continue
                    best = best_run
                    if safe is not None and psr >= run_floor:
                        kept = safe.get(out_key)
                        if kept is None or (
                                (hm > kept[1] or (hm == kept[1] and psr > kept[2])) if inline
                                else better(hm, psr, kept[1], kept[2])):
                            safe[out_key] = (mp, hm, psr, path, bmask)
                else:
                    if out_key in done_walk:
                        continue
                    best = best_walk
                existing = best.get(out_key)
                # isBetterPath (_is_better_output): more hexes, then the higher probability
                if existing is None or (
                        (hm > existing[1] or (hm == existing[1] and psr > existing[2])) if inline
                        else better(hm, psr, existing[1], existing[2])):
                    best[out_key] = (mp, hm, psr, path, bmask)
        if lost is not None:
            lost.update(key for key, a in best_any.items() if a[2])
        return best_walk, best_run

    forward = not kw.get("backward")
    default_accepted: dict = {}
    _facing_bfs_deque(board, start_x, start_y, start_facing, walk_mp, run_mp, search_piloting,
                      accepted_out=default_accepted, **kw)
    java_accepted: dict = {}
    _facing_bfs_deque(board, start_x, start_y, start_facing, walk_mp, run_mp, search_piloting,
                      java_search=True, accepted_out=java_accepted,
                      prone_stand_cost=prone_stand_cost if just_stood else 0, **kw)
    # The Java-order search's outputs first: where it has an end state's walk
    # path, that is the output; likewise its run path, unless it falls under
    # *run_floor* (*low*). The default search's records are read only for what
    # that leaves open -- end states the Java-order search does not reach
    # (walk, run) or reaches with a run path under the floor -- which is a
    # small part of them. Same outputs as reading both in full: the default's
    # were overwritten everywhere else, and the paths that pass the floor
    # (*safe*) are looked at only for an end state whose run output is under it.
    #
    # An end state whose best Java-order run path is one the water-run rule
    # rules out (*lost*): there the default search's best run path is read too
    # and kept unless the Java-order search's best legal one is better
    # (isBetterPath; the default's on a tie, read first), so that no Java run
    # variant is lost (the Java state corpus: Java runs of 5 hexes past the
    # BattleForce 2 bridge that the Java-order search reaches only through the
    # water). Not a rule of Java's: a compensation for the Java-order search,
    # the sim's emulation of Java's queue, which is not Java's at every water
    # hex, so its best path to an end state Java reaches legally can be an
    # illegal one.
    lost: set = set()
    java_walk, java_run = outputs(java_accepted, True, _NO_KEYS, _NO_KEYS, None, lost)
    low = {key for key, data in java_run.items() if data[2] < run_floor}
    safe: dict = {}
    reread = low | lost if lost else low
    walk, run = outputs(default_accepted, False, java_walk,
                        java_run.keys() - reread if reread else java_run, safe)
    walk.update(java_walk)
    for key, data in java_run.items():
        kept = run.get(key)
        if kept is not None and data[2] < run_floor <= kept[2]:
            continue
        if kept is not None and key in lost and not better(data[1], data[2], kept[1], kept[2]):
            continue
        run[key] = data
    # an end state whose run path would be dropped keeps a run path that would
    # not, when either search accepted one (fewer hexes, or the other search's):
    # the best of them, the default search's on a tie (it was read first)
    under = [key for key, data in run.items() if data[2] < run_floor]
    if under:
        java_safe: dict = {}
        if not low.isdisjoint(under):
            outputs(java_accepted, True, java_walk, _NO_KEYS, java_safe)
        for key in under:
            keep = safe.get(key)
            other = java_safe.get(key)
            if other is not None and (keep is None
                                      or better(other[1], other[2], keep[1], keep[2])):
                keep = other
            if keep is not None:
                run[key] = keep
    return walk, run


#: ``_search_outputs`` run factors that are not a skid factor (0..1)
_NO_PAVEMENT = 2.0
_BRIDGE_RUN = -1.0
_NO_KEYS: frozenset = frozenset()


def _apply_move_legality_filter(moves: list[dict], unit: Unit) -> list[dict]:
    """The damaged-unit rules of Java's ``MoveStep.compileIllegal`` as they
    come out in the RL list (``RLBotClient.enumerateLegalMoves``).

    Java's searches start a prone unit's path with GET_UP
    (``computePaths``, RLBotClient.java:1614-1616; the jump search with
    GET_UP + START_JUMP, :1504-1507), so every move of a prone unit but the
    empty path (the stay, :1466) begins with that step, and a rule that makes
    it illegal leaves the stay alone -- an illegal step makes every later one
    illegal (MoveStep.java:2649-2652). In Java's order:

    - Destroyed gyro (two hits), prone (MoveStep.java:2256-2262): any step but
      a turn at 1 MP used or less is illegal -- GET_UP too. The turn lying
      down that the rule allows is a path Java's RL list never builds (it has
      no path without GET_UP), so the list is the stay. Standing (:2263-2283):
      no step that costs MP.
    - Both arms and a leg gone (:2288-2295): GET_UP illegal, the stay only.
    - A mek with run MP 1 that has spent none may get up, as a run
      (:2299-2304) -- written after the gyro rule, it makes GET_UP legal
      again for a prone unit with a destroyed gyro and one leg (run MP 1; not
      with both arms gone: that rule returns first). The free turns after it
      (:2225-2227) are turns at 1 MP used, legal under the gyro rule; any
      other step is not. So such a unit is offered the stay and the get-up
      at each facing (Java state corpus: an UrbanMech, 2 decisions; the roll
      is at 13 with the leg and the gyro, a certain fall).
    """
    if unit.prone:
        from megamek_gym.sim.unit import Location

        # Can't stand if both arms destroyed + either leg destroyed
        la_dead = unit.loc_destroyed[Location.LA]
        ra_dead = unit.loc_destroyed[Location.RA]
        rl_dead = unit.loc_destroyed[Location.RL]
        ll_dead = unit.loc_destroyed[Location.LL]
        if la_dead and ra_dead and (rl_dead or ll_dead):
            # Can't stand — only stay-prone move is legal
            return [m for m in moves
                    if m["dest_x"] == unit.x and m["dest_y"] == unit.y
                    and m["hexes_moved"] == 0 and m["mp_used"] == 0]
        if unit.gyro_hits >= 2:
            get_up = 1 if unit.run_mp == 1 else 0       # MP of a get-up that is legal
            return [m for m in moves
                    if m["dest_x"] == unit.x and m["dest_y"] == unit.y
                    and m["hexes_moved"] == 0 and not m.get("is_jump")
                    and (m["mp_used"] == 0 or m["mp_used"] == get_up)]
    elif unit.gyro_hits >= 2:
        # Standing with destroyed gyro: no MP for biped Mechs
        return [m for m in moves if m["mp_used"] == 0]

    return moves


def enumerate_moves(unit: Unit, board: Board,
                    enemy: Unit | list[Unit] | None = None,
                    allow_sprint: bool = False,
                    step_search: bool = True) -> list[dict]:
    """Enumerate legal moves for a unit: Java's RL legal-move list
    (``RLBotClient.enumerateLegalMoves``).

    *enemy* can be a single Unit or a list of Units. All non-destroyed,
    deployed enemy hexes are blocked during pathfinding.

    On a board with buildings the ground moves and jumps come from Java's
    step search with each step's elevation (``inside.rl_moves`` /
    ``inside.jump_moves``: the floor rule, the walls, weak buildings searched
    and dropped by the collapse filter, a jump from the unit's own elevation)
    for every start; each such move carries ``elevations`` /
    ``end_elevation`` and is played with them
    (``Game._resolve_movement_psrs``). Elsewhere the default search, which
    puts a unit on every roof it reaches (T-741). *step_search* False keeps
    the default search for a unit that is not inside a building: no reader
    asks for it since T-760 / T-761 / T-762 (enemy reach, the reply blocks, a
    scripted opponent's list and ``reachable_closure`` take the default
    True); the seeded-error controls of tests/test_other_unit_lists_java.py
    do.
    """
    if unit.destroyed or not unit.deployed:
        return []

    # Shutdown: exactly 1 legal move (stand still), matching Java's
    # RLBotClient.enumerateLegalMoves() which always adds an empty MovePath
    # before pathfinding.  getRunMP() returns 0 for shutdown units, so only
    # the stand-still survives.
    # An unconscious pilot likewise (Entity.isImmobile: MoveStep.java:3146
    # leaves every step of the path illegal, so the mek stands still).
    if unit.shutdown or unit.unconscious:
        return _stand_still_moves(unit)

    # Build set of blocked hexes from all enemies.
    # Java's MovePathLegalityFilter calls isMovementPossible() on every
    # neighbor, which blocks Mechs from entering enemy-occupied hexes
    # (MoveStep.java:3396-3401).  This prevents exploring THROUGH the
    # enemy hex, not just ending there.
    blocked_hexes: set[tuple[int, int]] = set()
    # the units on each blocked hex (stacking_occupant: None on the roof /
    # where the hex puts a unit, (elevation, prone) inside a building)
    occupants: dict[tuple[int, int], list] = {}
    if enemy is not None:
        enemies = enemy if isinstance(enemy, list) else [enemy]
        for e in enemies:
            if not e.destroyed and e.deployed:
                blocked_hexes.add((e.x, e.y))
                occupants.setdefault((e.x, e.y), []).append(
                    stacking_occupant(e, board) if board.has_any_building else None)

    # For internal pathfinder API, pass single blocked_hex (first enemy)
    # or None. The pathfinders use blocked_hex for single-hex blocking;
    # we'll also do full stacking filter at output.
    enemy_xy: tuple[int, int] | None = None
    occupant = None
    if len(blocked_hexes) == 1:
        enemy_xy = next(iter(blocked_hexes))
        if len(occupants[enemy_xy]) == 1:
            occupant = occupants[enemy_xy][0]

    # TacOps sprinting: a prone mek may sprint too, standing up first (Java:
    # MoveStep.compileMovementType types the steps after GET_UP by their MP like
    # any other, MoveStep.java:2073-2186; the prone-movement rule, :2078-2093,
    # holds only while the step is prone). Until 2026-12-06 the sim offered no
    # sprint to a prone unit.
    sprint_mp = unit.sprint_mp if allow_sprint else None

    inside = board.has_any_building and (
        (step_search and _building_step_search) or _is_inside(unit, board))
    if inside:
        # a board with buildings (T-741; a unit inside one since buildings
        # step B3): Java's searches with the steps' elevations
        # (``megamek_gym.sim.inside``), the end checked for stacking with
        # them; its jumps (below) start from its elevation
        from megamek_gym.sim import inside as _inside
        enemies = ([] if enemy is None else enemy if isinstance(enemy, list) else [enemy])
        occ_levels = _inside.enemy_levels(board, enemies)
        moves = [m for m in _inside.rl_moves(unit, board, enemies, sprint_mp=sprint_mp)
                 if _inside.end_stacking_ok(board, unit, m, occ_levels)]
        if unit.jump_mp > 0:
            stand_cost = (1 if unit.run_mp == 1 else 2) if unit.prone else 0
            if unit.run_mp >= stand_cost:
                moves.extend(_inside.jump_moves(unit, board, enemy_xy=enemy_xy,
                                                stand_cost=stand_cost, occupant=occupant))
    elif unit.prone:
        moves = _enumerate_prone_moves(unit, board, enemy_xy=enemy_xy, sprint_mp=sprint_mp,
                                       occupant=occupant)
        # A prone unit with jump jets: Java's RL list starts its jump search
        # from GET_UP + START_JUMP (RLBotClient.java:1504-1512), so the jumps
        # are offered with the get-up step's MP counted in the jump
        # (``_enumerate_jump_moves`` *stand_cost*). GET_UP is compiled before
        # START_JUMP makes the path a jump, so it is typed by the walk / run
        # MP as in a ground path (MoveStep.java:2074-2077; the unit needs the
        # run MP for it, ``_enumerate_prone_moves``), and an illegal GET_UP
        # makes every step after it illegal (:2649-2652).
        stand_cost = 1 if unit.run_mp == 1 else 2
        if unit.jump_mp > 0 and unit.run_mp >= stand_cost:
            moves.extend(_enumerate_jump_moves(
                unit, board, enemy_xy=enemy_xy, stand_cost=stand_cost, occupant=occupant))
    else:
        moves = _enumerate_standing_moves(unit, board, enemy_xy=enemy_xy,
                                          sprint_mp=sprint_mp, occupant=occupant)
        if unit.jump_mp > 0:
            moves.extend(_enumerate_jump_moves(unit, board,
                                               enemy_xy=enemy_xy, occupant=occupant))

    # compileIllegal() edge cases for damaged units (defense-in-depth)
    moves = _apply_move_legality_filter(moves, unit)

    # Stacking filter (defense-in-depth): remove any moves that end on
    # any enemy hex.  The pathfinder already blocks entering the primary
    # enemy hex during exploration, but this output filter catches all
    # blocked hexes and edge cases.
    # Exception: building hexes where the entering mech would be at a
    # different level than every unit there (``stacking_allowed``: the roof
    # rule, or the level-aware check against a unit inside the building).
    if blocked_hexes:
        moves = [m for m in moves
                 if (m["dest_x"], m["dest_y"]) not in blocked_hexes
                 or (inside and "elevations" in m)        # checked above
                 or all(stacking_allowed(board, unit, m["dest_x"], m["dest_y"], occ,
                                         jumping=m.get("is_jump", False))
                        for occ in occupants[(m["dest_x"], m["dest_y"])])]

    # Building collapse filter with 10-ton safety margin and the mass of the
    # units in the building, bridges included: Java's willBuildingCollapse()
    # (RLBotClient.java:1705-1737; ``_rl_will_building_collapse``).
    # (Nothing to check on a board without a building or bridge: every CF is 0.)
    if _board_move_sets(board)[2]:
        others = {}
        if enemy is not None:
            for e in (enemy if isinstance(enemy, list) else [enemy]):
                if not e.destroyed and e.deployed:
                    others[(e.x, e.y)] = others.get((e.x, e.y), 0) + e.template.tonnage
        moves = _rl_collapse_filter(moves, unit, board, others)

    # Running with a damaged gyro or hip rolls piloting (Entity
    # .checkRunningWithDamage: MOVE_RUN / MOVE_SPRINT, a mek that can fall),
    # appended to the path's rolls (SharedUtility.java:599-601), so it is in
    # the RL list's success probability too.
    run_p = run_damage_probability(unit, board)
    if run_p < 1.0:
        walk_mp = unit.walk_mp
        sprint_p = run_damage_probability(unit, board, sprint=True)
        for m in moves:
            if m.get("is_sprint"):
                m["success_probability"] *= sprint_p
            elif not m.get("is_jump") and m["mp_used"] > walk_mp:
                m["success_probability"] *= run_p

    # PSR fall tolerance: reject paths with >70% cumulative fall risk,
    # matching Java's getMovePathSuccessProbability() < FALL_TOLERANCE (0.3).
    # Java skips the GET_UP PSR in this calculation; Python matches naturally
    # since stand-up PSR is never computed in the pathfinders.
    moves = [m for m in moves if m.get("success_probability", 1.0) >= _RL_FALL_TOLERANCE]

    for i, m in enumerate(moves):
        m["index"] = i

    return moves


def _is_inside(unit: Unit, board: Board) -> bool:
    from megamek_gym.sim.elevation import in_building
    return in_building(unit, board)


def run_damage_probability(unit: Unit, board: Board, sprint: bool = False) -> float:
    """Probability of the piloting roll a mek makes for running with a damaged
    gyro or hip (Java ``Entity.checkRunningWithDamage``: the base piloting
    roll plus the terrain modifier of the hex it stands on); 1.0 without such
    damage. The path success probability of the RL list (``enumerate_moves``:
    Java's ``RLBotClient.getMovePathSuccessProbability``, the 0.3 filter) and
    of Princess's paths (``princess_paths``: validation, her fall term) carry
    it (``SharedUtility.doPSRCheck`` appends it after the steps' rolls,
    SharedUtility.java:599-601). The roll itself is made when the move is
    played (``game_movement.MovementPhaseMixin._resolve_run_damage_psr``,
    since 2026-11-30); at the start of a move its condition is this one
    (``game_movement.runs_with_damage``). *sprint*: the roll of a sprinting
    mek (``checkRunningWithDamage(MOVE_SPRINT)``: +2, ``sprint_piloting``)."""
    if unit.prone:
        # "canFall()": a mek that starts the move prone makes no such roll in
        # the path's success probability (Mek.canFall: !isProne())
        return 1.0
    if not unit.runs_with_damage():
        # a bad gyro slot or a hip crit; a hit of this phase is not bad yet
        # (Entity.getBadCriticalSlots / Mek.hasHipCrit, Unit.runs_with_damage)
        return 1.0
    base = unit.base_piloting_target()
    if sprint:
        base = sprint_piloting(base)
    target = base + terrain_psr_modifier(board, unit.x, unit.y)
    return _psr_success_prob(target)


def _will_building_collapse(move: dict, board: Board,
                            effective_tonnage: float,
                            start_x: int = -1, start_y: int = -1) -> bool:
    """Check if a move would cause a building collapse: the rule of
    Princess's ``validate_paths`` (``princess_paths``). The RL list has its
    own port of Java's rule since 2026-11-29 (``_rl_will_building_collapse``).

    Java's rule, for the RL list (``RLBotClient.willBuildingCollapse``,
    RLBotClient.java:1705-1737) and Princess's ``validatePaths`` alike
    (``PathRanker.willBuildingCollapse``, PathRanker.java:531-573): a jump
    checks its landing hex, any other path every step of ``getSteps()`` --
    a forward step at the hex entered, a turn at the hex the unit stands on,
    so a path that starts with a turn checks the start hex and the empty
    stand-still path checks nothing -- and a step's building collapses when
    tonnage + 10 plus the mass of every unit already in or on the building at
    that hex (``BotClient.getMassOfAllInBuilding``, BotClient.java:753-768:
    the mover itself when it starts there, an enemy standing in it) is above
    its current CF.

    The sim's version (*effective_tonnage* = tonnage + 10): the path's
    forward-step hexes and the destination, never the start hex (a stand-still
    move is skipped; a move that turns in a weak building hex before leaving
    it is not caught), and **no mass of units already in the building**. Both
    differences matter only on boards with buildings (City (Downtown)) and
    are docs/TODO.md T-055 ("collapse-mass rule"); the pathfinder does not enter
    a weak building (unit tonnage > CF) during enumeration.
    """
    if move.get("is_jump", False):
        # Jump: only check destination
        dx, dy = move["dest_x"], move["dest_y"]
        cf = board._bldg_cf[dx][dy]
        return cf > 0 and effective_tonnage > cf

    # Walk/run: check every hex in the path (FORWARD step destinations)
    path = move.get("path", ())
    for hx, hy in path:
        cf = board._bldg_cf[hx][hy]
        if cf > 0 and effective_tonnage > cf:
            return True
    # Check destination hex
    dx, dy = move["dest_x"], move["dest_y"]
    cf = board._bldg_cf[dx][dy]
    if cf > 0 and effective_tonnage > cf:
        # Stand-still: dest == start with empty path → skip (matches Java)
        if not path and dx == start_x and dy == start_y:
            return False
        return True
    # The starting hex is not checked (Java checks it for a path whose steps
    # include a turn there: docstring). The pathfinder already blocks
    # entering weak buildings during enumeration (unit_tonnage > bldg_cf).
    return False


def _rl_will_building_collapse(move: dict, unit: Unit, board: Board,
                               others: dict[tuple[int, int], float]) -> bool:
    """Java's collapse filter of the RL list, ``RLBotClient.willBuildingCollapse``
    (RLBotClient.java:1705-1737, a port of ``PathRanker.willBuildingCollapse``).

    A building is what ``Board.getBuildingAt`` returns: a building hex or a
    bridge hex (a bridge is a ``BuildingTerrain``, Board.java:429-435). With
    ``mass`` = the mover's weight + 10:

    - a jump (:1713-1721) checks its landing hex only;
    - any other path (:1723-1735) checks every step of ``getSteps()`` at the
      step's position: a hex step at the hex entered, a turn or the get-up
      step at the hex it is made in -- so a path that begins with a turn or
      with GET_UP (every move of a prone unit but the stay) checks the start
      hex, and the empty path (the stay) checks nothing;
    - a checked hex collapses when ``mass`` plus the weight of every unit in
      or on the building there is above its current CF.
      ``BotClient.getMassOfAllInBuilding`` (BotClient.java:753-770) sums the
      units whose position is that hex and whose elevation is not above the
      roof / the deck -- **the mover itself** at the hex it starts in (the
      path does not move the entity), again when a path comes back to it, and
      an enemy standing there.

    So a unit standing on a roof or a bridge deck that carries less than twice
    its weight + 10 keeps only the paths without a step in that hex: straight
    ahead or straight back without a turn first, and the stay; lying on it,
    the stay (every other path starts with GET_UP).

    *others*: ``{hex: tons}`` of the other units on the board. The sim's unit
    on a building hex is on the roof and on a bridge hex on the deck; both
    count in Java, as a unit inside the building does (unit elevation,
    docs/sim-status.md "Building movement + collapse").

    The sim's moves carry the hexes entered, not Java's steps: a step in the
    start hex is read off the move -- a prone start (GET_UP), no hex entered
    (turns in place), or a first hex step in another direction than the
    unit's facing allows (a turn first). The first hex is the one of the path
    the sim carries (docs/sim-status.md "Skidding": not always Java's path).
    """
    tons = unit.template.tonnage
    mass = tons + 10
    bldg_cf, bridge_cf = board._bldg_cf, board._bridge_cf
    sx, sy = unit.x, unit.y

    # a hex collapses when mass + the units there (+ the mover at its start hex) > CF
    if move.get("is_jump", False):
        x, y = move["dest_x"], move["dest_y"]
        cf = bldg_cf[x][y] or bridge_cf[x][y]
        return cf > 0 and (mass + others.get((x, y), 0)
                           + (tons if (x, y) == (sx, sy) else 0)) > cf
    if move["mp_used"] == 0:
        return False                    # the empty path: no step
    path = move.get("path", ())
    if unit.prone or not path:
        step_at_start = True            # GET_UP; turns in place
    else:
        row = board.neighbor_table[sx][sy]
        d = 0
        while d < 6 and row[d] != tuple(path[0]):
            d += 1
        need = (d + 3) % 6 if move.get("backward_mask", 0) & 1 else d
        step_at_start = need != unit.facing
    if step_at_start:
        cf = bldg_cf[sx][sy] or bridge_cf[sx][sy]
        if cf > 0 and mass + others.get((sx, sy), 0) + tons > cf:
            return True
    for hx, hy in path:
        cf = bldg_cf[hx][hy] or bridge_cf[hx][hy]
        if cf > 0 and (mass + others.get((hx, hy), 0)
                       + (tons if (hx, hy) == (sx, sy) else 0)) > cf:
            return True
    return False


def _rl_collapse_filter(moves: list[dict], unit: Unit, board: Board,
                        others: dict[tuple[int, int], float]) -> list[dict]:
    """*moves* without those ``_rl_will_building_collapse`` drops: the same
    verdict per move, from two facts worked out once per list instead of per
    move and hex -- the hexes that will not carry the unit entering them
    (*weak*: mass + 10 + the units there > CF) and whether the start hex
    carries a step made in it (*start_weak*: the mover's own weight on top).
    Neither on most calls (no move can be dropped: the list comes back as it
    is); otherwise a move is dropped when its path touches a weak hex, or,
    on a weak start hex, when it has a step there (GET_UP, turns in place, a
    turn before the first hex step, a path that comes back through it). A
    jump is judged at its landing hex, the empty path never.

    A ``_rl_will_building_collapse`` replaced at run time (the tests'
    controls) is called per move, as before."""
    if _rl_will_building_collapse is not _RL_WILL_BUILDING_COLLAPSE:
        return [m for m in moves if not _rl_will_building_collapse(m, unit, board, others)]
    tons = unit.template.tonnage
    mass = tons + 10
    bldg_cf, bridge_cf = board._bldg_cf, board._bridge_cf
    sx, sy = unit.x, unit.y
    start = (sx, sy)
    weak = set()
    for h in _board_move_sets(board)[2]:
        cf = bldg_cf[h[0]][h[1]] or bridge_cf[h[0]][h[1]]
        if cf > 0 and mass + others.get(h, 0) > cf:
            weak.add(h)
    cf = bldg_cf[sx][sy] or bridge_cf[sx][sy]
    start_weak = cf > 0 and mass + others.get(start, 0) + tons > cf
    weak.discard(start)                 # the start hex is judged with the mover's weight
    if not weak and not start_weak:
        return moves
    prone, facing = unit.prone, unit.facing
    row = board.neighbor_table[sx][sy]
    kept = []
    for m in moves:
        if m.get("is_jump", False):
            dest = (m["dest_x"], m["dest_y"])
            if start_weak if dest == start else dest in weak:
                continue
        elif m["mp_used"] != 0:
            path = m.get("path", ())
            if weak and not weak.isdisjoint(path):
                continue
            if start_weak:
                if prone or not path or start in path:
                    continue
                first = path[0]
                d = 0
                while d < 6 and row[d] != first:
                    d += 1
                if ((d + 3) % 6 if m.get("backward_mask", 0) & 1 else d) != facing:
                    continue
        kept.append(m)
    return kept


_RL_WILL_BUILDING_COLLAPSE = _rl_will_building_collapse


def _is_better_output(new_hm: int, new_psr: float,
                      e_hm: int, e_psr: float) -> bool:
    """Check if a new path is better for output selection.

    Matches Java's isBetterPath: prefers more hexes moved (better TMM
    defensive modifier), tiebroken by higher PSR success probability.
    """
    if new_hm != e_hm:
        return new_hm > e_hm
    return new_psr > e_psr


_IS_BETTER_OUTPUT = _is_better_output


def _candidate_is_worse(deque: list[tuple[int, int, float, bool]],
                        cand_mp: int, cand_hm: int, cand_bwd: bool = False) -> bool:
    """Check if candidate should be rejected from a node's Pareto deque.

    Faithful translation of Java's ``candidateIsWorseThanTopOfStack``
    (LongestPathFinder.java:187-262).  The deque is sorted by mp ascending;
    we compare against the *last* entry.  ``hm`` is Java's
    ``MovePath.getHexesMoved()`` (``java_hexes_moved``: the count restarts at
    every forward / backward gear change), and at equal hexes a candidate whose
    last hex step is in the other gear than the top's is kept (Java "preserve
    both forward and backward movements"; it only happens in the backward
    pass, where the board-edge fallback mixes in forward steps).

    The FIFO counter in the heap tuple ensures that equal ``(mpUsed, -hexesMoved)``
    entries are popped in insertion order, approximating Java's PriorityQueue
    binary-heap behavior (approximately FIFO for comparator-equal entries).

    Simplified vs Java: no prone/hull-down comparison (handled externally),
    no waypoint logic.
    """
    if not deque:
        return False

    top_mp, top_hm, _top_psr, top_bwd = deque[-1]

    # PQ ordering guarantees top_mp <= cand_mp; if violated, reject
    if top_mp > cand_mp:
        return True

    # Top already reached more hexes at same-or-lower MP
    if top_hm > cand_hm:
        return True

    if top_hm == cand_hm:
        # Same hexes: kept only when the last step is in the other gear
        return top_bwd == cand_bwd

    # top_hm < cand_hm: candidate went farther.
    # Accept only if candidate used strictly MORE mp (extends Pareto frontier).
    # If same mp, this shouldn't happen (PQ processes equal-mp in hex order)
    # but reject to be safe.
    return top_mp == cand_mp


def java_step_distances(n_steps: int, backward_mask: int = 0) -> list[int]:
    """Java's ``MoveStep.distance`` after each of a path's *n_steps* hex steps.

    ``MoveStep.compileMove`` (MoveStep.java:484-488) restarts the count when a
    step's gear differs from the previous step's (``if (prev.isThisStepBackwards()
    != isThisStepBackwards()) setDistance(0);`` then ``addDistance(1)``); turns
    and the get-up step keep it. Bit *i* of *backward_mask* is set when hex step
    *i* went backwards. The move starts in forward gear (``Entity.inReverse`` is
    cleared every round). ``MovePath.getHexesMoved()`` is the last value, and the
    server stores it as ``Entity.delta_distance`` (MovePathHandler.java:472),
    which the target movement modifier reads.
    """
    out = []
    d = 0
    prev_bwd = False
    for i in range(n_steps):
        bwd = bool(backward_mask >> i & 1)
        if bwd != prev_bwd:
            d = 0
        d += 1
        out.append(d)
        prev_bwd = bwd
    return out


def java_hexes_moved(n_steps: int, backward_mask: int = 0) -> int:
    """``MovePath.getHexesMoved()`` of a path (``java_step_distances``)."""
    d = java_step_distances(n_steps, backward_mask)
    return d[-1] if d else 0


def _facing_bfs_deque(board: Board, start_x: int, start_y: int,
                      start_facing: int,
                      walk_mp: int, run_mp: int, piloting: int,
                      free_turns: bool = False,
                      backward: bool = False,
                      start_facings: list[int] | None = None,
                      blocked_hex: tuple[int, int] | None = None,
                      has_just_stood: bool = False,
                      unit_tonnage: int = 0,
                      java_search: bool = False,
                      accepted_out: dict | None = None,
                      prone_stand_cost: int = 0,
                      blocked_ok: bool | None = None,
                      java_bsteps: bool = False,
                      ) -> tuple[dict, dict]:
    """Deque-relaxation pathfinder matching Java's LongestPathFinder.

    Returns ``(best_walk, best_run)`` dicts mapping
    ``(x, y, facing) -> (mp_used, hexes_moved, psr_prob, path, backward_mask)``.
    ``hexes_moved`` is Java's ``MovePath.getHexesMoved()``: the hex steps since
    the last forward / backward gear change (``java_step_distances``), which
    Java's pathfinder orders and relaxes on; ``backward_mask`` has bit *i* set
    when hex step *i* of ``path`` went backwards.

    Uses **lazy relaxation** matching Java's ``AbstractPathFinder.run()``:
    candidates are pushed to the priority queue unconditionally when their
    parent is accepted, and only relaxed (checked against the node's Pareto
    deque) when popped.  This prevents over-exploration from eagerly-accepted
    intermediate paths whose deque state may change before they're processed.

    When *backward* is True, movement steps go to the hex behind the unit
    (``neighbor(x, y, (facing+3)%6)``) while facing is unchanged, matching
    Java's ``MoveStepType.BACKWARDS`` pass.  Backward movement prohibits
    running (``BackwardStep.setRunProhibited(true)`` in Java), so the
    effective MP limit is *walk_mp* — only walk-speed paths are produced.

    *start_facings*: seed the pathfinder from multiple facings at the start
    hex (all at mp=0).  Used for prone paths where GET_UP allows free
    initial turns: seeding all 6 facings in a single run avoids the
    over-generation from merging 6 independent runs.

    *java_search* (Princess's candidate paths, ``princess_paths``): search as
    Java does where the default search is a superset built for the RL move
    list — one node per hex and keyed facing whatever the path's
    run-prohibited state, and a run-prohibited path (water entered) explored
    up to the pass's MP limit like any other (Java drops the illegal ones only
    after the search, so they compete for the node's deque).
    *accepted_out*: receives the accepted paths per Java node, in acceptance
    order: ``(x, y, facing, mp, hexes, psr, path, backward_mask, run_blocked)``
    — a node's list is Java's deque.
    *prone_stand_cost* (with *java_search* and *has_just_stood*): the get-up
    step's MP. Java starts a prone unit's search from the empty prone path,
    whose neighbours are a turn either way lying down (1 MP) and the get-up
    step; the turned paths' own get-ups lose to the free turns after standing,
    but all of them sit in the queue and shift the order in which equal
    candidates leave it. They are queued here as Java queues them (MP counted
    from the get-up: the prone start is at ``-prone_stand_cost``) and never
    reported.
    *java_bsteps* (with *java_search*; a unit at elevation 0 on plain ground
    at the start): Java's search rule for steps into and on buildings
    (``_building_step_table``): a climb of more than 2 levels onto a roof is
    searched as an illegal path, recorded in *accepted_out* with
    ``run_blocked`` 2 and no neighbours, never an output; a backward step onto
    a low roof from the ground is possible; no step from a roof over 2 levels.
    *blocked_ok*: whether a step may enter *blocked_hex*, decided by the
    caller (``stacking_ok``: the level-aware check against a unit inside a
    building); None asks ``_building_allows_stacking`` (a unit where its hex
    puts it: the roof rule).
    """
    if blocked_ok is not None and blocked_hex is not None:
        # decided by the caller: allowed is no blocked hex at all (the step
        # check reads nothing else of it); refused blocks the hex outright
        if blocked_ok:
            blocked_hex = None
    force_block = blocked_ok is False and blocked_hex is not None
    if start_facings is not None and type(start_facings) not in (list, tuple):
        # a one-shot iterable (a generator) read once, so that the Python body
        # sees the same facings after the compiled form declines
        start_facings = list(start_facings)
    if _pathfind is not None:
        out = _compiled_search(board, start_x, start_y, start_facing, walk_mp, run_mp,
                               piloting, free_turns, backward, start_facings, blocked_hex,
                               has_just_stood, unit_tonnage, java_search, accepted_out,
                               prone_stand_cost, force_block, java_bsteps and java_search)
        if out is not None:
            return out
    turn_cost = 0 if free_turns else 1

    # Backward movement prohibits running in Java (BackwardStep.java)
    eff_run_mp = walk_mp if backward else run_mp

    # Output dicts (best path per walk/run, using isBetterPath criterion)
    # Values: (mp, hexes_moved, psr, path, backward_mask) where path is tuple of
    # (x,y) hexes entered
    best_walk: dict[tuple[int, int, int], tuple[int, int, float, tuple, int]] = {}
    best_run: dict[tuple[int, int, int], tuple[int, int, float, tuple, int]] = {}

    # Implementation notes (speed; the search is the one described above, step
    # for step -- tests/data/game_hashes.json pins its output on whole games):
    # - A node is an int, ((x * height + y) * 6 + keyed facing) * 2 + run_blocked.
    # - Of a node's Pareto deque only the top is ever read
    #   (candidateIsWorseThanTopOfStack), so only the top is kept: ``tops``.
    # - Queue entries are flat tuples whose first field is the sort key. heapq
    #   (the RL list's search): (mp, -hexes, insertion seq) packed in one int,
    #   unique, so no comparison reads further. Java's PriorityQueue
    #   (java_search): mp * 1024 - hexes, its sift loops inlined below
    #   (``_java_pq_push`` / ``_java_pq_pop`` are the reference forms).
    # - The board checks of a forward / backward step depend only on the hex,
    #   the facing and the call's constants: memoised per call in ``fwd_memo``.
    height = board.height
    nb_table = board.neighbor_table
    cost_table = _search_cost_table(board)
    elev_diff = board.elev_diff_table
    bridge_cf = board._bridge_cf
    bldg_cf = board._bldg_cf
    depth_t = board._depth
    psr_probs = _PSR_PROBS
    fwd_memo = [None] * (board.width * height * 6)
    _NO_STEP = ()            # memo value: no hex step from this hex and facing
    # step types (locals)
    S_FWD, S_TL, S_TR = _STEP_FORWARD, _STEP_TURN_LEFT, _STEP_TURN_RIGHT
    S_JSL, S_JSR = _STEP_JS_TURN_LEFT, _STEP_JS_TURN_RIGHT
    S_PRONE, S_PTR, S_PTL = _STEP_PRONE_START, _STEP_PRONE_TURN_RIGHT, _STEP_PRONE_TURN_LEFT
    MAXC = _MAX_CONSEC_TURNS
    split_rb = not java_search
    java_bsteps = java_bsteps and java_search
    if java_bsteps:
        bstep_table, tall_roof = _building_step_table(board)
        bstep_memo = [None] * (board.width * height * 6)

    # Seed from one or more start facings.
    # Matching Java: starting edges go into the priority queue only;
    # deques start empty and are populated via lazy relaxation at pop time.
    facings = start_facings if start_facings is not None else [start_facing]
    initial_step = _STEP_NONE
    if has_just_stood:
        # Match Java: start from a single facing (like MovePath with GET_UP).
        # The has_just_stood state is tracked via _STEP_JS_TURN_* types so
        # the free-turn chain preserves turn constraints exactly.
        facings = [start_facing]
        initial_step = _STEP_FORWARD  # GET_UP behaves like a forward step
        # for turn constraint purposes: hasJustStood allows both turns

    # FIFO counter for tie-breaking: when (mp, -hm) are equal, earlier-inserted
    # entries pop first, matching Java's PriorityQueue approximately-FIFO
    # behavior for comparator-equal entries.
    seq = 0
    SEQ = 1 << 32
    prone_search = java_search and has_just_stood and prone_stand_cost > 0
    # nodes whose deque ends with a prone path (prone_search only)
    prone_top: set = set()
    # Entries: (key, mp, hm, cx, cy, cf, psr, step_type, consec, path,
    # run_blocked, bwd, bmask); bwd = the last hex step went backwards (a turn
    # keeps it: MoveStep.copy), bmask = which hex steps of path went backwards
    heap: list = []
    for sf in facings:
        if prone_search:
            mp0, st0 = -prone_stand_cost, S_PRONE
        else:
            mp0, st0 = 0, initial_step
        key0 = mp0 * 1024 if java_search else mp0 * 1024 * SEQ + seq
        heap.append((key0, mp0, 0, start_x, start_y, sf, 1.0, st0, 0, (), False, False, 0))
        seq += 1
    # Java's own queue order (java_search): which of two comparator-equal
    # candidates is relaxed first decides which path a node's deque ends with.
    # Its start entries all have the same key, so the list is a heap as is.
    if not java_search:
        heapq.heapify(heap)
    heappush, heappop = heapq.heappush, heapq.heappop

    # node -> top of its Pareto deque: (mp, hm, last step backwards)
    tops: dict = {}
    # Java node (x, y, keyed facing) -> accepted paths, in acceptance order;
    # dict order = the node's first acceptance (HashMap insertion order)
    accepted: dict[tuple[int, int, int], list] = {}
    pending: list = []

    while heap:
        if java_search:
            # java.util.PriorityQueue.poll (siftDownUsingComparator)
            entry = heap[0]
            item = heap.pop()
            n = len(heap)
            if n:
                xk = item[0]
                k = 0
                half = n >> 1
                while k < half:
                    child = 2 * k + 1
                    c = heap[child]
                    right = child + 1
                    if right < n:
                        r = heap[right]
                        if c[0] > r[0]:
                            c = r
                            child = right
                    if xk <= c[0]:
                        break
                    heap[k] = c
                    k = child
                heap[k] = item
        else:
            entry = heappop(heap)
        (_k, mp, hm, cx, cy, cf, psr, last_step, consec, path, run_blocked,
         bwd, bmask) = entry
        # run_blocked is part of the node key: a run-prohibited path (capped
        # at walk MP) must not dominate a run-capable path with equal
        # (mp, hexes) — its continuations are budget-limited, so letting it
        # claim the node can sterilize hexes the run-capable path would
        # reach.  Java instead explores run-prohibited paths uncapped and
        # discards them in the end-stage legality filter; splitting the node
        # reaches a superset of Java's surviving destinations, which Tier 2
        # allows (sim-only extras are acceptable, Java-only misses are not).
        # Java keys a node by its final hex and facing, with the facing
        # reversed when the last step went backwards (MovePathDestinationMap:
        # "entity moving backwards is like entity with an opposite facing"),
        # so a reverse-gear path shares its node with a forward-gear path
        # facing the other way (both meet in the backward pass, whose
        # board-edge fallback mixes in forward steps).
        jnode = (cx * height + cy) * 6 + ((cf + 3) % 6 if bwd else cf)
        node = jnode * 2 + 1 if (run_blocked and split_rb) else jnode * 2

        # --- Lazy relaxation: relax the popped candidate against its node ---
        # Matches Java's AbstractPathFinder.run() which calls
        # edgeRelaxer.doRelax(cost, e, comparator) at pop time.
        top = tops.get(node)
        if last_step >= S_PRONE:
            # A path that ends prone (candidateIsWorseThanTopOfStack: against a
            # standing top it is worse; against a prone top it has the same
            # hexes and gear, worse again).
            if top is not None:
                continue
            tops[node] = (mp, hm, bwd)
            prone_top.add(node)
            # NextStepsAdjacencyMap.getAdjacent of a prone path: turn right,
            # turn left (never back, at most three the same way), get up.
            if last_step != S_PTL and not (last_step == S_PTR and consec >= MAXC):
                if mp + 1 <= eff_run_mp:
                    pending.append(((mp + 1) * 1024, mp + 1, 0, cx, cy, (cf + 1) % 6, psr,
                                    S_PTR, consec + 1 if last_step == S_PTR else 1,
                                    (), False, False, 0))
            if last_step != S_PTR and not (last_step == S_PTL and consec >= MAXC):
                if mp + 1 <= eff_run_mp:
                    pending.append(((mp + 1) * 1024, mp + 1, 0, cx, cy, (cf + 5) % 6, psr,
                                    S_PTL, consec + 1 if last_step == S_PTL else 1,
                                    (), False, False, 0))
            if mp + prone_stand_cost <= eff_run_mp:
                m2 = mp + prone_stand_cost
                pending.append((m2 * 1024, m2, 0, cx, cy, cf, psr, initial_step, 0,
                                (), False, False, 0))
        else:
            if top is None:
                tops[node] = (mp, hm, bwd)
            elif prone_top and node in prone_top:
                # a standing path against a prone top: never worse
                prone_top.discard(node)
                tops[node] = (mp, hm, bwd)
            else:
                # _candidate_is_worse against the deque's top
                top_mp, top_hm, top_bwd = top
                if (top_mp > mp or top_hm > hm
                        or (top_bwd == bwd if top_hm == hm else top_mp == mp)):
                    continue  # Rejected — skip neighbor generation
                tops[node] = (mp, hm, bwd)

            # Record the accepted path under its Java node (x, y, keyed
            # facing); the walk / run outputs are chosen after the search, in
            # the order Java reads them back (_java_node_order).
            acc = accepted.get(jnode)
            if acc is None:
                accepted[jnode] = acc = []
            acc.append((cx, cy, cf, mp, hm, psr, path, bmask, run_blocked))
            if java_bsteps and (run_blocked == 2 or tall_roof[cx][cy]):
                # an illegal climb, or a roof over 2 levels above its floor:
                # Java's search takes no step from it (_building_step_table)
                continue

            # --- Generate neighbor candidates and push unconditionally ---
            # Matches Java: accepted path generates neighbors, all pushed.

            # "Just stood" phase: hasJustStood is true for GET_UP and
            # propagates through turns, cleared by the first FORWARD step
            # (the initial seed after has_just_stood has it as well).
            if last_step == S_JSL:
                is_js, eff_last = True, S_TL
            elif last_step == S_JSR:
                is_js, eff_last = True, S_TR
            else:
                eff_last = last_step
                is_js = (has_just_stood and last_step == S_FWD
                         and not path and cx == start_x and cy == start_y)

            # Water entry prohibits running: cap turn MP budget to walk_mp
            # for steps after water entry (the first forward step into water
            # gets amnesty, below). Backward movement also caps at walk_mp.
            eff_run_mp_cur = walk_mp if run_blocked and split_rb else eff_run_mp
            new_mp_t = mp if is_js else mp + turn_cost   # turns are free when just stood
            # on a roof it backed onto no turn (java_bsteps): a turn copies
            # the backward step's gear (MoveStep.java:1031), and a backward
            # step needs the source's altitude (the roof) to be the
            # destination's, a building's floor for a unit that started on
            # the ground (MoveStep.java:3919-3932, 3975-3988)
            turns_ok = not (java_bsteps and bwd and bldg_cf[cx][cy] > 0)

            # TURN_RIGHT (facing + 1)
            if turns_ok and eff_last != S_TL and not (eff_last == S_TR and consec >= MAXC):
                if new_mp_t <= eff_run_mp_cur:
                    seq += 1
                    pending.append((
                        new_mp_t * 1024 - hm if java_search else (new_mp_t * 1024 - hm) * SEQ + seq,
                        new_mp_t, hm, cx, cy, (cf + 1) % 6, psr,
                        S_JSR if is_js else S_TR,
                        (consec + 1) if eff_last == S_TR else 1,
                        path, run_blocked, bwd, bmask))

            # TURN_LEFT (facing - 1 = facing + 5)
            if turns_ok and eff_last != S_TR and not (eff_last == S_TL and consec >= MAXC):
                if new_mp_t <= eff_run_mp_cur:
                    seq += 1
                    pending.append((
                        new_mp_t * 1024 - hm if java_search else (new_mp_t * 1024 - hm) * SEQ + seq,
                        new_mp_t, hm, cx, cy, (cf + 5) % 6, psr,
                        S_JSL if is_js else S_TL,
                        (consec + 1) if eff_last == S_TL else 1,
                        path, run_blocked, bwd, bmask))

            # FORWARD / BACKWARD movement (clears hasJustStood): the board
            # side of the step, memoised (see _step_target)
            mi = (cx * height + cy) * 6 + cf
            if java_bsteps:
                bstep = bstep_memo[mi]
                if bstep is None:
                    bstep = bstep_memo[mi] = _building_step(
                        board, nb_table, bstep_table, cx, cy, cf, backward, blocked_hex)
                if bstep is not _NO_BSTEP:
                    if bstep:
                        nx, ny, cost, step_backward, illegal = bstep
                        new_mp_f = mp + cost
                        if new_mp_f <= eff_run_mp:
                            new_hm = hm + 1 if step_backward == bwd else 1
                            pending.append((
                                new_mp_f * 1024 - new_hm, new_mp_f, new_hm, nx, ny, cf, psr,
                                S_FWD, 0, path + ((nx, ny),), 2 if illegal else run_blocked,
                                step_backward,
                                (bmask | (1 << len(path))) if step_backward else bmask))
                    step = _NO_STEP
                else:
                    step = fwd_memo[mi]
            else:
                step = fwd_memo[mi]
            if step is None:
                step = fwd_memo[mi] = _step_target(
                    board, nb_table, cost_table, elev_diff, bridge_cf, bldg_cf, depth_t,
                    cx, cy, cf, backward, blocked_hex, start_x, start_y, unit_tonnage,
                    piloting, psr_probs) or _NO_STEP
                if force_block and step and (step[0], step[1]) == blocked_hex:
                    step = fwd_memo[mi] = _NO_STEP
            if step:
                nx, ny, cost, wet, psr_mult, step_backward = step
                new_run_blocked = run_blocked or wet
                new_mp_f = mp + cost
                # First forward step amnesty (Java MoveStep.java:2329): even if
                # the destination prohibits running (water), the first forward
                # step is allowed up to eff_run_mp. Subsequent steps after
                # water entry are capped at walk_mp (isRunProhibited
                # propagates).
                if java_search:
                    mp_cap = eff_run_mp
                elif not path and new_run_blocked and not run_blocked:
                    mp_cap = eff_run_mp
                elif new_run_blocked:
                    mp_cap = walk_mp
                else:
                    mp_cap = eff_run_mp
                if new_mp_f <= mp_cap:
                    # Java MoveStep.compileMove: the hex count restarts after a
                    # gear change (MoveStep.java:484-488)
                    new_hm = hm + 1 if step_backward == bwd else 1
                    seq += 1
                    pending.append((
                        new_mp_f * 1024 - new_hm if java_search
                        else (new_mp_f * 1024 - new_hm) * SEQ + seq,
                        new_mp_f, new_hm, nx, ny, cf,
                        psr if psr_mult is None else psr * psr_mult,
                        S_FWD, 0, path + ((nx, ny),), new_run_blocked,
                        step_backward,
                        (bmask | (1 << len(path))) if step_backward else bmask))

        if pending:
            if java_search:
                # java.util.PriorityQueue.offer (siftUpUsingComparator), in
                # the order the candidates were generated
                for item in pending:
                    xk = item[0]
                    k = len(heap)
                    heap.append(item)
                    while k > 0:
                        parent = (k - 1) >> 1
                        e = heap[parent]
                        if xk >= e[0]:
                            break
                        heap[k] = e
                        k = parent
                    heap[k] = item
            else:
                for item in pending:
                    heappush(heap, item)
            pending.clear()

    # Java node keys back to (x, y, keyed facing), in first-acceptance order
    accepted = {(jn // 6 // height, jn // 6 % height, jn % 6): acc
                for jn, acc in accepted.items()}

    # Output dicts (keyed by real (x, y, facing)), as Java's
    # RLBotClient.addWalkAndRunPaths over LongestPathFinder
    # .getAllComputedPathsUnordered(): every deque in the path-cost HashMap's
    # iteration order, each in its own order; a path replaces the one kept for
    # its end only if strictly better (isBetterPath: more hexes, then a higher
    # success probability), so ties go to the first one read. Classify by MP
    # cost: mpUsed <= walkMP -> walk, else run. (run_blocked variants of one
    # node are read as one deque, in acceptance order.)
    for jkey in _java_node_order(accepted):
        for cx, cy, cf, mp, hm, psr, path, bmask, _rb in accepted[jkey]:
            if _rb == 2:
                continue    # an illegal climb (java_bsteps)
            out_key = (cx, cy, cf)
            best = best_run if mp > walk_mp else best_walk
            existing = best.get(out_key)
            if existing is None or _is_better_output(hm, psr, existing[1], existing[2]):
                best[out_key] = (mp, hm, psr, path, bmask)

    if accepted_out is not None:
        accepted_out.update(accepted)
    return best_walk, best_run


#: Bound of the ints the compiled form takes (MP, tonnage, the get-up cost): its
#: sort keys pack MP into 64 bits; anything larger runs the Python body.
_C_INT_LIMIT = 1 << 20


def _c_int(v) -> bool:
    return type(v) is int and -_C_INT_LIMIT <= v <= _C_INT_LIMIT


def _compiled_search(board, start_x, start_y, start_facing, walk_mp, run_mp, piloting,
                     free_turns, backward, start_facings, blocked_hex, has_just_stood,
                     unit_tonnage, java_search, accepted_out, prone_stand_cost,
                     force_block=False, java_bsteps=False):
    """``_facing_bfs_deque`` through the compiled module; None when it declines,
    and the Python body runs instead.

    It is called only with inputs the compiled form reproduces exactly: exact
    ints (no float tonnage, no numpy ints: the output tuples would carry other
    types), a board of at most 2**20 hexes, the start hex on the board, facings
    0..5, a blocked hex that is None
    or a tuple of two ints, the module's mirrored helpers not replaced at run
    time (a monkeypatched ``_step_target``, ``_is_better_output``,
    ``_java_node_order``, ``water_psr_modifier``, a changed step constant or
    ``_MAX_CONSEC_TURNS``, ``Board.on_bridge_deck`` replaced on the class, a
    subclass or the instance must be honoured, which only the Python body does). Anything else, an
    off-board start included, runs the Python body (same result or same
    exception as without the module). The module itself declines a board
    table it does not reproduce (not lists / tuples of exact ints) or a path
    longer than it holds.
    """
    if _mirrors_replaced(board):
        return None
    width, height = board.width, board.height
    if not (type(width) is int and type(height) is int and width > 0 and height > 0
            and width * height <= 1 << 20
            and type(start_x) is int and 0 <= start_x < width
            and type(start_y) is int and 0 <= start_y < height
            and _c_int(walk_mp) and _c_int(run_mp) and _c_int(unit_tonnage)
            and _c_int(prone_stand_cost) and type(piloting) is int):
        return None
    initial_step = _STEP_NONE
    if has_just_stood:
        facings = [start_facing]
        initial_step = _STEP_FORWARD
    elif start_facings is not None:
        facings = list(start_facings)
    else:
        facings = [start_facing]
    for f in facings:
        if type(f) is not int or not 0 <= f < 6:
            return None
    bx = by = -1
    blocked_ok = False
    if blocked_hex is not None:
        if not (type(blocked_hex) is tuple and len(blocked_hex) == 2
                and type(blocked_hex[0]) is int and type(blocked_hex[1]) is int):
            return None
        bx, by = blocked_hex
        if 0 <= bx < width and 0 <= by < height:
            # the Python body asks this (with the same arguments) whenever a
            # step would enter the blocked hex
            blocked_ok = (not force_block
                          and _building_allows_stacking(board, start_x, start_y, bx, by))
        else:
            bx = by = -1      # never equal to an on-board hex
    # water_psr_modifier is the same for every depth >= 3 (the C side caps there)
    mults = [_PSR_PROBS.get(piloting + water_psr_modifier(d), 0.0) for d in (1, 2, 3)]
    out = _pathfind.facing_bfs_deque(
        board.neighbor_table, _search_cost_table(board), board.elev_diff_table,
        board._bridge_cf, board._bldg_cf, board._depth, width, height,
        start_x, start_y, facings, initial_step, walk_mp, run_mp, bool(free_turns),
        bool(backward), bx, by, unit_tonnage, bool(blocked_ok), bool(has_just_stood),
        bool(java_search), prone_stand_cost, accepted_out is not None, *mults,
        *(_building_step_table(board) if java_bsteps else (None, None)))
    if out is None:
        return None
    best_walk, best_run, accepted = out
    if accepted_out is not None:
        accepted_out.update(accepted)
    return best_walk, best_run


def _step_target(board, nb_table, cost_table, elev_diff, bridge_cf, bldg_cf, depth_t,
                 cx, cy, cf, backward, blocked_hex, start_x, start_y, unit_tonnage,
                 piloting, psr_probs):
    """The hex step ``_facing_bfs_deque`` takes from (cx, cy) at facing *cf*:
    ``(nx, ny, mp cost, enters water (not a bridge deck), success probability
    factor or None, backward step)``, or None when there is no legal step.

    Java's NextStepsAdjacencyMap.getAdjacent() generates a BACKWARDS step only
    when the hex behind the unit is on the board; otherwise it falls back to a
    FORWARDS step. This board-edge fallback lets "backward" paths mix in
    forward movement near edges (the pass-level walk-MP cap still applies,
    matching Java's run prohibition for paths containing a backward step).
    """
    step_backward = False
    if backward:
        rear_dir = (cf + 3) % 6
        rx, _ry = nb_table[cx][cy][rear_dir]
        step_backward = rx >= 0
        move_dir = rear_dir if step_backward else cf
    else:
        move_dir = cf
    nx, ny = nb_table[cx][cy][move_dir]
    if nx < 0:
        return None
    if (blocked_hex is not None and (nx, ny) == blocked_hex
            and not _building_allows_stacking(board, start_x, start_y, nx, ny)):
        return None  # can't enter enemy-occupied hex (MoveStep:3396)
    if unit_tonnage > 0 and bridge_cf[nx][ny] > 0 and unit_tonnage > bridge_cf[nx][ny]:
        return None  # bridge would collapse under unit weight
    if unit_tonnage > 0 and bldg_cf[nx][ny] > 0 and unit_tonnage > bldg_cf[nx][ny]:
        return None  # building would collapse under unit weight
    if step_backward and elev_diff[cx][cy][move_dir] != 0:
        return None  # backward movement impossible across elevation change
    cost = cost_table[cx][cy][move_dir]
    if cost < 0:
        return None
    # A mech entering a bridge hex ends up ON the deck from any direction
    # (climb mode ON, Java default) — it never wades in the water below.  On
    # the deck running stays legal (MoveStep.java BRIDGE_ELEV == elevation
    # exemption) and no water-entry PSR applies (Entity.checkWaterMove).
    on_bridge = board.on_bridge_deck(nx, ny)
    dest_depth = depth_t[nx][ny]
    wet = dest_depth > 0 and not on_bridge
    psr_mult = None
    if wet:
        # No elevation PSR — only cliff terrain triggers PSR. Water PSR
        # (Entity.checkWaterMove): getBasePilotingRoll + the depth modifier
        # (*piloting* is the unit's base, Unit.base_piloting_target). No
        # building PSR: with climb mode ON every building step ends on the
        # roof, and Java rolls rollMovementInBuilding only for steps that end
        # INSIDE a building (Entity.checkMovementInBuilding returns 4 for a
        # roof step; SharedUtility.doPSRCheck needs bit 2).
        psr_mult = psr_probs.get(piloting + water_psr_modifier(dest_depth), 0.0)
    return (nx, ny, cost, wet, psr_mult, step_backward)


#: ``_building_step`` memo value: the board's own rule decides the step
_NO_BSTEP = (None,)


def _building_step(board, nb_table, bstep_table, cx, cy, cf, backward, blocked_hex):
    """The step ``_facing_bfs_deque`` takes from (cx, cy) at facing *cf* by
    ``_building_step_table`` (*java_bsteps*): ``_NO_BSTEP`` when the table
    leaves it to ``_step_target`` (also a step onto *blocked_hex*), ``()`` for
    no step, else ``(nx, ny, cost, backward step, illegal)``. The direction is
    ``_step_target``'s (a backward pass steps forward at the board edge)."""
    step_backward = False
    move_dir = cf
    if backward:
        rear_dir = (cf + 3) % 6
        if nb_table[cx][cy][rear_dir][0] >= 0:
            step_backward = True
            move_dir = rear_dir
    v = bstep_table[cx][cy][move_dir]
    if v == _BSTEP_REGULAR:
        return _NO_BSTEP
    nx, ny = nb_table[cx][cy][move_dir]
    if blocked_hex is not None and (nx, ny) == blocked_hex:
        return _NO_BSTEP
    if v < 0 or (step_backward and not v & 1):
        return ()
    return (nx, ny, v >> 2, step_backward, bool(v & 2))


def _java_pq_push(q: list, x: tuple) -> None:
    """``java.util.PriorityQueue.offer`` (``siftUpUsingComparator``) on the list
    *q*, ordering entries by their first two fields only (MP used, minus hexes
    moved: ``MovePathMinMPMaxDistanceComparator``). Unlike ``heapq`` with a
    sequence number, comparator-equal entries leave the queue in the order
    Java's binary heap gives them. The queue holds ``(key, entry)`` pairs, the
    key one integer for the two fields (hexes moved stay far below 1024)."""
    xk = x[0] * 1024 + x[1]
    item = (xk, x)
    k = len(q)
    q.append(item)
    while k > 0:
        parent = (k - 1) >> 1
        e = q[parent]
        if xk >= e[0]:
            break
        q[k] = e
        k = parent
    q[k] = item


def _java_pq_pop(q: list) -> tuple:
    """``java.util.PriorityQueue.poll`` (``siftDownUsingComparator``)."""
    result = q[0]
    item = q.pop()
    n = len(q)
    if n > 0:
        xk = item[0]
        k = 0
        half = n >> 1
        while k < half:
            child = 2 * k + 1
            c = q[child]
            right = child + 1
            if right < n:
                r = q[right]
                if c[0] > r[0]:
                    c = r
                    child = right
            if xk <= c[0]:
                break
            q[k] = c
            k = child
        q[k] = item
    return result[1]


def _java_hash_coords_facing(x: int, y: int, facing: int) -> int:
    """``CoordsWithFacing.hashCode()`` (a record: ``31 * coords.hashCode() +
    facing``; ``Coords.hashCode()`` = ``Objects.hash(x, y)``), as a Java int."""
    h = 31 * (31 * (31 + x) + y) + facing
    return ((h + 2**31) % 2**32) - 2**31


def _java_hashmap_tree_order(spread: list) -> list:
    """Insertion indices of distinct keys of spread hashes *spread* (put in
    order into a ``java.util.HashMap``, default constructor) in ``values()``
    order, tree bins included: the whole table simulated, as OpenJDK 21's
    ``HashMap`` (``putVal``, ``treeifyBin``, ``resize``) and ``TreeNode``
    (``treeify``, ``putTreeVal``, ``balanceInsertion``, ``rotateLeft`` /
    ``rotateRight``, ``moveRootToFront``, ``split``, ``untreeify``) do it. A
    tree bin iterates its ``next`` chain: the bin's list order at treeification
    with the root moved to the front, then each later key linked right after
    its tree parent; a resize splits the chain in order, re-treeifies a half of
    7 or more when both halves are non-empty and untreeifies a half of 6 or
    fewer. Tree comparisons are on the spread hash as a signed int. Two keys of
    one hash in a tree bin would be ordered by ``tieBreakOrder`` (identity hash
    codes: ``CoordsWithFacing`` is not ``Comparable``), not reproducible:
    ``ValueError`` (no supported board has such keys: 961 x + 31 y + facing is
    distinct for y < 31). Checked against the real ``HashMap``:
    ``tools/validation/hashmap_order.py``, ``tests/data/hashmap_order_cases.json.gz``
    (TODO T-388)."""
    n = len(spread)
    sh = [h - (1 << 32) if h >= 1 << 31 else h for h in spread]   # Java int
    nxt = [-1] * n
    prv = [-1] * n
    left = [-1] * n
    right = [-1] * n
    par = [-1] * n
    red = [False] * n
    tree = [False] * n
    cap, thr = 16, 12
    tab = [-1] * cap

    def tie():
        raise ValueError("HashMap tree bin with two keys of one hash: Java orders "
                         "them by identity hash codes (not reproducible)")

    def rot_left(root, p):
        r = right[p]
        if r != -1:
            rl = right[p] = left[r]
            if rl != -1:
                par[rl] = p
            pp = par[r] = par[p]
            if pp == -1:
                root = r
                red[r] = False
            elif left[pp] == p:
                left[pp] = r
            else:
                right[pp] = r
            left[r] = p
            par[p] = r
        return root

    def rot_right(root, p):
        lf = left[p]
        if lf != -1:
            lr = left[p] = right[lf]
            if lr != -1:
                par[lr] = p
            pp = par[lf] = par[p]
            if pp == -1:
                root = lf
                red[lf] = False
            elif right[pp] == p:
                right[pp] = lf
            else:
                left[pp] = lf
            right[lf] = p
            par[p] = lf
        return root

    def balance(root, x):
        red[x] = True
        while True:
            xp = par[x]
            if xp == -1:
                red[x] = False
                return x
            xpp = par[xp]
            if not red[xp] or xpp == -1:
                return root
            xppl = left[xpp]
            if xp == xppl:
                xppr = right[xpp]
                if xppr != -1 and red[xppr]:
                    red[xppr] = red[xp] = False
                    red[xpp] = True
                    x = xpp
                else:
                    if x == right[xp]:
                        x = xp
                        root = rot_left(root, x)
                        xp = par[x]
                        xpp = -1 if xp == -1 else par[xp]
                    if xp != -1:
                        red[xp] = False
                        if xpp != -1:
                            red[xpp] = True
                            root = rot_right(root, xpp)
            else:
                if xppl != -1 and red[xppl]:
                    red[xppl] = red[xp] = False
                    red[xpp] = True
                    x = xpp
                else:
                    if x == left[xp]:
                        x = xp
                        root = rot_right(root, x)
                        xp = par[x]
                        xpp = -1 if xp == -1 else par[xp]
                    if xp != -1:
                        red[xp] = False
                        if xpp != -1:
                            red[xpp] = True
                            root = rot_left(root, xpp)

    def to_front(root):
        index = spread[root] & (cap - 1)
        first = tab[index]
        if root != first:
            tab[index] = root
            rp, rn = prv[root], nxt[root]
            if rn != -1:
                prv[rn] = rp
            if rp != -1:
                nxt[rp] = rn
            if first != -1:
                prv[first] = root
            nxt[root] = first
            prv[root] = -1

    def treeify(head):
        root = -1
        x = head
        while x != -1:
            following = nxt[x]
            left[x] = right[x] = -1
            if root == -1:
                par[x] = -1
                red[x] = False
                root = x
            else:
                h = sh[x]
                p = root
                while True:
                    ph = sh[p]
                    if ph == h:
                        tie()
                    xp = p
                    p = left[p] if ph > h else right[p]
                    if p == -1:
                        par[x] = xp
                        if ph > h:
                            left[xp] = x
                        else:
                            right[xp] = x
                        root = balance(root, x)
                        break
            x = following
        to_front(root)

    def put_tree(head, i):
        root = head
        while par[root] != -1:
            root = par[root]
        h = sh[i]
        p = root
        while True:
            ph = sh[p]
            if ph == h:
                tie()
            xp = p
            p = left[p] if ph > h else right[p]
            if p == -1:
                xpn = nxt[xp]
                nxt[i] = xpn
                if ph > h:
                    left[xp] = i
                else:
                    right[xp] = i
                nxt[xp] = i
                par[i] = prv[i] = xp
                tree[i] = True
                if xpn != -1:
                    prv[xpn] = i
                to_front(balance(root, i))
                return

    def chain(head):
        out = []
        while head != -1:
            out.append(head)
            head = nxt[head]
        return out

    def relink(nodes):
        for a, b in zip(nodes, nodes[1:]):
            nxt[a] = b
            prv[b] = a
        if nodes:
            prv[nodes[0]] = -1
            nxt[nodes[-1]] = -1

    def resize():
        nonlocal cap, thr, tab
        old, bit = tab, cap
        cap, thr = cap * 2, thr * 2
        tab = [-1] * cap
        for j, e in enumerate(old):
            if e == -1:
                continue
            nodes = chain(e)
            if len(nodes) == 1:
                tab[spread[e] & (cap - 1)] = e
                continue
            lo = [x for x in nodes if not spread[x] & bit]
            hi = [x for x in nodes if spread[x] & bit]
            relink(lo)
            relink(hi)
            if not tree[e]:
                if lo:
                    tab[j] = lo[0]
                if hi:
                    tab[j + bit] = hi[0]
                continue
            for half, idx, other in ((lo, j, hi), (hi, j + bit, lo)):
                if not half:
                    continue
                tab[idx] = half[0]
                if len(half) <= 6:          # untreeify
                    for x in half:
                        tree[x] = False
                elif other:
                    treeify(half[0])

    size = 0
    for i, h in enumerate(spread):
        idx = h & (cap - 1)
        p = tab[idx]
        if p == -1:
            tab[idx] = i
        elif tree[p]:
            put_tree(p, i)
        else:
            count = 1
            while nxt[p] != -1:
                p = nxt[p]
                count += 1
            nxt[p] = i
            prv[i] = p
            if count >= 8:                  # the 9th key: treeifyBin
                if cap < 64:
                    resize()
                else:
                    head = tab[idx]
                    nodes = chain(head)
                    relink(nodes)           # replacementTreeNode: prev links
                    for x in nodes:
                        tree[x] = True
                    treeify(head)
        size += 1
        if size > thr:
            resize()
    return [x for e in tab for x in chain(e)]


def _java_hashmap_capacity(spread: list) -> int | None:
    """The table capacity of a ``java.util.HashMap`` (default constructor)
    after putting distinct keys of spread hashes *spread* in order, or None
    when a bin is treeified (``HashMap.putVal``: the key appended as the 9th
    of its bin calls ``treeifyBin``, which only resizes a table under 64,
    ``MIN_TREEIFY_CAPACITY``; then ``++size > threshold`` resizes; the
    threshold is 0.75 of the capacity): the order then needs
    ``_java_hashmap_tree_order``."""
    cap, size = 16, 0
    counts: dict = {}
    for i, h in enumerate(spread):
        b = h & (cap - 1)
        c = counts.get(b, 0)
        counts[b] = c + 1
        size += 1
        resize = False
        if c >= 8:
            if cap >= 64:
                return None
            resize = True
        if resize or size > cap * 3 // 4:
            while True:
                cap *= 2
                if not (size > cap * 3 // 4):
                    break
            counts = {}
            for hh in spread[:i + 1]:
                bb = hh & (cap - 1)
                counts[bb] = counts.get(bb, 0) + 1
    return cap


def _java_node_order(nodes: dict) -> list:
    """Keys of *nodes* (insertion-ordered) in ``java.util.HashMap`` iteration
    order: by bucket ``(h ^ (h >>> 16)) & (capacity - 1)`` at the final
    capacity (``_java_hashmap_capacity``: 16, doubled whenever the size passes
    0.75 of it, or early when a bin of a table under 64 reaches 9 keys), then
    by insertion within a bucket (a resize split keeps the relative order).
    A map with a treeified bin (9 keys in one bin of a table of 64+) is
    simulated whole (``_java_hashmap_tree_order``)."""
    spread = []
    for k in nodes:
        h = _java_hash_coords_facing(*k) & 0xFFFFFFFF
        spread.append(h ^ (h >> 16))
    cap = _java_hashmap_capacity(spread)
    if cap is None:
        keys = list(nodes)
        return [keys[i] for i in _java_hashmap_tree_order(spread)]
    order = [(h & (cap - 1), i, k) for i, (h, k) in enumerate(zip(spread, nodes))]
    order.sort()
    return [k for _, _, k in order]


#: The Python functions _pathfind.c mirrors, as defined here: replaced at run
#: time (a test's monkeypatch), they are honoured only by the Python body.
_MIRRORED = (("_step_target", _step_target), ("_is_better_output", _is_better_output),
             ("_building_step", _building_step),
             ("_building_step_table", _building_step_table),
             ("_candidate_is_worse", _candidate_is_worse),
             ("_java_node_order", _java_node_order),
             ("_java_hash_coords_facing", _java_hash_coords_facing),
             ("water_psr_modifier", water_psr_modifier),
             ("jump_water_psr_modifier", jump_water_psr_modifier))
_BOARD_ON_BRIDGE_DECK = Board.on_bridge_deck
#: The constants _pathfind.c hard-codes (its step enum and MAXC), with their
#: values at import: a module-level value changed at run time is honoured only
#: by the Python body (a changed value in the source makes the build stale).
_MIRRORED_CONSTS = ("_BSTEP_REGULAR", "_STEP_NONE", "_STEP_FORWARD", "_STEP_TURN_LEFT", "_STEP_TURN_RIGHT",
                    "_STEP_JS_TURN_LEFT", "_STEP_JS_TURN_RIGHT", "_STEP_PRONE_START",
                    "_STEP_PRONE_TURN_RIGHT", "_STEP_PRONE_TURN_LEFT", "_MAX_CONSEC_TURNS")
_MIRRORED_CONST_VALUES = tuple(globals()[_n] for _n in _MIRRORED_CONSTS)


def _mirrors_replaced(board=None) -> bool:
    """True when something the compiled form mirrors was replaced at run time:
    a mirrored function, a mirrored constant, or ``on_bridge_deck`` of *board*'s
    class (``Board`` itself or a subclass overriding it) or of the instance."""
    g = globals()
    for name, fn in _MIRRORED:
        if g[name] is not fn:
            return True
    if tuple(g[n] for n in _MIRRORED_CONSTS) != _MIRRORED_CONST_VALUES:
        return True
    if Board.on_bridge_deck is not _BOARD_ON_BRIDGE_DECK:
        return True
    return board is not None and (
        type(board).on_bridge_deck is not _BOARD_ON_BRIDGE_DECK
        or "on_bridge_deck" in getattr(board, "__dict__", ()))


def sprint_piloting(piloting: int) -> int:
    """The base piloting roll of a sprinting mek: +2 (``Entity.addConditionBonuses``,
    Entity.java:8013-8015, for every roll made with the path's overall type
    ``MOVE_SPRINT``: the steps' water-entry and skid rolls, the running-with-damage
    roll; ``SharedUtility.getPSRList`` / ``MovePathHandler`` pass
    ``overallMoveType``). An automatic failure / impossible roll stays one."""
    from megamek_gym.sim.unit import AUTOMATIC_FAIL
    return piloting if piloting >= AUTOMATIC_FAIL else piloting + 2


def _sprint_outputs(unit: Unit, board: Board, walk_mp: int, run_mp: int, sprint_mp: int,
                    enemy_xy: tuple[int, int] | None, tonnage: int,
                    blocked_ok: bool | None = None) -> dict:
    """The sprint tier of the RL list's forward pass (TacOps sprinting,
    ``allow_sprint``): per end state the best path above run MP, up to sprint MP
    (``MoveStep.compileMovementType``: a path past run MP and within sprint MP
    is ``MOVE_SPRINT``, MoveStep.java:2163-2186; it stays one, :2246-2249).

    Megamek branch ``rl-sprint``'s RL list (``RLBotClient.addSprintPaths``)
    keeps the walk and run tiers as they are without sprinting and adds the best
    sprint path per end state (``isBetterPath``) when it moves more hexes than both.
    The run tier comes from the run-MP search (``_enumerate_standing_moves``),
    unchanged: Java's search to sprint MP accepts the same paths up to run MP
    (``LongestPathFinder`` takes paths in MP order). Until 2026-12-06 the sim ran
    one search to sprint MP and split its one best path per end state, which lost
    the run path wherever a sprint path moved more hexes (83 % of Java's run end
    states on Woodland).

    Here a second search to sprint MP whose rolls carry the sprint's +2
    (``sprint_piloting``: water entry, skid checks), its best path above walk MP
    per end state kept where it is past run MP. That path is the best sprint path
    (a run path with as many hexes would win the tie, read first, and then no
    sprint path moves more hexes than the run tier). The running-with-damage roll
    is the sprint's too (``run_damage_probability(sprint=True)``)."""
    run_p = run_damage_probability(unit, board, sprint=True)
    _w, best = _search_outputs(
        board, unit.x, unit.y, unit.facing,
        walk_mp, sprint_mp, sprint_piloting(unit.base_piloting_target()),
        backward=False, blocked_hex=enemy_xy, blocked_ok=blocked_ok,
        unit_tonnage=tonnage,
        run_floor=_RL_FALL_TOLERANCE / run_p if run_p > 0 else 0.0,
    )
    return {key: data for key, data in best.items() if data[0] > run_mp}


def _emit_walk_run(moves: list[dict], key: tuple[int, int, int],
                   walk_data: tuple | None, run_data: tuple | None,
                   sprint_data: tuple | None = None,
                   backward: bool = False) -> None:
    """Append walk, run, and/or sprint move dicts, applying run/sprint-only-if-more-hexes filter."""
    x, y, f = key
    bfs_pass = "backward" if backward else "forward"
    if walk_data and run_data and run_data[1] <= walk_data[1]:
        run_data = None
    # Sprint only if more hexes than best of walk/run
    if sprint_data:
        best_hm = max((walk_data[1] if walk_data else -1),
                      (run_data[1] if run_data else -1))
        if sprint_data[1] <= best_hm:
            sprint_data = None
    if walk_data:
        moves.append({"dest_x": x, "dest_y": y, "facing": f, "mp_used": walk_data[0],
                       "hexes_moved": walk_data[1], "success_probability": walk_data[2],
                       "path": walk_data[3], "backward_mask": walk_data[4], "bfs_pass": bfs_pass})
    if run_data:
        moves.append({"dest_x": x, "dest_y": y, "facing": f, "mp_used": run_data[0],
                       "hexes_moved": run_data[1], "success_probability": run_data[2],
                       "path": run_data[3], "backward_mask": run_data[4], "bfs_pass": bfs_pass})
    if sprint_data:
        moves.append({"dest_x": x, "dest_y": y, "facing": f, "mp_used": sprint_data[0],
                       "hexes_moved": sprint_data[1], "success_probability": sprint_data[2],
                       "path": sprint_data[3], "backward_mask": sprint_data[4], "is_sprint": True, "bfs_pass": bfs_pass})


_EMIT_WALK_RUN = _emit_walk_run


def _enumerate_standing_moves(unit: Unit, board: Board,
                              enemy_xy: tuple[int, int] | None = None,
                              sprint_mp: int | None = None,
                              occupant: tuple[int, bool] | None = None,
                              ) -> list[dict]:
    """Enumerate moves for a standing mech using deque-based pathfinder.
    *occupant*: the unit on *enemy_xy* when it is inside a building
    (``stacking_occupant``)."""
    walk_mp = unit.walk_mp
    run_mp = unit.run_mp
    # With sprinting (sprint_mp not None) the walk / run tiers are the ones
    # without it; the sprint tier comes from its own search (_sprint_outputs).

    if walk_mp <= 0:
        return _stand_still_moves(unit)

    tonnage = unit.template.tonnage + 10  # +10 safety margin matching Java willBuildingCollapse()
    run_p = run_damage_probability(unit, board)
    blocked_ok = _search_blocked_ok(unit, board, enemy_xy, occupant)
    fwd_w, fwd_r = _search_outputs(
        board, unit.x, unit.y, unit.facing,
        walk_mp, run_mp, unit.base_piloting_target(),
        backward=False, blocked_hex=enemy_xy,
        unit_tonnage=tonnage,
        run_floor=_RL_FALL_TOLERANCE / run_p if run_p > 0 else 0.0,
        blocked_ok=blocked_ok,
    )
    bwd_w, bwd_r = _facing_bfs_deque(
        board, unit.x, unit.y, unit.facing,
        walk_mp, run_mp, unit.base_piloting_target(),
        backward=True, blocked_hex=enemy_xy,
        unit_tonnage=tonnage, blocked_ok=blocked_ok,
    )
    fwd_s: dict = {}
    bwd_s: dict = {}    # backward: run-prohibited, so no sprint (MoveStep.isRunProhibited)
    if sprint_mp is not None and sprint_mp > run_mp:
        fwd_s = _sprint_outputs(unit, board, walk_mp, run_mp, sprint_mp, enemy_xy, tonnage,
                                blocked_ok=blocked_ok)
    return _build_moves_deque(unit, fwd_w, fwd_r, bwd_w, bwd_r,
                              fwd_s=fwd_s, bwd_s=bwd_s)


def _build_moves_deque(unit: Unit,
                       fwd_w: dict, fwd_r: dict,
                       bwd_w: dict, bwd_r: dict,
                       fwd_s: dict | None = None,
                       bwd_s: dict | None = None) -> list[dict]:
    """Build move list from deque forward+backward results.

    Matches Java's output structure: the empty path (standing still) is
    added once, then ``addWalkAndRunPaths`` is called separately for
    forward and backward results, each applying its own
    run-only-if-more-hexes dedup.  This means a destination can have up
    to 4 entries: fwd_walk, fwd_run, bwd_walk, bwd_run (plus sprint variants).
    """
    if fwd_s is None:
        fwd_s = {}
    if bwd_s is None:
        bwd_s = {}

    moves: list[dict] = []
    sx, sy, sf = unit.x, unit.y, unit.facing

    # Java: paths.add(new MovePath(game, entity)) — empty path, original facing
    moves.append({"dest_x": sx, "dest_y": sy, "facing": sf, "mp_used": 0,
                   "hexes_moved": 0, "success_probability": 1.0, "path": ()})

    # The rest through the compiled module when it is there: the same dicts
    # in the same order (it declines result dicts of any other shape than the
    # searches', and ``_emit_walk_run`` replaced at run time is honoured here).
    build = getattr(_pathfind, "build_moves", None)
    if (build is not None and _emit_walk_run is _EMIT_WALK_RUN
            and _c_int(sx) and _c_int(sy) and _c_int(sf)):
        out = build(moves[0], sx, sy, sf, fwd_w, fwd_r, fwd_s, bwd_w, bwd_r, bwd_s)
        if out is not None:
            return out

    # Collect all keys across both passes
    all_keys = set(fwd_w) | set(fwd_r) | set(bwd_w) | set(bwd_r) | set(fwd_s) | set(bwd_s)

    for key in sorted(all_keys):
        x, y, f = key

        # Java's addWalkAndRunPaths for forward pass
        fw = fwd_w.get(key)
        fr = fwd_r.get(key)
        fs = fwd_s.get(key)

        # Java's addWalkAndRunPaths for backward pass
        bw = bwd_w.get(key)
        br = bwd_r.get(key)
        bs = bwd_s.get(key)  # always empty (backward limited to walk_mp)

        # Skip start-hex entries at mp=0 (already added as empty path above)
        if fw and fw[0] == 0 and x == sx and y == sy and f == sf:
            fw = None
        if bw and bw[0] == 0 and x == sx and y == sy and f == sf:
            bw = None

        # Per-pass run/sprint dedup: run only if more hexes than walk,
        # sprint only if more hexes than best of walk/run in SAME pass
        if fw or fr or fs:
            _emit_walk_run(moves, key, fw, fr, sprint_data=fs, backward=False)
        if bw or br or bs:
            _emit_walk_run(moves, key, bw, br, sprint_data=bs, backward=True)

    return moves


def _calc_entering_building_elevation(
    board: Board,
    orig_x: int, orig_y: int,
    dest_x: int, dest_y: int,
    assumed_elevation: int,
    climb: bool = True,
    jumping: bool = False,
) -> int:
    """Compute the entering entity's elevation at a building hex.

    Ports the building branch of Java's ``Entity.calcElevation()``
    (Entity.java:2411-2457).  Java's ``Compute.stackingViolation()`` calls
    this with the entity's **start-of-turn position** as the source hex,
    not the previous step in the path.

    With climb mode ON (default for Mechs):
    - If already on a building roof at source and climbing/jumping, the entity
      goes to the destination roof (``bldg_elev``).
    - If the destination building is taller and exceeds ``maxElevChange`` (2
      for bipedal Mechs), the entity enters at ground level
      (``hex.getLevel()``) — *inside* the building, not on the roof.  This
      is what enables two Mechs to coexist in the same building hex.
    - With climb mode OFF (not yet modelled in the sim), a Mek always enters
      at ground level.  The function also handles this case for
      future-proofing.

    Returns the entity's elevation (relative to hex surface) at the
    destination.
    """
    dest_bldg = board._bldg_elev[dest_x][dest_y]
    if dest_bldg <= 0:
        return assumed_elevation  # No building → use assumed

    src_bldg = board._bldg_elev[orig_x][orig_y]
    retVal = assumed_elevation

    # Branch A (Entity.java:2421-2423):
    # Entity on source roof AND (climb or jumping) → goes to dest roof.
    # OR retVal already above dest building → cap at roof.
    if ((retVal == src_bldg and (climb or jumping))
            or retVal > dest_bldg):
        return dest_bldg

    # Branch B (Entity.java:2427-2437):
    # Destination is taller (absolute altitude) than source.
    dest_alt = board._elev[dest_x][dest_y] + dest_bldg
    src_alt = board._elev[orig_x][orig_y] + src_bldg
    if dest_alt > src_alt:
        if climb or jumping:
            # Tall building with climb mode → enter at ground level (inside)
            # maxElevationChange = 2 for bipedal Mechs
            if dest_alt > 2 and climb:
                return board._elev[dest_x][dest_y]  # Ground level
            else:
                return dest_bldg  # Roof level
        # Else: no climb, no jump → retVal stays as-is (ground level)

    # Branch C (Entity.java:2445-2456):
    # Entity at basement depth → goes to dest roof if climb/jump.
    # Not applicable (sim has no basements).

    return retVal


def _building_allows_stacking(
    board: Board,
    orig_x: int, orig_y: int,
    dest_x: int, dest_y: int,
    climb: bool = True,
    jumping: bool = False,
) -> bool:
    """Check if a move to an enemy-occupied building hex avoids stacking.

    Returns True when the entering mech would be at a different elevation
    than the enemy on the building roof, allowing both to coexist in the
    same hex.  This matches Java's ``Compute.stackingViolation()`` which
    compares stacking levels computed via ``Entity.calcElevation()``.

    The enemy is assumed to be on the roof (elevation = ``bldg_elev``),
    which is always the case with climb mode ON (Java default for Mechs).
    """
    dest_bldg = board._bldg_elev[dest_x][dest_y]
    if dest_bldg <= 0:
        return False  # No building → normal stacking rules

    # The entering mech's assumed elevation at the destination is the
    # building roof height (the MoveStep compilation places climb-mode
    # mechs on the roof).
    assumed_elev = dest_bldg

    entering_elev = _calc_entering_building_elevation(
        board, orig_x, orig_y, dest_x, dest_y,
        assumed_elev, climb=climb, jumping=jumping,
    )
    enemy_elev = dest_bldg  # Enemy on roof (climb mode ON)

    return entering_elev != enemy_elev


def stacking_occupant(unit: Unit, board: Board) -> tuple[int, bool] | None:
    """``(elevation, prone)`` of *unit* for the level-aware stacking check
    (``stacking_ok``) when it stands in a building hex -- on the roof or
    inside it (ground floor, upper floor, basement: buildings step B2) --,
    else None: off a building the hex is simply blocked
    (``_building_allows_stacking``)."""
    from megamek_gym.sim.elevation import unit_elevation
    if board._bldg_cf[unit.x][unit.y] <= 0:
        return None
    return unit_elevation(unit, board), bool(unit.prone)


def stacking_step_ok(board: Board, mover: Unit, dest_x: int, dest_y: int,
                     occupant: tuple[int, bool]) -> bool:
    """Whether a ground step of *mover* may enter hex (dest_x, dest_y) held by
    a unit at *occupant* = ``(elevation, prone)`` (``stacking_occupant``):
    ``MoveStep.isMovementPossible`` refuses a step into a hex with an enemy
    mek whose levels overlap the step's (``Compute.isEnemyIn``, MoveStep.java:
    3478-3485, Compute.java:723-745): the step's elevation to it + the mover's
    height (``getHeight`` of the unit itself: prone 0, standing 1), against
    the occupant's elevation to it + its height (no building exception). The
    step's elevation is the roof: every ground step the sim's searches take
    into a building hex climbs onto its roof (a climb of at most 2 levels,
    ``calcElevation`` branch A / B; a street step into a taller building is
    illegal, MoveStep.java:2544-2565). Passing over the hex: the end is
    ``stacking_ok``."""
    h = board._bldg_elev[dest_x][dest_y]
    if h <= 0:
        return False
    o_low, o_prone = occupant
    return not (h <= o_low + (0 if o_prone else 1) and h + (0 if mover.prone else 1) >= o_low)


def stacking_ok(board: Board, mover: Unit, dest_x: int, dest_y: int,
                occupant: tuple[int, bool], jumping: bool = False) -> bool:
    """Whether *mover* (standing where it is, at its own elevation) may enter
    and end in hex (dest_x, dest_y) held by a unit at *occupant* =
    ``(elevation, prone)`` (``stacking_occupant``): Java's two level-aware
    checks for a mek of the sim.

    - The step into the hex (not a jump): ``stacking_step_ok``
      (``Compute.isEnemyIn``).
    - Ending there: ``Compute.stackingViolation`` (MoveStep.java:801,
      Compute.java:552-680): the entering levels ``calcElevation(start hex,
      dest, step elevation)`` to it + the mover's height, or + 0 when the
      mover, at its *current* elevation, is inside the building of *dest*
      (``isInBuilding(game, entering, coords)`` reads
      ``entering.getElevation()``); the occupant's elevation to it + its
      height, or + 0 inside its building. Overlap: a violation.

    The entering elevation is the one the roof rule computes
    (``_calc_entering_building_elevation`` from the mover's hex with the roof
    as the step's elevation, as ``_building_allows_stacking``). The mover's
    height is its current one (``Entity.height()`` of the unit itself, prone
    at the start of a get-up: 0), as Java's path compile reads it. With an
    enemy inside a building of height <= 2, a mover from the street climbs
    onto the roof above it (no overlap); onto a taller building Java's
    ``calcElevation`` from the start hex gives the hex's level (branch B) --
    the enemy's floor, a violation (a jump there; a walk passing over the
    roof may go on, not end)."""
    from megamek_gym.sim.elevation import in_building_at, unit_elevation
    dest_bldg = board._bldg_elev[dest_x][dest_y]
    if dest_bldg <= 0:
        return False
    if not jumping and not stacking_step_ok(board, mover, dest_x, dest_y, occupant):
        return False
    low = _calc_entering_building_elevation(
        board, mover.x, mover.y, dest_x, dest_y, dest_bldg, climb=True, jumping=jumping)
    m_h = 0 if mover.prone else 1
    o_low, o_prone = occupant
    high = low + (0 if in_building_at(board, unit_elevation(mover, board), dest_x, dest_y)
                  else m_h)
    o_high = o_low + (0 if in_building_at(board, o_low, dest_x, dest_y)
                      else (0 if o_prone else 1))
    return not (low <= o_high and high >= o_low)


def stacking_allowed(board: Board, mover: Unit, dest_x: int, dest_y: int,
                     occupant: tuple[int, bool] | None, jumping: bool = False) -> bool:
    """A move of *mover* ending on an occupied hex is legal: ``stacking_ok``
    against an occupant inside a building, else the roof rule
    (``_building_allows_stacking``)."""
    if occupant is not None:
        return stacking_ok(board, mover, dest_x, dest_y, occupant, jumping=jumping)
    return _building_allows_stacking(board, mover.x, mover.y, dest_x, dest_y,
                                     jumping=jumping)


def _search_blocked_ok(unit: Unit, board: Board, enemy_xy, occupant) -> bool | None:
    """``_facing_bfs_deque``'s *blocked_ok* for a ground search of *unit*
    with the unit at *occupant* on *enemy_xy*: None (the roof rule) unless
    the occupant is inside a building, then whether a step may enter the hex
    (``stacking_step_ok``; ending there is decided by the output filters,
    ``stacking_allowed``)."""
    if occupant is None or enemy_xy is None:
        return None
    # passing over the hex: the step check; the end is the output filter's
    return stacking_step_ok(board, unit, enemy_xy[0], enemy_xy[1], occupant)


def jump_mp_with_terrain(unit: Unit, board: Board) -> int:
    """The jump MP a mek may move with where it stands: Java
    ``Entity.getJumpMPWithTerrain()`` = ``getJumpMP(DEDUCT_SUBMERGED_JJ)``
    (Entity.java:3621-3623; Mek.java:1100-1106). Below the hex surface
    (elevation < 0: standing in water, not on a bridge deck) in water deeper
    than 1 it is 0; in depth 1 only the working torso jets count
    (``Mek.torsoJumpJets``, Mek.java:1317-1326).

    ``MoveStep`` reads it for a jump: a step is a jump only while
    ``getMpUsed() <= getAvailableJumpMP`` (MoveStep.java:1923-1933,
    :3739-3741), and the altitude cap is elevation + hex level + it
    (:3524-3532). Every other jump-MP read keeps ``Unit.jump_mp``: the
    observation's ``mp_jump`` (``ObservationBuilder`` writes ``getJumpMP()``,
    STANDARD), Princess's path enumerator's search depth and physical-attack
    estimates (``getAnyTypeMaxJumpMP``), BV and the heat-map weight.
    """
    jump = unit.jump_mp
    if jump <= 0:
        return 0
    depth = board._depth[unit.x][unit.y]
    if depth <= 0 or board.on_bridge_deck(unit.x, unit.y):
        return jump
    if depth > 1:
        return 0
    from megamek_gym.sim.unit import Location
    torso = (Location.CT, Location.LT, Location.RT)
    # a jet hit this phase still counts (``!isDestroyed()``; Unit.operable_jets)
    return sum(unit.operable_jets(loc) for loc in torso)


def _enumerate_jump_moves(unit: Unit, board: Board,
                          enemy_xy: tuple[int, int] | None = None,
                          stand_cost: int = 0,
                          occupant: tuple[int, bool] | None = None,
                          start_alt: int | None = None,
                          collapse_margin: bool = True,
                          ) -> list[dict]:
    """Enumerate jump moves for a unit with jump jets.

    *start_alt* (a unit inside a building, ``inside.jump_moves``): the
    altitude the jump MP count from instead of the start hex's roof.

    *collapse_margin* (default on: the RL list): no landing on a building or
    bridge whose CF is below the unit's weight + 10 (``RLBotClient``'s
    ``willBuildingCollapse``, RLBotClient.java:1776). Princess's enumerator
    (``princess_paths``, off) has no such filter: its jumps are
    ``ShortestPathFinder``'s (PathEnumerator.java:369) kept by ``isMoveLegal``
    and stacking (:417), and the collapse rule is ``validatePaths``'
    (PathRanker.java:384, ``princess_paths.will_building_collapse``; T-641).

    Jump movement ignores terrain costs — each hex costs 1 MP regardless of
    terrain.  The unit can land on any hex within jump_mp hex distance, choosing
    any facing.  However, the unit cannot jump over terrain taller than its
    maximum jump altitude (start_elev + jump_mp) — intermediate hexes along
    the path are checked for buildings/elevation that exceed this limit.

    Returns move dicts with ``"is_jump": True`` flag.  These are appended to
    walk/run moves in ``enumerate_moves()`` — no dedup against walk/run since
    jump has different movement type (different heat, different to-hit modifier).

    Matches Java's jump move enumeration: any hex within getJumpMPWithTerrain()
    range (``jump_mp_with_terrain``: none from water deeper than 1), any
    facing, 1 MP per hex distance.

    PSR on landing: damage-induced PSR (Java's ``checkLandingWithDamage``) and
    water landing PSR (Java's ``checkWaterMove``).  Both are included in
    ``success_probability`` for PSR fall tolerance filtering, matching Java's
    ``SharedUtility.doPSRCheck()`` which includes both checks.
    """
    jump_mp = jump_mp_with_terrain(unit, board)
    # hexes the jump may cover: the get-up step's MP are part of the path's
    # (MoveStep.java:1924-1925: getMpUsed() <= getAvailableJumpMP)
    reach = jump_mp - stand_cost
    if reach <= 0:
        return []

    sx, sy = unit.x, unit.y
    moves: list[dict] = []

    # Base piloting target including all entity bonuses (gyro / hip / leg
    # actuator damage, +5 per destroyed leg; Java getBasePilotingRoll).
    # Used for both damage-induced and water PSR target computation.
    base_piloting_target = unit.base_piloting_target()

    has_damage = landing_roll_needed(unit)

    # Unit tonnage with 10-ton safety margin, matching Java's
    # willBuildingCollapse() in RLBotClient.java:1371
    # (0: no landing is dropped, *collapse_margin* off)
    effective_tonnage = unit.template.tonnage + 10 if collapse_margin else 0

    # Max jump altitude: start elevation + jump MP
    # Matches Java's MoveStep.isMovementPossible() destination altitude check
    # Climb mode: if starting on a building roof, use building-group roof
    # elevation (Java's Building.getHeight() returns group-wide max, not
    # per-hex bldg_elev).
    # In water (off a bridge deck) the mek stands on the bottom: Java's
    # entity elevation is -depth (MoveStep.java:3527: entity.getElevation() +
    # hex level + jump MP).
    start_elev = board._elev[sx][sy] + board._bldg_roof[sx][sy]
    if board._depth[sx][sy] > 0 and not board.on_bridge_deck(sx, sy):
        start_elev -= board._depth[sx][sy]
    if start_alt is not None:
        start_elev = start_alt
    max_alt = start_elev + jump_mp

    # Intermediate hex altitude check: Java compiles each jump step and the
    # altitude check (MoveStep.java:3492) cascades to MOVE_ILLEGAL if any
    # intermediate hex exceeds max_alt.  Java's LongestPathFinder explores ALL
    # geodesic paths, so a landing hex at distance D > 1 is reachable when a
    # chain of neighbours s = h0, h1, ..., h(D-1), t has dist(s, hi) = i and
    # every intermediate hex at altitude <= max_alt.  ``layers[i]`` holds the
    # hexes at distance i that such a chain reaches (from the start, whatever
    # the landing hex): t is reachable iff one of its neighbours is in
    # layers[D-1]. (Every hex of a chain that ends next to t is on a geodesic to
    # t -- dist(hi, t) = D - i by the triangle inequality -- so this is the
    # layer-by-layer search toward each landing hex, run once for all of them.)
    # (the compiled loop does not know an occupant inside a building -- it asks
    # the roof rule, ``_building_allows_stacking`` --: those jumps run the
    # Python loop; *start_alt* reaches it through ``max_alt``)
    if (getattr(_pathfind, "enumerate_jump_moves", None) is not None
            and occupant is None):
        out = _compiled_jump_moves(board, sx, sy, reach, stand_cost, max_alt,
                                   effective_tonnage, enemy_xy, base_piloting_target,
                                   has_damage)
        if out is not None:
            return out
    nb = board.neighbor_table
    elev, bldg_elev = board._elev, board._bldg_elev
    layers = [{(sx, sy)}]
    for d in range(1, reach):
        nxt = set()
        for cx, cy in layers[-1]:
            for direction in range(6):
                nx, ny = nb[cx][cy][direction]
                if nx < 0:
                    continue
                if board.hex_distance(sx, sy, nx, ny) != d:
                    continue
                if elev[nx][ny] + bldg_elev[nx][ny] > max_alt:
                    continue
                nxt.add((nx, ny))
        layers.append(nxt)

    # Enumerate all hexes within jump_mp range
    for x in range(board.width):
        for y in range(board.height):
            dist = board.hex_distance(sx, sy, x, y)
            if dist == 0 or dist > reach:
                continue
            # Cannot land on enemy hex — unless building elevation allows
            # stacking (Java Compute.stackingViolation uses calcElevation
            # from jump ORIGIN, not previous step; entering a tall building
            # from ground level ends at elev 0 while enemy on roof at
            # bldg_elev — different elevations, no violation).
            if enemy_xy is not None and (x, y) == enemy_xy:
                # (an occupant inside a building: stacking_ok, *occupant*)
                if not (stacking_ok(board, unit, x, y, occupant, jumping=True)
                        if occupant is not None
                        else _building_allows_stacking(board, sx, sy, x, y,
                                                       jumping=True)):
                    continue

            # Building/bridge collapse: tonnage + 10t margin > CF
            # (RLBotClient.willBuildingCollapse, Java:1365-1380 — bridges
            # are Building objects in Java, so getBuildingAt() covers both)
            if (board._bldg_cf[x][y] > 0
                    and effective_tonnage > board._bldg_cf[x][y]):
                continue
            if (board._bridge_cf[x][y] > 0
                    and effective_tonnage > board._bridge_cf[x][y]):
                continue

            # Jump altitude check: destination altitude (ground + building
            # height) must not exceed start elevation + jump MP
            dest_alt = elev[x][y] + bldg_elev[x][y]
            if dest_alt > max_alt:
                continue

            if dist > 1:
                prev = layers[dist - 1]
                row = nb[x][y]
                if not any(row[direction] in prev for direction in range(6)):
                    continue

            # Damage-induced landing PSR with terrain modifier
            if has_damage:
                t_mod = terrain_psr_modifier(board, x, y)
                damage_prob = _PSR_PROBS.get(base_piloting_target + t_mod, 0.0)
            else:
                damage_prob = 1.0

            # Water landing PSR (Java MovePathHandler.java:1653-1665, the
            # odds SharedUtility.java:637-641) — skipped when landing on a
            # bridge deck (climb mode ON); the jump's flat modifier
            dest_depth = board._depth[x][y]
            if dest_depth > 0 and not board.on_bridge_deck(x, y):
                water_target = base_piloting_target + jump_water_psr_modifier(dest_depth)
                water_prob = _PSR_PROBS.get(water_target, 0.0)
            else:
                water_prob = 1.0

            success_probability = damage_prob * water_prob

            for facing in range(6):
                moves.append({
                    "dest_x": x,
                    "dest_y": y,
                    "facing": facing,
                    "mp_used": dist + stand_cost,
                    "hexes_moved": dist,
                    "success_probability": success_probability,
                    "path": ((sx, sy), (x, y)),
                    "is_jump": True,
                })

    return moves


_BOARD_HEX_DISTANCE = Board.hex_distance
_TERRAIN_PSR_MODIFIER = terrain_psr_modifier


def _compiled_jump_moves(board, sx, sy, reach, stand_cost, max_alt, effective_tonnage,
                         enemy_xy, base_piloting_target, has_damage):
    """The landing-hex loop of ``_enumerate_jump_moves`` through the compiled
    module; None when it declines, and the Python loop runs instead.

    As ``_compiled_search``: called only with what the compiled form
    reproduces exactly -- exact ints, a board of at most 2**20 hexes, the start
    hex on the board, an enemy hex that is None or a tuple of two ints, float
    probabilities, and nothing it
    mirrors replaced at run time (``_mirrors_replaced``;
    ``terrain_psr_modifier``, which it takes as 0 for every hex;
    ``Board.hex_distance``, which it reads from the board's distance table as
    the method does). The module declines a board table it does not reproduce.
    """
    if (_mirrors_replaced(board) or terrain_psr_modifier is not _TERRAIN_PSR_MODIFIER
            or Board.hex_distance is not _BOARD_HEX_DISTANCE
            or type(board).hex_distance is not _BOARD_HEX_DISTANCE
            or "hex_distance" in getattr(board, "__dict__", ())):
        return None
    width, height = board.width, board.height
    wh = getattr(board, "_wh", None)
    if not (type(width) is int and type(height) is int and width > 0 and height > 0
            and width * height <= 1 << 20
            and type(wh) is int and 0 <= wh <= _C_INT_LIMIT
            and type(sx) is int and 0 <= sx < width
            and type(sy) is int and 0 <= sy < height
            and type(reach) is int and 0 < reach <= _C_INT_LIMIT
            and _c_int(stand_cost) and _c_int(max_alt) and _c_int(effective_tonnage)
            and type(base_piloting_target) is int):
        return None
    ex = ey = -1
    enemy_ok = False
    if enemy_xy is not None:
        if not (type(enemy_xy) is tuple and len(enemy_xy) == 2
                and type(enemy_xy[0]) is int and type(enemy_xy[1]) is int):
            return None
        ex, ey = enemy_xy
        if 0 <= ex < width and 0 <= ey < height:
            # the Python loop asks this (with the same arguments) when it comes
            # to the enemy's hex within reach; asked here for every on-board
            # enemy hex, so anything it raises is left to the Python loop
            try:
                enemy_ok = _building_allows_stacking(board, sx, sy, ex, ey, jumping=True)
            except Exception:
                return None
        else:
            ex = ey = -1      # never equal to an on-board hex
    # terrain_psr_modifier is 0 for every hex; jump_water_psr_modifier is the
    # same for every depth >= 3 (the C side caps there)
    probs = [_PSR_PROBS.get(base_piloting_target, 0.0) if has_damage else 1.0]
    probs += [_PSR_PROBS.get(base_piloting_target + jump_water_psr_modifier(d), 0.0)
              for d in (1, 2, 3)]
    for p in probs:
        if type(p) is not float:
            return None
    return _pathfind.enumerate_jump_moves(
        board.neighbor_table, board._elev, board._bldg_elev, board._bldg_cf,
        board._bridge_cf, board._depth, board._dist_table, width, height, wh,
        sx, sy, reach, stand_cost, max_alt, effective_tonnage, ex, ey, bool(enemy_ok),
        *probs)


def landing_roll_needed(unit: Unit) -> bool:
    """Java ``Entity.checkLandingWithDamage``: a jump ends on a piloting roll
    when a gyro or leg actuator slot is bad (``Unit.lands_with_damage``:
    destroyed, breached or missing -- a hit of this phase not yet). A leg
    lost in an earlier phase counts (every slot destroyed; Java trace
    2026-11-25: a Jenner on one leg, jump 5, is offered no jump: each lands
    at 10, under the 0.3 fall tolerance), a leg blown off at once."""
    return unit.lands_with_damage()


def _enumerate_prone_moves(unit: Unit, board: Board,
                           enemy_xy: tuple[int, int] | None = None,
                           sprint_mp: int | None = None,
                           occupant: tuple[int, bool] | None = None,
                           ) -> list[dict]:
    """Enumerate moves for a prone mech. *sprint_mp* (TacOps sprinting): the
    sprint tier as for a standing unit (``_sprint_outputs``), the get-up's MP
    counted in the path's. *occupant*: as ``_enumerate_standing_moves``."""
    moves: list[dict] = []

    # Stay prone (stand still) — original facing only, matching Java's empty MovePath
    moves.append({"dest_x": unit.x, "dest_y": unit.y, "facing": unit.facing, "mp_used": 0,
                   "hexes_moved": 0, "success_probability": 1.0, "path": ()})

    # GET_UP costs 2 MP (or 1 if run_mp == 1), matching Java's GetUpStep.java
    stand_cost = 1 if unit.run_mp == 1 else 2

    # Java uses runMP as maxMP for pathfinding (RLBotClient.java:1143).
    # Standing is possible if run_mp >= stand_cost, even when walk_mp < stand_cost.
    if unit.run_mp < stand_cost:
        return moves

    remaining_walk = max(0, unit.walk_mp - stand_cost)

    remaining_run = unit.run_mp - stand_cost
    eff_run_mp = max(remaining_walk, remaining_run)

    if eff_run_mp <= 0:
        # No movement possible after standing — just facing changes
        for f in range(6):
            moves.append({
                "dest_x": unit.x, "dest_y": unit.y, "facing": f,
                "mp_used": stand_cost,
                "hexes_moved": 0, "success_probability": 1.0, "path": (),
            })
        if sprint_mp is None or sprint_mp <= unit.run_mp:
            return moves
        # ... but a sprint may go on past run MP (a mek on one leg: walk 1,
        # run 1, sprint 2 = GET_UP + one hex, as Java's list offers it)
        # (the turns in place above stay the forward pass's moves: a sprint to
        # the start hex never moves more hexes)
        sprints = _prone_sprint_outputs(unit, board, enemy_xy, sprint_mp, stand_cost,
                                        remaining_walk,
                                        blocked_ok=_search_blocked_ok(unit, board, enemy_xy,
                                                                      occupant))
        return _build_prone_moves_deque(
            unit, stand_cost, {}, {}, {}, {}, moves,
            fwd_s={key: data for key, data in sprints.items() if data[1] > 0})

    # Prone pathfinding matching Java's hasJustStood behavior:
    # After GET_UP, turns are free until the first FORWARD step.
    # Java starts from ONE facing (the entity's current facing) and lets the
    # free-turn chain explore other facings organically, with proper turn
    # constraints (no opposite turn, max 3 consecutive).
    tonnage = unit.template.tonnage + 10  # +10 safety margin matching Java willBuildingCollapse()
    blocked_ok = _search_blocked_ok(unit, board, enemy_xy, occupant)
    fwd_w, fwd_r = _search_outputs(
        board, unit.x, unit.y, unit.facing,
        remaining_walk, eff_run_mp, unit.base_piloting_target(),
        free_turns=False, backward=False, blocked_ok=blocked_ok,
        blocked_hex=enemy_xy, has_just_stood=True,
        unit_tonnage=tonnage, prone_stand_cost=stand_cost,
        run_floor=_RL_FALL_TOLERANCE,
        # no water-entry roll in a prone start's success probability
        search_piloting=_NO_WATER_ROLL,
    )
    bwd_w, bwd_r = _facing_bfs_deque(
        board, unit.x, unit.y, unit.facing,
        remaining_walk, eff_run_mp, _NO_WATER_ROLL,
        free_turns=False, backward=True, blocked_ok=blocked_ok,
        blocked_hex=enemy_xy, has_just_stood=True,
        unit_tonnage=tonnage,
    )
    fwd_s: dict = {}
    if sprint_mp is not None and sprint_mp > unit.run_mp:
        fwd_s = _prone_sprint_outputs(unit, board, enemy_xy, sprint_mp, stand_cost,
                                      remaining_walk, blocked_ok=blocked_ok)
    return _build_prone_moves_deque(
        unit, stand_cost, fwd_w, fwd_r, bwd_w, bwd_r, moves, fwd_s=fwd_s)


def _prone_sprint_outputs(unit: Unit, board: Board, enemy_xy, sprint_mp: int,
                          stand_cost: int, remaining_walk: int,
                          blocked_ok: bool | None = None) -> dict:
    """The sprint tier of a prone start: the search after GET_UP to sprint MP,
    its skid checks at +2 (``sprint_piloting``), still no water-entry roll in a
    prone start's probability; per end state the best path whose MP with the
    get-up's are past run MP."""
    _w, best = _search_outputs(
        board, unit.x, unit.y, unit.facing,
        remaining_walk, sprint_mp - stand_cost,
        sprint_piloting(unit.base_piloting_target()),
        free_turns=False, backward=False, blocked_ok=blocked_ok,
        blocked_hex=enemy_xy, has_just_stood=True,
        unit_tonnage=unit.template.tonnage + 10, prone_stand_cost=stand_cost,
        run_floor=_RL_FALL_TOLERANCE,
        search_piloting=_NO_WATER_ROLL,
    )
    return {key: data for key, data in best.items() if data[0] + stand_cost > unit.run_mp}


def _build_prone_moves_deque(unit: Unit, stand_cost: int,
                             fwd_w: dict, fwd_r: dict,
                             bwd_w: dict, bwd_r: dict,
                             moves: list[dict],
                             fwd_s: dict | None = None) -> list[dict]:
    """Build prone move list from deque results, keeping fwd/bwd separate.
    *fwd_s*: the forward pass's sprint tier (``_emit_walk_run``'s rule: a
    sprint only if it moves more hexes than the walk and the run)."""
    sx, sy = unit.x, unit.y
    fwd_s = fwd_s or {}

    all_keys = set(fwd_w) | set(fwd_r) | set(bwd_w) | set(bwd_r) | set(fwd_s)

    for key in sorted(all_keys):
        x, y, f = key

        for (w, r), bfs_pass in [
            ((fwd_w.get(key), fwd_r.get(key)), "forward"),
            ((bwd_w.get(key), bwd_r.get(key)), "backward"),
        ]:
            sp = fwd_s.get(key) if bfs_pass == "forward" else None
            if sp is not None and sp[1] <= max(w[1] if w else -1, r[1] if r else -1):
                sp = None
            # Per-pass run dedup
            if w and r and r[1] <= w[1]:
                r = None
            if w:
                total_mp = w[0] + stand_cost
                if not (x == sx and y == sy and total_mp == 0):
                    moves.append({
                        "dest_x": x, "dest_y": y, "facing": f,
                        "mp_used": total_mp,
                        "hexes_moved": w[1], "success_probability": w[2],
                        "path": w[3], "backward_mask": w[4], "bfs_pass": bfs_pass,
                    })
            if r:
                total_mp = r[0] + stand_cost
                moves.append({
                    "dest_x": x, "dest_y": y, "facing": f,
                    "mp_used": total_mp,
                    "hexes_moved": r[1], "success_probability": r[2],
                    "path": r[3], "backward_mask": r[4], "bfs_pass": bfs_pass,
                })
            if sp:
                moves.append({
                    "dest_x": x, "dest_y": y, "facing": f,
                    "mp_used": sp[0] + stand_cost,
                    "hexes_moved": sp[1], "success_probability": sp[2],
                    "path": sp[3], "backward_mask": sp[4], "is_sprint": True,
                    "bfs_pass": bfs_pass,
                })

    return moves


def _stand_still_moves(unit: Unit) -> list[dict]:
    return [
        {"dest_x": unit.x, "dest_y": unit.y, "facing": unit.facing, "mp_used": 0,
         "hexes_moved": 0, "success_probability": 1.0, "path": (), "index": 0}
    ]


def reachable_closure(template, board: Board,
                      start: tuple[int, int]) -> set[tuple[int, int]]:
    """Every hex a pristine *template* unit can end a move on, over any number
    of turns, starting from *start* on an otherwise empty *board*.

    The closure of ``enumerate_moves`` destinations, so it honours everything
    the move filter does (unenterable / collapsing buildings, elevation limits,
    jump).  Used to keep deployment out of sealed pockets
    (``MegaMekSimEnv`` deployment zones).

    The list is the RL list (on a board with buildings Java's step search from
    the unit's own elevation), so the closure runs over (hex, elevation)
    states: a move that ends inside a building at a floor is continued from
    that floor (``elevation.move_end_elevation``), the start from where a unit
    is put in its hex (``hex_elevation``).  Off a board with buildings every
    elevation is the hex's and the states are the hexes.
    """
    from megamek_gym.sim.elevation import hex_elevation, move_end_elevation
    from megamek_gym.sim.unit import Unit as _Unit
    probe = _Unit(template, 0, 0)
    probe.facing = 0
    first = (start[0], start[1], hex_elevation(board, *start))
    seen = {start}
    states = {first}
    frontier = [first]
    while frontier:
        nxt = []
        for hx, hy, he in frontier:
            probe.place(hx, hy, he)
            for m in enumerate_moves(probe, board):
                st = (m["dest_x"], m["dest_y"], move_end_elevation(probe, board, m))
                if st not in states:
                    states.add(st)
                    seen.add(st[:2])
                    nxt.append(st)
        frontier = nxt
    return seen


def connected_deploy_hexes(templates, board: Board,
                           zone_a: list[tuple[int, int]],
                           zone_b: list[tuple[int, int]],
                           ) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Drop deployment hexes from which a unit could never reach the fight.

    A hex stays in its zone only if, for every unit template in the game, the
    unit's ``reachable_closure`` from it contains at least half of the other
    zone's hexes.  On an open board this keeps everything (and the zone lists
    keep their order, so seeded deployments are unchanged); on City (Downtown)
    it removes the three south-edge hexes walled in by buildings too weak to
    enter, where a 20 / 45 / 50-ton unit would sit for the whole game.

    Closures are shared: a hex inside a closure already computed from another
    start is assumed to have that same closure (exact when movement between
    hexes is symmetric; the sealed-pocket case this exists for always is).
    Falls back to the unfiltered zone if the filter would empty it.
    """
    keep_a, keep_b = set(zone_a), set(zone_b)
    for template in templates:
        closure_of: dict[tuple[int, int], set[tuple[int, int]]] = {}
        for h in list(zone_a) + list(zone_b):
            if h in closure_of:
                continue
            c = reachable_closure(template, board, h)
            for member in c:
                closure_of.setdefault(member, c)
            closure_of[h] = c
        keep_a &= {h for h in zone_a
                   if 2 * len(closure_of[h].intersection(zone_b)) >= len(zone_b)}
        keep_b &= {h for h in zone_b
                   if 2 * len(closure_of[h].intersection(zone_a)) >= len(zone_a)}
    out_a = [h for h in zone_a if h in keep_a] or list(zone_a)
    out_b = [h for h in zone_b if h in keep_b] or list(zone_b)
    return out_a, out_b

