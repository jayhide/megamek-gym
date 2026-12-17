"""Moves of a mek that starts below the roof of a building (buildings step B3).

Java plans every ground path with the same search wherever the unit stands
(``RLBotClient.enumerateLegalMoves`` / ``computePaths``, RLBotClient.java:
1625-1820: ``LongestPathFinder`` forward and backward from the empty path, or
from GET_UP for a prone unit; Princess's ``PathEnumerator`` the same): what
changes inside a building is what each step compiles to, because the step's
elevation is no longer where its hex puts a unit. ``MoveStep.compileMove``
(MoveStep.java:605-650, megamek 2514e5fd00) computes it with
``Entity.calcElevation(previous hex, hex, previous step's elevation, climb
mode)`` (Entity.java:2317-2480, ``elevation.calc_elevation``), whose branch C
reads the *entity's own* elevation -- the one it started the move with. From
there a step's

- MP (``calcMovementCostFor``, MoveStep.java:2770-3043): 1 + the hex's terrain
  + the change of absolute height between the two steps (level + elevation)
  + the building's type value (light 1 ... hardened 4) when the step ends
  below the hex's ``BLDG_ELEV`` (:3019-3043);
- legality while searching (``MovePathLegalityFilter`` -> ``isMovementPossible``,
  MoveStep.java:3083-3560): the destination altitude is the hex's *floor* for a
  building hex when the entity's own elevation is 0 in climb mode (:3170-3179),
  else the step's elevation + level; up or down more than 2 is impossible
  (:3333-3346), a backward step must keep the altitude (:3224-3236), and a mek
  may not step into a hex with an enemy mek whose levels overlap the step's
  (``Compute.isEnemyIn``, :3478-3485, Compute.java:723-745);
- legality of the path (``compileIllegal``, kept in the queue and dropped at
  the end): climbing onto a building from outside or from a lower one more than
  2 levels of real height (:2544-2566);
- piloting rolls in the path's success probability (``SharedUtility.doPSRCheck``,
  SharedUtility.java:194-600): "entering" a building when the step ends below
  its ``BLDG_ELEV`` (``Entity.checkMovementInBuilding`` bit 2, Entity.java:
  8686-8770; ``rollMovementInBuilding`` :8773-8858: the base roll + 0 light /
  1 medium / 2 heavy / 5 hardened + the hexes moved so far, 3-4: +1 ... 25+:
  +6), "moving backwards over an elevation change" when a backward step changes
  the absolute height (:533-548, the base roll), and the water-entry roll as in
  the default search.

The default search (``movement._facing_bfs_deque``, and ``_pathfind.c`` which
mirrors it) plans from the roof of the start hex and stores no elevation, so it
is not used from inside; this module is a separate Python search with the
step's elevation in every queue entry (Java's node is the end hex and facing --
two paths with different elevations compete for one node, as there), in Java's
own queue order (``java.util.PriorityQueue`` on (MP, -hexes), as
``_facing_bfs_deque`` with ``java_search``). Nothing here runs unless a unit is
inside a building (``elevation.in_building``).

``search`` and ``best_paths`` / ``sprint_paths`` have compiled twins in
``_pathfind.c`` (``step_search``, ``choose_paths``; T-772), used when the
compiled pathfinder is loaded (``movement._pathfind``, the same fingerprint,
this file included) and nothing they mirror was replaced; the board side of a
step (``_hex_step`` -> ``step``) stays Python, read by both. The Python bodies
below are the reference and the fallback: a change goes into both
(``tests/test_step_search_compiled.py``, ``tests/test_step_search_exhaustive.py``).
"""
from __future__ import annotations

import functools
import itertools
from heapq import heappush as push

from megamek_gym.sim.board import Board
from megamek_gym.sim.elevation import _LEVEL_NONE, calc_elevation

#: Mek.getMaxElevationChange()
_MAX_CHANGE = 2

# Rules of this module that the seeded-error controls of
# tests/test_buildings_inside.py switch off one at a time (each must make a
# comparison with Java fail); always True in play.
_floor_rule = True                  # a building hex's floor as the destination altitude
_turn_floor_check = True            # the floor rule for a turn
_jump_start_turn_check = True       # performIllegalCheck's building test on a turn
_jump_same_building_check = True    # MoveStep.java:3634-3651
_illegal_jump_ground_limit = True   # an illegal jump step under the ground steps' limit

#: rollMovementInBuilding's modifier by building type (light, medium, heavy,
#: hardened; Entity.java:8800-8839, no hangars / fortresses on the sim's boards)
TYPE_ROLL_MOD = {1: 0, 2: 1, 3: 2, 4: 5}


def distance_roll_mod(distance: int) -> int:
    """``rollMovementInBuilding``'s modifier for the hexes moved so far
    (Entity.java:8844-8856)."""
    if distance >= 25:
        return 6
    if distance >= 18:
        return 5
    if distance >= 10:
        return 4
    if distance >= 7:
        return 3
    if distance >= 5:
        return 2
    if distance >= 3:
        return 1
    return 0


def building_roll_target(board: Board, piloting: int, x: int, y: int, distance: int) -> int:
    """The target number of the roll for moving into the building at (x, y)
    after *distance* hexes (``rollMovementInBuilding``)."""
    return piloting + TYPE_ROLL_MOD.get(board._bldg_type[x][y], 0) + distance_roll_mod(distance)


def _bldg_elev(board: Board, x: int, y: int) -> int:
    """``Hex.terrainLevel(BLDG_ELEV)``: the hex's height, LEVEL_NONE without a
    building."""
    return board._bldg_elev[x][y] if board._bldg_cf[x][y] > 0 else _LEVEL_NONE


def step(board: Board, cx: int, cy: int, elev: int, nx: int, ny: int, own: int,
         backward: bool, mover_height: int, occupants) -> tuple | None:
    """One hex step from (cx, cy) at *elev* into (nx, ny) for a mek whose own
    elevation is *own* (climb mode on): ``(elevation, MP, enters water, illegal,
    building roll, backward roll)``, or None when ``isMovementPossible`` refuses
    it (the search does not expand it). *occupants*: ``(elevation, height)`` of
    the enemy meks in (nx, ny)."""
    ne = calc_elevation(board, (cx, cy), (nx, ny), elev, True, own)
    c_level, n_level = board._elev[cx][cy], board._elev[nx][ny]
    src_alt = c_level + elev
    n_bldg = board._bldg_cf[nx][ny] > 0 and board._bridge_cf[nx][ny] <= 0
    if n_bldg and own == 0 and _floor_rule:
        dest_alt = n_level - board._depth[nx][ny]           # Hex.floor()
    else:
        dest_alt = n_level + ne
    if backward and dest_alt != src_alt:
        return None
    if src_alt - dest_alt > _MAX_CHANGE or dest_alt - src_alt > _MAX_CHANGE:
        return None
    for o_low, o_h in occupants:
        if ne <= o_low + o_h and ne + mover_height >= o_low:
            return None                                     # Compute.isEnemyIn
    n_abs, c_abs = n_level + ne, c_level + elev
    illegal = False
    if n_bldg:
        c_h = _bldg_elev(board, cx, cy)
        if board._bldg_cf[cx][cy] <= 0 or c_h < board._bldg_elev[nx][ny]:
            # climbing onto the building from outside or from a lower one
            illegal = n_abs - c_abs > _MAX_CHANGE
    cost = step_cost(board, cx, cy, elev, nx, ny, ne)
    inside = n_bldg and ne < board._bldg_elev[nx][ny]
    wet = board._depth[nx][ny] > 0 and not board.on_bridge_deck(nx, ny)
    return ne, cost, wet, illegal, inside, backward and n_abs != c_abs


def step_cost(board: Board, cx: int, cy: int, elev: int, nx: int, ny: int, ne: int) -> int:
    """MP of a hex step from (cx, cy) at *elev* into (nx, ny) at *ne*
    (``calcMovementCostFor``, MoveStep.java:2770-3043): 1 + the hex's terrain +
    the change of absolute height + the building type value when the step
    ends below the hex's ``BLDG_ELEV``."""
    cost = 1 + board.movement_cost(nx, ny) + abs(board._elev[nx][ny] + ne - board._elev[cx][cy] - elev)
    if board._bldg_cf[nx][ny] > 0 and board._bridge_cf[nx][ny] <= 0 and ne < board._bldg_elev[nx][ny]:
        cost += board._bldg_type[nx][ny]
    return cost


def turn_possible_at(board: Board, cx: int, cy: int, elev: int, own: int, bwd: bool) -> bool:
    """``isMovementPossible`` of a turn (source = destination) at *elev* in
    (cx, cy) for a mek whose own elevation is *own*: with the entity's own
    elevation 0 the destination altitude of a building hex is its floor
    (MoveStep.java:3170-3179), so a turn on a roof more than 2 levels up is
    impossible (the up / down limit, :3333-3346), and after a backward step --
    a turn keeps the step's ``isThisStepBackwards`` (``MoveStep.copy``) -- any
    altitude change is (:3224-3236)."""
    if (own == 0 and board._bldg_cf[cx][cy] > 0 and board._bridge_cf[cx][cy] <= 0
            and _turn_floor_check):
        d = elev + board._depth[cx][cy]
        return d == 0 if bwd else abs(d) <= _MAX_CHANGE
    return True


_TURN_POSSIBLE_AT = turn_possible_at


def judge_steps(board: Board, sx: int, sy: int, sf: int, own: int, steps: str,
                occupants: dict | None = None, judge_from: int = 0) -> tuple[int, int]:
    """How Java compiles the steps of a forward ground path from (sx, sy,
    facing *sf*) for a mek whose own elevation is *own*: ``(refused,
    illegal)``, the index of the first step ``isMovementPossible`` refuses
    (MoveStep.java:2640-2645) and of the first step of movement type
    MOVE_ILLEGAL -- a refused step or a climb onto a building ``compileIllegal``
    rejects (:2543-2565) --, ``len(steps)`` for none; every step after an
    illegal one cascades (:2648-2653). Each hex step is judged at the
    elevation Java compiles it to (``calc_elevation`` from the step before,
    as ``path_elevations``) by ``step``, with ``Compute.isEnemyIn`` against
    *occupants* (``{hex: [(elevation, height), ...]}`` of the enemy meks,
    ``enemy_levels`` / ``levels_from_occupants``); each turn by
    ``turn_possible_at``. *steps*: ``U`` get up, ``L`` / ``R`` turn, ``F``
    forward (``princess_longrange.LongPath.steps``). The steps before
    *judge_from* are compiled already (a decoration's start path): only
    walked, not judged."""
    from megamek_gym.sim.princess_longrange import translated
    occupants = occupants or {}
    x, y, f, e = sx, sy, sf, own
    refused = illegal = len(steps)
    for i, c in enumerate(steps):
        if c in "LR":
            if i >= judge_from and not turn_possible_at(board, x, y, e, own, False):
                return i, i
            f = (f + 1) % 6 if c == "R" else (f + 5) % 6
        elif c == "F":
            nx, ny = translated(x, y, f)
            if not (0 <= nx < board.width and 0 <= ny < board.height):
                return i, i
            if i < judge_from:
                e = calc_elevation(board, (x, y), (nx, ny), e, True, own)
                x, y = nx, ny
                continue
            s = step(board, x, y, e, nx, ny, own, False, 1, occupants.get((nx, ny), ()))
            if s is None:
                return i, min(illegal, i)
            if s[3] and illegal == len(steps):
                illegal = i
            x, y, e = nx, ny, s[0]
    return refused, illegal


def possible_steps(board: Board, sx: int, sy: int, sf: int, own: int, steps: str,
                   occupants: dict | None = None) -> int:
    """The number of leading steps of a forward ground path that Java
    compiles to a legal movement type (``judge_steps``' first MOVE_ILLEGAL
    step: refused by ``isMovementPossible`` or rejected by ``compileIllegal``'s
    climb check; every step after it cascades) -- where ``clipToPossible``
    cuts it. For Princess's long-range paths from inside
    (``princess_longrange.judged_from_inside``), which her searches did not
    plan with the steps' elevations. *occupants*: as ``judge_steps``."""
    return judge_steps(board, sx, sy, sf, own, steps, occupants)[1]


def search(board: Board, sx: int, sy: int, sf: int, own: int, walk_mp: int, run_mp: int,
           piloting: int, water_piloting: int, backward: bool = False,
           prone_stand_cost: int = 0, mover_height: int = 1, from_get_up: bool = False,
           occupants: dict | None = None) -> dict:
    """One pass of Java's ``LongestPathFinder`` from (sx, sy, sf) for a mek
    whose own elevation is *own* (below the roof of its hex), in Java's queue
    order -- ``movement._facing_bfs_deque`` with ``java_search`` step for step
    (lazy relaxation against the top of each node's deque, a node per end hex
    and keyed facing, the prone start's turns lying down queued before the
    get-up), with ``step`` for the board side of a hex step. *walk_mp* /
    *run_mp* are counted after the get-up step for a prone unit
    (*prone_stand_cost* > 0: the search starts prone, MP from ``-stand_cost``,
    turns free after standing); *run_mp* is the pass's MP limit (the RL list's
    backward pass runs to run MP, RLBotClient.java:1677; Princess's to walk MP,
    PathEnumerator.java:298), a backward step makes the path run-prohibited.

    Returns the accepted paths per Java node ``(x, y, keyed facing)`` in
    acceptance order (dict order = first acceptance), each ``(x, y, facing,
    MP, hexes moved, success probability, path, backward mask, run blocked,
    illegal, elevations)``: *elevations* the elevation of every hex step,
    *illegal* a compile-time illegal step on the path (dropped after the
    choice, as Java's ``isMoveLegal``). The success probability has the
    water-entry rolls (from *water_piloting*), the building rolls and the
    backward elevation-change rolls (from *piloting*); the skid checks of a
    run are the caller's (``movement.skid_probability``)."""
    from megamek_gym.sim.movement import (
        _MAX_CONSEC_TURNS as MAXC, _PSR_PROBS as probs, _STEP_FORWARD as S_FWD,
        _STEP_JS_TURN_LEFT as S_JSL, _STEP_JS_TURN_RIGHT as S_JSR, _STEP_NONE,
        _STEP_PRONE_START as S_PRONE, _STEP_PRONE_TURN_LEFT as S_PTL,
        _STEP_PRONE_TURN_RIGHT as S_PTR, _STEP_TURN_LEFT as S_TL, _STEP_TURN_RIGHT as S_TR,
        water_psr_modifier,
    )
    occupants = occupants or {}
    # the board side of each hex step, without the enemy meks (kept across
    # searches on the same board state, ``_step_memo``); a step into a hex
    # with one is worked out here (``Compute.isEnemyIn`` only refuses)
    shared = _step_memo(board, own, backward, mover_height)
    # the compiled form (``_pathfind.c`` ``step_search``, T-772), the same
    # search with the same ``_hex_step``; the body below otherwise
    compiled = _compiled_search(board, shared, sx, sy, sf, own, run_mp, piloting,
                                water_piloting, backward, prone_stand_cost, mover_height,
                                from_get_up, occupants)
    if compiled is not None:
        return compiled
    height = board.height
    nb_table = board.neighbor_table
    # the pass's MP limit (Java's maxMP): a backward step prohibits running
    # (``BackwardStep``: run-prohibited, ``run_blocked`` here), so a backward
    # path beyond walk MP is illegal but searched and competing up to it
    eff_run_mp = run_mp
    has_just_stood = prone_stand_cost > 0
    initial_step = S_FWD if has_just_stood else _STEP_NONE
    memo: dict = {}

    def board_step(cx, cy, cf, elev):
        out = shared.get((cx, cy, cf, elev), shared)
        if out is shared:
            out = _hex_step(board, nb_table, own, backward, mover_height, shared,
                            cx, cy, cf, elev)
        if out is not None and occupants:
            occ = occupants.get((out[0], out[1]))
            if occ:
                ne = out[3]
                for o_low, o_h in occ:
                    if ne <= o_low + o_h and ne + mover_height >= o_low:
                        out = None                  # Compute.isEnemyIn
                        break
        memo[(cx, cy, cf, elev)] = out
        return out

    # ``turn_possible_at`` inlined: with the entity's own elevation 0 a turn
    # in a building hex is judged at its floor (*floor_hex*: building, no bridge)
    turn_floor = own == 0 and _turn_floor_check and turn_possible_at is _TURN_POSSIBLE_AT
    floor_hex = [[board._bldg_cf[x][y] > 0 and board._bridge_cf[x][y] <= 0
                  for y in range(height)] for x in range(board.width)] if turn_floor else None
    depth_t = board._depth

    def turn_possible(cx, cy, elev, bwd):
        return turn_possible_at(board, cx, cy, elev, own, bwd)

    if has_just_stood and from_get_up:
        mp0, st0 = 0, initial_step          # the search starts from the GET_UP path
    elif has_just_stood:
        mp0, st0 = -prone_stand_cost, S_PRONE
    else:
        mp0, st0 = 0, _STEP_NONE
    # java.util.PriorityQueue.offer (siftUpUsingComparator) is heapq.heappush
    # on (key, sequence number, ...): a new entry's number is above every
    # other's, so on an equal key it stays below its parent, as Java's
    # ``key >= parent key: break``
    # (key, seq, mp, hm, x, y, f, psr, last step, consec, path, run blocked,
    #  last hex step backwards, backward mask, elevation, illegal, elevations)
    seq = itertools.count().__next__
    heap: list = [(mp0 * 1024, seq(), mp0, 0, sx, sy, sf, 1.0, st0, 0, (), False, False, 0,
                   own, False, ())]
    tops: dict = {}
    prone_top: set = set()
    accepted: dict = {}
    while heap:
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
                if right < n and c[0] > heap[right][0]:
                    c = heap[right]
                    child = right
                if xk <= c[0]:
                    break
                heap[k] = c
                k = child
            heap[k] = item
        (_k, _seq, mp, hm, cx, cy, cf, psr, last_step, consec, path, run_blocked, bwd, bmask,
         elev, illegal, elevs) = entry
        node = (cx * height + cy) * 6 + ((cf + 3) % 6 if bwd else cf)
        top = tops.get(node)
        if last_step >= S_PRONE:
            if top is not None:
                continue
            tops[node] = (mp, hm, bwd)
            prone_top.add(node)
            if last_step != S_PTL and not (last_step == S_PTR and consec >= MAXC):
                if mp + 1 <= eff_run_mp:
                    push(heap, ((mp + 1) * 1024, seq(), mp + 1, 0, cx, cy, (cf + 1) % 6, psr, S_PTR,
                                    consec + 1 if last_step == S_PTR else 1, (), False, False, 0,
                                    elev, illegal, ()))
            if last_step != S_PTR and not (last_step == S_PTL and consec >= MAXC):
                if mp + 1 <= eff_run_mp:
                    push(heap, ((mp + 1) * 1024, seq(), mp + 1, 0, cx, cy, (cf + 5) % 6, psr, S_PTL,
                                    consec + 1 if last_step == S_PTL else 1, (), False, False, 0,
                                    elev, illegal, ()))
            if mp + prone_stand_cost <= eff_run_mp:
                m2 = mp + prone_stand_cost
                push(heap, (m2 * 1024, seq(), m2, 0, cx, cy, cf, psr, initial_step, 0, (), False,
                                False, 0, elev, illegal, ()))
        else:
            if top is None:
                tops[node] = (mp, hm, bwd)
            elif prone_top and node in prone_top:
                prone_top.discard(node)
                tops[node] = (mp, hm, bwd)
            else:
                top_mp, top_hm, top_bwd = top
                if (top_mp > mp or top_hm > hm
                        or (top_bwd == bwd if top_hm == hm else top_mp == mp)):
                    continue
                tops[node] = (mp, hm, bwd)
            jnode = (cx, cy, (cf + 3) % 6 if bwd else cf)
            acc = accepted.get(jnode)
            if acc is None:
                accepted[jnode] = acc = []
            acc.append((cx, cy, cf, mp, hm, psr, path, bmask, run_blocked, illegal, elevs))

            if last_step == S_JSL:
                is_js, eff_last = True, S_TL
            elif last_step == S_JSR:
                is_js, eff_last = True, S_TR
            else:
                eff_last = last_step
                is_js = (has_just_stood and last_step == S_FWD
                         and not path and cx == sx and cy == sy)
            new_mp_t = mp if is_js else mp + 1
            # a turn is a step in its hex: ``isMovementPossible`` with the
            # hex as source and destination (``turn_possible``)
            if turn_floor:
                if floor_hex[cx][cy]:
                    d = elev + depth_t[cx][cy]
                    t_ok = d == 0 if bwd else -_MAX_CHANGE <= d <= _MAX_CHANGE
                else:
                    t_ok = True
            elif own == 0 or turn_possible_at is not _TURN_POSSIBLE_AT:
                t_ok = turn_possible(cx, cy, elev, bwd)
            else:
                t_ok = True                     # (own != 0: no floor rule)
            if t_ok and eff_last != S_TL and not (eff_last == S_TR and consec >= MAXC):
                if new_mp_t <= eff_run_mp:
                    push(heap, (new_mp_t * 1024 - hm, seq(), new_mp_t, hm, cx, cy, (cf + 1) % 6, psr,
                                    S_JSR if is_js else S_TR,
                                    (consec + 1) if eff_last == S_TR else 1,
                                    path, run_blocked, bwd, bmask, elev, illegal, elevs))
            if t_ok and eff_last != S_TR and not (eff_last == S_TL and consec >= MAXC):
                if new_mp_t <= eff_run_mp:
                    push(heap, (new_mp_t * 1024 - hm, seq(), new_mp_t, hm, cx, cy, (cf + 5) % 6, psr,
                                    S_JSL if is_js else S_TL,
                                    (consec + 1) if eff_last == S_TL else 1,
                                    path, run_blocked, bwd, bmask, elev, illegal, elevs))
            st = memo.get((cx, cy, cf, elev), memo)
            if st is memo:
                st = board_step(cx, cy, cf, elev)
            if st is not None:
                nx, ny, step_backward, ne, cost, wet, ill, in_bldg, bwd_roll = st
                new_mp_f = mp + cost
                if new_mp_f <= eff_run_mp:
                    new_hm = hm + 1 if step_backward == bwd else 1
                    p = psr
                    if wet:
                        p *= probs.get(water_piloting + water_psr_modifier(board._depth[nx][ny]), 0.0)
                    if bwd_roll:
                        p *= probs.get(piloting, 0.0)
                    if in_bldg:
                        p *= probs.get(building_roll_target(board, piloting, nx, ny, new_hm), 0.0)
                    push(heap, (new_mp_f * 1024 - new_hm, seq(), new_mp_f, new_hm, nx, ny, cf, p,
                                    S_FWD, 0, path + ((nx, ny),),
                                    run_blocked or wet or step_backward,
                                    step_backward,
                                    (bmask | (1 << len(path))) if step_backward else bmask,
                                    ne, illegal or ill, elevs + (ne,)))
    return accepted


#: ``search``'s hex steps per board state: {(board fingerprint, own elevation,
#: backward, mover height): {(x, y, facing, elevation): step}}
_STEP_MEMOS: dict = {}


def _board_fingerprint(board: Board) -> tuple:
    """Everything of *board* that ``step`` reads (levels, water, buildings
    standing or not, their heights, types and basements, bridges, terrain),
    so that a cached step is never read after the board changed (a collapse,
    a rolled basement, a test that edits the arrays)."""
    def t(a):
        return tuple(map(tuple, a))
    return (board.width, board.height, t(board._elev), t(board._depth), t(board._terr),
            t(board._rough_level), t(board._bldg_elev), t(board._bldg_type),
            t(board._bldg_basement), t(board._bldg_basement_collapsed),
            tuple(tuple(v > 0 for v in row) for row in board._bldg_cf),
            tuple(tuple(v > 0 for v in row) for row in board._bridge_cf), t(board._bridge_elev))


def _step_memo(board: Board, own: int, backward: bool, mover_height: int) -> dict:
    # (the rule switches and the functions themselves too: a seeded-error
    # control that replaces one gets its own memo)
    key = (_board_fingerprint(board), own, backward, mover_height, _floor_rule, step,
           step_cost, calc_elevation)
    memo = _STEP_MEMOS.get(key)
    if memo is None:
        if len(_STEP_MEMOS) >= 64:
            _STEP_MEMOS.clear()
        memo = _STEP_MEMOS[key] = {}
    return memo


def _hex_step(board: Board, nb_table, own: int, backward: bool, mover_height: int,
              shared: dict, cx: int, cy: int, cf: int, elev: int):
    """The board side of ``search``'s hex step from (cx, cy) at facing *cf* and
    elevation *elev*, without the enemy meks, stored in *shared* (the
    ``_step_memo``): ``(nx, ny, backward step) + step(...)``, or None. The
    backward pass steps backwards where the hex behind is on the board, else
    forwards (``NextStepsAdjacencyMap``). Both forms of ``search`` read it."""
    step_backward = False
    move_dir = cf
    if backward:
        rear = (cf + 3) % 6
        step_backward = nb_table[cx][cy][rear][0] >= 0
        move_dir = rear if step_backward else cf
    nx, ny = nb_table[cx][cy][move_dir]
    out = None
    if nx >= 0:
        s = step(board, cx, cy, elev, nx, ny, own, step_backward, mover_height, ())
        if s is not None:
            out = (nx, ny, step_backward) + s
    shared[(cx, cy, cf, elev)] = out
    return out


#: What ``_pathfind.c``'s ``step_search`` mirrors, as defined here: replaced at
#: run time (a seeded-error control), the Python body runs. The board side of
#: a step (``_hex_step`` -> ``step``, ``step_cost``, ``calc_elevation``) and
#: the rule switches are read by both forms and need no entry.
_MIRRORED = (("turn_possible_at", turn_possible_at),
             ("building_roll_target", building_roll_target),
             ("distance_roll_mod", distance_roll_mod),
             ("_hex_step", _hex_step))
_TYPE_ROLL_MOD = dict(TYPE_ROLL_MOD)


def _mirrors_replaced() -> bool:
    """True when something ``step_search`` mirrors was replaced at run time:
    a function above, ``TYPE_ROLL_MOD``'s values, or what it mirrors of
    ``movement`` (its step constants, ``water_psr_modifier``)."""
    g = globals()
    if any(g[name] is not fn for name, fn in _MIRRORED) or TYPE_ROLL_MOD != _TYPE_ROLL_MOD:
        return True
    from megamek_gym.sim import movement as mv
    return (mv.water_psr_modifier is not dict(mv._MIRRORED)["water_psr_modifier"]
            or tuple(getattr(mv, n) for n in mv._MIRRORED_CONSTS) != mv._MIRRORED_CONST_VALUES)


def _int_in(v, lo, hi) -> bool:
    return type(v) is int and lo <= v <= hi


def _compiled_search(board: Board, shared: dict, sx, sy, sf, own, run_mp, piloting,
                     water_piloting, backward, prone_stand_cost, mover_height, from_get_up,
                     occupants: dict):
    """``search`` by ``_pathfind.c``'s ``step_search`` (the compiled
    pathfinder, ``movement._pathfind``), or None when it is not loaded, a
    mirrored rule was replaced (``_mirrors_replaced``), an argument is not one
    it takes (exact ints in range, the start on the board), or it declines:
    the caller then runs the Python body."""
    from megamek_gym.sim import movement as mv
    fn = getattr(mv._pathfind, "step_search", None)
    if fn is None or _mirrors_replaced():
        return None
    width, height = board.width, board.height
    lim = 1 << 20
    if not (_int_in(width, 1, lim) and _int_in(height, 1, lim) and width * height <= lim
            and _int_in(sx, 0, width - 1) and _int_in(sy, 0, height - 1)
            and _int_in(sf, 0, 5) and _int_in(own, -lim, lim) and _int_in(run_mp, -lim, lim)
            and _int_in(prone_stand_cost, 0, lim) and _int_in(mover_height, -lim, lim)
            and _int_in(_MAX_CHANGE, 0, lim) and _int_in(piloting, -(1 << 40), 1 << 40)
            and _int_in(water_piloting, -(1 << 40), 1 << 40) and type(occupants) is dict):
        return None
    probs = mv._PSR_PROBS
    if type(probs) is not dict:
        return None
    wpm = mv.water_psr_modifier
    wm = [probs.get(water_piloting + wpm(d), 0.0) for d in range(4)]
    bwd_p = probs.get(piloting, 0.0)
    if any(type(v) is not float for v in wm) or type(bwd_p) is not float:
        return None
    turn_floor = own == 0 and bool(_turn_floor_check)
    hex_step = functools.partial(_hex_step, board, board.neighbor_table, own, backward,
                                 mover_height, shared)
    return fn(shared, hex_step, occupants, probs, board._bldg_cf, board._bridge_cf,
              board._depth, board._bldg_type, width, height, sx, sy, sf, own, run_mp,
              bool(backward), prone_stand_cost, mover_height, bool(from_get_up), turn_floor,
              _MAX_CHANGE, piloting, *wm, bwd_p)


def enemy_levels(board: Board, enemies) -> dict:
    """``{hex: [(elevation, height), ...]}`` of the enemy meks on the board, as
    ``Compute.isEnemyIn`` reads them (``getElevation()``, ``getHeight()``: 0
    prone, 1 standing)."""
    from megamek_gym.sim.elevation import unit_elevation
    out: dict = {}
    for e in enemies:
        if e is not None and not e.destroyed and e.deployed:
            out.setdefault((e.x, e.y), []).append(
                (unit_elevation(e, board), 0 if e.prone else 1))
    return out


def best_paths(board: Board, accepted: dict, walk_mp: int, start: tuple, piloting: int,
               just_stood: bool, first_cost: int | None = None) -> tuple[dict, dict]:
    """Java's ``RLBotClient.addWalkAndRunPaths`` over one pass's paths
    (``getAllComputedPathsUnordered``: every node's deque in the path map's
    ``HashMap`` order, ``movement._java_node_order``): per end hex and facing
    the walk path (MP <= walk MP) and the run path with the most hexes, then
    the higher success probability, ties to the first read (``isBetterPath``,
    RLBotClient.java:1833-1879). Every path competes, the illegal ones too
    (Java filters ``isMoveLegal`` afterwards, :1710-1730): the caller drops a
    kept path that is illegal. A run's success probability has its skid
    checks (``movement.skid_probability``). Values ``(MP, hexes, probability,
    path, backward mask, illegal, elevations)``. *first_cost*: the MP of the
    first step straight ahead (the run-prohibition amnesty), None prone."""
    compiled = _compiled_choice(0, board, accepted, walk_mp, start, piloting, just_stood,
                                first_cost)
    if compiled is not None:
        return compiled                         # T-772: the same choice in _pathfind.c
    from megamek_gym.sim.movement import _java_node_order
    sx, sy, sf = start
    skid = _skid_factors(board, start, piloting, just_stood)
    best_walk: dict = {}
    best_run: dict = {}
    # a run's skid factor is worked out only where a tie needs it and for the
    # path kept (``unskidded``: kept runs whose factor is not in yet)
    unskidded: set = set()
    for jkey in _java_node_order(accepted):
        for x, y, f, mp, hm, psr, path, bmask, run_blocked, illegal, elevs in accepted[jkey]:
            key = (x, y, f)
            if mp > walk_mp:
                kept = best_run.get(key)
                if kept is not None and hm < kept[1]:
                    continue                    # not better whatever its odds
                # MoveStep: a run-prohibited step beyond walk MP is illegal (a
                # step into water), but for the path's first step when it is a
                # forward step (the amnesty, as movement._search_outputs;
                # *first_cost*: its MP, None for a unit that starts prone)
                if run_blocked and not (len(path) == 1 and f == sf and bmask == 0
                                        and mp == first_cost):
                    illegal = True
                if skid is None or not path:
                    lazy = False
                elif kept is None or hm > kept[1]:
                    lazy = True                 # kept whatever its odds
                else:
                    lazy = False
                    psr *= skid(path, bmask)
                    if key in unskidded:
                        unskidded.discard(key)
                        kept = kept[:2] + (kept[2] * skid(kept[3], kept[4]),) + kept[3:]
                if kept is None or hm > kept[1] or (hm == kept[1] and psr > kept[2]):
                    best_run[key] = (mp, hm, psr, path, bmask, illegal, elevs)
                    if lazy:
                        unskidded.add(key)
                    else:
                        unskidded.discard(key)
                elif kept is not best_run[key]:
                    best_run[key] = kept        # its factor worked out above
            else:
                kept = best_walk.get(key)
                if kept is None or hm > kept[1] or (hm == kept[1] and psr > kept[2]):
                    best_walk[key] = (mp, hm, psr, path, bmask, illegal, elevs)
    for key in unskidded:
        kept = best_run[key]
        best_run[key] = kept[:2] + (kept[2] * skid(kept[3], kept[4]),) + kept[3:]
    return best_walk, best_run


def _skid_factors(board: Board, start: tuple, piloting: int, just_stood: bool):
    """``movement.skid_probability`` of the paths from *start*, memoised by
    path (``movement._SkidFactors``, bit-identical); None on a board without
    pavement (no check)."""
    if not board.has_any_pavement:
        return None
    from megamek_gym.sim.movement import _SkidFactors, _board_move_sets
    return _SkidFactors(board, start[0], start[1], start[2], piloting, just_stood,
                        _board_move_sets(board)[1])


def _choice_mirrors(mv) -> tuple:
    """What ``_pathfind.c``'s ``choose_paths`` mirrors of ``movement`` and of
    ``Board``, as they are now (``_CHOICE_MIRRORS``: as defined)."""
    return (mv._SkidFactors, mv._SkidFactors.__call__, mv.skid_probability, mv.skid_checks,
            mv.java_step_distances, mv.skid_modifier, mv.terrain_psr_modifier,
            mv._java_node_order, mv._java_hash_coords_facing, mv._java_hashmap_capacity,
            mv._java_hashmap_tree_order, mv._board_move_sets, Board.has_pavement,
            _skid_factors)




def _compiled_choice(mode: int, board: Board, accepted: dict, limit, start, piloting,
                     just_stood, first_cost):
    """``best_paths`` (*mode* 0, *limit* the walk MP) or ``sprint_paths``
    (*mode* 1, *limit* the run MP) by ``_pathfind.c``'s ``choose_paths``, or
    None when the compiled pathfinder is not loaded, something it mirrors was
    replaced at run time (``_choice_mirrors``; ``has_pavement`` of the board's
    class or instance), an argument is not one it takes, or it declines: the
    caller then runs the Python body."""
    from megamek_gym.sim import movement as mv
    fn = getattr(mv._pathfind, "choose_paths", None)
    if fn is None:
        return None
    if (any(a is not b for a, b in zip(_choice_mirrors(mv), _CHOICE_MIRRORS))
            or type(board).has_pavement is not Board.has_pavement
            or "has_pavement" in getattr(board, "__dict__", ())):
        return None
    width, height = board.width, board.height
    lim = 1 << 20
    if not (type(start) is tuple and len(start) == 3):
        return None
    sx, sy, sf = start
    if not (_int_in(width, 1, lim) and _int_in(height, 1, lim) and width * height <= lim
            and _int_in(sx, 0, width - 1) and _int_in(sy, 0, height - 1) and _int_in(sf, 0, 5)
            and _int_in(limit, -lim, lim) and _int_in(piloting, -(1 << 40), 1 << 40)
            and type(accepted) is dict and type(mv._PSR_PROBS) is dict):
        return None
    has_skid = bool(board.has_any_pavement)
    paved = mv._board_move_sets(board)[1] if has_skid else None
    if has_skid and type(paved) is not frozenset:
        return None
    return fn(accepted, mode, width, height, limit, sx, sy, sf, first_cost, has_skid,
              board.neighbor_table, paved, board._paved, board._bridge_cf, piloting,
              bool(just_stood), mv._PSR_PROBS)


def _move(x, y, f, mp, data, bfs_pass) -> dict:
    hm, psr, path, bmask, elevs = data[1], data[2], data[3], data[4], data[6]
    m = {"dest_x": x, "dest_y": y, "facing": f, "mp_used": mp, "hexes_moved": hm,
         "success_probability": psr, "path": path, "backward_mask": bmask,
         "bfs_pass": bfs_pass, "elevations": elevs}
    if elevs:
        m["end_elevation"] = elevs[-1]
    return m


def levels_from_occupants(board: Board, occupants: dict) -> dict:
    """``enemy_levels`` from ``princess_paths``' occupant table (hex -> the
    ``movement.stacking_occupant`` value of each unit there: ``(elevation,
    prone)`` in a building hex, None elsewhere -- a unit where its hex puts
    it, standing as far as the step test can tell: on open ground a step at
    the hex's level meets it either way)."""
    from megamek_gym.sim.elevation import hex_elevation
    out: dict = {}
    for h, occs in occupants.items():
        for occ in occs:
            if occ is None:
                out.setdefault(h, []).append((hex_elevation(board, *h), 1))
            else:
                out.setdefault(h, []).append((occ[0], 0 if occ[1] else 1))
    return out


def _passes(unit, board: Board, enemies, princess: bool = False, occ: dict | None = None,
            sprint_mp: int | None = None):
    """The forward and backward passes of a mek inside a building: ``(pass,
    accepted, walk MP, stand cost, first cost)`` (``search``). Prone: the get-up
    step's MP come first (2, 1 with run MP 1; ``GetUpStep``); a unit that
    cannot run that far, or cannot stand, has no pass."""
    from megamek_gym.sim.elevation import unit_elevation
    from megamek_gym.sim.movement import _NO_WATER_ROLL
    own = unit_elevation(unit, board)
    if occ is None:
        occ = enemy_levels(board, enemies)
    piloting = unit.base_piloting_target()
    height = 0 if unit.prone else 1
    stand = 0
    walk, run = unit.walk_mp, unit.run_mp
    if unit.prone:
        stand = 1 if unit.run_mp == 1 else 2
        if unit.run_mp < stand:
            return []
        walk = max(0, unit.walk_mp - stand)
        run = max(walk, unit.run_mp - stand)
    first_cost = None
    if not unit.prone:
        nx, ny = board.neighbor_table[unit.x][unit.y][unit.facing]
        if nx >= 0:
            s = step(board, unit.x, unit.y, own, nx, ny, own, False, height,
                     occ.get((nx, ny), ()))
            first_cost = s[1] if s is not None else None
    water = _NO_WATER_ROLL if unit.prone else piloting
    out = []
    for backward in (False, True):
        limit = walk if (backward and princess) else run
        if limit <= 0 and not unit.prone:
            continue
        acc = search(board, unit.x, unit.y, unit.facing, own, walk, limit, piloting, water,
                     backward=backward, prone_stand_cost=stand, mover_height=height,
                     from_get_up=not princess,
                     occupants=occ)
        sprint = None
        if not backward and sprint_mp is not None and sprint_mp > unit.run_mp:
            # the sprint tier's own search to sprint MP (``addSprintPaths``,
            # RLBotClient.java:1719-1722), every roll at +2
            from megamek_gym.sim.movement import sprint_piloting
            sp = sprint_piloting(piloting)
            sprint = search(board, unit.x, unit.y, unit.facing, own, walk, sprint_mp - stand,
                            sp, water if unit.prone else sp, backward=False,
                            prone_stand_cost=stand, mover_height=height, from_get_up=True,
                            occupants=occ)
        out.append(("backward" if backward else "forward", acc, walk, stand, first_cost)
                   + ((sprint,) if sprint_mp is not None else ()))
    return out


def sprint_paths(board: Board, accepted: dict, run_mp: int, start: tuple, piloting: int,
                 just_stood: bool, first_cost: int | None) -> dict:
    """The sprint tier of Java's RL list (``RLBotClient.addSprintPaths``,
    RLBotClient.java:1918-1948) over one pass of the search to sprint MP:
    per end hex and facing the path of movement type ``MOVE_SPRINT`` -- past
    *run_mp* (counted as the search counts, after a get-up) and legal: an
    illegal path, a compile-time one or a run-prohibited one past walk MP, is
    ``MOVE_ILLEGAL`` and does not compete (``getLastStepMovementType``) --
    with the most hexes, then the higher success probability (the skid
    checks of the run in it, *piloting* the sprint's), ties to the first read
    in the path map's order (``isBetterPath``). Values as ``best_paths``'."""
    compiled = _compiled_choice(1, board, accepted, run_mp, start, piloting, just_stood,
                                first_cost)
    if compiled is not None:
        return compiled                         # T-772: the same choice in _pathfind.c
    from megamek_gym.sim.movement import _java_node_order
    sx, sy, sf = start
    skid = _skid_factors(board, start, piloting, just_stood)
    best: dict = {}
    for jkey in _java_node_order(accepted):
        for x, y, f, mp, hm, psr, path, bmask, run_blocked, illegal, elevs in accepted[jkey]:
            if mp <= run_mp or illegal:
                continue
            if run_blocked and not (len(path) == 1 and f == sf and bmask == 0
                                    and mp == first_cost):
                continue
            key = (x, y, f)
            kept = best.get(key)
            if kept is not None and hm < kept[1]:
                continue
            if skid is not None and path:
                psr *= skid(path, bmask)
            if kept is None or hm > kept[1] or (hm == kept[1] and psr > kept[2]):
                best[key] = (mp, hm, psr, path, bmask, False, elevs)
    return best


def rl_moves(unit, board: Board, enemies, sprint_mp: int | None = None) -> list[dict]:
    """The RL list's ground moves of a mek on a board with buildings (a
    street or roof start since T-741, inside a building since buildings step
    B3), before the filters ``movement.enumerate_moves`` applies to every
    list (damage rules, stacking, the collapse filter, the fall tolerance):
    the stay (the empty path), then per pass the walk and run paths
    ``best_paths`` keeps, a run only when it moves more hexes than the walk
    (``addWalkAndRunPaths``), an illegal kept path dropped (``isMoveLegal``).
    *sprint_mp* (TacOps sprinting): the forward pass's sprint tier
    (``sprint_paths``) after each end state's walk and run, a sprint only
    when it moves more hexes than the forward pass's walk and run kept there
    (``addSprintPaths``: illegal ones counted, the filter comes after), with
    ``is_sprint``. Each move carries ``elevations`` (of its hex steps) and
    ``end_elevation``. A prone unit's paths start with the get-up step, whose
    MP are in ``mp_used``."""
    moves = [{"dest_x": unit.x, "dest_y": unit.y, "facing": unit.facing, "mp_used": 0,
              "hexes_moved": 0, "success_probability": 1.0, "path": ()}]
    piloting = unit.base_piloting_target()
    start = (unit.x, unit.y, unit.facing)
    for bfs_pass, acc, walk, stand, first_cost, *sprint in _passes(unit, board, enemies,
                                                                   sprint_mp=sprint_mp):
        w, r = best_paths(board, acc, walk, start, piloting, stand > 0, first_cost)
        s = {}
        if sprint and sprint[0] is not None:
            from megamek_gym.sim.movement import sprint_piloting
            s = sprint_paths(board, sprint[0], unit.run_mp - stand, start,
                             sprint_piloting(piloting), stand > 0, first_cost)
        for key in sorted(set(w) | set(r) | set(s)):
            x, y, f = key
            wd, rd, sd = w.get(key), r.get(key), s.get(key)
            if sd is not None and sd[1] <= max(wd[1] if wd else -1, rd[1] if rd else -1):
                sd = None
            if wd is not None and rd is not None and rd[1] <= wd[1]:
                rd = None
            for data in (wd, rd, sd):
                if data is None or data[5]:
                    continue
                mp = data[0] + stand
                if mp == 0 and key == start:
                    continue                    # the empty path, listed once
                m = _move(x, y, f, mp, data, bfs_pass)
                if data is sd:
                    m["is_sprint"] = True
                moves.append(m)
    return moves


def princess_moves(unit, board: Board, enemies=None, occupants: dict | None = None) -> list[dict]:
    """Princess's ground paths of her mek inside a building
    (``PathEnumerator.computeLongestPaths``, PathEnumerator.java:286-298: the
    forward pass to run MP, the backward pass to walk MP, a prone unit's from
    the empty prone path; the last path of each node's deque per pass, if
    legal, as ``princess_paths._longest_paths``), with the skid checks of a
    run in its success probability; elevations as ``rl_moves``. *occupants*:
    ``enemy_levels``' table, else read from *enemies*."""
    from megamek_gym.sim.movement import _java_node_order, skid_probability
    out = []
    piloting = unit.base_piloting_target()
    sx, sy, sf = unit.x, unit.y, unit.facing
    for bfs_pass, acc, walk, stand, first_cost in _passes(unit, board, enemies or [], princess=True,
                                                          occ=occupants):
        for jkey in _java_node_order(acc):
            x, y, f, mp, hm, psr, path, bmask, run_blocked, illegal, elevs = acc[jkey][-1]
            if illegal:
                continue
            if run_blocked and mp > walk and not (
                    len(path) == 1 and f == sf and bmask == 0 and mp == first_cost):
                continue
            if mp > walk and bfs_pass == "forward" and board.has_any_pavement and path:
                psr *= skid_probability(board, sx, sy, sf, path, bmask, piloting, stand > 0)
            out.append(_move(x, y, f, mp + stand, (mp, hm, psr, path, bmask, False, elevs),
                             bfs_pass))
    return out


def end_stacking_ok(board: Board, unit, move: dict, occupants: dict) -> bool:
    """A ground move from inside a building may end on (dest) unless
    ``Compute.stackingViolation`` (MoveStep.java:801-809, Compute.java:552-680)
    finds a unit there whose levels overlap the mover's: the mover's low level
    ``calcElevation(start hex, dest, the step's elevation, climb)`` (the
    entity's position is its start), its top + its height unless the entity at
    its own elevation is inside the building of dest (``isInBuilding(game,
    entering, coords)``); the occupant's elevation, + its height unless it is
    inside its building. *occupants*: ``enemy_levels``."""
    from megamek_gym.sim.elevation import in_building_at, unit_elevation
    dest = (move["dest_x"], move["dest_y"])
    occ = occupants.get(dest)
    if not occ:
        return True
    own = unit_elevation(unit, board)
    elev = move.get("end_elevation", own)
    low = calc_elevation(board, (unit.x, unit.y), dest, elev, True, own)
    high = low + (0 if in_building_at(board, own, *dest) else (0 if unit.prone else 1))
    for o_low, o_h in occ:
        o_high = o_low + (0 if in_building_at(board, o_low, *dest) else o_h)
        if low <= o_high and high >= o_low:
            return False
    return True


def _jump_step_elevation(board: Board, x: int, y: int) -> int:
    """A jump step's elevation (MoveStep.java:532-591, a mek): the roof of a
    building hex (``max(-depth(true), BLDG_ELEV)``), the bottom of water, 0."""
    if board._bridge_cf[x][y] > 0:
        return board._bridge_elev[x][y]
    if board._bldg_cf[x][y] > 0:
        return max(-board.basement_depth(x, y), board._bldg_elev[x][y])
    return -board._depth[x][y]


def jump_search(unit, board: Board, stand_cost: int = 0) -> dict:
    """Java's jump search from inside a building: ``ShortestPathFinder
    .newInstanceOfOneToAll(jump MP, FORWARDS)`` from GET_UP + START_JUMP or
    START_JUMP (RLBotClient.java:1683-1693) with the comparator RLBotClient
    sets (MP, then hexes moved: ``MovePathMinefieldAvoidanceMinMPMaxDistance
    Comparator``, no minefields), one path per node (end hex, facing), a node's
    path replaced only by a strictly better one (``MovePathRelaxer``), in
    ``java.util.PriorityQueue`` order. Turns cost 0 while jumping, a hex step
    1 (``NextStepsAdjacencyMap``: turn right, turn left, forward; never back,
    at most three turns the same way). Expanded are the paths
    ``isMovementPossible`` lets through (``MovePathLengthFilter``,
    ``MovePathLegalityFilter``): the altitude test (MoveStep.java:3524-3541,
    the destination altitude of a building hex its floor while the entity's
    own elevation is 0, :3170-3179) and the same-building rule (:3634-3651);
    illegal paths are expanded too and compete for their nodes
    (``MovePath.performIllegalCheck``, MovePath.java:477-511: a step that is
    not on a shortest line from the start, and a step -- a turn too -- in a
    building taller than jump MP + the entity's elevation + the level
    difference). Returns ``{(x, y, facing): (MP, hexes moved, illegal)}``."""
    from megamek_gym.sim.elevation import unit_elevation
    from megamek_gym.sim.movement import (
        _MAX_CONSEC_TURNS as MAXC, _STEP_FORWARD as S_FWD, _STEP_NONE,
        _STEP_TURN_LEFT as S_TL, _STEP_TURN_RIGHT as S_TR, jump_mp_with_terrain,
    )
    sx, sy, sf = unit.x, unit.y, unit.facing
    own = unit_elevation(unit, board)
    s_level = board._elev[sx][sy]
    full_mp = unit.jump_mp                      # Entity.getJumpMP(): the path checks
    avail = jump_mp_with_terrain(unit, board)   # getAvailableJumpMP: the length / altitude
    g0 = board._bldg_group[sx][sy]
    s_bldg = board._bldg_cf[sx][sy] > 0
    nb = board.neighbor_table

    def too_tall(x, y):                         # performIllegalCheck's building test
        h = board._bldg_elev[x][y] if board._bldg_cf[x][y] > 0 else 0
        return h > 0 and h > full_mp + own + s_level - board._elev[x][y]

    def possible(cx, cy, c_el, nx, ny, n_el, illegal) -> bool:
        """``isMovementPossible`` of the finished step (the filter reads it
        after ``performIllegalCheck``): a step left MOVE_JUMP has the altitude
        test, an illegal one the ground steps' up / down limit of 2
        (MoveStep.java:3333-3346: ``movementType != MOVE_JUMP``)."""
        if board._bldg_cf[nx][ny] > 0 and board._bridge_cf[nx][ny] <= 0 and own == 0:
            dest_alt = board._elev[nx][ny] - board._depth[nx][ny]
        else:
            dest_alt = board._elev[nx][ny] + n_el
        if illegal and _illegal_jump_ground_limit:
            src_alt = board._elev[cx][cy] + c_el
            if abs(src_alt - dest_alt) > _MAX_CHANGE:
                return False
        elif not illegal and dest_alt > own + s_level + avail:
            return False
        if (_jump_same_building_check and (nx, ny) != (sx, sy) and s_bldg
                and board._bldg_cf[nx][ny] > 0
                and board._bldg_cf[cx][cy] > 0 and c_el < board._bldg_elev[cx][cy]
                and board._bldg_group[nx][ny] == g0):
            return False                        # same building, from below the roof
        return True

    # (key, mp, hm, x, y, f, last step, consec, illegal, elevation)
    heap = [(stand_cost * 1024, stand_cost, 0, sx, sy, sf, _STEP_NONE, 0, False, own)]
    best: dict = {}
    pending: list = []
    while heap:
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
                if right < n and c[0] > heap[right][0]:
                    c = heap[right]
                    child = right
                if xk <= c[0]:
                    break
                heap[k] = c
                k = child
            heap[k] = item
        _k, mp, hm, x, y, f, last, consec, illegal, el = entry
        node = (x, y, f)
        cur = best.get(node)
        if cur is not None and not (mp < cur[0] or (mp == cur[0] and hm > cur[1])):
            continue
        best[node] = (mp, hm, illegal)
        turn_ill = illegal or (too_tall(x, y) and (_jump_start_turn_check or (x, y) != (sx, sy)))
        turn_ok = possible(x, y, el, x, y, el, turn_ill)
        if turn_ok and last != S_TL and not (last == S_TR and consec >= MAXC):
            pending.append((mp * 1024 - hm, mp, hm, x, y, (f + 1) % 6, S_TR,
                            consec + 1 if last == S_TR else 1, turn_ill, el))
        if turn_ok and last != S_TR and not (last == S_TL and consec >= MAXC):
            pending.append((mp * 1024 - hm, mp, hm, x, y, (f + 5) % 6, S_TL,
                            consec + 1 if last == S_TL else 1, turn_ill, el))
        nx, ny = nb[x][y][f]
        if nx >= 0 and mp + 1 <= avail:
            n_el = _jump_step_elevation(board, nx, ny)
            ill = (illegal or too_tall(nx, ny)
                   or hm + 1 > board.hex_distance(sx, sy, nx, ny))
            if possible(x, y, el, nx, ny, n_el, ill):
                pending.append(((mp + 1) * 1024 - (hm + 1), mp + 1, hm + 1, nx, ny, f, S_FWD, 0,
                                ill, n_el))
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
        pending.clear()
    return best


def jump_moves(unit, board: Board, enemy_xy=None, stand_cost: int = 0, occupant=None,
               collapse_margin: bool = True) -> list[dict]:
    """Jumps of a mek inside a building: the legal paths of ``jump_search``
    that leave the start hex (a jump of no distance is no legal end,
    ``MoveStep.isLegalEndPos``), with the landing checks of
    ``movement._enumerate_jump_moves`` (stacking, the collapse margin unless
    *collapse_margin* is off -- Princess's list, T-641 --, the landing
    piloting rolls) applied to each landing hex."""
    from megamek_gym.sim.movement import _enumerate_jump_moves
    nodes = jump_search(unit, board, stand_cost)
    ok = {(m["dest_x"], m["dest_y"]): m for m in _enumerate_jump_moves(
        unit, board, enemy_xy=enemy_xy, stand_cost=stand_cost, occupant=occupant,
        start_alt=10 ** 6, collapse_margin=collapse_margin) if m["facing"] == 0}
    out = []
    for (x, y, f), (mp, hm, illegal) in sorted(nodes.items()):
        if illegal or hm == 0 or (x, y) not in ok:
            continue
        m = dict(ok[(x, y)], facing=f, mp_used=mp, hexes_moved=hm)
        out.append(m)
    return out


def path_elevations(board: Board, sx: int, sy: int, own: int, path) -> tuple:
    """The elevation Java compiles each hex step of *path* to, from (sx, sy)
    for a mek whose own elevation is *own* (``MoveStep.compileMove``,
    MoveStep.java:605-650: ``Entity.calcElevation(previous hex, hex, previous
    step's elevation, climb mode on)``) -- for a move from inside a building
    that does not carry them (Princess's long-range paths)."""
    out = []
    px, py, pe = sx, sy, own
    for hx, hy in path:
        pe = calc_elevation(board, (px, py), (hx, hy), pe, True, own)
        out.append(pe)
        px, py = hx, hy
    return tuple(out)


def _choice_mirrors_now() -> tuple:
    from megamek_gym.sim import movement
    return _choice_mirrors(movement)


#: ``_choice_mirrors`` as defined (compared by identity on every call)
_CHOICE_MIRRORS = _choice_mirrors_now()
