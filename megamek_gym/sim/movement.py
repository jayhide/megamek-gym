"""Movement enumeration via BFS, replicating MegaMek's LongestPathFinder.

Produces legal moves matching the Java bridge's JSON format so that
observation.py can consume them directly.

Two algorithms are available (selected via the ``algorithm`` parameter):

- ``"deque"`` (default): Faithful port of Java's ``LongestPathFinder``
  deque-based relaxation.  Uses a priority queue sorted by (mp ASC, hexes
  DESC) and stores a Pareto-frontier of (mp, hexes) per ``(x, y, facing)``
  node, expanding from every accepted path.  Runs forward and backward
  passes separately (matching Java's two ``LongestPathFinder`` invocations)
  and merges results.  Higher fidelity but ~2-4x slower per call.

- ``"bfs"``: Multi-objective BFS with flat per-state tracking.
  Fast (~97% hex match vs Java).
"""

from __future__ import annotations

import heapq
import math
from typing import TYPE_CHECKING

from megamek_gym.sim.board import Board, Terrain
from megamek_gym.reward import hex_distance


if TYPE_CHECKING:
    from megamek_gym.sim.unit import Unit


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



# Precomputed MP cost and elevation diff tables are now on Board instances
# (board.mp_cost_table, board.elev_diff_table). The old module-level
# _MP_COST_TABLE and _ELEV_DIFF_TABLE are no longer needed.


def _psr_success_prob(target: int) -> float:
    """Probability of rolling >= target on 2d6."""
    if target <= 2:
        return 1.0
    if target > 12:
        return 0.0
    successes = 0
    for d1 in range(1, 7):
        for d2 in range(1, 7):
            if d1 + d2 >= target:
                successes += 1
    return successes / 36.0


# Pre-compute PSR probabilities
_PSR_PROBS = {t: _psr_success_prob(t) for t in range(2, 14)}


def water_psr_modifier(depth: int) -> int:
    """PSR modifier for entering water of given depth.

    Matches Java Entity.checkWaterMove(): depth 1 = -1, depth 2 = 0, depth 3+ = +1.
    """
    if depth <= 1:
        return -1
    elif depth == 2:
        return 0
    else:
        return 1


def building_type_psr_modifier(bldg_type: int) -> int:
    """PSR modifier for building type (Entity.java:8784-8828).

    Light=+0, Medium=+1, Heavy=+2, Hardened=+5.
    """
    return {1: 0, 2: 1, 3: 2, 4: 5}.get(bldg_type, 0)


def building_distance_psr_modifier(hexes_moved: int) -> int:
    """Cumulative distance modifier for building entry PSR (Entity.java:8835-8847)."""
    if hexes_moved >= 25:
        return 6
    if hexes_moved >= 18:
        return 5
    if hexes_moved >= 10:
        return 4
    if hexes_moved >= 7:
        return 3
    if hexes_moved >= 5:
        return 2
    if hexes_moved >= 3:
        return 1
    return 0


def terrain_psr_modifier(board: Board, x: int, y: int) -> int:
    """PSR modifier for terrain at (x, y), matching Java Terrain.applyPilotingModifier().

    Currently returns 0 for all supported terrain types (clear, woods, water, rough).
    Java adds modifiers for: jungle (+1/+2/+3), rubble (+0/+1), ice (+4),
    swamp (+1/+2), mud (+1), tundra (+1), sand (+1), deep snow (+1), rapids (+2/+3).
    WOODS is NOT in Java's modifier list — only JUNGLE triggers modifiers.
    """
    return 0


def _apply_move_legality_filter(moves: list[dict], unit: Unit) -> list[dict]:
    """Post-filter matching Java's MoveStep.compileIllegal() edge cases.

    Catches damaged-unit conditions that the pathfinder doesn't model:
    - Gyro destroyed (2 hits): prone can only turn one hex-side; standing
      has no non-tracked MP (stand-still only for biped Mechs).
    - Both arms destroyed + either leg destroyed: can't stand up from prone.
    """
    from megamek_gym.sim.unit import Location

    # Gyro destroyed: 2 crits = destroyed (MoveStep.java:2219-2249)
    if unit.gyro_hits >= 2:
        if unit.prone:
            # Can only change one hex-side (turn once) from current facing
            allowed_facings = {unit.facing, (unit.facing + 1) % 6,
                               (unit.facing + 5) % 6}
            return [m for m in moves
                    if m["dest_x"] == unit.x and m["dest_y"] == unit.y
                    and m["facing"] in allowed_facings]
        else:
            # Standing with destroyed gyro: no MP for biped Mechs
            return [m for m in moves if m["mp_used"] == 0]

    # Can't stand if both arms destroyed + either leg destroyed
    # (MoveStep.java:2251-2259)
    if unit.prone:
        la_dead = unit.loc_destroyed[Location.LA]
        ra_dead = unit.loc_destroyed[Location.RA]
        rl_dead = unit.loc_destroyed[Location.RL]
        ll_dead = unit.loc_destroyed[Location.LL]
        if la_dead and ra_dead and (rl_dead or ll_dead):
            # Can't stand — only stay-prone move is legal
            return [m for m in moves
                    if m["dest_x"] == unit.x and m["dest_y"] == unit.y
                    and m["hexes_moved"] == 0 and m["mp_used"] == 0]

    return moves


def enumerate_moves(unit: Unit, board: Board,
                    enemy: Unit | list[Unit] | None = None,
                    algorithm: str = "deque",
                    allow_sprint: bool = False) -> list[dict]:
    """Enumerate legal moves for a unit.

    *enemy* can be a single Unit or a list of Units. All non-destroyed,
    deployed enemy hexes are blocked during pathfinding.

    *algorithm*: ``"deque"`` (default, Java LongestPathFinder port with
    Pareto-deque relaxation) or ``"bfs"`` (simpler multi-objective BFS).
    """
    if unit.destroyed or not unit.deployed:
        return []

    # Shutdown: exactly 1 legal move (stand still), matching Java's
    # RLBotClient.enumerateLegalMoves() which always adds an empty MovePath
    # before pathfinding.  getRunMP() returns 0 for shutdown units, so only
    # the stand-still survives.
    if unit.shutdown:
        return _stand_still_moves(unit)

    # Build set of blocked hexes from all enemies.
    # Java's MovePathLegalityFilter calls isMovementPossible() on every
    # neighbor, which blocks Mechs from entering enemy-occupied hexes
    # (MoveStep.java:3396-3401).  This prevents exploring THROUGH the
    # enemy hex, not just ending there.
    blocked_hexes: set[tuple[int, int]] = set()
    if enemy is not None:
        enemies = enemy if isinstance(enemy, list) else [enemy]
        for e in enemies:
            if not e.destroyed and e.deployed:
                blocked_hexes.add((e.x, e.y))

    # For internal pathfinder API, pass single blocked_hex (first enemy)
    # or None. The pathfinders use blocked_hex for single-hex blocking;
    # we'll also do full stacking filter at output.
    enemy_xy: tuple[int, int] | None = None
    if len(blocked_hexes) == 1:
        enemy_xy = next(iter(blocked_hexes))

    sprint_mp = unit.sprint_mp if allow_sprint and not unit.prone else None

    if unit.prone:
        moves = _enumerate_prone_moves(unit, board, algorithm=algorithm,
                                       enemy_xy=enemy_xy)
    else:
        moves = _enumerate_standing_moves(unit, board, algorithm=algorithm,
                                          enemy_xy=enemy_xy,
                                          sprint_mp=sprint_mp)
        # Append jump moves (can't jump when prone)
        if unit.jump_mp > 0:
            moves.extend(_enumerate_jump_moves(unit, board,
                                               enemy_xy=enemy_xy))

    # compileIllegal() edge cases for damaged units (defense-in-depth)
    moves = _apply_move_legality_filter(moves, unit)

    # Stacking filter (defense-in-depth): remove any moves that end on
    # any enemy hex.  The pathfinder already blocks entering the primary
    # enemy hex during exploration, but this output filter catches all
    # blocked hexes and edge cases.
    if blocked_hexes:
        moves = [m for m in moves
                 if (m["dest_x"], m["dest_y"]) not in blocked_hexes]

    # PSR fall tolerance: reject paths with >70% cumulative fall risk,
    # matching Java's getMovePathSuccessProbability() < FALL_TOLERANCE (0.3).
    # Java skips the GET_UP PSR in this calculation; Python matches naturally
    # since stand-up PSR is never computed in the pathfinders.
    moves = [m for m in moves if m.get("success_probability", 1.0) >= 0.3]

    for i, m in enumerate(moves):
        m["index"] = i

    return moves


def _is_better_output(new_hm: int, new_psr: float,
                      e_hm: int, e_psr: float) -> bool:
    """Check if a new path is better for output selection.

    Matches Java's isBetterPath: prefers more hexes moved (better TMM
    defensive modifier), tiebroken by higher PSR success probability.
    """
    if new_hm != e_hm:
        return new_hm > e_hm
    return new_psr > e_psr


def _facing_bfs(board: Board, start_x: int, start_y: int, start_facing: int,
                walk_mp: int, run_mp: int, piloting: int,
                free_turns: bool = False,
                start_facings: list[int] | None = None,
                blocked_hex: tuple[int, int] | None = None,
                unit_tonnage: int = 0,
                ) -> tuple[dict, dict]:
    """Run facing-aware BFS to find reachable (x, y, facing) states.

    Returns (best_walk, best_run) dicts mapping
    (x, y, facing) -> (mp_used, hexes_moved, psr_prob).

    Uses multi-objective exploration to match Java's LongestPathFinder, which
    keeps a deque of Pareto-optimal paths per state. A state is re-explored
    when EITHER a cheaper path (lower MP) or a longer path (more hexes) is
    found within each walk/run category. This ensures intermediate states are
    explored via both short routes (for reachability) and long routes (for TMM),
    allowing the BFS to find both walk-speed and run-speed variants that Java
    finds through its multi-path storage.

    Output dicts store the best path per Java's isBetterPath criterion: most
    hexes moved, tiebroken by highest PSR success probability.

    Transitions:
    - FORWARD: move to hex in current facing direction (terrain MP cost)
    - TURN_LEFT/RIGHT: same hex, facing ±1 (1 MP each, or 0 if free_turns)

    free_turns: True for units that just stood up from prone (hasJustStood).

    start_facings: Seed BFS from multiple facings at the start hex (all at
    mp=0).  Used for prone paths where GET_UP allows free initial turns:
    seeding all 6 facings in a single BFS is equivalent to free turns at
    the start hex only, without making ALL turns free.
    """
    turn_cost = 0 if free_turns else 1

    # Output dicts: track best path per Java's criterion (max hexes, then PSR)
    # Values: (mp, hexes_moved, psr, path) where path is tuple of (x,y) hexes entered
    best_walk: dict[tuple[int, int, int], tuple[int, int, float, tuple]] = {}
    best_run: dict[tuple[int, int, int], tuple[int, int, float, tuple]] = {}

    # Multi-objective exploration: track (min_mp, max_hm) per state per
    # category. Re-explore when either objective improves. Bounded by
    # run_mp × states per category (each state explored at most run_mp times
    # for hexes improvements + once for each cheaper path).
    min_mp_walk: dict[tuple[int, int, int], int] = {}
    max_hm_walk: dict[tuple[int, int, int], int] = {}
    min_mp_run: dict[tuple[int, int, int], int] = {}
    max_hm_run: dict[tuple[int, int, int], int] = {}

    facings = start_facings if start_facings is not None else [start_facing]
    # State: (cx, cy, cf, mp, hm, psr, path, run_blocked)
    # run_blocked: True if path has entered water (cannot run)
    queue: list[tuple[int, int, int, int, int, float, tuple, bool]] = []
    for sf in facings:
        key = (start_x, start_y, sf)
        best_walk[key] = (0, 0, 1.0, ())
        min_mp_walk[key] = 0
        max_hm_walk[key] = 0
        queue.append((start_x, start_y, sf, 0, 0, 1.0, (), False))
    qi = 0

    while qi < len(queue):
        cx, cy, cf, mp, hm, psr, path, run_blocked = queue[qi]
        qi += 1

        # Effective run MP: capped at walk_mp if path entered water
        eff_run = walk_mp if run_blocked else run_mp

        # --- TURN transitions ---
        for new_facing in ((cf + 1) % 6, (cf + 5) % 6):
            new_mp = mp + turn_cost
            if new_mp > eff_run:
                continue

            key = (cx, cy, new_facing)
            is_run = new_mp > walk_mp
            best = best_run if is_run else best_walk
            min_mp_d = min_mp_run if is_run else min_mp_walk
            max_hm_d = max_hm_run if is_run else max_hm_walk

            # Update output dict (best path for this walk/run category)
            existing = best.get(key)
            if existing is None or _is_better_output(hm, psr, existing[1], existing[2]):
                best[key] = (new_mp, hm, psr, path)

            # Re-explore if cheaper MP or more hexes (multi-objective gate)
            prev_min = min_mp_d.get(key)
            prev_max = max_hm_d.get(key)
            should_explore = False
            if prev_min is None or new_mp < prev_min:
                min_mp_d[key] = new_mp
                should_explore = True
            if prev_max is None or hm > prev_max:
                max_hm_d[key] = hm
                should_explore = True
            if should_explore:
                queue.append((cx, cy, new_facing, new_mp, hm, psr, path, run_blocked))

        # --- FORWARD transition (move in facing direction) ---
        nx, ny = board.neighbor_table[cx][cy][cf]
        if nx < 0:
            continue

        # Can't enter enemy-occupied hex (MoveStep.java:3396-3401)
        if blocked_hex is not None and (nx, ny) == blocked_hex:
            continue

        # Can't enter bridge that would collapse under unit weight
        if (unit_tonnage > 0 and board._bridge_cf[nx][ny] > 0
                and unit_tonnage > board._bridge_cf[nx][ny]):
            continue

        # Can't enter building that would collapse under unit weight
        if (unit_tonnage > 0 and board._bldg_cf[nx][ny] > 0
                and unit_tonnage > board._bldg_cf[nx][ny]):
            continue

        cost = board.mp_cost_table[cx][cy][cf]
        if cost < 0:
            continue  # Impassable or OOB

        # Water entry: block running (MoveStep.java:658-691)
        new_run_blocked = run_blocked or board._depth[nx][ny] > 0
        new_eff_run = walk_mp if new_run_blocked else run_mp

        new_mp = mp + cost
        if new_mp > new_eff_run:
            continue

        new_psr = psr
        # Note: elevation changes ≥2 do NOT trigger PSR unless the hex has
        # cliff terrain (Terrains.CLIFF_TOP).  None of the currently supported
        # boards have cliff terrain, so no elevation PSR is applied here.
        # Java ref: SharedUtility.doPSRCheck() → hasCliffTopTowards().
        # Water PSR (Entity.checkWaterMove)
        dest_depth = board._depth[nx][ny]
        if dest_depth > 0:
            water_tn = piloting + water_psr_modifier(dest_depth)
            new_psr *= _PSR_PROBS.get(water_tn, 0.0)

        # Building entry PSR (Entity.rollMovementInBuilding)
        if board._bldg_cf[nx][ny] > 0 and board._bldg_type[nx][ny] > 0:
            bldg_mod = building_type_psr_modifier(board._bldg_type[nx][ny])
            bldg_mod += building_distance_psr_modifier(hm + 1)
            bldg_tn = piloting + bldg_mod
            new_psr *= _PSR_PROBS.get(bldg_tn, 0.0)

        new_path = path + ((nx, ny),)
        new_hm = hm + 1
        key = (nx, ny, cf)  # After FORWARD, facing stays the same
        is_run = new_mp > walk_mp
        best = best_run if is_run else best_walk
        min_mp_d = min_mp_run if is_run else min_mp_walk
        max_hm_d = max_hm_run if is_run else max_hm_walk

        # Update output dict (best path for this walk/run category)
        existing = best.get(key)
        if existing is None or _is_better_output(new_hm, new_psr, existing[1], existing[2]):
            best[key] = (new_mp, new_hm, new_psr, new_path)

        # Re-explore if cheaper MP or more hexes (multi-objective gate)
        prev_min = min_mp_d.get(key)
        prev_max = max_hm_d.get(key)
        should_explore = False
        if prev_min is None or new_mp < prev_min:
            min_mp_d[key] = new_mp
            should_explore = True
        if prev_max is None or new_hm > prev_max:
            max_hm_d[key] = new_hm
            should_explore = True
        if should_explore:
            queue.append((nx, ny, cf, new_mp, new_hm, new_psr, new_path, new_run_blocked))

    return best_walk, best_run


# ---------------------------------------------------------------------------
# Deque-based relaxation pathfinder (Java LongestPathFinder port)
# ---------------------------------------------------------------------------

def _candidate_is_worse(deque: list[tuple[int, int, float]],
                        cand_mp: int, cand_hm: int) -> bool:
    """Check if candidate should be rejected from a node's Pareto deque.

    Faithful translation of Java's ``candidateIsWorseThanTopOfStack``.
    The deque is sorted by mp ascending; each entry has strictly more hexes
    than all prior entries.  We compare against the *last* entry (highest mp
    and highest hexes).

    The FIFO counter in the heap tuple ensures that equal ``(mpUsed, -hexesMoved)``
    entries are popped in insertion order, approximating Java's PriorityQueue
    binary-heap behavior (approximately FIFO for comparator-equal entries).

    Simplified vs Java: no prone/hull-down comparison (handled externally),
    no waypoint logic, no forward/backward preservation (separate passes).
    """
    if not deque:
        return False

    top_mp, top_hm, _top_psr = deque[-1]

    # PQ ordering guarantees top_mp <= cand_mp; if violated, reject
    if top_mp > cand_mp:
        return True

    # Top already reached more hexes at same-or-lower MP
    if top_hm > cand_hm:
        return True

    # Same hexes — reject (no forward/backward distinction within a pass)
    if top_hm == cand_hm:
        return True

    # top_hm < cand_hm: candidate went farther.
    # Accept only if candidate used strictly MORE mp (extends Pareto frontier).
    # If same mp, this shouldn't happen (PQ processes equal-mp in hex order)
    # but reject to be safe.
    return top_mp == cand_mp


def _facing_bfs_deque(board: Board, start_x: int, start_y: int,
                      start_facing: int,
                      walk_mp: int, run_mp: int, piloting: int,
                      free_turns: bool = False,
                      backward: bool = False,
                      start_facings: list[int] | None = None,
                      blocked_hex: tuple[int, int] | None = None,
                      has_just_stood: bool = False,
                      unit_tonnage: int = 0,
                      ) -> tuple[dict, dict]:
    """Deque-relaxation pathfinder matching Java's LongestPathFinder.

    Returns ``(best_walk, best_run)`` dicts mapping
    ``(x, y, facing) -> (mp_used, hexes_moved, psr_prob)``.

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
    """
    turn_cost = 0 if free_turns else 1

    # Backward movement prohibits running in Java (BackwardStep.java)
    eff_run_mp = walk_mp if backward else run_mp

    # Output dicts (best path per walk/run, using isBetterPath criterion)
    # Values: (mp, hexes_moved, psr, path) where path is tuple of (x,y) hexes entered
    best_walk: dict[tuple[int, int, int], tuple[int, int, float, tuple]] = {}
    best_run: dict[tuple[int, int, int], tuple[int, int, float, tuple]] = {}

    # Per-node Pareto deques: (x,y,facing) -> list[(mp, hm, psr)]
    # Sorted by mp ascending; each entry has strictly more hm than prior.
    node_deques: dict[tuple[int, int, int], list[tuple[int, int, float]]] = {}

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
    # Heap entries: (mp, -hm, seq, cx, cy, cf, psr, step_type, consec, path, run_blocked)
    heap: list = []
    for sf in facings:
        heap.append((0, 0, seq, start_x, start_y, sf, 1.0, initial_step, 0, (), False))
        seq += 1
    heapq.heapify(heap)

    while heap:
        mp, neg_hm, _seq, cx, cy, cf, psr, last_step, consec, path, run_blocked = heapq.heappop(heap)
        hm = -neg_hm
        key = (cx, cy, cf)

        # --- Lazy relaxation: relax the popped candidate against its node ---
        # Matches Java's AbstractPathFinder.run() which calls
        # edgeRelaxer.doRelax(cost, e, comparator) at pop time.
        dq = node_deques.get(key)
        if dq is None:
            node_deques[key] = [(mp, hm, psr)]
        elif _candidate_is_worse(dq, mp, hm):
            continue  # Rejected — skip neighbor generation
        else:
            dq.append((mp, hm, psr))

        # Update output dicts
        is_run = mp > walk_mp
        best = best_run if is_run else best_walk
        existing = best.get(key)
        if existing is None or _is_better_output(hm, psr,
                                                 existing[1], existing[2]):
            best[key] = (mp, hm, psr, path)

        # --- Generate neighbor candidates and push unconditionally ---
        # Matches Java: accepted path generates neighbors, all pushed to queue.

        # Determine if this step is in the "just stood" phase.
        # hasJustStood is true for GET_UP and propagates through turns,
        # cleared by the first FORWARD step.
        is_js = last_step in (_STEP_JS_TURN_LEFT, _STEP_JS_TURN_RIGHT)
        # The initial seed (FORWARD after has_just_stood) also has hasJustStood
        is_js = is_js or (has_just_stood and last_step == _STEP_FORWARD
                          and hm == 0 and cx == start_x and cy == start_y)

        # Map JS turn types to their base direction for turn constraints
        if last_step == _STEP_JS_TURN_LEFT:
            eff_last = _STEP_TURN_LEFT
        elif last_step == _STEP_JS_TURN_RIGHT:
            eff_last = _STEP_TURN_RIGHT
        else:
            eff_last = last_step

        # Effective run MP: capped at walk_mp if path entered water
        eff_run_mp_cur = walk_mp if run_blocked else eff_run_mp

        # TURN_RIGHT (facing + 1)
        if eff_last != _STEP_TURN_LEFT and not (
            eff_last == _STEP_TURN_RIGHT and consec >= _MAX_CONSEC_TURNS
        ):
            # In "just stood" phase, turns are free (0 MP)
            actual_turn_cost = 0 if is_js else turn_cost
            new_mp_t = mp + actual_turn_cost
            if new_mp_t <= eff_run_mp_cur:
                new_consec = (consec + 1) if eff_last == _STEP_TURN_RIGHT else 1
                step_type = _STEP_JS_TURN_RIGHT if is_js else _STEP_TURN_RIGHT
                seq += 1
                heapq.heappush(heap, (
                    new_mp_t, -hm, seq, cx, cy, (cf + 1) % 6, psr,
                    step_type, new_consec, path, run_blocked,
                ))

        # TURN_LEFT (facing - 1 = facing + 5)
        if eff_last != _STEP_TURN_RIGHT and not (
            eff_last == _STEP_TURN_LEFT and consec >= _MAX_CONSEC_TURNS
        ):
            actual_turn_cost = 0 if is_js else turn_cost
            new_mp_t = mp + actual_turn_cost
            if new_mp_t <= eff_run_mp_cur:
                new_consec = (consec + 1) if eff_last == _STEP_TURN_LEFT else 1
                step_type = _STEP_JS_TURN_LEFT if is_js else _STEP_TURN_LEFT
                seq += 1
                heapq.heappush(heap, (
                    new_mp_t, -hm, seq, cx, cy, (cf + 5) % 6, psr,
                    step_type, new_consec, path, run_blocked,
                ))

        # FORWARD / BACKWARD movement (clears hasJustStood)
        move_dir = (cf + 3) % 6 if backward else cf
        nx, ny = board.neighbor_table[cx][cy][move_dir]

        if nx >= 0:
            if blocked_hex is not None and (nx, ny) == blocked_hex:
                pass  # skip — can't enter enemy-occupied hex (MoveStep:3396)
            elif (unit_tonnage > 0 and board._bridge_cf[nx][ny] > 0
                  and unit_tonnage > board._bridge_cf[nx][ny]):
                pass  # skip — bridge would collapse under unit weight
            elif (unit_tonnage > 0 and board._bldg_cf[nx][ny] > 0
                  and unit_tonnage > board._bldg_cf[nx][ny]):
                pass  # skip — building would collapse under unit weight
            elif backward and board.elev_diff_table[cx][cy][move_dir] != 0:
                pass  # skip — backward movement impossible across elevation change
            else:
                cost = board.mp_cost_table[cx][cy][move_dir]
                if cost >= 0:
                    # Water entry blocks running (MoveStep.java:658-691)
                    new_run_blocked = run_blocked or board._depth[nx][ny] > 0
                    new_eff_run = walk_mp if new_run_blocked else eff_run_mp
                    new_mp_f = mp + cost
                    if new_mp_f <= new_eff_run:
                        new_psr = psr
                        # No elevation PSR — only cliff terrain triggers PSR
                        # (see BFS comment above).
                        # Water PSR (Entity.checkWaterMove)
                        dest_depth = board._depth[nx][ny]
                        if dest_depth > 0:
                            water_tn = piloting + water_psr_modifier(dest_depth)
                            new_psr *= _PSR_PROBS.get(water_tn, 0.0)
                        # Building entry PSR (Entity.rollMovementInBuilding)
                        if (board._bldg_cf[nx][ny] > 0
                                and board._bldg_type[nx][ny] > 0):
                            bldg_mod = building_type_psr_modifier(
                                board._bldg_type[nx][ny])
                            bldg_mod += building_distance_psr_modifier(hm + 1)
                            bldg_tn = piloting + bldg_mod
                            new_psr *= _PSR_PROBS.get(bldg_tn, 0.0)
                        new_path = path + ((nx, ny),)
                        seq += 1
                        heapq.heappush(heap, (
                            new_mp_f, -(hm + 1), seq, nx, ny, cf, new_psr,
                            _STEP_FORWARD, 0, new_path, new_run_blocked,
                        ))

    return best_walk, best_run


def _partition_run_sprint(best_run: dict, actual_run_mp: int
                          ) -> tuple[dict, dict]:
    """Split pathfinder's best_run into actual run and sprint tiers.

    The pathfinder was called with sprint_mp as its run_mp budget, so
    best_run contains both run-tier and sprint-tier moves.  Partition
    them based on whether mp_used exceeds the actual run_mp.
    """
    run_dict: dict = {}
    sprint_dict: dict = {}
    for key, data in best_run.items():
        if data[0] <= actual_run_mp:
            run_dict[key] = data
        else:
            sprint_dict[key] = data
    return run_dict, sprint_dict


def _emit_walk_run(moves: list[dict], key: tuple[int, int, int],
                   walk_data: tuple | None, run_data: tuple | None,
                   sprint_data: tuple | None = None) -> None:
    """Append walk, run, and/or sprint move dicts, applying run/sprint-only-if-more-hexes filter."""
    x, y, f = key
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
                       "path": walk_data[3]})
    if run_data:
        moves.append({"dest_x": x, "dest_y": y, "facing": f, "mp_used": run_data[0],
                       "hexes_moved": run_data[1], "success_probability": run_data[2],
                       "path": run_data[3]})
    if sprint_data:
        moves.append({"dest_x": x, "dest_y": y, "facing": f, "mp_used": sprint_data[0],
                       "hexes_moved": sprint_data[1], "success_probability": sprint_data[2],
                       "path": sprint_data[3], "is_sprint": True})


def _enumerate_standing_moves(unit: Unit, board: Board,
                              algorithm: str = "bfs",
                              enemy_xy: tuple[int, int] | None = None,
                              sprint_mp: int | None = None,
                              ) -> list[dict]:
    """Enumerate moves for a standing mech using facing-aware BFS."""
    walk_mp = unit.walk_mp
    run_mp = unit.run_mp
    # When sprint enabled, pass sprint_mp as run budget to pathfinder,
    # then post-partition results into run vs sprint tiers.
    pathfinder_run_mp = sprint_mp if sprint_mp is not None else run_mp

    if walk_mp <= 0:
        return _stand_still_moves(unit)

    tonnage = unit.template.tonnage
    if algorithm == "deque":
        fwd_w, fwd_r = _facing_bfs_deque(
            board, unit.x, unit.y, unit.facing,
            walk_mp, pathfinder_run_mp, unit.template.piloting,
            backward=False, blocked_hex=enemy_xy,
            unit_tonnage=tonnage,
        )
        bwd_w, bwd_r = _facing_bfs_deque(
            board, unit.x, unit.y, unit.facing,
            walk_mp, pathfinder_run_mp, unit.template.piloting,
            backward=True, blocked_hex=enemy_xy,
            unit_tonnage=tonnage,
        )
        if sprint_mp is not None:
            fwd_r, fwd_s = _partition_run_sprint(fwd_r, run_mp)
            bwd_r, bwd_s = _partition_run_sprint(bwd_r, run_mp)
        else:
            fwd_s = {}
            bwd_s = {}
        return _build_moves_deque(unit, fwd_w, fwd_r, bwd_w, bwd_r,
                                  fwd_s=fwd_s, bwd_s=bwd_s)

    best_walk, best_run = _facing_bfs(
        board, unit.x, unit.y, unit.facing,
        walk_mp, pathfinder_run_mp, unit.template.piloting,
        blocked_hex=enemy_xy,
        unit_tonnage=tonnage,
    )
    if sprint_mp is not None:
        best_run, best_sprint = _partition_run_sprint(best_run, run_mp)
    else:
        best_sprint = {}

    # Build move dicts
    moves: list[dict] = []

    # Standing still at current position (original facing only, matching Java's
    # empty MovePath which preserves entity facing)
    moves.append({"dest_x": unit.x, "dest_y": unit.y, "facing": unit.facing, "mp_used": 0,
                   "hexes_moved": 0, "success_probability": 1.0, "path": ()})

    # Collect all reachable (x, y, facing) with walk/run/sprint dedup
    all_keys = set(best_walk.keys()) | set(best_run.keys()) | set(best_sprint.keys())

    for key in sorted(all_keys):
        x, y, f = key
        if x == unit.x and y == unit.y:
            # Standing-still moves already added above; but facing changes
            # at the start hex with mp > 0 are valid moves too
            walk_data = best_walk.get(key)
            if walk_data and walk_data[0] > 0:
                moves.append({"dest_x": x, "dest_y": y, "facing": f, "mp_used": walk_data[0],
                               "hexes_moved": walk_data[1], "success_probability": walk_data[2],
                               "path": walk_data[3]})
            # Run data at start hex unlikely but handle it
            run_data = best_run.get(key)
            if run_data and run_data[0] > 0:
                walk_hm = walk_data[1] if walk_data else -1
                if run_data[1] > walk_hm:
                    moves.append({"dest_x": x, "dest_y": y, "facing": f, "mp_used": run_data[0],
                                   "hexes_moved": run_data[1], "success_probability": run_data[2],
                                   "path": run_data[3]})
            continue

        walk_data = best_walk.get(key)
        run_data = best_run.get(key)
        sprint_data = best_sprint.get(key)

        # Skip run if it doesn't provide more hexes than walk
        if walk_data and run_data:
            if run_data[1] <= walk_data[1]:
                run_data = None

        # Skip sprint if it doesn't provide more hexes than best of walk/run
        if sprint_data:
            best_hm = max((walk_data[1] if walk_data else -1),
                          (run_data[1] if run_data else -1))
            if sprint_data[1] <= best_hm:
                sprint_data = None

        if walk_data:
            moves.append({"dest_x": x, "dest_y": y, "facing": f, "mp_used": walk_data[0],
                           "hexes_moved": walk_data[1], "success_probability": walk_data[2],
                           "path": walk_data[3]})
        if run_data:
            moves.append({"dest_x": x, "dest_y": y, "facing": f, "mp_used": run_data[0],
                           "hexes_moved": run_data[1], "success_probability": run_data[2],
                           "path": run_data[3]})
        if sprint_data:
            moves.append({"dest_x": x, "dest_y": y, "facing": f, "mp_used": sprint_data[0],
                           "hexes_moved": sprint_data[1], "success_probability": sprint_data[2],
                           "path": sprint_data[3], "is_sprint": True})

    return moves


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
        _emit_walk_run(moves, key, fw, fr, sprint_data=fs)
        _emit_walk_run(moves, key, bw, br, sprint_data=bs)

    return moves


def _enumerate_jump_moves(unit: Unit, board: Board,
                          enemy_xy: tuple[int, int] | None = None,
                          ) -> list[dict]:
    """Enumerate jump moves for a unit with jump jets.

    Jump movement ignores terrain costs — each hex costs 1 MP regardless of
    terrain.  The unit can land on any hex within jump_mp hex distance, choosing
    any facing.  Intervening terrain is irrelevant (the unit flies over it).

    Returns move dicts with ``"is_jump": True`` flag.  These are appended to
    walk/run moves in ``enumerate_moves()`` — no dedup against walk/run since
    jump has different movement type (different heat, different to-hit modifier).

    Matches Java's jump move enumeration: any hex within getJumpMPWithTerrain()
    range, any facing, 1 MP per hex distance.

    PSR on landing: damage-induced PSR (Java's ``checkLandingWithDamage``) and
    water landing PSR (Java's ``checkWaterMove``).  Both are included in
    ``success_probability`` for PSR fall tolerance filtering, matching Java's
    ``SharedUtility.doPSRCheck()`` which includes both checks.
    """
    jump_mp = unit.jump_mp
    if jump_mp <= 0:
        return []

    sx, sy = unit.x, unit.y
    piloting = unit.template.piloting
    cockpit_mod = unit.template.cockpit_modifier
    moves: list[dict] = []

    # Base piloting target including all entity bonuses (gyro/hip/leg damage).
    # Used for both damage-induced and water PSR target computation.
    base_piloting_target = piloting + cockpit_mod + unit.gyro_hits * 3
    for i in range(2):
        if unit.hip_hits[i]:
            base_piloting_target += 2
        base_piloting_target += unit.leg_actuator_hits[i]

    has_damage = (unit.gyro_hits > 0
                  or any(unit.hip_hits)
                  or any(h > 0 for h in unit.leg_actuator_hits))

    # Enumerate all hexes within jump_mp range
    for x in range(board.width):
        for y in range(board.height):
            dist = hex_distance(sx, sy, x, y)
            if dist == 0 or dist > jump_mp:
                continue
            # Cannot land on enemy hex
            if enemy_xy is not None and (x, y) == enemy_xy:
                continue

            # Damage-induced landing PSR with terrain modifier
            if has_damage:
                t_mod = terrain_psr_modifier(board, x, y)
                damage_prob = _PSR_PROBS.get(base_piloting_target + t_mod, 0.0)
            else:
                damage_prob = 1.0

            # Water landing PSR (Java MovePathHandler.java:804-858)
            dest_depth = board._depth[x][y]
            if dest_depth > 0:
                water_target = base_piloting_target + water_psr_modifier(dest_depth)
                water_prob = _PSR_PROBS.get(water_target, 0.0)
            else:
                water_prob = 1.0

            success_probability = damage_prob * water_prob

            for facing in range(6):
                moves.append({
                    "dest_x": x,
                    "dest_y": y,
                    "facing": facing,
                    "mp_used": dist,
                    "hexes_moved": dist,
                    "success_probability": success_probability,
                    "path": ((sx, sy), (x, y)),
                    "is_jump": True,
                })

    return moves


def _enumerate_prone_moves(unit: Unit, board: Board,
                           algorithm: str = "bfs",
                           enemy_xy: tuple[int, int] | None = None,
                           ) -> list[dict]:
    """Enumerate moves for a prone mech."""
    moves: list[dict] = []

    # Stay prone (stand still) — original facing only, matching Java's empty MovePath
    moves.append({"dest_x": unit.x, "dest_y": unit.y, "facing": unit.facing, "mp_used": 0,
                   "hexes_moved": 0, "success_probability": 1.0, "path": ()})

    # GET_UP costs 2 MP (or 1 if run_mp == 1), matching Java's GetUpStep.java
    stand_cost = 1 if unit.run_mp == 1 else 2
    remaining_walk = unit.walk_mp - stand_cost

    if remaining_walk < 0:
        return moves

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
        return moves

    # Prone pathfinding matching Java's hasJustStood behavior:
    # After GET_UP, turns are free until the first FORWARD step.
    # Java starts from ONE facing (the entity's current facing) and lets the
    # free-turn chain explore other facings organically, with proper turn
    # constraints (no opposite turn, max 3 consecutive).  The "deque"
    # algorithm uses has_just_stood=True to model this; the "bfs" algorithm
    # seeds all 6 facings (faster approximation, ~97% match).
    all_facings = list(range(6))

    tonnage = unit.template.tonnage
    if algorithm == "deque":
        fwd_w, fwd_r = _facing_bfs_deque(
            board, unit.x, unit.y, unit.facing,
            remaining_walk, eff_run_mp, unit.template.piloting,
            free_turns=False, backward=False,
            blocked_hex=enemy_xy, has_just_stood=True,
            unit_tonnage=tonnage,
        )
        bwd_w, bwd_r = _facing_bfs_deque(
            board, unit.x, unit.y, unit.facing,
            remaining_walk, eff_run_mp, unit.template.piloting,
            free_turns=False, backward=True,
            blocked_hex=enemy_xy, has_just_stood=True,
            unit_tonnage=tonnage,
        )
        return _build_prone_moves_deque(
            unit, stand_cost, fwd_w, fwd_r, bwd_w, bwd_r, moves)

    best_walk, best_run = _facing_bfs(
        board, unit.x, unit.y, unit.facing,
        remaining_walk, eff_run_mp,
        unit.template.piloting,
        free_turns=False, start_facings=all_facings,
        blocked_hex=enemy_xy,
        unit_tonnage=tonnage,
    )

    all_keys = set(best_walk.keys()) | set(best_run.keys())

    for key in sorted(all_keys):
        x, y, f = key
        walk_data = best_walk.get(key)
        run_data = best_run.get(key)

        if walk_data and run_data and run_data[1] <= walk_data[1]:
            run_data = None

        if walk_data:
            total_mp = walk_data[0] + stand_cost
            # Skip if this duplicates the stay-prone move (0 MP at start hex)
            if not (x == unit.x and y == unit.y and total_mp == 0):
                moves.append({
                    "dest_x": x, "dest_y": y, "facing": f,
                    "mp_used": total_mp,
                    "hexes_moved": walk_data[1], "success_probability": walk_data[2],
                    "path": walk_data[3],
                })
        if run_data:
            total_mp = run_data[0] + stand_cost
            moves.append({
                "dest_x": x, "dest_y": y, "facing": f,
                "mp_used": total_mp,
                "hexes_moved": run_data[1], "success_probability": run_data[2],
                "path": run_data[3],
            })

    return moves


def _build_prone_moves_deque(unit: Unit, stand_cost: int,
                             fwd_w: dict, fwd_r: dict,
                             bwd_w: dict, bwd_r: dict,
                             moves: list[dict]) -> list[dict]:
    """Build prone move list from deque results, keeping fwd/bwd separate."""
    sx, sy = unit.x, unit.y

    all_keys = set(fwd_w) | set(fwd_r) | set(bwd_w) | set(bwd_r)

    for key in sorted(all_keys):
        x, y, f = key

        for w, r in [(fwd_w.get(key), fwd_r.get(key)),
                      (bwd_w.get(key), bwd_r.get(key))]:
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
                        "path": w[3],
                    })
            if r:
                total_mp = r[0] + stand_cost
                moves.append({
                    "dest_x": x, "dest_y": y, "facing": f,
                    "mp_used": total_mp,
                    "hexes_moved": r[1], "success_probability": r[2],
                    "path": r[3],
                })

    return moves


def _stand_still_moves(unit: Unit) -> list[dict]:
    return [
        {"dest_x": unit.x, "dest_y": unit.y, "facing": unit.facing, "mp_used": 0,
         "hexes_moved": 0, "success_probability": 1.0, "path": (), "index": 0}
    ]
