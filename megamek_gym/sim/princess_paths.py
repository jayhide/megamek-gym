"""Princess's candidate paths: Java's own enumeration, not the RL move list.

Java's Princess does not rank the RL bridge's legal-move list. Her paths come
from ``PathEnumerator.recalculateMovesForWorker`` (non-aero branch):

* a forward ``LongestPathFinder`` pass at run MP and a backward pass at
  **walk** MP, each read back with ``getLongestComputedPaths()``: the *last*
  path of every node's deque — one path per hex and keyed facing, the one
  with the most hexes moved (so usually the run path: there is no walk
  variant of a node a longer path reaches, and the empty stand-still path is
  there only when nothing longer comes back to her start node);
* jump paths (``ShortestPathFinder`` one-to-all from ``START_JUMP``);
* then ``isMoveLegal()`` and stacking — applied to that one path per node, so
  a node whose longest path is illegal (run-prohibited after water, beyond
  walk MP) is gone, shorter legal paths to it or not.

``PathRanker.validatePaths`` then drops, before ranking (``validate_paths``):

* ``validRange``: with the closest enemy inside her maximum weapon range at
  the start, every path that ends out of range; otherwise every path that
  ends further from it than she starts;
* paths over a building or bridge that would collapse
  (``will_building_collapse``: every step's hex, her weight + 10 and the
  weight of every other unit in the building; the RL
  list's own filter is ``movement._will_building_collapse``);
* paths whose piloting rolls succeed with less than her fall tolerance,
  ``fallShameIndex / 20 + 0.5`` = **0.75** at the default index 5 (the RL
  list: 0.3). Java's success probability (``SharedUtility.getPSRList``) holds
  every roll the path triggers, the skid roll of running and turning on
  pavement among them (``Entity.checkSkid``, SharedUtility.java:312;
  ``movement.skid_checks`` since 2026-11-28). Upstream forgives most of a
  water-entry roll's failure chance there (``water_entry_odds``, T-334): the
  same probability feeds her fall term.

If no path passes, Java ranks her long-range list as it is
(``getMovePathsAndSetNecessaryTargets(mover, true)``, PathRanker.java:271-273),
and so does the sim (``princess_longrange.ranked_list``, which also holds the
``MoveToContact`` switch; called by ``Game._opponent_moves``).

The RL unit's legal moves (``movement.enumerate_moves``) are a different
list (``RLBotClient.enumerateLegalMoves``: walk and run per end state and
pass, every deque entry, fall tolerance 0.3) and stay as they are.

Pinned per decision on the real Princess's lists (bridge dump
``rl.debug.paths``; ``tests/test_princess_candidates.py``).
"""
from __future__ import annotations

from megamek_gym.sim import movement
from megamek_gym.sim.board import Board
from megamek_gym.sim.movement import (
    _board_move_sets, _enumerate_jump_moves, _java_node_order, _java_pq_pop, _java_pq_push,
    _facing_bfs_deque, _NO_WATER_ROLL, _PSR_PROBS, _SkidFactors, _stand_still_moves,
    _is_inside, _runs_onto_bridge_off_pavement, _search_blocked_ok, run_damage_probability,
    stacking_allowed, stacking_occupant, jump_water_psr_modifier,
)
from megamek_gym.sim.unit import Unit

FALL_TOLERANCE = 0.75   # Princess.java: getFallShameIndex() / 20d + 0.50d, index 5

# Upstream's water-entry forgiveness (T-334, PathRanker.java:80-88)
WATER_FALL_FORGIVENESS_DEPTH_1 = 0.95
WATER_FALL_FORGIVENESS_PER_DEPTH = 0.20
WATER_FALL_FORGIVENESS_FLOOR = 0.30


def water_fall_forgiveness(depth: int) -> float:
    """``PathRanker.waterFallForgiveness`` (PathRanker.java:622-626): the
    share of a failed water-entry roll counted as no fall, 0.95 at depth 1,
    0.20 less per level below, never under 0.30."""
    forgiveness = WATER_FALL_FORGIVENESS_DEPTH_1 - (max(0, depth - 1) * WATER_FALL_FORGIVENESS_PER_DEPTH)
    return max(WATER_FALL_FORGIVENESS_FLOOR, forgiveness)


def water_entry_odds(odds: float, depth: int) -> float:
    """A water-entry roll's factor in her path success probability (T-334):
    ``odds += (1.0 - odds) * forgiveness`` for every roll whose description
    holds "entering depth N" (``Entity.checkWaterMove``'s walking / running
    roll, Entity.java:9692; PathRanker.java:576-584). A jump landing's roll
    reads "jumping into depth N water" (:9675) and is not forgiven
    (``_climb_off_landings``, ``movement._enumerate_jump_moves``).
    ``tests/sim_validation/pre_merge.py`` replaces it (``water``) for the
    records of the pre-merge Java, which had no forgiveness."""
    return odds + (1.0 - odds) * water_fall_forgiveness(depth)


def _forgiven_water_psr(path, board: Board, piloting: int) -> float:
    """The success probability of a ground path's water-entry rolls as her
    ranker counts them: the search's product (``movement._step_target``: one
    roll per hex entered in water off a bridge deck, in path order, from
    1.0), each factor forgiven (``water_entry_odds``)."""
    depth, probs = board._depth, _PSR_PROBS
    p = 1.0
    for x, y in path:
        d = depth[x][y]
        if d > 0 and not board.on_bridge_deck(x, y):
            p = p * water_entry_odds(probs.get(piloting + movement.water_psr_modifier(d), 0.0), d)
    return p


def water_roll_piloting(unit: Unit) -> int:
    """The base the water-entry rolls of her paths' success probability are
    counted from: her base piloting target, or ``movement._NO_WATER_ROLL``
    (no roll) while she lies prone. Java's path success probability
    (``PathRanker.getMovePathSuccessProbability`` -> ``SharedUtility
    .getPSRList``) asks ``Entity.checkWaterMove(step, ...)`` for each step,
    which needs ``canFall()`` (Entity.java:8598-8617), false while the unit is
    prone (Mek.java:1365-1367); the entity her ranker reads is the unmoved
    one, so a prone start has no water-entry roll on any path of the list,
    also after its ``GET_UP``. The RL list's rule of 2026-11-29
    (``movement._NO_WATER_ROLL``; ``tests/test_legal_list_fixes.py``
    ``TestProneWaterRoll``). Her unit paths (``_longest_paths``) and her
    long-range paths (``princess_longrange._water_psr``) read it; a jump's
    landing keeps its roll (the two-argument ``checkWaterMove``)."""
    return _NO_WATER_ROLL if unit.prone else unit.base_piloting_target()


def _ground_start(board: Board, x: int, y: int) -> bool:
    """Whether a path from (x, y) starts at elevation 0 on plain ground -- no
    building, bridge or water -- so that Java's search takes its building steps
    by the floor rule (``movement._building_step_table``, T-454). A start on
    a roof, a bridge or in water keeps the board's own step rule: from a roof
    that is Java's search pop for pop (``[rl-search]`` traces,
    docs/experiments/2026-12-16-building-start-replay-seating.md); a unit
    inside a building never reaches this search (``_inside_paths``)."""
    return (board._bldg_cf[x][y] <= 0 and board._bridge_cf[x][y] <= 0
            and board._depth[x][y] <= 0)


def _longest_paths(unit: Unit, board: Board, enemy_xy, backward: bool,
                   stand_cost: int = 0, ends_only: bool = False, occupant=None) -> list:
    """One pass of ``PathEnumerator.computeLongestPaths``: the last path of each
    Java node's deque, if legal. *stand_cost* > 0: a prone unit, whose paths
    start with the get-up step (free turns until the first hex step).

    *ends_only*: the same paths as ``(x, y, facing, mp_used)`` tuples in no
    particular order -- no success probability (skid factors), no move dicts,
    no Java node order (``candidate_end_states``). *occupant*: the enemy on
    *enemy_xy* when it is inside a building (``movement.stacking_occupant``)."""
    walk_mp = unit.walk_mp - stand_cost
    run_mp = unit.run_mp - stand_cost
    if (walk_mp if backward else run_mp) < 0:
        return []       # the get-up step alone is over the pass's MP limit
    walk_mp = max(0, walk_mp)
    accepted: dict = {}
    # the water-entry rolls' base (none for a prone start); the skid checks
    # below read her piloting
    _facing_bfs_deque(board, unit.x, unit.y, unit.facing, walk_mp, max(walk_mp, run_mp),
                      water_roll_piloting(unit), backward=backward, blocked_hex=enemy_xy,
                      has_just_stood=stand_cost > 0, java_search=True, accepted_out=accepted,
                      prone_stand_cost=stand_cost,
                      blocked_ok=_search_blocked_ok(unit, board, enemy_xy, occupant),
                      java_bsteps=_ground_start(board, unit.x, unit.y))
    sx, sy, sf = unit.x, unit.y, unit.facing
    first_cost = None
    fx, _fy = board.neighbor_table[sx][sy][sf]
    if fx >= 0 and not stand_cost:
        first_cost = board.mp_cost_table[sx][sy][sf]
    # intact bridges over water whose deck a run may enter only as a pavement
    # step (the bridge-run rule of the loop below; empty on most boards)
    bridges = _board_move_sets(board)[3] if not backward else ()
    just_stood = stand_cost > 0
    if ends_only:
        ends = []
        for node in accepted.values():
            x, y, f, mp, _hm, _psr, path, bmask, run_blocked = node[-1]
            if run_blocked == 2:
                continue        # an illegal climb (the loop below)
            if (run_blocked and mp > walk_mp
                    and not (len(path) == 1 and f == sf and bmask == 0 and mp == first_cost)):
                continue        # the legality rule of the loop below
            if (bridges and mp > walk_mp and not bridges.isdisjoint(path)
                    and _runs_onto_bridge_off_pavement(board, bridges, sx, sy, sf, path,
                                                       walk_mp, just_stood)):
                continue        # the bridge-run rule of the loop below
            ends.append((x, y, f, mp + stand_cost))
        return ends
    bfs_pass = "backward" if backward else "forward"
    out = []
    skid = paved = None
    piloting = water_roll_piloting(unit)
    for jkey in _java_node_order(accepted):
        x, y, f, mp, hm, psr, path, bmask, run_blocked = accepted[jkey][-1]
        if run_blocked == 2:
            # a climb of more than 2 levels onto a roof: searched, taking its
            # node, and illegal (MoveStep MOVE_ILLEGAL; PathEnumerator drops it)
            continue
        if run_blocked and mp > walk_mp:
            # MoveStep: a run-prohibited step beyond walk MP is illegal, but for
            # the path's first step when it is a forward step (the amnesty; not
            # for a unit that starts prone)
            if not (len(path) == 1 and f == sf and bmask == 0 and mp == first_cost):
                continue
        if (bridges and mp > walk_mp and not bridges.isdisjoint(path)
                and _runs_onto_bridge_off_pavement(board, bridges, sx, sy, sf, path,
                                                   walk_mp, just_stood)):
            # a run step onto a bridge deck over water off the bridge's exits
            # (not a pavement step) and not her first step: "can't run into
            # water" (MoveStep.isMovementPossible, MoveStep.java:4238-4247),
            # illegal with every step after it, so PathEnumerator's isMoveLegal
            # filter (PathEnumerator.java:414-421) drops the node whose longest
            # path this is -- after the search, which kept the path and let it
            # win the node. The RL list's rule (movement._search_outputs) applies
            # it before the choice; docs/experiments/2026-12-16-port-t601-bridges.md
            continue
        if psr != 1.0:
            # the search multiplies the raw water-entry odds; her ranker
            # forgives each (T-334; a path with none, or only certain ones, is 1.0)
            psr = _forgiven_water_psr(path, board, piloting)
        if mp > walk_mp and not backward and board.has_any_pavement:
            # a run: the skid checks of turning on pavement (movement.skid_checks;
            # PathRanker.getMovePathSuccessProbability reads SharedUtility.getPSRList),
            # memoised by path (movement._SkidFactors = skid_probability); a path
            # that neither starts in nor enters a paved hex has none
            if skid is None:
                # the board's cached paved set (movement._board_move_sets: the
                # hexes Board.has_pavement holds for, per terrain generation)
                paved = _board_move_sets(board)[1]
                skid = _SkidFactors(board, sx, sy, sf, unit.base_piloting_target(),
                                    stand_cost > 0, paved)
            if (sx, sy) in paved or not paved.isdisjoint(path):
                psr *= skid(path, bmask)
        out.append({"dest_x": x, "dest_y": y, "facing": f, "mp_used": mp + stand_cost,
                    "hexes_moved": hm, "success_probability": psr, "path": path,
                    "backward_mask": bmask, "bfs_pass": bfs_pass})
    return out


# AeroPathUtil.TURNS[1:]: the rotations PronePathFinder adds to the stay-prone
# path, as (turn steps, facing change)
_PRONE_ROTATIONS = ((1, 1), (2, 2), (3, 3), (2, 4), (1, 5))


def _prone_paths(unit: Unit, sprint: bool = False) -> list[dict]:
    """``PronePathFinder``: staying prone, and turning in the hex without
    standing (1 MP a hexside). The paths that are legal moves
    (PathEnumerator.java:325-332): within run MP — or, with the TacOps
    sprinting option on (*sprint*), within sprint MP: a turn past run MP is a
    ``MOVE_SPRINT`` step (MoveStep.java:2165-2186) and the path a sprint
    (``"is_sprint"``), lying down. Only a unit with fewer than 3 run MP has
    such a turn (a mek on one leg: walk 1, run 1, sprint 2)."""
    out = []
    top = max(unit.run_mp, unit.sprint_mp) if sprint else unit.run_mp
    for turns, df in ((0, 0),) + _PRONE_ROTATIONS:
        if turns > top:
            continue
        m = {"dest_x": unit.x, "dest_y": unit.y, "facing": (unit.facing + df) % 6,
             "mp_used": turns, "hexes_moved": 0, "success_probability": 1.0,
             "path": (), "prone": True}
        if turns > unit.run_mp:
            m["is_sprint"] = True
        out.append(m)
    return out


def candidate_paths(unit: Unit, board: Board, enemy: Unit | list[Unit] | None = None,
                    enemy_was: tuple[int, int] | None = None, sprint: bool = False) -> list[dict]:
    """The paths Java's ``PathEnumerator`` holds for a Princess unit (its
    ``getUnitPaths``), as move dicts of ``movement.enumerate_moves``' shape. A
    move with ``"prone": True`` ends prone (a prone unit that stays down).

    *enemy_was*: the hex the (single) enemy stood on when the round began, if
    it has moved since. Java computes every unit's paths when the movement
    phase begins and recomputes Princess's after an enemy move only if the
    enemy's new hex is one of her potential end hexes (``Precognition
    .markUnitAsDirty`` -> ``PathEnumerator.getEntitiesWithLocation``, which
    reads facings 0-4 only). Otherwise she ranks the paths found around the
    hex the enemy has left (``RoundPaths``).

    *sprint*: the TacOps sprinting option is on. The searches stay at run MP
    (PathEnumerator.java:289); only a prone unit's turns lying down can be
    sprints (``_prone_paths``).
    """
    if unit.destroyed or not unit.deployed:
        return []
    if unit.immobile:
        # shut down or an unconscious pilot (Entity.isImmobile): every step of
        # a move is illegal (MoveStep.java:3146), so she stands still
        return _stand_still_moves(unit)
    blocked, occupants = _blocked_hexes(enemy, board)
    enemy_xy = next(iter(blocked)) if len(blocked) == 1 else None
    occupant = _single_occupant(occupants, enemy_xy)
    if enemy_was is not None and enemy_xy is not None and enemy_was != enemy_xy:
        moves = RoundPaths(unit, board, enemy_was, sprint=sprint).after_enemy_move(enemy_xy, occupant)
    else:
        moves = _candidate_paths(unit, board, blocked, enemy_xy, occupants, sprint)
    for i, m in enumerate(moves):
        m["index"] = i
    return moves


def _blocked_hexes(enemy, board: Board) -> tuple[set, dict]:
    """The hexes of the deployed, living units of *enemy* (a unit, a list or
    None) and, per hex, their ``stacking_occupant`` values."""
    blocked: set[tuple[int, int]] = set()
    occupants: dict = {}
    if enemy is not None:
        for e in (enemy if isinstance(enemy, list) else [enemy]):
            if not e.destroyed and e.deployed:
                blocked.add((e.x, e.y))
                occupants.setdefault((e.x, e.y), []).append(
                    stacking_occupant(e, board) if board.has_any_building else None)
    return blocked, occupants


def _single_occupant(occupants: dict, enemy_xy):
    """The one unit's ``stacking_occupant`` on *enemy_xy* (None: none, or
    several units there)."""
    if enemy_xy is None:
        return None
    occ = occupants.get(enemy_xy, [None])
    return occ[0] if len(occ) == 1 else None


def _stacking_filter(items, unit: Unit, board: Board, blocked: set, occupants: dict,
                     xy, jumping):
    """*items* without those ending on a unit in *blocked* that the stacking
    rules refuse (``movement.stacking_allowed`` against every unit there;
    *xy(item)*: the end hex, *jumping(item)*: a jump)."""
    out = []
    for it in items:
        h = xy(it)
        if isinstance(it, dict) and "elevations" in it:
            out.append(it)          # a move from inside: checked with its steps' elevations
            continue
        if h not in blocked or all(
                stacking_allowed(board, unit, h[0], h[1], occ, jumping=jumping(it))
                for occ in occupants.get(h, [None])):
            out.append(it)
    return out


# kinds of an end state in candidate_end_states (the path-success cache's key
# classes of _candidate_paths)
_END_PRONE, _END_JUMP, _END_OTHER = 0, 1, 2


def candidate_end_states(unit: Unit, board: Board,
                         enemy: Unit | list[Unit] | None = None,
                         sprint: bool = False) -> set[tuple[int, int, int]]:
    """``{(dest_x, dest_y, facing)}`` of ``candidate_paths(unit, board, enemy)``
    (no *enemy_was*), without building the paths' move dicts, success
    probabilities (skid factors, run-damage roll, the probability cache) or
    Java's list order: what Princess reads of an unmoved enemy's paths
    (``PathEnumerator.getUnitPotentialLocations``; ``Game._princess_context``).
    Same enumeration and the same membership filters as ``_candidate_paths``
    (run-prohibited steps, destroyed gyro, stacking); pinned equal to
    ``candidate_paths`` in ``tests/test_princess_unmoved.py``."""
    if unit.destroyed or not unit.deployed:
        return set()
    if unit.immobile:
        return {(unit.x, unit.y, unit.facing)}
    blocked, occupants = _blocked_hexes(enemy, board)
    enemy_xy = next(iter(blocked)) if len(blocked) == 1 else None
    occupant = _single_occupant(occupants, enemy_xy)

    # (x, y, facing, mp_used, kind)
    ends: list[tuple] = []
    if board.has_any_building and _is_inside(unit, board):
        # inside a building: her paths from there, filtered as _candidate_paths
        # filters them (the moves carry the steps' elevations the end checks read)
        return {(m["dest_x"], m["dest_y"], m["facing"])
                for m in _candidate_paths(unit, board, blocked, enemy_xy, occupants, sprint)}
    elif unit.prone:
        stand_cost = 1 if unit.run_mp == 1 else 2
        if not _cannot_stand(unit):
            for backward in (False, True):
                ends += [e + (_END_OTHER,) for e in
                         _longest_paths(unit, board, enemy_xy, backward, stand_cost, ends_only=True,
                                        occupant=occupant)]
        ends += [(m["dest_x"], m["dest_y"], m["facing"], m["mp_used"], _END_PRONE)
                 for m in _prone_paths(unit, sprint)]
    else:
        if unit.run_mp > 0:
            ends += [e + (_END_OTHER,) for e in
                     _longest_paths(unit, board, enemy_xy, backward=False, ends_only=True,
                                    occupant=occupant)]
        if unit.walk_mp > 0:
            ends += [e + (_END_OTHER,) for e in
                     _longest_paths(unit, board, enemy_xy, backward=True, ends_only=True,
                                    occupant=occupant)]
        if unit.jump_mp > 0:
            ends += [(m["dest_x"], m["dest_y"], m["facing"], m["mp_used"],
                      _END_JUMP if m.get("is_jump") else _END_OTHER)
                     for m in _jump_paths(unit, board, enemy_xy, occupant)]
    stand_still = (unit.x, unit.y, unit.facing, 0, _END_OTHER)
    if not ends:
        ends = [stand_still]
    if unit.gyro_hits >= 2:
        if unit.prone:
            near = {unit.facing, (unit.facing + 1) % 6, (unit.facing + 5) % 6}
            ends = [e for e in ends if e[4] == _END_PRONE and e[2] in near]
        else:
            ends = [e for e in ends if e[3] == 0] or [stand_still]
    if blocked:
        ends = _stacking_filter(ends, unit, board, blocked, occupants,
                                lambda e: (e[0], e[1]), lambda e: e[4] == _END_JUMP)
    return {(e[0], e[1], e[2]) for e in ends}


class RoundPaths:
    """Princess's paths over one movement phase with a single enemy: found
    around the enemy's hex when the phase begins (``enemy_xy``), and after the
    enemy's move either kept or found again (``after_enemy_move``). The reply
    oracle asks for many enemy destinations of the same round."""

    def __init__(self, unit: Unit, board: Board, enemy_xy: tuple[int, int],
                 occupant=None, sprint: bool = False, share_searches: bool = False):
        """*occupant*: the enemy on *enemy_xy* when it is inside a building
        (``movement.stacking_occupant``); None: where its hex puts a unit.
        *sprint*: the TacOps sprinting option is on. Her unit paths' searches
        do not change with it (``PathEnumerator`` searches to run MP,
        PathEnumerator.java:289; a prone unit's turns can be sprints,
        ``_prone_paths``); her long-range paths do
        (``princess_longrange.find_path``). *share_searches*: the caller asks
        for many enemy hexes (the reply oracle): her ``MoveToContact``
        searches, whose destinations do not move with the enemy, go through
        ``find_path``'s memo, one search for all of them (T-590);
        off, one search per enemy hex, as the live game asks for one."""
        self.sprint = sprint
        self.unit, self.board, self.enemy_xy = unit, board, enemy_xy
        self.occupant = occupant
        if unit.destroyed or not unit.deployed:
            self.base = []
        elif unit.immobile:
            self.base = _stand_still_moves(unit)
        else:
            self.base = _candidate_paths(unit, board, {enemy_xy}, enemy_xy,
                                         {enemy_xy: [occupant]}, sprint)
        # PathEnumerator.getEntitiesWithLocation: "for (facing = 0; facing < 5; ...)"
        self.ends = {(m["dest_x"], m["dest_y"]) for m in self.base if m["facing"] < 5}
        self._fresh: dict[tuple[int, int], list[dict]] = {}
        self._long: dict[tuple, list] = {}
        self._search_memo: dict | None = {} if share_searches else None
        self._contact_dests: dict = {}

    def after_enemy_move(self, xy: tuple[int, int], occupant=None) -> list[dict]:
        """Her paths once the enemy stands on *xy* (lists are shared between
        calls: do not edit the move dicts); *occupant*: as ``__init__``, for
        the enemy on *xy*."""
        if xy == self.enemy_xy or self.unit.immobile or not self.base:
            return self.base
        if xy in self.ends:
            fresh = self._fresh.get((xy, occupant))
            if fresh is None:
                fresh = self._fresh[(xy, occupant)] = _candidate_paths(
                    self.unit, self.board, {xy}, xy, {xy: [occupant]}, self.sprint)
            return fresh
        # not found again. A path that ends on the enemy's new hex at facing 5
        # only would still be in Java's list; it is no legal move (stacking)
        # and the sim leaves it out.
        return [m for m in self.base if (m["dest_x"], m["dest_y"]) != xy]

    def calc_hex(self, xy: tuple[int, int]) -> tuple[int, int]:
        """The enemy hex her lists were last found around once the enemy
        stands on *xy*: *xy* when they were found again (``after_enemy_move``),
        else the hex it stood on when the phase began."""
        if xy != self.enemy_xy and not self.unit.immobile and self.base and xy in self.ends:
            return xy
        return self.enemy_xy

    def search_hex(self, xy: tuple[int, int]) -> tuple[int, int]:
        """The enemy hex her long-range search sees once the enemy stands on
        *xy*: *xy*. Since the upstream merge the recalculation only marks her
        long-range paths pending (PathEnumerator.java:311-312, :407-408) and
        they are built at their first use, in her ranking
        (``getLongRangePathsFor``, :716-729), on the game as it is then. (The
        pre-merge Java built them with her unit paths, around ``calc_hex``.)"""
        return xy

    def long_paths(self, xy: tuple[int, int], damage_at_1: float,
                   enemy_crippled: bool, occupant=None) -> list:
        """Her long-range paths, first used while she is ``Engaged``, once the
        enemy stands on *xy* (``PathEnumerator.updateLongRangePaths``,
        PathEnumerator.java:460-560, found around ``search_hex``): none for a
        unit without walk MP (:464) or against a crippled enemy (no
        destination, :526-528); else the ground path and the jump path to the
        enemy's hex and ring (``princess_longrange.find_path``), those that
        exist. *occupant*: the enemy on *xy* as ``after_enemy_move`` takes it;
        the paths are compiled with the enemy where they were found (its
        ``Compute.isEnemyIn`` levels: ``__init__``'s occupant on ``enemy_xy``)."""
        from megamek_gym.sim import princess_longrange as lr
        at = self.search_hex(xy)
        return self._found(("ring", at, damage_at_1, enemy_crippled), at, occupant,
                           lambda: [] if enemy_crippled else lr.destinations([at]), damage_at_1)

    def contact_paths(self, xy: tuple[int, int], damage_at_1: float, hot_spots,
                      occupant=None) -> list:
        """Her long-range paths, first used while she is ``MoveToContact``
        (``ranked_list``), with the enemy on *xy*: to her enemy heat map's
        *hot_spots* (``Game.princess_hot_spots``), or with none to the far
        board edge (``princess_longrange.contact_destinations``); none for a
        unit without walk MP."""
        at = self.search_hex(xy)
        hs = tuple(hot_spots) if hot_spots else ()
        return self._found(("contact", at, damage_at_1, hs), at, occupant,
                           lambda: self._contact_destinations(hs, damage_at_1), damage_at_1,
                           # the same destinations for every enemy hex: one search
                           memo=self._search_memo)

    def _contact_destinations(self, hot_spots: tuple, damage_at_1: float) -> list:
        """``princess_longrange.contact_destinations``, found once per round:
        it does not read the enemy's hex (T-590)."""
        from megamek_gym.sim import princess_longrange as lr
        key = (hot_spots, damage_at_1)
        got = self._contact_dests.get(key)
        if got is None:
            got = self._contact_dests[key] = lr.contact_destinations(
                self.unit, self.board, hot_spots, damage_at_1)
        return got

    def _found(self, key: tuple, at: tuple[int, int], occupant, dests_fn, damage_at_1: float,
               memo: dict | None = None) -> list:
        """The ground and jump path to ``dests_fn()`` (``find_path``; none for
        a unit without walk MP, PathEnumerator.java:464), kept per *key* and
        the enemy's occupant; *memo*: ``find_path``'s."""
        from megamek_gym.sim import princess_longrange as lr
        occ = self.occupant if at == self.enemy_xy else occupant
        key = key + (occ,)
        got = self._long.get(key)
        if got is None:
            got = []
            u = self.unit
            if not (u.destroyed or not u.deployed or u.immobile or u.walk_mp == 0):
                dests = dests_fn()
                for jump in (False, True) if dests else ():
                    lp = lr.find_path(u, self.board, dests, at, damage_at_1, jump=jump,
                                      enemy_occupant=occ, sprint=self.sprint,
                                      memo=memo)
                    if lp is not None:
                        got.append(lp)
            self._long[key] = got
        return got


def _jump_node_order(board: Board, sx: int, sy: int, sf: int, reach: int,
                     max_alt: int, jump_reach: int | None = None) -> dict:
    """(x, y, facing) -> position in Java's iteration order of the jump
    search's path-cost map (``ShortestPathFinder.newInstanceOfOneToAll`` from
    ``START_JUMP``, PathEnumerator.java:347-357; ``getAllComputedPathsUncategorized``
    = ``HashMap.values()``, ShortestPathFinder.java:166).

    The search (``AbstractPathFinder.run``, AbstractPathFinder.java:157-185):
    a ``java.util.PriorityQueue`` on MP used, then most hexes moved
    (``MovePathMinMPMaxDistanceComparator``; a jump's turns cost nothing, so
    the two keys order alike), a node entered at its first pop (a later path
    is never strictly better: ``MovePathRelaxer``), its neighbours queued
    right turn, left turn, forward (``NextStepsAdjacencyMap.getAdjacent``: no
    turn against the last one, at most ``MAX_TURN_COUNT`` = 3 the same way;
    forward only onto the board), each kept within the MP *reach*
    (``MovePathLengthFilter`` on ``getJumpMP()``, STANDARD: every working jet,
    submerged or not, Mek.java:1796-1802 = ``Unit.jump_mp``) and where the step
    is possible
    (``MovePathLegalityFilter``: a forward step onto a hex no higher than the
    jump's altitude cap, the rule of ``movement._enumerate_jump_moves``; a
    path that has left the straight line from the start held to the ground
    rule's elevation change instead, see below). A step past *jump_reach*
    (``getJumpMPWithTerrain``, ``movement.jump_mp_with_terrain``; default
    *reach*) is no ``MOVE_JUMP`` either (``getMpUsed() <=
    getAvailableJumpMP``, MoveStep.java:2310-2320; ``compileIllegal`` starts
    from ``MOVE_ILLEGAL``, :1808) and is held to the same ground rule
    (MoveStep.java:4093-4135): in depth-1 water with a jet outside the torsos
    the search runs past the jump the unit can make.
    Every node counts for the map's capacity, the start hex's facings and the
    enemy's hex included (the enumerator filters them out afterwards). Order:
    ``movement._java_node_order`` (bucket at the final capacity, insertion
    order within it). Depends on the start state, the jump MP and the board's
    heights only: memoised per board terrain -- while no hex has changed
    (terrain generation 0) the heights are those of the board's shared
    ``_hexes``, so every snapshot of one pristine board shares the memo
    (``_JUMP_ORDER_CACHE``, keyed by the ``_hexes`` of the boards loaded:
    a few); after a change (a collapse), on the board object itself
    (``board.__dict__["_jump_orders"]``, as ``movement._board_move_sets``:
    freed with the board, rebuilt when its generation moves on)."""
    gen = getattr(board, "_terrain_generation", 0)
    if jump_reach is None:
        jump_reach = reach
    key = (sx, sy, sf, reach, max_alt, jump_reach)
    if gen == 0:
        owner = board._hexes
        per_board = _JUMP_ORDER_CACHE.get(id(owner))
        if per_board is None or per_board[0] is not owner:
            if len(_JUMP_ORDER_CACHE) > 64:
                _JUMP_ORDER_CACHE.clear()
            per_board = _JUMP_ORDER_CACHE[id(owner)] = (owner, {})
    else:
        per_board = board.__dict__.get("_jump_orders")
        if per_board is None or per_board[0] != gen:
            per_board = board._jump_orders = (gen, {})
    got = per_board[1].get(key)
    if got is not None:
        return got
    if len(per_board[1]) >= _JUMP_ORDER_CAP:
        per_board[1].clear()        # bounded: ~70 kB a start state
    nb = board.neighbor_table
    elev, bldg_elev = board._elev, board._bldg_elev
    accepted: dict = {}
    q: list = []
    # entries: (MP, 0, x, y, facing, last step: 0 none / 1 right / 2 left /
    # 3 forward, trailing turns the same way, the path has left the straight
    # line: a step that ends nearer the start than its MP)
    dist = board.hex_distance
    _java_pq_push(q, (0, 0, sx, sy, sf, 0, 0, False))
    while q:
        mp, _z, x, y, f, last, run, off = _java_pq_pop(q)
        if (x, y, f) in accepted:
            continue
        accepted[(x, y, f)] = None
        if last != 2 and not (last == 1 and run >= 3):
            _java_pq_push(q, (mp, 0, x, y, (f + 1) % 6, 1, run + 1 if last == 1 else 1, off))
        if last != 1 and not (last == 2 and run >= 3):
            _java_pq_push(q, (mp, 0, x, y, (f + 5) % 6, 2, run + 1 if last == 2 else 1, off))
        nx, ny = nb[x][y][f]
        if nx < 0 or mp + 1 > reach:
            continue
        alt = elev[nx][ny] + bldg_elev[nx][ny]
        # MovePath.compile: a jump step that ends nearer the start than its
        # hexes counted is MOVE_ILLEGAL (MovePath.java:557-565), and so is
        # every step after it (MoveStep.java:3188-3198). isMovementPossible then
        # holds such a step to the ground rule's elevation change, 2 up and 2
        # down (the bridge's ``[rl-jump-imp-blocked] check=elev-change``
        # lines), and only a MOVE_JUMP step to the altitude cap
        # (MoveStep.java:4295-4305). Flat boards never reach the first rule.
        step_off = off or dist(sx, sy, nx, ny) < mp + 1 or mp + 1 > jump_reach
        if step_off:
            if abs(alt - (elev[x][y] + bldg_elev[x][y])) > 2:
                continue
        elif alt > max_alt:
            continue
        _java_pq_push(q, (mp + 1, 0, nx, ny, f, 3, 0, step_off))
    got = {k: i for i, k in enumerate(_java_node_order(accepted))}
    per_board[1][key] = got
    return got


_JUMP_ORDER_CACHE: dict = {}
_JUMP_ORDER_CAP = 256

#: Her jumps on a board with buildings from her own elevation (Java's jump
#: search, ``_jump_paths``). False: the search of ``movement._enumerate_jump_moves``
#: from the hex's building-group roof, the sim's rule before 2026-12-17 (the
#: seeded error of tests/test_other_unit_lists_java.py).
_own_elevation_jumps = True


def _jump_paths(unit: Unit, board: Board, enemy_xy, occupant) -> list[dict]:
    """Her jumps from the street or a roof (one per landing hex and facing),
    with no collapse margin (T-641). On a board with buildings Java's jump
    search from her own elevation (``inside.jump_moves``: MoveStep.java:
    4296-4304 at megamek 6463b6e96d counts the altitude from the entity's
    elevation, MovePath.java:569-582 the building height too, so a jump off a
    roof lower than its building's highest starts at her roof); elsewhere
    ``movement._enumerate_jump_moves``, whose start is the hex's."""
    if board.has_any_building and _own_elevation_jumps:
        from megamek_gym.sim import inside
        return inside.jump_moves(unit, board, enemy_xy=enemy_xy, occupant=occupant,
                                 collapse_margin=False)
    return _enumerate_jump_moves(unit, board, enemy_xy=enemy_xy, occupant=occupant,
                                 collapse_margin=False)


def java_jump_order(moves: list[dict], unit: Unit, board: Board) -> list[dict]:
    """*moves* (``movement._enumerate_jump_moves`` for *unit*: one per landing
    hex and facing) in the order of Java's jump search (``_jump_node_order``),
    which decides her pick among tied paths (``princess.select_move``: the
    first of a full tie). A move the search does not reach (none on the boards
    measured) keeps its place after the rest."""
    if not moves:
        return moves
    from megamek_gym.sim.movement import jump_mp_with_terrain
    sx, sy = unit.x, unit.y
    if board.has_any_building and _own_elevation_jumps:
        # her own elevation (MoveStep.java:4297-4300 at megamek 6463b6e96d:
        # entity.getElevation() + hex level + jump MP), as ``inside.jump_search``
        from megamek_gym.sim.elevation import unit_elevation
        start_elev = board._elev[sx][sy] + unit_elevation(unit, board)
    else:
        start_elev = board._elev[sx][sy] + board._bldg_roof[sx][sy]
        if board._depth[sx][sy] > 0 and not board.on_bridge_deck(sx, sy):
            start_elev -= board._depth[sx][sy]
    # search depth: getJumpMP() (PathEnumerator.java:345-353); the jump itself
    # and its altitude cap: getJumpMPWithTerrain (MoveStep.java:2312, :4297-4304)
    avail = jump_mp_with_terrain(unit, board)
    order = _jump_node_order(board, sx, sy, unit.facing, unit.jump_mp, start_elev + avail,
                             avail)
    last = len(order)
    return sorted(moves, key=lambda m: order.get((m["dest_x"], m["dest_y"], m["facing"]), last))


def _climb_off_landings(moves: list[dict], unit: Unit, board: Board) -> None:
    """The water roll of a jump onto a bridge deck over water that
    ``PathEnumerator.adjustPathForBridge`` (PathEnumerator.java:518-538)
    gives her unit paths: a path through a bridge hex whose CF holds her
    weight is wrapped in ``CLIMB_MODE_ON`` ... ``CLIMB_MODE_OFF``, so the
    last step is out of climb mode, and the landing check skips the water
    roll only for a last step in climb mode on a bridge hex
    (``SharedUtility.doPSRCheck``, SharedUtility.java:637-641;
    ``MovePathHandler``, :842-845, in the move itself): the unit lands on the
    deck (``MoveStep``, :594-603) and rolls as in the water below. A bridge
    her weight would collapse leaves the path as it is (no roll: the entity's
    climb mode, on). Marked ``"climb_off"`` for the move's own roll.

    The rule reads the first bridge hex of the path's coordinate set (a
    ``HashSet``); the sim reads the landing hex, the same hex on a path with
    one bridge hex (BattleForce 2)."""
    cf, depth = board._bridge_cf, board._depth
    weight = unit.template.tonnage
    for m in moves:
        if not m.get("is_jump"):
            continue
        x, y = m["dest_x"], m["dest_y"]
        if depth[x][y] > 0 and cf[x][y] >= weight:
            m["success_probability"] *= _PSR_PROBS.get(
                unit.base_piloting_target() + jump_water_psr_modifier(depth[x][y]), 0.0)
            m["climb_off"] = True


def _java_coords_set_order(hexes) -> list:
    """The iteration order of a ``HashSet<Coords>`` filled with *hexes* in
    order (``MovePath.getCoordsSet``, MovePath.java:319-338): ``Coords
    .hashCode`` is ``Objects.hash(x, y)`` = 961 + 31 x + y (Coords.java:
    535-541; below 2^16 on any board, so ``HashMap.hash`` spreads nothing),
    the table 16 buckets doubled while the set holds more than 0.75 of them,
    a bucket ``hash & (n - 1)``, a bucket's entries in insertion order (a
    resize splits a bucket keeping its order; no bucket of such a set is
    ever treeified)."""
    seen: dict = {}
    for h in hexes:
        seen.setdefault((h[0], h[1]), len(seen))
    n = 16
    while len(seen) > n * 3 // 4:
        n *= 2
    return sorted(seen, key=lambda c: ((961 + 31 * c[0] + c[1]) & (n - 1), seen[c]))


def _mark_bridge_climbs(moves: list[dict], unit: Unit, board: Board) -> None:
    """``PathEnumerator.adjustPathsForBridges`` (PathEnumerator.java:626-660)
    on her ground and prone paths, a board with a bridge only: the first
    bridge hex of the path's coordinate set (the hexes of its steps, her
    start hex when a step is there: ``_java_coords_set_order``) decides --
    when its current CF holds her weight, the path is rebuilt as
    ``CLIMB_MODE_ON`` + its steps + ``CLIMB_MODE_OFF``. Her climb mode is on
    already (``GUIPreferences`` default, ``ClimbingHelper
    .getDefaultClimbMode``), so the steps compile as before; what changes is
    that the path now has a step on her start hex: the collapse rule and the
    water hazard read that hex (``will_building_collapse``,
    ``princess_hazard.path_hazard``), with her pose at the start
    (``"climb_start"``, as a long-range path's). Its last step being out of
    climb mode matters only to a jump's landing on a deck
    (``_climb_off_landings``). Jumps are left to that function: their
    collapse and hazard read the landing hex only."""
    bridge = board._bridge_cf
    weight = unit.template.tonnage
    start = (unit.x, unit.y)
    for m in moves:
        if m.get("is_jump") or m.get("climb_start"):
            continue
        hexes = list(m.get("path", ()))
        if _starts_with_a_step_on_the_start_hex(m, unit, board):
            hexes.insert(0, start)
        for x, y in _java_coords_set_order(hexes):
            if bridge[x][y] > 0:
                if bridge[x][y] >= weight:
                    m["climb_start"] = True
                break


def _candidate_paths(unit: Unit, board: Board, blocked: set, enemy_xy,
                     occupants: dict | None = None, sprint: bool = False) -> list[dict]:
    # *occupants*: hex -> the stacking_occupant values of the units there
    occupants = occupants or {}
    occupant = _single_occupant(occupants, enemy_xy)

    moves: list[dict] = []
    if board.has_any_building and _is_inside(unit, board):
        moves = _inside_paths(unit, board, occupants, sprint)
    elif unit.prone:
        # GetUpStep: 2 MP (1 for a unit with run MP 1)
        stand_cost = 1 if unit.run_mp == 1 else 2
        if not _cannot_stand(unit):
            moves += _longest_paths(unit, board, enemy_xy, False, stand_cost, occupant=occupant)
            moves += _longest_paths(unit, board, enemy_xy, True, stand_cost, occupant=occupant)
        moves += _prone_paths(unit, sprint)
    else:
        if unit.run_mp > 0:
            moves += _longest_paths(unit, board, enemy_xy, backward=False, occupant=occupant)
        if unit.walk_mp > 0:
            moves += _longest_paths(unit, board, enemy_xy, backward=True, occupant=occupant)
        if unit.jump_mp > 0:
            moves += java_jump_order(_jump_paths(unit, board, enemy_xy, occupant), unit, board)
    if not moves:
        moves = _stand_still_moves(unit)

    # running with a damaged gyro or hip rolls piloting (Entity.checkRunningWithDamage,
    # part of the path's success probability; SharedUtility.doPSRCheck)
    run_p = run_damage_probability(unit, board)
    if run_p < 1.0:
        walk_mp = unit.walk_mp
        for m in moves:
            if m["mp_used"] > walk_mp and not m.get("is_jump"):
                m["success_probability"] *= run_p
    _climb_off_landings(moves, unit, board)
    if any(map(any, board._bridge_cf)):
        # PathEnumerator.worryAboutBridges: a board with a bridge
        _mark_bridge_climbs(moves, unit, board)

    # PathRanker.getMovePathSuccessProbability caches by MovePath.getKey(): end
    # hex, facing and prone / jumping / other -- not by path. Every path gets
    # the probability of the first path with its key in the enumerator's order
    # (forward pass, backward pass in the path-cost map's order, prone paths,
    # jumps), in the validation and in the rank's fall term alike.
    # Seeding order: Java fills the cache in validatePaths, for the paths that
    # reach the check (PathRanker.java:208-251: after isMoveLegal, validRange
    # and the collapse rule; the cache is cleared per rankPaths, :110). The
    # value set here, seeded from every candidate in the enumerator's order,
    # is what a caller that skips the validation reads; ``validate_paths``
    # fills the cache again from ``psr_raw`` (the path's own probability) with
    # only the paths that reach the check, for her unit-path list and her
    # long-range list (``princess_longrange``) alike, so a path the collapse
    # rule drops seeds nothing there, as in Java.
    cached: dict = {}
    for m in moves:
        key = (m["dest_x"], m["dest_y"], m["facing"],
               0 if m.get("prone") else 1 if m.get("is_jump") else 2)
        m["psr_raw"] = m["success_probability"]
        m["success_probability"] = cached.setdefault(key, m["success_probability"])

    if unit.gyro_hits >= 2:
        # MoveStep.compileIllegal (movement._apply_move_legality_filter): prone,
        # one hexside lying down; standing, no MP
        if unit.prone:
            near = {unit.facing, (unit.facing + 1) % 6, (unit.facing + 5) % 6}
            moves = [m for m in moves if m.get("prone") and m["facing"] in near]
        else:
            moves = [m for m in moves if m["mp_used"] == 0] or _stand_still_moves(unit)
    if blocked:
        moves = _stacking_filter(moves, unit, board, blocked, occupants,
                                 lambda m: (m["dest_x"], m["dest_y"]),
                                 lambda m: m.get("is_jump", False))
    return moves


def _inside_paths(unit: Unit, board: Board, occupants: dict | None = None,
                  sprint: bool = False) -> list[dict]:
    """Her paths from inside a building (buildings step B3; ``PathEnumerator``,
    PathEnumerator.java:286-313, with each step compiled from her elevation:
    ``inside.princess_moves``), in her enumerator's order: the forward and
    backward passes, a prone unit's paths that stay down (``PronePathFinder``,
    ``_prone_paths``) -- its get-up paths only when she can stand --, and a
    standing unit's jumps (``inside.jump_moves``: from START_JUMP alone, so a
    prone unit has none, the jump MP check needs ``!isProne()``, MoveStep.java:
    1924-1932). A move that ends inside another building hex carries its
    ``end_elevation``. The end is checked for stacking with the steps'
    elevations (``inside.end_stacking_ok``)."""
    from megamek_gym.sim import inside
    occ = inside.levels_from_occupants(board, occupants or {})
    moves = [] if unit.prone and _cannot_stand(unit) else inside.princess_moves(
        unit, board, occupants=occ)
    if unit.prone:
        moves += _prone_paths(unit, sprint)
    elif unit.jump_mp > 0:
        moves += inside.jump_moves(unit, board, collapse_margin=False)
    return [m for m in moves if m.get("is_jump") or inside.end_stacking_ok(board, unit, m, occ)]


def _cannot_stand(unit: Unit) -> bool:
    """MoveStep.java:2251-2259: no getting up with both arms and a leg gone
    (``movement._apply_move_legality_filter``), or with a destroyed gyro."""
    from megamek_gym.sim.unit import Location
    if unit.gyro_hits >= 2:
        return True
    d = unit.loc_destroyed
    return bool(d[Location.LA] and d[Location.RA] and (d[Location.RL] or d[Location.LL]))


def max_weapon_range(unit: Unit) -> int:
    """Java ``Entity.getMaxWeaponRange(false)``: the longest long range among
    the unit's ready weapons (``Mounted.isReady``: not destroyed, its location
    there; ammunition is not looked at), the AMS among them (long range 1). 0
    with no ready weapon: the "physical attacks" floor of 1 needs
    ``getEntityType() == ETYPE_MEK``, false for a ``BipedMek``
    (``princess_physical._in_weapon_range``)."""
    best = 0
    t = unit.template
    for i, w in enumerate(t.weapons):
        # isReady(): not destroyed, not missing, not breached (``useless``,
        # Mounted.java:594-602)
        if (unit.weapon_destroyed[i] or unit.loc_destroyed[w.location]
                or unit.weapon_breached(i)):
            continue
        if w.long_range > best:
            best = w.long_range
    if (best < 1 and t.has_ams and not unit.ams_destroyed
            and not unit.loc_destroyed[t.ams_location]
            and not unit.loc_breached(t.ams_location)):
        best = 1
    return best


def _starts_with_a_step_on_the_start_hex(m: dict, unit: Unit, board: Board) -> bool:
    """Does the path of move *m* hold a step on her start hex before its first
    hex step? Java's steps there: ``CLIMB_MODE_ON`` (a ground long-range path
    and its decorations, ``"climb_start"``), ``GET_UP``, a turn. A path given
    by its steps (``"steps"``, ``princess_longrange``) says so itself; a
    prone unit's path that uses MP stands up or turns lying down; a standing
    unit's path turns first when its first hex step is not made at her start
    facing (``backward_mask`` bit 0: that step goes backwards), and a path
    without a hex step when it ends at another facing."""
    if m.get("climb_start"):
        return True
    steps = m.get("steps")
    if steps is not None:
        return bool(steps) and steps[0] != "F"
    if unit.prone:
        return m["mp_used"] > 0
    path = m.get("path", ())
    if not path:
        return m["facing"] != unit.facing
    d = board.neighbor_table[unit.x][unit.y].index(tuple(path[0]))
    if m.get("backward_mask", 0) & 1:
        d = (d + 3) % 6
    return d != unit.facing


def will_building_collapse(m: dict, unit: Unit, board: Board,
                           others: dict | None,
                           enemy_xy: tuple[int, int] | None = None) -> bool:
    """``PathRanker.willBuildingCollapse`` (PathRanker.java:885-950, megamek
    ``6463b6e96d``) for a Princess path, a bridge being a building
    (``Board.getBuildingAt``).

    A jumping path: its final hex only (:892-907). Any other path: the hex of
    every step (:911-948) -- the hex a forward or backward step enters, and
    her start hex when the path has a step there (a turn, ``GET_UP``, the
    ``CLIMB_MODE_ON`` of a long-range path:
    ``_starts_with_a_step_on_the_start_hex``); the empty path has no step. A
    hex's building collapses when her weight + 10 plus the weight of every
    other unit in or on the building at that hex (``BotClient
    .getMassOfAllInBuilding(..., entity)``, BotClient.java:1165-1182: every
    entity of the hex at or below the roof / the bridge deck but the mover,
    PathRanker.java:904 for a jump, :940-942 for a step) is above its
    current CF.

    *others*: hex -> total weight of the units standing there, herself left
    out. None: unknown, an error when a step is on *enemy_xy* in a building.
    (In the sim every unit of a building or bridge hex stands on it, so each
    counts.)"""
    sx, sy = unit.x, unit.y
    if m.get("is_jump"):
        hexes = ((m["dest_x"], m["dest_y"]),)
    else:
        hexes = m.get("path", ())
        if _starts_with_a_step_on_the_start_hex(m, unit, board):
            hexes = ((sx, sy),) + tuple(hexes)
    if not hexes:
        return False
    bldg, bridge = board._bldg_cf, board._bridge_cf
    own = unit.template.tonnage
    for hx, hy in hexes:
        cf = bldg[hx][hy] or bridge[hx][hy]
        if cf <= 0:
            continue
        # her weight + 10, once: upstream leaves the mover out of the others'
        # mass (getMassOfAllInBuilding(..., entity), PathRanker.java:940-942,
        # megamek 784453a636, issue #9574; the sim's former rule counted her
        # again on her start hex; docs/TODO.md T-338)
        mass = own + 10
        if others is None:
            if (hx, hy) == enemy_xy:
                raise ValueError("will_building_collapse: a step on the enemy's hex in a "
                                 "building needs the units' weights (others)")
        elif others:
            mass += others.get((hx, hy), 0)
        if mass > cf:
            return True
    return False


def _path_key(m: dict) -> tuple:
    """``MovePath.getKey()``: end hex, facing and prone / jumping / other."""
    return (m["dest_x"], m["dest_y"], m["facing"],
            0 if m.get("prone") else 1 if m.get("is_jump") else 2)


def validate_paths(moves: list[dict], unit: Unit, board: Board,
                   enemy_xy: tuple[int, int] | None,
                   max_range: int | None = None,
                   long_range: bool = False,
                   reached: list | None = None,
                   others: dict | None = None) -> list[dict]:
    """``PathRanker.validatePaths``: the candidates Princess ranks. *enemy_xy*:
    the closest enemy's hex (``findClosestEnemy``; the sim's Princess has one
    enemy), None with no enemy on the board.

    *others*: hex -> total weight of the other units standing there (the
    collapse rule counts every unit in a building a step is in,
    ``will_building_collapse``).

    *long_range*: *moves* is her long-range list (``princess_longrange``).
    Its paths may be no legal move (``"illegal"``: dropped first,
    PathRanker.java:218-220).

    For either list the success-probability cache, cleared for this ranking
    (PathRanker.java:110), is filled in the list's order from the paths that
    reach the check, keyed by ``_path_key``: the returned dicts are copies
    where the cached probability is not the path's stored one, each keeping
    its own in ``psr_raw`` (the move rolls on its own steps).

    *reached*: receives the paths that reach the fall-tolerance check (legal,
    the range rule and the collapse rule passed), in order: the ones whose
    success probability Java has cached when the validation ends."""
    if max_range is None:
        max_range = max_weapon_range(unit)
    if enemy_xy is not None:
        ex, ey = enemy_xy
        start = board.hex_distance(unit.x, unit.y, ex, ey)
        in_range = max_range >= start
    out = []
    cached: dict = {}
    # no building or bridge on the board: the collapse rule has nothing to read
    structures = any(map(any, board._bldg_cf)) or any(map(any, board._bridge_cf))
    for m in moves:
        if m.get("illegal"):
            continue
        if enemy_xy is not None:
            # validRange: in range, stay in range; out of range, do not back off
            d = board.hex_distance(m["dest_x"], m["dest_y"], ex, ey)
            if (d > max_range) if in_range else (d > start):
                continue
        if structures and will_building_collapse(m, unit, board, others, enemy_xy):
            continue
        # getMovePathSuccessProbability's cache (PathRanker.java:392-438) is
        # filled here, by the paths that reach the check (:258): a path the
        # collapse rule dropped seeds nothing (a Trebuchet's walk over the
        # BattleForce 2 bridge and back does not give her stand-still its rolls)
        own = m.get("psr_raw", m["success_probability"])
        p = cached.setdefault(_path_key(m), own)
        if p != m["success_probability"]:
            # ``psr_raw``: the path's own probability, which the move reads
            # (game_movement's quick exit: Java's MovePathHandler rolls every
            # step whatever the ranker cached, e.g. a pond walk listed after a
            # dry walk to the same key)
            m = dict(m, success_probability=p, psr_raw=own)
        if reached is not None:
            reached.append(m)
        if m.get("success_probability", 1.0) < FALL_TOLERANCE:
            continue
        out.append(m)
    return out
