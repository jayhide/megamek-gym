"""Movement phase resolution mixin for Game."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from megamek_gym.sim.board import Terrain

from megamek_gym.sim.breach import set_all_normal, set_locations_exposure
from megamek_gym.sim.crew import fall_avoid_target
from megamek_gym.sim.unit import AUTOMATIC_FAIL
from megamek_gym.sim.firing import apply_damage, d6, determine_hit_side, roll_hit_location
from megamek_gym.sim.melee import _At
from megamek_gym.sim.elevation import (
    calc_elevation, in_building, in_building_at, place as place_unit, unit_elevation,
)
from megamek_gym.sim.board import (
    BASEMENT_DEPTH, BASEMENT_NAMES, BASEMENT_NONE, BASEMENT_ONE_DEEP_FEET,
    BASEMENT_ONE_DEEP_HEAD, BASEMENT_ONE_DEEP_NORMAL, BASEMENT_ONE_DEEP_NORMAL_INFANTRY_ONLY,
    BASEMENT_TWO_DEEP_FEET, BASEMENT_TWO_DEEP_HEAD, BASEMENT_UNKNOWN,
)

from megamek_gym.sim.movement import (
    enumerate_moves, java_step_distances, landing_roll_needed, skid_checks,
    stacking_allowed, stacking_occupant, water_psr_modifier, jump_water_psr_modifier, terrain_psr_modifier,
)
from megamek_gym.sim.princess_physical import obs_with_elevation
from megamek_gym.sim.princess import (
    _order_keys, _sum_weapon_damage, rank_moves, select_move,
)
from megamek_gym.sim.princess_heatmap import move_weight
from megamek_gym.sim.princess_longrange import ranked_list
from megamek_gym.sim.princess_posture import DEFEND
from megamek_gym.sim.princess_paths import (
    RoundPaths, candidate_end_states, candidate_paths, validate_paths,
)

if TYPE_CHECKING:
    from megamek_gym.sim.unit import Unit


def _without_hexes(moves: list[dict], hexes) -> list[dict]:
    """*moves* without those ending on *hexes* (teammates' hexes), unless that
    leaves none: then all of them (rare; an empty move set has no pick)."""
    if not hexes:
        return moves
    kept = [m for m in moves if (m["dest_x"], m["dest_y"]) not in hexes]
    return kept or moves


def _find_stand_still(moves: list[dict], unit: Unit) -> int:
    """Find index of stand-still move (same position, same facing, 0 MP)."""
    for i, m in enumerate(moves):
        if (m["dest_x"] == unit.x and m["dest_y"] == unit.y
                and m["facing"] == unit.facing and m["mp_used"] == 0):
            return i
    for i, m in enumerate(moves):
        if m["dest_x"] == unit.x and m["dest_y"] == unit.y:
            return i
    return 0


def _can_stand(unit: Unit) -> bool:
    """Java ``Entity.checkGetUp``: impossible with a destroyed leg and both
    arms gone (``movement._apply_move_legality_filter`` applies the same rule
    to the legal moves)."""
    from megamek_gym.sim.unit import Location
    if unit.gyro_hits >= 2:
        return False
    leg_gone = (unit.loc_destroyed[Location.RL] or unit.loc_destroyed[Location.LL])
    arms_gone = (unit.loc_destroyed[Location.RA] and unit.loc_destroyed[Location.LA])
    return not (leg_gone and arms_gone)


def water_recovery_get_up(unit: Unit, mp_used: int, stand_cost: int = 2) -> bool:
    """Whether the further turn Java gives after a failed get-up of the
    recovery from a fall into water (``continues_after_fall``, the damage
    applied) offers another GET_UP step: the unit can stand
    (``_can_stand``), its pilot is awake, and the step fits the *walk* MP.
    A unit that has moved (``distance > 0``) and stands in water
    (``elevation < 0``) is run-prohibited, "water-start" (MoveStep.java:
    1023-1041), so the GET_UP's MP must stay within the walk MP; Java's
    records of the further turn list the get-ups ``illegal`` with reason
    ``run-prohibited(water-start)`` when they would not
    (tests/test_recovery_stand_up.py). A prone-start get-up uses the run MP
    (no water start: ``_stand_up``), as Java does for a fall that lands in a
    dry hex, where the sim still uses the walk MP (docs/TODO.md T-236)."""
    return _can_stand(unit) and unit.crew_active and unit.walk_mp - mp_used >= stand_cost


def move_falls(info: dict | None) -> list[dict]:
    """Every fall of a move record, in the order they happened.

    The record's shape, the same from both get-up sites (``_stand_up``, a
    prone start; the recovery after a fall entering water,
    ``_resolve_movement_psrs``): ``standup_falls`` holds the fall of every
    failed get-up, in order. The record's own top-level fall is either one of
    them (the last: ``_stand_up`` with nothing after it, a copy of
    ``standup_falls[-1]``) or another fall: the water-entry fall before them
    (``psr_reason`` ``"water_entry"``) or the roll for running with damage
    after them (or a jump's landing roll). A record without a fall returns
    []."""
    if not info:
        return []
    getups = list(info.get("standup_falls", ()))
    if info.get("psr_reason") == "getting up" and getups:
        return getups
    own = [info] if "fall_damage" in info or info.get("psr_reason") is not None else []
    return own + getups if info.get("psr_reason") == "water_entry" else getups + own


def continues_after_fall(unit: Unit, mp_used: int) -> bool:
    """Java gives a unit that fell during its ground move a further movement
    turn, and applies its damage first (``entity.applyDamage()``), when
    ``continueTurnFromFall`` holds and the unit ``isSelectableThisTurn`` and not
    ``isDoomed`` (MovePathHandler.java:1084-1094): the MP used below the run MP
    read *before* the damage is applied (``entity.getRunMP()``: this phase's
    hits do not count yet, ``Unit.run_mp``), and the unit still in the game.
    Not a jump (the callers: a get-up of a jump gets no retry), no careful
    stand, the ``falls_end_movement`` option off (default). Selectable reads
    neither the pilot nor whether the unit could stand (Entity.java:1992-1995:
    the moving unit is not ``done`` yet), so an unconscious pilot or a unit
    that cannot get up gets the turn -- and the damage applied -- too."""
    return not unit.destroyed and mp_used < unit.run_mp


def move_stays_down(unit: Unit, move: dict) -> bool:
    """Whether *move* leaves a prone *unit* down without a get-up roll
    (``_execute_move_steps``; the observation's posture rule reads it too,
    ``obs_los.move_ends_prone``). A prone unit stays down on Princess's prone
    turns (princess_paths, Java PronePathFinder) and, with a destroyed gyro, on
    any move but the get-up of a unit with run MP 1 (the only step that spends
    MP in the RL list of such a unit: movement._apply_move_legality_filter,
    MoveStep.java:2256-2262, 2299-2304), which rolls like any other."""
    return unit.prone and (bool(move.get("prone")) or (
        unit.gyro_hits >= 2 and not (unit.run_mp == 1 and move["mp_used"] == 1
                                     and not move.get("is_jump", False))))


def _stand_movement_type(unit: Unit, mp_spent: int,
                         mp: tuple[int, int] | None = None) -> str:
    """Movement type of a prone unit's move that stands up (walk / run by MP).
    Java ``MoveStep.compileIllegal`` (MoveStep.java:2297-2303): the GET_UP step
    of a mek with 1 run MP that has spent no MP is ``MOVE_RUN`` (a mek with
    1 MP may stand, as a run), and the free turns after it keep it
    (MoveStep.java:2225-2227) — +2 to its own shots, 2 movement heat.

    *mp*: the unit's (walk, run) MP when the path was compiled, i.e. before
    the move: a fall or a flooded leg during the move changes the unit's MP,
    not the type of the steps it had made (``MovePathHandler``: ``moveType =
    stepMoveType``)."""
    walk_mp, run_mp = mp if mp is not None else (unit.walk_mp, unit.run_mp)
    if run_mp == 1:
        return "run"
    return "walk" if mp_spent <= walk_mp else "run"


#: The trigger of the roll for running with damage (Java's description,
#: Entity.java:8187; the ``psr_reason`` of its fall in the move record)
RUN_DAMAGE_REASON = "running with damaged hip actuator or gyro"


def runs_with_damage(unit: Unit) -> bool:
    """The damage of Java ``Entity.checkRunningWithDamage`` (Entity.java:
    8174-8185): a gyro slot that is destroyed or breached
    (``getBadCriticalSlots``: a slot only hit in this phase is not, until
    ``Entity.applyDamage``), or a hip crit (``Mek.hasHipCrit`` ->
    ``legHasHipCrit``, Mek.java:680-703: a leg that is not destroyed whose hip
    has no good slot; the hip of a flooded leg is bad at once,
    ``breach.breach_location``). At the start of a unit's move this is the
    condition of ``movement.run_damage_probability``."""
    return unit.runs_with_damage()


class MovementPhaseMixin:
    """Movement execution, opponent movement ordering, and stacking."""

    def _resolve_run_damage_psr(self, unit: Unit) -> dict | None:
        """The piloting roll for running with a damaged hip or gyro, made
        when the steps of the move are done (Java MovePathHandler.java:516-520:
        ``entity.checkRunningWithDamage(overallMoveType)``, then
        ``doSkillCheckInPlace`` unless it is a check-false or the unit cannot
        fall). The caller has set the unit's position, MP and movement type
        (:470-475).

        - Rolled for a run or a sprint (the path's type, fixed before the
          move) by a mek that can fall (``Mek.canFall``: not prone — so not
          after a fall earlier in the path, a skid, or a failed get-up) with
          the damage of ``runs_with_damage``. A jump is not a run.
        - Target: the base piloting roll (``getBasePilotingRoll(moveType)``:
          gyro +3, a bad hip +2, +2 for a sprint through ``movement_type``) +
          the trigger's 0 + the terrain modifier of the hex.
        - Failure: a fall in place (``doEntityFall(entity, roll)``), the pilot
          rolling against the failed roll's target. The unit keeps the move's
          MP, distance and type; no further turn follows (``fellDuringMovement``
          is not set, :1087).

        After every step's rolls and exposure, before the exposure of the end
        of the move (:1076; ``_execute_move``) and the rolls of the end of the
        movement phase. Until 2026-11-30 the sim had this roll only in the
        path success probabilities (``movement.run_damage_probability``).

        Returns the fall record, or None (no roll, or passed)."""
        if unit.movement_type not in ("run", "sprint") or unit.prone:
            return None
        # The exposure of the last step: Java sets it at every step, a get-up
        # or a turn in place included ("may or may not be a new hex ... always
        # set dry if appropriate", MovePathHandler.java:3014-3021), so this
        # roll, and its fall, find the locations as the hex the unit stands in
        # leaves them — a mek that got up in water and ran ashore is dry when
        # it falls there. (``_resolve_movement_psrs`` sets it per step only on
        # the paths it walks; without a roll here the end of the move does.)
        set_locations_exposure(unit, self._fall_water_depth(unit.x, unit.y))
        # (a unit that exposure destroys: Java rolls on, for a unit that is
        # out of the game; not ported)
        if unit.destroyed or not runs_with_damage(unit):
            return None
        passed, target, roll = self._roll_psr(
            unit, terrain_psr_modifier(self.board, unit.x, unit.y))
        if passed:
            return None
        elev = self.board.elevation(unit.x, unit.y)
        # doSkillCheckInPlace -> doEntityFall(entity, roll) (TWGameManager.java:
        # 8719-8763, 24961-24984): inside a building the in-place height of the
        # end-of-phase rolls (``in_place_fall_height``, not moving)
        fall = self._apply_fall(unit, unit.x, unit.y, elev, elev, psr_target=target,
                                to_floor=self.in_place_fall_height(unit, moving=False))
        fall["psr_reason"] = RUN_DAMAGE_REASON
        fall["psr_target"] = target
        fall["psr_roll"] = roll
        return fall

    def _resolve_movement_psrs(self, unit: Unit, move: dict,
                               enemy_xy: tuple[int, int] | frozenset | None,
                               just_stood: bool = False,
                               events: dict | None = None) -> dict | None:
        """Walk the stored path hex-by-hex, rolling PSR at elevation changes and water entry.

        Returns fall info dict if a fall occurred, None if the move succeeds.

        *events* (a dict of lists ``walls`` / ``collapses`` / ``basements``,
        filled here): the move carries Java's step elevations (``elevations``:
        the RL list on a board with buildings from a street or roof start,
        ``inside.rl_moves``, T-741) and is played with them, in
        ``MovePathHandler``'s order as ``_inside_move_steps`` plays a move
        from inside (MovePathHandler.java at megamek 6463b6e96d): the
        basement roll of a building hex entered on the ground (:3610-3619),
        the skid check (:3727), the water-entry roll (:4233-4246; a fall
        from the step's elevations, ``moving_fall_from``), "moving backwards
        over an elevation change" (:4749-4773, a fall that ends the move),
        ``passBuildingWall`` for a step that ends below the roof
        (:4775-4823), the collapse check of a roof step (:4828-4853); the
        step's MP from ``inside.step_cost`` where a building is involved.
        One order differs: Java sets the step's exposure
        (``setLocationsExposure``, :4277) before the backward, wall and
        collapse rolls, the sim after them. It matters only for a step that
        takes one of those rolls in water deep enough to expose a location
        that has no armor left (a breach before the roll in Java, after it
        here); no record has one (T-770).
        Everything else (the recovery after a water fall, a hull breach, a
        bridge) as for any move; the unit is left where the caller puts it
        (``end_elevation``).
        Its ``hexes_moved`` is Java's ``Entity.delta_distance`` after the move:
        the fall step's ``MoveStep.distance`` (MovePathHandler.java:2144, the
        step is processed up to the fall and the turn ends there, :472), plus
        the hexes walked after standing up when the fall step went forward (a
        continued turn starts from ``delta_distance`` in ``Entity.inReverse``'s
        gear, MoveStep.setFromEntity; the walk is forward, so a fall on a
        backward step restarts the count).
        """
        path = move.get("path", ())
        if not path:
            return None  # No hexes traversed, no PSR possible

        # Skid checks: a run (or sprint) that turns on pavement rolls piloting
        # at the step that leaves the hex (movement.skid_checks; the roll is
        # made whatever its target, so it is looked up here and not read off
        # the path's success probability). The overall move is a run above
        # walk MP (MovePath.getLastStepMovementType; for a unit that stood up
        # first the get-up MP are in mp_used).
        skids = {}
        if (self.board.has_any_pavement
                and (move["mp_used"] > unit.walk_mp or move.get("is_sprint"))
                and unit.run_mp > 1):
            skids = {c[0]: c for c in skid_checks(
                self.board, unit.x, unit.y, unit.facing, path,
                move.get("backward_mask", 0), just_stood)}

        # Check if any PSR is needed (quick exit for safe paths)
        # But still walk the path if any hex has a bridge (collapse check),
        # or water for a unit that stood up first: the list's success
        # probability of a prone start has no water-entry roll
        # (movement._NO_WATER_ROLL: Java's number), and the roll is made
        # (MovePathHandler: the unit is up when the step is processed).
        # (the path's own probability: Princess's ``success_probability`` is
        # the one her ranker's cache gave its end state, princess_paths)
        elevs = move.get("elevations") if events is not None else None
        bldg = self.board._bldg_cf
        if not skids and move.get("psr_raw", move.get("success_probability", 1.0)) >= 1.0:
            depth = self.board._depth
            if not any(self.board.has_bridge(hx, hy)
                       or (just_stood and depth[hx][hy] > 0)
                       or (elevs is not None and bldg[hx][hy] > 0) for hx, hy in path):
                return None

        start_x, start_y = unit.x, unit.y
        prev_x, prev_y = start_x, start_y
        # the elevation of the step before (``lastElevation``) when the move
        # plays its steps' elevations
        prev_e = unit_elevation(unit, self.board) if elevs is not None else 0
        mp_spent = 0
        bmask = move.get("backward_mask", 0)
        step_dist = java_step_distances(len(path), bmask)

        nb_table = self.board.neighbor_table
        mc_table = self.board.mp_cost_table
        for step_i, (hx, hy) in enumerate(path):
            hexes_moved = step_dist[step_i]     # Java MoveStep.distance of this step
            step_bwd = bool(bmask >> step_i & 1)
            # Compute MP cost for this step using the direction from prev to current
            step_dir = None
            for d in range(6):
                nx, ny = nb_table[prev_x][prev_y][d]
                if nx == hx and ny == hy:
                    step_dir = d
                    break

            if step_dir is None:
                # Path contains a non-adjacent hop (shouldn't happen)
                prev_x, prev_y = hx, hy
                continue

            e = elevs[step_i] if elevs is not None else 0
            if elevs is not None and bldg[hx][hy] > 0 and e < 1:
                # entering a building hex on the ground: its basement, if
                # unknown (MovePathHandler.java:3610-3619)
                rec = self._roll_basement(hx, hy)
                if rec is not None:
                    events["basements"].append(dict(rec, hex=(hx, hy)))

            if step_i in skids:
                # Java checks for a skid before anything else happens in the
                # step (MovePathHandler.java:2547-2550; the hex is not entered
                # on a failure, :2573).
                _i, skid_mod, prev_facing, before, step_facing = skids[step_i]
                start_facing = unit.facing
                # "falls will happen from the proper facing" (:2556-2558)
                unit.facing = step_facing
                passed, skid_target, skid_roll = self._roll_psr(unit, skid_mod)
                if not passed:
                    if elevs is not None:
                        # the skid starts where the steps left the unit
                        unit.place(prev_x, prev_y, prev_e)
                    return self._skid(unit, prev_x, prev_y, prev_facing, before,
                                      step_bwd, skid_target, skid_roll, skid_mod)
                unit.facing = start_facing      # :2614-2618

            if elevs is not None and (bldg[hx][hy] > 0 or bldg[prev_x][prev_y] > 0):
                from megamek_gym.sim.inside import step_cost
                cost = step_cost(self.board, prev_x, prev_y, prev_e, hx, hy, e)
            else:
                cost = mc_table[prev_x][prev_y][step_dir]
            if cost > 0:
                mp_spent += cost

            # Bridge collapse check: if unit is too heavy for bridge, it collapses
            if (self.board.has_bridge(hx, hy)
                    and unit.template.tonnage > self.board.bridge_cf(hx, hy)):
                bridge_elev = self.board.bridge_elev(hx, hy)
                self.board.collapse_bridge(hx, hy)
                self._board_hexes = None  # Invalidate observation cache

                # Unit falls from bridge surface to ground level
                elev_from = self.board.elevation(hx, hy) + bridge_elev
                elev_to = self.board.elevation(hx, hy)
                fall_info = self._apply_fall(unit, hx, hy, elev_from, elev_to)
                fall_info["mp_at_fall"] = mp_spent
                fall_info["bridge_collapse"] = True
                fall_info["stood_up"] = False
                fall_info["recovery_dest"] = (hx, hy)
                fall_info["mp_spent"] = mp_spent
                fall_info["hexes_moved"] = hexes_moved
                return fall_info

            psr_needed = False
            psr_modifier = 0

            # No elevation PSR — only cliff terrain triggers PSR, and no
            # supported boards have cliff terrain.  Java ref:
            # SharedUtility.doPSRCheck() → hasCliffTopTowards().

            # Water PSR (Entity.checkWaterMove) — skipped when crossing on
            # a bridge (mech is on the bridge deck, not in the water)
            dest_depth = self.board._depth[hx][hy]
            if dest_depth > 0 and not self.board.on_bridge_deck(hx, hy):
                psr_needed = True
                # Entity.checkWaterMove(waterLevel, moveType): the base roll
                # + depth 1: -1, depth 2: 0, depth 3+: +1 (Entity.java:8623-8633)
                psr_modifier = water_psr_modifier(dest_depth)

            # Buildings: with climb mode ON every building step ends on the
            # roof.  Java resolves a roof step with no PSR, no wall damage and
            # no collision (Entity.checkMovementInBuilding returns 4;
            # MovePathHandler calls passBuildingWall only for steps that end
            # inside a building), so nothing happens here.

            psr_passed, psr_target, psr_roll = True, None, None
            if psr_needed:
                psr_passed, psr_target, psr_roll = self._roll_psr(
                    unit, psr_modifier)

            if psr_needed and not psr_passed:
                # Fall on entering this hex: into the lower of the two hexes,
                # from where the unit stood to that hex's floor (Java
                # doEntityFallsInto; ``moving_fall``). Until 2026-11-29 the
                # height was the difference of the hex levels (0 off a level
                # bank: half of Java's damage) and the unit always fell into
                # the hex entered. The step's MP and distance stay counted
                # when the unit falls back into the hex it left
                # (MovePathHandler.java:2144-2146, :3651-3657).
                if elevs is not None and (bldg[hx][hy] > 0 or bldg[prev_x][prev_y] > 0):
                    # from the steps' elevations (_inside_move_steps)
                    (hx, hy), to_floor = self.moving_fall_from((prev_x, prev_y), (hx, hy),
                                                               prev_e, e)
                    if bldg[hx][hy] > 0:
                        unit.place(hx, hy, e)
                else:
                    (hx, hy), to_floor = self.moving_fall((prev_x, prev_y), (hx, hy))
                fall_info = self._apply_fall(unit, hx, hy, 0, 0,
                                             psr_target=psr_target, to_floor=to_floor)
                fall_info["mp_at_fall"] = mp_spent
                fall_info["psr_reason"] = "water_entry"
                fall_info["psr_modifier"] = psr_modifier
                fall_info["psr_target"] = psr_target
                fall_info["psr_roll"] = psr_roll

                if unit.destroyed:
                    fall_info["stood_up"] = False
                    fall_info["recovery_dest"] = (hx, hy)
                    fall_info["mp_spent"] = mp_spent
                    fall_info["hexes_moved"] = hexes_moved
                    return fall_info

                # Attempt automated recovery. Java continues the turn after a
                # fall while ``mpUsed < getRunMP()`` (MovePathHandler.java:
                # 1084-1089, the MP before the fall's damage counts) for a unit
                # that is selectable and not doomed (:1090-1091; the moving
                # unit is not done yet, and ``Entity.isSelectableThisTurn``,
                # Entity.java:1992-1995, does not read the pilot) and then
                # applies the damage (:1092-1094) -- whether or not the unit
                # can, or its pilot is awake to, use the turn. The recovery's
                # MP is the MP after it.
                if continues_after_fall(unit, mp_spent):
                    unit.apply_damage_marks()
                # After the fall the unit lies in water, having moved: Java's
                # continued turn is run-prohibited ("water-start",
                # MoveStep.java:1023-1041), its steps within the walk MP (a
                # fall into a dry hex is not: docs/TODO.md T-236)
                remaining_mp = unit.walk_mp - mp_spent
                dest_x, dest_y = move["dest_x"], move["dest_y"]

                if (remaining_mp < 2 or not unit.crew_active
                        or not _can_stand(unit)):
                    # Not enough MP to stand, the fall knocked the pilot out
                    # (an immobile mek gets no further step: MoveStep.java:3146),
                    # or it cannot get up (a destroyed gyro, a leg and both
                    # arms gone: the GET_UP step is illegal, Entity.checkGetUp /
                    # MoveStep.compileIllegal)
                    fall_info["stood_up"] = False
                    fall_info["recovery_dest"] = (hx, hy)
                    fall_info["mp_spent"] = mp_spent
                    fall_info["hexes_moved"] = hexes_moved
                    return fall_info

                # (the damage was applied above, before the continued turn:
                # the stand-up roll's base counts the slots the fall hit)
                # The continued turn's GET_UP step (MovePathHandler.java:
                # 2062-2076, as ``_stand_up``): 2 MP, 1 heat pass or fail
                # (``standup_attempts``), the unit's pending piloting triggers
                # dropped first (``resetPSRs``: those the fall's damage
                # queued), then ``checkGetUp``'s roll in place
                # (``stand_up_target``; ``doSkillCheckInPlace``,
                # TWGameManager.java:8719-8763). A failure is a fall in place
                # (``doEntityFall``: new facing, damage, pilot roll) that ends
                # the turn; Java gives a further one while the MP used,
                # the GET_UP's included (:2083), are below the run MP
                # (:1084-1094, the damage applied first), in which the unit
                # tries again while the walk MP allow it: a unit that has
                # moved and lies in water is run-prohibited ("water-start",
                # MoveStep.java:1023-1041; ``water_recovery_get_up``). The
                # prone-start get-up of ``_stand_up`` is not, and retries
                # within the run MP.
                stand_cost = 2
                elev = self.board.elevation(hx, hy)
                getup_falls: list[dict] = []
                while True:
                    unit.pending_psrs = []
                    unit.standup_attempts += 1
                    mp_spent += stand_cost
                    target = self.stand_up_target(unit)
                    roll = d6(2, self.rng)
                    if roll >= target:
                        break
                    getup = self._apply_fall(unit, unit.x, unit.y, elev, elev, psr_target=target,
                                             to_floor=self.in_place_fall_height(unit, moving=True))
                    getup["psr_reason"] = "getting up"
                    getup["psr_target"] = target
                    getup["psr_roll"] = roll
                    getup_falls.append(getup)
                    # the fall's damage can queue piloting rolls (leg / gyro
                    # criticals); the unit is already down (as ``_stand_up``)
                    unit.pending_psrs = []
                    go_on = False
                    if continues_after_fall(unit, mp_spent):
                        unit.apply_damage_marks()
                        go_on = water_recovery_get_up(unit, mp_spent, stand_cost)
                    if not go_on:
                        fall_info["standup_falls"] = getup_falls
                        fall_info["stood_up"] = False
                        fall_info["recovery_dest"] = (unit.x, unit.y)
                        fall_info["mp_spent"] = mp_spent
                        fall_info["hexes_moved"] = hexes_moved
                        return fall_info

                # Stand up successful
                remaining_mp = unit.walk_mp - mp_spent
                unit.prone = False
                fall_info["stood_up"] = True
                if getup_falls:
                    fall_info["standup_falls"] = getup_falls

                # Greedy walk toward original destination
                if remaining_mp > 0:
                    fx, fy, ff, walk_mp, walk_hm = self._greedy_walk_toward(
                        unit, dest_x, dest_y, remaining_mp,
                        unit.facing, enemy_xy,
                    )
                    place_unit(unit, self.board, fx, fy)
                    unit.facing = ff
                    mp_spent += walk_mp
                    fall_info["recovery_dest"] = (fx, fy)
                    fall_info["mp_spent"] = mp_spent
                    fall_info["hexes_moved"] = (
                        (0 if step_bwd else hexes_moved) + walk_hm if walk_hm
                        else hexes_moved)
                else:
                    fall_info["recovery_dest"] = (hx, hy)
                    fall_info["mp_spent"] = mp_spent
                    fall_info["hexes_moved"] = hexes_moved

                return fall_info

            if elevs is not None:
                b = self.board
                if step_bwd and b._elev[prev_x][prev_y] + prev_e != b._elev[hx][hy] + e:
                    # "moving backwards over an elevation change" (:4749-4773;
                    # as _inside_move_steps: the fall ends the move)
                    passed, target, roll = self._roll_psr(unit)
                    if not passed:
                        unit.place(prev_x, prev_y, prev_e)
                        if b._elev[hx][hy] < b._elev[prev_x][prev_y]:
                            (fx, fy), h = self.moving_fall_from((hx, hy), (hx, hy), e, e)
                        else:
                            (fx, fy), h = self.moving_fall_from((prev_x, prev_y),
                                                                (prev_x, prev_y), prev_e, e)
                        if bldg[fx][fy] > 0:
                            unit.place(fx, fy, e)
                        info = self._apply_fall(unit, fx, fy, 0, 0, psr_target=target,
                                                to_floor=h)
                        info.update(mp_at_fall=mp_spent,
                                    psr_reason="backwards_elevation_change",
                                    psr_target=target, psr_roll=roll, stood_up=False,
                                    recovery_dest=(fx, fy), mp_spent=mp_spent,
                                    hexes_moved=hexes_moved)
                        return info
                if bldg[hx][hy] > 0 and e < b._bldg_elev[hx][hy]:
                    # a step that ends inside the building: passBuildingWall
                    # (:4775-4823), no fall; a unit it destroys stops
                    rec = self._pass_building_wall(unit, (hx, hy), step_bwd,
                                                   distance=hexes_moved)
                    events["walls"].append(dict(rec, hex=(hx, hy), distance=hexes_moved))
                    if unit.destroyed:
                        unit.place(hx, hy, e)
                        return {"stood_up": False, "recovery_dest": (hx, hy),
                                "mp_at_fall": mp_spent, "mp_spent": mp_spent,
                                "hexes_moved": hexes_moved, "destroyed_by_wall": True}
                if bldg[hx][hy] > 0 and e == b._bldg_elev[hx][hy]:
                    # a roof step: the building's collapse check with the
                    # unit on it (:4828-4853)
                    unit.place(hx, hy, e)
                    rec = self._check_for_collapse(hx, hy, True)
                    if len(rec) > 1:
                        events["collapses"].append(rec)
                    if unit.prone or unit.destroyed:
                        return {"stood_up": False, "recovery_dest": (unit.x, unit.y),
                                "mp_at_fall": mp_spent, "mp_spent": mp_spent,
                                "hexes_moved": hexes_moved}

            # The step's exposure, after its water-entry roll (Java
            # MovePathHandler.java:3019 after :2973-2987): the legs of a mek
            # walking into depth-1 water, every location in depth 2+, are WET
            # and breached without dice where they have no armor
            # (megamek_gym.sim.breach). A unit a breach destroys goes no
            # further (the step loop stops for a doomed entity, :1518).
            set_locations_exposure(unit, self._fall_water_depth(hx, hy), prone=False)
            if unit.destroyed:
                if elevs is not None:
                    unit.place(hx, hy, e)
                else:
                    place_unit(unit, self.board, hx, hy)
                return {"hull_breach": True, "stood_up": False,
                        "recovery_dest": (hx, hy), "mp_at_fall": mp_spent,
                        "mp_spent": mp_spent, "hexes_moved": hexes_moved}

            prev_x, prev_y, prev_e = hx, hy, e

        return None  # All PSRs passed

    def _inside_move_steps(self, unit: Unit, move: dict, enemy_xy: tuple[int, int] | frozenset | None,
                           just_stood: bool = False) -> dict | None:
        """The hex steps of a ground move that starts inside a building
        (buildings step B3), each with the elevation Java compiles it to
        (``move["elevations"]``, or ``inside.path_elevations`` of its path),
        processed in ``MovePathHandler``'s order (megamek 2514e5fd00):

        1. the step's elevation becomes the unit's (:2457-2458); on the ground
           (below 1) in a building hex the basement is rolled if unknown
           (:2464-2474, ``Building.rollBasement``);
        2. the skid check of a run turning on pavement (:2547-2611;
           ``_skid``, from the hex left at its elevation);
        3. the water-entry roll (:2972-2987);
        4. "moving backwards over an elevation change" (:3460-3498): the base
           roll when a backward step changes the absolute height (level +
           elevation); failed, the unit falls in the hex left from its
           elevation there (``doSkillCheckWhileMoving(entity, lastElevation,
           lastPos, lastPos)``; levels equal on the sim's boards), else into
           the hex entered when it is lower;
        5. entering a building below its ``BLDG_ELEV``
           (``Entity.checkMovementInBuilding`` bit 2): ``passBuildingWall``
           with the step's distance (:3500-3540, ``_pass_building_wall``); no
           fall, the move goes on; a unit destroyed by it stops (:3542-3548);
        6. a step onto a roof (``getClearance() == 0``, :3561-3566): the
           building's collapse check with the unit on it
           (``checkBuildingCollapseWhileMoving``, :27658-27672 ->
           ``_check_for_collapse``) -- no step ends inside on it (clearance
           below 0);
        7. a unit that fell during the step stops there (:3651-3658).

        A failed roll's fall (water, backward) is ``doEntityFallsInto`` from
        the elevation of the step before (``lastElevation``,
        ``moving_fall_from``), the unit seated as ``doEntityFall`` seats it
        (``newElevation``: the step's elevation, the roof at most, in a
        building hex). Returns (the fall record or None, the step records:
        walls, collapse checks that did something, basement rolls); without a
        fall the unit ends where its last step left it (hex, elevation).

        A step of MOVE_ILLEGAL movement type -- ``isMovementPossible`` refuses
        it at its elevation (MoveStep.java:2640-2645) or ``compileIllegal``'s
        climb check rejects it (:2543-2565), every later step cascading
        (:2648-2653) -- ends the move before it: the server compiles the
        submitted path without clipping (``md.compile(game, entity, false)``,
        MovePathHandler.java:376-378, "illegal steps aren't processed") and
        ``processSteps`` breaks at the first such step (:1512-1514) before
        taking its position, facing, MP or elevation (:2142-2145, 2445-2458),
        so the unit stays where the last legal step left it
        (``_stopped_at_illegal_step``, recorded as ``refused_step``). The
        searches never expand a refused step and Princess's long-range paths
        are clipped before one (``princess_longrange.judged_from_inside``), so
        in play this is a guard: a move that reaches it was planned with other
        elevations than it is executed with (counted by the parity gate)."""
        from megamek_gym.sim.inside import judge_steps, path_elevations, step as _step
        b = self.board
        path = move.get("path", ())
        bmask = move.get("backward_mask", 0)
        own = unit_elevation(unit, b)
        elevs = move.get("elevations") or path_elevations(b, unit.x, unit.y, own, path)
        dists = java_step_distances(len(path), bmask)
        skids = {}
        if (b.has_any_pavement and (move["mp_used"] > unit.walk_mp or move.get("is_sprint"))
                and unit.run_mp > 1):
            skids = {c[0]: c for c in skid_checks(b, unit.x, unit.y, unit.facing, path,
                                                    bmask, just_stood)}
        px, py, pe = unit.x, unit.y, own
        start_facing = unit.facing
        walls, collapses, basements = [], [], []
        events = {"walls": walls, "collapses": collapses, "basements": basements}
        mp_spent = 0
        # a move with its step records (Princess's long-range moves): where
        # Java's compile stops it, as (hex steps processed, steps processed)
        stop_at = None
        steps = move.get("steps")
        if steps is not None:
            k = judge_steps(b, unit.x, unit.y, start_facing, own, steps)[1]
            if k < len(steps):
                stop_at = (steps[:k].count("F"), k)

        start_xy = (unit.x, unit.y)

        def stopped(i, k=None):
            # the move ends before hex step *i* (step record *k* when known)
            if k is not None:
                from megamek_gym.sim.princess_longrange import _replay
                facing = _replay(unit, steps[:k])[2]
                mp = move["step_mp"][k - 1] if k else 0
                stood = "U" in steps[:k]
            else:
                # no step records: the facing of the last hex step, the MP of
                # the hex steps (as a fall's ``mp_at_fall``)
                facing = start_facing
                if i:
                    qx, qy = start_xy if i == 1 else path[i - 2]
                    d = next(d for d in range(6) if b.neighbor_table[qx][qy][d] == (px, py))
                    facing = (d + 3) % 6 if bmask >> (i - 1) & 1 else d
                mp = mp_spent
                stood = True
            unit.place(px, py, pe)
            unit.facing = facing
            return {"stood_up": False, "recovery_dest": (px, py), "mp_at_fall": mp,
                    "mp_spent": mp, "hexes_moved": dists[i - 1] if i else 0,
                    "refused_step": {"index": i, "from": (px, py, pe),
                                     "to": path[i] if i < len(path) else None,
                                     "stood": stood}}, events

        def fall(fx_fy_h, psr_target, psr_roll, reason, hexes, elev_now):
            (fx, fy), h = fx_fy_h
            if b._bldg_cf[fx][fy] > 0:
                unit.place(fx, fy, elev_now)
            info = self._apply_fall(unit, fx, fy, 0, 0, psr_target=psr_target, to_floor=h)
            info.update(mp_at_fall=mp_spent, psr_reason=reason, psr_target=psr_target,
                        psr_roll=psr_roll, stood_up=False, recovery_dest=(fx, fy),
                        mp_spent=mp_spent, hexes_moved=hexes)
            return info, events

        for i, (hx, hy) in enumerate(path):
            if stop_at is not None and i == stop_at[0]:
                return stopped(i, stop_at[1])
            e = elevs[i]
            bwd = bool(bmask >> i & 1)
            hexes = dists[i]
            if b._bldg_cf[hx][hy] > 0 and e < 1:
                rec = self._roll_basement(hx, hy)
                if rec is not None:
                    basements.append(dict(rec, hex=(hx, hy)))
            if i in skids:
                _i, skid_mod, prev_facing, before, step_facing = skids[i]
                unit.place(px, py, pe)
                unit.facing = step_facing
                passed, skid_target, skid_roll = self._roll_psr(unit, skid_mod)
                if not passed:
                    return self._skid(unit, px, py, prev_facing, before, bwd,
                                      skid_target, skid_roll, skid_mod), events
                unit.facing = start_facing
            # a step of MOVE_ILLEGAL type ends the move before it (Java's
            # processSteps; a guard in play, see the docstring)
            s = _step(b, px, py, pe, hx, hy, own, bwd, 0 if unit.prone else 1, ())
            if s is None or s[3]:
                return stopped(i)
            mp_spent += s[1]
            depth = b._depth[hx][hy]
            if depth > 0 and not b.on_bridge_deck(hx, hy):
                passed, target, roll = self._roll_psr(unit, water_psr_modifier(depth))
                if not passed:
                    unit.place(px, py, pe)
                    return fall(self.moving_fall_from((px, py), (hx, hy), pe, e),
                                target, roll, "water_entry", hexes, e)
            if bwd and b._elev[px][py] + pe != b._elev[hx][hy] + e:
                passed, target, roll = self._roll_psr(unit)
                if not passed:
                    unit.place(px, py, pe)
                    if b._elev[hx][hy] < b._elev[px][py]:
                        where = self.moving_fall_from((hx, hy), (hx, hy), e, e)
                    else:
                        where = self.moving_fall_from((px, py), (px, py), pe, e)
                    return fall(where, target, roll, "backwards_elevation_change", hexes, e)
            if b._bldg_cf[hx][hy] > 0 and e < b._bldg_elev[hx][hy]:
                rec = self._pass_building_wall(unit, (hx, hy), bwd, distance=hexes)
                walls.append(dict(rec, hex=(hx, hy), distance=hexes))
                if unit.destroyed:
                    unit.place(hx, hy, e)
                    return {"stood_up": False, "recovery_dest": (hx, hy), "mp_at_fall": mp_spent,
                            "mp_spent": mp_spent, "hexes_moved": hexes,
                            "destroyed_by_wall": True}, events
            if b._bldg_cf[hx][hy] > 0 and e == b._bldg_elev[hx][hy]:
                unit.place(hx, hy, e)
                rec = self._check_for_collapse(hx, hy, True)
                if len(rec) > 1:
                    collapses.append(rec)
                if unit.prone or unit.destroyed:
                    return {"stood_up": False, "recovery_dest": (unit.x, unit.y),
                            "mp_at_fall": mp_spent, "mp_spent": mp_spent,
                            "hexes_moved": hexes}, events
            set_locations_exposure(unit, self._fall_water_depth(hx, hy), prone=False)
            px, py, pe = hx, hy, e
        if stop_at is not None:
            return stopped(len(path), stop_at[1])       # a turn after the last hex step
        unit.place(px, py, pe)
        return None, events

    def _skid(self, unit: Unit, x: int, y: int, prev_facing: int, before: int,
              backward: bool, psr_target: int, psr_roll: int, psr_modifier: int) -> dict:
        """A failed skid check: the unit falls in the hex it was leaving and
        skids on from there. Java ``MovePathHandler`` (MovePathHandler.java:
        3727-3811) and ``TWGameManager.processSkid`` (TWGameManager.java:
        4171-4879), for a biped mek under the harness options.

        - The failed roll is a fall roll in place (``doSkillCheckWhileMoving``
          with source = destination = the hex left, :3747-3752): prone, new
          facing, fall damage, the pilot's roll (``_apply_fall``).
        - Skid distance ``round((distance - 1) / 2)`` hexes (half up), in the
          direction the unit faced before the turn, reversed for a backward
          step (:3770-3783); ``delta_distance`` = the hexes moved before the
          step (:3775), the skid uses up the run MP (:3800-3805), the movement
          type is ``MOVE_SKID`` (:3778, 3807) and the turn is over (no second
          movement turn, :3809).
        - Per hex (``processSkid``): off the board, the unit is removed from
          play (``REMOVE_PUSHED``; option ``push_off_board``, default on,
          TWGameManager.java:4183-4211). Otherwise the remaining distance drops
          by 1 + the hex's terrain cost (``Hex.movementCost``: woods level,
          rough level, rubble 1; :4223). The unit comes to the floor of the
          next hex, or to a bridge deck whose exit points back at it
          (:4226-4253). Higher ground stops the skid in the hex before it with
          (tons + 19) // 20 damage in 5-point groups on the table of the side
          facing that hex (:4282-4303). A drop of more than 2 levels is a fall
          into the hex (:4434-4446, ``doEntityFallsInto``; into an empty hex
          with a rolled direction, ``doEntityFall`` at :9021 → :24911-24913).
          Water ends the skid in the water hex (:4783-4788).
        - After the last hex the mek takes ``hexes skidded x ceil(round(tons /
          10) / 2)`` damage, 5-point groups on the front table
          (:4855-4877).

        - A unit in the way (``_skid_into_unit``, :4459-4654): an accidental
          charge, or an avoid by a unit that has not moved; on a hit against a
          unit that survives it the skid ends there (``skid_stop`` "charge"),
          otherwise it goes on through the hex. After the last hex a unit
          sharing the skidder's hex is displaced (``_skid_displacement``,
          :4857-4862 → ``processSkidDisplacement`` :4100-4139).

        - A building whose top is above the skid's elevation (buildings step
          B2, :4450-4456, 4657-4731; ``_skid_into_building``): the skid
          enters it, at ``min(altitude, the hex's own top)`` (:4233-4242) --
          inside, on the ground floor from the street. Unless a charge hit a
          unit in the hex first, the building takes the charge damage and the
          unit ``ceil(tons / 10)`` on one location of the side facing the
          hex, and is placed inside; a building still standing ends the skid
          (units at the skidder's level are displaced, the basement is
          rolled, the building is checked for a collapse under the load); at
          CF 0 the hex collapses at once on the unit and the skid goes on.

        **Not ported**: a bridge hex entered across its exits (Java: the unit
        goes under the bridge) is entered on the deck, the only place the sim
        has; a building whose roof the skid crosses or ends on is not checked
        for collapse under the load (``checkForCollapse``, :4744-4750).

        **Approximate, not Java-checked**: a drop of more than 2 levels is the
        sim's ``_apply_fall`` from the unit's altitude to the hex's level, so
        the fall height leaves out the water depth Java adds (its height runs
        to the hex's floor, :8976-8979), and Java's check for a unit in the
        hex fallen into (``getAFFATarget``, :8997) is not made; a building
        whose roof the skid crosses or ends on is not checked for collapse
        (``checkForCollapse``, :4740-4745).

        The in-place fall of the failed roll runs from ``lastElevation`` to
        the hex's floor (MovePathHandler.java:3747-3752 ->
        ``doEntityFallsInto``, TWGameManager.java:9672-9676): 0 on the
        ground, in water and on a roof, the deck's elevation + the water's
        depth on a bridge deck (checked on BattleForce 2's deck (2, 6),
        ``test_skid_unit``). On a bridge-deck hex the rule assumes the fall is
        onto the deck: Java decides that from the unit's elevation (the
        step's, MovePathHandler.java:3604; ``doEntityFall`` lands it on the
        bridge when it equals the deck's, TWGameManager.java:24909-24934).
        That holds on BattleForce 2's (2, 6), the only deck on a supported
        board, where the sim's unit is always on the deck.
        """
        from types import SimpleNamespace
        from megamek_gym.sim.firing import determine_hit_side

        board = self.board
        # the fall in place starts at lastElevation (MovePathHandler.java:
        # 3747-3752) and runs to the hex's floor (TWGameManager.java:
        # 9672-9676): elevation + water depth, 0 on the ground, in water and
        # on a roof; on a bridge deck the deck's elevation + the water under
        # it (T-705)
        deck_height = None
        if board.on_bridge_deck(x, y):
            deck_height = board._bridge_elev[x][y] + board._depth[x][y]
        info = self._apply_fall(unit, x, y, 0, 0, psr_target=psr_target, to_floor=deck_height)
        info.update(skid=True, psr_reason="running & turning on pavement",
                    psr_modifier=psr_modifier, psr_target=psr_target, psr_roll=psr_roll,
                    stood_up=False, mp_at_fall=unit.run_mp, mp_spent=unit.run_mp,
                    hexes_moved=before)
        distance = (before + 1) // 2        # Math.round(d / 2.0)
        direction = (prev_facing + 3) % 6 if backward else prev_facing
        info["skid_direction"] = direction
        info["skid_distance"] = distance
        tons = unit.template.tonnage
        nb_table = board.neighbor_table

        cx, cy = x, y
        # prevStep.getElevation() (MovePathHandler.java:2589): the unit's
        # elevation in the hex left (the fall in place keeps it); on a roof
        # the hex's own top, not the building group's highest
        elevation = unit_elevation(unit, board)
        skidded = 0
        stop = None
        while not unit.destroyed and distance > 0:
            nx, ny = nb_table[cx][cy][direction]
            if nx < 0:
                unit.destroyed = True
                unit.pushed_off_board = True
                stop = "off_board"
                break
            cost = board._rough_level[nx][ny]
            terr = board._terr[nx][ny]
            if terr == int(Terrain.LIGHT_WOODS):
                cost += 1
            elif terr == int(Terrain.HEAVY_WOODS):
                cost += 2
            elif terr == int(Terrain.RUBBLE):
                cost += 1
            distance -= cost + 1
            cur_alt = elevation + board._elev[cx][cy]
            level = board._elev[nx][ny]
            floor = level - board._depth[nx][ny]
            next_alt = floor
            # the hex's own BLDG_ELEV (nextHex.terrainLevel, :4234-4241)
            bldg_elev = board._bldg_elev[nx][ny] if board._bldg_cf[nx][ny] > 0 else 0
            if bldg_elev and cur_alt >= floor:
                next_alt = min(cur_alt, level + bldg_elev)
            if (board._bridge_cf[nx][ny] > 0
                    and board._bridge_exits[nx][ny] >> ((direction + 3) % 6) & 1):
                next_alt = min(cur_alt, max(next_alt, level + board._bridge_elev[nx][ny]))
            next_elev = next_alt - level
            side_from = SimpleNamespace(x=nx, y=ny)
            if cur_alt < next_alt:
                # skidded into higher terrain: stays, weight / 20 damage
                self._apply_fall_damage(
                    unit, (int(tons) + 19) // 20,
                    determine_hit_side(side_from, unit, board))
                stop = "terrain"
                break
            if cur_alt > next_alt + 2:
                # off a drop of more than a mek's 2 levels: a fall into the
                # hex. Java ``doEntityFallsInto`` (TWGameManager.java:4439)
                # falls into the lower hex with a rolled direction
                # (``doEntityFall``, :9021 → :24911-24913), as the sim's fall
                # here; it also checks for a unit below (:8997, not here) and
                # its height runs to the hex's floor (water depth included,
                # :8976-8979; the sim's to its level). Not Java-checked
                # (BattleForce 2 has six such hex pairs).
                drop = self._apply_fall(unit, nx, ny, cur_alt, max(next_alt, level))
                info["skid_fall"] = drop
                stop = "drop"
                break
            # a building at a higher level than the skid (:4450-4456)
            into_building = bool(bldg_elev) and next_elev < bldg_elev
            stop_here = False
            charge_hit = False      # bldgSuffered (:4606)
            for other in self._units_in_the_way(unit, nx, ny, next_elev):
                enc = self._skid_into_unit(unit, other, (cx, cy), (nx, ny), elevation,
                                           direction, before)
                info.setdefault("skid_units", []).append(enc)
                stop_here = stop_here or enc["stops_skid"]
                charge_hit = charge_hit or bool(enc.get("charge", {}).get("hit"))
            if into_building:
                rec = self._skid_into_building(unit, (nx, ny), next_elev, direction, before,
                                               charge_hit, info)
                info["skid_building"] = rec
                stop_here = stop_here or rec["stops_skid"]
                if stop_here:
                    stop = "building"
                    break
            if stop_here:
                stop = "charge"
                break
            cx, cy, elevation = nx, ny, next_elev
            # seated where the hex implies (deck, roof, bottom, rubble); the
            # skid's own ``next_elev`` beneath a bridge it did not enter by an
            # exit is not kept (the sim has no unit under a bridge)
            place_unit(unit, board, nx, ny)
            skidded += 1
            if board._bridge_cf[nx][ny] > 0 and next_elev < board._bridge_elev[nx][ny]:
                info["skid_under_bridge"] = True
            if board._depth[nx][ny] > 0:
                # "water ends the skid" (:4783-4788): any hex with water, a
                # bridge over it or not
                stop = "water"
                break
        if not unit.pushed_off_board:
            # a unit left in the skidder's hex is pushed out (:4857-4862)
            self._skid_displacement(unit, direction, info)
        info["skid_hexes"] = skidded
        info["skid_stop"] = stop or "distance"
        info["recovery_dest"] = (unit.x, unit.y)
        if not unit.pushed_off_board:
            damage = skidded * math.ceil(int(tons / 10.0 + 0.5) / 2.0)
            info["skid_damage"] = damage
            if damage > 0:
                self._apply_fall_damage(unit, damage, "front")
        return info

    # ------------------------------------------------------------------
    # A skid into a unit: the accidental charge and displacement
    # (TWGameManager.processSkid :4459-4654, resolveChargeDamage
    # :15290-15594, doEntityDisplacement :9174-9465, processSkidDisplacement
    # :4100-4139; Compute.isValidDisplacement / getValidDisplacement,
    # Compute.java:944-1047)
    # ------------------------------------------------------------------

    def _units_in_the_way(self, unit: Unit, nx: int, ny: int, next_elev: int) -> list:
        """The units in hex (nx, ny) a skid into it at elevation *next_elev*
        meets (``game.getEntities(nextPos)``, :4461-4472): every other unit
        there but one whose base is above the skidder's top (a prone mek's
        height 0) or whose top is below the skidder's base. Read when the skid
        reaches the hex: a unit the skid displaced or destroyed earlier is
        where it is now."""
        out = []
        for other in (self.rl_unit, *self.opp_units):
            if other is unit or other.destroyed or not other.deployed:
                continue
            if (other.x, other.y) != (nx, ny):
                continue
            o_elev = unit_elevation(other, self.board)
            if o_elev > next_elev + (0 if unit.prone else 1):
                continue
            if o_elev + (0 if other.prone else 1) < next_elev:
                continue
            out.append(other)
        return out

    def _skid_into_unit(self, unit: Unit, other: Unit, cur: tuple[int, int],
                        nxt: tuple[int, int], elevation: int, direction: int,
                        before: int) -> dict:
        """One unit in a skid's way (TWGameManager.java:4466-4639), in Java's
        dice order:

        1. A unit that has not moved this phase (``isDone``, :4475) tries to
           avoid it: its base piloting roll + 0 "avoiding collision"
           (:4492-4493), 2d6; at or above, it steps aside: the skid goes on
           through its hex and its turn comes next (``removeTurnFor`` +
           ``insertNextTurn``, :4512-4513, :4648-4654; ``_skid_avoiders``).
           An automatic base (unconscious, shut down, ...) rolls no dice and
           cannot avoid (:4494-4500).
        2. Otherwise the accidental charge (:4523-4596): to-hit
           (``melee.skid_charge_to_hit``), 2d6 rolled whatever the target
           number (an impossible charge misses, :4531, 4542-4543). On a hit
           (``resolveChargeDamage``, :15290-15594): the attacker's damage
           first, 5-point clusters on the charge's hit table and the side of
           the attacker facing the target (:15371-15419), then the target's
           (:15470-15542); then, when the target can be displaced one hex on
           in the skid's direction (``Compute.isValidDisplacement``), the
           target is displaced there with a +2 "was charged" piloting roll and
           the attacker into the target's hex with none (a prone attacker has
           no "charging" roll, :15298-15302; :15576-15584). The attacker ends
           in the target's hex in any case (:4642-4647).
        3. A target that has not moved resolves its piloting rolls at once
           (:4589-4594); one that has keeps them for the end of the phase.
        4. The skid ends here on a hit on a target still in the game
           (:4580-4584); after an avoid, a miss, or a target destroyed or
           pushed off the board it goes on through the hex.
        """
        from megamek_gym.sim.game_psr import psr_base_target
        from megamek_gym.sim.melee import charge_damage, roll_charge_location, skid_charge_to_hit
        from megamek_gym.sim.unit import AUTOMATIC_FAIL
        board = self.board
        enc = {"target": other.entity_id, "hex": nxt, "target_moved": other.moved_this_phase,
               "stops_skid": False}
        if not other.moved_this_phase:
            base = psr_base_target(other)
            if base >= AUTOMATIC_FAIL:
                enc["avoid"] = {"target": base, "roll": None, "passed": False}
            else:
                roll = d6(2, self.rng)
                enc["avoid"] = {"target": base, "roll": roll, "passed": roll >= base}
                if roll >= base:
                    self._skid_avoiders.append(other.entity_id)
                    return enc
        tn, table, side = skid_charge_to_hit(unit, other, board, cur, elevation,
                                             unit_elevation(other, board))
        roll = d6(2, self.rng)
        hit = tn is not None and roll >= tn
        charge = {"tn": tn, "roll": roll, "hit": hit, "table": table, "side": side}
        enc["charge"] = charge
        if hit:
            to_target, to_attacker = charge_damage(unit, other, before)
            charge["damage"] = to_target
            charge["damage_taken"] = to_attacker
            a_side = determine_hit_side(_At(*nxt), unit, board)
            dmg = to_attacker
            while dmg > 0:
                cluster = min(5, dmg)
                dmg -= cluster
                loc, tac = roll_charge_location(table, a_side, self.rng)
                apply_damage(unit, loc, cluster, rear=(a_side == "rear"), rng=self.rng,
                             is_tac=tac, eject_board=board)
            dmg = to_target
            while dmg > 0:
                cluster = min(5, dmg)
                dmg -= cluster
                loc, tac = roll_charge_location(table, side, self.rng)
                apply_damage(other, loc, cluster, rear=(side == "rear"), rng=self.rng,
                             is_tac=tac, eject_board=board)
            tgt_dest = board.neighbor_table[nxt[0]][nxt[1]][direction]
            if self._valid_displacement(other, nxt, tgt_dest):
                enc["target_displaced"] = self._displace(other, nxt, tgt_dest, ("was charged", 2))
                enc["attacker_displaced"] = self._displace(unit, cur, nxt, None)
            if (unit.x, unit.y) != nxt:
                # "set the entities position to that hex's coords" (:4642-4647):
                # the position only, the elevation number kept
                unit.place(nxt[0], nxt[1], unit_elevation(unit, board))
        if not other.moved_this_phase:
            falls = self._resolve_pending_psrs(other)
            other.apply_damage_marks()
            if falls:
                enc["target_falls"] = falls
        enc["stops_skid"] = hit and not other.destroyed
        return enc

    def _stacked_with(self, unit: Unit, climb: bool = False) -> Unit | None:
        """Java ``Compute.stackingViolation(game, entity, its hex, null,
        climb, false)`` for a mek of the sim: another unit in its hex at a
        level it occupies (``_stacking_violation``)."""
        return self._stacking_violation(unit, (unit.x, unit.y), climb)

    def _stacking_violation(self, unit: Unit, dest: tuple[int, int],
                            climb: bool = False) -> Unit | None:
        """Java ``Compute.stackingViolation`` (Compute.java:552-680) with
        climb mode *climb* (off unless asked), for a mek entering *dest* from its hex at its
        elevation: the first other mek in *dest* whose levels overlap the
        ones it would occupy (``calcElevation`` of the step; a mek inside a
        building occupies one level, else its height too). Off building hexes
        every unit of the sim stands at the one level its hex implies (no
        unit under a bridge), so any other unit in the hex is the violation,
        as before buildings step B2."""
        board = self.board
        others = [o for o in (self.rl_unit, *self.opp_units)
                  if o is not unit and not o.destroyed and o.deployed and (o.x, o.y) == dest]
        if not others:
            return None
        src = (unit.x, unit.y)
        if board._bldg_cf[dest[0]][dest[1]] <= 0 and board._bldg_cf[src[0]][src[1]] <= 0:
            return others[0]
        e = unit_elevation(unit, board)
        low = calc_elevation(board, src, dest, e, climb, e)
        high = low + (0 if in_building_at(board, e, *dest) else (0 if unit.prone else 1))
        for o in others:
            o_low = unit_elevation(o, board)
            o_high = o_low + (0 if in_building(o, board) else (0 if o.prone else 1))
            if low <= o_high and high >= o_low:
                return o
        return None

    def _valid_displacement(self, unit: Unit, src: tuple[int, int],
                            dest: tuple[int, int]) -> bool:
        """Java ``Compute.isValidDisplacement`` (Compute.java:953-1014) for a
        mek: off the board is valid (option ``push_off_board``, on); not into
        prohibited terrain (``entity.isLocationProhibited(dest)``, Compute.java:
        979-986, read at the unit's own elevation, Entity.java:3753-3755:
        ``Mek.isLocationProhibited`` refuses impassable terrain and woods /
        jungle above level 2, which no supported board has, and water deeper
        than 1 to a mek at elevation -1 that is not prone, Mek.java:4317-4321:
        a standing mek in depth-1 water); not up
        more than 2 levels from floor to floor (``elevationOccupied`` = the
        hex's floor, buildings left out; the intervening hexes of two adjacent
        hexes are the two); a unit in the destination only if it can be
        displaced on in the same direction."""
        board = self.board
        if dest[0] < 0:
            return True

        if (not unit.prone and unit_elevation(unit, board) == -1
                and board._depth[dest[0]][dest[1]] > 1):
            return False

        def floor(x: int, y: int) -> int:
            return board._elev[x][y] - board._depth[x][y]

        if floor(*dest) - floor(*src) > 2:
            return False
        # a unit in the way at the levels the unit would occupy
        # (Compute.stackingViolation(game, entityId, dest, false), :1006-1010)
        other = self._stacking_violation(unit, dest)
        if other is not None:
            direction = board.neighbor_table[src[0]][src[1]].index(dest)
            return self._valid_displacement(
                other, dest, board.neighbor_table[dest[0]][dest[1]][direction])
        return True

    def _get_valid_displacement(self, unit: Unit, src: tuple[int, int],
                                direction: int) -> tuple[int, int] | None:
        """Java ``Compute.getValidDisplacement`` (Compute.java:1021-1047): the
        first valid displacement of the hexes around *src*, the direction
        first, then +1, -1, +2, -2, back; None if there is none."""
        nb = self.board.neighbor_table[src[0]][src[1]]
        for offset in (0, 1, 5, 2, 4, 3):
            dest = nb[(direction + offset) % 6]
            if self._valid_displacement(unit, src, dest):
                return dest
        return None

    def _displace(self, unit: Unit, src: tuple[int, int], dest: tuple[int, int],
                  psr: tuple[str, int] | None) -> dict:
        """Java ``doEntityDisplacement`` (TWGameManager.java:9174-9465) for a
        mek of the sim:

        - off the board: removed from play (``REMOVE_PUSHED``, :9178-9206);
        - moved into the hex (:9234-9235), its locations' exposure set
          (``doSetLocationsExposure``, :9285), *psr* queued when it stands
          (``game.addPSR``, :9306-9312), and in water (:9341-9346; a bridge
          deck too: Java reads the hex's water level) an immediate piloting
          roll, base + the depth's modifier (``checkWaterMove`` →
          ``doSkillCheckInPlace``, which a prone mek skips, :8697-8699),
          failed: a fall in place.

        - into or out of a building hex (buildings step B2, :9261-9321): the
          elevation of Java's step with climb mode off (``calcElevation``,
          ``elevation.calc_elevation``): from the street onto the ground
          floor. Into a building whose top is above the unit's elevation: the
          wall (``_pass_building_wall``: a piloting roll, its damage, the CF
          the wall costs); into any building hex, its collapse check under
          the load (``_check_for_collapse``); then, on the ground floor, the
          basement roll (``_roll_basement``).

        **Not Java's, flagged in the record**: a drop of more than one level
        (``fallElevation > 1``, :9216-9228: Java's ``doEntityFallsInto``) is
        the sim's fall from the source's height to the hex's level, as the
        skid's own drop (``_skid``), with no check for a unit below; a unit in
        the destination (the domino effect, :9265-9282, :9351-9462) is not
        moved on.
        """
        board = self.board
        rec = {"from": src, "to": dest}
        if dest[0] < 0:
            unit.destroyed = True
            unit.pushed_off_board = True
            rec["pushed_off_board"] = True
            return rec
        sx, sy = src
        dx, dy = dest
        e = unit_elevation(unit, board)
        # the hex's own BLDG_ELEV (destHex.terrainLevel, :9216)
        bldg = board._bldg_elev[dx][dy] if board._bldg_cf[dx][dy] > 0 else 0
        src_alt = board._elev[sx][sy] + e
        fall = src_alt - (board._elev[dx][dy] + bldg)
        if fall > 1:
            rec["unported"] = "displacement fall"
            rec["fall"] = self._apply_fall(unit, dx, dy, src_alt, board._elev[dx][dy])
            return rec
        if board._bldg_cf[dx][dy] > 0 or board._bldg_cf[sx][sy] > 0:
            # entity.setElevation(entity.calcElevation(srcHex, destHex)) (:9235)
            unit.place(dx, dy, calc_elevation(board, src, dest, e, False, e))
            if board._bldg_cf[dx][dy] > 0:
                if board._bldg_elev[dx][dy] > e:
                    # "whoops, into the building we go" (:9238-9250)
                    backwards = abs(unit.facing - board.neighbor_table[sx][sy].index(dest)) == 3
                    rec["wall"] = self._pass_building_wall(unit, dest, backwards)
                rec["collapse"] = self._check_for_collapse(dx, dy, True)
        else:
            place_unit(unit, board, dx, dy)
        if self._stacked_with(unit) is not None:
            rec["unported"] = "domino"
        set_locations_exposure(unit, self._fall_water_depth(dx, dy))
        if board._bldg_cf[dx][dy] > 0 and unit_elevation(unit, board) == 0:
            # the basement roll of a unit displaced onto the ground floor (:9286-9294)
            basement = self._roll_basement(dx, dy)
            if basement is not None:
                rec["basement_roll"] = basement
        if psr is not None and not unit.prone:
            unit.pending_psrs.append(psr)
        depth = board._depth[dx][dy]
        if depth > 0 and not unit.prone:
            # checkWaterMove(waterDepth, entity.moved) (TWGameManager.java:
            # 9963-9967): a unit that jumped this turn takes the jump's flat 0
            mod = (jump_water_psr_modifier(depth) if unit.movement_type == "jump"
                   else water_psr_modifier(depth))
            target = self.piloting_target(unit, mod)
            roll = d6(2, self.rng)
            rec["water_psr"] = {"target": target, "roll": roll}
            if roll < target:
                elev = board.elevation(dx, dy)
                rec["fall"] = self._apply_fall(unit, dx, dy, elev, elev, psr_target=target)
        return rec

    # ------------------------------------------------------------------
    # Buildings: a skid into one, the wall, the basement, collapses
    # (buildings step B2: TWGameManager.processSkid :4684-4758,
    # passBuildingWall :27536-27647, checkBuildingCollapseWhileMoving
    # :27658-27672; Building.rollBasement Building.java:315-346;
    # BuildingCollapseHandler.java:96-577; megamek 0f4d8ec25c)
    # ------------------------------------------------------------------

    def _apply_building_damage(self) -> None:
        """``applyBuildingDamage`` (TWGameManager.java:27826-27897) at the end
        of the movement phase (TWPhaseEndManager.java:117, ahead of the
        piloting rolls), the firing phase (:155-158), the physical phase
        (:182-186) and the end phase (TWPhasePreparationManager.java:212):
        every building hex at CF 0 collapses on whoever is in it
        (``_collapse_building_hex``: a unit in the basement is crushed); every
        other hex whose CF changed in the phase takes its current CF as its
        phase CF and is checked for a collapse under its load
        (``checkForCollapse(..., false)``). The CF changes: in movement a skid
        into a building, a wall, a basement collapse (buildings step B2); in
        firing what a building absorbs of a hit on a unit inside it, a hit on
        a building's partial cover and a miss at an adjacent unit inside
        (``firing.resolve_volley`` / ``damage_building_at``, B4: no longer in
        ``firing.apply_damage``; that phase still collapses a hex at CF 0 at
        once, scope step B5); in the physical phase Princess's attack on the
        building (``melee.resolve_building_attack_decl``)."""
        board = self.board
        if not board.has_any_building:
            return
        collapse, update = [], []
        for x in range(board.width):
            for y in range(board.height):
                if board._bldg_group[x][y] < 0:
                    continue
                if board._bldg_cf[x][y] == 0:
                    collapse.append((x, y))
                elif board._bldg_phase_cf[x][y] != board._bldg_cf[x][y]:
                    board._bldg_phase_cf[x][y] = board._bldg_cf[x][y]
                    update.append((x, y))
        for x, y in collapse:
            if board._bldg_group[x][y] >= 0:
                self._collapse_building_hex(x, y)
        for x, y in update:
            if board._bldg_group[x][y] >= 0:
                self._check_for_collapse(x, y, False)

    def _units_in_hex(self, x: int, y: int) -> list:
        """The units Java's position map holds at (x, y) (removed and
        destroyed units left out), in the sim's unit order."""
        return [u for u in (self.rl_unit, *self.opp_units)
                if not u.destroyed and u.deployed and (u.x, u.y) == (x, y)]

    def _skid_into_building(self, unit: Unit, nxt: tuple[int, int], next_elev: int,
                            direction: int, before: int, charge_hit: bool,
                            info: dict) -> dict:
        """A skid into a building at a level below its top (``processSkid``,
        TWGameManager.java:4684-4758), after the units in the hex were met:

        1. Unless a charge hit one of them (``bldgSuffered``, :4702): the
           building takes ``ChargeAttackAction.getDamageFor`` = ceil(tons / 10
           x (hexes moved - 1)), 0 hexes counting as 1 (``damageBuilding``:
           the CF only, :27940-28002), and the unit ``getDamageTakenBy`` =
           ceil(tons / 10) on one location of the side facing the hex
           (``entity.sideTable(nextPos)``), both halved with a wet centre
           torso (``melee.charge_damage``); the unit is placed in the hex at
           the skid's elevation, inside (:4721-4724).
        2. A building that still has CF ends the skid (:4736-4753): the units
           at the skidder's level are displaced (``processSkidDisplacement``,
           :4742), the hex's basement is rolled (:4747), and the hex is
           checked for a collapse under the load
           (``checkBuildingCollapseWhileMoving`` -> ``checkForCollapse(bldg,
           nextPos, true)``, :4753): a load on the ground floor above the CF
           collapses the basement (``_collapse_basement``).
        3. At CF 0 the hex collapses at once on whoever is in it
           (``checkForCollapse``, :4756; ``_collapse_building_hex``) and the
           skid goes on (no stop)."""
        from megamek_gym.sim.melee import charge_damage
        board = self.board
        nx, ny = nxt
        rec = {"hex": nxt, "elevation": next_elev, "stops_skid": False}
        if not charge_hit:
            to_bldg, to_unit = charge_damage(unit, unit, before)
            rec["charge"] = to_bldg
            rec["taken"] = to_unit
            if to_bldg > 0:
                board.damage_building(nx, ny, to_bldg, collapse=False)
            side = determine_hit_side(_At(nx, ny), unit, board)
            loc, is_tac = roll_hit_location(side, self.rng)
            apply_damage(unit, loc, to_unit, rear=(side == "rear"),
                         rng=self.rng, is_tac=is_tac, eject_board=board)
            unit.place(nx, ny, next_elev)
        if board._bldg_cf[nx][ny] > 0:
            rec["stops_skid"] = True
            self._skid_displacement(unit, direction, info)
            basement = self._roll_basement(nx, ny)
            if basement is not None:
                rec["basement_roll"] = basement
            rec["collapse"] = self._check_for_collapse(nx, ny, True)
        else:
            rec["collapse"] = self._check_for_collapse(nx, ny, True)
        rec["cf"] = board._bldg_cf[nx][ny]
        return rec

    def _roll_basement(self, x: int, y: int) -> dict | None:
        """``Building.rollBasement`` (Building.java:318-340, the table
        ``basementTypeForRoll`` :352-362, TW p.179): the first time it is
        asked for a hex whose basement is UNKNOWN, 2d6: 2 two deep (feet), 3
        one deep (feet), 4 or 10 one deep, 9 one deep for infantry only
        (upstream ``814b2e357f``; a mek never enters it, but ``Hex.depth(true)``
        counts it: ``BASEMENT_DEPTH`` 1, e.g. an in-place fall from height 1),
        11 one deep (head), 12 two deep (head), else none. None when it was
        rolled before (no dice)."""
        board = self.board
        if board._bldg_basement[x][y] != BASEMENT_UNKNOWN:
            return None
        roll = d6(2, self.rng)
        kind = {2: BASEMENT_TWO_DEEP_FEET, 3: BASEMENT_ONE_DEEP_FEET,
                4: BASEMENT_ONE_DEEP_NORMAL, 9: BASEMENT_ONE_DEEP_NORMAL_INFANTRY_ONLY,
                10: BASEMENT_ONE_DEEP_NORMAL,
                11: BASEMENT_ONE_DEEP_HEAD, 12: BASEMENT_TWO_DEEP_HEAD}.get(roll, BASEMENT_NONE)
        board._bldg_basement[x][y] = kind
        return {"roll": roll, "basement": BASEMENT_NAMES[kind]}

    def _pass_building_wall(self, unit: Unit, dest: tuple[int, int], backwards: bool,
                            distance: int = 1) -> dict:
        """``passBuildingWall`` (TWGameManager.java:27565-27647) for a mek
        entering *dest* after *distance* hexes this move (1 for a
        displacement; a step of a move: ``MoveStep.getDistance``, the hexes
        moved so far with this one, MovePathHandler.java:3528-3536): a piloting
        roll, ``Entity.rollMovementInBuilding`` (Entity.java:8773-8860): the
        base roll + 0 light / 1 medium / 2 heavy / 5 hardened + the distance
        modifier (3-4 hexes +1 ... 25+ +6; ``inside.building_roll_target``),
        made with no fall (``doSkillCheckWhileMoving``, isFallRoll false);
        failed: ceil(current CF / 10) to the unit, one location, the front
        table (the rear moving backwards). The building then takes
        ceil(tons / 10) off its CF, whatever the roll."""
        from megamek_gym.sim.inside import TYPE_ROLL_MOD, distance_roll_mod
        board = self.board
        dx, dy = dest
        mod = TYPE_ROLL_MOD.get(board._bldg_type[dx][dy], 0) + distance_roll_mod(distance)
        target = self.piloting_target(unit, mod)
        roll = d6(2, self.rng)
        rec = {"target": target, "roll": roll, "passed": roll >= target}
        if roll < target:
            damage = math.ceil(board._bldg_cf[dx][dy] / 10.0)
            rec["damage"] = damage
            if damage > 0:
                side = "rear" if backwards else "front"
                loc, is_tac = roll_hit_location(side, self.rng)
                apply_damage(unit, loc, damage, rear=backwards, rng=self.rng,
                             is_tac=is_tac, eject_board=board)
        to_bldg = math.ceil(unit.template.tonnage / 10.0)
        board.damage_building(dx, dy, to_bldg, collapse=False)
        rec["cf"] = board._bldg_cf[dx][dy]
        return rec

    def _check_for_collapse(self, x: int, y: int, because_of_damage: bool) -> dict:
        """``BuildingCollapseHandler.checkForCollapse`` (:96-269) for a
        building hex: at CF 0 (*because_of_damage*) the hex collapses.
        Otherwise the units in the hex load its floors (each at its own
        elevation, the roof the top floor; units below the ground floor are
        not counted): a load above the current CF on a floor above the
        ground collapses the hex; on the ground floor it collapses the
        basement (``_collapse_basement``) unless that already happened. The
        check runs twice (``recheckLoop``, :151-247): with the basement
        flagged in the first pass, the second collapses it again -- every
        unit in the hex falls a second time and the CF is taken off again,
        as Java's records show (bridge-fields entry, "Java runs a basement
        collapse twice"). Returns what happened."""
        board = self.board
        rec = {"hex": (x, y)}
        if board._bldg_group[x][y] < 0:
            return rec
        cf = board._bldg_cf[x][y]
        collapse = because_of_damage and cf <= 0
        units = self._units_in_hex(x, y)
        if units:
            floors = max(0, board._bldg_elev[x][y])
            basement_collapse = False
            basement_map = False
            # the units that may fall into the basement: every unit seen on
            # the ground floor, in either pass (``basement``, declared outside
            # the recheck loop, :149): a unit the first pass left on the
            # ground floor is in it twice in the second
            basement: list = []
            recheck = True
            for _pass in range(2):
                if not recheck:
                    break
                recheck = False
                loads = [0.0] * (floors + 1)
                for u in list(units):
                    if collapse:
                        break
                    e = unit_elevation(u, board)
                    if e > floors:
                        continue
                    if e == 0:
                        basement.append(u)
                    if e < 0:
                        continue
                    loads[e] += u.template.tonnage
                    if loads[e] > cf:
                        if e != 0:
                            collapse = True
                        elif not board._bldg_basement_collapsed[x][y]:
                            basement_collapse = True
                if basement_collapse:
                    basement_map = True
                if basement_map and board._bldg_basement[x][y] != BASEMENT_NONE and not collapse:
                    rec.setdefault("basement_collapses", []).append(
                        self._collapse_basement(x, y, basement))
                    if cf == 0:
                        collapse = True
                    else:
                        recheck = True
        if collapse:
            rec["collapse"] = self._collapse_building_hex(x, y)
        return rec

    def _collapse_basement(self, x: int, y: int, units: list) -> dict:
        """``BuildingCollapseHandler.collapseBasement`` (:290-391), called with
        ``checkForCollapse``'s basement map: the basement is marked collapsed
        (``Building.collapseBasement``, a no-op when it already was), every
        unit of *units* (the units seen on the ground floor) falls in turn
        (highest first; ``_basement_fall``) and the CF loses round(tons / 10)
        per fall, twice for a two-deep basement; CF and phase CF are set to
        what is left (not below 0). A basement rolled none, or for infantry
        only: no fall, no CF lost."""
        board = self.board
        kind = board._bldg_basement[x][y]
        running = board._bldg_cf[x][y]
        rec = {"hex": (x, y), "cf_before": running, "falls": []}
        if kind == BASEMENT_NONE:
            return rec
        if kind != BASEMENT_ONE_DEEP_NORMAL_INFANTRY_ONLY:
            board._bldg_basement_collapsed[x][y] = True
        units = sorted(units, key=lambda u: -unit_elevation(u, board))
        for u in units:
            cf_damage = int(u.template.tonnage / 10.0 + 0.5)       # ceil(Math.round(w / 10))
            if kind == BASEMENT_ONE_DEEP_NORMAL_INFANTRY_ONLY:
                continue
            rec["falls"].append(self._basement_fall(u, x, y))
            running -= cf_damage * (2 if kind in (BASEMENT_TWO_DEEP_FEET, BASEMENT_TWO_DEEP_HEAD) else 1)
        board._bldg_cf[x][y] = board._bldg_phase_cf[x][y] = max(0, running)
        rec["cf"] = board._bldg_cf[x][y]
        return rec

    def _basement_fall(self, unit: Unit, x: int, y: int) -> dict:
        """A unit's fall in a basement collapse: ``doEntityFall(entity,
        coords, 0, Compute.d6(), psr, true, false)`` (BuildingCollapseHandler
        .java:327-358 -> TWGameManager.java:24451-24845). The direction die is
        a d6 (1-6, not d6 - 1): 1-2 right side, 3 rear, 4-5 left, 6 front; the
        unit turns by it. On the ground floor of a collapsed basement it falls
        to the basement's floor (elevation -depth), the damage height is the
        depth, and the hit table is the kick table for a "feet" basement, the
        punch table for a "head" one; anywhere else (in the basement already:
        the second pass) it stays at its elevation with damage height 0 on the
        normal table. Damage round(tons /
        10) x (height + 1) in 5-point groups; the pilot's roll to avoid damage
        from the base roll (fall height 0); pending piloting rolls dropped
        (``resetPSRs``). A basement not yet rolled (UNKNOWN: Java's hex has no
        basement terrain, ``depth(true)`` 0) stops the fall after the die:
        Java logs an error and returns (:24549-24554)."""
        from megamek_gym.sim.melee import roll_charge_location
        from megamek_gym.sim.crew import pilot_avoid_fall_damage
        board = self.board
        avoid = fall_avoid_target(unit, None)
        die = d6(1, self.rng)
        side = {1: "right", 2: "right", 3: "rear", 4: "left", 5: "left"}.get(die, "front")
        unit.fell = True
        # in the basement map every unit was on the ground floor when it was
        # put there: below the building's top, so it keeps its elevation
        # (``newElevation = entity.getElevation()``, :24529-24532)
        e = new_e = unit_elevation(unit, board)
        rec = {"unit": unit.entity_id, "die": die, "facing_before": unit.facing}
        height, table = 0, "normal"
        kind = board._bldg_basement[x][y]
        if (kind not in (BASEMENT_NONE, BASEMENT_ONE_DEEP_NORMAL_INFANTRY_ONLY) and e == 0
                and board._bldg_basement_collapsed[x][y]):
            if board.basement_depth(x, y) + board._depth[x][y] == 0:
                rec["no_fall"] = "basement not rolled"
                return rec
            height = BASEMENT_DEPTH[kind]
            new_e -= height
            if kind in (BASEMENT_TWO_DEEP_FEET, BASEMENT_ONE_DEEP_FEET):
                table = "kick"
            elif kind in (BASEMENT_ONE_DEEP_HEAD, BASEMENT_TWO_DEEP_HEAD):
                table = "punch"
        damage = int(unit.template.tonnage / 10.0 + 0.5) * (height + 1)
        unit.prone = True
        unit.place(x, y, new_e)
        unit.facing = (unit.facing + die) % 6
        rec.update(elevation=new_e, facing=unit.facing, damage=damage, table=table, side=side)
        while damage > 0:
            cluster = min(5, damage)
            damage -= cluster
            loc, tac = roll_charge_location(table, side, self.rng)
            apply_damage(unit, loc, cluster, rear=(side == "rear"), rng=self.rng,
                         is_tac=tac, eject_board=board)
        set_locations_exposure(unit, 0)
        rec.update(pilot_avoid_fall_damage(unit, avoid, 0, self.rng))
        unit.pending_psrs = []
        return rec

    def _collapse_building_hex(self, x: int, y: int) -> dict:
        """``BuildingCollapseHandler.collapseBuilding`` (:405-577) for one
        building hex: the hex becomes rubble; each unit in it (highest first)
        -- a unit in the basement is destroyed ("Crushed under building
        rubble") -- takes ceil(phase CF x (floors - its floor) / 10), the roof
        counting as the top floor, in 5-point groups on the front side of the
        normal table on the roof and the punch table below it; a unit above
        the ground then falls in place (+1 with 20+ damage). When more than
        half of the building's hexes are gone, every other hex of it
        collapses the same way.

        Not Java-checked: the fall of a unit above the ground floor is the
        sim's ``_apply_fall`` from its elevation to the rubble (Java
        ``doEntityFallsInto`` also looks for a unit below, :8997)."""
        board = self.board
        phase_cf = board._bldg_phase_cf[x][y] if board._bldg_group[x][y] >= 0 else 0
        floors = max(board._bldg_elev[x][y], 0)
        group = board._bldg_group[x][y]
        units = sorted(self._units_in_hex(x, y), key=lambda u: -unit_elevation(u, board))
        if group >= 0:
            board.collapse_building(x, y)
            self._board_hexes = None
        rec = {"hex": (x, y), "phase_cf": phase_cf, "units": []}
        for u in units:
            e = unit_elevation(u, board)
            floor = e
            urec = {"unit": u.entity_id, "elevation": e}
            if floor < 0:
                u.destroyed = True
                urec["crushed"] = True
            if floor > floors:
                rec["units"].append(urec)
                continue
            if floor == floors:
                floor -= 1
            damage = math.ceil(phase_cf * (floors - floor) / 10.0)
            table = "normal" if e == floors else "punch"
            urec["damage"] = damage
            left = damage
            from megamek_gym.sim.melee import roll_charge_location
            while left > 0:
                cluster = min(5, left)
                left -= cluster
                loc, tac = roll_charge_location(table, "front", self.rng)
                apply_damage(u, loc, cluster, rear=False, rng=self.rng, is_tac=tac,
                             eject_board=board)
            if e > 0:
                target = self.piloting_target(u, 1 if damage >= 20 else 0)
                urec["fall"] = self._apply_fall(u, x, y, 0, 0, psr_target=target, to_floor=e)
            rec["units"].append(urec)
        if group >= 0 and board._bldg_group_collapsed[group] > board._bldg_group_size[group] / 2.0:
            rest = [(hx, hy) for hx in range(board.width) for hy in range(board.height)
                    if board._bldg_group[hx][hy] == group]
            rec["whole_building"] = [self._collapse_building_hex(hx, hy) for hx, hy in rest
                                     if board._bldg_group[hx][hy] == group]
        return rec

    def _skid_displacement(self, unit: Unit, direction: int, info: dict) -> None:
        """Java ``processSkidDisplacement`` (TWGameManager.java:4100-4139):
        while another unit shares the skidder's hex, displace it to
        ``getValidDisplacement`` (its hex, the skid's direction) with no
        piloting roll; with nowhere to go Java logs an error and leaves both
        units in the hex (:4116-4124). The first check runs with climb mode
        off (:4108), each check after a displacement with the skidder's climb
        mode (:4135, ``climbMode()``: on, the sim's only mode)."""
        here = (unit.x, unit.y)
        for i in range(len(self.opp_units) + 1):
            other = self._stacked_with(unit, climb=i > 0)
            if other is None:
                return
            dest = self._get_valid_displacement(other, here, direction)
            if dest is None:
                info.setdefault("skid_displaced", []).append(
                    {"target": other.entity_id, "from": here, "to": None})
                return
            rec = self._displace(other, here, dest, None)
            rec["target"] = other.entity_id
            info.setdefault("skid_displaced", []).append(rec)

    def _resolve_jump_landing_psr(self, unit: Unit) -> dict | None:
        """Check landing PSR after a jump (Java's checkLandingWithDamage).

        A PSR is required if the unit has gyro hits or leg actuator damage.
        On failure, the unit falls at the landing hex.
        """
        if not landing_roll_needed(unit):
            return None

        psr_target = self.piloting_target(unit)
        # Terrain modifier at landing hex (Java's addPilotingModifierForTerrain)
        psr_target += terrain_psr_modifier(self.board, unit.x, unit.y)

        roll = d6(2, self.rng)
        if roll >= psr_target:
            return None  # Passed

        # Failed — unit falls at landing hex
        avoid = fall_avoid_target(unit, psr_target)
        unit.prone = True
        water_depth = self._fall_water_depth(unit.x, unit.y)
        fall_damage, water_damage, side = self._fall_facing_and_damage(
            unit, 0, water_depth)
        loc = self._apply_fall_damage_parts(unit, fall_damage, water_damage, side,
                                            water_depth)
        fall_damage += water_damage
        pilot = self._pilot_fall_roll(unit, avoid, 0)

        return {
            **pilot,
            "fall_hex": (unit.x, unit.y),
            "fall_damage": fall_damage,
            "fall_location": int(loc),
            "mp_spent": unit.mp_used,
            "hexes_moved": unit.moved_hexes,
            "psr_target": psr_target,
            "psr_roll": roll,
        }

    def _resolve_jump_water_psr(self, unit: Unit, depth: int) -> dict | None:
        """Check water PSR after jumping into water (Java MovePathHandler.java:804-858).

        Separate check from the damage-induced landing PSR. Uses full base
        piloting roll (including gyro/hip/leg damage modifiers) plus the
        jump-into-water modifier (``jump_water_psr_modifier``: a flat 0 at
        every depth, Entity.checkWaterMove with MOVE_JUMP, T-211).
        """
        target = self.piloting_target(unit, jump_water_psr_modifier(depth))

        roll = d6(2, self.rng)
        if roll >= target:
            return None  # Passed

        # Failed: the unit falls in the landing hex, from the surface of the
        # water to its floor. Java rolls this check with the unit put at
        # elevation 0 ("For falling elevation, Entity must not on hex
        # surface", MovePathHandler.java:845-853), so the fall in place
        # (``doEntityFall(entity, roll)``, TWGameManager.java:24934-24958) has
        # the height elevation + depth = the depth: round(t / 10) x (depth +
        # 1) / 2 of water damage, as a walk off a level bank. Until
        # 2026-11-30 the sim fell 0 here (half of that in depth 1). The same
        # height goes to the pilot's roll to avoid damage
        # (``checkPilotAvoidFallDamage(entity, fallHeight, roll)``,
        # TWGameManager.java:24755, +height - 1 at :24844-24846): +1 in
        # depth 2, +2 in depth 3.
        avoid = fall_avoid_target(unit, target)
        unit.prone = True
        water_depth = self._fall_water_depth(unit.x, unit.y)
        fall_damage, water_damage, side = self._fall_facing_and_damage(
            unit, 0, water_depth, to_floor=water_depth)
        loc = self._apply_fall_damage_parts(unit, fall_damage, water_damage, side,
                                            water_depth)
        fall_damage += water_damage
        pilot = self._pilot_fall_roll(unit, avoid, water_depth)

        return {
            **pilot,
            "fall_hex": (unit.x, unit.y),
            "fall_damage": fall_damage,
            "fall_location": int(loc),
            "mp_spent": unit.mp_used,
            "hexes_moved": unit.moved_hexes,
            "psr_target": target,
            "psr_roll": roll,
            "psr_reason": "water_landing",
        }

    def stand_up_target(self, unit: Unit) -> int:
        """The target of *unit*'s "getting up" piloting roll where it lies
        (``_stand_up``): the base piloting roll plus the terrain modifier of
        its hex. Above 12 no get-up can succeed (``movement._psr_success_prob``
        0): the observation's posture rule reads it (``obs_los.move_ends_prone``).
        An automatic base is the roll as it stands (``Entity.checkGetUp`` on
        ``getBasePilotingRoll``, Entity.java:9104; a modifier does not move an
        automatic result): ``IMPOSSIBLE`` for an unconscious pilot (Entity.java:
        8892-8895), ``AUTOMATIC_FAIL`` otherwise. The sim offers an immobile
        unit the stay alone (``movement.enumerate_moves``). Java's search finds
        the get-up (GET_UP skips ``isMovementPossible``, MoveStep.java:3164-3170)
        and its RL list drops it at success probability 0, unless
        ``auto_wake_pilot`` (off by default since 2026-12-17, T-361) has woken
        the client copy of a knocked-out unit before the enumeration
        (RLBotClient.java:715): Java then offers the get-up and plays it at
        IMPOSSIBLE. The sim has no such mode (``test_val_get_up_immobile`` pins
        both settings; docs/experiments/2026-12-16-port-melee-getup.md)."""
        base = unit.base_piloting_target()
        if base >= AUTOMATIC_FAIL:
            return base
        return self.piloting_target(unit) + terrain_psr_modifier(self.board, unit.x, unit.y)

    def _stand_up(self, unit: Unit, move: dict,
                  enemy_xy: tuple[int, int] | frozenset | None,
                  retry: bool = True) -> dict | None:
        """Roll the "getting up" piloting roll(s) of a prone unit's move.

        Java (``MovePathHandler`` / ``Entity.checkGetUp``; traces 2026-11-25):
        the GET_UP step costs 2 MP and 1 heat and rolls piloting. A failure is
        a fall in place (``_apply_fall``: new facing, damage, still prone) that
        ends the move; while the MP used are below the run MP the unit gets
        another movement turn, in which it may try again.

        Returns None when the first attempt succeeds: the caller then executes
        the chosen move as enumerated. Otherwise the move is resolved here and
        a fall-info dict is returned. Simplification: Java hands the second
        turn back to the player; the sim has one decision per round, so after a
        failed attempt the unit keeps trying to stand while it has the MP
        (what both bots do in the traces) and, once up, turns to the chosen
        facing if it meant to stay in its hex or walks toward the chosen
        destination with the MP left (as after a mid-move fall).

        *retry* False (the GET_UP step of a jump, ``_execute_move``): one
        attempt. Java gives no further movement turn after a fall when the
        path's last step is a jump (``continueTurnFromFall`` needs
        ``overallMoveType != MOVE_JUMP``, MovePathHandler.java:1084-1089); the
        unit ends the move down, with the GET_UP step's MP and its walk / run
        movement type (``moveType = stepMoveType``, :2080-2085; the GET_UP step
        is compiled before START_JUMP makes the path a jump).
        """
        stand_cost = 1 if unit.run_mp == 1 else 2
        elev = self.board.elevation(unit.x, unit.y)
        mp_spent = 0
        falls: list[dict] = []
        while True:
            # the MP this turn's path is compiled with (``_stand_movement_type``)
            mp_before = (unit.walk_mp, unit.run_mp)
            # ``getGame().resetPSRs(entity)`` at the GET_UP step
            # (MovePathHandler.java:2075)
            unit.pending_psrs = []
            unit.standup_attempts += 1
            mp_spent += stand_cost
            target = self.stand_up_target(unit)
            roll = d6(2, self.rng)
            if roll >= target:
                break
            fall = self._apply_fall(unit, unit.x, unit.y, elev, elev,
                                    psr_target=target,
                                    to_floor=self.in_place_fall_height(unit, moving=True))
            fall["psr_reason"] = "getting up"
            fall["psr_target"] = target
            fall["psr_roll"] = roll
            falls.append(fall)
            # Damage from the fall can add piloting rolls (leg / gyro crits);
            # the unit is already down.
            unit.pending_psrs = []
            # Java gives a further movement turn (``continueTurnFromFall``,
            # MovePathHandler.java:1084-1089) while ``mpUsed < getRunMP()`` --
            # read before the fall's damage is applied, which only happens
            # when the turn continues (:1092-1094) -- and the next GET_UP step
            # is legal with the MP after it (Unit.run_mp counts this phase's
            # damage only from apply_damage_marks on)
            if retry and continues_after_fall(unit, mp_spent):
                # Java applies the damage (hit slots -> destroyed) before the
                # unit's continued turn after a fall (MovePathHandler:
                # entity.applyDamage() ahead of the new SpecificEntityTurn), so
                # a later fall's critical hits transfer out of a location the
                # earlier fall emptied -- for any unit given the turn, one
                # that cannot stand or whose pilot is out included
                # (:1090-1094); the attempt in it needs both and the MP.
                unit.apply_damage_marks()
                go_on = (_can_stand(unit) and unit.crew_active
                         and mp_spent + stand_cost <= unit.run_mp)
            else:
                go_on = False
            if not go_on:
                unit.mp_used = mp_spent
                unit.moved_hexes = 0
                # Java: ``moveType = stepMoveType`` (MovePathHandler.java:
                # 2080), the GET_UP step's, by the MP before the fall. Until
                # 2026-11-30 the sim read it off the MP after the fall: a
                # 2-MP get-up whose fall cost a leg became a run.
                unit.movement_type = _stand_movement_type(unit, mp_spent, mp_before)
                return {**falls[-1], "standup_falls": falls, "stood_up": False,
                        "mp_spent": mp_spent, "hexes_moved": 0}
        if not falls:
            return None

        # Up after at least one failed attempt.
        unit.prone = False
        hexes_moved = 0
        dest = (move["dest_x"], move["dest_y"])
        remaining = unit.run_mp - mp_spent
        if dest == (unit.x, unit.y):
            unit.facing = move["facing"]
        elif remaining > 0:
            fx, fy, ff, walk_mp, hexes_moved = self._greedy_walk_toward(
                unit, dest[0], dest[1], remaining, unit.facing, enemy_xy)
            place_unit(unit, self.board, fx, fy)
            unit.facing = ff
            mp_spent += walk_mp
        unit.mp_used = mp_spent
        unit.moved_hexes = hexes_moved
        unit.movement_type = _stand_movement_type(unit, mp_spent, mp_before)
        return {**falls[-1], "standup_falls": falls, "stood_up": True,
                "mp_spent": mp_spent, "hexes_moved": hexes_moved}

    def _execute_move(self, unit: Unit, moves: list[dict], action: int,
                      enemy_xy: tuple[int, int] | frozenset | None = None) -> dict | None:
        """Execute the unit's move, then set the exposure of its locations for
        where the move left it (Java MovePathHandler.java:1076, after every
        processed move: a mek that ends in water, or that a skid carried into
        it, is checked there for a breach of each location without armor;
        megamek_gym.sim.breach). A unit pushed off the board is gone
        (``processSkid`` returns true, :2589-2593).

        A ground move that starts inside a building steps with the
        elevations Java compiles its path to (``_inside_move_steps``, scope
        step B3): the wall rolls and the building's CF loss, the backward
        elevation-change roll, the collapse check of a roof step, a fall from
        the elevation of the step before. Princess's long-range paths from
        inside are executed the same way (their elevations worked out from the
        path, ``inside.path_elevations``); which long-range path she picks
        there is not Java-checked (scope step B7)."""
        # Java's ``moved`` stays the pre-move type until the move ends
        # (MovePathHandler.java:1116, 1279; ``Unit.moved_before_move``)
        unit.moved_before_move = unit.movement_type
        try:
            info = self._execute_move_steps(unit, moves, action, enemy_xy)
        finally:
            unit.moved_before_move = None
        unit.moved_this_phase = True
        if unit.deployed and not unit.pushed_off_board:
            set_locations_exposure(unit, self._fall_water_depth(unit.x, unit.y))
        return info

    def _execute_move_steps(self, unit: Unit, moves: list[dict], action: int,
                            enemy_xy: tuple[int, int] | frozenset | None = None) -> dict | None:
        if not moves or action < 0:
            return None

        move = moves[action]
        old_x, old_y = unit.x, unit.y
        was_prone = unit.prone
        is_jump = move.get("is_jump", False)
        # The MP the path was compiled with: the type of the move (walk / run)
        # is the type of its steps, fixed before the move (Java
        # ``MovePath.getLastStepMovementType``, MovePathHandler.java:384, 472),
        # whatever a leg flooded on the way does to the unit's MP.
        mp_before = (unit.walk_mp, unit.run_mp)
        stays_down = move_stays_down(unit, move)
        if move.get("is_sprint"):
            # every roll of a sprint carries +2, the get-up's included (Java
            # checkGetUp(step, overallMoveType), MovePathHandler.java:2062;
            # Entity.addConditionBonuses, Entity.java:8013-8015): rolled with
            # the path's overall type, which base_piloting_target reads here
            unit.movement_type = "sprint"
        if was_prone and move["mp_used"] > 0 and not stays_down:
            # A prone unit that spends MP stands up first, on a piloting roll.
            # A jump from prone is GET_UP + START_JUMP (RLBotClient.java:
            # 1504-1507): the same roll and heat, one attempt (``_stand_up``).
            stand_info = self._stand_up(unit, move, enemy_xy, retry=not is_jump)
            if stand_info is not None:
                # up after a failed attempt (a further turn in Java, its path
                # a walk or a run by the MP of all the round's turns): the
                # roll for running with damage ends that turn too. The falls
                # before it stay in ``standup_falls``.
                run_fall = self._resolve_run_damage_psr(unit)
                if run_fall is not None:
                    stand_info = {**stand_info, **run_fall}
                return {
                    "entity_id": unit.entity_id,
                    "owner": unit.owner,
                    "name": f"{unit.template.chassis} {unit.template.model}",
                    "from_pos": (old_x, old_y),
                    "to_pos": (unit.x, unit.y),
                    "facing": unit.facing,
                    "movement_type": unit.movement_type,
                    "prone": unit.prone,
                    "was_prone": was_prone,
                    "fell": True,
                    **stand_info,
                }
            # Up: Java's GET_UP step sets the entity not prone before the
            # rest of the path is processed (``entity.setProne(false)``,
            # MovePathHandler.java:3135), so a later step sees a standing
            # unit and the move ends early only on a fall (``!wasProne &&
            # entity.isProne()``, :5188-5194). Until 2026-12-17 the flag stayed
            # set to the end of the move: a roof step's collapse check took
            # the unit for a fallen one and stopped it there, prone.
            unit.prone = False
            stood_up = True
        else:
            stood_up = False

        if is_jump:
            # Jump moves: no mid-movement PSR (unit flies over terrain).
            # Landing PSR if damaged (gyro/leg actuator damage).
            place_unit(unit, self.board, move["dest_x"], move["dest_y"])
            unit.facing = move["facing"]
            unit.mp_used = move["mp_used"]
            unit.moved_hexes = move["hexes_moved"]      # Java Entity.delta_distance
            unit.movement_type = "jump"
            unit.prone = False      # a prone unit got up first (above)
            # a jump's steps set every location NORMAL (doSetLocationsExposure
            # with isJump, MovePathHandler.java:3019-3021)
            set_all_normal(unit)

            # Check landing PSR (Java's checkLandingWithDamage)
            fall_result = self._resolve_jump_landing_psr(unit)

            # Water landing PSR (Java MovePathHandler.java:804-858)
            # Separate check — only if not already prone from damage PSR.
            # Skipped when landing on a bridge deck in climb mode (the mech
            # lands on the bridge); made there by Princess's bridge-wrapped
            # jump, whose last step is CLIMB_MODE_OFF (``"climb_off"``,
            # princess_paths._climb_off_landings; MovePathHandler.java:842).
            water_fall_result = None
            if not unit.prone and not unit.destroyed:
                dest_depth = self.board._depth[unit.x][unit.y]
                if dest_depth > 0 and (move.get("climb_off")
                                       or not self.board.on_bridge_deck(unit.x, unit.y)):
                    water_fall_result = self._resolve_jump_water_psr(unit, dest_depth)

            fell = fall_result is not None or water_fall_result is not None
            # Use whichever fall result is available (damage PSR takes priority)
            active_fall = fall_result or water_fall_result

            base_info = {
                "entity_id": unit.entity_id,
                "owner": unit.owner,
                "name": f"{unit.template.chassis} {unit.template.model}",
                "from_pos": (old_x, old_y),
                "to_pos": (unit.x, unit.y),
                "facing": unit.facing,
                "movement_type": unit.movement_type,
                "prone": unit.prone,
                "was_prone": was_prone,
                "fell": fell,
            }
            if active_fall is not None:
                base_info.update(active_fall)
            return base_info

        # Check for mid-movement PSR falls (walk/run/sprint only). A sprint's
        # rolls (water entry, skid checks, building entry) carry +2
        # (movement_type set above; Java: overallMoveType, MovePathHandler.java:384).
        # A fall or a skid retypes the move below. A move from inside a building
        # steps with Java's elevations (_inside_move_steps).
        from_inside = (bool(move.get("path")) and self.board.has_any_building
                       and in_building(unit, self.board))
        # a move of the RL list on a board with buildings from the street or
        # a roof carries Java's step elevations and is played with them
        # (T-741; ``_resolve_movement_psrs`` *events*)
        with_elevations = (not from_inside and bool(move.get("path"))
                           and move.get("elevations") is not None)
        events = None
        if from_inside:
            fall_result, events = self._inside_move_steps(
                unit, move, enemy_xy, just_stood=was_prone and not stays_down)
        else:
            if with_elevations:
                events = {"walls": [], "collapses": [], "basements": []}
            fall_result = self._resolve_movement_psrs(
                unit, move, enemy_xy, just_stood=was_prone and not stays_down,
                events=events)
        if fall_result is not None:
            # Unit state already updated by _resolve_movement_psrs
            unit.mp_used = fall_result["mp_spent"]
            unit.moved_hexes = fall_result["hexes_moved"]
            # always walk after a fall; a skid is its own type (MOVE_SKID,
            # MovePathHandler.java:2582, 2607)
            unit.movement_type = "skid" if fall_result.get("skid") else "walk"
            refused = fall_result.get("refused_step")
            if refused is not None:
                # a move stopped before a step of MOVE_ILLEGAL type
                # (_inside_move_steps): the last legal step's movement type
                # (moveType = stepMoveType, MovePathHandler.java:2143)
                mp = unit.mp_used
                unit.movement_type = ("none" if mp == 0 else "walk" if mp <= mp_before[0]
                                      else "run")
                if stood_up and not unit.prone:
                    if refused["stood"]:
                        unit.movement_type = _stand_movement_type(unit, mp, mp_before)
                    else:
                        # stopped before its GET_UP step: still down
                        unit.prone = True
            return {
                "entity_id": unit.entity_id,
                "owner": unit.owner,
                "name": f"{unit.template.chassis} {unit.template.model}",
                "from_pos": (old_x, old_y),
                "to_pos": (unit.x, unit.y),
                "facing": unit.facing,
                "movement_type": unit.movement_type,
                "prone": unit.prone,
                "was_prone": was_prone,
                "fell": not fall_result.get("hull_breach", False)
                and not fall_result.get("destroyed_by_wall", False)
                and "refused_step" not in fall_result,
                **fall_result,
                **({"building_steps": events} if events and any(events.values()) else {}),
            }

        # Normal atomic move (no fall). A move with no hex step (a stay, turns,
        # getting up) keeps the unit's elevation: Java computes a step's
        # elevation only for a step into a hex (MoveStep.moveInDir ->
        # Entity.calcElevation, MoveStep.java:605-650); a unit inside a
        # building stays inside.
        if from_inside:
            pass        # placed by _inside_move_steps at its last step's elevation
        elif with_elevations:
            unit.place(move["dest_x"], move["dest_y"], move["elevations"][-1])
        elif not move.get("path") and (move["dest_x"], move["dest_y"]) == (unit.x, unit.y):
            unit.place(unit.x, unit.y, unit_elevation(unit, self.board))
        else:
            place_unit(unit, self.board, move["dest_x"], move["dest_y"])
        unit.facing = move["facing"]
        unit.mp_used = move["mp_used"]
        # Java Entity.delta_distance = MovePath.getHexesMoved(): the hex steps
        # since the last forward / backward gear change (MoveStep.java:484-488,
        # movement.java_step_distances), not the displacement
        unit.moved_hexes = move["hexes_moved"]

        walk_mp = mp_before[0]
        if unit.mp_used == 0:
            unit.movement_type = "none"
        elif unit.mp_used <= walk_mp:
            unit.movement_type = "walk"
        elif move.get("is_sprint"):
            unit.movement_type = "sprint"
        else:
            unit.movement_type = "run"

        if stood_up and unit.mp_used > 0:
            if not move.get("is_sprint"):
                unit.movement_type = _stand_movement_type(unit, unit.mp_used, mp_before)

        # "if we ran with destroyed hip or gyro, we need a psr"
        # (MovePathHandler.java:516-520), the move's steps being done
        run_fall = self._resolve_run_damage_psr(unit)

        out = {
            "entity_id": unit.entity_id,
            "owner": unit.owner,
            "name": f"{unit.template.chassis} {unit.template.model}",
            "from_pos": (old_x, old_y),
            "to_pos": (unit.x, unit.y),
            "facing": unit.facing,
            "movement_type": unit.movement_type,
            "prone": unit.prone,
            "was_prone": was_prone,
            "fell": run_fall is not None,
        }
        if run_fall is not None:
            out.update(run_fall)
        if events and any(events.values()):
            out["building_steps"] = events
        return out

    def _resolve_movement_end(self, rl_move_info: dict | None,
                              opp_move_infos: list) -> None:
        """The piloting rolls at the end of the movement phase (Java
        TWPhaseEndManager.java:118-119, MOVEMENT: ``checkForPSRFromDamage``
        then ``resolvePilotingRolls``): a standing mek that took 20+ damage in
        the phase, or whose leg a hull breach flooded as it walked into water
        (``breach.breach_location``: a roll per actuator), rolls here, not at
        the end of the firing phase. Nothing else queues a roll for a unit
        that is still standing when the phase ends: a GET_UP step drops what
        a fall queued (``_stand_up``, ``_resolve_movement_psrs``), and a
        prone unit does not roll. Falls are recorded in the unit's move
        record under ``end_phase_falls``."""
        infos = [rl_move_info, *(opp_move_infos or [])]
        self._apply_building_damage()
        for k, unit in enumerate([self.rl_unit, *self.opp_units]):
            if (unit.damage_this_phase >= 20 and not unit.prone
                    and not unit.destroyed):
                # checkForPSRFromDamage, TWGameManager.java:17140-17183
                unit.pending_psrs.append((f"{unit.damage_this_phase} damage", 1))
            falls = self._resolve_pending_psrs(unit)
            if falls and k < len(infos) and isinstance(infos[k], dict):
                infos[k]["end_phase_falls"] = falls

    def _move_rl(self, rl_moves: list[dict], action: int) -> tuple[dict, int]:
        """Execute RL unit's movement with stacking validation.

        Returns (move_info, possibly-corrected action).
        """
        opp_hexes = {(o.x, o.y) for o in self.opp_units
                     if not o.destroyed and o.deployed}
        if rl_moves and action >= 0:
            chosen = rl_moves[action]
            if (chosen["dest_x"], chosen["dest_y"]) in opp_hexes:
                action = _find_stand_still(rl_moves, self.rl_unit)
        self._rl_moved_from = (self.rl_unit.x, self.rl_unit.y)
        # where the RL unit stood in that hex (its elevation and prone state
        # at the start of the round), for the paths Princess found around it
        self._rl_moved_from_occupant = (
            stacking_occupant(self.rl_unit, self.board) if self.board.has_any_building else None)
        # the opponents' hexes a walk after a get-up may not enter (T-386):
        # Java's further turn moves by isMovementPossible, no ground step of a
        # mek into an enemy mek's hex (MoveStep.java:4250-4257); the rule of
        # the RL list's search and its end filter (enumerate_moves: every
        # living opponent's hex, unless each unit there leaves room,
        # stacking_allowed)
        occupants: dict = {}
        for o in self.opp_units:
            if not o.destroyed and o.deployed:
                occupants.setdefault((o.x, o.y), []).append(
                    stacking_occupant(o, self.board) if self.board.has_any_building else None)
        walk_blocked = frozenset(
            xy for xy, occs in occupants.items()
            if not all(stacking_allowed(self.board, self.rl_unit, xy[0], xy[1], occ)
                       for occ in occs))
        move_info = self._execute_move(self.rl_unit, rl_moves, action,
                                       enemy_xy=walk_blocked)
        return move_info, action

    def _move_all_opponents(self, rl_has_moved: bool) -> list[dict | None]:
        """Move all opponent units sequentially.

        Matches Java Princess's multi-unit move ordering:
        - ``calculateMoveIndex() = distance_to_enemy / max_speed``
        - Highest index moves first (far/slow units before close/fast ones)
        - Friendly stacking: opponents can path through each other but
          cannot end on the same hex.

        Args:
            rl_has_moved: Whether RL has already moved this round.
                When True, Princess uses evaluateMovedEnemy (actual positions).
                When False, Princess uses evaluateUnmovedEnemy (estimated range).
        """
        # Build list of alive opponents with their move indices
        alive_opps: list[tuple[float, int, Unit]] = []
        for i, opp in enumerate(self.opp_units):
            # Immobile (shut down, or the pilot unconscious): no move; Java's
            # server compiles any path of such a mek to nothing
            # (MoveStep.java:3146), so it stands still with no roll.
            if opp.destroyed or opp.immobile:
                continue
            dist = self.board.hex_distance(opp.x, opp.y, self.rl_unit.x, self.rl_unit.y)
            max_speed = max(opp.run_mp, opp.template.jump_mp)
            if max_speed > 0:
                move_idx = dist / max_speed
            else:
                move_idx = dist * 2  # immobile: high priority
            if opp.prone:
                move_idx *= 1.1
            alive_opps.append((move_idx, i, opp))

        # Sort descending by move index (highest = far/slow moves first)
        alive_opps.sort(key=lambda t: t[0], reverse=True)

        # Stacking prevention: friendly units can path through each other but
        # cannot end on the same hex. Track ALL alive opponent hexes, then
        # remove the current unit's own hex (it will vacate it).
        all_opp_hexes: set[tuple[int, int]] = {
            (o.x, o.y) for _, _, o in alive_opps
        }

        # Java gives an immobile unit its turn all the same; the sim moves it
        # not at all and counts it as moved from the start of its side's
        # turns (whether a skid into it rolls to avoid, when its piloting
        # rolls resolve: ``_skid_into_unit``)
        for opp in self.opp_units:
            if not opp.destroyed and opp.immobile:
                opp.moved_this_phase = True
        opp_move_infos: list[dict | None] = [None] * len(self.opp_units)
        queue = list(alive_opps)
        while queue:
            # a unit that stepped aside from a skid moves next (Java
            # removeTurnFor + insertNextTurn, TWGameManager.java:4512,
            # 4648-4654; the last one inserted first)
            for eid in self._skid_avoiders:
                k = next((j for j, t in enumerate(queue) if t[2].entity_id == eid), None)
                if k is not None:
                    queue.insert(0, queue.pop(k))
            self._skid_avoiders = []
            _move_idx, orig_idx, opp = queue.pop(0)
            if opp.destroyed:
                # destroyed or pushed off the board by an earlier unit's skid
                # this phase: Java removes its turn (doomed target,
                # TWGameManager.java:4609-4614; pushed off, :9180-9184)
                continue
            if opp.immobile:
                # immobile since the phase began (a charge's damage: the pilot
                # knocked out): Java keeps its turn, Princess has no path for
                # it (Princess.getMovePathsAndSetNecessaryTargets) and the
                # server compiles any to nothing (MoveStep.java:3146); its
                # turn is spent here, as an immobile unit's at the start
                opp.moved_this_phase = True
                continue
            # Filter out destinations occupied by other opponents (moved or not).
            # The current unit's own hex is excluded from the block set since
            # standing still is always valid.
            blocked = all_opp_hexes - {(opp.x, opp.y)}
            opp_moves = _without_hexes(self._opponent_moves(opp, rl_has_moved), blocked)
            perturbed = self._perturbed_opponent_move(opp, opp_moves, rl_has_moved, blocked)
            if perturbed is not None:
                opp_moves, opp_action = perturbed
            else:
                # the keys _opponent_moves ranked this list with are good for
                # the pick made right here (nothing has changed in between)
                self._princess_choice_live = True
                try:
                    opp_action = self._select_opponent_move(
                        opp, opp_moves, rl_has_moved=rl_has_moved)
                finally:
                    self._princess_choice_live = False
            pre_move_pos = (opp.x, opp.y)
            rl_xy = (self.rl_unit.x, self.rl_unit.y)
            if opp_moves and opp_action >= 0:
                self._record_princess_move(orig_idx, opp, opp_moves[opp_action])
            opp_move_info = self._execute_move(opp, opp_moves, opp_action,
                                               enemy_xy=rl_xy)
            rec = getattr(self, "_princess_choice", None)
            if rec is not None and opp_move_info is not None and perturbed is None:
                # her behaviour when she picked (UnitBehavior.BehaviorType; the
                # round log's record of the MoveToContact switch)
                opp_move_info["princess_behavior"] = rec[0].behavior
                # and her force's posture of the round (T-330)
                opp_move_info["princess_defend"] = rec[1]["defend"]
            if (opp_move_info is not None and queue and not self.rl_unit.moved_this_phase
                    and self.rl_unit.entity_id in self._skid_avoiders):
                # the RL unit stepped aside from this skid and Java moves it
                # next, before the opponents still to move: the sim's round
                # asks the RL side after all of them (not ported)
                opp_move_info["skid_unported"] = "turn order"
            opp_move_infos[orig_idx] = opp_move_info
            # Update the hex set: remove pre-move position, add post-move (a
            # skid may have pushed another opponent out of its hex)
            all_opp_hexes.discard(pre_move_pos)
            all_opp_hexes.add((opp.x, opp.y))
            if opp_move_info is not None and opp_move_info.get("skid_units"):
                all_opp_hexes = {(o.x, o.y) for _, _, o in alive_opps if not o.destroyed}
            # no game end here (T-012): the units still to move move, as in
            # Java, which checks victory only in the END phase
            # (TWPhaseEndManager.java:341-367)
        return opp_move_infos

    # Where the opponent's moves come from (``_opponent_moves``): "princess",
    # her own candidate paths; "legal", the RL-bridge legal-move list, for
    # tools that script the opponent (outcome_parity's dual arm, the decision-
    # state replay). An attribute, not a replaced bound method, so that
    # ``Game.clone`` (a shallow copy) keeps it pointing at the clone.
    opponent_move_source: str = "princess"

    @property
    def princess_controls_opponents(self) -> bool:
        """Is Princess the opponent (her morale check and friendly heat map
        run)? Not when a tool scripts it (``opponent_move_source = "legal"``:
        the Java side of such a game is a dual-bot one, without a Princess)."""
        return self.opponent_move_source == "princess"

    def _opponent_moves(self, opp: Unit, rl_has_moved: bool = False) -> list[dict]:
        """The paths the opponent chooses among this turn: the list Java's
        Princess ranks last (``princess_longrange.ranked_list``) — her own
        candidates (``princess_paths``: Java's ``PathEnumerator`` paths) that
        pass ``PathRanker.validatePaths``, or, when none passes or none has
        expected damage (``MoveToContact``), her long-range list
        (``princess_longrange``) — not the RL legal-move list. Tools that
        script the opponent set ``opponent_move_source = "legal"``
        (``_opponent_legal_moves``). The decision record (``Choice``, her
        ranking context) is left in ``_princess_choice`` for the pick that
        follows (``_select_opponent_move`` from ``_move_all_opponents``) and
        the round log."""
        self._princess_choice = None
        if self.opponent_move_source == "legal":
            return self._opponent_legal_moves(opp, rl_has_moved)
        rl = self.rl_unit
        # the hex the RL unit left this round: her paths may still be the ones
        # found around it (princess_paths.candidate_paths)
        was = getattr(self, "_rl_moved_from", None) if rl_has_moved else None
        if rl.destroyed or not rl.deployed:
            # no enemy on the board (Java: her no-enemy ranking; not ported)
            cands = candidate_paths(opp, self.board, [rl], enemy_was=was,
                                    sprint=self.allow_sprint)
            return validate_paths(cands, opp, self.board, None,
                                  others=self._masses_but(opp)) or cands
        rl_xy = (rl.x, rl.y)
        # the RL unit in a building hex: the level-aware stacking check
        # (movement.stacking_occupant / stacking_ok) on its hex. When it has
        # moved, the paths found around the hex it left saw it as it stood
        # there when the round began (its elevation and prone state then).
        occ = stacking_occupant(rl, self.board) if self.board.has_any_building else None
        base_xy = was if was is not None else rl_xy
        paths = RoundPaths(opp, self.board, base_xy,
                           occ if base_xy == rl_xy
                           else getattr(self, "_rl_moved_from_occupant", None),
                           sprint=self.allow_sprint)
        cands = paths.after_enemy_move(rl_xy, occ)
        for i, m in enumerate(cands):
            m["index"] = i
        # PathRanker.rankPaths: her valid unit paths, or her long-range list
        # (princess_longrange.ranked_list)
        ctx = self._princess_context(opp, rl_has_moved, resolve_posture=False)
        opp_obs, rl_obs = obs_with_elevation(opp, self.board), obs_with_elevation(rl, self.board)
        damage_at_1 = _sum_weapon_damage(opp_obs, 1)
        crippled = rl.is_crippled()

        def keys_fn(moves):
            # her posture is resolved by the round's first ranked path
            # (BasicPathRanker.resolvePosture from calculateAggressionMod):
            # a list with no path resolves nothing
            if moves:
                ctx["defend"] = self.princess_defends()
            return _order_keys(moves, opp_obs, rl_obs, self.board, self.board_hexes,
                               self.los_table, ctx["enemy_has_moved"], ctx["friends_coords"],
                               ctx["enemy_reachable_hexes"], ctx["enemy_reachable_ends"],
                               ctx["defend"])

        choice = ranked_list(opp, self.board, cands, rl_xy,
                             lambda: paths.long_paths(rl_xy, damage_at_1, crippled, occ),
                             keys_fn, damage_at_1, calc_enemy_xy=paths.search_hex(rl_xy),
                             others=self._masses_but(opp), enemy_occupant=occ,
                             sprint=self.allow_sprint,
                             contact_paths=lambda: paths.contact_paths(
                                 rl_xy, damage_at_1, self.princess_hot_spots(), occ))
        self._princess_choice = (choice, ctx, opp_obs, rl_obs)
        return choice.paths

    def _masses_but(self, unit: Unit) -> dict:
        """Hex -> total weight of the units standing there, *unit* left out:
        the other units a building has to carry when she steps into it
        (``princess_paths.will_building_collapse``)."""
        out: dict = {}
        for u in [self.rl_unit] + list(self.opp_units):
            if u is unit or u.destroyed or not u.deployed:
                continue
            out[(u.x, u.y)] = out.get((u.x, u.y), 0) + u.template.tonnage
        return out

    def _opponent_legal_moves(self, opp: Unit, rl_has_moved: bool = False) -> list[dict]:
        """The RL-bridge legal-move list for an opponent unit: what a scripted
        (non-Princess) opponent chooses from (``opponent_move_source =
        "legal"``), and the pool of the uniform ``opponent_move_epsilon``
        pick."""
        # Java's list for the unit (the second RLBotClient of a dual-bot game):
        # on a board with buildings the step search, its moves played along
        # their step elevations (tests/test_other_unit_lists_java.py)
        return enumerate_moves(opp, self.board, [self.rl_unit], allow_sprint=self.allow_sprint)

    def _compute_opp_friends_coords(
        self, exclude: Unit | None = None,
    ) -> tuple[int, int] | None:
        """Compute mean position of alive opponent units for herding.

        Matches Java's ``BasicPathRanker.calcAllyCenter()``:
        - Excludes the moving unit itself (``exclude`` parameter).
        - Returns ``None`` when zero friends remain (Java returns null for
          ``friends.size() <= 1``), which yields ``herdingMod = 0``.
        - Uses ``round()`` (matching Java's ``Math.round((float))``) instead
          of floor division.
        """
        alive = [
            (o.x, o.y) for o in self.opp_units
            if not o.destroyed and o.deployed and o is not exclude
        ]
        if not alive:
            return None
        mx = round(sum(x for x, _ in alive) / len(alive))
        my = round(sum(y for _, y in alive) / len(alive))
        return (mx, my)

    def _princess_positions(self) -> tuple[list, list]:
        """The hexes her posture reads (``BasicPathRanker.deployedPositions``):
        her units on the board, and the enemy's (none once it is destroyed)."""
        own = [(o.x, o.y) for o in self.opp_units if not o.destroyed and o.deployed]
        rl = self.rl_unit
        enemies = [] if (rl.destroyed or not rl.deployed) else [(rl.x, rl.y)]
        return own, enemies

    def princess_defends(self) -> bool:
        """Is her force's posture this round DEFEND (``princess_posture``;
        T-330)? Resolved on the positions now when the round has no answer
        yet, then cached for the round (every unit of hers moves under it).
        A scripted opponent (``princess_controls_opponents`` False) has none."""
        if not self.princess_controls_opponents:
            return False
        own, enemies = self._princess_positions()
        return self.princess_posture.resolve(self.round, own, enemies, self.board) == DEFEND

    def princess_defends_preview(self, enemy_xy: tuple[int, int]) -> bool:
        """``princess_defends`` with the enemy at *enemy_xy*, committing
        nothing: the posture of a ranking that would happen after the enemy
        moved there (the reply oracle's hypothetical destinations)."""
        if not self.princess_controls_opponents:
            return False
        own, _ = self._princess_positions()
        return self.princess_posture.preview(self.round, own, [enemy_xy], self.board) == DEFEND

    def _princess_context(self, opp: Unit, rl_has_moved: bool,
                          resolve_posture: bool = True) -> dict:
        """Keyword arguments of ``select_move`` / ``rank_moves`` for *opp*'s
        decision: the enemy as moved or not, its reachable hexes and end
        positions, herding, her posture (``princess_defends``;
        *resolve_posture* False: left False for the caller to resolve when it
        ranks)."""
        # Java BasicPathRanker.evaluateAsMoved: an enemy that has moved, or is
        # immobile (shut down or its pilot unconscious, Entity.isImmobile), is
        # scored as moved (evaluateMovedEnemy: its actual hex, and Princess's
        # and its kicks).
        as_moved = rl_has_moved or self.rl_unit.immobile
        if not as_moved:
            # The RL unit has not moved: Princess reads its potential end
            # positions (PathEnumerator.getUnitPotentialLocations), the end
            # states of its paths as her own path enumerator finds them for it
            # (PathEnumerator.recalculateMovesForWorker on the enemy, with her
            # units blocking: princess_paths.candidate_paths, not the RL legal
            # list), for the convex area of the unmoved-enemy estimate and the
            # flank-kick term. Java computes them when the movement phase
            # begins (Precognition: every unit dirty on the phase change), i.e.
            # on the state the sim has here.
            # Only the end states are read: candidate_end_states is that set
            # without the paths' probabilities and move dicts.
            enemy_ends = candidate_end_states(self.rl_unit, self.board, list(self.opp_units),
                                              sprint=self.allow_sprint)
            enemy_reachable = {(x, y) for x, y, _f in enemy_ends}
        else:
            enemy_reachable = set()
            enemy_ends = None
        # Herding anchor (PathRanker.java:119-122): her friendly heat map's
        # hot spot, else her allies' centre before this unit's move, without
        # herself (calcAllyCenter; None in 1v1).
        friends_coords = self.princess_anchor(opp)
        if friends_coords is None:
            friends_coords = self._compute_opp_friends_coords(exclude=opp)
        return dict(enemy_has_moved=as_moved, friends_coords=friends_coords,
                    enemy_reachable_hexes=enemy_reachable,
                    enemy_reachable_ends=enemy_ends,
                    defend=self.princess_defends() if resolve_posture else False)

    def _perturbed_opponent_move(self, opp: Unit, moves: list[dict], rl_has_moved: bool,
                                 blocked: set | frozenset = frozenset(),
                                 ) -> tuple[list[dict], int] | None:
        """The robustness probe (``opponent_move_epsilon``): with probability
        epsilon a random pick instead of Princess's, as (the list picked from,
        index), else None (one ``rng.random()`` draw per opponent move while
        epsilon > 0). With ``opponent_move_top_k`` k > 0 the pick is uniform
        among the k best-ranked of her own candidates (*moves*); with k = 0 it
        is uniform over the opponent's whole RL-bridge legal-move list
        (``_opponent_legal_moves``, teammate hexes in *blocked* taken out), as
        it was before Princess ranked her own paths, so the ablation keeps its
        meaning: any move the rules allow, not only the ones she would rank."""
        eps = getattr(self, "opponent_move_epsilon", 0.0)
        if not moves or not (eps > 0 and self.rng.random() < eps):
            return None
        k = getattr(self, "opponent_move_top_k", 0)
        if k <= 0:
            moves = _without_hexes(self._opponent_legal_moves(opp, rl_has_moved), blocked)
        ranked = rank_moves(moves, obs_with_elevation(opp, self.board),
                            obs_with_elevation(self.rl_unit, self.board),
                            self.board, self.board_hexes, self.los_table,
                            **self._princess_context(opp, rl_has_moved))
        pool = ranked[:k] if k > 0 else ranked
        return moves, self.rng.choice(pool)

    def _select_opponent_move(self, opp: Unit, moves: list[dict],
                              rl_has_moved: bool = False) -> int:
        """Princess's pick among *moves* (``select_move``)."""
        if not moves:
            return 0

        # No special case for a prone unit with a hard get-up roll: Java's
        # Princess ranks its paths as usual (PathRanker.java:393 skips the
        # get-up roll in getMovePathSuccessProbability) and tries to stand at
        # any target number. Princess.isImmobilized (Princess.java:2526) only
        # orders her moves (2176) and decides ejection while falling back (2624).

        rec = getattr(self, "_princess_choice", None)
        if (getattr(self, "_princess_choice_live", False) and rec is not None
                and rec[0].paths is moves):
            choice, ctx, opp_obs, rl_obs = rec
            return select_move(moves, opp_obs, rl_obs, self.board, self.board_hexes,
                               self.los_table, **ctx, keys=choice.keys)
        return select_move(
            moves, obs_with_elevation(opp, self.board),
            obs_with_elevation(self.rl_unit, self.board),
            self.board, self.board_hexes, self.los_table,
            **self._princess_context(opp, rl_has_moved),
        )

    def princess_anchor(self, opp: Unit) -> tuple[int, int] | None:
        """The hot spot of Princess's friendly heat map nearest *opp*'s hex
        (``Princess.getFriendlyHotSpot``; ``princess_heatmap``), or None."""
        hm = getattr(self, "princess_heatmap", None)
        if hm is None:
            return None
        return hm.hot_spot((opp.x, opp.y))

    def _record_princess_move(self, idx: int, opp: Unit, move: dict) -> None:
        """Her move into the friendly heat map (``Princess.calculateMoveTurn``
        → ``HeatMap.updateTrackers(MovePath)``): weighted by the BV of the
        round's morale check (``princess_morale``) and her MP before she
        moves; an empty path (no step: she stands, or stays prone without
        turning) adds nothing."""
        hm = getattr(self, "princess_heatmap", None)
        if hm is None or not self.princess_controls_opponents:
            return
        empty = move.get("mp_used", 0) == 0 and not move.get("is_jump")
        if empty:
            return
        # the BV of the round's morale check; a broken unit's is not computed
        # (retrieveBV -1): the initial BV (HeatMap.getTeamWeightAdjustment)
        bv = getattr(self, "princess_round_bv", {}).get(idx, opp.template.bv)
        # getAnyTypeMaxJumpMP (HeatMap.java:604) reads getJumpMP(STANDARD),
        # which ignores submerged jets (MPCalculationSetting.java:138): her
        # jump MP wherever she stands
        w = move_weight(bv, opp.walk_mp, opp.jump_mp)
        hm.record_move(idx, False, (move["dest_x"], move["dest_y"]), w)

    def _princess_end_phase(self) -> None:
        """End phase of Princess's heat maps (``Princess.endOfTurnProcessing``):
        the enemy map first (``updateEnemyHeatMaps``, Princess.java:6131: the
        RL unit's hex, weighed with its initial BV less 100 x max(jump MP, walk
        MP) as they are now; ``princess_heatmap.EnemyHeatMap``), then the
        friendly one (``updateFriendlyHeatMap``): her units' hexes, a destroyed
        one out of the game."""
        if not self.princess_controls_opponents:
            return
        ehm = getattr(self, "princess_enemy_heatmap", None)
        if ehm is not None:
            rl = self.rl_unit
            ehm.end_phase({"rl": None if rl.destroyed or not rl.deployed else
                           ((rl.x, rl.y), move_weight(rl.template.bv, rl.walk_mp, rl.jump_mp))})
        hm = getattr(self, "princess_heatmap", None)
        if hm is not None:
            hm.end_phase({i: None if o.destroyed or not o.deployed else (o.x, o.y)
                          for i, o in enumerate(self.opp_units)})

    def princess_hot_spots(self) -> list[tuple[int, int]] | None:
        """``Princess.getEnemyHotSpots`` (Princess.java:6068-6079): her enemy
        heat map's hot spots, or None."""
        ehm = getattr(self, "princess_enemy_heatmap", None)
        return None if ehm is None else ehm.hot_spots()
