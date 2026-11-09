"""Movement phase resolution mixin for Game."""

from __future__ import annotations

from typing import TYPE_CHECKING

from megamek_gym.sim.firing import apply_damage, d6, roll_hit_location
import math

from megamek_gym.sim.movement import (
    enumerate_moves, water_psr_modifier, terrain_psr_modifier,
    building_type_psr_modifier, building_distance_psr_modifier,
)
from megamek_gym.sim.princess import rank_moves, select_move

if TYPE_CHECKING:
    from megamek_gym.sim.unit import Unit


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


class MovementPhaseMixin:
    """Movement execution, opponent movement ordering, and stacking."""

    def _resolve_movement_psrs(self, unit: Unit, move: dict,
                               enemy_xy: tuple[int, int] | None) -> dict | None:
        """Walk the stored path hex-by-hex, rolling PSR at elevation changes and water entry.

        Returns fall info dict if a fall occurred, None if the move succeeds.
        """
        path = move.get("path", ())
        if not path:
            return None  # No hexes traversed, no PSR possible

        # Check if any PSR is needed (quick exit for safe paths)
        # But still walk path if any hex has a bridge or building (structural checks)
        if move.get("success_probability", 1.0) >= 1.0:
            has_structure_on_path = any(
                self.board.has_bridge(hx, hy) or self.board.has_building(hx, hy)
                for hx, hy in path
            )
            if not has_structure_on_path:
                return None

        start_x, start_y = unit.x, unit.y
        prev_x, prev_y = start_x, start_y
        mp_spent = 0
        hexes_moved = 0

        nb_table = self.board.neighbor_table
        mc_table = self.board.mp_cost_table
        for hx, hy in path:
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
                fall_info["hexes_moved"] = 0
                return fall_info

            hexes_moved += 1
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

            # Building entry PSR (Entity.rollMovementInBuilding)
            in_building = (self.board._bldg_cf[hx][hy] > 0
                           and self.board._bldg_type[hx][hy] > 0)
            if in_building:
                psr_needed = True
                psr_modifier = building_type_psr_modifier(
                    self.board._bldg_type[hx][hy])
                psr_modifier += building_distance_psr_modifier(hexes_moved)

            # Building always takes damage on entry (TWGameManager.passBuildingWall)
            # regardless of PSR outcome
            if in_building:
                bldg_dmg = math.ceil(unit.template.tonnage / 10.0)
                collapsed = self.board.damage_building(hx, hy, bldg_dmg)
                if collapsed:
                    self._board_hexes = None

            psr_passed, psr_target, psr_roll = True, None, None
            if psr_needed:
                psr_passed, psr_target, psr_roll = self._roll_psr(
                    unit, psr_modifier)

            if psr_needed and not psr_passed:
                # Record PSR trigger reason
                psr_reason = "building_entry" if in_building else "water_entry"

                # PSR failed — apply building collision damage before fall
                collision_dmg = 0
                collision_loc = None
                if in_building and self.board._bldg_cf[hx][hy] > 0:
                    collision_dmg = math.ceil(
                        self.board._bldg_cf[hx][hy] / 10.0)
                    if collision_dmg > 0:
                        loc, is_tac = roll_hit_location("front", self.rng)
                        apply_damage(unit, loc, collision_dmg,
                                     rng=self.rng, is_tac=is_tac)
                        collision_loc = loc.name

                # Fall at this hex
                elev_from = self.board.elevation(prev_x, prev_y)
                elev_to = self.board.elevation(hx, hy)
                fall_info = self._apply_fall(unit, hx, hy, elev_from, elev_to)
                fall_info["mp_at_fall"] = mp_spent
                fall_info["psr_reason"] = psr_reason
                fall_info["psr_modifier"] = psr_modifier
                fall_info["psr_target"] = psr_target
                fall_info["psr_roll"] = psr_roll
                if collision_dmg > 0:
                    fall_info["collision_dmg"] = collision_dmg
                    fall_info["collision_loc"] = collision_loc

                if unit.destroyed:
                    fall_info["stood_up"] = False
                    fall_info["recovery_dest"] = (hx, hy)
                    fall_info["mp_spent"] = mp_spent
                    fall_info["hexes_moved"] = 0
                    return fall_info

                # Attempt automated recovery
                # After a fall, only walking is allowed
                remaining_mp = unit.walk_mp - mp_spent
                dest_x, dest_y = move["dest_x"], move["dest_y"]

                if remaining_mp < 2:
                    # Not enough MP to stand
                    fall_info["stood_up"] = False
                    fall_info["recovery_dest"] = (hx, hy)
                    fall_info["mp_spent"] = mp_spent
                    fall_info["hexes_moved"] = 0
                    return fall_info

                # Roll stand-up PSR
                standup_passed, _, _ = self._roll_psr(unit)
                if not standup_passed:
                    fall_info["stood_up"] = False
                    fall_info["recovery_dest"] = (hx, hy)
                    fall_info["mp_spent"] = mp_spent
                    fall_info["hexes_moved"] = 0
                    return fall_info

                # Stand up successful
                stand_cost = 2
                remaining_mp -= stand_cost
                mp_spent += stand_cost
                unit.prone = False
                fall_info["stood_up"] = True

                # Greedy walk toward original destination
                if remaining_mp > 0:
                    fx, fy, ff, walk_mp, walk_hm = self._greedy_walk_toward(
                        unit, dest_x, dest_y, remaining_mp,
                        unit.facing, enemy_xy,
                    )
                    unit.x = fx
                    unit.y = fy
                    unit.facing = ff
                    mp_spent += walk_mp
                    fall_info["recovery_dest"] = (fx, fy)
                    fall_info["mp_spent"] = mp_spent
                    fall_info["hexes_moved"] = walk_hm
                else:
                    fall_info["recovery_dest"] = (hx, hy)
                    fall_info["mp_spent"] = mp_spent
                    fall_info["hexes_moved"] = 0

                return fall_info

            prev_x, prev_y = hx, hy

        return None  # All PSRs passed

    def _resolve_jump_landing_psr(self, unit: Unit) -> dict | None:
        """Check landing PSR after a jump (Java's checkLandingWithDamage).

        A PSR is required if the unit has gyro hits or leg actuator damage.
        On failure, the unit falls at the landing hex.
        """
        has_damage = (unit.gyro_hits > 0
                      or any(unit.hip_hits)
                      or any(h > 0 for h in unit.leg_actuator_hits))
        if not has_damage:
            return None

        psr_target = (unit.template.piloting
                      + unit.template.cockpit_modifier
                      + unit.gyro_hits * 3)
        for i in range(2):
            if unit.hip_hits[i]:
                psr_target += 2
            psr_target += unit.leg_actuator_hits[i]
        # Terrain modifier at landing hex (Java's addPilotingModifierForTerrain)
        psr_target += terrain_psr_modifier(self.board, unit.x, unit.y)

        roll = d6(2, self.rng)
        if roll >= psr_target:
            return None  # Passed

        # Failed — unit falls at landing hex
        unit.prone = True
        new_facing = self.rng.randint(0, 5)
        unit.facing = new_facing
        fall_damage = unit.template.tonnage // 10
        loc, is_tac = roll_hit_location("front", self.rng)
        apply_damage(unit, loc, fall_damage, rng=self.rng, is_tac=is_tac)

        return {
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
        depth-dependent water modifier.
        """
        target = (unit.template.piloting
                  + unit.template.cockpit_modifier
                  + unit.gyro_hits * 3
                  + water_psr_modifier(depth))
        for i in range(2):
            if unit.hip_hits[i]:
                target += 2
            target += unit.leg_actuator_hits[i]

        roll = d6(2, self.rng)
        if roll >= target:
            return None  # Passed

        # Failed — unit falls at landing hex (flat fall, no elevation change)
        unit.prone = True
        unit.facing = self.rng.randint(0, 5)
        fall_damage = unit.template.tonnage // 10
        loc, is_tac = roll_hit_location("front", self.rng)
        apply_damage(unit, loc, fall_damage, rng=self.rng, is_tac=is_tac)

        return {
            "fall_hex": (unit.x, unit.y),
            "fall_damage": fall_damage,
            "fall_location": int(loc),
            "mp_spent": unit.mp_used,
            "hexes_moved": unit.moved_hexes,
            "psr_target": target,
            "psr_roll": roll,
            "psr_reason": "water_landing",
        }

    def _execute_move(self, unit: Unit, moves: list[dict], action: int,
                      enemy_xy: tuple[int, int] | None = None) -> dict | None:
        if not moves or action < 0:
            return None

        move = moves[action]
        old_x, old_y = unit.x, unit.y
        was_prone = unit.prone
        is_jump = move.get("is_jump", False)

        if is_jump:
            # Jump moves: no mid-movement PSR (unit flies over terrain).
            # Landing PSR if damaged (gyro/leg actuator damage).
            unit.x = move["dest_x"]
            unit.y = move["dest_y"]
            unit.facing = move["facing"]
            unit.mp_used = move["mp_used"]
            unit.moved_hexes = self.board.hex_distance(old_x, old_y, unit.x, unit.y)
            unit.movement_type = "jump"

            # Check landing PSR (Java's checkLandingWithDamage)
            fall_result = self._resolve_jump_landing_psr(unit)

            # Water landing PSR (Java MovePathHandler.java:804-858)
            # Separate check — only if not already prone from damage PSR.
            # Skipped when landing on a bridge deck (climb mode ON — mech
            # lands on the bridge, not in the water below).
            water_fall_result = None
            if not unit.prone and not unit.destroyed:
                dest_depth = self.board._depth[unit.x][unit.y]
                if dest_depth > 0 and not self.board.on_bridge_deck(unit.x, unit.y):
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

        # Check for mid-movement PSR falls (walk/run/sprint only)
        fall_result = self._resolve_movement_psrs(unit, move, enemy_xy)
        if fall_result is not None:
            # Unit state already updated by _resolve_movement_psrs
            unit.mp_used = fall_result["mp_spent"]
            unit.moved_hexes = self.board.hex_distance(old_x, old_y, unit.x, unit.y)
            unit.movement_type = "walk"  # always walk after fall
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
                **fall_result,
            }

        # Normal atomic move (no fall)
        unit.x = move["dest_x"]
        unit.y = move["dest_y"]
        unit.facing = move["facing"]
        unit.mp_used = move["mp_used"]

        unit.moved_hexes = self.board.hex_distance(old_x, old_y, unit.x, unit.y)

        walk_mp = unit.walk_mp
        if unit.mp_used == 0:
            unit.movement_type = "none"
        elif unit.mp_used <= walk_mp:
            unit.movement_type = "walk"
        elif move.get("is_sprint"):
            unit.movement_type = "sprint"
        else:
            unit.movement_type = "run"

        if unit.prone and unit.mp_used > 0:
            unit.prone = False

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
            "fell": False,
        }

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
        move_info = self._execute_move(self.rl_unit, rl_moves, action,
                                       enemy_xy=None)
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
            if opp.destroyed or opp.shutdown:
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

        opp_move_infos: list[dict | None] = [None] * len(self.opp_units)
        for _move_idx, orig_idx, opp in alive_opps:
            enemies_for_opp = [self.rl_unit]
            opp_moves = enumerate_moves(opp, self.board,
                                        enemies_for_opp,
                                        allow_sprint=self.allow_sprint)
            # Filter out destinations occupied by other opponents (moved or not).
            # The current unit's own hex is excluded from the block set since
            # standing still is always valid.
            blocked = all_opp_hexes - {(opp.x, opp.y)}
            if blocked:
                filtered = [
                    m for m in opp_moves
                    if (m["dest_x"], m["dest_y"]) not in blocked
                ]
                if filtered:
                    opp_moves = filtered
                # else: all destinations blocked by teammates — keep original
                # moves to avoid empty action set (rare edge case)
            opp_action = self._select_opponent_move(
                opp, opp_moves, rl_has_moved=rl_has_moved)
            pre_move_pos = (opp.x, opp.y)
            rl_xy = (self.rl_unit.x, self.rl_unit.y)
            opp_move_info = self._execute_move(opp, opp_moves, opp_action,
                                               enemy_xy=rl_xy)
            opp_move_infos[orig_idx] = opp_move_info
            # Update the hex set: remove pre-move position, add post-move
            all_opp_hexes.discard(pre_move_pos)
            all_opp_hexes.add((opp.x, opp.y))
            if self._check_game_end():
                return opp_move_infos
        return opp_move_infos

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

    def _select_opponent_move(self, opp: Unit, moves: list[dict],
                              rl_has_moved: bool = False) -> int:
        if not moves:
            return 0

        if not rl_has_moved:
            # RL hasn't moved yet — pre-compute reachable hexes for estimation
            rl_moves = enumerate_moves(self.rl_unit, self.board, self.opp_units,
                                       allow_sprint=self.allow_sprint)
            enemy_reachable = {(m["dest_x"], m["dest_y"]) for m in rl_moves}
        else:
            enemy_reachable = set()

        # Compute friends center BEFORE this unit's move, excluding self.
        # Matches Java's calcAllyCenter() which skips the moving entity.
        # Returns None when this is the only opponent (1v1) → herding=0.
        friends_coords = self._compute_opp_friends_coords(exclude=opp)

        eps = getattr(self, "opponent_move_epsilon", 0.0)
        if eps > 0 and self.rng.random() < eps:
            ranked = rank_moves(
                moves, opp.to_obs_dict(), self.rl_unit.to_obs_dict(),
                self.board, self.board_hexes, self.los_table,
                enemy_has_moved=rl_has_moved,
                friends_coords=friends_coords,
                enemy_reachable_hexes=enemy_reachable,
            )
            k = getattr(self, "opponent_move_top_k", 0)
            pool = ranked[:k] if k > 0 else ranked
            return self.rng.choice(pool)

        result = select_move(
            moves, opp.to_obs_dict(), self.rl_unit.to_obs_dict(),
            self.board, self.board_hexes, self.los_table,
            enemy_has_moved=rl_has_moved,
            friends_coords=friends_coords,
            enemy_reachable_hexes=enemy_reachable,
        )
        return result
