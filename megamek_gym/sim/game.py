"""Game loop: phase sequencing, initiative, turn management."""

from __future__ import annotations

import random

from megamek_gym.reward import hex_bearing, hex_distance
from megamek_gym.sim.board import BOARD, Board
from megamek_gym.sim.firing import apply_damage, compute_to_hit, d6, resolve_firing, roll_hit_location
from megamek_gym.sim.heat import (
    apply_heat, attempt_startup, check_overheat, compute_water_heat_bonus,
    dissipate_heat,
)
from megamek_gym.sim.los import LosTable
from megamek_gym.sim.movement import enumerate_moves
from megamek_gym.sim.princess import select_move
from megamek_gym.sim.unit import UNIT_TEMPLATES, Unit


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


class Game:
    """Manages a single 1v1 mech game."""

    def __init__(
        self,
        rl_unit_name: str = "Trebuchet TBT-5S",
        opponent_unit_name: str = "Trebuchet TBT-5S",
        rl_start: tuple[int, int] = (14, 1),
        opp_start: tuple[int, int] = (1, 15),
        max_rounds: int = 40,
        rng: random.Random | None = None,
        move_algorithm: str = "bfs",
        board: Board | None = None,
        allow_sprint: bool = False,
    ) -> None:
        self.board: Board = board if board is not None else BOARD
        self.max_rounds = max_rounds
        self.rng = rng or random.Random()
        self.move_algorithm = move_algorithm
        self.allow_sprint = allow_sprint

        # LOS table (computed once, reused across resets)
        self._los_table: LosTable | None = None

        # Unit setup
        self._rl_start = rl_start
        self._opp_start = opp_start

        # Create units
        rl_tmpl = UNIT_TEMPLATES[rl_unit_name]
        opp_tmpl = UNIT_TEMPLATES[opponent_unit_name]
        self.rl_unit = Unit(template=rl_tmpl, entity_id=1, owner=0)
        self.opp_unit = Unit(template=opp_tmpl, entity_id=2, owner=1)

        # Game state
        self.round: int = 0
        self.rl_moves_first: bool = False
        self.terminated: bool = False
        self.truncated: bool = False
        self.game_outcome: str | None = None

        # Post-movement enemy position tracking
        self.prev_round_enemy_x: int = -1
        self.prev_round_enemy_y: int = -1
        self.prev_round_enemy_facing: int = -1

        # Princess herding: friendsCoords is None in round 1 (Java behavior)
        self._opp_friends_coords: tuple[int, int] | None = None

        # Board observation data (cached, never changes)
        self._board_hexes: list[dict] | None = None

        # Cached RL legal moves for the current observation
        # (avoids re-enumerating in step())
        self._cached_rl_moves: list[dict] = []

        # Firing report from previous round (included in next observation)
        self._last_firing_report: dict | None = None

        # Round event log for transcript/game viewer
        self.round_log: list[dict] = []
        self._last_initiative: dict = {}

    @property
    def los_table(self) -> LosTable:
        if self._los_table is None:
            self._los_table = LosTable(self.board)
        return self._los_table

    @property
    def board_hexes(self) -> list[dict]:
        if self._board_hexes is None:
            self._board_hexes = self.board.to_obs_hexes()
        return self._board_hexes

    def reset(self, seed: int | None = None,
              rl_start: tuple[int, int] | None = None,
              opp_start: tuple[int, int] | None = None) -> dict:
        """Reset the game to initial state. Returns the first observation.

        Args:
            seed: Optional RNG seed.
            rl_start: Override RL starting position for this game.
            opp_start: Override opponent starting position for this game.
        """
        if seed is not None:
            self.rng = random.Random(seed)

        self.rl_unit.reset_state()
        self.opp_unit.reset_state()

        # Use overrides if provided, else fall back to construction-time defaults
        rl_pos = rl_start or self._rl_start
        opp_pos = opp_start or self._opp_start

        # Deploy units facing each other (matching Java's Coords.direction())
        rl_facing = round(hex_bearing(*rl_pos, *opp_pos) / 60) % 6
        opp_facing = round(hex_bearing(*opp_pos, *rl_pos) / 60) % 6
        self.rl_unit.deploy(rl_pos[0], rl_pos[1], rl_facing)
        self.opp_unit.deploy(opp_pos[0], opp_pos[1], opp_facing)

        self.round = 1
        self.terminated = False
        self.truncated = False
        self.game_outcome = None
        self.prev_round_enemy_x = -1
        self.prev_round_enemy_y = -1
        self._opp_friends_coords = None
        self.prev_round_enemy_facing = -1

        self._last_firing_report = None
        self.round_log = []
        self._last_initiative = {}

        self._roll_initiative()
        return self._build_observation()

    def step(self, action: int) -> dict:
        """Execute one step: RL moves, opponent moves, firing, heat.

        The action indexes into the cached legal moves from the previous
        observation (self._cached_rl_moves).
        """
        if self.terminated or self.truncated:
            return self._build_terminal_observation()

        # Use cached RL moves (from the observation the agent saw)
        rl_moves = self._cached_rl_moves

        if not rl_moves:
            action = -1
        else:
            action = max(0, min(action, len(rl_moves) - 1))

        # Move order based on initiative — capture movement info
        # Pass enemy position for greedy-walk blocking after PSR falls
        if self.rl_moves_first:
            opp_xy = (self.opp_unit.x, self.opp_unit.y)
            rl_move_info = self._execute_move(self.rl_unit, rl_moves, action,
                                              enemy_xy=opp_xy)
            if self._check_game_end():
                self._append_round_log(rl_move_info, None, {}, {})
                return self._build_terminal_observation()
            # Re-enumerate opponent moves with RL's updated position to
            # prevent stacking violations (RL may have moved to a new hex)
            opp_moves = enumerate_moves(self.opp_unit, self.board,
                                        self.rl_unit,
                                        algorithm=self.move_algorithm,
                                        allow_sprint=self.allow_sprint)
            opp_action = self._select_opponent_move(opp_moves)
            rl_xy = (self.rl_unit.x, self.rl_unit.y)
            opp_move_info = self._execute_move(self.opp_unit, opp_moves, opp_action,
                                               enemy_xy=rl_xy)
        else:
            # Enumerate opponent moves (RL hasn't moved yet, position is current)
            opp_moves = enumerate_moves(self.opp_unit, self.board,
                                        self.rl_unit,
                                        algorithm=self.move_algorithm,
                                        allow_sprint=self.allow_sprint)
            opp_action = self._select_opponent_move(opp_moves)
            rl_xy = (self.rl_unit.x, self.rl_unit.y)
            opp_move_info = self._execute_move(self.opp_unit, opp_moves, opp_action,
                                               enemy_xy=rl_xy)
            if self._check_game_end():
                self._append_round_log(None, opp_move_info, {}, {})
                return self._build_terminal_observation()
            # Validate RL's chosen move doesn't violate stacking (opponent
            # may have moved to the hex RL wants to reach)
            opp_xy = (self.opp_unit.x, self.opp_unit.y)
            if rl_moves and action >= 0:
                chosen = rl_moves[action]
                if (chosen["dest_x"] == opp_xy[0]
                        and chosen["dest_y"] == opp_xy[1]):
                    action = _find_stand_still(rl_moves, self.rl_unit)
            rl_move_info = self._execute_move(self.rl_unit, rl_moves, action,
                                              enemy_xy=opp_xy)

        # Check if fall damage killed anyone during movement
        if self._check_game_end():
            self._append_round_log(rl_move_info, opp_move_info, {}, {})
            return self._build_terminal_observation()

        # Capture post-movement enemy position
        self.prev_round_enemy_x = self.opp_unit.x
        self.prev_round_enemy_y = self.opp_unit.y
        self.prev_round_enemy_facing = self.opp_unit.facing

        # Firing phase (simultaneous)
        rl_firing, opp_firing = self._resolve_firing()

        if self._check_game_end():
            self._append_round_log(rl_move_info, opp_move_info, rl_firing, opp_firing)
            return self._build_terminal_observation()

        # Heat phase
        heat_events = self._resolve_heat()

        if self._check_game_end():
            self._append_round_log(rl_move_info, opp_move_info, rl_firing, opp_firing,
                                   heat_events)
            return self._build_terminal_observation()

        # Log this round's events before advancing
        self._append_round_log(rl_move_info, opp_move_info, rl_firing, opp_firing,
                               heat_events)

        # End of round
        self.rl_unit.clear_turn_state()
        self.opp_unit.clear_turn_state()
        self.round += 1

        if self.round > self.max_rounds:
            self.truncated = True
            self.game_outcome = "DRAW"
            return self._build_terminal_observation()

        self._roll_initiative()
        return self._build_observation()

    def _append_round_log(
        self,
        rl_move_info: dict | None,
        opp_move_info: dict | None,
        rl_firing: dict,
        opp_firing: dict,
        heat_events: list[dict] | None = None,
    ) -> None:
        entry = {
            "round": self.round,
            "initiative": dict(self._last_initiative),
            "rl_moves_first": self.rl_moves_first,
            "rl_movement": rl_move_info,
            "opp_movement": opp_move_info,
            "rl_firing": rl_firing,
            "opp_firing": opp_firing,
            "unit_states": [self.rl_unit.to_obs_dict(), self.opp_unit.to_obs_dict()],
        }
        if heat_events:
            entry["heat_events"] = heat_events
        self.round_log.append(entry)

    def _roll_initiative(self) -> None:
        while True:
            rl_roll = d6(1, self.rng)
            opp_roll = d6(1, self.rng)
            if rl_roll != opp_roll:
                self.rl_moves_first = rl_roll < opp_roll
                self._last_initiative = {
                    "rl_roll": rl_roll,
                    "opp_roll": opp_roll,
                }
                return

    # ------------------------------------------------------------------
    # PSR fall resolution
    # ------------------------------------------------------------------

    def _roll_psr(self, unit: Unit, modifier: int = 0) -> bool:
        """Roll 2d6 against piloting skill (modified by damage). True = success."""
        target = (unit.template.piloting + unit.gyro_hits + modifier
                  + unit.template.cockpit_modifier)
        for i in range(2):
            if unit.hip_hits[i]:
                target += 2
        roll = d6(2, self.rng)
        return roll >= target

    def _resolve_pending_psrs(self, unit: Unit) -> list[dict]:
        """Resolve all pending PSRs for a unit, applying falls on failure.

        Uses a while loop to handle cascading: fall damage from a failed PSR
        can trigger crits that add more PSRs to the queue.

        Returns list of fall info dicts.
        """
        falls = []
        safety = 0
        while unit.pending_psrs and safety < 10:
            safety += 1
            desc, modifier = unit.pending_psrs.pop(0)

            # Skip if already prone or destroyed
            if unit.prone or unit.destroyed:
                continue

            if modifier is None:
                # Automatic fall (gyro destroyed, leg destroyed)
                passed = False
            else:
                passed = self._roll_psr(unit, modifier)

            if not passed:
                elev = self.board.elevation(unit.x, unit.y)
                fall_info = self._apply_fall(unit, unit.x, unit.y, elev, elev)
                fall_info["psr_reason"] = desc
                falls.append(fall_info)
                # _apply_fall -> apply_damage -> _check_critical -> _apply_critical
                # may have added more entries to unit.pending_psrs;
                # the while loop naturally handles this cascading.

        return falls

    def _apply_fall(self, unit: Unit, fall_x: int, fall_y: int,
                    elev_from: int, elev_to: int) -> dict:
        """Apply fall consequences: prone, random facing, damage.

        Returns info dict with fall details.
        """
        unit.x = fall_x
        unit.y = fall_y
        unit.prone = True
        unit.facing = self.rng.randint(0, 5)

        # Fall height: elevation difference if going downhill, else 0
        fall_height = max(0, elev_from - elev_to)
        damage = (unit.template.tonnage // 10) * (fall_height + 1)

        # Apply damage to a random front hit location
        hit_loc, is_tac = roll_hit_location("front", self.rng)
        apply_damage(unit, hit_loc, damage, rng=self.rng, is_tac=is_tac)

        return {
            "fall_hex": (fall_x, fall_y),
            "fall_facing": unit.facing,
            "fall_height": fall_height,
            "fall_damage": damage,
            "fall_hit_loc": hit_loc.name,
        }

    def _greedy_walk_toward(self, unit: Unit, dest_x: int, dest_y: int,
                            remaining_mp: int, facing: int,
                            enemy_xy: tuple[int, int] | None) -> tuple[int, int, int, int, int]:
        """Greedy walk from current position toward destination.

        Walk only (no running). Returns (final_x, final_y, final_facing, mp_used, hexes_moved).
        """
        cx, cy = unit.x, unit.y
        cf = facing
        mp_used = 0
        hexes_moved = 0

        while remaining_mp > 0:
            best_dir = -1
            best_dist = hex_distance(cx, cy, dest_x, dest_y)
            best_cost = 0

            # Check all 6 neighbors, pick one that reduces distance
            nb_table = self.board.neighbor_table
            mc_table = self.board.mp_cost_table
            for d in range(6):
                nx, ny = nb_table[cx][cy][d]
                if nx < 0:
                    continue
                if enemy_xy is not None and (nx, ny) == enemy_xy:
                    continue
                cost = mc_table[cx][cy][d]
                if cost < 0:
                    continue
                # Add turn cost: number of hex-side turns to face direction d
                turn_cost = min((d - cf) % 6, (cf - d) % 6)
                total_cost = cost + turn_cost
                if total_cost > remaining_mp:
                    continue
                dist = hex_distance(nx, ny, dest_x, dest_y)
                if dist < best_dist:
                    best_dist = dist
                    best_dir = d
                    best_cost = total_cost

            if best_dir < 0:
                break  # No improving neighbor affordable

            nx, ny = nb_table[cx][cy][best_dir]
            remaining_mp -= best_cost
            mp_used += best_cost
            hexes_moved += 1
            cx, cy = nx, ny
            cf = best_dir  # Face the direction we moved

        return cx, cy, cf, mp_used, hexes_moved

    def _resolve_movement_psrs(self, unit: Unit, move: dict,
                               enemy_xy: tuple[int, int] | None) -> dict | None:
        """Walk the stored path hex-by-hex, rolling PSR at elevation changes and water entry.

        Returns fall info dict if a fall occurred, None if the move succeeds.
        """
        path = move.get("path", ())
        if not path:
            return None  # No hexes traversed, no PSR possible

        # Check if any PSR is needed (quick exit for safe paths)
        # But still walk path if any hex has a bridge (collapse check needed)
        if move.get("success_probability", 1.0) >= 1.0:
            has_bridge_on_path = any(
                self.board.has_bridge(hx, hy) for hx, hy in path
            )
            if not has_bridge_on_path:
                return None

        start_x, start_y = unit.x, unit.y
        prev_x, prev_y = start_x, start_y
        mp_spent = 0

        nb_table = self.board.neighbor_table
        mc_table = self.board.mp_cost_table
        ed_table = self.board.elev_diff_table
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

            elev_diff = ed_table[prev_x][prev_y][step_dir]
            psr_needed = False

            # Elevation PSR
            if elev_diff >= 2:
                psr_needed = True

            # Water PSR (Entity.checkWaterMove)
            dest_depth = self.board._depth[hx][hy]
            if dest_depth > 0:
                psr_needed = True

            if psr_needed and not self._roll_psr(unit):
                # PSR failed — fall at this hex
                elev_from = self.board.elevation(prev_x, prev_y)
                elev_to = self.board.elevation(hx, hy)
                fall_info = self._apply_fall(unit, hx, hy, elev_from, elev_to)
                fall_info["mp_at_fall"] = mp_spent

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
                if not self._roll_psr(unit):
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

    def _execute_move(self, unit: Unit, moves: list[dict], action: int,
                      enemy_xy: tuple[int, int] | None = None) -> dict | None:
        if not moves or action < 0:
            return None

        move = moves[action]
        old_x, old_y = unit.x, unit.y
        was_prone = unit.prone

        # Check for mid-movement PSR falls
        fall_result = self._resolve_movement_psrs(unit, move, enemy_xy)
        if fall_result is not None:
            # Unit state already updated by _resolve_movement_psrs
            unit.mp_used = fall_result["mp_spent"]
            unit.moved_hexes = hex_distance(old_x, old_y, unit.x, unit.y)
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

        unit.moved_hexes = hex_distance(old_x, old_y, unit.x, unit.y)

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

    def _select_opponent_move(self, moves: list[dict]) -> int:
        if not moves:
            return 0
        # If RL moved first, the enemy (RL) has already moved from Princess's POV
        enemy_has_moved = self.rl_moves_first

        # Pre-compute enemy reachable hexes for unmoved enemy evaluation
        enemy_reachable = None
        if not enemy_has_moved:
            rl_moves = enumerate_moves(self.rl_unit, self.board, self.opp_unit,
                                       algorithm=self.move_algorithm,
                                       allow_sprint=self.allow_sprint)
            enemy_reachable = {(m["dest_x"], m["dest_y"]) for m in rl_moves}

        result = select_move(
            moves, self.opp_unit.to_obs_dict(), self.rl_unit.to_obs_dict(),
            self.board, self.board_hexes, self.los_table,
            enemy_has_moved=enemy_has_moved,
            friends_coords=self._opp_friends_coords,
            enemy_reachable_hexes=enemy_reachable,
        )
        # Update friends_coords for next round (Java sets this after each move)
        self._opp_friends_coords = (self.opp_unit.x, self.opp_unit.y)
        return result

    def _build_weapon_telemetry(self, attacker: Unit, target: Unit) -> list[dict]:
        """Build per-weapon firing telemetry matching Java's firing_report format."""
        _MOVE_TYPE_MAP = {"walk": "MOVE_WALK", "run": "MOVE_RUN", "sprint": "MOVE_SPRINT", "none": "MOVE_NONE"}
        weapons = []
        for i, w in enumerate(attacker.template.weapons):
            entry: dict = {
                "weapon_name": w.name,
                "weapon_index": i,
                "location": int(w.location),
                "destroyed": attacker.weapon_destroyed[i],
            }
            # Check basic fireability (not destroyed, location intact, has ammo, not sprinting)
            if (attacker.weapon_destroyed[i]
                    or attacker.loc_destroyed[w.location]
                    or not attacker.has_ammo_for(i)
                    or attacker.shutdown
                    or attacker.sensor_hits >= 2
                    or attacker.movement_type == "sprint"):
                entry["can_fire"] = False
            else:
                entry["can_fire"] = True
                tn = compute_to_hit(attacker, target, w, self.board, self.los_table)
                if tn is None:
                    entry["impossible"] = True
                    entry["to_hit_value"] = 13
                else:
                    entry["impossible"] = False
                    entry["to_hit_value"] = tn
            weapons.append(entry)
        return weapons

    def _build_entity_firing_state(self, unit: Unit) -> dict:
        """Build entity state dict matching Java's firing_report entity format."""
        _MOVE_TYPE_MAP = {"walk": "MOVE_WALK", "run": "MOVE_RUN", "sprint": "MOVE_SPRINT", "none": "MOVE_NONE"}
        return {
            "owner": unit.owner,
            "x": unit.x,
            "y": unit.y,
            "facing": unit.facing,
            "delta_distance": unit.moved_hexes,
            "mp_used": unit.mp_used,
            "moved": _MOVE_TYPE_MAP.get(unit.movement_type, "MOVE_NONE"),
            "heat": unit.heat,
            "prone": unit.prone,
            "immobile": getattr(unit, 'immobile', False) or unit.shutdown,
        }

    def _build_firing_report(self) -> dict:
        """Build firing_report matching Java's format, called before resolve_firing."""
        return {
            "rl_entity": self._build_entity_firing_state(self.rl_unit),
            "opp_entity": self._build_entity_firing_state(self.opp_unit),
            "rl_weapons": self._build_weapon_telemetry(self.rl_unit, self.opp_unit),
            "opp_weapons": self._build_weapon_telemetry(self.opp_unit, self.rl_unit),
        }

    def _resolve_firing(self) -> tuple[dict, dict]:
        if self.rl_unit.destroyed or self.opp_unit.destroyed:
            return {}, {}

        # Build firing report before firing resolves (movement state still available)
        self._last_firing_report = self._build_firing_report()

        # Reset damage tracking for this phase
        self.rl_unit.damage_this_phase = 0
        self.opp_unit.damage_this_phase = 0

        rl_result = resolve_firing(
            self.rl_unit, self.opp_unit, self.board, self.los_table, self.rng
        )
        opp_result = resolve_firing(
            self.opp_unit, self.rl_unit, self.board, self.los_table, self.rng
        )

        # AMS heat goes to the DEFENDER (the AMS owner):
        # rl_result: RL attacked opp -> opp's AMS may have fired -> opp gets heat
        # opp_result: opp attacked RL -> RL's AMS may have fired -> RL gets heat
        rl_ams_heat = opp_result.get("defender_ams_heat", 0)
        opp_ams_heat = rl_result.get("defender_ams_heat", 0)
        apply_heat(self.rl_unit, rl_result["heat_generated"] + rl_ams_heat)
        apply_heat(self.opp_unit, opp_result["heat_generated"] + opp_ams_heat)

        # Check 20+ damage PSR triggers (fired units are the targets)
        for unit in (self.rl_unit, self.opp_unit):
            if (unit.damage_this_phase >= 20
                    and not unit.prone
                    and not unit.destroyed):
                mod = unit.damage_this_phase // 20
                unit.pending_psrs.append(
                    (f"{unit.damage_this_phase} damage", mod)
                )

        # Resolve all pending PSRs (crit-triggered + 20+ damage)
        for unit in (self.rl_unit, self.opp_unit):
            fall_results = self._resolve_pending_psrs(unit)
            if fall_results:
                result = rl_result if unit is self.rl_unit else opp_result
                result["damage_falls"] = fall_results

        return rl_result, opp_result

    def _resolve_heat(self) -> list[dict]:
        events = []
        for unit in (self.rl_unit, self.opp_unit):
            water_depth = self.board.water_depth(unit.x, unit.y)
            water_bonus = compute_water_heat_bonus(unit, water_depth)
            dissipate_heat(unit, water_bonus)

            # Startup attempt (Java HeatResolver lines 568-645):
            # after dissipation, before shutdown check
            startup_event = attempt_startup(unit, self.rng)
            started_up = False
            if startup_event is not None:
                events.append(startup_event)
                started_up = startup_event["type"] == "startup"

            # Shutdown check — skip if unit just restarted this phase
            # (Java line 650: !entity.isStartupThisPhase())
            if not started_up and unit.heat >= 14:
                effects = check_overheat(unit, self.rng)
                if effects.get("ammo_explosion"):
                    unit.destroyed = True
                    events.append({
                        "entity_id": unit.entity_id,
                        "name": f"{unit.template.chassis} {unit.template.model}",
                        "type": "ammo_explosion",
                        "heat": unit.heat,
                    })
                elif effects.get("shutdown"):
                    events.append({
                        "entity_id": unit.entity_id,
                        "name": f"{unit.template.chassis} {unit.template.model}",
                        "type": "shutdown",
                        "heat": unit.heat,
                    })
        return events

    def _check_game_end(self) -> bool:
        rl_dead = self.rl_unit.destroyed
        opp_dead = self.opp_unit.destroyed

        if rl_dead and opp_dead:
            self.terminated = True
            self.game_outcome = "DRAW"
            return True
        elif rl_dead:
            self.terminated = True
            self.game_outcome = "LOSS"
            return True
        elif opp_dead:
            self.terminated = True
            self.game_outcome = "WIN"
            return True

        if self.rl_unit.prone:
            if self.rl_unit.loc_destroyed[6] or self.rl_unit.loc_destroyed[7]:
                self.terminated = True
                self.game_outcome = "LOSS"
                return True

        if self.opp_unit.prone:
            if self.opp_unit.loc_destroyed[6] or self.opp_unit.loc_destroyed[7]:
                self.terminated = True
                self.game_outcome = "WIN"
                return True

        return False

    def _build_observation(self) -> dict:
        """Build observation dict and cache legal moves."""
        rl_moves = enumerate_moves(self.rl_unit, self.board, self.opp_unit,
                                   algorithm=self.move_algorithm,
                                   allow_sprint=self.allow_sprint)

        # Add LOS info to moves
        ex, ey = self.opp_unit.x, self.opp_unit.y
        for m in rl_moves:
            m["has_los"] = self.los_table.has_los(m["dest_x"], m["dest_y"], ex, ey)

        # LOS from current position
        rl_x, rl_y = self.rl_unit.x, self.rl_unit.y
        has_los_current = (self.los_table.has_los(rl_x, rl_y, ex, ey)
                           if rl_x >= 0 and rl_y >= 0 else False)

        # Cache for step()
        self._cached_rl_moves = rl_moves

        obs = {
            "type": "observation",
            "round": self.round,
            "phase": "MOVEMENT",
            "active_entity_id": self.rl_unit.entity_id,
            "board": {
                "width": self.board.width,
                "height": self.board.height,
                "hexes": self.board_hexes,
            },
            "units": [self.rl_unit.to_obs_dict(), self.opp_unit.to_obs_dict()],
            "legal_moves": rl_moves,
            "has_los_current": has_los_current,
            "rl_moves_first": self.rl_moves_first,
            "prev_round_enemy_x": self.prev_round_enemy_x,
            "prev_round_enemy_y": self.prev_round_enemy_y,
            "prev_round_enemy_facing": self.prev_round_enemy_facing,
            "reward": 0.0,
            "terminated": False,
            "truncated": False,
        }
        if self._last_firing_report is not None:
            obs["firing_report"] = self._last_firing_report
        return obs

    def _build_terminal_observation(self) -> dict:
        self._cached_rl_moves = []
        return {
            "type": "observation",
            "round": self.round,
            "phase": "END",
            "active_entity_id": self.rl_unit.entity_id,
            "board": {
                "width": self.board.width,
                "height": self.board.height,
                "hexes": self.board_hexes,
            },
            "units": [self.rl_unit.to_obs_dict(), self.opp_unit.to_obs_dict()],
            "legal_moves": [],
            "has_los_current": False,
            "rl_moves_first": self.rl_moves_first,
            "prev_round_enemy_x": self.prev_round_enemy_x,
            "prev_round_enemy_y": self.prev_round_enemy_y,
            "prev_round_enemy_facing": self.prev_round_enemy_facing,
            "reward": 0.0,
            "terminated": self.terminated,
            "truncated": self.truncated,
            "game_outcome": self.game_outcome,
        }
