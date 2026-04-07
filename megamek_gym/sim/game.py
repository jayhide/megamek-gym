"""Game loop: phase sequencing, initiative, turn management."""

from __future__ import annotations

import random

from megamek_gym.reward import hex_bearing, hex_distance
from megamek_gym.sim.board import BOARD, Board
from megamek_gym.sim.firing import (
    apply_damage, compute_to_hit, d6, resolve_firing, roll_hit_location,
    select_weapons_under_heat,
)
from megamek_gym.sim.heat import (
    apply_heat, attempt_startup, check_overheat, compute_water_heat_bonus,
    dissipate_heat,
)
from megamek_gym.sim.los import LosTable
from megamek_gym.sim.melee import resolve_physical_attack, select_best_physical
from megamek_gym.sim.movement import enumerate_moves
from megamek_gym.sim.princess import select_move
from megamek_gym.sim.unit import UNIT_TEMPLATES, Unit


def _arms_that_will_fire(weapon_telemetry: list[dict]) -> set[int]:
    """Return set of arm indices (0=RA, 1=LA) that have fireable weapons.

    Used to determine which arms cannot punch after firing.
    RA = Location 4, LA = Location 5.
    """
    arms: set[int] = set()
    for w in weapon_telemetry:
        if not w.get("can_fire", False) or w.get("impossible", False):
            continue
        loc = w.get("location", -1)
        if loc == 4:  # RA
            arms.add(0)
        elif loc == 5:  # LA
            arms.add(1)
    return arms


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
    """Manages a 1vN mech game (1 RL unit vs N opponents)."""

    def __init__(
        self,
        rl_unit_name: str = "Trebuchet TBT-5S",
        opponent_unit_names: list[str] | str = "Trebuchet TBT-5S",
        rl_start: tuple[int, int] = (14, 1),
        opp_starts: list[tuple[int, int]] | tuple[int, int] = (1, 15),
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

        # Normalize opponent args to lists
        if isinstance(opponent_unit_names, str):
            opponent_unit_names = [opponent_unit_names]
        if isinstance(opp_starts, tuple) and len(opp_starts) == 2 and isinstance(opp_starts[0], int):
            opp_starts = [opp_starts]

        # Unit setup
        self._rl_start = rl_start
        self._opp_starts = opp_starts

        # Create units
        rl_tmpl = UNIT_TEMPLATES[rl_unit_name]
        self.rl_unit = Unit(template=rl_tmpl, entity_id=1, owner=0)
        self.opp_units: list[Unit] = []
        for i, name in enumerate(opponent_unit_names):
            tmpl = UNIT_TEMPLATES[name]
            self.opp_units.append(Unit(template=tmpl, entity_id=i + 2, owner=1))

        # Game state
        self.round: int = 0
        self.rl_moves_first: bool = False
        self.terminated: bool = False
        self.truncated: bool = False
        self.game_outcome: str | None = None

        # Post-movement enemy position tracking (per opponent)
        self.prev_round_enemy_x: list[int] = [-1] * len(self.opp_units)
        self.prev_round_enemy_y: list[int] = [-1] * len(self.opp_units)
        self.prev_round_enemy_facing: list[int] = [-1] * len(self.opp_units)

        # Board observation data (cached, never changes)
        self._board_hexes: list[dict] | None = None

        # Cached RL legal moves for the current observation
        # (avoids re-enumerating in step())
        self._cached_rl_moves: list[dict] = []

        # Agent-controlled firing target (None=heuristic, 0=no_fire, 1+=opp index)
        self._fire_target: int | None = None

        # Firing report from previous round (included in next observation)
        self._last_firing_report: dict | None = None

        # Round event log for transcript/game viewer
        self.round_log: list[dict] = []
        self._last_initiative: dict = {}

    @property
    def opp_unit(self) -> Unit:
        """Backward compat: first opponent unit."""
        return self.opp_units[0]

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
              opp_starts: list[tuple[int, int]] | tuple[int, int] | None = None) -> dict:
        """Reset the game to initial state. Returns the first observation.

        Args:
            seed: Optional RNG seed.
            rl_start: Override RL starting position for this game.
            opp_starts: Override opponent starting position(s) for this game.
        """
        if seed is not None:
            self.rng = random.Random(seed)

        self.rl_unit.reset_state()
        for opp in self.opp_units:
            opp.reset_state()

        # Use overrides if provided, else fall back to construction-time defaults
        rl_pos = rl_start or self._rl_start

        # Normalize opp_starts
        if opp_starts is None:
            opp_positions = self._opp_starts
        elif isinstance(opp_starts, tuple) and len(opp_starts) == 2 and isinstance(opp_starts[0], int):
            opp_positions = [opp_starts]
        else:
            opp_positions = list(opp_starts)

        # Deploy RL unit facing first opponent
        first_opp_pos = opp_positions[0] if opp_positions else rl_pos
        rl_facing = round(hex_bearing(*rl_pos, *first_opp_pos) / 60) % 6
        self.rl_unit.deploy(rl_pos[0], rl_pos[1], rl_facing)

        # Deploy each opponent facing the RL unit
        for i, opp in enumerate(self.opp_units):
            opp_pos = opp_positions[i] if i < len(opp_positions) else opp_positions[-1]
            opp_facing = round(hex_bearing(*opp_pos, *rl_pos) / 60) % 6
            opp.deploy(opp_pos[0], opp_pos[1], opp_facing)

        self.round = 1
        self.terminated = False
        self.truncated = False
        self.game_outcome = None
        self.prev_round_enemy_x = [-1] * len(self.opp_units)
        self.prev_round_enemy_y = [-1] * len(self.opp_units)
        self.prev_round_enemy_facing = [-1] * len(self.opp_units)


        self._last_firing_report = None
        self.round_log = []
        self._last_initiative = {}

        self._roll_initiative()
        return self._build_observation()

    def _all_unit_hexes(self, exclude: Unit | None = None) -> set[tuple[int, int]]:
        """Return set of hexes occupied by all non-destroyed deployed units, excluding one."""
        hexes = set()
        for u in [self.rl_unit, *self.opp_units]:
            if u is exclude or u.destroyed or not u.deployed:
                continue
            hexes.add((u.x, u.y))
        return hexes

    def step(self, action: int, fire_target: int | None = None) -> dict:
        """Execute one step: movement (initiative order), firing, heat.

        Args:
            action: Index into cached legal moves.
            fire_target: Firing target selection (None=heuristic closest enemy,
                0=no fire, 1+=opponent index 1-based). Used when
                firing_mode="agent_target".

        Initiative loser moves first (disadvantaged — opponent sees your
        position before choosing theirs).  For 1vN with all opponents on
        one team, the Java proportional turn algorithm reduces to:
        loser-side moves all units, then winner-side moves all units.
        """
        self._fire_target = fire_target
        if self.terminated or self.truncated:
            return self._build_terminal_observation()

        # Use cached RL moves (from the observation the agent saw)
        rl_moves = self._cached_rl_moves

        if not rl_moves:
            action = -1
        else:
            action = max(0, min(action, len(rl_moves) - 1))

        # --- Movement phase (order depends on initiative) ---
        if self.rl_moves_first:
            # RL lost initiative → moves first (disadvantaged)
            rl_move_info, action = self._move_rl(rl_moves, action)
            if self._check_game_end():
                self._append_round_log(rl_move_info, [], {}, [])
                return self._build_terminal_observation()
            opp_move_infos = self._move_all_opponents(rl_has_moved=True)
            if self._check_game_end():
                self._append_round_log(rl_move_info, opp_move_infos, {}, [])
                return self._build_terminal_observation()
        else:
            # Opponents lost initiative → move first
            opp_move_infos = self._move_all_opponents(rl_has_moved=False)
            if self._check_game_end():
                self._append_round_log(None, opp_move_infos, {}, [])
                return self._build_terminal_observation()
            rl_move_info, action = self._move_rl(rl_moves, action)

        # Check if fall damage killed anyone during movement
        if self._check_game_end():
            self._append_round_log(rl_move_info, opp_move_infos, {}, [])
            return self._build_terminal_observation()

        # Capture post-movement enemy positions
        for i, opp in enumerate(self.opp_units):
            self.prev_round_enemy_x[i] = opp.x
            self.prev_round_enemy_y[i] = opp.y
            self.prev_round_enemy_facing[i] = opp.facing

        # --- Per-phase snapshots (built incrementally) ---
        phase_snapshots: dict[str, list[dict]] = {}
        phase_snapshots["post_movement"] = self._snapshot_all_units()

        # Firing phase (simultaneous)
        rl_firing, opp_firings = self._resolve_firing()
        phase_snapshots["post_firing"] = self._snapshot_all_units()

        if self._check_game_end():
            self._append_round_log(rl_move_info, opp_move_infos, rl_firing, opp_firings,
                                   phase_snapshots=phase_snapshots)
            return self._build_terminal_observation()

        # Physical attack phase (after firing, before heat)
        physical_results = self._resolve_physical(opp_firings)
        phase_snapshots["post_physical"] = self._snapshot_all_units()

        if self._check_game_end():
            self._append_round_log(rl_move_info, opp_move_infos, rl_firing, opp_firings,
                                   physical_results=physical_results,
                                   phase_snapshots=phase_snapshots)
            return self._build_terminal_observation()

        # Heat phase
        heat_events = self._resolve_heat()
        phase_snapshots["post_heat"] = self._snapshot_all_units()

        if self._check_game_end():
            self._append_round_log(rl_move_info, opp_move_infos, rl_firing, opp_firings,
                                   heat_events, physical_results=physical_results,
                                   phase_snapshots=phase_snapshots)
            return self._build_terminal_observation()

        # Log this round's events before advancing
        self._append_round_log(rl_move_info, opp_move_infos, rl_firing, opp_firings,
                               heat_events, physical_results=physical_results,
                               phase_snapshots=phase_snapshots)

        # End of round
        self.rl_unit.clear_turn_state()
        for opp in self.opp_units:
            opp.clear_turn_state()
        self.round += 1

        if self.round > self.max_rounds:
            self.truncated = True
            self.game_outcome = "DRAW"
            return self._build_terminal_observation()

        self._roll_initiative()
        return self._build_observation()

    def _snapshot_all_units(self) -> list[dict]:
        """Snapshot all unit states (rl first, then opponents)."""
        return [self.rl_unit.to_obs_dict()] + [o.to_obs_dict() for o in self.opp_units]

    def _append_round_log(
        self,
        rl_move_info: dict | None,
        opp_move_infos: list[dict | None] | dict | None,
        rl_firing: dict,
        opp_firings: list[dict] | dict,
        heat_events: list[dict] | None = None,
        physical_results: list[dict] | None = None,
        phase_snapshots: dict[str, list[dict]] | None = None,
    ) -> None:
        # Normalize for backward compat (single opp_move_info / opp_firing)
        if isinstance(opp_move_infos, dict):
            opp_move_infos = [opp_move_infos]
        if isinstance(opp_firings, dict):
            opp_firings = [opp_firings]
        # unit_states: backward-compat alias for post_heat (or current state)
        if phase_snapshots and "post_heat" in phase_snapshots:
            unit_states = phase_snapshots["post_heat"]
        else:
            unit_states = self._snapshot_all_units()
        entry = {
            "round": self.round,
            "initiative": dict(self._last_initiative),
            "rl_moves_first": self.rl_moves_first,
            "rl_movement": rl_move_info,
            "opp_movements": opp_move_infos,
            "rl_firing": rl_firing,
            "opp_firings": opp_firings,
            "unit_states": unit_states,
            "phase_snapshots": phase_snapshots or {},
        }
        if heat_events:
            entry["heat_events"] = heat_events
        if physical_results:
            entry["physical_results"] = physical_results
        self.round_log.append(entry)

    def _roll_initiative(self) -> None:
        while True:
            rl_roll = d6(2, self.rng)
            opp_roll = d6(2, self.rng)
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

            psr_needed = False

            # No elevation PSR — only cliff terrain triggers PSR, and no
            # supported boards have cliff terrain.  Java ref:
            # SharedUtility.doPSRCheck() → hasCliffTopTowards().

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

        roll = d6(2, self.rng)
        if roll >= psr_target:
            return None  # Passed

        # Failed — unit falls at landing hex
        unit.prone = True
        new_facing = self.rng.randint(0, 5)
        unit.facing = new_facing
        fall_damage = unit.template.tonnage // 10
        loc = roll_hit_location("front", self.rng)
        apply_damage(unit, loc, fall_damage, self.board, self.rng)

        return {
            "fall_hex": (unit.x, unit.y),
            "fall_damage": fall_damage,
            "fall_location": int(loc),
            "mp_spent": unit.mp_used,
            "hexes_moved": unit.moved_hexes,
            "psr_target": psr_target,
            "psr_roll": roll,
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
            unit.moved_hexes = hex_distance(old_x, old_y, unit.x, unit.y)
            unit.movement_type = "jump"

            # Check landing PSR (Java's checkLandingWithDamage)
            fall_result = self._resolve_jump_landing_psr(unit)
            if fall_result is not None:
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

        # Check for mid-movement PSR falls (walk/run/sprint only)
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
            dist = hex_distance(opp.x, opp.y, self.rl_unit.x, self.rl_unit.y)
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
                                        algorithm=self.move_algorithm,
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
        self, exclude: "Unit | None" = None,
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
                                       algorithm=self.move_algorithm,
                                       allow_sprint=self.allow_sprint)
            enemy_reachable = {(m["dest_x"], m["dest_y"]) for m in rl_moves}
        else:
            enemy_reachable = set()

        # Compute friends center BEFORE this unit's move, excluding self.
        # Matches Java's calcAllyCenter() which skips the moving entity.
        # Returns None when this is the only opponent (1v1) → herding=0.
        friends_coords = self._compute_opp_friends_coords(exclude=opp)

        result = select_move(
            moves, opp.to_obs_dict(), self.rl_unit.to_obs_dict(),
            self.board, self.board_hexes, self.los_table,
            enemy_has_moved=rl_has_moved,
            friends_coords=friends_coords,
            enemy_reachable_hexes=enemy_reachable,
        )
        return result

    def _build_weapon_telemetry(self, attacker: Unit, target: Unit) -> list[dict]:
        """Build per-weapon firing telemetry matching Java's firing_report format."""
        _MOVE_TYPE_MAP = {"walk": "MOVE_WALK", "run": "MOVE_RUN", "sprint": "MOVE_SPRINT", "jump": "MOVE_JUMP", "none": "MOVE_NONE"}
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
        _MOVE_TYPE_MAP = {"walk": "MOVE_WALK", "run": "MOVE_RUN", "sprint": "MOVE_SPRINT", "jump": "MOVE_JUMP", "none": "MOVE_NONE"}
        return {
            "entity_id": unit.entity_id,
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

    def _find_closest_enemy_with_los(self) -> Unit | None:
        """Find closest non-destroyed opponent with LOS from RL unit."""
        rl_x, rl_y = self.rl_unit.x, self.rl_unit.y
        best_opp = None
        best_dist = float("inf")
        for opp in self.opp_units:
            if opp.destroyed:
                continue
            dist = hex_distance(rl_x, rl_y, opp.x, opp.y)
            if dist < best_dist and self.los_table.has_los(rl_x, rl_y, opp.x, opp.y):
                best_dist = dist
                best_opp = opp
        return best_opp

    def _build_firing_report(self) -> dict:
        """Build firing_report for 1vN, called before resolve_firing.

        When the agent controls firing (self._fire_target is set):
        - fire_target == 0 (no fire): rl_weapons are all marked can_fire=False
          so ExpectedDamageReward computes 0 for the RL side.
        - fire_target >= 1: weapon telemetry computed against the chosen opponent.
        - fire_target is None (heuristic mode): closest enemy with LOS (original behavior).
        """
        fire_target = getattr(self, "_fire_target", None)

        report: dict = {
            "rl_entity": self._build_entity_firing_state(self.rl_unit),
            "opp_entities": [self._build_entity_firing_state(o) for o in self.opp_units],
        }

        if fire_target is not None:
            # Agent-controlled firing
            if fire_target == 0:
                # Agent chose no_fire — mark all weapons as unable to fire
                report["rl_weapons"] = self._build_no_fire_telemetry(self.rl_unit)
            else:
                opp_idx = fire_target - 1
                if (0 <= opp_idx < len(self.opp_units)
                        and not self.opp_units[opp_idx].destroyed):
                    rl_target = self.opp_units[opp_idx]
                    report["rl_weapons"] = self._apply_heat_filter(
                        self._build_weapon_telemetry(self.rl_unit, rl_target),
                        self.rl_unit, rl_target)
                    report["rl_target_entity_id"] = rl_target.entity_id
                else:
                    # Invalid target — same as no fire
                    report["rl_weapons"] = self._build_no_fire_telemetry(self.rl_unit)
        else:
            # Heuristic mode: closest enemy with LOS
            rl_target = self._find_closest_enemy_with_los()
            if rl_target is not None:
                report["rl_weapons"] = self._apply_heat_filter(
                    self._build_weapon_telemetry(self.rl_unit, rl_target),
                    self.rl_unit, rl_target)
                report["rl_target_entity_id"] = rl_target.entity_id
            else:
                report["rl_weapons"] = self._build_weapon_telemetry(
                    self.rl_unit, self.opp_units[0])

        report["opp_weapons"] = [
            self._apply_heat_filter(
                self._build_weapon_telemetry(o, self.rl_unit),
                o, self.rl_unit)
            for o in self.opp_units
        ]

        # Compute expected melee damage per opponent (for ExpectedDamageReward)
        report["opp_melee_expected"] = []
        for i, opp in enumerate(self.opp_units):
            if opp.destroyed or opp.prone or opp.shutdown:
                report["opp_melee_expected"].append(0.0)
                continue
            # Determine which arms will fire (can't punch with those)
            arms_fired = _arms_that_will_fire(report["opp_weapons"][i])
            attack = select_best_physical(
                opp, self.rl_unit, self.rng, arms_fired=arms_fired,
            )
            report["opp_melee_expected"].append(
                attack["expected_damage"] if attack else 0.0
            )

        # Keep backward-compat keys for 1v1
        if len(self.opp_units) == 1:
            report["opp_entity"] = report["opp_entities"][0]
            report["opp_weapons"] = report["opp_weapons"][0]
        return report

    def _apply_heat_filter(self, weapons_telemetry: list[dict],
                          attacker: Unit, target: Unit) -> list[dict]:
        """Mark weapons excluded by heat constraints as can_fire=False."""
        selected = set(select_weapons_under_heat(
            attacker, target, self.board, self.los_table
        ))
        for entry in weapons_telemetry:
            if entry.get("can_fire") and entry["weapon_index"] not in selected:
                entry["can_fire"] = False
        return weapons_telemetry

    def _build_no_fire_telemetry(self, unit) -> list[dict]:
        """Build weapon telemetry with all weapons marked as unable to fire."""
        weapons = []
        for i, w in enumerate(unit.template.weapons):
            weapons.append({
                "weapon_name": w.name,
                "weapon_index": i,
                "location": int(w.location),
                "destroyed": unit.weapon_destroyed[i],
                "can_fire": False,
            })
        return weapons

    def _resolve_firing(self) -> tuple[dict, list[dict]]:
        """Resolve firing phase. Returns (rl_firing_result, [opp_firing_results])."""
        all_alive = not self.rl_unit.destroyed and any(
            not o.destroyed for o in self.opp_units
        )
        if not all_alive:
            return {}, [{} for _ in self.opp_units]

        # Build firing report before firing resolves (movement state still available)
        self._last_firing_report = self._build_firing_report()

        # Reset damage tracking for this phase
        self.rl_unit.damage_this_phase = 0
        for opp in self.opp_units:
            opp.damage_this_phase = 0

        # RL target selection
        fire_target = getattr(self, "_fire_target", None)
        if fire_target is not None:
            # Agent-controlled firing
            if fire_target == 0:
                rl_target = None  # no_fire
            else:
                opp_idx = fire_target - 1  # 1-based -> 0-based
                if (0 <= opp_idx < len(self.opp_units)
                        and not self.opp_units[opp_idx].destroyed
                        and self.los_table.has_los(
                            self.rl_unit.x, self.rl_unit.y,
                            self.opp_units[opp_idx].x, self.opp_units[opp_idx].y)):
                    rl_target = self.opp_units[opp_idx]
                else:
                    rl_target = None  # invalid target -> no fire
        else:
            # Heuristic: closest enemy with LOS
            rl_target = self._find_closest_enemy_with_los()
        if rl_target is not None and not self.rl_unit.destroyed:
            selected = select_weapons_under_heat(
                self.rl_unit, rl_target, self.board, self.los_table
            )
            rl_result = resolve_firing(
                self.rl_unit, rl_target, self.board, self.los_table, self.rng,
                weapon_indices=selected,
            )
        else:
            rl_result = {}

        # Each opponent fires at RL
        opp_results = []
        rl_ams_heat_total = 0
        for opp in self.opp_units:
            if opp.destroyed or self.rl_unit.destroyed:
                opp_results.append({})
                continue
            # Princess AI: select weapons under heat constraints
            selected = select_weapons_under_heat(
                opp, self.rl_unit, self.board, self.los_table
            )
            opp_result = resolve_firing(
                opp, self.rl_unit, self.board, self.los_table, self.rng,
                weapon_indices=selected,
            )
            # AMS heat: RL's AMS fires against each opponent's missiles
            rl_ams_heat_total += opp_result.get("defender_ams_heat", 0)
            opp_results.append(opp_result)

        # Apply heat
        # RL gets heat from its own firing + AMS defense against all opponents
        rl_heat = rl_result.get("heat_generated", 0) + rl_ams_heat_total
        apply_heat(self.rl_unit, rl_heat)

        # Each opponent gets heat from its own firing + AMS defense (only if targeted)
        for i, opp in enumerate(self.opp_units):
            if opp.destroyed:
                continue
            opp_heat = opp_results[i].get("heat_generated", 0)
            # AMS heat from RL's attack goes to the target
            if rl_target is opp:
                opp_heat += rl_result.get("defender_ams_heat", 0)
            apply_heat(opp, opp_heat)

        # Check 20+ damage PSR triggers
        all_units = [self.rl_unit, *self.opp_units]
        for unit in all_units:
            if (unit.damage_this_phase >= 20
                    and not unit.prone
                    and not unit.destroyed):
                mod = unit.damage_this_phase // 20
                unit.pending_psrs.append(
                    (f"{unit.damage_this_phase} damage", mod)
                )

        # Resolve all pending PSRs
        for unit in all_units:
            fall_results = self._resolve_pending_psrs(unit)
            if fall_results:
                if unit is self.rl_unit:
                    rl_result["damage_falls"] = fall_results
                else:
                    idx = self.opp_units.index(unit)
                    opp_results[idx]["damage_falls"] = fall_results

        return rl_result, opp_results

    def _resolve_physical(self, opp_firing_results: list[dict]) -> list[dict]:
        """Resolve physical attack phase.

        Runs after firing, before heat. Only Princess opponents attack;
        the RL bot does not make melee attacks (v1 scope).

        *opp_firing_results*: per-opponent firing result dicts from
        ``_resolve_firing()``, used to determine which arms fired weapons
        (and therefore cannot punch).
        """
        results = []
        all_alive = not self.rl_unit.destroyed and any(
            not o.destroyed for o in self.opp_units
        )
        if not all_alive:
            return results

        # Reset damage tracking for the physical phase (separate from firing)
        self.rl_unit.damage_this_phase = 0
        for opp in self.opp_units:
            opp.damage_this_phase = 0

        # Each opponent tries to melee the RL unit
        for i, opp in enumerate(self.opp_units):
            if opp.destroyed or opp.prone or opp.shutdown:
                continue
            if self.rl_unit.destroyed:
                break
            opp_fr = opp_firing_results[i] if i < len(opp_firing_results) else {}
            arms_fired = opp_fr.get("arms_fired", set())
            attack = select_best_physical(
                opp, self.rl_unit, self.rng, arms_fired=arms_fired,
            )
            if attack is not None:
                result = resolve_physical_attack(
                    opp, self.rl_unit, attack, self.rng
                )
                results.append(result)

        # Check 20+ damage PSR triggers from physical attacks
        all_units = [self.rl_unit, *self.opp_units]
        for unit in all_units:
            if (unit.damage_this_phase >= 20
                    and not unit.prone
                    and not unit.destroyed):
                mod = unit.damage_this_phase // 20
                unit.pending_psrs.append(
                    (f"{unit.damage_this_phase} physical damage", mod)
                )

        # Resolve all pending PSRs (from kick hits, misses, 20+ damage, crits)
        for unit in all_units:
            fall_results = self._resolve_pending_psrs(unit)
            if fall_results:
                # Attach fall results to the last physical result for that unit
                for r in results:
                    if r.get("attacker") == unit.entity_id:
                        r["attacker_falls"] = fall_results
                        break
                    if r.get("target") == unit.entity_id:
                        r["target_falls"] = fall_results
                        break

        return results

    def _resolve_heat(self) -> list[dict]:
        events = []
        for unit in [self.rl_unit, *self.opp_units]:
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

    def _is_unit_dead(self, unit: Unit) -> bool:
        """Check if unit is destroyed or prone with both legs gone."""
        if unit.destroyed:
            return True
        if unit.prone and (unit.loc_destroyed[6] or unit.loc_destroyed[7]):
            return True
        return False

    def _check_game_end(self) -> bool:
        rl_dead = self._is_unit_dead(self.rl_unit)
        all_opp_dead = all(self._is_unit_dead(o) for o in self.opp_units)

        if rl_dead and all_opp_dead:
            self.terminated = True
            self.game_outcome = "DRAW"
            return True
        elif rl_dead:
            self.terminated = True
            self.game_outcome = "LOSS"
            return True
        elif all_opp_dead:
            self.terminated = True
            self.game_outcome = "WIN"
            return True

        return False

    def _build_observation(self) -> dict:
        """Build observation dict and cache legal moves."""
        rl_moves = enumerate_moves(self.rl_unit, self.board, self.opp_units,
                                   algorithm=self.move_algorithm,
                                   allow_sprint=self.allow_sprint)

        # Add per-enemy and OR'd LOS info to moves
        for m in rl_moves:
            dx, dy = m["dest_x"], m["dest_y"]
            per_enemy = [
                self.los_table.has_los(dx, dy, o.x, o.y)
                if (not o.destroyed and o.deployed) else False
                for o in self.opp_units
            ]
            m["has_los"] = any(per_enemy)
            m["has_los_per_enemy"] = per_enemy

        # LOS from current position (per-enemy and OR'd)
        rl_x, rl_y = self.rl_unit.x, self.rl_unit.y
        has_los_current = False
        has_los_current_per_enemy = [False] * len(self.opp_units)
        if rl_x >= 0 and rl_y >= 0:
            for i, o in enumerate(self.opp_units):
                if not o.destroyed and o.deployed:
                    has_los_current_per_enemy[i] = self.los_table.has_los(
                        rl_x, rl_y, o.x, o.y
                    )
            has_los_current = any(has_los_current_per_enemy)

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
            "units": [self.rl_unit.to_obs_dict()] + [o.to_obs_dict() for o in self.opp_units],
            "legal_moves": rl_moves,
            "has_los_current": has_los_current,
            "has_los_current_per_enemy": has_los_current_per_enemy,
            "rl_moves_first": self.rl_moves_first,
            "prev_round_enemy_x": self.prev_round_enemy_x,
            "prev_round_enemy_y": self.prev_round_enemy_y,
            "prev_round_enemy_facing": self.prev_round_enemy_facing,
            "prev_round_enemy_id": [o.entity_id for o in self.opp_units],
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
            "units": [self.rl_unit.to_obs_dict()] + [o.to_obs_dict() for o in self.opp_units],
            "legal_moves": [],
            "has_los_current": False,
            "has_los_current_per_enemy": [False] * len(self.opp_units),
            "rl_moves_first": self.rl_moves_first,
            "prev_round_enemy_x": self.prev_round_enemy_x,
            "prev_round_enemy_y": self.prev_round_enemy_y,
            "prev_round_enemy_facing": self.prev_round_enemy_facing,
            "prev_round_enemy_id": [o.entity_id for o in self.opp_units],
            "reward": 0.0,
            "terminated": self.terminated,
            "truncated": self.truncated,
            "game_outcome": self.game_outcome,
        }
