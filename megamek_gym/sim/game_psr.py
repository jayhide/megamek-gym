"""PSR (Piloting Skill Roll) and fall resolution mixin for Game."""

from __future__ import annotations

from typing import TYPE_CHECKING

from megamek_gym.sim.crew import fall_avoid_target, pilot_avoid_fall_damage
from megamek_gym.sim.firing import apply_damage, d6, roll_hit_location
from megamek_gym.sim.unit import AUTOMATIC_FAIL, IMPOSSIBLE

if TYPE_CHECKING:
    from megamek_gym.sim.unit import Unit


class PsrMixin:
    """PSR rolls, falls, and post-fall recovery."""

    def _roll_psr(self, unit: Unit, modifier: int = 0) -> tuple[bool, int, int | None]:
        """Roll 2d6 against piloting skill (modified by damage).

        The destroyed-leg term is Java's (``Unit.destroyed_leg_piloting_modifier``:
        +5 per leg lost before this phase, an automatic failure with both gone,
        which rolls no dice; such a leg's hip adds nothing, BipedMek.java:317,
        Java trace 2026-11-25: 20+ damage on one leg at 5 + 5 + 1, the lost
        leg's hip shown as hit). The gyro and actuator terms are not Java's base
        roll (+1 per gyro hit here, +3 in ``piloting_target``; Java counts only
        hits from earlier phases): BACKLOG "Piloting-roll targets per trigger".

        A dead pilot fails (``AUTOMATIC_FAIL``), an unconscious one cannot roll
        (``IMPOSSIBLE``), a shut-down mek fails (Entity.java:7884-7947): no dice.

        Returns (passed, target, roll); roll is None for an automatic failure.
        """
        if unit.crew_dead or unit.crew_killed:
            return False, AUTOMATIC_FAIL, None
        if unit.unconscious:
            return False, IMPOSSIBLE, None
        legs = unit.destroyed_leg_piloting_modifier()
        if legs >= AUTOMATIC_FAIL:
            return False, AUTOMATIC_FAIL, None
        if unit.shutdown:
            return False, AUTOMATIC_FAIL, None
        target = (unit.template.piloting + unit.gyro_hits + modifier
                  + unit.template.cockpit_modifier + legs)
        for i in range(2):
            if unit.hip_hits[i] and not unit.leg_bad(i):
                target += 2
        roll = d6(2, self.rng)
        return roll >= target, target, roll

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
                psr_target, psr_roll = None, None
            else:
                passed, psr_target, psr_roll = self._roll_psr(unit, modifier)

            if not passed:
                elev = self.board.elevation(unit.x, unit.y)
                fall_info = self._apply_fall(unit, unit.x, unit.y, elev, elev,
                                             psr_target=psr_target)
                fall_info["psr_reason"] = desc
                if psr_target is not None:
                    fall_info["psr_target"] = psr_target
                    fall_info["psr_roll"] = psr_roll
                falls.append(fall_info)
                # _apply_fall -> apply_damage -> _check_critical -> _apply_critical
                # may have added more entries to unit.pending_psrs;
                # the while loop naturally handles this cascading.

        return falls

    def _fall_water_depth(self, x: int, y: int) -> int:
        """Depth of the water a unit falling in hex (x, y) lands in (0 on a
        bridge deck: Java doEntityFall zeroes waterDepth for a fall onto it)."""
        if self.board.on_bridge_deck(x, y):
            return 0
        return self.board.water_depth(x, y)

    def _fall_facing_and_damage(self, unit: Unit, fall_height: int,
                                water_depth: int = 0) -> tuple[int, str]:
        """Turn a falling unit and return (damage, hit-table side).

        Java ``TWGameManager.doEntityFall``: one d6 gives the direction of the
        fall relative to the current facing (new facing = facing + d6 - 1) and
        with it the side the damage lands on (0 front, 1-2 right, 3 rear,
        4-5 left); damage = round(tonnage / 10) x (levels fallen + 1), half
        rounding up (a 45-ton Preta takes 5, a 35-ton Jenner 4).

        In water the damage is halved (TWGameManager.java:24572-24589; Java
        trace 2026-11-25: a Trebuchet and a Jenner failing to stand in depth-1
        water take 2 each). Water at least as deep as the fall: the unit falls
        underwater and takes round(t / 10) x (levels + 1) // 2. Shallower: half
        the surface damage plus round(t / 10) x (depth + 1) // 2 for the water
        (Java applies the two parts in turn; here they are one total).
        """
        unit.fell = True  # Java Entity.setFallen(true), cleared at the next round
        offset = self.rng.randint(0, 5)
        unit.facing = (unit.facing + offset) % 6
        side = ("front", "right", "right", "rear", "left", "left")[offset]
        per_level = int(unit.template.tonnage / 10.0 + 0.5)
        damage = per_level * (fall_height + 1)
        if water_depth > 0:
            damage //= 2
            if water_depth < fall_height:
                damage += per_level * (water_depth + 1) // 2
        return damage, side

    def _apply_fall_damage(self, unit: Unit, damage: int, side: str) -> Location:
        """Apply fall damage in 5-point groups, each on its own location roll
        of the *side* table (rear armor for a fall onto the back).

        Returns the location of the first group.
        """
        first = None
        while damage > 0:
            group = min(5, damage)
            damage -= group
            hit_loc, is_tac = roll_hit_location(side, self.rng)
            if first is None:
                first = hit_loc
            apply_damage(unit, hit_loc, group, rear=(side == "rear"),
                         rng=self.rng, is_tac=is_tac, eject_board=self.board)
        return first

    def piloting_target(self, unit: Unit, modifier: int = 0) -> int:
        """Java ``getBasePilotingRoll`` for a biped mek (``Unit.base_piloting_target``:
        skill, small cockpit, +3 once for a damaged gyro, per leg +5 destroyed /
        +2 hip / +1 per other actuator), plus *modifier*. ``AUTOMATIC_FAIL`` with
        both legs gone or a destroyed gyro on a standing mek."""
        target = unit.base_piloting_target()
        if target >= AUTOMATIC_FAIL:
            return AUTOMATIC_FAIL
        return target + modifier

    def _apply_fall(self, unit: Unit, fall_x: int, fall_y: int,
                    elev_from: int, elev_to: int,
                    psr_target: int | None = None) -> dict:
        """Apply fall consequences: prone, random facing, damage, then the
        pilot's roll to avoid damage (``crew.pilot_avoid_fall_damage``, Java
        ``doEntityFall`` -> ``checkPilotAvoidFallDamage`` after the damage)
        against the failed roll's target *psr_target* (None: a fall without a
        roll of its own; ``crew.fall_avoid_target``).

        Returns info dict with fall details.
        """
        avoid = fall_avoid_target(unit, psr_target)
        unit.x = fall_x
        unit.y = fall_y
        unit.prone = True
        damage, side = self._fall_facing_and_damage(
            unit, max(0, elev_from - elev_to),
            self._fall_water_depth(fall_x, fall_y))
        fall_height = max(0, elev_from - elev_to)
        hit_loc = self._apply_fall_damage(unit, damage, side)
        pilot = self._pilot_fall_roll(unit, avoid, fall_height)

        return {
            "fall_hex": (fall_x, fall_y),
            "fall_facing": unit.facing,
            "fall_height": fall_height,
            "fall_damage": damage,
            "fall_hit_loc": hit_loc.name,
            "fall_side": side,
            **pilot,
        }

    def _pilot_fall_roll(self, unit: Unit, avoid_target: int, fall_height: int) -> dict:
        """The roll to avoid pilot damage after a mek's fall. Java rolls it
        even when the fall damage has destroyed the unit or doomed its crew
        (``checkPilotAvoidFallDamage`` checks neither); ``damage_crew`` then
        adds nothing / rolls no consciousness."""
        return pilot_avoid_fall_damage(unit, avoid_target, fall_height, self.rng)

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
            best_dist = self.board.hex_distance(cx, cy, dest_x, dest_y)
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
                dist = self.board.hex_distance(nx, ny, dest_x, dest_y)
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
