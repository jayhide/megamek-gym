"""PSR (Piloting Skill Roll) and fall resolution mixin for Game."""

from __future__ import annotations

from typing import TYPE_CHECKING

from megamek_gym.sim.breach import set_all_wet, set_locations_exposure
from megamek_gym.sim.crew import (
    automatic_base_avoid_target, fall_avoid_target, pilot_avoid_fall_damage,
)
from megamek_gym.sim.firing import apply_damage, d6, roll_hit_location
from megamek_gym.sim.unit import AUTOMATIC_FAIL, IMPOSSIBLE
from megamek_gym.sim.elevation import hex_elevation, place as place_unit

if TYPE_CHECKING:
    from megamek_gym.sim.unit import Location, Unit

#: The pilot value of an automatic trigger (Java ``PilotingRollData(id,
#: AUTOMATIC_FAIL, value, desc)``: what ``removeAutos`` leaves of it).
AUTOMATIC_PILOT_VALUE = {
    "leg destroyed": 5,   # Mek.destroyLocation, Mek.java:5431-5435
    "gyro destroyed": 1,  # handleStandardGyroHit, TWGameManager.java:21734-21742
}


def psr_base_target(unit: "Unit") -> int:
    """The base piloting roll of every sim piloting roll: Java's
    ``getBasePilotingRoll`` (``Unit.base_piloting_target``; destroyed slots
    only for the gyro / hip / actuator terms, a slot hit this phase counts from
    the next phase, as ``Entity.applyDamage`` marks it destroyed then).
    ``AUTOMATIC_FAIL`` for a dead pilot, a destroyed gyro on a standing mek,
    both legs gone or a shut-down mek, ``IMPOSSIBLE`` for an unconscious pilot."""
    return unit.base_piloting_target()


def assemble_pending_psrs(unit: "Unit", batch: list) -> tuple[int, int | None]:
    """Java's assembled roll for a unit's pending triggers *batch* (``(desc,
    modifier)``, modifier None = automatic): (roll target, avoid target) as
    ``_resolve_pending_psrs`` uses them. The roll target is ``AUTOMATIC_FAIL``
    / ``IMPOSSIBLE`` when no dice are rolled; the avoid target is None for a
    dead pilot (no fall: Java skips a destroyed unit)."""
    base = psr_base_target(unit)
    base_avoid = automatic_base_avoid_target(unit)
    if base_avoid is not None or base >= AUTOMATIC_FAIL:
        # the roll's own target: the base (IMPOSSIBLE for an unconscious pilot)
        return (IMPOSSIBLE if unit.unconscious else AUTOMATIC_FAIL), base_avoid
    total = base + sum(AUTOMATIC_PILOT_VALUE[desc] if m is None else m
                       for desc, m in batch)
    if any(m is None for _, m in batch):
        return AUTOMATIC_FAIL, total
    return total, total


class PsrMixin:
    """PSR rolls, falls, and post-fall recovery."""

    def _psr_base_target(self, unit: Unit) -> int:
        return psr_base_target(unit)

    def _roll_psr(self, unit: Unit, modifier: int = 0) -> tuple[bool, int, int | None]:
        """Roll 2d6 against ``_psr_base_target`` + *modifier* (one check of its
        own: a mid-move water entry, a stand-up after a mid-move fall).

        A dead pilot fails (``AUTOMATIC_FAIL``), an unconscious one cannot roll
        (``IMPOSSIBLE``), a shut-down mek fails (Entity.java:7884-7947). The
        dice are rolled all the same: Java's movement checks
        (``doSkillCheckInPlace`` / ``doSkillCheckWhileMoving``,
        TWGameManager.java:8687-8716, 8839-8877) skip the roll only for an
        automatic success (or a prone mek in place) and otherwise call
        ``Crew.rollPilotingSkill`` (2d6) and compare it with the target, which
        an automatic failure or impossible roll never reaches. (No supported
        move reaches such a check: a mek with an automatic base does not move.)

        Returns (passed, target, roll).
        """
        base = self._psr_base_target(unit)
        target = base if base >= AUTOMATIC_FAIL else base + modifier
        roll = d6(2, self.rng)
        return roll >= target, target, roll

    def _resolve_pending_psrs(self, unit: Unit) -> list[dict]:
        """Java ``resolvePilotingRolls(entity)`` (TWGameManager.java:17520-17858)
        for the unit's pending triggers, then drops them (``game.resetPSRs``).

        Java builds every roll before rolling any: each is the base roll + the
        trigger's own modifiers + every other pending trigger's cumulative
        modifiers (:17679-17706; all the sim's triggers are cumulative, the
        TargetRollModifier default), so all of a phase's rolls share one target,
        base + the sum of the triggers' values. An automatic trigger ("leg
        destroyed": AUTOMATIC_FAIL with value 5, Mek.java:5431-5435; "gyro
        destroyed": value 1, TWGameManager.java:21734-21742) makes every roll
        that carries it an automatic failure. The rolls go in queue order until
        the first failure, which falls with that roll (:17764-17794, :17809-17821)
        and ends the unit's rolls; the pilot then rolls to avoid damage against
        it with the automatic results removed: base + the sum of the values
        (``checkPilotAvoidFallDamage`` -> ``removeAutos``). When the base roll
        itself is automatic (unconscious, destroyed gyro on a standing mek, both
        legs gone, shut down), Java falls at once with the base roll alone, no
        dice (:17712-17742; ``crew.automatic_base_avoid_target``).

        Triggers added by the fall's own damage are dropped: Java resets the
        PSR list after the phase's rolls, and the unit is prone anyway.

        Returns list of fall info dicts (at most one).
        """
        batch, unit.pending_psrs = unit.pending_psrs, []
        if not batch or unit.prone or unit.destroyed:
            return []
        roll_target, avoid = assemble_pending_psrs(unit, batch)
        if avoid is None:
            return []
        if psr_base_target(unit) >= AUTOMATIC_FAIL or automatic_base_avoid_target(unit) is not None:
            # automatic base: one fall with the base roll (reason: all triggers)
            return [self._psr_fall(unit, "; ".join(d for d, _ in batch), avoid, None, None)]
        for desc, _ in batch:
            if roll_target >= AUTOMATIC_FAIL:
                return [self._psr_fall(unit, desc, avoid, None, None)]
            roll = d6(2, self.rng)
            if roll < roll_target:
                return [self._psr_fall(unit, desc, avoid, roll_target, roll)]
        return []

    def _psr_fall(self, unit: Unit, desc: str, avoid: int,
                  psr_target: int | None, psr_roll: int | None) -> dict:
        elev = self.board.elevation(unit.x, unit.y)
        fall_info = self._apply_fall(unit, unit.x, unit.y, elev, elev,
                                     avoid_target=avoid,
                                     to_floor=self.in_place_fall_height(unit, moving=False))
        fall_info["psr_reason"] = desc
        if psr_target is not None:
            fall_info["psr_target"] = psr_target
            fall_info["psr_roll"] = psr_roll
        return fall_info

    def _fall_water_depth(self, x: int, y: int) -> int:
        """Depth of the water a unit falling in hex (x, y) lands in (0 on a
        bridge deck: Java doEntityFall zeroes waterDepth for a fall onto it)."""
        if self.board.on_bridge_deck(x, y):
            return 0
        return self.board.water_depth(x, y)

    def in_place_fall_height(self, unit: Unit, moving: bool) -> int | None:
        """Java's height of a fall in place of a unit **inside a building**
        (ground floor, upper floor or basement: ``elevation.in_building``);
        None anywhere else (the sim's own in-place height, 0, which is
        Java's on the ground, in water and on a roof).

        *moving* (a failed roll in the move, ``doSkillCheckWhileMoving`` with
        source = destination -> ``doEntityFallsInto``, TWGameManager.java:
        8989-9019; the "getting up" roll): |elevation| (the height above the
        floor, no water in a building hex) less the hex's own ``BLDG_ELEV``,
        or, on the ground floor of a hex whose basement has been rolled, the
        basement's depth (``Hex.depth(true)``). Inside it is usually negative:
        ``doEntityFall`` then deals no damage (round(t / 10) x (height + 1) is
        not above 0) and adds no height to the pilot's roll.

        Not moving (the end-of-phase rolls, ``doEntityFall(entity, roll)``,
        :24961-24984): elevation + ``Hex.depth(true)`` (the basement once
        rolled) when the unit is below its hex's building top."""
        from megamek_gym.sim.elevation import in_building, unit_elevation
        b = self.board
        if not in_building(unit, b):
            return None
        x, y = unit.x, unit.y
        e = unit_elevation(unit, b)
        if moving:
            h = abs(e) - b._bldg_elev[x][y]
            if b.has_basement_terrain(x, y) and e == 0:
                h = b.basement_depth(x, y)
            return h
        return e + b.basement_depth(x, y)

    def moving_fall_from(self, prev: tuple[int, int], cur: tuple[int, int], src_elev: int,
                         elev_now: int) -> tuple[tuple[int, int], int]:
        """``doEntityFallsInto(entity, lastElevation, prev, cur, ..)``
        (TWGameManager.java:8989-9019) for a step of a move from inside a
        building, whose *src_elev* (``lastElevation``, the elevation of the
        step before) and *elev_now* (``entity.getElevation()``: the step's,
        set before its rolls, MovePathHandler.java:2457-2458) are the path's,
        not where the hexes put a unit (``moving_fall``): the lower hex by
        level (the one entered when level), the height from the source's
        floor + its elevation (+ its water) to the destination's floor, less
        the destination's ``BLDG_ELEV``; on the ground floor (elevation 0) of
        a hex whose basement is known, the basement's depth. Returns ((x, y)
        fallen into, fall height)."""
        b = self.board
        s, d = prev, cur
        if b.elevation(*s) < b.elevation(*d):
            s, d = d, s
        above = src_elev + b._depth[s[0]][s[1]]
        floor_s = b.elevation(*s) - b._depth[s[0]][s[1]]
        floor_d = b.elevation(*d) - b._depth[d[0]][d[1]]
        h = abs(floor_s + above - floor_d)
        if b._bldg_cf[d[0]][d[1]] > 0:
            h -= b._bldg_elev[d[0]][d[1]]
            if b.has_basement_terrain(*d) and elev_now == 0:
                h = b._depth[d[0]][d[1]] + b.basement_depth(*d)
        return d, h

    def moving_fall(self, prev: tuple[int, int], cur: tuple[int, int]) -> tuple[tuple[int, int], int]:
        """Where a mek falls, and how far, when it fails a piloting roll on
        the step from *prev* into *cur*: Java ``doSkillCheckWhileMoving`` ->
        ``doEntityFallsInto(entity, lastElevation, src, dest, ..)``
        (TWGameManager.java:8885-8891, 8962-8984). It falls into the lower of
        the two hexes by level (the hex entered when they are level, "TW pg
        68"), and the fall height runs from where it stood in the hex left to
        the *floor* of the hex fallen into: a mek stepping off the bank into
        depth-1 water at the bank's level falls 1, one wading on in the same
        water 0. ``doEntityFall`` takes the water back out for the surface
        damage (``_fall_facing_and_damage``, *to_floor*).

        Returns ((x, y) fallen into, fall height to its floor)."""
        b = self.board
        # lastElevation: the unit's elevation in the hex left
        # (MovePathHandler.java:338, 3729), on a roof the hex's own
        # ``BLDG_ELEV`` (worklist row 16 of the unit-elevation entry: until
        # B2 the building group's highest roof, ``_surface_elevation``)
        src_elev = hex_elevation(b, *prev)
        s, d = prev, cur
        if b.elevation(*s) < b.elevation(*d):
            s, d = d, s
        floor_d = b.elevation(*d) - b._depth[d[0]][d[1]]
        return d, abs(b.elevation(*s) + src_elev - floor_d)

    def _fall_facing_and_damage(self, unit: Unit, fall_height: int,
                                water_depth: int = 0,
                                to_floor: int | None = None) -> tuple[int, int, str]:
        """Turn a falling unit and return (surface damage, water damage,
        hit-table side).

        Java ``TWGameManager.doEntityFall``: one d6 gives the direction of the
        fall relative to the current facing (new facing = facing + d6 - 1) and
        with it the side the damage lands on (0 front, 1-2 right, 3 rear,
        4-5 left); damage = round(tonnage / 10) x (levels fallen + 1), half
        rounding up (a 45-ton Preta takes 5, a 35-ton Jenner 4).

        In water the damage is halved (TWGameManager.java:24572-24589; Java
        trace 2026-11-25: a Trebuchet and a Jenner failing to stand in depth-1
        water take 2 each). Water at least as deep as the fall: the unit falls
        underwater and takes round(t / 10) x (levels + 1) // 2, all of it
        water damage. Shallower: half the surface damage, then round(t / 10) x
        (depth + 1) // 2 for the water. Java applies the two parts in turn,
        each in its own 5-point groups, with every location set WET in between
        (:24690-24719), which is what decides the hull-breach rolls of the
        groups (``_apply_fall_damage_parts``); until 2026-11-29 the sim
        applied one total.

        *to_floor*: Java's ``fallHeight`` where the caller has it (a fall on
        entering a hex, ``moving_fall``): the height to the floor of the hex,
        from which ``doEntityFall`` derives the height to the surface
        (``damageHeight = fallHeight - waterDepth``, :24505-24508). Then, in
        Java's words (:24570-24589): surface damage round(t / 10) x
        (damageHeight + 1), halved over water; water damage round(t / 10) x
        (depth + 1) / 2; and "if the waterDepth is larger than the fall
        height, we fell underwater": no surface damage, water damage
        round(t / 10) x (fallHeight + 1) / 2. A mek stepping off the bank into
        depth-1 water takes round(t / 10); until 2026-11-29 the sim gave it
        the half of a fall in place.
        Without it *fall_height* is the drop between hex surfaces, as the
        other callers give it (a fall in place: 0; a collapsed bridge, a
        skid's drop: not Java-checked, numbers unchanged).
        """
        unit.fell = True  # Java Entity.setFallen(true), cleared at the next round
        offset = self.rng.randint(0, 5)
        unit.facing = (unit.facing + offset) % 6
        side = ("front", "right", "right", "rear", "left", "left")[offset]
        per_level = int(unit.template.tonnage / 10.0 + 0.5)
        if to_floor is not None:
            damage_height = to_floor - water_depth if water_depth > 0 else to_floor
            damage = per_level * (damage_height + 1)
            water_damage = 0
            if water_depth > 0:
                damage //= 2
                water_damage = per_level * (water_depth + 1) // 2
            if water_depth >= to_floor and (water_depth != 0 or to_floor != 0):
                damage = 0
                water_damage = per_level * (to_floor + 1) // 2
            return damage, water_damage, side
        damage = per_level * (fall_height + 1)
        water_damage = 0
        if water_depth > 0:
            damage //= 2
            if water_depth >= fall_height:
                damage, water_damage = 0, damage        # fell underwater: all of it water damage
            else:
                water_damage = per_level * (water_depth + 1) // 2
        return damage, water_damage, side

    def _apply_fall_damage_parts(self, unit: Unit, damage: int, water_damage: int,
                                 side: str, water_depth: int) -> "Location":
        """The damage of a fall and the exposure of the hex fallen in, in Java's
        order (``doEntityFall``, TWGameManager.java:24690-24723; the unit is
        already prone in the hex): the surface damage in 5-point groups, with
        the location statuses the unit had before the fall; every location WET
        if it fell into water; the water damage in 5-point groups, each group
        checked for a hull breach of the location it lands on (dice, armor
        left) like any damage; then the exposure of the hex (a prone mek in
        water: every location WET and breached without dice where it has no
        armor; out of water: every location NORMAL).

        Returns the location of the first group."""
        first = self._apply_fall_damage(unit, damage, side)
        if water_depth > 0:
            set_all_wet(unit)
        second = self._apply_fall_damage(unit, water_damage, side)
        set_locations_exposure(unit, water_depth)
        return first if first is not None else second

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
                    psr_target: int | None = None,
                    avoid_target: int | None = None,
                    to_floor: int | None = None) -> dict:
        """Apply fall consequences: prone, random facing, damage, then the
        pilot's roll to avoid damage (``crew.pilot_avoid_fall_damage``, Java
        ``doEntityFall`` -> ``checkPilotAvoidFallDamage`` after the damage)
        against the failed roll's target *psr_target* (None: a fall without a
        roll of its own; ``crew.fall_avoid_target``), or *avoid_target* when
        the caller has assembled Java's roll (``_resolve_pending_psrs``).
        *to_floor*: Java's fall height for a fall on entering the hex
        (``moving_fall``; ``_fall_facing_and_damage``), which is also the
        height of the pilot's roll.

        Returns info dict with fall details.
        """
        avoid = (avoid_target if avoid_target is not None
                 else fall_avoid_target(unit, psr_target))
        self._seat_after_fall(unit, fall_x, fall_y)
        unit.prone = True
        water_depth = self._fall_water_depth(fall_x, fall_y)
        damage, water_damage, side = self._fall_facing_and_damage(
            unit, max(0, elev_from - elev_to), water_depth, to_floor)
        fall_height = max(0, elev_from - elev_to) if to_floor is None else to_floor
        hit_loc = self._apply_fall_damage_parts(unit, damage, water_damage, side,
                                                water_depth)
        damage += water_damage
        pilot = self._pilot_fall_roll(unit, avoid, fall_height)

        return {
            "fall_hex": (fall_x, fall_y),
            "fall_facing": unit.facing,
            "fall_height": fall_height,
            "fall_damage": damage,
            "fall_hit_loc": hit_loc.name if hit_loc is not None else None,  # no damage: no roll
            "fall_side": side,
            **pilot,
        }

    def _seat_after_fall(self, unit: Unit, x: int, y: int) -> None:
        """Where a fallen mek lies: Java ``doEntityFall``'s ``newElevation``
        (TWGameManager.java:24505-24538). A fall in the hex the unit is in, on
        a building hex: at or above the hex's own building top it lies on the
        roof, below it it keeps its elevation (ground floor, upper floor,
        basement). Everything else as a move puts a unit in the hex
        (``elevation.place``: the deck, the roof, the bottom of the water),
        which is Java's for every other fall the sim has."""
        b = self.board
        if ((x, y) == (unit.x, unit.y) and getattr(unit, "elevation_at", None) == (x, y)
                and b._bldg_cf[x][y] > 0):
            top = b._bldg_elev[x][y]
            unit.place(x, y, top if unit.elevation >= top else unit.elevation)
            return
        place_unit(unit, b, x, y)

    def _pilot_fall_roll(self, unit: Unit, avoid_target: int, fall_height: int) -> dict:
        """The roll to avoid pilot damage after a mek's fall. Java rolls it
        even when the fall damage has destroyed the unit or doomed its crew
        (``checkPilotAvoidFallDamage`` checks neither); ``damage_crew`` then
        adds nothing / rolls no consciousness."""
        return pilot_avoid_fall_damage(unit, avoid_target, fall_height, self.rng)

    def _greedy_walk_toward(self, unit: Unit, dest_x: int, dest_y: int,
                            remaining_mp: int, facing: int,
                            enemy_xy: tuple[int, int] | frozenset | None,
                            ) -> tuple[int, int, int, int, int]:
        """Greedy walk from current position toward destination.

        Walk only (no running). Returns (final_x, final_y, final_facing, mp_used, hexes_moved).
        *enemy_xy*: a hex the walk may not enter (Princess's unit: the RL
        unit's), a set of them (the RL unit: its opponents' hexes,
        ``Game._move_rl``), or None.
        """
        if enemy_xy is None:
            blocked = ()
        elif isinstance(enemy_xy, tuple):
            blocked = (enemy_xy,)
        else:
            blocked = enemy_xy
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
                if (nx, ny) in blocked:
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
