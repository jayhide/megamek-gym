"""A fall in Java's records: the side it lands on and the move that made it.

The stored Java observations do not hold the action, so the replay harnesses
identify the move Java executed from the records after it. A fall turns the
unit: Java's ``TWGameManager.doEntityFall`` rolls one d6 whose ``d6 - 1`` is
both the turn (new facing = facing + d6 - 1) and the hit-table side (front 0,
right 1-2, rear 3, left 4-5; TWGameManager.java:24885-24901, :25124-25128).
``RollLog``'s ``fall_facing`` is the facing after the fall, and the fall's
first hit-location record names the side. So after a fall at the end of a
move, Java's facing is the fall's, not the move's: the move's facing is any
whose turn to ``fall_facing`` gives the side (``facing_fits``).

The one copy of that rule for every harness that identifies a move this way
(``test_buildings_inside.inside_move``, ``breach_replay.own_move`` and its
dice, ``building_states.identify_skid_move``);
docs/experiments/2026-12-17-validator-audit.md "Move identification after a
fall".
"""
from __future__ import annotations

#: the side a fall lands on by its turn, the fall's d6 - 1
FALL_SIDES = ("front", "right", "right", "rear", "left", "left")
#: the turn (d6 - 1) of each side, the first that gives it: the die a replay
#: feeds when the facing at the fall is not in the record
SIDE_OFFSET = {"front": 0, "right": 1, "rear": 3, "left": 4}

#: Entity.checkRunningWithDamage (Entity.java:8187)
RUN_DAMAGE_TRIGGER = "running with damaged hip actuator or gyro"


def fall_side(facing: int, fall_facing: int) -> str:
    """The hit-table side of a fall from *facing* that leaves the unit
    facing *fall_facing*."""
    return FALL_SIDES[(fall_facing - facing) % 6]


def facing_fits(facing: int, fall_facing: int, side: str | None) -> bool:
    """Whether a unit facing *facing* when it fell can be the one Java's
    records show (its facing after the fall, the fall's side; *side* None:
    no hit-location record, any facing)."""
    return side is None or fall_side(facing, fall_facing) == side


def side_after(hit_locations: list[dict], entity_id: int, seq: int) -> str | None:
    """The side of *entity_id*'s first hit-location record after the record
    numbered *seq* (a fall's damage comes right after its piloting roll), or
    None."""
    return next((h["side"] for h in sorted(hit_locations, key=lambda h: h["seq"])
                 if h["entity_id"] == entity_id and h["seq"] > seq), None)


def makes_end_roll(move: dict, trigger: str, walk_mp: int) -> bool:
    """Whether *move* can make the end-of-move roll *trigger*: running with
    damage follows a run (Entity.checkRunningWithDamage, MovePathHandler.java:
    1328: a ground move over walk MP), a landing roll or a jump into water a
    jump; any move for the other rolls. *move* is a sim move or a Java legal
    move (``is_jump`` / ``jumping``)."""
    jump = bool(move.get("is_jump") or move.get("jumping"))
    if trigger == RUN_DAMAGE_TRIGGER:
        return not jump and move["mp_used"] > walk_mp
    if trigger.startswith(("landing", "jumping")):
        return jump
    return True
