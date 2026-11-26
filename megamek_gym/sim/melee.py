"""Physical attack (kick/punch) resolution for the sim.

Ports the subset of Java's PhysicalCalculator and KickAttackAction/PunchAttackAction
needed for Princess AI melee decisions in 1v1 combat.

Phase order: movement → firing → **physical** → heat → end.
"""

from __future__ import annotations

import math
import random

from megamek_gym.sim.board import Board
from megamek_gym.sim.los import _mek_elevation
from megamek_gym.sim.firing import (
    apply_damage, d6, determine_hit_side, roll_hit_location,
    target_movement_modifier,
)
from megamek_gym.sim.unit import (
    HIT_TABLE_KICK_FRONT, HIT_TABLE_KICK_LEFT, HIT_TABLE_KICK_REAR,
    HIT_TABLE_KICK_RIGHT, HIT_TABLE_PUNCH_FRONT, HIT_TABLE_PUNCH_LEFT,
    HIT_TABLE_PUNCH_REAR, HIT_TABLE_PUNCH_RIGHT, Location, Unit,
)

# P(2d6 >= N) for N in [2..13]
_P_2D6_GE = {
    2: 36 / 36, 3: 35 / 36, 4: 33 / 36, 5: 30 / 36,
    6: 26 / 36, 7: 21 / 36, 8: 15 / 36, 9: 10 / 36,
    10: 6 / 36, 11: 3 / 36, 12: 1 / 36, 13: 0.0,
}



def _p_2d6_ge(tn: int) -> float:
    """P(2d6 >= tn), Java ``Compute.oddsAbove``'s bounds: certain at 2 or
    below (a kick at a prone target by a unit that stood still is TN 1),
    impossible above 12."""
    if tn <= 2:
        return 1.0
    return _P_2D6_GE.get(tn, 0.0)


LEFT = 0
RIGHT = 1


# ---------------------------------------------------------------------------
# Eligibility
# ---------------------------------------------------------------------------

def _base_level(unit: Unit, board: Board) -> int:
    """Absolute level of the unit's base: Java ``hex.getLevel() +
    entity.getElevation()`` (the roof or the bridge deck, the bottom in water)."""
    return board.elevation(unit.x, unit.y) + _mek_elevation(board, unit.x, unit.y)


def _unit_height(unit: Unit) -> int:
    """Java ``Mek.height()``: 0 for a prone mek, 1 standing."""
    return 0 if unit.prone else 1


def kick_elevation_ok(attacker: Unit, target: Unit, board: Board) -> bool:
    """Java ``KickAttackAction.toHit``: impossible when the attacker's base is
    below the target's base or above its top ("Target elevation not in
    range"), and a prone target only from the same level (``ProneMekKick``;
    with a prone mek's height 0 the first rule already says so). A standing
    target can be kicked on the same level or one level down."""
    a = _base_level(attacker, board)
    t = _base_level(target, board)
    if a < t or a > t + _unit_height(target):
        return False
    if target.prone and t != a:
        return False
    return True


def punch_elevation_ok(attacker: Unit, target: Unit, board: Board) -> bool:
    """Java ``PunchAttackAction.toHitIsImpossible``: the attacker's arms are at
    its base + 1 (``relHeight``); impossible when the target's base is above
    them or its top below them, and a prone target only one level up
    (``ProneMekPunch``; again implied by the first rule). A standing target
    can be punched on the same level or one level up, a prone one only one
    level up -- never on the attacker's own level."""
    arms = _base_level(attacker, board) + 1
    t = _base_level(target, board)
    if t > arms or t + _unit_height(target) < arms:
        return False
    if target.prone and t != arms:
        return False
    return True


def physical_hit_table(attack_type: str, attacker: Unit, target: Unit,
                       board: Board | None) -> str:
    """Hit table of a kick / punch: "kick", "punch" or "normal" (2d6).

    Java ``PunchAttackAction.toHit``: arms level with the target's base ->
    the full-body table against a prone target (height 0), the kick table
    against a standing one; otherwise the punch table.
    ``KickAttackAction.toHit``: attacker's base below the target's top ->
    kick table; a prone target (height 0) -> the full-body table. A kick at a
    standing target one level down is on Java's punch table; the sim keeps
    the kick table there (no Java trace pins that case yet, BACKLOG).
    """
    if attack_type == "kick":
        return "normal" if target.prone else "kick"
    if board is not None and _base_level(attacker, board) + 1 == _base_level(target, board):
        return "normal" if target.prone else "kick"
    return "punch"


def can_kick(attacker: Unit, target: Unit, board: Board) -> bool:
    """Whether the attacker can kick the target at all (any leg).

    Java KickAttackAction.toHit() impossibility checks:
    - Not a mek (always true in our sim)
    - Both legs must not be destroyed
    - Both hips must be operational
    - Not prone, not shutdown
    - Adjacent (distance == 1)
    - Target in forward arc
    - Did not sprint
    - Target elevation in range, a prone target on the same level only
      (``kick_elevation_ok``)
    """
    if attacker.destroyed or attacker.prone or attacker.shutdown:
        return False
    if target.destroyed:
        return False
    if board.hex_distance(attacker.x, attacker.y, target.x, target.y) != 1:
        return False
    # Both legs must be present
    if attacker.loc_destroyed[Location.RL] or attacker.loc_destroyed[Location.LL]:
        return False
    # Both hips must be operational (Java: lines 220-226 of KickAttackAction)
    if attacker.hip_hits[0] or attacker.hip_hits[1]:
        return False
    # Can't kick after sprinting (can't do anything after sprinting)
    if attacker.movement_type == "sprint":
        return False
    # Target must be in forward arc
    if not _in_forward_arc(attacker, target, board):
        return False
    if not kick_elevation_ok(attacker, target, board):
        return False
    return True


def can_punch(attacker: Unit, target: Unit, arm_idx: int, board: Board,
              arms_fired: set[int] | None = None) -> bool:
    """Whether the attacker can punch with the given arm (0=RA, 1=LA).

    Java PunchAttackAction.toHit() impossibility checks:
    - Arm location not destroyed
    - Shoulder not destroyed
    - Has lower arm actuator (template.has_lower_arm)
    - Not prone, not shutdown, adjacent, target in arc
    - Did not fire weapons from this arm in the firing phase
    - Target elevation in range, a prone target one level up only
      (``punch_elevation_ok``)
    """
    if attacker.destroyed or attacker.prone or attacker.shutdown:
        return False
    if target.destroyed:
        return False
    if board.hex_distance(attacker.x, attacker.y, target.x, target.y) != 1:
        return False
    # Can't punch with an arm that fired weapons
    if arms_fired is not None and arm_idx in arms_fired:
        return False
    arm_loc = Location.RA if arm_idx == 0 else Location.LA
    if attacker.loc_destroyed[arm_loc]:
        return False
    if not attacker.template.has_lower_arm[arm_idx]:
        return False
    if attacker.shoulder_destroyed[arm_idx]:
        return False
    if attacker.movement_type == "sprint":
        return False
    # Target must be in forward arc
    if not _in_forward_arc(attacker, target, board):
        return False
    if not punch_elevation_ok(attacker, target, board):
        return False
    return True


def _in_forward_arc(attacker: Unit, target: Unit, board: Board) -> bool:
    """Check if target is in attacker's forward 60-degree arc (each side)."""
    bearing = board.hex_bearing(attacker.x, attacker.y, target.x, target.y)
    facing_angle = attacker.facing * 60
    relative = (round(bearing) - facing_angle) % 360
    return relative <= 60 or relative >= 300


# ---------------------------------------------------------------------------
# To-hit computation
# ---------------------------------------------------------------------------

def compute_kick_tn(attacker: Unit, target: Unit, leg_idx: int) -> int | None:
    """Compute kick to-hit target number for a specific leg.

    Returns None if the kick is impossible with this leg.
    leg_idx: 0=RL, 1=LL.
    """
    leg_loc = Location.RL if leg_idx == 0 else Location.LL
    if attacker.loc_destroyed[leg_loc]:
        return None
    # Both hips must work (already checked in can_kick, but defensive)
    if attacker.hip_hits[0] or attacker.hip_hits[1]:
        return None

    # Base: piloting - 2 (kicks are easier)
    tn = attacker.template.piloting - 2

    # Cockpit modifier (e.g. Preta small cockpit: +1)
    tn += attacker.template.cockpit_modifier

    # Leg actuator damage on the kicking leg
    if attacker.upper_leg_destroyed[leg_idx]:
        tn += 2
    if attacker.lower_leg_destroyed[leg_idx]:
        tn += 2
    if attacker.foot_destroyed[leg_idx]:
        tn += 1

    # Attacker movement modifier (same as weapon fire)
    tn += _attacker_movement_mod(attacker)

    # Target movement modifier (TMM)
    tn += target_movement_modifier(target.moved_hexes,
                                   is_jump=(target.movement_type == "jump"))

    # Target prone (-2 for adjacent physical attacks)
    if target.prone:
        tn -= 2

    # Target immobile (-4 for shutdown)
    if target.shutdown:
        tn -= 4

    return tn


def compute_punch_tn(attacker: Unit, target: Unit, arm_idx: int) -> int | None:
    """Compute punch to-hit target number for a specific arm.

    Returns None if the punch is impossible with this arm.
    arm_idx: 0=RA, 1=LA.
    """
    arm_loc = Location.RA if arm_idx == 0 else Location.LA
    if attacker.loc_destroyed[arm_loc]:
        return None
    if attacker.shoulder_destroyed[arm_idx]:
        return None
    if not attacker.template.has_lower_arm[arm_idx]:
        return None

    # Base: piloting skill (no -2 bonus like kicks)
    tn = attacker.template.piloting

    # Cockpit modifier
    tn += attacker.template.cockpit_modifier

    # Arm actuator damage on the punching arm
    if attacker.upper_arm_destroyed[arm_idx]:
        tn += 2
    if attacker.lower_arm_destroyed[arm_idx]:
        tn += 2

    # Attacker movement modifier
    tn += _attacker_movement_mod(attacker)

    # Target movement modifier
    tn += target_movement_modifier(target.moved_hexes,
                                   is_jump=(target.movement_type == "jump"))

    # Target prone (-2)
    if target.prone:
        tn -= 2

    # Target immobile (-4)
    if target.shutdown:
        tn -= 4

    return tn


def _attacker_movement_mod(attacker: Unit) -> int:
    """Attacker movement modifier for physical attacks (same as weapons)."""
    if attacker.movement_type == "jump":
        return 3
    elif attacker.movement_type == "run":
        return 2
    elif attacker.movement_type == "walk":
        return 1
    return 0


# ---------------------------------------------------------------------------
# Damage
# ---------------------------------------------------------------------------

def kick_damage(attacker: Unit, leg_idx: int) -> int:
    """Kick damage for a specific leg.

    Java KickAttackAction.getDamageFor(): floor(tonnage/5),
    halved for each destroyed upper/lower leg actuator, zero if hip destroyed.
    """
    if attacker.hip_hits[leg_idx]:
        return 0
    damage = math.floor(attacker.template.tonnage / 5)
    if attacker.upper_leg_destroyed[leg_idx]:
        damage = math.floor(damage / 2)
    if attacker.lower_leg_destroyed[leg_idx]:
        damage = math.floor(damage / 2)
    return damage


def punch_damage(attacker: Unit, arm_idx: int) -> int:
    """Punch damage for a specific arm.

    Java PunchAttackAction.getDamageFor(): ceil(tonnage/10).
    No actuator damage reduction for punches (only TN penalty).
    """
    return math.ceil(attacker.template.tonnage / 10)


# ---------------------------------------------------------------------------
# Hit location
# ---------------------------------------------------------------------------

def roll_melee_hit_location(
    attack_type: str, side: str, rng: random.Random
) -> Location:
    """Roll 1d6 on the appropriate melee hit location table.

    attack_type: "kick" or "punch"
    side: "front", "left", "right", "rear"
    """
    roll = rng.randint(1, 6)
    if attack_type == "kick":
        table = {
            "front": HIT_TABLE_KICK_FRONT,
            "rear": HIT_TABLE_KICK_REAR,
            "left": HIT_TABLE_KICK_LEFT,
            "right": HIT_TABLE_KICK_RIGHT,
        }[side]
    else:  # punch
        table = {
            "front": HIT_TABLE_PUNCH_FRONT,
            "rear": HIT_TABLE_PUNCH_REAR,
            "left": HIT_TABLE_PUNCH_LEFT,
            "right": HIT_TABLE_PUNCH_RIGHT,
        }[side]
    return table[roll]


def _roll_physical_location(attack_type: str, attacker: Unit, target: Unit,
                            side: str, rng: random.Random,
                            board: Board | None) -> tuple[Location, bool]:
    """Roll a kick / punch hit on the table ``physical_hit_table`` picks:
    (location, through-armor critical). Only the full-body table (2d6) has a
    TAC (a 2); the 1d6 kick / punch tables have none."""
    table = physical_hit_table(attack_type, attacker, target, board)
    if table == "normal":
        return roll_hit_location(side, rng)
    return roll_melee_hit_location(table, side, rng), False


# ---------------------------------------------------------------------------
# Princess AI: select best physical attack
# ---------------------------------------------------------------------------

def select_best_physical(
    attacker: Unit, target: Unit, rng: random.Random,
    arms_fired: set[int] | None = None,
    board: Board | None = None,
) -> dict | None:
    """Princess AI melee decision: pick the best physical attack.

    Simplified port of Java's PhysicalCalculator.getBestPhysicalAttack().
    Evaluates kicks and punches, picks highest expected damage.
    Returns dict with keys: attack_type, arm_or_leg_idx, expected_damage.
    Returns None if no attack is worthwhile.

    *arms_fired*: set of arm indices (0=RA, 1=LA) that fired weapons this
    turn and therefore cannot punch.
    """
    best = None
    best_score = 0.0

    # Evaluate kicks (left and right leg)
    if can_kick(attacker, target, board):
        for leg_idx in (0, 1):
            tn = compute_kick_tn(attacker, target, leg_idx)
            if tn is None or tn > 12:
                continue
            dmg = kick_damage(attacker, leg_idx)
            if dmg <= 0:
                continue
            p_hit = _p_2d6_ge(tn)
            p_miss = 1.0 - p_hit

            expected = p_hit * dmg

            # Kick hit bonus: target must make PSR or fall
            # Target fall damage = tonnage // 10
            target_fall_dmg = target.template.tonnage // 10
            # P(target fails PSR) — base piloting + gyro hits
            target_psr_tn = (target.template.piloting + target.gyro_hits
                             + target.template.cockpit_modifier)
            for i in range(2):
                if target.hip_hits[i]:
                    target_psr_tn += 2
            p_target_falls = 1.0 - _p_2d6_ge(target_psr_tn)
            expected += p_hit * target_fall_dmg * p_target_falls

            # Kick miss penalty: attacker PSR or fall
            attacker_fall_dmg = attacker.template.tonnage // 10
            # Mobility weight: sqrt(1 / (walkMP + jumpMP)) matching Java
            total_mp = max(1, attacker.walk_mp + attacker.jump_mp)
            mobility_weight = math.sqrt(1.0 / total_mp)
            expected -= p_miss * attacker_fall_dmg * mobility_weight

            if expected > best_score:
                best_score = expected
                best = {
                    "attack_type": "kick",
                    "arm_or_leg_idx": leg_idx,
                    "expected_damage": expected,
                }

    # Evaluate punches (RA=0, LA=1)
    for arm_idx in (0, 1):
        if not can_punch(attacker, target, arm_idx, board, arms_fired=arms_fired):
            continue
        tn = compute_punch_tn(attacker, target, arm_idx)
        if tn is None or tn > 12:
            continue
        dmg = punch_damage(attacker, arm_idx)
        if dmg <= 0:
            continue
        p_hit = _p_2d6_ge(tn)
        expected = p_hit * dmg
        # No miss penalty for punches, no target PSR from punches

        if expected > best_score:
            best_score = expected
            best = {
                "attack_type": "punch",
                "arm_or_leg_idx": arm_idx,
                "expected_damage": expected,
            }

    # Also evaluate double punch (both arms)
    if (can_punch(attacker, target, 0, board, arms_fired=arms_fired)
            and can_punch(attacker, target, 1, board, arms_fired=arms_fired)):
        tn_ra = compute_punch_tn(attacker, target, 0)
        tn_la = compute_punch_tn(attacker, target, 1)
        if tn_ra is not None and tn_ra <= 12 and tn_la is not None and tn_la <= 12:
            dmg_ra = punch_damage(attacker, 0)
            dmg_la = punch_damage(attacker, 1)
            expected = (_p_2d6_ge(tn_ra) * dmg_ra
                        + _p_2d6_ge(tn_la) * dmg_la)
            if expected > best_score:
                best_score = expected
                best = {
                    "attack_type": "double_punch",
                    "arm_or_leg_idx": -1,  # both arms
                    "expected_damage": expected,
                }

    return best


# ---------------------------------------------------------------------------
# Resolution
# ---------------------------------------------------------------------------

def resolve_physical_attack(
    attacker: Unit, target: Unit,
    attack: dict, rng: random.Random,
    board: Board | None = None,
) -> dict:
    """Resolve a physical attack chosen by select_best_physical().

    Returns a result dict with attack details and outcome.
    If *board* is provided, building damage absorption applies to the target.
    """
    attack_type = attack["attack_type"]
    side = determine_hit_side(attacker, target, board)
    is_rear = (side == "rear")

    if attack_type == "double_punch":
        return _resolve_double_punch(attacker, target, side, is_rear, rng,
                                     board=board)
    elif attack_type == "kick":
        return _resolve_kick(attacker, target, attack["arm_or_leg_idx"],
                             side, is_rear, rng, board=board)
    else:  # punch
        return _resolve_punch(attacker, target, attack["arm_or_leg_idx"],
                              side, is_rear, rng, board=board)


def _resolve_kick(
    attacker: Unit, target: Unit, leg_idx: int,
    side: str, is_rear: bool, rng: random.Random,
    board: "Board | None" = None,
) -> dict:
    tn = compute_kick_tn(attacker, target, leg_idx)
    dmg = kick_damage(attacker, leg_idx)
    roll = d6(2, rng)
    hit = roll >= tn

    result = {
        "attacker": attacker.entity_id,
        "target": target.entity_id,
        "attack_type": "kick",
        "leg_idx": leg_idx,
        "roll": roll,
        "tn": tn,
        "hit": hit,
        "damage": 0,
        "location": None,
    }

    if hit:
        loc, is_tac = _roll_physical_location("kick", attacker, target, side, rng, board)
        actual_dmg = apply_damage(target, loc, dmg, rear=is_rear, rng=rng,
                                  is_tac=is_tac, board=board)
        result["damage"] = actual_dmg
        result["location"] = loc
        # Successful kick forces target PSR (modifier 0)
        if not target.destroyed and not target.prone:
            target.pending_psrs.append(("kicked", 0))
    else:
        # Missed kick forces attacker PSR (modifier 0)
        if not attacker.destroyed and not attacker.prone:
            attacker.pending_psrs.append(("missed kick", 0))

    return result


def _resolve_punch(
    attacker: Unit, target: Unit, arm_idx: int,
    side: str, is_rear: bool, rng: random.Random,
    board: "Board | None" = None,
) -> dict:
    tn = compute_punch_tn(attacker, target, arm_idx)
    dmg = punch_damage(attacker, arm_idx)
    roll = d6(2, rng)
    hit = roll >= tn

    result = {
        "attacker": attacker.entity_id,
        "target": target.entity_id,
        "attack_type": "punch",
        "arm_idx": arm_idx,
        "roll": roll,
        "tn": tn,
        "hit": hit,
        "damage": 0,
        "location": None,
    }

    if hit:
        loc, is_tac = _roll_physical_location("punch", attacker, target, side, rng, board)
        actual_dmg = apply_damage(target, loc, dmg, rear=is_rear, rng=rng,
                                  is_tac=is_tac, board=board)
        result["damage"] = actual_dmg
        result["location"] = loc
    # No PSR for missed punches or hit punches (standard rules)

    return result


def _resolve_double_punch(
    attacker: Unit, target: Unit,
    side: str, is_rear: bool, rng: random.Random,
    board: "Board | None" = None,
) -> dict:
    """Resolve a double punch (both arms attack)."""
    results = []
    total_damage = 0

    for arm_idx in (0, 1):  # RA, LA
        tn = compute_punch_tn(attacker, target, arm_idx)
        dmg = punch_damage(attacker, arm_idx)
        roll = d6(2, rng)
        hit = roll >= tn

        sub = {
            "arm_idx": arm_idx,
            "roll": roll,
            "tn": tn,
            "hit": hit,
            "damage": 0,
            "location": None,
        }

        if hit:
            loc, is_tac = _roll_physical_location("punch", attacker, target, side, rng, board)
            actual_dmg = apply_damage(target, loc, dmg, rear=is_rear, rng=rng,
                                      is_tac=is_tac, board=board)
            sub["damage"] = actual_dmg
            sub["location"] = loc
            total_damage += actual_dmg

        results.append(sub)

    return {
        "attacker": attacker.entity_id,
        "target": target.entity_id,
        "attack_type": "double_punch",
        "punches": results,
        "damage": total_damage,
    }
