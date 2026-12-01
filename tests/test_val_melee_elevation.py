"""Kicks and punches across a level difference and at a prone target, against Java.

Java's rules (``KickAttackAction.toHit``, ``PunchAttackAction.toHitIsImpossible``
/ ``toHit``): a kick reaches a target whose base is at or one level below the
attacker's, a prone target only on the attacker's level; a punch reaches a
target whose base is at the attacker's level or one up, a prone target only one
level up -- so a prone mek on the attacker's own level can be kicked and never
punched. The hit table follows the levels: a punch whose arms are level with the
target's base lands on the kick table (standing target) or the full-body table
(prone target), a kick at a prone target on the full-body table.

Three games of the real Princess (a Preta, whose left arm has a hand and no
weapon) next to an RL Hunchback that stands still (conftest fixtures 110-112):

* ``melee_prone_hill_trace``: the Hunchback lies legless on Woodland (5, 4), a
  hilltop one level above every neighbour -> Java punches, never kicks, and the
  punches land on the full-body table;
* ``melee_prone_flat_trace``: the same on level ground (8, 8) -> Java kicks,
  never punches;
* ``melee_standing_hill_trace``: the Hunchback standing on the hilltop -> Java
  punches on the kick table, never kicks.

Every Java attack must be legal in the sim on the firing-phase state, at
Java's to-hit number, on Java's hit table; on every round Princess stands adjacent the
sim must refuse the attack the source forbids.
"""

import pytest

from megamek_gym.sim.board import BOARD
from megamek_gym.sim.firing import determine_hit_side
from megamek_gym.sim.melee import (
    can_kick, can_punch, compute_kick_tn, compute_punch_tn, physical_hit_table,
)
from tests.sim_validation.fire_plan import unit_name
from tests.sim_validation.reconstruct import (
    physical_phase_attacks, reconstruct_unit, set_firing_state,
)

pytestmark = pytest.mark.validation

_ATTACKS = {"kick_left": ("kick", 1), "kick_right": ("kick", 0),
            "punch_left": ("punch", 1), "punch_right": ("punch", 0)}


def _rounds(trace):
    """(obs, Princess's unit, the RL unit) at each reported firing phase, both
    rebuilt with their firing-phase state. The terminal observation carries no
    firing report and is left out."""
    out = []
    for s in trace.steps:
        o = s.raw_obs
        fr = o.get("firing_report")
        if not fr or not o.get("units"):
            continue
        rl_id = fr["rl_entity"]["entity_id"]
        opp_id = fr["opp_entity"]["entity_id"]
        units = {u["id"]: u for u in o["units"]}
        rl = reconstruct_unit(units[rl_id], unit_name(units[rl_id]))
        opp = reconstruct_unit(units[opp_id], unit_name(units[opp_id]))
        set_firing_state(rl, fr["rl_entity"])
        set_firing_state(opp, fr["opp_entity"])
        out.append((o, opp, rl))
    return out


def _target_fell(roll_log: dict, entity_id: int) -> bool:
    return any(p["entity_id"] == entity_id and not p["passed"] and p["fall_facing"] != -1
               for p in roll_log.get("psrs", []))


def _check(trace, forbidden: str) -> tuple[list[str], dict]:
    """Errors, and the attacks seen as (kind, table) -> count."""
    errors, seen = [], {}
    adjacent = 0
    for o, opp, rl in _rounds(trace):
        where = f"round {o['round'] - 1}"
        log = o.get("roll_log") or {}
        if BOARD.hex_distance(opp.x, opp.y, rl.x, rl.y) == 1 and not _target_fell(log, rl.entity_id):
            adjacent += 1
            if forbidden == "kick" and can_kick(opp, rl, BOARD):
                errors.append(f"{where}: sim lets {opp.template.name} kick from "
                              f"({opp.x},{opp.y}) at ({rl.x},{rl.y}), Java forbids it")
            if forbidden == "punch" and any(can_punch(opp, rl, a, BOARD) for a in (0, 1)):
                errors.append(f"{where}: sim lets {opp.template.name} punch from "
                              f"({opp.x},{opp.y}) at ({rl.x},{rl.y}), Java forbids it")
        for pa in physical_phase_attacks(log):
            kind, idx = _ATTACKS[pa["attack_type"]]
            if _target_fell(log, rl.entity_id) and not rl.prone:
                continue  # posture at the physical phase unknown
            if kind == "kick":
                legal = can_kick(opp, rl, BOARD)
                tn = compute_kick_tn(opp, rl, idx, BOARD)
            else:
                legal = can_punch(opp, rl, idx, BOARD)
                tn = compute_punch_tn(opp, rl, idx, BOARD)
            if not legal:
                errors.append(f"{where}: Java {pa['attack_type']} from ({opp.x},{opp.y}) "
                              f"at ({rl.x},{rl.y}) is illegal in the sim")
            # To-hit number: plain piloting base, no small-cockpit term (until
            # 2026-11-25 the sim added the Preta's +1: sim = Java + 1 on every
            # attack of these traces)
            if tn != pa["to_hit_tn"]:
                errors.append(f"{where}: {pa['attack_type']} to-hit sim {tn}, "
                              f"Java {pa['to_hit_tn']}")
            table = physical_hit_table(kind, opp, rl, BOARD)
            seen[(kind, table)] = seen.get((kind, table), 0) + 1
            if pa["hit"]:
                side = determine_hit_side(opp, rl, BOARD)
                if not any(hl["entity_id"] == rl.entity_id and hl["table"] == table
                           and hl["side"] == side and hl["location"] == pa["hit_location"]
                           for hl in log.get("hit_locations", [])):
                    errors.append(
                        f"{where}: {pa['attack_type']} hit {pa['hit_location']}: no Java "
                        f"hit-location record on the sim's table {table!r} / side {side!r}: "
                        f"{log.get('hit_locations')}")
    seen["adjacent_rounds"] = adjacent
    return errors, seen


def _all_attacks(trace):
    return [pa["attack_type"] for s in trace.steps
            for pa in physical_phase_attacks(s.raw_obs.get("roll_log"))]


def test_prone_target_one_level_up(melee_prone_hill_trace):
    """Java punches the prone unit above it on the full-body table and never kicks."""
    errors, seen = _check(melee_prone_hill_trace, forbidden="kick")
    assert not errors, "\n".join(errors[:10])
    assert not any(a.startswith("kick") for a in _all_attacks(melee_prone_hill_trace))
    assert seen.get(("punch", "normal")), seen


def test_prone_target_same_level(melee_prone_flat_trace):
    """Java kicks the prone unit on its own level (full-body table) and never punches."""
    errors, seen = _check(melee_prone_flat_trace, forbidden="punch")
    assert not errors, "\n".join(errors[:10])
    assert not any(a.startswith("punch") for a in _all_attacks(melee_prone_flat_trace))
    assert seen.get(("kick", "normal")), seen
    assert seen["adjacent_rounds"], seen


def test_standing_target_one_level_up(melee_standing_hill_trace):
    """Java punches the standing unit above it on the kick table and never kicks."""
    errors, seen = _check(melee_standing_hill_trace, forbidden="kick")
    assert not errors, "\n".join(errors[:10])
    assert not any(a.startswith("kick") for a in _all_attacks(melee_standing_hill_trace))
    assert seen.get(("punch", "kick")), seen
