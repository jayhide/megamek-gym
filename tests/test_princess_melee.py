"""Princess's physical-attack choice (sim/melee.py) against Java's, decision by decision.

Fixture: ``tests/data/princess_melee_states.json.gz``, written by
``tools/validation/princess_melee_states.py`` from real-Princess games (Woodland
mirrors, six units) with the bridge's ``rl.debug.melee`` dump (megamek ``RLDebug``;
the fixture was collected on the scratch hook ``scratch/melee-dump`` it came from),
which logs, for every ``PhysicalCalculator.getBestPhysicalAttack`` call, both
units as Java sees them at the physical phase (after weapon fire), Java's to-hit
data of each attack, their damage, and the option Princess returned.

Per decision the sim must agree with Java on

- which attacks are possible (``can_kick`` / ``can_punch`` vs a to-hit value other
  than IMPOSSIBLE), their to-hit numbers (``compute_kick_tn`` /
  ``compute_punch_tn``: the base is plain piloting, no small-cockpit term) and hit
  tables (``physical_hit_table``),
- each attack's damage and the threat arc Princess scores on,
- the attack chosen and its expected damage (``select_best_physical``), exactly,
- and the attack Java then declared (roll log), when it declared one.
"""
from __future__ import annotations

import gzip
import json
import math
from collections import Counter
from functools import lru_cache
from pathlib import Path

import pytest

from megamek_gym.sim import melee
from megamek_gym.sim.board import BOARD
from megamek_gym.sim.los import _mek_elevation
from megamek_gym.sim.unit import Location
from tests.sim_validation.fire_plan import unit_name
from tests.sim_validation.reconstruct import reconstruct_unit

FIXTURE = Path(__file__).parent / "data" / "princess_melee_states.json.gz"
IMPOSSIBLE = 2**31 - 1
_TABLES = {0: "normal", 1: "punch", 2: "kick"}
_SIDES = {0: "front", 1: "rear", 2: "left", 3: "right"}
# PhysicalOption types
_PUNCH_LEFT, _PUNCH_RIGHT, _PUNCH_BOTH, _KICK_LEFT, _KICK_RIGHT = 1, 2, 3, 4, 5
_MOVED = {"MOVE_NONE": "none", "MOVE_WALK": "walk", "MOVE_RUN": "run",
          "MOVE_JUMP": "jump", "MOVE_SPRINT": "sprint"}
_ATTACKS = {"punch_l": ("punch", 1), "punch_r": ("punch", 0),
            "kick_l": ("kick", 1), "kick_r": ("kick", 0)}


# Decisions of the fixture (collected on megamek before the upstream merge)
# whose rules upstream changed and the sim follows
# (docs/experiments/2026-12-16-port-melee-getup.md): a damaged actuator
# of the leg that does not kick (to-hit +2 / +2 / +1 and the halvings count both
# legs: the Trebuchet's and UrbanMech's kicks, and Princess's choice on them),
# and a punch at least 1 (a Locust arm without upper and lower arm actuators:
# 0 on the old Java). Each must still disagree, in the tests named, and no other
# decision may; empty it when
# T-208 re-collects the fixture on the new Java.
_TREB = [("Trebuchet TBT-5S", 6, r) for r in (7, 9, 10)]
_URBIE = [("UrbanMech UM-R60", 23, r) for r in (31, 32)]
_LOCUST = [("Locust LCT-1V", s, r) for s, rounds in
           ((4, (6, 7, 8)), (15, (4, 5, 7)), (20, (7, 8, 12, 13, 14, 15)), (27, (6, 7, 8)))
           for r in rounds]
OLD_JAVA_RULES = {
    "to_hit": set(_TREB + _URBIE),
    "damage": set(_TREB + _URBIE + _LOCUST),
    "choice": set(_TREB + _URBIE),
}


def _without_old_java_rules(test: str, errors: list[str]) -> list[str]:
    """*errors* without those of the decisions ``OLD_JAVA_RULES[test]`` names,
    after checking that each of them is among the errors."""
    wheres = {f"{u} seed {s} round {r}": (u, s, r) for u, s, r in OLD_JAVA_RULES[test]}
    seen = {wheres[w] for e in errors for w in wheres if e.startswith(w + ":") or e.startswith(w + " ")}
    assert seen == OLD_JAVA_RULES[test], sorted(OLD_JAVA_RULES[test] - seen)
    return [e for e in errors
            if not any(e.startswith(w + ":") or e.startswith(w + " ") for w in wheres)]


@lru_cache(maxsize=1)
def _data():
    return json.loads(gzip.decompress(FIXTURE.read_bytes()))


def _decisions():
    return _data()["decisions"]


def _unit(side: dict):
    u = side["unit"]
    unit = reconstruct_unit(u, unit_name(u))
    unit.movement_type = _MOVED[side["moved"]]
    unit.moved_hexes = u["delta_distance"]
    unit.immobile = side["immobile"]
    unit.spotting = side.get("spotting", False)
    # Jump jets lost to critical hits are not in the observation's crit
    # summary: take them off until the jump MP is Java's.
    for loc in list(unit.jump_jets_remaining):
        while unit.jump_mp > side["jump_any"] and unit.jump_jets_remaining[loc] > 0:
            unit.jump_jets_remaining[loc] -= 1
    for i, arm in enumerate(side["arms"]):          # 0 = RA, 1 = LA
        loc = (Location.RA, Location.LA)[i]
        unit.loc_destroyed[loc] = unit.loc_destroyed[loc] or arm["bad"]
        unit.shoulder_destroyed[i] = not arm["sh"]
        unit.upper_arm_destroyed[i] = not arm["ua"]
        unit.lower_arm_destroyed[i] = arm["has_la"] and not arm["la"]
        unit.hand_destroyed[i] = arm["has_hand"] and not arm["hand"]
    for i, leg in enumerate(side["legs"]):          # 0 = RL, 1 = LL
        loc = (Location.RL, Location.LL)[i]
        unit.loc_destroyed[loc] = unit.loc_destroyed[loc] or leg["bad"]
        unit.hip_hits[i] = not leg["hip"]
        unit.upper_leg_destroyed[i] = not leg["ul"]
        unit.lower_leg_destroyed[i] = not leg["ll"]
        unit.foot_destroyed[i] = not leg["foot"]
    return unit


def _pair(d):
    a, t = _unit(d["from"]), _unit(d["to"])
    fired = {i for i, arm in enumerate(d["from"]["arms"]) if arm["fired"]}
    return a, t, fired


def _where(d):
    return f"{d['unit']} seed {d['seed']} round {d['round']}"


def test_fixture_covers_every_unit_and_attack():
    data = _data()
    assert set(data["meta"]["units"]) >= {
        "Jenner JR7-D", "Hunchback HBK-4G", "Preta C-PRT-O Invictus",
        "Locust LCT-1V", "Trebuchet TBT-5S", "UrbanMech UM-R60"}
    best = Counter(d["best"] for d in _decisions())
    # every attack chosen at least once, and one decision with no attack:
    # Java's tie order scores the left kick first and takes the right one
    # only on a strict >, so right kicks are rare (2 of 627)
    for t in (_PUNCH_LEFT, _PUNCH_RIGHT, _PUNCH_BOTH, _KICK_LEFT, _KICK_RIGHT, None):
        assert best[t], best
    tables = Counter((k, d[k]["table"]) for d in _decisions() for k in _ATTACKS
                     if d[k]["v"] != IMPOSSIBLE)
    # kick at a prone target (full-body table), punch uphill (kick table),
    # kick one level down (punch table, KickAttackAction.java:337-343)
    assert tables[("kick_l", 0)] and tables[("punch_l", 2)] and tables[("kick_l", 1)], tables
    # pushes are legal in a few states and never chosen (not ported); no club
    # (the Preta's retractable blade) is ever chosen (not ported)
    assert all(d["best"] in (None, 1, 2, 3, 4, 5) for d in _decisions())


def test_state_reconstruction_matches_java():
    """The inputs the rules read, as rebuilt from the dump, are Java's."""
    for d in _decisions():
        for side in ("from", "to"):
            u = _unit(d[side])
            j = d[side]
            assert _mek_elevation(BOARD, u.x, u.y) == j["unit"]["elevation"], _where(d)
            assert BOARD.elevation(u.x, u.y) == j["hex_level"], _where(d)
            assert u.walk_mp == j["walk"], _where(d)
            assert u.jump_mp == j["jump_any"], _where(d)
            # above 12 = no chance, whatever the sentinel (IMPOSSIBLE for an
            # unconscious pilot, AUTOMATIC_FAIL in the sim)
            assert min(melee._base_piloting_value(u), 13) == min(j["bpr"], 13), (
                _where(d), side)


def _to_hit_errors() -> list[str]:
    errors = []
    for d in _decisions():
        a, t, fired = _pair(d)
        sf = d["from"]["sf"]
        flipped = d["from"]["flipped"]
        for key, (kind, idx) in _ATTACKS.items():
            j = d[key]
            if kind == "kick":
                legal = melee.can_kick(a, t, BOARD)
                tn = melee.compute_kick_tn(a, t, idx, BOARD) if legal else None
            else:
                legal = melee.can_punch(a, t, idx, BOARD, arms_fired=fired,
                                        secondary_facing=sf, arms_flipped=flipped)
                tn = melee.compute_punch_tn(a, t, idx, BOARD) if legal else None
            java_legal = j["v"] != IMPOSSIBLE
            if legal != java_legal:
                errors.append(f"{_where(d)} {key}: sim legal={legal}, Java {j['desc']}")
                continue
            if not legal:
                continue
            if tn != j["v"]:
                errors.append(f"{_where(d)} {key}: sim TN {tn}, Java {j['v']} ({j['desc']})")
            table = melee.physical_hit_table(kind, a, t, BOARD)
            if table != _TABLES[j["table"]]:
                errors.append(f"{_where(d)} {key}: sim table {table}, Java {_TABLES[j['table']]}")
    return errors


def test_each_attack_legality_to_hit_and_table():
    """Legality, to-hit number and hit table of the four attacks, exact."""
    errors = _without_old_java_rules("to_hit", _to_hit_errors())
    assert not errors, f"{len(errors)} mismatches:\n" + "\n".join(errors[:20])


def _damage_errors() -> list[str]:
    errors = []
    for d in _decisions():
        a, t, _ = _pair(d)
        got = (melee.punch_damage(a, 1, BOARD), melee.punch_damage(a, 0, BOARD),
               melee.kick_damage(a, 1, BOARD), melee.kick_damage(a, 0, BOARD))
        want = (d["dmg_punch_l"], d["dmg_punch_r"], d["dmg_kick_l"], d["dmg_kick_r"])
        if got != want:
            errors.append(f"{_where(d)}: damage sim {got}, Java {want}")
        if melee.threat_hit_arc(t, a) != _SIDES[d["arc"]]:
            errors.append(f"{_where(d)}: arc sim {melee.threat_hit_arc(t, a)}, "
                          f"Java {_SIDES[d['arc']]}")
    return errors


def test_damage_and_threat_arc():
    errors = _without_old_java_rules("damage", _damage_errors())
    assert not errors, "\n".join(errors[:20])


def _sim_type(best) -> int | None:
    if best is None:
        return None
    kind, idx = best["attack_type"], best["arm_or_leg_idx"]
    if kind == "double_punch":
        return _PUNCH_BOTH
    if kind == "punch":
        return _PUNCH_LEFT if idx == 1 else _PUNCH_RIGHT
    return _KICK_LEFT if idx == 1 else _KICK_RIGHT


def _choice_errors() -> list[str]:
    errors = []
    for d in _decisions():
        a, t, fired = _pair(d)
        best = melee.select_best_physical(
            a, t, None, arms_fired=fired, board=BOARD,
            secondary_facing=d["from"]["sf"], arms_flipped=d["from"]["flipped"])
        if _sim_type(best) != d["best"]:
            errors.append(f"{_where(d)}: sim {_sim_type(best)} "
                          f"({best and best['expected_damage']}), Java {d['best']} "
                          f"({d.get('best_dmg')})")
        elif best is not None and best["expected_damage"] != d["best_dmg"]:
            errors.append(f"{_where(d)}: score sim {best['expected_damage']!r}, "
                          f"Java {d['best_dmg']!r}")
    return errors


def test_choice_and_expected_damage_match_java():
    """The attack Princess picks and its score, exactly (no tolerance)."""
    errors = _without_old_java_rules("choice", _choice_errors())
    assert not errors, f"{len(errors)} of {len(_decisions())}:\n" + "\n".join(errors[:20])


# The three rules as the sim had them before the port (branch base 4ab88f4,
# the old Java's): test-side only, so that the exemptions above can be shown
# to be exactly the rule change.
def _old_compute_kick_tn(attacker, target, leg_idx, board=None):
    leg_loc = Location.RL if leg_idx == 0 else Location.LL
    if attacker.loc_destroyed[leg_loc]:
        return None
    if attacker.hip_hits[0] or attacker.hip_hits[1]:
        return None
    tn = attacker.template.piloting - 2
    tn += melee._common_modifiers(attacker, target, board)
    if attacker.upper_leg_destroyed[leg_idx]:
        tn += 2
    if attacker.lower_leg_destroyed[leg_idx]:
        tn += 2
    if attacker.foot_destroyed[leg_idx]:
        tn += 1
    return tn


def _old_kick_damage(attacker, leg_idx, board=None):
    if attacker.hip_hits[leg_idx]:
        return 0
    damage = math.floor(attacker.template.tonnage / 5)
    multiplier = 1.0
    if attacker.upper_leg_destroyed[leg_idx]:
        multiplier /= 2.0
    if attacker.lower_leg_destroyed[leg_idx]:
        multiplier /= 2.0
    out = math.floor(damage * multiplier)
    leg_loc = Location.RL if leg_idx == 0 else Location.LL
    if melee._location_wet(attacker, leg_loc, board):
        out = math.ceil(out * 0.5)
    return out


def _old_punch_damage(attacker, arm_idx, board=None):
    arm_loc = Location.RA if arm_idx == 0 else Location.LA
    damage = math.ceil(attacker.template.tonnage / 10)
    multiplier = 1.0
    if attacker.upper_arm_destroyed[arm_idx]:
        multiplier /= 2.0
    if not melee._lower_arm_working(attacker, arm_idx):
        multiplier /= 2.0
    if attacker.shoulder_destroyed[arm_idx]:
        damage = 0
    out = math.floor(damage * multiplier)
    if melee._location_wet(attacker, arm_loc, board):
        out = math.ceil(out * 0.5)
    return out


@pytest.fixture
def old_java_rules(monkeypatch):
    monkeypatch.setattr(melee, "compute_kick_tn", _old_compute_kick_tn)
    monkeypatch.setattr(melee, "kick_damage", _old_kick_damage)
    monkeypatch.setattr(melee, "punch_damage", _old_punch_damage)


def test_old_java_rules_are_exactly_the_exemptions(old_java_rules):
    """With the pre-port rules substituted, the stored old-Java decisions agree
    with no exemption at all: ``OLD_JAVA_RULES`` exempts the rule change and
    nothing else (the tests above show each exempted decision disagrees on the
    ported rules)."""
    assert _to_hit_errors() == []
    assert _damage_errors() == []
    assert _choice_errors() == []


_DECLARED = {"punch_left": _PUNCH_LEFT, "punch_right": _PUNCH_RIGHT,
             "kick_left": _KICK_LEFT, "kick_right": _KICK_RIGHT}


def test_java_declared_its_choice():
    """Fixture consistency: the roll log holds the option the hook logged, at
    the hook's to-hit number (both punches = two punch records). The roll
    log is attributed to a round by the observation that carries it, which
    can hold two rounds' attacks, so this checks inclusion."""
    keys = {_PUNCH_LEFT: ["punch_l"], _PUNCH_RIGHT: ["punch_r"],
            _PUNCH_BOTH: ["punch_l", "punch_r"], _KICK_LEFT: ["kick_l"],
            _KICK_RIGHT: ["kick_r"]}
    names = {"punch_l": "punch_left", "punch_r": "punch_right",
             "kick_l": "kick_left", "kick_r": "kick_right"}
    by_game: dict = {}
    for d in _decisions():
        by_game.setdefault((d["unit"], d["seed"]), {})[d["round"]] = d["declared"]
    n = 0
    for d in _decisions():
        if d["best"] is None:
            continue
        rounds = by_game[(d["unit"], d["seed"])]
        near = [pa for r in (d["round"] - 1, d["round"], d["round"] + 1)
                for pa in rounds.get(r, [])]
        if not near and d["round"] == max(rounds):
            continue   # the game's last physical phase: the trace may end before
            #            an observation carries its roll log
        for k in keys[d["best"]]:
            assert any(pa["attack_type"] == names[k] and pa["to_hit_tn"] == d[k]["v"]
                       for pa in near), (_where(d), k, near)
            n += 1
    assert n
