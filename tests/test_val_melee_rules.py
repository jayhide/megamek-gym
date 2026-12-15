"""Kick and punch to-hit and damage rules of upstream MegaMek against a live JVM.

Upstream (merged on megamek ``upstream-sync-1215``) changed four rules the sim
follows since docs/experiments/2026-12-16-port-melee-getup.md:

* kick to-hit: +2 upper leg, +2 lower leg, +1 foot actuator not working, for
  **both** legs, stacking (``KickAttackAction.toHit``, KickAttackAction.java:381-392;
  before: the kicking leg only);
* kick damage: halved rounding down per upper / lower leg actuator not working
  in **either** leg (KickAttackAction.java:167-178);
* a wet kick (the kicking leg underwater) and a wet punch (the arm underwater)
  halve rounding **down** (KickAttackAction.java:181-184,
  PunchAttackAction.java:436-438; before: up);
* kick and punch damage at least 1 (KickAttackAction.java:188,
  PunchAttackAction.java:446); a punch from an arm whose shoulder is gone stays 0
  (returned before the minimum, :432-434).

No stored fixture exercised them on the new Java (all 41 physical-exchange tests
pass there), so this file plays its own games: the real Princess, every weapon
destroyed, next to an RL unit that stands still (``firing_strategy="none"``),
with leg actuators of her unit destroyed through ``inject_state``'s server-side
``crit_state`` and the bridge's ``rl.debug.melee`` dump on
(``PhysicalCalculator.rlMeleeDump``: per physical-phase decision both units as
Java sees them, Java's to-hit data of every kick and punch and their damage,
``getDamageFor``). Per dump the sim must give the same legality, to-hit number,
hit table and damage, exactly, on the units rebuilt from the dump
(``tests/test_princess_melee.py``'s reconstruction).

Cases (``CASES``): a Hunchback with its left upper leg actuator gone (the right
kick +2 and halved); a Trebuchet with actuators gone in both legs (+5 for either
kick, damage 10 -> 2); a Locust whose damage halves to 0 before the minimum; a
Hunchback held in depth-1 water on BattleForce 2 (walk MP 0 from its actuators
and heat 9 sent before every RL move) kicking a unit in the water beside it
(10 -> 5 -> wet 2); a Hunchback with no working upper or lower leg actuator (walk
MP 0) in Downtown's depth-2 hex (7, 8) punching a unit in the depth-1 hex north
of it (5 -> wet 2).

Usage:
    poetry run pytest -m validation --megamek-dir=../megamek -n0 tests/test_val_melee_rules.py -v
"""
from __future__ import annotations

import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import pytest

from megamek_gym.sim import melee
from megamek_gym.sim.board import BOARD, Board
from megamek_gym.sim.los import _mek_elevation
from tests.test_princess_melee import _ATTACKS, _TABLES, IMPOSSIBLE, _unit

pytestmark = pytest.mark.validation

HBK, TBT, LCT = "Hunchback HBK-4G", "Trebuchet TBT-5S", "Locust LCT-1V"
WOODLAND = "Map Set 6/16x17 Woodland"
BF2 = "Map Set 6/16x17 BattleForce 2"
DOWNTOWN = "Map Set 6/16x17 City (Downtown)"

#: name -> (unit of both sides, board, RL hex, Princess's hex, her leg actuators
#: destroyed (inject_state crit_state), her heat sent before every RL move or
#: None, rounds)
CASES = {
    "other_leg": (HBK, WOODLAND, (8, 8), (8, 9),
                  {"left_leg": {"upper_leg_hits": 1}}, None, 8),
    "both_legs": (TBT, WOODLAND, (8, 8), (8, 9),
                  {"right_leg": {"lower_leg_hits": 1},
                   "left_leg": {"upper_leg_hits": 1, "foot_hits": 1}}, None, 8),
    # 20 t: 4 -> 2 -> 1 -> 0 -> at least 1
    "minimum": (LCT, WOODLAND, (8, 8), (8, 9),
                {"right_leg": {"upper_leg_hits": 1},
                 "left_leg": {"upper_leg_hits": 1, "lower_leg_hits": 1}}, None, 8),
    # walk 4 - 3 actuators - 1 (heat 9) = 0: she stays in the water at (4, 12);
    # every hex next to (4, 13) is depth-1 water
    "wet_kick": (HBK, BF2, (4, 13), (4, 12),
                 {"right_leg": {"upper_leg_hits": 1, "foot_hits": 1},
                  "left_leg": {"foot_hits": 1}}, 9, 6),
    # walk 4 - 4 actuators = 0: she stays in Downtown's only depth-2 hex; the RL
    # unit one level up in the depth-1 hex (7, 7) can be punched, not kicked
    "wet_punch": (HBK, DOWNTOWN, (7, 7), (7, 8),
                  {"right_leg": {"upper_leg_hits": 1, "lower_leg_hits": 1},
                   "left_leg": {"upper_leg_hits": 1, "lower_leg_hits": 1}}, None, 6),
}
#: what Java must show in at least one dump of the case (the rule it is for),
#: stated on Java's own terms: (attack key, damage), and whether that attack is legal
EXPECT = {
    "other_leg": ("kick_r", 5, True),      # 10 halved for the other leg's upper actuator
    "both_legs": ("kick_r", 2, True),      # 10 -> 5 -> 2
    "minimum": ("kick_r", 1, None),        # 0 before the minimum
    "wet_kick": ("kick_l", 2, True),       # 10 -> 5 -> wet 2
    "wet_punch": ("punch_l", 2, True),     # 5 -> wet 2
}
# Port offsets inside the session's span no other trace uses (conftest: up to 167,
# test_val_bridge_fields.py: 181-185, test_val_sprint.py: 187-191)
PORT_OFFSET = 193
SEEDS = range(1, 4)
_LINE = re.compile(r"\[rl-melee\] (\{.*\})\s*$")


def _board(megamek_dir, name):
    if name == WOODLAND:
        return BOARD
    return Board.from_file(Path(megamek_dir) / "megamek" / "data" / "boards" / f"{name}.board")


def _dumps(log: Path) -> list[dict]:
    return [json.loads(m.group(1)) for line in open(log, errors="replace")
            if (m := _LINE.search(line))]


def _shortfall(name, dumps) -> list[str]:
    key, dmg, legal = EXPECT[name]
    seen = [d for d in dumps if d[f"dmg_{key}"] == dmg
            and (legal is None or (d[key]["v"] != IMPOSSIBLE) == legal)]
    return [] if seen else [f"a dump with {key} damage {dmg} (legal={legal})"]


def _collect(megamek_dir, port, name):
    """Princess's dumps of one case: seeded games until one shows the rule
    (Princess's games are not reproducible run to run, coverage.py)."""
    from megamek_gym.sim.unit import UNIT_TEMPLATES
    from tests.sim_validation.collector import collect_game_trace
    unit, board, rl_xy, opp_xy, crits, heat, rounds = CASES[name]
    tmpl = UNIT_TEMPLATES[unit]
    ent = {"owner": 1, "weapons_destroyed": list(range(len(tmpl.weapons) + tmpl.has_ams)),
           "crit_state": crits, "crit_state_on_server": True}
    if heat is not None:
        ent["heat"] = heat
    step = None if heat is None else {"entities": [{"owner": 1, "heat": heat}]}
    shortfalls = {}
    for seed in SEEDS:
        collect_game_trace(
            megamek_dir=megamek_dir, port=port, max_rounds=rounds, rl_unit=unit,
            opponent_unit=unit, board=board, rl_fixed_coords=rl_xy,
            opponent_fixed_coords=opp_xy, firing_strategy="none", rng_seed=seed,
            initial_state={"entities": [ent]}, step_state=step)
        dumps = _dumps(Path(megamek_dir) / f"rl_java_{port}.log")
        missing = _shortfall(name, dumps)
        if not missing:
            return dumps
        shortfalls[seed] = missing
    raise RuntimeError(f"{name}: no seed of {list(SEEDS)} shows the rule: {shortfalls}")


@pytest.fixture(scope="module")
def melee_dumps(megamek_dir, base_port):
    names = [n for n in os.environ.get("MEGAMEK_RL_DEBUG", "").split(",") if n]
    old = os.environ.get("MEGAMEK_RL_DEBUG")
    os.environ["MEGAMEK_RL_DEBUG"] = ",".join(names + ["melee"] if "melee" not in names else names)
    try:
        with ThreadPoolExecutor(3) as ex:
            futures = {n: ex.submit(_collect, megamek_dir, base_port + PORT_OFFSET + k, n)
                       for k, n in enumerate(CASES)}
            return {n: f.result() for n, f in futures.items()}
    finally:
        if old is None:
            os.environ.pop("MEGAMEK_RL_DEBUG", None)
        else:
            os.environ["MEGAMEK_RL_DEBUG"] = old


def _compare(name, dumps, board) -> list[str]:
    """Every difference between the sim and Java's dumps of one case."""
    errors = []
    for d in dumps:
        where = f"{name} round {d['round']}"
        a, t = _unit(d["from"]), _unit(d["to"])
        fired = {i for i, arm in enumerate(d["from"]["arms"]) if arm["fired"]}
        for side, u in (("from", a), ("to", t)):
            if _mek_elevation(board, u.x, u.y) != d[side]["unit"]["elevation"]:
                errors.append(f"{where} {side}: elevation sim {_mek_elevation(board, u.x, u.y)}, "
                              f"Java {d[side]['unit']['elevation']}")
        for key, (kind, idx) in _ATTACKS.items():
            j = d[key]
            if kind == "kick":
                legal = melee.can_kick(a, t, board)
                tn = melee.compute_kick_tn(a, t, idx, board) if legal else None
                dmg = melee.kick_damage(a, idx, board)
            else:
                legal = melee.can_punch(a, t, idx, board, arms_fired=fired,
                                        secondary_facing=d["from"]["sf"],
                                        arms_flipped=d["from"]["flipped"])
                tn = melee.compute_punch_tn(a, t, idx, board) if legal else None
                dmg = melee.punch_damage(a, idx, board)
            if dmg != d[f"dmg_{key}"]:
                errors.append(f"{where} {key}: damage sim {dmg}, Java {d[f'dmg_{key}']}")
            if legal != (j["v"] != IMPOSSIBLE):
                errors.append(f"{where} {key}: sim legal={legal}, Java {j['desc']}")
                continue
            if legal and tn != j["v"]:
                errors.append(f"{where} {key}: to-hit sim {tn}, Java {j['v']} ({j['desc']})")
            if legal and melee.physical_hit_table(kind, a, t, board) != _TABLES[j["table"]]:
                errors.append(f"{where} {key}: table sim "
                              f"{melee.physical_hit_table(kind, a, t, board)}, "
                              f"Java {_TABLES[j['table']]}")
    return errors


def _all_errors(melee_dumps, megamek_dir):
    return [e for n, dumps in melee_dumps.items()
            for e in _compare(n, dumps, _board(megamek_dir, CASES[n][1]))]


@pytest.mark.parametrize("name", list(CASES))
def test_to_hit_and_damage_as_java(melee_dumps, megamek_dir, name):
    dumps = melee_dumps[name]
    assert dumps and not _shortfall(name, dumps)
    errors = _compare(name, dumps, _board(megamek_dir, CASES[name][1]))
    assert not errors, f"{len(errors)} differences:\n" + "\n".join(errors[:20])


def test_java_states_on_its_own_terms(melee_dumps):
    """What the cases are for, read off Java's dumps alone (the rule, not the
    sim): the actuator modifiers of both legs on either kick, the wet halving
    down, the minimum."""
    other = [d for d in melee_dumps["other_leg"] if d["kick_r"]["v"] != IMPOSSIBLE]
    assert other and all("Upper leg actuator destroyed" in d["kick_r"]["desc"]
                         and d["kick_r"]["v"] == d["kick_l"]["v"] for d in other)
    both = [d for d in melee_dumps["both_legs"] if d["kick_l"]["v"] != IMPOSSIBLE]
    assert both and all(d["kick_l"]["v"] == d["kick_r"]["v"]
                        and d["dmg_kick_l"] == d["dmg_kick_r"] == 2 for d in both)
    assert all(d["dmg_kick_l"] == d["dmg_kick_r"] == 1 for d in melee_dumps["minimum"])
    wet = melee_dumps["wet_kick"]
    assert all(d["from"]["unit"]["elevation"] == -1 for d in wet)
    punch = melee_dumps["wet_punch"]
    assert all(d["from"]["unit"]["elevation"] == -2 and d["dmg_punch_l"] == 2
               and d["dmg_kick_l"] == 1 for d in punch)


# ---------------------------------------------------------------------------
# Seeded errors: the rules before the upstream merge are caught
# ---------------------------------------------------------------------------

@contextmanager
def _patched(obj, attr, value):
    old = getattr(obj, attr)
    setattr(obj, attr, value)
    try:
        yield
    finally:
        setattr(obj, attr, old)


def _kicking_leg_only_to_hit():
    """The to-hit before: the kicking leg's actuators only."""
    orig = melee.compute_kick_tn

    def tn(attacker, target, leg_idx, board=None):
        out = orig(attacker, target, leg_idx, board)
        if out is not None:
            other = 1 - leg_idx
            out -= (2 * attacker.upper_leg_destroyed[other] + 2 * attacker.lower_leg_destroyed[other]
                    + attacker.foot_destroyed[other])
        return out
    return _patched(melee, "compute_kick_tn", tn)


def _old_kick_damage():
    """The damage before: the kicking leg's halvings only, wet rounding up, no minimum."""
    import math

    def dmg(attacker, leg_idx, board=None):
        if attacker.hip_hits[leg_idx]:
            return 0
        mult = 1.0
        if attacker.upper_leg_destroyed[leg_idx]:
            mult /= 2.0
        if attacker.lower_leg_destroyed[leg_idx]:
            mult /= 2.0
        out = math.floor(math.floor(attacker.template.tonnage / 5) * mult)
        from megamek_gym.sim.unit import Location
        if melee._location_wet(attacker, Location.RL if leg_idx == 0 else Location.LL, board):
            out = math.ceil(out * 0.5)
        return out
    return _patched(melee, "kick_damage", dmg)


def _wet_rounds_up():
    """Only the wet rounding of the old rules (both attacks)."""
    from megamek_gym.sim.unit import Location
    kick, punch = melee.kick_damage, melee.punch_damage

    def up(fn, loc_of):
        def dmg(attacker, idx, board=None):
            if not melee._location_wet(attacker, loc_of(idx), board):
                return fn(attacker, idx, board)
            dry = fn(attacker, idx, None)
            return max(1, -(-dry // 2)) if dry else 0
        return dmg

    @contextmanager
    def both():
        with _patched(melee, "kick_damage", up(kick, lambda i: (Location.RL, Location.LL)[i])), \
                _patched(melee, "punch_damage", up(punch, lambda i: (Location.RA, Location.LA)[i])):
            yield
    return both()


def _no_minimum():
    orig = melee.kick_damage

    def dmg(attacker, leg_idx, board=None):
        out = orig(attacker, leg_idx, board)
        dry = melee.math.floor(attacker.template.tonnage / 5)
        for leg in (0, 1):
            dry //= 2 ** (attacker.upper_leg_destroyed[leg] + attacker.lower_leg_destroyed[leg])
        return dry if dry == 0 else out
    return _patched(melee, "kick_damage", dmg)


@pytest.mark.parametrize("seeded, expect", [
    (_kicking_leg_only_to_hit, "kick_r: to-hit sim"),
    (_old_kick_damage, "kick_r: damage sim"),
    (_wet_rounds_up, "punch_l: damage sim 3, Java 2"),
    (_no_minimum, "minimum round"),
], ids=["kicking_leg_only_to_hit", "old_kick_damage", "wet_rounds_up", "no_minimum"])
def test_seeded_error_is_caught(melee_dumps, megamek_dir, seeded, expect):
    with seeded():
        errors = _all_errors(melee_dumps, megamek_dir)
    assert any(expect in e for e in errors), errors[:10]
