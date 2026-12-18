"""Two planned weapons sharing a bin with too few rounds: Java switches the
second to another bin and fires it, as the sim does (T-961; no JVM).

Java (megamek 6463b6e96d): a weapon's to-hit at resolution reads the bin the
attack names (``ComputeToHit.java:96-104``: ``waa.getAmmoId()``, else the
weapon's linked bin) and is impossible when it is empty
(``ComputeToHitIsImpossible.java:175-178``), evaluated in ``Weapon.fire``
(Weapon.java:122-128) after the earlier attacks' handlers spent their rounds in
their constructors (WeaponHandler.java:2100-2105). Princess (and the RL unit,
through ``PrincessFireProxy``) assigns every planned ammo weapon a bin before
sending the attacks: ``FireControl.loadAmmo`` / ``chooseAmmo``
(FireControl.java:3520-3642) counts the rounds promised to earlier weapons of
the plan (``shotsTaken``, upstream #9376), sets the attack's ``ammoId`` and
relinks the weapon on the server (``sendAmmoChange`` ->
``TWGameManager.receiveEntityAmmoChange``, :27720-27783). So the second
Trebuchet SRM 6 of a plan whose shared bin holds one round names the other
bin and is possible; the sim's ``firing._load_ammo`` makes the same choice and
``Unit.consume_ammo`` draws from the first usable bin of the type, the bin
Java's choice comes to.

The states (``tests/data/ammo_switch_states.json.gz``,
``tools/validation/ammo_switch_states.py``): the 10 firing phases of the
megamek 6463b6e96d corpus with such a plan whose unit is still in the next
observation (2 more end the game in the round), all a Trebuchet with 1 round in
its LT bin and 15 in its RT bin. Entry:
docs/experiments/2026-12-17-ammo-bin-switch.md.
"""
from __future__ import annotations

import gzip
import json
import random
from functools import lru_cache

import pytest

from megamek_gym.sim import firing, heat
from tests.sim_validation import corpus as C
from tools.validation.ammo_switch_states import FIXTURE

pytestmark = pytest.mark.skipif(
    not (C.REPO.parent / "megamek").exists() and not (C.REPO / "megamek").exists(),
    reason="needs the megamek checkout's boards")

SRM6 = "SRM 6"


def _template_order(unit, plan: dict) -> list[int]:
    """Java's plan (equipment numbers) as template weapon indices, in Java's
    order: the weapons of one (name, location) in equipment-number order."""
    slots: dict[tuple, list[int]] = {}
    for i, w in enumerate(unit.template.weapons):
        slots.setdefault((w.name, int(w.location)), []).append(i)
    by_key: dict[tuple, list[int]] = {}
    for w in plan["weapons"]:
        by_key.setdefault((w["weapon_name"], w["location"]), []).append(w["weapon_index"])
    to_t = {}
    for key, javas in by_key.items():
        for j, t in zip(sorted(javas), slots[key]):
            to_t[j] = t
    return [to_t[w["weapon_index"]] for w in plan["weapons"]]


@lru_cache(maxsize=1)
def _states() -> tuple:
    with gzip.open(FIXTURE, "rt") as f:
        return tuple(json.load(f)["states"])


def _usable(unit_dict: dict) -> list[int]:
    """A Java unit's usable rounds per bin (``getUsableShotsLeft``: none in a
    destroyed or breached bin)."""
    return [0 if (a.get("destroyed") or a.get("breached")) else a["shots_remaining"]
            for a in unit_dict["ammo"]]


def _where(st: dict) -> str:
    return f"{st['g']} round {st['fr']['round']}"


def _units(st: dict):
    units = C.fire_units(st["units"], st["fr"], st["su"], st.get("elev"))
    assert units is not None, _where(st)
    return units


def test_the_states():
    """What the stored states hold: a Trebuchet planning both SRM 6 with 1
    round in its first bin and 15 in its second, both weapons linked to the
    first."""
    sts = _states()
    assert len(sts) == 10
    for st in sts:
        ent = st["fr"]["rl_entity"]
        assert st["fr"]["fire_plan"]["weapons"], _where(st)
        me, _en = _units(st)
        assert me.template.name == "Trebuchet TBT-5S", _where(st)
        assert ent["ammo_shots"] == [1, 15], _where(st)
        order = _template_order(me, st["fr"]["fire_plan"])
        assert sum(me.template.weapons[wi].name == SRM6 for wi in order) == 2, _where(st)


class TestJava:
    def test_both_srm6_fire(self):
        """Java's unit after the round: one round gone from each bin (the
        second SRM 6 fired from the other bin), and its heat that of the whole
        plan where the heat tells the two apart (4 of the 10: the plan's heat
        less the second SRM 6's 4 would leave a different heat)."""
        told_apart = 0
        for st in _states():
            ent, after = st["fr"]["rl_entity"], st["after"]
            assert _usable(after) == [0, 14], _where(st)
            plan_heat = st["fr"]["fire_plan"]["heat"]
            base = ent["heat"] + ent["heat_buildup"] - ent["heat_capacity"]
            both, blocked = max(0, base + plan_heat), max(0, base + plan_heat - 4)
            assert after["heat"] == both, _where(st)
            told_apart += both != blocked
        assert told_apart == 4


class TestSim:
    def test_plan_matches_java(self):
        """The sim's fire control plans what Java's did (target, twist, flip,
        weapon set and order): both SRM 6, the second on the other bin
        (``firing._load_ammo``)."""
        errors = []
        for st in _states():
            b = C.board_for(st["board"])
            res = C.compare_plan(st["units"], st["fr"], b, C.los_for(st["board"]), st["su"],
                                 elev=st.get("elev"))
            if res.get("skip") or res["plan"] or res["order"] or res["inputs"]:
                errors.append(f"{_where(st)}: {res}")
        assert not errors, "\n".join(errors)

    def test_declaration_fires_both_from_each_bin(self):
        """The sim's declaration of Java's plan, then its heat phase: both SRM 6
        fire, one round from each bin, and the heat and every bin's rounds are
        Java's after the round."""
        errors, prone = [], 0
        for st in _states():
            me, en = _units(st)
            plan = st["fr"]["fire_plan"]
            order = _template_order(me, plan)
            # a prone unit's arm weapon after one in the other arm is
            # impossible and still spends its round (T-934): one state, the
            # LA SRM 6 spends the LT bin's last round, the RT SRM 6 fires from
            # the RT bin
            blocked = firing.prone_arm_blocked(me, order)
            prone += me.prone
            expect = [wi for wi, blk in zip(order, blocked) if not blk]
            assert any(me.template.weapons[wi].name == SRM6 for wi in expect[1:]), _where(st)
            b = C.board_for(st["board"])
            v = firing.declare_fire(me, en, b, C.los_for(st["board"]), random.Random(0),
                                    weapon_indices=order, twist=plan["twist"],
                                    flip_arms=bool(plan["flip_arms"]))
            fired = [s.weapon_index for s in v.shots]
            if fired != expect:
                errors.append(f"{_where(st)}: fired {fired}, expected {expect}")
            expect_heat = sum(me.template.weapons[wi].heat for wi in expect)
            if v.heat != expect_heat or (not me.prone and v.heat != plan["heat"]):
                errors.append(f"{_where(st)}: weapon heat {v.heat}, Java's plan {plan['heat']}")
            heat.apply_heat(me, v.heat)
            heat.dissipate_heat(me)
            after = st["after"]
            if me.heat != after["heat"]:
                errors.append(f"{_where(st)}: heat sim {me.heat} Java {after['heat']}")
            if list(me.ammo_remaining) != _usable(after):
                errors.append(f"{_where(st)}: bins sim {me.ammo_remaining} Java {_usable(after)}")
        assert not errors, "\n".join(errors)
        assert prone == 1
