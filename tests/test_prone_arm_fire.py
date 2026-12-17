"""A prone mek's arm weapons (T-934): Java's rule at resolution, and what an
impossible shot still costs (no JVM).

Java (Total Warfare, ``TAC_OPS_PRONE_FIRE`` off): a prone biped needs both arms
(``Compute.getProneMods``, Compute.java:2563-2604: either arm bad -> every
weapon impossible), its leg weapons cannot fire, and an arm weapon is
impossible when any attack of the same unit *listed before it* in the game's
action list is in the other arm (``isFiringFromArmAlready``, Compute.java:
2611-2631: it walks ``game.getActions()`` up to this weapon's own attack,
whether those earlier attacks can fire or not). The list is what was declared,
in order; the check runs when the server resolves the phase
(``TWGameManager.resolveOnlyWeaponAttacks`` -> ``Weapon.fire`` ->
``WeaponAttackAction.toHit``), not at declaration (``processAttack`` adds the
actions unchecked) and not in Princess's plan (her client's list holds no
attack of her own while she plans: ``Game.clearActions`` at the firing phase).
``Weapon.fire`` builds the handler before it tests for IMPOSSIBLE
(Weapon.java:122-128): the constructor rolls the 2d6 to-hit roll
(``rollGunnerySkill``, WeaponHandler.java:2094-2098), spends the ammunition and
marks the weapon used this round (``useAmmo`` -> ``setDone``, :2100-2105 /
:2186-2188); the handler is then dropped, so no heat (``addHeat``, :2251) and
no resolution.

``TestJavaRecords`` reads the prone units of the stored real-Princess games of
``tests/data/building_fire_states.json.gz`` (``attack`` traces: the RL unit
prone inside a building, its fire through Princess's fire control): Java's
heat and ammunition after the round, and its hit records, against the sim's
declaration of Java's own plan. Entry: docs/experiments/2026-12-17-prone-arm-fire.md.
"""
from __future__ import annotations

import random
from collections import Counter
from functools import lru_cache

import pytest

from megamek_gym.sim import firing, heat
from megamek_gym.sim.board import BASEMENT_NAMES
from megamek_gym.sim.unit import Location, UNIT_TEMPLATES, Unit
from tests.sim_validation import corpus as C

DOWNTOWN = "Map Set 6/16x17 City (Downtown)"
TBT, LCT, HBK, JR7D, UM = ("Trebuchet TBT-5S", "Locust LCT-1V", "Hunchback HBK-4G",
                           "Jenner JR7-D", "UrbanMech UM-R60")


# ---------------------------------------------------------------------------
# Java's records
# ---------------------------------------------------------------------------

def _template_order(unit: Unit, plan: dict) -> list[int]:
    """Java's plan (equipment numbers) as template weapon indices, in Java's
    order: the weapons of one (name, location) in equipment-number order."""
    tmpl = unit.template.weapons
    slots: dict[tuple, list[int]] = {}
    for i, w in enumerate(tmpl):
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
def _phases() -> tuple:
    """Every firing phase of a prone unit with a plan in the stored ``attack``
    games: (where, attacker, target, plan in template indices, Java's unit
    after the round, Java's hit records of the attacker (template indices),
    board, Java's plan)."""
    from tests.sim_validation.building_fire import BUILDING_ATTACK_CASES
    from tools.validation.building_fire_states import FIXTURE, load_fixture
    data = load_fixture(FIXTURE)
    out = []
    for name, game in sorted(data["attack"].items()):
        _rl, rs, _opp, _os, _cf, bas, _rounds = BUILDING_ATTACK_CASES[name]
        steps = game["trace"]["steps"]
        for k in range(1, len(steps)):
            o, prev = steps[k]["obs"], steps[k - 1]["obs"]
            fr = o.get("firing_report") or {}
            plan = fr.get("fire_plan") or {}
            ent = fr.get("rl_entity") or {}
            if not ent.get("prone") or not plan.get("weapons"):
                continue
            if o.get("terminated") or o.get("truncated") or prev.get("round") != fr.get("round"):
                continue
            rubble = {(r["x"], r["y"]) for r in (o.get("board") or {}).get("rubble") or []}
            b0 = C.board_for(DOWNTOWN)
            b = b0.snapshot()
            b._terrain_generation = b0._terrain_generation
            b._bldg_basement[rs[0]][rs[1]] = BASEMENT_NAMES.index(bas)
            if (rs[0], rs[1]) in rubble:
                continue                    # the hex collapsed in the round
            pre = [C.slim_unit(u) for u in prev["units"]]
            units = C.fire_units(pre, fr, [0, 0])
            assert units is not None, (name, fr["round"])
            me, en = units
            after = next(u for u in o["units"] if u["owner"] == ent["owner"])
            order = _template_order(me, plan)
            hits_j = [r for r in (o.get("roll_log") or {}).get("weapon_attacks") or []
                      if r["attacker_id"] == plan["entity_id"]]
            to_t = dict(zip((w["weapon_index"] for w in plan["weapons"]), order))
            hits = [to_t.get(r["weapon_index"]) for r in hits_j]
            out.append((f"{name} round {fr['round']}", me, en, order, after, hits, b, plan))
    return tuple(out)


def _declare(me, en, b, order, plan, rng=None):
    los = C.LazyLosTable(b)
    return firing.declare_fire(me, en, b, los, rng or random.Random(0),
                               weapon_indices=list(order), twist=plan["twist"],
                               flip_arms=bool(plan["flip_arms"]))


def _arm_pattern(unit: Unit, order: list[int]) -> str:
    arms = [unit.template.weapons[wi].location for wi in order
            if unit.template.weapons[wi].location in (Location.RA, Location.LA)]
    if len(set(arms)) < 2:
        return "one arm"
    first = arms[0]
    back = any(a == first for a in arms[arms.index(next(x for x in arms if x != first)):])
    return "interleaved" if back else "both arms"


class TestJavaRecords:
    def test_heat_ammunition_and_hits(self):
        """Per phase: the sim's declaration of Java's plan, then the sim's heat
        phase, against Java's unit after the round -- heat and every bin's
        rounds exact -- and every Java hit record is a shot the sim fires."""
        errors, n = [], Counter()
        for where, me, en, order, after, hits, b, plan in _phases():
            pat = _arm_pattern(me, order)
            n[(me.template.name, pat)] += 1
            # nothing the round's damage changes in the heat phase: no engine
            # hit, no sink lost
            ja = C.rebuild_unit(C.slim_unit(after))
            if ja.engine_hits or ja.heat_capacity != me.heat_capacity:
                n["skipped: engine or sinks hit"] += 1
                continue
            v = _declare(me, en, b, order, plan)
            fired = [s.weapon_index for s in v.shots]
            for wi in hits:
                if wi not in fired:
                    errors.append(f"{where}: Java hit with weapon {wi}, the sim fired {fired}")
            heat.apply_heat(me, v.heat)
            heat.dissipate_heat(me)
            if me.heat != after["heat"]:
                errors.append(f"{where} ({pat}): heat sim {me.heat} Java {after['heat']} "
                              f"(fired {fired})")
            live = [i for i, a in enumerate(after.get("ammo") or []) if not a.get("destroyed")]
            if [me.ammo_remaining[i] for i in live] != [ja.ammo_remaining[i] for i in live]:
                errors.append(f"{where} ({pat}): ammunition sim {me.ammo_remaining} "
                              f"Java {ja.ammo_remaining}")
        assert not errors, "\n".join(errors)
        # what the stored games hold: the Trebuchet's plan declares its left
        # arm's medium laser, its right arm's two, then the left arm's SRM 6
        # (FiringPlan.sortPlan); the Locust's both machine guns (the right
        # one's round is spent though it cannot fire: 2 rounds a phase, the
        # sim spent 1 before T-934); the Hunchback's both medium lasers. The
        # Trebuchet's heat cannot tell the rules apart here (18 sinks)
        assert dict(n) == {
            (TBT, "interleaved"): 10, (LCT, "both arms"): 2, (LCT, "one arm"): 1,
            (HBK, "both arms"): 2, (HBK, "one arm"): 1,
        }, dict(n)

    def test_java_never_hits_with_a_blocked_weapon(self):
        """Java's hit records of the same phases: no hit from a weapon Java's
        rule blocks, though the sim's former rule (the first arm that fires
        keeps all its weapons) fired the Trebuchet's left SRM 6 at 6+ in each
        of its 10 interleaved phases. Had Java fired it, ten misses in a row
        have probability (10/36)^10 ~ 3.6e-6: the records decide between the
        two rules, not the source reading alone."""
        blocked, old_rule_fired, p_all_miss = 0, 0, 1.0
        for where, me, en, order, after, hits, b, plan in _phases():
            v = _declare(me, en, b, order, plan)
            fired = {s.weapon_index for s in v.shots}
            for wi in order:
                if wi in fired:
                    continue
                blocked += 1
                assert wi not in hits, (where, wi)
            # the former rule: the first arm weapon's arm claims, every weapon
            # of it fires
            arms = [wi for wi in order if me.template.weapons[wi].location in (RA, LA)]
            claim = me.template.weapons[arms[0]].location if arms else None
            for wi in order:
                if wi not in fired and me.template.weapons[wi].location == claim:
                    old_rule_fired += 1
                    tn = firing.compute_to_hit(me, en, me.template.weapons[wi], b,
                                               C.LazyLosTable(b), twisted_facing=me.facing)
                    p_all_miss *= 1 - firing.to_hit_probability(tn)
        assert (blocked, old_rule_fired) == (34, 10), (blocked, old_rule_fired)
        assert p_all_miss < 1e-4, p_all_miss


# ---------------------------------------------------------------------------
# The rule (no Java records)
# ---------------------------------------------------------------------------

class _CountingRng(random.Random):
    """``random.Random`` that counts the dice it rolls."""

    def __init__(self, seed: int = 0) -> None:
        super().__init__(seed)
        self.dice = 0

    def randint(self, a, b):
        self.dice += 1
        return super().randint(a, b)


def _pair(name: str, prone: bool = True) -> tuple[Unit, Unit, object, object]:
    from megamek_gym.sim.board import Board
    from megamek_gym.sim.los import LosTable
    board = Board.from_embedded("Woodland")
    los = LosTable(board)
    a = Unit(template=UNIT_TEMPLATES[name], entity_id=1, owner=0)
    t = Unit(template=UNIT_TEMPLATES[HBK], entity_id=2, owner=1)
    # open ground two hexes apart, the target straight ahead (Woodland (1, 1)
    # and (1, 3) are clear; facing 3 = south)
    a.x, a.y, a.facing = 1, 1, 3
    t.x, t.y, t.facing = 1, 3, 0
    a.prone = prone
    return a, t, board, los


def _idx(unit: Unit, *keys: tuple[str, Location]) -> list[int]:
    """Template indices for (name, location) keys, the n-th occurrence of a
    repeated key taking the n-th weapon."""
    used: Counter = Counter()
    out = []
    for name, loc in keys:
        cands = [i for i, w in enumerate(unit.template.weapons) if (w.name, w.location) == (name, loc)]
        out.append(cands[used[(name, loc)]])
        used[(name, loc)] += 1
    return out


ML, SRM6, MG = "Medium Laser", "SRM 6", "Machine Gun"
RA, LA, RT, CT = Location.RA, Location.LA, Location.RT, Location.CT


class TestRule:
    def test_interleaved_trebuchet(self):
        """LA ML, RA ML, RA ML, LA SRM 6, RT SRM 6 (Princess's order): the left
        laser and the torso SRM fire; the right lasers and the left SRM are
        impossible (an earlier declared attack in the other arm) -- each still
        rolls its 2d6 and the SRM spends its round, none adds heat."""
        a, t, board, los = _pair(TBT)
        order = _idx(a, (ML, LA), (ML, RA), (ML, RA), (SRM6, LA), (SRM6, RT))
        assert firing.compute_to_hit(a, t, a.template.weapons[order[0]], board, los) is not None
        rng = _CountingRng()
        before = sum(a.ammo_remaining)
        v = firing.declare_fire(a, t, board, los, rng, weapon_indices=order)
        assert [s.weapon_index for s in v.shots] == [order[0], order[4]]
        assert v.heat == 3 + 4
        assert rng.dice == 2 * len(order)
        assert before - sum(a.ammo_remaining) == 2
        # every declared weapon is used this round (setDone), both arms
        assert v.arms_fired == {0, 1}

    def test_one_arm_then_the_other(self):
        """Jenner LA ML, LA ML, RA ML, RA ML: the left arm fires, the right
        arm's two are impossible (dice, no heat)."""
        a, t, board, los = _pair(JR7D)
        order = _idx(a, (ML, LA), (ML, LA), (ML, RA), (ML, RA))
        rng = _CountingRng()
        v = firing.declare_fire(a, t, board, los, rng, weapon_indices=order)
        assert [s.weapon_index for s in v.shots] == order[:2]
        assert v.heat == 6
        assert rng.dice == 8

    def test_impossible_machine_gun_spends_its_round(self):
        """Locust CT ML, LA MG, RA MG: the right machine gun cannot fire and
        spends its round (the stored ``jenner_short_bldg`` game: 2 rounds a
        phase)."""
        a, t, board, los = _pair(LCT)
        order = _idx(a, (ML, CT), (MG, LA), (MG, RA))
        before = sum(a.ammo_remaining)
        v = firing.declare_fire(a, t, board, los, _CountingRng(), weapon_indices=order)
        assert [s.weapon_index for s in v.shots] == order[:2]
        assert before - sum(a.ammo_remaining) == 2

    def test_dice_stream_keeps_its_place(self):
        """The shots after an impossible one roll the dice they would have
        rolled had it fired: its 2d6 is drawn in its place."""
        a, t, board, los = _pair(TBT)
        order = _idx(a, (ML, LA), (ML, RA), (ML, RA), (SRM6, LA), (SRM6, RT))
        v = firing.declare_fire(a, t, board, los, random.Random(7), weapon_indices=order)
        a2, t2, _, _ = _pair(TBT, prone=False)
        v2 = firing.declare_fire(a2, t2, board, los, random.Random(7), weapon_indices=order)
        rolls = {s.weapon_index: s.roll for s in v2.shots}
        assert [(s.weapon_index, s.roll) for s in v.shots] == [
            (order[0], rolls[order[0]]), (order[4], rolls[order[4]])]

    def test_standing_unit_unaffected(self):
        a, t, board, los = _pair(TBT, prone=False)
        order = _idx(a, (ML, LA), (ML, RA), (ML, RA), (SRM6, LA), (SRM6, RT))
        rng = _CountingRng()
        v = firing.declare_fire(a, t, board, los, rng, weapon_indices=order)
        assert [s.weapon_index for s in v.shots] == order
        assert rng.dice == 10

    def test_arm_destroyed_blocks_all_and_still_rolls(self):
        """A prone mek with an arm gone fires nothing (AeProneArmDestroyed); a
        declared shot that is impossible at resolution rolls its dice all the
        same."""
        a, t, board, los = _pair(TBT)
        order = _idx(a, (ML, LA), (SRM6, RT))
        a.loc_destroyed[RA] = True
        rng = _CountingRng()
        v = firing.declare_fire(a, t, board, los, rng, weapon_indices=order)
        assert v.shots == [] and v.heat == 0
        assert rng.dice == 4

    def test_default_declaration(self):
        """Without a plan the unit declares every weapon that can fire alone
        (template order: RA ML, RA ML, LA ML, LA SRM 6, RT SRM 6): the right
        arm fires, the left arm's two are impossible."""
        a, t, board, los = _pair(TBT)
        rng = _CountingRng()
        v = firing.declare_fire(a, t, board, los, rng)
        w = a.template.weapons
        assert [w[s.weapon_index].location for s in v.shots] == [RA, RA, RT]
        assert rng.dice == 10


class TestFiringReport:
    """The sim's firing report (``ExpectedDamageReward``) where Java's is made:
    the RL client builds it at its own firing turn, before it declares
    (RLBotClient.calculateFiringTurn), so its own weapons never meet the rule;
    an opponent that declared first has her attacks in the client's list
    (TWGameManager broadcasts them), and her blocked weapons read impossible."""

    def _game(self, rl_first: bool):
        from megamek_gym.sim.game import Game
        g = Game(rl_unit_name=HBK, opponent_unit_names=[TBT], rl_start=(1, 3),
                 opp_starts=[(1, 1)])
        opp = g.opp_units[0]
        for u, (x, y, f) in ((g.rl_unit, (1, 3, 0)), (opp, (1, 1, 3))):
            u.x, u.y, u.facing = x, y, f
        opp.prone = True
        g.rl_moves_first = rl_first
        g._fire_plans, g._spotters = {}, set()
        return g, opp

    def test_opponent_declared_first(self):
        g, opp = self._game(rl_first=False)
        plan = g._fire_plan(opp, g.rl_unit)
        rep = g._build_firing_report()
        tele = {w["weapon_index"]: w for w in rep["opp_weapons"][0]}
        arms = []
        for wi in plan.weapons:
            loc = opp.template.weapons[wi].location
            blocked = (loc in (RA, LA)) and any(x != loc for x in arms)
            if loc in (RA, LA):
                arms.append(loc)
            assert tele[wi]["can_fire"]
            assert tele[wi]["impossible"] == blocked, (wi, tele[wi])
        assert any(tele[wi]["impossible"] for wi in plan.weapons)

    def test_rl_declared_first(self):
        g, opp = self._game(rl_first=True)
        plan = g._fire_plan(opp, g.rl_unit)
        rep = g._build_firing_report()
        tele = {w["weapon_index"]: w for w in rep["opp_weapons"][0]}
        assert plan.weapons and not any(tele[wi]["impossible"] for wi in plan.weapons)


@pytest.mark.parametrize("name", [TBT, JR7D])
def test_plan_ignores_the_rule(name):
    """Princess's plan values every arm weapon of a prone unit (her list holds
    none of her own attacks while she plans, ``Game.clearActions`` at the
    firing phase): both arms stay in the plan, as in Java's stored plans."""
    a, t, board, los = _pair(name)
    plan = firing.best_firing_plan(a, t, board, los)
    locs = {a.template.weapons[wi].location for wi in plan.weapons}
    assert locs.issuperset({RA, LA}), plan
