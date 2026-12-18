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
declaration of Java's own plan. ``TestJavaDiceStream`` reads seeded Java duels
of two prone meks (``tests/data/prone_arm_games.json.gz``,
``tools/validation/prone_arm_games.py``): Java's stream, reproduced, places
each phase's to-hit rolls only if every declared attack drew its 2d6, and the
sim's declaration on that stream rolls Java's numbers.
Entry: docs/experiments/2026-12-17-prone-arm-fire.md.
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


# ---------------------------------------------------------------------------
# Java's dice stream (seeded duels, tools/validation/prone_arm_games.py)
# ---------------------------------------------------------------------------

def _stream_phases():
    """Per firing phase of the stored seeded duels: (where, the declared
    attacks of both units in Java's list order as (attacker id, equipment
    number, to-hit number, possible under Java's rule, fired under the sim's
    former rule), Java's to-hit roll per hit, the stretch of the stream the
    phase lies in, the stream's d6 values). The stretch: between the round's
    initiative records on every placement of the game's initiative chain
    (``physical_stream.initiative_chains``; their union), the whole stream for
    a phase no chain bounds (the first round's, the game's last)."""
    import gzip
    import json
    from tests.sim_validation.physical_stream import initiative_chains, java_next_int, java_stream
    from tools.validation.prone_arm_games import FIXTURE
    data = json.loads(gzip.decompress(FIXTURE.read_bytes()))
    out = []
    for tag, game in sorted(data["games"].items()):
        obs = game["obs"]
        stream = java_stream(game["seed"])
        d6 = [java_next_int(u, 6) + 1 for u in stream]
        chains = initiative_chains(obs, stream)
        for k, o in enumerate(obs):
            log = o.get("roll_log") or {}
            last = bool(o.get("terminated") or o.get("truncated"))
            if not log.get("initiative") and not last:
                continue
            # the roll log of the first observation of round r + 1 (or the
            # game's last) holds round r's weapon fire
            r = o["round"] - 1 if log.get("initiative") else o["round"]
            reps = {}
            for o2 in obs:
                for key in ("firing_report", "opponent_firing_report"):
                    fr = o2.get(key)
                    if fr and fr.get("round") == r and fr.get("fire_plan") is not None:
                        reps[fr["rl_entity"]["entity_id"]] = fr
            # firing turns in movement order: round r's first mover declares first
            order = list(dict.fromkeys(o2["active_entity_id"] for o2 in obs
                                       if o2.get("round") == r and o2.get("phase") == "MOVEMENT"))
            assert len(reps) == 2 and len(order) == 2, (tag, r)
            declared = []
            for eid in order:
                fr = reps[eid]
                assert fr["rl_entity"]["prone"], (tag, r, eid)
                tel = {w["weapon_index"]: w for w in fr["rl_weapons"]}
                seen, claim = set(), None
                for w in fr["fire_plan"]["weapons"]:
                    loc = w["location"]
                    arm = loc in (4, 5)
                    possible = not (arm and (seen - {loc}))
                    if arm:
                        seen.add(loc)
                        claim = loc if claim is None else claim
                    declared.append((eid, w["weapon_index"], tel[w["weapon_index"]]["to_hit_value"],
                                     possible, not arm or loc == claim))
            rolls = {(h["attacker_id"], h["weapon_index"]): h["to_hit_roll"]
                     for h in log.get("weapon_attacks") or []}
            spans = [c[k] for c in chains if k in c]
            stretch = (min(a for a, _ in spans), max(b for _, b in spans)) if spans else (0, len(d6))
            pre = [C.slim_unit(u) for u in next(o2 for o2 in reversed(obs)
                                                if o2.get("round") == r and o2.get("units"))["units"]]
            sims = [(C.fire_units(pre, reps[eid], [0, 0]), reps[eid]) for eid in order]
            out.append((f"{tag} round {r}", declared, rolls, stretch, d6, sims))
    return out


def _placements(declared, rolls, stretch, d6, model: str) -> list[int]:
    """Stream positions where the phase's to-hit block fits: ``java`` every
    declared attack draws 2d6 in list order, ``no_dice`` only the possible ones
    (Java's rule), ``former`` only the ones the sim's former rule fired. A hit
    must roll its recorded number there, a possible shot without a hit record
    must roll below its to-hit number, a shot the model leaves out draws nothing."""
    shots = [s for s in declared if model == "java" or (s[3] if model == "no_dice" else s[4])]
    if any(key not in {(s[0], s[1]) for s in shots} for key in rolls):
        return []
    start, end = stretch
    out = []
    for p in range(start, end - 2 * len(shots) + 1):
        ok = True
        for i, (eid, wi, tn, possible, _old) in enumerate(shots):
            roll = d6[p + 2 * i] + d6[p + 2 * i + 1]
            want = rolls.get((eid, wi))
            if want is not None:
                ok = roll == want
            elif possible:
                ok = roll < tn
            if not ok:
                break
        if ok:
            out.append(p)
    return out


class TestJavaDiceStream:
    def test_every_declared_attack_draws_its_dice(self):
        """Java's seeded duels (megamek ``SeededRandom``, the stream reproduced):
        each firing phase's to-hit block is placed on the stream in its stretch
        when every declared attack -- the impossible ones included -- draws its
        2d6 in list order; with no dice for the impossible attacks (the sim
        before T-934 on Java's fired set), or the sim's former fired set, 10 of
        the 20 phases have no place at all (one of them over the whole stream).
        Nothing of the sim is run here: this pins Java's behaviour, which
        ``TestRule.test_dice_stream_keeps_its_place`` asks of the sim."""
        placed, refuted = Counter(), Counter()
        n = n_impossible = 0
        for where, declared, rolls, stretch, d6, _sims in _stream_phases():
            n += 1
            n_impossible += sum(1 for s in declared if not s[3])
            for model in ("java", "no_dice", "former"):
                k = len(_placements(declared, rolls, stretch, d6, model))
                placed[model] += k > 0
                refuted[model] += k == 0
        assert (n, n_impossible) == (20, 89), (n, n_impossible)
        assert placed["java"] == n, dict(placed)
        assert (refuted["no_dice"], refuted["former"]) == (10, 10), dict(refuted)

    def test_sim_rolls_java_dice(self):
        """The sim's ``declare_fire`` of both units' plans, in Java's order, on
        Java's stream from the phase's one placement: it draws every declared
        attack's 2d6 and fires the shots Java fires -- each Java hit is a sim
        shot with Java's roll, each other sim shot rolls below its number,
        no sim shot is one of Java's impossible attacks."""
        from tests.sim_validation.physical_stream import StreamDice
        from tests.sim_validation.physical_stream import java_stream
        checked = 0
        for where, declared, rolls, stretch, d6, sims in _stream_phases():
            at = _placements(declared, rolls, stretch, d6, "java")
            if len(at) != 1:
                continue
            seed = int(where.split("_s")[1].split()[0])
            dice = StreamDice(java_stream(seed), at[0])
            fired = {}
            for (units, fr) in sims:
                me, en = units
                order = _template_order(me, fr["fire_plan"])
                to_j = dict(zip(order, (w["weapon_index"] for w in fr["fire_plan"]["weapons"])))
                v = _declare(me, en, C.board_for(fr.get("board") or _GRASS), order, fr["fire_plan"], dice)
                for shot in v.shots:
                    fired[(me.entity_id, to_j[shot.weapon_index])] = (shot.roll, shot.tn)
            assert dice.i - at[0] == 2 * len(declared), where
            possible = {(e, w) for e, w, _tn, ok, _old in declared if ok}
            assert set(fired) == possible, where
            for key, roll in rolls.items():
                assert fired[key][0] == roll, (where, key)
            for key, (roll, tn) in fired.items():
                if key not in rolls:
                    assert roll < tn, (where, key)
            checked += 1
        assert checked == 11, checked


_GRASS = "Grasslands BattleMats/32x17 Grasslands C BattleMat"


def _java_to_template(unit: Unit, telemetry: list[dict]) -> dict[int, int]:
    """Java's equipment numbers of a weapon telemetry list -> template weapon
    indices (the weapons of one (name, location) in equipment-number order)."""
    slots: dict[tuple, list[int]] = {}
    for i, w in enumerate(unit.template.weapons):
        slots.setdefault((w.name, int(w.location)), []).append(i)
    by_key: dict[tuple, list[int]] = {}
    for w in telemetry:
        by_key.setdefault((w["weapon_name"], w["location"]), []).append(w["weapon_index"])
    return {j: t for key, javas in by_key.items() for j, t in zip(sorted(javas), slots[key])}


class TestJavaFiringReport:
    def test_report_marks_as_java(self):
        """Java's own reports in the seeded duels: each unit's RL client builds
        its report at its firing turn (RLBotClient.calculateFiringTurn), so the
        second declarer's ``opp_weapons`` read the first declarer's attacks
        (its arm weapons after one in the other arm: "Prone and firing from
        other arm already."), the first declarer's read none. The sim's report
        of the same state, with the same side first (``rl_moves_first``) and
        its own plan for the opponent (Java's, checked), gives every weapon of
        that plan Java's ``impossible`` flag. Weapons outside the plan are not
        compared: the sim's heat filter reports them unable to fire
        (``_apply_heat_filter``), where Java walks the whole list and reads an
        undeclared arm weapon after a declared one in the other arm impossible
        (``isFiringFromArmAlready`` never meets its own attack); the duels
        hold no such weapon (their undeclared weapons that can fire are
        impossible with an arm gone), so they cannot pin that case."""
        from megamek_gym.sim.game import Game
        errors, n = [], Counter()
        for where, _declared, _rolls, _stretch, _d6, sims in _stream_phases():
            board = C.board_for(_GRASS)
            for k, ((me, en), fr) in enumerate(sims):
                other = sims[1 - k][1]
                g = Game(rl_unit_name=me.template.name, opponent_unit_names=[en.template.name],
                         rl_start=(me.x, me.y), opp_starts=[(en.x, en.y)], board=board)
                g.rl_unit, g.opp_units = me, [en]
                g.rl_moves_first = k == 0
                g._fire_plans, g._spotters = {}, set()
                java_plan = _template_order(en, other["fire_plan"])
                assert list(g._fire_plan(en, me).weapons) == java_plan, where
                sim = {w["weapon_index"]: w for w in g._build_firing_report()["opp_weapons"][0]}
                java = fr["opp_weapons"][0] if isinstance(fr["opp_weapons"][0], list) else fr["opp_weapons"]
                to_t = _java_to_template(en, java)
                for w in java:
                    t = to_t[w["weapon_index"]]
                    if not w.get("can_fire"):
                        continue
                    if t not in java_plan:
                        n["outside the plan", bool(w.get("impossible"))] += 1
                        continue
                    side = "second" if k else "first"
                    other_arm = (w.get("to_hit_desc") or "").startswith("Prone and firing from other arm")
                    n[side, "other arm" if other_arm else
                      ("impossible" if w.get("impossible") else "possible")] += 1
                    s = sim[t]
                    if not s.get("can_fire") or bool(s.get("impossible")) != bool(w.get("impossible")):
                        errors.append(f"{where} ({side} declarer's report): {w['weapon_name']} "
                                      f"loc {w['location']}: Java impossible {w.get('impossible')}, "
                                      f"sim {s}")
        assert not errors, "\n".join(errors)
        # 20 phases: the second declarer's report reads 52 of the first's plan
        # weapons blocked by the other arm and 42 possible, the first declarer's
        # 82 possible; outside the plans 12 weapons impossible with an arm gone
        # and the Trebuchet's torso SRM 6 left out of one plan (no arm weapon)
        assert dict(n) == {
            ("second", "other arm"): 52, ("second", "possible"): 42, ("first", "possible"): 82,
            ("outside the plan", True): 12, ("outside the plan", False): 1,
        }, sorted(n.items())
