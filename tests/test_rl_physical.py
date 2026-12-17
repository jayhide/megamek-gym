"""The RL unit's physical attack in the sim (game_combat ``rl_physical_phase`` /
``resolve_physical_phase`` / ``rl_physical_policy``, ``MegaMekConfig.rl_physical``).

What is pinned:
- the RL unit's options are what Princess's unit gets in the mirrored state (same set,
  legality, to-hit numbers, scores; the rule choice = her ``select_best_physical``);
- the facts per option are the numbers its declaration fixes;
- ``rl_physical: princess`` plays the game the patched ``tools/analysis/melee_variants.py``
  ``rlphys`` arm played before the API (the patch kept here verbatim as the reference),
  move for move on seeded games;
- every attack is declared before any resolves, the side that lost initiative first;
- clones: the mode is carried, the caller's hook is not, a clone made inside the phase
  plays it without touching the live game;
- with the switch off the RL unit's turn is never looked at (the game-hash gate pins
  the games themselves: tools/validation/game_hash.py).
"""
from __future__ import annotations

import math
import random

import pytest

from megamek_gym.config import MegaMekConfig
from megamek_gym.sim import game_combat as gc
from megamek_gym.sim import melee as melee_mod
from megamek_gym.sim.elevation import place
from megamek_gym.sim.game import Game
from megamek_gym.sim.melee import (
    declare_physical_attack, physical_options,
    resolve_declared_attack, select_best_physical,
)

JENNER = "Jenner JR7-D"
UNITS = ("Jenner JR7-D", "Locust LCT-1V", "UrbanMech UM-R60", "Hunchback HBK-4G",
         "Trebuchet TBT-5S")


def _strip(opt: dict) -> dict:
    """An API option reduced to ``physical_options``'s keys."""
    return {k: opt[k] for k in ("attack_type", "arm_or_leg_idx", "tn", "expected_damage",
                                "plain_expected_damage")}


def _adjacent_pair(g: Game, rng: random.Random):
    """Place the RL unit and the opponent on two random adjacent hexes, random facings."""
    w, h = g.board.width, g.board.height
    while True:
        x, y = rng.randrange(1, w - 1), rng.randrange(1, h - 1)
        nbrs = [(nx, ny) for nx in range(x - 1, x + 2) for ny in range(y - 1, y + 2)
                if (nx, ny) != (x, y) and 0 <= nx < w and 0 <= ny < h
                and g.board.hex_distance(x, y, nx, ny) == 1]
        if nbrs:
            break
    ox, oy = rng.choice(nbrs)
    return (x, y, rng.randrange(6)), (ox, oy, rng.randrange(6))


def _setup(rl_name, opp_name, rl_pos, opp_pos, seed=0, mode="none",
           rl_move=("none", 0), opp_move=("none", 0)):
    """A game with the two units placed (x, y, facing) and given this turn's movement
    (type, hexes moved); whatever the opening round did is cleared."""
    g = Game(rl_unit_name=rl_name, opponent_unit_names=opp_name, rl_physical=mode)
    g.reset(seed=seed)
    rl, opp = g.rl_unit, g.opp_units[0]
    for u, pos, mv in ((rl, rl_pos, rl_move), (opp, opp_pos, opp_move)):
        u.clear_turn_state()
        place(u, g.board, pos[0], pos[1])
        u.facing = pos[2]
        u.movement_type, u.moved_hexes = mv
    g._fire_plans = {}
    return g


# -- options = Princess's in the mirrored state -------------------------------------

def test_options_are_princess_options_in_the_mirrored_state():
    """For random adjacent placements and unit pairs: the RL unit's options in game A
    are Princess's unit's options in game B, the same state with the roles swapped
    (her unit where the RL unit stands, and the reverse), and the rule choice is her
    ``select_best_physical`` there. No fire (arms free, torso at the facing)."""
    rng = random.Random(7)
    seen = kicks = punches = 0
    for _ in range(300):
        a_name, b_name = rng.choice(UNITS), rng.choice(UNITS)
        p, q = _adjacent_pair(Game(rl_unit_name=a_name, opponent_unit_names=b_name), rng)
        ma, mb = [(rng.choice(("none", "walk", "run")), rng.randrange(8)) for _ in "ab"]
        ga = _setup(a_name, b_name, p, q, rl_move=ma, opp_move=mb)
        gb = _setup(b_name, a_name, q, p, rl_move=mb, opp_move=ma)
        phase = ga.rl_physical_phase({}, [{}])
        assert phase is not None
        her = physical_options(gb.opp_units[0], gb.rl_unit, gb.board, set(),
                               gb.opp_units[0].facing, False)
        assert [_strip(o) for o in phase.options] == her
        rule = select_best_physical(gb.opp_units[0], gb.rl_unit, None, arms_fired=set(),
                                    board=gb.board, secondary_facing=gb.opp_units[0].facing)
        assert (None if phase.rule_choice is None else _strip(phase.rule_choice)) == rule
        assert all(o["target"] == 0 and o["target_id"] == ga.opp_units[0].entity_id
                   for o in phase.options)
        seen += bool(phase.options)
        kicks += any(o["attack_type"] == "kick" for o in phase.options)
        punches += any(o["attack_type"] == "punch" for o in phase.options)
    assert seen > 100 and kicks > 50 and punches > 50


def test_options_follow_the_fire_like_princess():
    """Arms that fired cannot punch and the punch arcs are tested on the fired plan's
    torso -- the inputs ``_resolve_physical`` gives Princess's units -- read from the
    RL unit's firing result."""
    g = _setup(JENNER, JENNER, (7, 7, 3), (7, 8, 0))
    full = g.rl_physical_phase({}, [{}])
    assert {(o["attack_type"], o["arm_or_leg_idx"]) for o in full.options} >= {
        ("punch", 0), ("punch", 1)}
    fired = {"target": g.opp_units[0].entity_id, "arms_fired": {0, 1}}
    sf, fl = g._torso_after_firing(g.rl_unit, g.opp_units[0])
    phase = g.rl_physical_phase(fired, [{}])
    assert [_strip(o) for o in phase.options] == physical_options(
        g.rl_unit, g.opp_units[0], g.board, {0, 1}, sf, fl)
    assert not any(o["attack_type"] in ("punch", "double_punch") for o in phase.options)


def test_punch_arcs_on_the_fired_torso_twist():
    """Where the RL unit's fire plan twists its torso, the punch options are those of
    the twisted torso (as Princess's units, ``_torso_after_firing``), not of its feet:
    states found by search, at least one in which the twist changes the option set."""
    rng = random.Random(11)
    changed = 0
    for _ in range(400):
        p, q = _adjacent_pair(Game(rl_unit_name=JENNER, opponent_unit_names=JENNER), rng)
        g = _setup(JENNER, JENNER, p, q)
        plan = g._fire_plan(g.rl_unit, g.opp_units[0])
        if not plan.weapons or not plan.twist:
            continue
        fired = {"target": g.opp_units[0].entity_id, "arms_fired": set()}
        sf = (g.rl_unit.facing + plan.twist) % 6
        got = [_strip(o) for o in g.rl_physical_phase(fired, [{}]).options]
        assert got == physical_options(g.rl_unit, g.opp_units[0], g.board, set(), sf,
                                       bool(plan.flip_arms))
        changed += got != physical_options(g.rl_unit, g.opp_units[0], g.board, set(),
                                           g.rl_unit.facing, False)
    assert changed >= 1


def test_no_turn_when_prone_shut_down_or_alone():
    g = _setup(JENNER, JENNER, (7, 7, 3), (7, 8, 0))
    assert g.rl_physical_phase({}, [{}]).options
    g.rl_unit.prone = True
    assert g.rl_physical_phase({}, [{}]) is None
    g.rl_unit.prone = False
    g.rl_unit.shutdown = True
    assert g.rl_physical_phase({}, [{}]) is None
    g.rl_unit.shutdown = False
    g.opp_units[0].destroyed = True
    assert g.rl_physical_phase({}, [{}]) is None


def _resolve_forced(g: Game, phase, option: dict, roll: int, monkeypatch) -> dict:
    """Play the physical phase on a clone of *g* with only the RL unit attacking
    (Princess's attack off), its declaration *option* and every to-hit roll of it
    forced to *roll*; record what resolution did: each part's hit, the hit table and
    side the location was rolled on, the damage applied and its rear flag, and the
    piloting rolls pending on each unit when the phase's rolls are made."""
    c = g.clone(17)
    c.princess_physical = False
    seen = {"tables": [], "damage": [], "pending": {}}
    real_decl = gc.declare_physical_attack
    real_loc = melee_mod._roll_physical_location
    real_dmg = melee_mod.apply_damage
    real_psr = type(c)._resolve_pending_psrs

    def decl(att, tgt, a, rng, board=None):
        d = real_decl(att, tgt, a, rng, board=board)
        for part in d["parts"]:
            part["roll"] = roll
        return d

    def loc(table, side, rng):
        seen["tables"].append((table, side))
        return real_loc(table, side, rng)

    def dmg(unit, location, amount, *a, **k):
        seen["damage"].append((amount, k.get("rear")))
        return real_dmg(unit, location, amount, *a, **k)

    def psr(self, unit):
        seen["pending"][unit.entity_id] = list(unit.pending_psrs)
        return real_psr(self, unit)

    with monkeypatch.context() as m:
        m.setattr(gc, "declare_physical_attack", decl)
        m.setattr(melee_mod, "_roll_physical_location", loc)
        m.setattr(melee_mod, "apply_damage", dmg)
        m.setattr(type(c), "_resolve_pending_psrs", psr)
        out = c.resolve_physical_phase(phase, option)
    (res,) = out
    seen["hits"] = ([p["hit"] for p in res["punches"]] if "punches" in res
                    else [res["hit"]])
    seen["target_destroyed"] = c.opp_units[0].destroyed
    seen["attacker_destroyed"] = c.rl_unit.destroyed
    seen["ids"] = (c.rl_unit.entity_id, c.opp_units[0].entity_id)
    return seen


def test_facts_are_what_resolution_does(monkeypatch):
    """Each fact of an option against *resolution*, not its own formula: the option is
    declared through ``resolve_physical_phase`` on a clone with every to-hit roll
    forced, once per roll 2..12. Per part, the rolls that hit are those >= its to-hit
    number and their odds (Java's truncated table) are its P(hit); ``can_hit`` = a 12
    hits every part; a hit rolls its location on the fact's hit table and side and
    applies the fact's damage (rear flag = side); the kick's piloting rolls are those
    pending when the phase's rolls are made (forced hit: the target's "kicked" roll
    unless it is prone; forced miss: the kicker's "missed kick" roll), punches none.
    Targets are prone in about half the states."""
    rng = random.Random(3)
    checked = prone_kicks = standing_kicks = misses = 0
    for _ in range(90):
        a_name, b_name = rng.choice(UNITS), rng.choice(UNITS)
        p, q = _adjacent_pair(Game(rl_unit_name=a_name, opponent_unit_names=b_name), rng)
        g = _setup(a_name, b_name, p, q)
        if rng.random() < 0.5:
            g.opp_units[0].prone = True
        phase = g.rl_physical_phase({}, [{}])
        for o in phase.options:
            by_roll = {r: _resolve_forced(g, phase, o, r, monkeypatch) for r in range(2, 13)}
            rl_id, opp_id = by_roll[12]["ids"]
            for i, part in enumerate(o["parts"]):
                hit_rolls = [r for r, s in by_roll.items() if s["hits"][i]]
                assert hit_rolls == [r for r in range(2, 13) if r >= part["tn"]]
                exact = sum(6 - abs(7 - r) for r in hit_rolls) / 36
                assert part["p_hit"] == pytest.approx(math.floor(exact * 1000 + 1e-9) / 1000)
            assert o["can_hit"] == all(by_roll[12]["hits"])
            # a hit: the fact's table, side and damage
            for s in by_roll.values():
                hit_parts = [pt for pt, h in zip(o["parts"], s["hits"]) if h]
                assert s["tables"][:len(hit_parts)] == [(pt["table"], o["side"])
                                                        for pt in hit_parts]
                assert s["damage"][:len(hit_parts)] == [(pt["damage"], o["side"] == "rear")
                                                        for pt in hit_parts]
            # the piloting rolls the attack forces
            hit, miss = by_roll[12], by_roll[2]
            kicked = ("kicked", 0) in hit["pending"].get(opp_id, [])
            if not hit["target_destroyed"] and all(hit["hits"]):
                assert kicked == o["target_roll_on_hit"]
            if o["attack_type"] == "kick" and all(hit["hits"]):
                prone_kicks += g.opp_units[0].prone
                standing_kicks += not g.opp_units[0].prone
            if not any(miss["hits"]):
                misses += 1
                missed = ("missed kick", 0) in miss["pending"].get(rl_id, [])
                assert missed == o["attacker_roll_on_miss"]
                assert ("kicked", 0) not in miss["pending"].get(opp_id, [])
            if o["attack_type"] != "kick":
                assert not o["target_roll_on_hit"] and not o["attacker_roll_on_miss"]
                assert ("kicked", 0) not in hit["pending"].get(opp_id, [])
            tns = o["tn"] if isinstance(o["tn"], tuple) else (o["tn"],)
            assert sorted(tns) == sorted(part["tn"] for part in o["parts"])
            checked += 1
    assert checked > 60 and prone_kicks >= 5 and standing_kicks >= 10 and misses > 30, (
        checked, prone_kicks, standing_kicks, misses)


def test_kick_facts_prone_target_control():
    """Seeded-error control both ways: the same kick with the target prone and
    standing differs exactly in ``target_roll_on_hit``."""
    g = _setup(JENNER, JENNER, (7, 7, 3), (7, 8, 0))
    kick = next(o for o in g.rl_physical_phase({}, [{}]).options
                if o["attack_type"] == "kick")
    assert kick["target_roll_on_hit"] and kick["attacker_roll_on_miss"]
    g.opp_units[0].prone = True
    kick_p = next(o for o in g.rl_physical_phase({}, [{}]).options
                  if o["attack_type"] == "kick")
    assert not kick_p["target_roll_on_hit"] and kick_p["attacker_roll_on_miss"]


# -- 1 vs 2 ---------------------------------------------------------------------------

def _setup2(rl_name, opp_names, rl_pos, opp_poss, seed=0):
    """A 1 vs 2 game with the three units placed (x, y, facing), nobody moved."""
    g = Game(rl_unit_name=rl_name, opponent_unit_names=list(opp_names))
    g.reset(seed=seed)
    for u, pos in zip((g.rl_unit, *g.opp_units), (rl_pos, *opp_poss)):
        u.clear_turn_state()
        place(u, g.board, pos[0], pos[1])
        u.facing = pos[2]
        u.movement_type, u.moved_hexes = "none", 0
    g._fire_plans = {}
    return g


def _two_neighbours(g: Game, rng: random.Random):
    """The RL unit's hex and two distinct adjacent hexes, random facings."""
    w, h = g.board.width, g.board.height
    while True:
        x, y = rng.randrange(1, w - 1), rng.randrange(1, h - 1)
        nbrs = [(nx, ny) for nx in range(x - 1, x + 2) for ny in range(y - 1, y + 2)
                if (nx, ny) != (x, y) and 0 <= nx < w and 0 <= ny < h
                and g.board.hex_distance(x, y, nx, ny) == 1]
        if len(nbrs) >= 2:
            a, b = rng.sample(nbrs, 2)
            return ((x, y, rng.randrange(6)), (*a, rng.randrange(6)), (*b, rng.randrange(6)))


def _hand_rule(g: Game, strict: bool = True):
    """Java ``PhysicalCalculator.getBestPhysical`` (PhysicalCalculator.java:271-316)
    written out: every enemy in entity order (``getEntitiesVector``), its
    ``getBestPhysicalAttack`` (``select_best_physical``), the best kept on a strict
    ``>`` (``strict=False``: ``>=``, the seeded-error control). Returns (target index,
    attack type, limb) or None."""
    rl = g.rl_unit
    best = None
    for opp in sorted(g.opp_units, key=lambda u: u.entity_id):
        one = select_best_physical(rl, opp, None, arms_fired=set(), board=g.board,
                                   secondary_facing=rl.facing, arms_flipped=False)
        if one is None:
            continue
        better = (best is None or one["expected_damage"] > best[1] if strict
                  else best is None or one["expected_damage"] >= best[1])
        if better:
            best = ((g.opp_units.index(opp), one["attack_type"], one["arm_or_leg_idx"]),
                    one["expected_damage"])
    return None if best is None else best[0]


def test_1v2_options_per_target_and_rule_choice_in_entity_order():
    """1 vs 2, random adjacent placements: the options are each live opponent's
    ``physical_options`` in opponent order, tagged with its index and entity id; the
    rule choice is ``getBestPhysical``'s (hand loop, entity order, strict ``>``),
    ties included: on a tie the first opponent in entity order keeps it (the ``>=``
    control picks the other)."""
    rng = random.Random(21)
    board_game = Game(rl_unit_name=JENNER, opponent_unit_names=[JENNER] * 2)
    both = ties = 0
    for k in range(200):
        same = k % 2 == 0                      # same-unit pairs make ties likely
        a = rng.choice(UNITS)
        b = rng.choice(UNITS)
        names = (b, b) if same else (b, rng.choice(UNITS))
        p, q, r = _two_neighbours(board_game, rng)
        g = _setup2(a, names, p, (q, r))
        phase = g.rl_physical_phase({}, [{}, {}])
        for i, opp in enumerate(g.opp_units):
            mine = [o for o in phase.options if o["target"] == i]
            assert [_strip(o) for o in mine] == physical_options(
                g.rl_unit, opp, g.board, set(), g.rl_unit.facing, False)
            assert all(o["target_id"] == opp.entity_id for o in mine)
        assert [o["target"] for o in phase.options] == sorted(o["target"] for o in phase.options)
        want = _hand_rule(g)
        assert gc.physical_option_key(phase.rule_choice) == want
        if len({o["target"] for o in phase.options}) == 2:
            both += 1
        if want is not None and _hand_rule(g, strict=False) != want:
            ties += 1
            assert want[0] == 0
    assert both >= 20 and ties >= 3, (both, ties)


def test_1v2_constructed_tie_goes_to_the_first_entity():
    """A tie built on purpose: two identical opponents on a placement (found by
    search) where both best attacks score exactly the same. The rule keeps the
    opponent first in entity order, whichever of the two hexes it stands on (the
    placements swapped); the ``>=`` control takes the second."""
    found = None
    rng = random.Random(5)
    for _ in range(3000):
        p, q, r = _two_neighbours(Game(rl_unit_name=JENNER, opponent_unit_names=[JENNER] * 2),
                                  rng)
        g = _setup2(JENNER, (JENNER, JENNER), p, (q, r))
        ph = g.rl_physical_phase({}, [{}, {}])
        best = [select_best_physical(g.rl_unit, o, None, arms_fired=set(), board=g.board,
                                     secondary_facing=g.rl_unit.facing)
                for o in g.opp_units]
        if all(best) and best[0]["expected_damage"] == best[1]["expected_damage"] > 0:
            found = (p, q, r)
            break
    assert found is not None
    p, q, r = found
    for order in ((q, r), (r, q)):
        g = _setup2(JENNER, (JENNER, JENNER), p, order)
        ph = g.rl_physical_phase({}, [{}, {}])
        assert ph.rule_choice["target"] == 0
        assert ph.rule_choice["target_id"] == min(o.entity_id for o in g.opp_units)
        assert gc.physical_option_key(ph.rule_choice) == _hand_rule(g)
        assert _hand_rule(g, strict=False)[0] == 1     # the control sees the tie


def test_1v2_declaration_against_the_second_opponent_resolves_on_it(monkeypatch):
    """A declaration against opponent 1 hits opponent 1: the result names it, its
    armor takes the declared damage, opponent 0 and the RL unit take none (Princess's
    attacks off, the to-hit roll forced to 12)."""
    rng = random.Random(9)
    done = 0
    for _ in range(300):
        p, q, r = _two_neighbours(Game(rl_unit_name=JENNER, opponent_unit_names=[JENNER] * 2),
                                  rng)
        g = _setup2(JENNER, (JENNER, JENNER), p, (q, r))
        ph = g.rl_physical_phase({}, [{}, {}])
        opt = next((o for o in ph.options if o["target"] == 1 and o["can_hit"]
                    and o["attack_type"] != "double_punch"), None)
        if opt is None:
            continue
        g.princess_physical = False
        before = [u.to_obs_dict() for u in (g.rl_unit, *g.opp_units)]
        hp = [sum(map(sum, u.armor)) for u in g.opp_units]
        real_decl = gc.declare_physical_attack

        def decl(att, tgt, a, rng_, board=None):
            d = real_decl(att, tgt, a, rng_, board=board)
            for part in d["parts"]:
                part["roll"] = 12
            return d

        with monkeypatch.context() as m:
            m.setattr(gc, "declare_physical_attack", decl)
            (res,) = g.resolve_physical_phase(ph, opt)
        assert res["attacker"] == g.rl_unit.entity_id
        assert res["target"] == g.opp_units[1].entity_id and res["hit"]
        after = [sum(map(sum, u.armor)) for u in g.opp_units]
        assert after[0] == hp[0]
        assert hp[1] - after[1] == opt["parts"][0]["damage"]
        assert g.opp_units[0].to_obs_dict() == before[1]
        assert g._last_rl_physical["declared"] == list(gc.physical_option_key(opt))
        done += 1
        if done >= 10:
            break
    assert done >= 10


# -- declaration ----------------------------------------------------------------------

@pytest.mark.parametrize("rl_moves_first", [True, False])
def test_declared_in_initiative_order(monkeypatch, rl_moves_first):
    """Two Jenners adjacent, facing each other: under ``princess`` both attack, every
    attack declared before any resolves, the side that lost initiative first; under
    ``none`` only Princess's."""
    order = []
    real_decl, real_res = gc.declare_physical_attack, gc.resolve_declared_attack

    def decl(att, tgt, a, rng, board=None):
        order.append(("declare", att.entity_id))
        return real_decl(att, tgt, a, rng, board=board)

    def res(d, rng, board=None):
        order.append(("resolve", d["attacker"].entity_id))
        return real_res(d, rng, board=board)

    monkeypatch.setattr(gc, "declare_physical_attack", decl)
    monkeypatch.setattr(gc, "resolve_declared_attack", res)
    for mode, n in (("princess", 2), ("none", 1)):
        g = _setup(JENNER, JENNER, (7, 7, 3), (7, 8, 0), seed=5, mode=mode)
        g.rl_moves_first = rl_moves_first
        order.clear()
        out = g._resolve_physical([{}], {})
        assert len(out) == n
        ids = [i for _, i in order]
        assert [k for k, _ in order] == ["declare"] * n + ["resolve"] * n
        assert ids[:n] == ids[n:]
        if n == 2:
            assert (ids[0] == g.rl_unit.entity_id) == rl_moves_first
            assert out[ids.index(g.rl_unit.entity_id)]["attacker"] == g.rl_unit.entity_id


def test_declaration_and_hook():
    g = _setup(JENNER, JENNER, (7, 7, 3), (7, 8, 0), seed=5)
    phase = g.rl_physical_phase({}, [{}])
    kick = next(o for o in phase.options if o["attack_type"] == "kick")
    # an explicit declaration overrides the mode; matched by key, not identity
    out = g.resolve_physical_phase(phase, {"target": 0, "attack_type": "kick",
                                           "arm_or_leg_idx": kick["arm_or_leg_idx"]})
    rl_res = [r for r in out if r["attacker"] == g.rl_unit.entity_id]
    assert len(rl_res) == 1 and rl_res[0]["attack_type"] == "kick"
    assert g._last_rl_physical["declared"] == [0, "kick", kick["arm_or_leg_idx"]]
    # not an option: refused
    g = _setup(JENNER, JENNER, (7, 7, 3), (7, 9, 0), seed=5)   # not adjacent
    phase = g.rl_physical_phase({}, [{}])
    assert phase.options == [] and phase.rule_choice is None
    with pytest.raises(ValueError):
        g.resolve_physical_phase(phase, kick)
    # the hook decides instead of the mode, only when there is an option
    calls = []
    for pos, expect in (((7, 8, 0), 1), ((7, 9, 0), 0)):
        g = _setup(JENNER, JENNER, (7, 7, 3), pos, seed=5, mode="princess")
        g.rl_physical_policy = lambda game, ph: calls.append(ph) or None
        out = g._resolve_physical([{}], {})
        assert not any(r["attacker"] == g.rl_unit.entity_id for r in out)
        assert len(calls) == expect
        calls.clear()


def test_mode_none_never_looks_at_the_rl_turn(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("rl_physical_phase called with the switch off")
    monkeypatch.setattr(gc.CombatPhaseMixin, "rl_physical_phase", boom)
    g = Game(rl_unit_name=JENNER, opponent_unit_names=JENNER)
    for seed in range(3):
        g.reset(seed=seed)
        while not (g.terminated or g.truncated):
            g.step(_toward(g))
        assert not any("rl_physical" in e for e in g.round_log)


def test_mode_validated():
    with pytest.raises(ValueError):
        Game(rl_unit_name=JENNER, opponent_unit_names=JENNER, rl_physical="learned")


# -- princess mode = the patched tool's rlphys game --------------------------------------

_ORIG_FIRING = gc.CombatPhaseMixin._resolve_firing


def _ref_resolve_firing(self):
    rl, opps = _ORIG_FIRING(self)
    self._probe_rl_firing = rl
    return rl, opps


def _ref_resolve_physical(self, opp_firing_results, *_):
    """tools/analysis/melee_variants.py's patch of ``_resolve_physical`` as of b06bbba,
    arm ``rlphys`` (mode ``both``), statistics removed: the reference the API's
    ``princess`` mode must reproduce."""
    results = []
    rl = self.rl_unit
    rl.start_damage_phase()
    for opp in self.opp_units:
        opp.start_damage_phase()
    if rl.destroyed or all(o.destroyed for o in self.opp_units):
        return results
    chosen = []
    for i, opp in enumerate(self.opp_units):
        if opp.destroyed or opp.prone or opp.shutdown:
            continue
        fr = opp_firing_results[i] if i < len(opp_firing_results) else {}
        sf, fl = self._torso_after_firing(opp, rl)
        a = select_best_physical(opp, rl, self.rng, arms_fired=fr.get("arms_fired", set()),
                                 board=self.board, secondary_facing=sf, arms_flipped=fl)
        if a is not None:
            chosen.append((opp, rl, a, False))
    if not (rl.destroyed or rl.prone or rl.shutdown):
        rf = self.__dict__.get("_probe_rl_firing") or {}
        live = [o for o in self.opp_units if not o.destroyed]
        tgt = min(live, key=lambda o: self.board.hex_distance(rl.x, rl.y, o.x, o.y)) \
            if live else None
        if tgt is not None:
            sf, fl = self._torso_after_firing(rl, tgt) if rf else (rl.facing, False)
            a = select_best_physical(rl, tgt, self.rng, arms_fired=rf.get("arms_fired", set()),
                                     board=self.board, secondary_facing=sf, arms_flipped=fl)
            if a is not None:
                chosen.append((rl, tgt, a, True))
    chosen.sort(key=lambda c: 0 if c[3] == self.rl_moves_first else 1)
    declared = [declare_physical_attack(att, tgt, a, self.rng, board=self.board)
                for att, tgt, a, _ in chosen]
    for decl in declared:
        results.append(resolve_declared_attack(decl, self.rng, board=self.board))
    all_units = [rl, *self.opp_units]
    for u in all_units:
        if u.damage_this_phase >= 20 and not u.prone and not u.destroyed:
            u.pending_psrs.append((f"{u.damage_this_phase} physical damage", 1))
    for u in all_units:
        falls = self._resolve_pending_psrs(u)
        if falls:
            for r in results:
                if r.get("attacker") == u.entity_id:
                    r["attacker_falls"] = falls
                    break
                if r.get("target") == u.entity_id:
                    r["target_falls"] = falls
                    break
    return results


def _toward(g: Game) -> int:
    """A closing scripted mover: the move ending nearest the nearest live enemy, facing
    it, the first such in list order (deterministic)."""
    live = [o for o in g.opp_units if not o.destroyed]
    if not g._cached_rl_moves or not live:
        return 0

    def key(m):
        x, y = m["dest_x"], m["dest_y"]
        o = min(live, key=lambda u: g.board.hex_distance(x, y, u.x, u.y))
        d = g.board.hex_distance(x, y, o.x, o.y)
        want = round(g.board.hex_bearing(x, y, o.x, o.y) / 60) % 6 if d else m["facing"]
        return (d, m["facing"] != want)
    return min(range(len(g._cached_rl_moves)), key=lambda i: key(g._cached_rl_moves[i]))


def _play(game: Game, seed: int) -> list:
    """A seeded closing game: every action and observation, the round log (without the
    API's ``rl_physical`` record), the outcome and the dice stream's end state."""
    game.reset(seed=seed)
    trace = []
    while not (game.terminated or game.truncated):
        a = _toward(game)
        obs = game.step(a)
        trace.append((a, repr(obs)))
    log = [{k: v for k, v in e.items() if k != "rl_physical"} for e in game.round_log]
    return [trace, repr(log), game.game_outcome, game.rng.getstate()]


def _rl_attacks(game: Game) -> int:
    return sum(1 for e in game.round_log for r in e.get("physical_results", [])
               if r["attacker"] == game.rl_unit.entity_id)


@pytest.mark.parametrize("pair", [(JENNER, JENNER), ("Locust LCT-1V", "Locust LCT-1V"),
                                  ("UrbanMech UM-R60", "Hunchback HBK-4G")])
def test_princess_mode_is_the_patched_rlphys_game(monkeypatch, pair):
    """``rl_physical='princess'`` plays, move for move, the game of the patched tool's
    ``rlphys`` arm: every observation, the round log (physical results, rolls, falls,
    snapshots), the outcome and the dice stream's end state, on seeded closing games;
    the RL unit's declaration is the phase's rule choice."""
    seeds = list(range(12))
    if pair == ("UrbanMech UM-R60", "Hunchback HBK-4G"):
        # seeds 46, 107 and 175: the UrbanMech's kicks (range(12) alone had them until
        # the 2026-12-16 upstream-port integration; since then the Hunchback is rarely
        # adjacent on a level the UrbanMech can kick, 8 kicks in seeds 0-509); since
        # T-880 (Java's deployment facings and initiative roll: other dice) seeds 209,
        # 438 and 451, the first three with a kick (6 kicks in seeds 0-509)
        seeds += [209, 438, 451]
    new = Game(rl_unit_name=pair[0], opponent_unit_names=pair[1], max_rounds=12,
               rl_physical="princess")
    got, attacks = [], 0
    for s in seeds:
        got.append(_play(new, s))
        attacks += _rl_attacks(new)
        recs = [e["rl_physical"] for e in new.round_log if "rl_physical" in e]
        assert all(r["declared"] == r["rule_choice"] for r in recs)
    with monkeypatch.context() as m:
        m.setattr(gc.CombatPhaseMixin, "_resolve_physical", _ref_resolve_physical)
        m.setattr(gc.CombatPhaseMixin, "_resolve_firing", _ref_resolve_firing)
        ref_game = Game(rl_unit_name=pair[0], opponent_unit_names=pair[1], max_rounds=12)
        want = [_play(ref_game, s) for s in seeds]
    for s, a, b in zip(seeds, got, want):
        assert a == b, f"seed {s}"
    # the games contain RL attacks (else the test pins nothing)
    assert attacks >= 3, (pair, attacks)


def test_mode_none_is_the_unpatched_game_with_a_silent_hook():
    """A hook that never attacks leaves the game what it is with the switch off (the
    round log gains only its ``rl_physical`` record)."""
    a = Game(rl_unit_name=JENNER, opponent_unit_names=JENNER, max_rounds=12)
    b = Game(rl_unit_name=JENNER, opponent_unit_names=JENNER, max_rounds=12)
    calls = []
    for s in range(8):
        ra = _play(a, s)
        b.rl_physical_policy = lambda g, ph: calls.append(1) and None
        assert _play(b, s) == ra
    assert calls


# -- clones ---------------------------------------------------------------------------

def test_clone_carries_mode_not_hook_and_plays_the_phase_alone():
    """Inside the hook: a clone carries the mode, not the hook; resolving the phase on
    it with any option leaves the live game (units, dice) untouched; the clone given
    the live game's dice and the option the live game declares reaches the live
    game's state after the phase."""
    g = Game(rl_unit_name=JENNER, opponent_unit_names=JENNER, max_rounds=12,
             rl_physical="princess")
    seen = []

    def hook(game, phase):
        before = ([u.to_obs_dict() for u in (game.rl_unit, *game.opp_units)],
                  game.rng.getstate())
        for cand in [None, *phase.options]:
            c = game.clone(99)
            assert c.rl_physical == "princess" and c.rl_physical_policy is None
            c.resolve_physical_phase(phase, cand)
        assert ([u.to_obs_dict() for u in (game.rl_unit, *game.opp_units)],
                game.rng.getstate()) == before
        twin = game.clone(0)
        twin.rng.setstate(game.rng.getstate())
        twin.resolve_physical_phase(phase, phase.rule_choice)
        seen.append(twin)
        return phase.rule_choice

    snaps = []
    for s in range(12):
        g.rl_physical_policy = hook
        g.reset(seed=s)
        while not (g.terminated or g.truncated):
            n = len(seen)
            played = g.round
            g.step(_toward(g))
            if len(seen) > n:
                # the round just played: round_log[-1], or [-2] when the
                # opponents already opened the next round (game.py round log)
                entry = next(e for e in g.round_log if e["round"] == played)
                post = entry["phase_snapshots"]["post_physical"]
                twin = seen[-1]
                assert [twin.rl_unit.to_obs_dict(), *[o.to_obs_dict() for o in twin.opp_units]] \
                    == post
                snaps.append(s)
    assert len(snaps) >= 3


def test_clone_outside_the_phase_keeps_mode_and_round_log_record():
    g = Game(rl_unit_name=JENNER, opponent_unit_names=JENNER, max_rounds=12,
             rl_physical="princess")
    g.rl_physical_policy = lambda game, ph: ph.rule_choice
    g.reset(seed=2)
    c = g.clone(5)
    assert c.rl_physical == "princess" and c.rl_physical_policy is None
    assert g.rl_physical_policy is not None
    while not (c.terminated or c.truncated):
        c.step(_toward(c))
    assert g.round == 1 and g.round_log == []
    recs = [e["rl_physical"] for e in c.round_log if "rl_physical" in e]
    assert recs and all(set(r) == {"options", "rule_choice", "declared"} for r in recs)


# -- an opponent inside a building ------------------------------------------------------
#
# Java: a unit inside a building can be attacked only from inside the same building
# (PhysicalAttackAction.java:140-151, ``melee.building_allows_physical``); its building
# (``BuildingTarget`` on its hex) can be punched / kicked from any adjacent hex as an
# automatic hit (PunchAttackAction.java:290-296, KickAttackAction.java:289-295), and
# that is what Princess's rule attacks whenever the target is inside, wherever she
# stands (PhysicalCalculator.java:418-424, PhysicalOption.java:101-112).

from megamek_gym.sim.board import Board, HexData, Terrain  # noqa: E402
from megamek_gym.sim.elevation import in_building, unit_elevation  # noqa: E402
from megamek_gym.sim.firing import effective_distance  # noqa: E402
from megamek_gym.sim.melee import (  # noqa: E402
    building_attack_options, physical_building_absorbs,
)


def _town(bldg: dict) -> Board:
    """A flat paved 8 x 8 board with building hexes {(x, y): (cf, height, type,
    exits)} (exits 63 joins adjacent such hexes into one building)."""
    hexes = {(x, y): HexData(0, Terrain.ROAD, paved=True) for x in range(8) for y in range(8)}
    for (x, y), (cf, h, t, ex) in bldg.items():
        hexes[(x, y)] = HexData(0, Terrain.BUILDING, bldg_cf=cf, bldg_elev=h, bldg_type=t,
                                bldg_exits=ex)
    return Board(8, 8, hexes)


TARGET_HEX = (3, 3)


def _bldg_setup(rl_name, opp_name, board, rl_pos, opp_pos, mode="none"):
    """The RL unit and the opponent placed at (x, y, elevation, facing), standing,
    nothing moved or fired this turn."""
    g = Game(rl_unit_name=rl_name, opponent_unit_names=opp_name, board=board,
             rl_start=(7, 7), opp_starts=(0, 0), rl_physical=mode)
    g.reset(seed=0)
    for u, (x, y, e, f) in ((g.rl_unit, rl_pos), (g.opp_units[0], opp_pos)):
        u.clear_turn_state()
        u.place(x, y, e)
        u.prone = False
        u.facing = f
        u.movement_type, u.moved_hexes = "none", 0
    g._fire_plans = {}
    return g


def _building_state(rng: random.Random, where: str | None = None):
    """A random state with the opponent inside the building of TARGET_HEX and the RL
    unit adjacent: on the street (``"street"``), inside the same building
    (``"same"``) or inside another building (``"other"``)."""
    where = where or rng.choice(("street", "same", "other"))
    height = rng.randint(1, 3)
    cf = rng.choice((60, 90, 120))
    tx, ty = TARGET_HEX
    nbrs = [(nx, ny) for nx in range(tx - 1, tx + 2) for ny in range(ty - 1, ty + 2)
            if (nx, ny) != (tx, ty)]
    probe = _town({})
    nbrs = [h for h in nbrs if probe.hex_distance(tx, ty, *h) == 1]
    ax, ay = rng.choice(nbrs)
    exits = 63 if where == "same" else 0
    bldg = {TARGET_HEX: (cf, height, rng.choice((1, 2, 3)), exits)}
    a_height = rng.randint(1, 3)
    if where != "street":
        bldg[(ax, ay)] = (cf, a_height, rng.choice((1, 2, 3)), exits)
    board = _town(bldg)
    t_elev = rng.randrange(height)                      # a floor inside
    a_elev = rng.randrange(a_height) if where != "street" else 0
    a_face = probe.neighbor_table[ax][ay].index((tx, ty)) if rng.random() < 0.8 else rng.randrange(6)
    return board, (ax, ay, a_elev, a_face), (tx, ty, t_elev, rng.randrange(6)), where


def _key(o):
    return gc.physical_option_key({"target": 0, **o})


def test_building_options_and_rule_choice_are_princess_in_the_mirrored_state():
    """An opponent inside a building, the RL unit adjacent on the street, inside the
    same building or inside another: the options are the attacks on the unit itself
    (``physical_options``, from inside the same building only) followed by the
    attacks on its building (``rl_building_options``: automatic hits, the BOTH punch
    when both arms reach the building); every attack Princess's unit scores in the
    mirrored state (``building_attack_options``) is among them with her score, and
    the rule choice is her ``select_best_physical`` there. The bug this pins: before
    the building options the rule choice was not an option (``StopIteration`` in
    ``rl_physical_phase``).

    Inside the same building on different floors the two units are out of
    reach of each other (``Compute.effectiveDistance`` 2 or more,
    Compute.java:2068-2073): no attack on the unit (PhysicalAttackAction.java:98)
    and Princess skips the target altogether (PhysicalCalculator.java:288: no
    score, no rule choice), while the attacks on the building stay open to a
    player (a ``BuildingTarget`` is no entity: its distance is the hex
    distance). Java's records: tests/test_buildings_same.py."""
    rng = random.Random(31)
    n = {"street": 0, "same": 0, "other": 0}
    chose_bldg = unit_from_inside = rl_only_double = apart = 0
    for _ in range(400):
        a_name, b_name = rng.choice(UNITS), rng.choice(UNITS)
        board, p, q, where = _building_state(rng)
        ga = _bldg_setup(a_name, b_name, board, p, q)
        gb = _bldg_setup(b_name, a_name, board, q, p)
        rl, opp = ga.rl_unit, ga.opp_units[0]
        assert in_building(opp, ga.board)
        assert in_building(rl, ga.board) == (where != "street")
        phase = ga.rl_physical_phase({}, [{}])
        unit = physical_options(rl, opp, ga.board, set(), rl.facing, False)
        floors_apart = where == "same" and unit_elevation(rl, ga.board) != unit_elevation(opp, ga.board)
        assert effective_distance(rl, opp, ga.board) == 1 + (
            abs(unit_elevation(rl, ga.board) - unit_elevation(opp, ga.board)) if where == "same" else 0)
        if where != "same" or floors_apart:
            assert unit == []
        apart += floors_apart
        unit_from_inside += bool(unit)
        assert [_strip(o) for o in phase.options[:len(unit)]] == unit
        bldg = phase.options[len(unit):]
        assert all(o["building"] and o["tn"] is None and o["can_hit"]
                   and o["plain_expected_damage"] == 0.0 for o in bldg)
        her = ([] if floors_apart else
               building_attack_options(gb.opp_units[0], gb.rl_unit, gb.board, set(),
                                       gb.opp_units[0].facing, False))
        mine = {_key(o): o for o in bldg}
        for h in her:
            assert _key(h) in mine and mine[_key(h)]["expected_damage"] == h["expected_damage"]
        extra = set(mine) - {_key(h) for h in her}
        assert all((floors_apart or k[1] == "double_punch") and mine[k]["expected_damage"] is None
                   for k in extra)
        rl_only_double += bool(extra) and not floors_apart
        rule = select_best_physical(gb.opp_units[0], gb.rl_unit, None, arms_fired=set(),
                                    board=gb.board, secondary_facing=gb.opp_units[0].facing)
        if rule is None:
            assert phase.rule_choice is None
        else:
            assert not floors_apart
            assert rule["building"]
            assert _key(phase.rule_choice) == _key(rule)
            assert _strip(phase.rule_choice) == _strip(rule)
            chose_bldg += 1
        n[where] += 1
    assert min(n.values()) > 80 and chose_bldg > 100 and unit_from_inside > 10, (
        n, chose_bldg, unit_from_inside)
    assert rl_only_double > 10, rl_only_double
    assert apart > 40, apart


def test_without_building_options_the_rule_choice_is_not_an_option(monkeypatch):
    """Seeded-error control: with the building options taken out (the merged tree
    before the fix), the phase of an RL unit next to an opponent inside a building
    cannot place its rule choice (an explicit error, was ``StopIteration``)."""
    board = _town({TARGET_HEX: (90, 2, 4, 0)})
    face = board.neighbor_table[3][2].index(TARGET_HEX)
    g = _bldg_setup("Hunchback HBK-4G", "Hunchback HBK-4G", board, (3, 2, 0, face),
                    (3, 3, 0, 0), mode="princess")
    assert g.rl_physical_phase({}, [{}]).rule_choice["building"]
    monkeypatch.setattr(gc, "rl_building_options", lambda *a, **k: [])
    with pytest.raises(RuntimeError, match="not an option"):
        g.rl_physical_phase({}, [{}])


def _cf(g):
    return [list(c) for c in g.board._bldg_cf]


def _hp(u):
    return [list(a) for a in u.armor]


def test_building_option_facts_are_what_resolution_does():
    """Each building option declared through ``resolve_physical_phase`` on a clone
    (Princess's attack off): the building hex's CF falls by the facts' damage
    (each part's), nothing on the opponent or the RL unit (armor, prone, pending
    piloting rolls), the result names the building hex; a punch draws two 2d6, a kick
    one (``declare_building_attack``, Java's ``preTreatPhysicalAttack``)."""
    rng = random.Random(5)
    checked = 0
    seen = set()
    for _ in range(200):
        a_name, b_name = rng.choice(UNITS), rng.choice(UNITS)
        board, p, q, where = _building_state(rng)
        g = _bldg_setup(a_name, b_name, board, p, q)
        phase = g.rl_physical_phase({}, [{}])
        for o in phase.options:
            if not o.get("building"):
                continue
            c = g.clone(3)
            c.princess_physical = False
            cf0, rl0, opp0 = _cf(c), _hp(c.rl_unit), _hp(c.opp_units[0])
            draws = []
            real = c.rng.randint
            c.rng.randint = lambda a, b: draws.append((a, b)) or real(a, b)
            out = c.resolve_physical_phase(phase, o)
            (res,) = out
            x, y = o["building_hex"]
            assert res["building"] == (x, y) and res["hit"]
            dmg = sum(pt["damage"] for pt in o["parts"])
            assert o["building_cf"] == cf0[x][y] and dmg < cf0[x][y]
            cf1 = _cf(c)
            assert cf1[x][y] == cf0[x][y] - dmg
            cf1[x][y] = cf0[x][y]
            assert cf1 == cf0
            assert _hp(c.rl_unit) == rl0 and _hp(c.opp_units[0]) == opp0
            assert not c.rl_unit.prone and not c.opp_units[0].prone
            assert not c.rl_unit.pending_psrs and not c.opp_units[0].pending_psrs
            assert in_building(c.opp_units[0], c.board)
            assert len(draws) == (2 if o["attack_type"] == "kick" else 4), draws
            seen.add(o["attack_type"])
            checked += 1
    assert checked > 200 and seen == {"punch", "double_punch", "kick"}, (checked, seen)


def test_building_attack_collapses_the_hex_at_phase_end():
    """A kick that takes the hex to CF 0 collapses it at the physical phase's end
    (``_apply_building_damage``, TWPhaseEndManager.java:182-186) on the opponent
    inside: the hex is no building any more and the unit is no longer inside.
    Control: the same kick on CF 70 leaves the building standing (60 left carries
    the 50-ton unit inside; at CF 11 the 1 left would collapse under it)."""
    for cf, collapses in ((10, True), (70, False)):
        board = _town({TARGET_HEX: (cf, 2, 1, 0)})
        face = board.neighbor_table[3][2].index(TARGET_HEX)
        g = _bldg_setup("Hunchback HBK-4G", "Hunchback HBK-4G", board, (3, 2, 0, face),
                        (3, 3, 0, 0))
        g.princess_physical = False
        phase = g.rl_physical_phase({}, [{}])
        kick = next(o for o in phase.options if o["building"] and o["attack_type"] == "kick")
        assert kick["parts"][0]["damage"] == 10
        g.resolve_physical_phase(phase, kick)
        assert (g.board._bldg_cf[3][3] == 0) == collapses
        assert in_building(g.opp_units[0], g.board) != collapses


def _forced(g, phase, option, roll, monkeypatch):
    """``resolve_physical_phase`` on a clone with only the RL unit attacking and its
    to-hit roll(s) forced to *roll*: (CF before, CF after, damage applied to the
    opponent per call, pending piloting rolls per unit, result)."""
    c = g.clone(9)
    c.princess_physical = False
    applied, pending = [], {}
    real_decl, real_dmg = gc.declare_physical_attack, melee_mod.apply_damage
    real_psr = type(c)._resolve_pending_psrs

    def decl(att, tgt, a, rng, board=None):
        d = real_decl(att, tgt, a, rng, board=board)
        for part in d["parts"]:
            part["roll"] = roll
        return d

    def dmg(unit, location, amount, *a, **k):
        applied.append(amount)
        return real_dmg(unit, location, amount, *a, **k)

    def psr(self, unit):
        pending[unit.entity_id] = list(unit.pending_psrs)
        return real_psr(self, unit)
    cf0 = _cf(c)
    with monkeypatch.context() as m:
        m.setattr(gc, "declare_physical_attack", decl)
        m.setattr(melee_mod, "apply_damage", dmg)
        m.setattr(type(c), "_resolve_pending_psrs", psr)
        (res,) = c.resolve_physical_phase(phase, option)
    return cf0, _cf(c), applied, pending, res, c


def test_unit_attack_inside_the_same_building_absorption(monkeypatch):
    """From inside the same building the RL unit may attack the unit itself; the
    building shields it (TWGameManager.java:11702-11713, 11757-11784 punch;
    12023-12034, 12066-12093 kick): ``building_absorbs`` = ceil(phase CF / 10) off a
    hit, a punch's absorbed part to the building, a kick's remainder to it (Java's
    code), a miss's whole damage to the building; a kick still makes the target roll
    on a hit and the kicker on a miss. Forced hit (12) and miss (the to-hit number
    minus one) per option; controls: the absorption is not 0 in the states checked
    (a missing absorption would apply the raw damage), and an opponent on the street
    next to an RL unit inside takes the raw damage, the building untouched."""
    rng = random.Random(13)
    checked = kicks = punches = 0
    for _ in range(300):
        a_name, b_name = rng.choice(UNITS), rng.choice(UNITS)
        board, p, q, where = _building_state(rng, "same")
        g = _bldg_setup(a_name, b_name, board, p, q)
        phase = g.rl_physical_phase({}, [{}])
        for o in phase.options:
            if o.get("building") or not o["can_hit"]:
                continue
            ab = o["building_absorbs"]
            x, y = g.opp_units[0].x, g.opp_units[0].y
            assert ab == math.ceil(g.board._bldg_phase_cf[x][y] / 10) and ab > 0
            assert ab == physical_building_absorbs(g.opp_units[0], g.board)
            cf0, cf1, applied, pending, res, c = _forced(g, phase, o, 12, monkeypatch)
            rl_id, opp_id = c.rl_unit.entity_id, c.opp_units[0].entity_id
            to_unit = [max(0, pt["damage"] - ab) for pt in o["parts"]]
            to_bldg = sum(pt["damage"] - u if pt["kind"] == "punch" else u
                          for pt, u in zip(o["parts"], to_unit))
            assert applied == [u for u in to_unit if u > 0]
            assert cf0[x][y] - cf1[x][y] == min(to_bldg, cf0[x][y])
            if o["attack_type"] == "kick":
                assert (("kicked", 0) in pending.get(opp_id, [])) == o["target_roll_on_hit"]
                kicks += 1
            else:
                punches += 1
            miss = min(pt["tn"] for pt in o["parts"]) - 1
            if miss >= 2:
                cf0, cf1, applied, pending, res, c = _forced(g, phase, o, miss, monkeypatch)
                missed = [pt for pt in o["parts"] if miss < pt["tn"]]
                assert cf0[x][y] - cf1[x][y] == min(sum(pt["damage"] for pt in missed)
                                                    + sum(max(0, pt["damage"] - ab)
                                                          if pt["kind"] == "kick" else
                                                          min(ab, pt["damage"])
                                                          for pt in o["parts"]
                                                          if miss >= pt["tn"]),
                                                    cf0[x][y])
                if o["attack_type"] == "kick":
                    assert ("missed kick", 0) in pending.get(rl_id, [])
            checked += 1
    assert checked > 40 and kicks > 10 and punches > 10, (checked, kicks, punches)
    # control: the target on the street, the RL unit inside -- no absorption
    board = _town({(3, 2): (90, 2, 4, 0)})
    face = board.neighbor_table[3][2].index(TARGET_HEX)
    g = _bldg_setup("Hunchback HBK-4G", "Hunchback HBK-4G", board, (3, 2, 0, face),
                    (3, 3, 0, 0))
    phase = g.rl_physical_phase({}, [{}])
    kick = next(o for o in phase.options if o["attack_type"] == "kick")
    assert not kick.get("building") and kick["building_absorbs"] == 0
    cf0, cf1, applied, *_ = _forced(g, phase, kick, 12, monkeypatch)
    assert applied == [kick["parts"][0]["damage"]] and cf0 == cf1


def test_princess_mode_declares_the_building_attack_of_the_mirrored_state():
    """``rl_physical: princess`` next to an opponent inside a building: the RL unit
    declares the attack Princess's unit makes in the mirrored state, and the phase
    leaves the building hex as that game's phase does (Princess's own attack off in
    game A, the RL unit's off in game B, the same dice seed; the RL unit's torso from
    its fire plan as hers)."""
    rng = random.Random(41)
    played = 0
    for _ in range(150):
        a_name, b_name = rng.choice(UNITS), rng.choice(UNITS)
        board, p, q, where = _building_state(rng)
        ga = _bldg_setup(a_name, b_name, board, p, q, mode="princess")
        gb = _bldg_setup(b_name, a_name, board, q, p)
        ga.princess_physical = False
        # the RL unit's torso as Princess's unit's in game B: its fire plan's
        # twist / flip (``_torso_after_firing``), no arm fired
        fired = {"target": ga.opp_units[0].entity_id, "arms_fired": set()}
        phase = ga.rl_physical_phase(fired, [{}])
        if phase.rule_choice is None:
            continue
        ga.rng.seed(77)
        gb.rng.seed(77)
        ra = ga._resolve_physical([{}], fired)
        rb = gb._resolve_physical([{}], {})
        assert ga._last_rl_physical["declared"] == list(_key(phase.rule_choice))
        assert len(ra) == len(rb) == 1
        drop = lambda res: {k: v for k, v in res.items() if k not in ("attacker", "target")}
        assert drop(ra[0]) == drop(rb[0])
        assert _cf(ga) == _cf(gb)
        played += 1
    assert played > 80, played


def test_clone_inside_the_phase_plays_a_building_attack_alone():
    """A hook clones the game inside the phase and plays a building option on the
    clone: the clone's building hex loses the damage, the live game's does not (the
    hook then declares nothing); the clone carries the mode."""
    board = _town({TARGET_HEX: (90, 2, 4, 0)})
    face = board.neighbor_table[3][2].index(TARGET_HEX)
    g = _bldg_setup("Hunchback HBK-4G", "Hunchback HBK-4G", board, (3, 2, 0, face),
                    (3, 3, 0, 0), mode="princess")
    g.princess_physical = False
    seen = {}

    def hook(game, phase):
        kick = next(o for o in phase.options if o["building"] and o["attack_type"] == "kick")
        c = game.clone(1)
        assert c.rl_physical == "princess"
        c.resolve_physical_phase(phase, kick)
        seen["clone"] = c.board._bldg_cf[3][3]
        seen["live"] = game.board._bldg_cf[3][3]
        return None
    g.rl_physical_policy = hook
    g._resolve_physical([{}], {})
    assert seen == {"clone": 80, "live": 90}
    assert g.board._bldg_cf[3][3] == 90


# -- config and env plumbing ----------------------------------------------------------

def test_config_field_validation_and_legacy_default(tmp_path):
    assert MegaMekConfig().rl_physical == "none"
    assert MegaMekConfig(rl_physical="princess").rl_physical == "princess"
    with pytest.raises(ValueError):
        MegaMekConfig(rl_physical="learned")
    with pytest.raises(ValueError):
        MegaMekConfig(backend="java", rl_physical="princess")
    saved = MegaMekConfig(rl_physical="princess")
    path = tmp_path / "c.yaml"
    saved.save(path)
    assert MegaMekConfig.load(path).rl_physical == "princess"
    import dataclasses
    old = dataclasses.asdict(MegaMekConfig())
    old.pop("rl_physical")
    assert MegaMekConfig.from_saved(old).rl_physical == "none"


def test_env_passes_the_switch_to_the_game():
    from megamek_gym.sim.env import MegaMekSimEnv
    for mode in ("none", "princess"):
        env = MegaMekSimEnv(config=MegaMekConfig(rl_unit=JENNER, opponent_unit=JENNER,
                                                 rl_physical=mode))
        assert env._game.rl_physical == mode
        env.close()
