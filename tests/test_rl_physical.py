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

import random

import pytest

from megamek_gym.config import MegaMekConfig
from megamek_gym.sim import game_combat as gc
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


def test_facts_are_what_the_declaration_fixes():
    """Per option: side, each part's to-hit number, damage and hit table are the
    declared attack's (``declare_physical_attack``); P(hit) is the odds table's;
    ``can_hit`` = every part at 12 or less."""
    rng = random.Random(3)
    checked = 0
    for _ in range(150):
        a_name, b_name = rng.choice(UNITS), rng.choice(UNITS)
        p, q = _adjacent_pair(Game(rl_unit_name=a_name, opponent_unit_names=b_name), rng)
        g = _setup(a_name, b_name, p, q)
        for o in g.rl_physical_phase({}, [{}]).options:
            d = declare_physical_attack(g.rl_unit, g.opp_units[0], o, random.Random(0),
                                        board=g.board)
            assert d["side"] == o["side"]
            assert [{k: v for k, v in part.items() if k != "roll"} for part in d["parts"]] \
                == [{k: v for k, v in part.items() if k != "p_hit"} for part in o["parts"]]
            assert o["can_hit"] == all(part["tn"] <= 12 for part in o["parts"])
            assert o["target_roll_on_hit"] == o["attacker_roll_on_miss"] == (
                o["attack_type"] == "kick")
            tns = o["tn"] if isinstance(o["tn"], tuple) else (o["tn"],)
            assert sorted(tns) == sorted(part["tn"] for part in o["parts"])
            checked += 1
    assert checked > 100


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
    seeds = range(12)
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
            g.step(_toward(g))
            if len(seen) > n:
                post = g.round_log[-1]["phase_snapshots"]["post_physical"]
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
