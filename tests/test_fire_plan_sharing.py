"""``firing.best_firing_plan`` shares work between the torso facings and arm
flips of one call -- each weapon's arc-free shot (``_make_base_shot``,
``compute_to_hit(check_arc=False)``) and the heat search's result per strike
(``plan_memo``) -- and must give exactly what the per-facing search gave before.

Covers, on states of random-action games (Jenner JR7-D, the arm-flipping jumper whose
known-reply block made the change worth it; Hunchback, Trebuchet with ammunition,
Preta with double heat sinks; three boards, the attacker ghosted at every
representative destination of the decision with its move's movement state, both
directions): ``compute_to_hit(check_arc=False)`` is the number every committed
facing / flip in arc gets (None out of arc); ``best_firing_plan`` equals the old
per-facing search (the earlier ``_best_plan_for_facing`` / ``_make_shot``, kept
below as the reference) field for field, utility bit for bit; and the
``known_reply_channels`` planes of every decision equal the planes computed with the
reference plan search patched in. A seeded-error control shows the comparison bites.
Entry: docs/experiments/2026-12-18-jenner-known-reply-cost.md.
"""

from __future__ import annotations

import numpy as np
import pytest

from megamek_gym.config import MegaMekConfig
from megamek_gym.sim import firing
from megamek_gym.sim.env import MegaMekSimEnv
from megamek_gym.sim.firing import (
    _committed_arc_ok, _criticals_and_kill, _Shot, ammo_conservation_threshold, can_flip_arms,
    cluster_hits, compute_to_hit, conservation_shots, to_hit_probability, weapon_damage_at_range)
from megamek_gym.sim.pred_reply import compute_known_replies
from megamek_gym.sim.reply import _ghost, representative_moves

WOODLAND = "Map Set 6/16x17 Woodland"
BF2 = "Map Set 6/16x17 BattleForce 2"
DESERT = "Map Set 3/16x17 Desert Mountain 2"
CASES = [
    ("Jenner JR7-D", "Jenner JR7-D", WOODLAND, 1),
    ("Jenner JR7-D", "Hunchback HBK-4G", BF2, 2),
    ("Hunchback HBK-4G", "Hunchback HBK-4G", WOODLAND, 3),
    ("Trebuchet TBT-5S", "Jenner JR7-D", DESERT, 4),
    ("Preta C-PRT-O Invictus", "Hunchback HBK-4G", BF2, 5),
]


# ------------------------------------------- the earlier per-facing search (reference)

def _ref_make_shot(attacker, target, wi, board, los_table, facing, flipped, dist, direction):
    w = attacker.template.weapons[wi]
    tn = compute_to_hit(attacker, target, w, board, los_table,
                        twisted_facing=facing, arms_flipped=flipped)
    if tn is None:
        return None
    prob = to_hit_probability(tn)
    if prob <= ammo_conservation_threshold(conservation_shots(attacker, wi)):
        return None
    if w.is_cluster:
        damage = float(cluster_hits(7, w.cluster_size))
    else:
        damage = float(weapon_damage_at_range(w, dist))
    if prob * damage <= 0.0:
        return None
    criticals, kill = _criticals_and_kill(target, damage, prob, direction)
    return _Shot(wi, w.heat, prob, damage, criticals, kill, tn)


def _ref_best_plan_for_facing(attacker, target, board, los_table, facing, tolerance,
                              potential_mult, target_hp, dist, direction,
                              bearing=None, base_shots=None, plan_memo=None):
    def util(shots):
        return firing._plan_utility(shots, tolerance, potential_mult, target_hp)

    def full_plan(flipped):
        shots = []
        for wi in attacker.template.weapon_fire_order:
            w = attacker.template.weapons[wi]
            if (attacker.weapon_destroyed[wi] or attacker.loc_destroyed[w.location]
                    or attacker.weapon_breached(wi) or not attacker.has_ammo_for(wi)):
                continue
            shot = _ref_make_shot(attacker, target, wi, board, los_table, facing, flipped,
                                  dist, direction)
            if shot is not None:
                shots.append(shot)
        return shots

    alpha, flip = full_plan(False), False
    if can_flip_arms(attacker):
        beta = full_plan(True)
        if util(beta) > util(alpha):
            alpha, flip = beta, True
    max_heat = max(0, sum(s.heat for s in alpha))
    zero = [s for s in alpha if s.heat == 0]
    best = [(zero, frozenset(s.weapon for s in zero), flip, util(zero))]
    nonzero = [s for s in alpha if s.heat != 0]
    for level in range(1, max_heat + 1):
        cur, cur_set, _, cur_util = best[level - 1]
        cur_flip = False
        for shot in nonzero:
            left = level - shot.heat
            if left < 0 or shot.weapon in best[left][1]:
                continue
            test = best[left][0] + [shot]
            test_util = util(test)
            if test_util > cur_util:
                cur, cur_set, cur_flip, cur_util = (
                    test, best[left][1] | {shot.weapon}, flip, test_util)
        best.append((cur, cur_set, cur_flip, cur_util))
    chosen, chosen_flip, chosen_util = [], False, util([])
    for shots, _, plan_flip, u in best:
        if chosen_util < u:
            chosen, chosen_flip, chosen_util = shots, plan_flip, u
    return chosen, chosen_flip, chosen_util


def _reference_plan(monkeypatch_ctx, attacker, target, board, los):
    with monkeypatch_ctx.context() as m:
        m.setattr(firing, "_best_plan_for_facing", _ref_best_plan_for_facing)
        return firing.best_firing_plan(attacker, target, board, los)


# ------------------------------------------------------------------ played states

def _env(rl, opp, board, known=True):
    cfg = MegaMekConfig(backend="sim", rl_unit=rl, opponent_unit=[opp], board=board,
                        randomize_start=True, max_game_rounds=20, max_bv_ratio=0,
                        enemy_reach_channels=True, known_reply_channels=known)
    cfg.megamek_dir = "../megamek"
    return MegaMekSimEnv(config=cfg)


def _legal_moves(env):
    return env._last_raw_obs.get("legal_moves", [])


def _decisions(rl, opp, board, seed, games=3):
    env = _env(rl, opp, board)
    rng = np.random.default_rng(seed)
    for g in range(games):
        env.reset(seed=seed * 100 + g)
        done = False
        while not done:
            yield env
            m = env.action_masks()
            dests = np.where(m["dest_mask"])[0]
            d = int(rng.choice(dests)) if len(dests) else 0
            fs = np.where(m["facing_mask"][d])[0]
            f = int(rng.choice(fs)) if len(fs) else 0
            _, _, term, trunc, _ = env.step(np.array([d, f]))
            done = term or trunc


def _pairs(game, legal_moves, stride=1):
    """(attacker, target) ghost pairs: the RL unit at each representative destination
    (its move's movement state) against the enemy where it stands, both ways."""
    rl, opp = game.rl_unit, game.opp_unit
    if opp.destroyed or not opp.deployed or rl.destroyed:
        return
    reps = representative_moves(legal_moves, game.board, opp.x, opp.y)
    for i, ((hx, hy), mv) in enumerate(sorted(reps.items())):
        if i % stride:
            continue
        g = _ghost(rl, hx, hy, mv["facing"], mv)
        yield g, opp
        yield opp, g
    yield rl, opp
    yield opp, rl


@pytest.mark.parametrize("rl,opp,board,seed", CASES)
def test_shared_plan_equals_per_facing_search(rl, opp, board, seed):
    mp = pytest.MonkeyPatch()
    plans = fired = 0
    for env in _decisions(rl, opp, board, seed):
        game = env._game
        for a, t in _pairs(game, _legal_moves(env), stride=2):
            got = firing.best_firing_plan(a, t, game.board, game.los_table)
            want = _reference_plan(mp, a, t, game.board, game.los_table)
            assert got == want, (rl, opp, board, (a.x, a.y, a.facing), (t.x, t.y))
            plans += 1
            fired += bool(got.weapons)
    assert plans > 300 and fired > 50, (plans, fired)


@pytest.mark.parametrize("rl,opp,board,seed", CASES[:3])
def test_arc_free_to_hit_is_every_facing_in_arc(rl, opp, board, seed):
    checked = 0
    for env in _decisions(rl, opp, board, seed, games=2):
        game = env._game
        for a, t in _pairs(game, _legal_moves(env), stride=3):
            bearing = game.board.hex_bearing(a.x, a.y, t.x, t.y)
            for w in a.template.weapons:
                base = compute_to_hit(a, t, w, game.board, game.los_table, check_arc=False)
                for facing in range(6):
                    for flipped in (False, True):
                        tn = compute_to_hit(a, t, w, game.board, game.los_table,
                                            twisted_facing=facing, arms_flipped=flipped)
                        arc = _committed_arc_ok(a, w, bearing, facing, flipped)
                        assert tn == (base if arc else None)
                        checked += tn is not None
    assert checked > 1000, checked


@pytest.mark.parametrize("rl,opp,board,seed", [CASES[0], CASES[1]])
def test_known_reply_planes_unchanged(rl, opp, board, seed):
    """The known-reply block of every decision with the shared search equals the block
    computed with the reference search patched in (exact)."""
    mp = pytest.MonkeyPatch()
    known = 0
    for env in _decisions(rl, opp, board, seed, games=4):
        game, legal = env._game, _legal_moves(env)
        got = compute_known_replies(game, legal, "zero", False)
        with mp.context() as m:
            m.setattr(firing, "_best_plan_for_facing", _ref_best_plan_for_facing)
            want = compute_known_replies(game, legal, "zero", False)
        assert got.keys() == want.keys()
        for k in got:
            assert got[k].channels() == want[k].channels(), k
        known += bool(got)
    assert known >= 10, known


def test_seeded_error_is_caught():
    """Control: a reference search that never flips the arms differs from the shared
    search on the Jenner's states, so the equality above is not vacuous."""
    mp = pytest.MonkeyPatch()
    differ = 0
    for env in _decisions(*CASES[0][:3], CASES[0][3], games=2):
        game = env._game
        for a, t in _pairs(game, _legal_moves(env), stride=2):
            got = firing.best_firing_plan(a, t, game.board, game.los_table)
            with mp.context() as m:
                m.setitem(_ref_best_plan_for_facing.__globals__, "can_flip_arms", lambda u: False)
                m.setattr(firing, "_best_plan_for_facing", _ref_best_plan_for_facing)
                want = firing.best_firing_plan(a, t, game.board, game.los_table)
            differ += got != want
    assert differ > 0
