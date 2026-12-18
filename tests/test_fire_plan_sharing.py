"""``firing.best_firing_plan`` shares work between the torso facings and arm
flips of one call -- each weapon's arc-free shot (``_make_base_shot``,
``compute_to_hit(check_arc=False)``) and the heat search's result per strike
(``plan_memo``) -- and must give exactly what the per-facing search gave before.

Covers, on states of random-action games (Jenner JR7-D, the arm-flipping jumper whose
known-reply block made the change worth it; Hunchback, Trebuchet with ammunition,
Preta with double heat sinks; four boards, the attacker ghosted at every
representative destination of the decision with its move's movement state, both
directions, and on the boards with water / buildings into them: standing in depth 1 and
2, prone in depth 1, both units in the water, on a roof and inside, both inside one
building; floors on those states' counts): ``compute_to_hit(check_arc=False)`` is the number every committed
facing / flip in arc gets (None out of arc); ``best_firing_plan`` equals the old
per-facing search (the earlier ``_best_plan_for_facing`` / ``_make_shot``, kept
below as the reference with the earlier arc test inlined, so it shares no arc code
with the search under test) field for field, utility bit for bit; and the
``known_reply_channels`` planes of every decision equal the planes computed with the
reference plan search patched in. A seeded-error control shows the comparison bites.
Entry: docs/experiments/2026-12-18-jenner-known-reply-cost.md.
"""

from __future__ import annotations

import copy
from collections import Counter

import numpy as np
import pytest

from megamek_gym.config import MegaMekConfig
from megamek_gym.reward import in_firing_arc_with_twist
from megamek_gym.sim import firing
from megamek_gym.sim.breach import WET
from megamek_gym.sim.env import MegaMekSimEnv
from megamek_gym.sim.firing import (
    _criticals_and_kill, _Shot, ammo_conservation_threshold, can_flip_arms, cluster_hits,
    compute_to_hit, conservation_shots, to_hit_probability, weapon_damage_at_range)
from megamek_gym.sim.unit import Location
from megamek_gym.sim.pred_reply import compute_known_replies
from megamek_gym.sim.reply import _ghost, representative_moves

WOODLAND = "Map Set 6/16x17 Woodland"
BF2 = "Map Set 6/16x17 BattleForce 2"
DESERT = "Map Set 3/16x17 Desert Mountain 2"
DOWNTOWN = "Map Set 6/16x17 City (Downtown)"
CASES = [
    ("Jenner JR7-D", "Jenner JR7-D", WOODLAND, 1),
    ("Jenner JR7-D", "Hunchback HBK-4G", BF2, 2),
    ("Hunchback HBK-4G", "Hunchback HBK-4G", WOODLAND, 3),
    ("Trebuchet TBT-5S", "Jenner JR7-D", DESERT, 4),
    ("Preta C-PRT-O Invictus", "Hunchback HBK-4G", BF2, 5),
    ("Jenner JR7-D", "Hunchback HBK-4G", DOWNTOWN, 6),
]

#: Floors on the pairs of ``test_shared_plan_equals_per_facing_search`` in states
#: where a value the plan search shares could differ (``_state_counts``), so the
#: coverage cannot vanish silently: about half of what each case had on 2026-12-18
#: (the smallest case's count in brackets). Boards with water (BF2, Downtown) add the
#: RL unit ghosted into the water (``_water_ghosts``), Downtown into its buildings
#: (``_building_pairs``).
FLOORS = {"attacker prone": 20, "target prone": 20, "arm destroyed": 1}   # [44, 44, 4]
WATER_FLOORS = {"submerged weapon": 40, "fired, submerged weapon": 25,     # [85, 56]
                "legs only wet": 30, "target in water": 15}                # [72, 36]
BUILDING_FLOORS = {"target in building": 80, "fired, target in building": 40,  # [179, 82]
                   "same building": 40, "fired, same building": 30}            # [88, 66]


# ------------------------------------------- the earlier per-facing search (reference)
#
# Independent of the code under test: the arc test is the pre-change one, inlined
# (``compute_to_hit``'s committed-twist branch and ``_in_weapon_arc`` at 4e0e96f5), not
# ``_committed_arc_ok``; and the to-hit number comes from ``compute_to_hit``'s other
# arc branch (``twisted_facing=None``: what the unit could do), which reads neither
# ``_committed_arc_ok`` nor ``check_arc``. Every facing the plan search tries is within
# the unit's twist (a prone unit's: none) and a flip is tried only when it can flip,
# so a weapon in the committed arc is in that branch's arc, and every modifier after
# the arc test is the same: the number is the one the committed call gave.

def _ref_arc_ok(attacker, weapon, bearing, facing, flipped):
    loc = weapon.location
    arc_facing = attacker.facing if loc in (Location.RL, Location.LL) else facing
    if flipped and loc in (Location.RA, Location.LA):
        return 120 < (round(bearing) - arc_facing * 60) % 360 < 240
    return in_firing_arc_with_twist(arc_facing, int(loc), bearing, max_twist=0)


def _ref_make_shot(attacker, target, wi, board, los_table, facing, flipped, dist, direction):
    w = attacker.template.weapons[wi]
    bearing = board.hex_bearing(attacker.x, attacker.y, target.x, target.y)
    if not _ref_arc_ok(attacker, w, bearing, facing, flipped):
        return None
    tn = compute_to_hit(attacker, target, w, board, los_table)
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


def _water_ghosts(unit, board, opp):
    """``unit`` ghosted into the board's water (the first three hexes of each depth),
    facing ``opp``: standing (depth 1: legs wet; 2+: every location wet, arm and
    torso weapons submerged) and, in depth 1, prone (every location wet). The
    exposure is written as ``breach.set_locations_exposure`` would, without its
    breach checks (a ghost's state stays the unit's)."""
    per_depth = {}
    for x in range(board.width):
        for y in range(board.height):
            d = board.water_depth(x, y)
            if d > 0 and not board.on_bridge_deck(x, y) and (x, y) != (opp.x, opp.y):
                per_depth.setdefault(d, [])
                if len(per_depth[d]) < 3:
                    per_depth[d].append((x, y))
    for d, hexes in sorted(per_depth.items()):
        for x, y in hexes:
            facing = round(board.hex_bearing(x, y, opp.x, opp.y) / 60) % 6
            for prone in ((False, True) if d == 1 else (False,)):
                g = _ghost(unit, x, y, facing, None)
                g.prone = prone
                if d == 1 and not prone:
                    g.loc_status = [WET if loc in (Location.RL, Location.LL) else 0
                                    for loc in Location]
                else:
                    g.loc_status = [WET] * len(Location)
                yield g


def _building_pairs(rl, opp, board):
    """Ghost pairs in buildings, both ways: the RL unit in a hex of each of the first
    buildings, on the roof and inside on the ground floor, against the enemy where it
    stands; and the two units inside two hexes of one building
    (``firing.in_same_building``)."""
    def inside(g):
        g.elevation, g.elevation_at = 0, (g.x, g.y)
        return g

    groups = {}
    for x in range(board.width):
        for y in range(board.height):
            if board.has_building(x, y) and (x, y) != (opp.x, opp.y):
                groups.setdefault(board._bldg_group[x][y], []).append((x, y))
    for hexes in list(groups.values())[:4]:
        (x, y), rest = hexes[0], hexes[1:]
        facing = round(board.hex_bearing(x, y, opp.x, opp.y) / 60) % 6
        for g in (_ghost(rl, x, y, facing, None), inside(_ghost(rl, x, y, facing, None))):
            yield g, opp
            yield opp, g
        if rest:
            ox, oy = rest[-1]
            g = inside(_ghost(rl, x, y, facing, None))
            e = inside(_ghost(opp, ox, oy, (facing + 3) % 6, None))
            yield g, e
            yield e, g


def _pairs(game, legal_moves, stride=1, water=False):
    """(attacker, target) ghost pairs: the RL unit at each representative destination
    (its move's movement state) against the enemy where it stands, both ways; with
    ``water``, also the RL unit ghosted into the board's water (``_water_ghosts``)
    and into its buildings (``_building_pairs``)."""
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
    if water:
        board = game.board
        mine = list(_water_ghosts(rl, board, opp))
        for g in mine:
            yield g, opp
            yield opp, g
        # both in the water (a submerged weapon has a line only to a unit in the water)
        for e in _water_ghosts(opp, board, rl):
            for g in mine:
                if (g.x, g.y) != (e.x, e.y) and board.hex_distance(g.x, g.y, e.x, e.y) <= 4:
                    g2 = copy.copy(g)
                    g2.facing = round(board.hex_bearing(g.x, g.y, e.x, e.y) / 60) % 6
                    yield g2, e
                    yield e, g2
        if game.board.has_any_building:
            yield from _building_pairs(rl, opp, game.board)
    yield rl, opp
    yield opp, rl


def _state_counts(a, t, board, fired, counts):
    """Tally the pair's states in which a shared value could differ (and, for the
    water and building states, those in which the plan fires)."""
    counts["attacker prone"] += bool(a.prone)
    counts["arm destroyed"] += bool(a.loc_destroyed[Location.RA] or a.loc_destroyed[Location.LA])
    counts["target prone"] += bool(t.prone)
    states = {
        "submerged weapon": any(firing.weapon_submerged(a, w) for w in a.template.weapons),
        "legs only wet": bool(a.loc_status) and a.loc_status[Location.CT] != WET and any(
            a.loc_status[loc] == WET for loc in (Location.RL, Location.LL)),
        "target in water": firing.water_partial_cover(t, board),
        "target in building": board.has_building(t.x, t.y),
        "same building": board.has_any_building and firing.in_same_building(a, t, board),
    }
    for k, v in states.items():
        counts[k] += bool(v)
        counts["fired, " + k] += bool(v) and fired


@pytest.mark.parametrize("rl,opp,board,seed", CASES)
def test_shared_plan_equals_per_facing_search(rl, opp, board, seed):
    mp = pytest.MonkeyPatch()
    plans = fired = 0
    counts = Counter()
    water = board in (BF2, DOWNTOWN)
    for n, env in enumerate(_decisions(rl, opp, board, seed)):
        game = env._game
        for a, t in _pairs(game, _legal_moves(env), stride=2, water=water and n % 2 == 0):
            got = firing.best_firing_plan(a, t, game.board, game.los_table)
            want = _reference_plan(mp, a, t, game.board, game.los_table)
            assert got == want, (rl, opp, board, (a.x, a.y, a.facing), (t.x, t.y))
            plans += 1
            fired += bool(got.weapons)
            _state_counts(a, t, game.board, bool(got.weapons), counts)
    assert plans > 300 and fired > 50, (plans, fired)
    floors = dict(FLOORS)
    if water:
        floors.update(WATER_FLOORS)
    if board == DOWNTOWN:
        floors.update(BUILDING_FLOORS)
    short = {k: (counts[k], f) for k, f in floors.items() if counts[k] < f}
    assert not short, (short, dict(counts))


@pytest.mark.parametrize("rl,opp,board,seed", CASES[:3] + CASES[5:])
def test_arc_free_to_hit_is_every_facing_in_arc(rl, opp, board, seed):
    checked = 0
    water = board in (BF2, DOWNTOWN)
    for n, env in enumerate(_decisions(rl, opp, board, seed, games=2)):
        game = env._game
        for a, t in _pairs(game, _legal_moves(env), stride=3, water=water and n % 4 == 0):
            bearing = game.board.hex_bearing(a.x, a.y, t.x, t.y)
            for w in a.template.weapons:
                base = compute_to_hit(a, t, w, game.board, game.los_table, check_arc=False)
                for facing in range(6):
                    for flipped in (False, True):
                        tn = compute_to_hit(a, t, w, game.board, game.los_table,
                                            twisted_facing=facing, arms_flipped=flipped)
                        arc = _ref_arc_ok(a, w, bearing, facing, flipped)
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
