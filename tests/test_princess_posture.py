"""Princess's combat posture (``princess_posture``; upstream ``PostureResolver``, T-330).

The resolver's rule against hand-built histories (Java's thresholds,
hysteresis, window, first reading, no enemy, new game), the centroid's
rounding, the aggression gate of the score, and the game wiring: resolved at
her first ranking of a round, carried by ``Game.clone``, emptied by
``Game.reset``, previewed (never committed) by the reply oracle. Java's
answers on real games: ``tests/test_princess_rank_terms.py``
(``test_posture_replay``: every stored decision of both fixtures).
"""
from __future__ import annotations

import random

import pytest

from megamek_gym.sim import princess
from megamek_gym.sim.board import BOARD
from megamek_gym.sim.game import Game
from megamek_gym.sim.princess_physical import princess_view
from megamek_gym.sim.princess_posture import (
    ATTACK, DEFEND, PostureResolver, centroid, mean_enemy_distance,
)


def _feed(readings, start=None):
    """A resolver fed ``(round, own, enemies)`` in order; the answers."""
    r = start or PostureResolver()
    return r, [r.resolve(rnd, own, enemies, BOARD) for rnd, own, enemies in readings]


def _at(dist):
    """Her unit at (8, 0), the enemy *dist* hexes south on the same column."""
    return [(8, 0)], [(8, dist)]


class TestResolver:
    def test_first_reading_attacks(self):
        r, out = _feed([(1, *_at(15))])
        assert out == [ATTACK] and r.history == {1: 15.0} and r.resolved_round == 1

    def test_closing_at_half_a_hex_a_round_defends(self):
        _, out = _feed([(1, *_at(10)), (2, *_at(9))])
        assert out == [ATTACK, DEFEND]    # 1.0 / round
        _, out = _feed([(1, *_at(10)), (3, *_at(9))])
        assert out == [ATTACK, DEFEND]    # baseline round 1: 1 / 2 = 0.5, >= 0.5

    def test_below_half_attacks(self):
        _, out = _feed([(1, *_at(10)), (4, *_at(9))])
        assert out == [ATTACK, ATTACK]    # 1 / 3 < 0.5

    def test_baseline_is_the_earliest_round_of_the_window(self):
        # round 4 defends; round 5: window 2..4, baseline 2 (10), not 4 (5):
        # (10 - 9) / 3 = 0.333 > 0.1 holds DEFEND (from round 4: -4, ATTACK)
        _, out = _feed([(1, *_at(14)), (2, *_at(10)), (4, *_at(5)), (5, *_at(9))])
        assert out == [ATTACK, DEFEND, DEFEND, DEFEND]
        r, _ = _feed([(1, *_at(14)), (2, *_at(10)), (4, *_at(5)), (5, *_at(9))])
        assert r.history == {2: 10.0, 4: 5.0, 5: 9.0}     # round 1 < 5 - 3 dropped

    def test_no_reading_in_the_window_is_a_first_reading(self):
        # DEFEND in round 2, then nothing until round 6: no baseline in 3..5
        r, out = _feed([(1, *_at(10)), (2, *_at(8)), (6, *_at(2))])
        assert out == [ATTACK, DEFEND, ATTACK]
        assert r.history == {6: 2.0}

    def test_hysteresis_holds_defend_above_a_tenth(self):
        # DEFEND entered; then closing 0.25 / round (< 0.5, > 0.1): holds
        _, out = _feed([(1, *_at(12)), (2, *_at(10)), (3, *_at(10)), (4, *_at(10)), (5, *_at(10))])
        # round 2: 2.0; round 3: (12 - 10) / 2 = 1.0; round 4: (12 - 10) / 3 = 0.667;
        # round 5: baseline round 2, (10 - 10) / 3 = 0
        assert out == [ATTACK, DEFEND, DEFEND, DEFEND, ATTACK]
        r = PostureResolver()
        r.history, r.resolved_round, r.posture = {1: 10.0}, 1, DEFEND
        assert r.preview(5, *_at(10 - 1), BOARD) == ATTACK          # no reading at 2..4
        r.history = {2: 10.0}
        assert r.preview(5, *_at(10), BOARD) == ATTACK              # 0.0 <= 0.1
        r.history = {4: 10.0}
        assert r.preview(5, *_at(9), BOARD) == DEFEND               # 1.0 > 0.1
        r.history = {2: 10.0}
        # (10 - 9) / 3 = 0.333: from ATTACK no (< 0.5), from DEFEND yes (> 0.1)
        assert r.preview(5, *_at(9), BOARD) == DEFEND
        r.posture = ATTACK
        assert r.preview(5, *_at(9), BOARD) == ATTACK

    def test_thresholds_at_equality(self):
        """Entry at >= 0.5, exit at <= 0.1 (``closingPerRound > 0.1`` holds)."""
        def at(posture, baseline, mean):
            r = PostureResolver()
            r.history, r.resolved_round, r.posture = {4: baseline}, 4, posture
            return r._resolve_auto(5, mean)
        assert at(ATTACK, 0.5, 0.0) == DEFEND
        assert at(ATTACK, 0.25, 0.0) == ATTACK
        assert at(DEFEND, 0.1, 0.0) == ATTACK
        assert at(DEFEND, 0.25, 0.0) == DEFEND
        # a fractional mean (two enemies): 10.5 -> 10.0 over 3 rounds, 0.167
        r = PostureResolver()
        r.history, r.resolved_round, r.posture = {2: 10.5}, 2, DEFEND
        assert r.preview(5, [(8, 0)], [(8, 10), (8, 10)], BOARD) == DEFEND

    def test_cached_per_round(self):
        r, out = _feed([(1, *_at(10)), (2, *_at(8)), (2, *_at(15))])
        assert out == [ATTACK, DEFEND, DEFEND] and r.history == {1: 10.0, 2: 8.0}

    def test_no_enemy_attacks_and_keeps_the_history(self):
        r, out = _feed([(1, *_at(10)), (2, *_at(8)), (3, [(8, 0)], [])])
        assert out == [ATTACK, DEFEND, ATTACK]
        assert r.history == {1: 10.0, 2: 8.0} and r.resolved_round == 3

    def test_round_going_backwards_is_a_new_game(self):
        r, _ = _feed([(1, *_at(10)), (2, *_at(8))])
        assert r.posture == DEFEND
        assert r.resolve(1, *_at(8), BOARD) == ATTACK
        assert r.history == {1: 8.0}

    def test_preview_commits_nothing(self):
        r, _ = _feed([(1, *_at(10))])
        before = r.copy()
        assert r.preview(2, *_at(8), BOARD) == DEFEND
        assert r == before

    def test_copy_is_independent(self):
        r, _ = _feed([(1, *_at(10))])
        c = r.copy()
        c.resolve(2, *_at(8), BOARD)
        assert r.history == {1: 10.0} and r.posture == ATTACK and c.posture == DEFEND


class TestCentroid:
    def test_java_rounding(self):
        """``Math.round((float) total / n)``: half up, not Python's half even."""
        assert centroid([]) is None
        assert centroid([(2, 3)]) == (2, 3)
        assert centroid([(2, 0), (3, 1)]) == (3, 1)          # 2.5 -> 3, 0.5 -> 1
        assert centroid([(4, 0), (5, 0)]) == (5, 0)          # 4.5 -> 5
        assert centroid([(0, 0), (1, 1), (1, 2)]) == (1, 1)  # 0.667 -> 1, 1.0
        assert centroid([(0, 0), (0, 0), (1, 1)]) == (0, 0)  # 0.333 -> 0

    def test_mean_over_the_enemies(self):
        assert mean_enemy_distance([(8, 0)], [(8, 3), (8, 4)], BOARD) == 3.5
        assert mean_enemy_distance([], [(8, 3)], BOARD) is None
        assert mean_enemy_distance([(8, 0)], [], BOARD) is None


class TestAggressionGate:
    """``calculateAggressionMod`` under DEFEND: 0 while her CURRENT distance
    to the enemy is at most 15, whatever the path's (BasicPathRanker.java:1096)."""

    def _parts(self, her_xy, enemy_xy, dest, defend):
        g = Game(rl_unit_name="Hunchback HBK-4G", opponent_unit_names="Hunchback HBK-4G",
                 rng=random.Random(0))
        g.reset(seed=0)
        opp, rl = g.opp_unit, g.rl_unit
        opp.x, opp.y = her_xy
        rl.x, rl.y = enemy_xy
        move = {"dest_x": dest[0], "dest_y": dest[1], "facing": 0, "mp_used": 1,
                "hexes_moved": 1, "success_probability": 1.0}
        parts: dict = {}
        princess.score_move_parts(move, princess_view(opp), princess_view(rl), g.board,
                                  g.board_hexes, g.los_table, True, None, set(), None,
                                  parts=parts, defend=defend)
        return parts

    @pytest.mark.parametrize("dist,zero", [(15, True), (16, False)])
    def test_contact_range(self, dist, zero):
        p = self._parts((8, 0), (8, dist), (8, 1), defend=True)
        assert p["rlCurDist"] == float(dist) and p["combatPosture"] == 1.0
        assert p["aggressionMod"] == (0.0 if zero else (dist - 1) * 2.5)

    def test_attack_keeps_the_term(self):
        p = self._parts((8, 0), (8, 5), (8, 1), defend=False)
        assert p["combatPosture"] == 0.0 and p["aggressionMod"] == 4 * 2.5

    def test_reads_her_current_hex_not_the_paths(self):
        # she stands 16 away; the path ends 14 away: the term stands
        p = self._parts((8, 0), (8, 16), (8, 2), defend=True)
        assert p["aggressionMod"] == 14 * 2.5


def _play_until(game, rng, cond, max_steps=200):
    obs = None
    for _ in range(max_steps):
        if game.terminated or game.truncated:
            return False
        if cond(game):
            return True
        obs = game.step(rng.randrange(max(1, len(game._cached_rl_moves))))
        if obs.get("terminated") or obs.get("truncated"):
            return False
    return False


def _defend_state(seeds=range(40)):
    """A seeded mid-game state at an RL decision in a round the RL unit moves
    first, after a DEFEND round: (game, seed)."""
    for seed in seeds:
        g = Game(rl_unit_name="Hunchback HBK-4G", opponent_unit_names="Hunchback HBK-4G",
                 rng=random.Random(seed))
        g.reset(seed=seed)
        rng = random.Random(seed + 100)
        if _play_until(g, rng, lambda g: (g.rl_moves_first and g.princess_posture.posture == DEFEND
                                          and g.princess_posture.resolved_round == g.round - 1)):
            return g, seed
    raise AssertionError("no DEFEND state in the seeds")


class TestGameWiring:
    def test_reset_starts_empty(self):
        g, _ = _defend_state()
        assert g.princess_posture.history
        g.reset(seed=1)
        fresh = PostureResolver()
        # reset runs to the RL unit's first decision: at most her round-1 ranking
        assert g.princess_posture.history in ({}, {1: g.princess_posture.history.get(1)})
        assert g.princess_posture.resolved_round in (-1, 1)
        assert g.princess_posture.posture == ATTACK
        g2 = Game(rl_unit_name="Hunchback HBK-4G", opponent_unit_names="Hunchback HBK-4G")
        assert g2.princess_posture == fresh

    def test_resolved_at_her_first_ranking_on_the_positions_then(self, monkeypatch):
        """Every resolution reads her units' and the enemy's hexes as they
        stand when she ranks; replayed through a fresh resolver they give the
        game's state; the round log records the posture each move ranked under."""
        seen = []
        real = PostureResolver.resolve

        def spy(self, rnd, own, enemies, board):
            if rnd != self.resolved_round:
                seen.append((rnd, list(own), list(enemies)))
            return real(self, rnd, own, enemies, board)
        monkeypatch.setattr(PostureResolver, "resolve", spy)
        g = Game(rl_unit_name="Hunchback HBK-4G", opponent_unit_names="Hunchback HBK-4G",
                 rng=random.Random(3))
        g.reset(seed=3)
        _play_until(g, random.Random(7), lambda g: g.round >= 12)
        monkeypatch.setattr(PostureResolver, "resolve", real)
        assert [s[0] for s in seen] == sorted({s[0] for s in seen})        # once per round
        replay, _ = _feed(seen)
        assert replay == g.princess_posture
        logged = [mv.get("princess_defend") for e in g.round_log for mv in e["opp_movements"] if mv]
        assert set(logged) <= {True, False} and len(logged) >= 8

    def test_clone_carries_the_posture_and_ranks_the_same(self):
        g, seed = _defend_state()
        c = g.clone(seed + 1)
        assert c.princess_posture == g.princess_posture
        assert c.princess_posture is not g.princess_posture
        rl = g.rl_unit
        # the same answer for her ranking after the RL unit's move, wherever it goes
        for m in g._cached_rl_moves:
            xy = (m["dest_x"], m["dest_y"])
            assert c.princess_defends_preview(xy) == g.princess_defends_preview(xy)
        # her move this round (after the RL unit's, before any die) is the same
        a = next(i for i, m in enumerate(g._cached_rl_moves) if (m["dest_x"], m["dest_y"]) == (rl.x, rl.y))
        g.step(a)
        c.step(a)
        assert c.round_log[-1]["opp_movements"] == g.round_log[-1]["opp_movements"]
        # the next round is open in both; her posture for it is resolved at
        # her first ranking, which the clone's own initiative die may have
        # brought before the original's: resolve it in both (the same hexes)
        assert c.round == g.round
        assert c.princess_defends() == g.princess_defends()
        assert c.princess_posture == g.princess_posture
        c.princess_posture.history[99] = 1.0
        assert 99 not in g.princess_posture.history

    def test_a_clone_without_the_history_would_rank_otherwise(self):
        """Why the clone must carry it: on the DEFEND state some RL move
        leaves her defending this round, while a fresh resolver reads every
        one as a first reading (ATTACK)."""
        g, _ = _defend_state()
        fresh = PostureResolver()
        own, _ = g._princess_positions()
        hexes = {(m["dest_x"], m["dest_y"]) for m in g._cached_rl_moves}
        assert any(g.princess_defends_preview(xy) for xy in hexes)
        assert not any(fresh.preview(g.round, own, [xy], g.board) == DEFEND for xy in hexes)

    def test_reply_oracle_commits_nothing(self):
        from megamek_gym.sim.reply import predict_replies
        g, _ = _defend_state()
        before = g.princess_posture.copy()
        predict_replies(g, g._cached_rl_moves)
        assert g.princess_posture == before
