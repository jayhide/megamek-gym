"""opponent_move_epsilon: randomized Princess moves as a robustness probe for opponent-specific features."""
import random

import pytest

from megamek_gym.config import MegaMekConfig
from megamek_gym.sim.env import MegaMekSimEnv
from megamek_gym.sim.game import Game
from megamek_gym.sim.princess import rank_moves, select_move
from megamek_gym.sim.princess_physical import princess_view


class TestConfig:
    def test_defaults_off(self):
        cfg = MegaMekConfig()
        assert cfg.opponent_move_epsilon == 0.0 and cfg.opponent_move_top_k == 0

    @pytest.mark.parametrize("bad", [-0.1, 1.5])
    def test_epsilon_range(self, bad):
        with pytest.raises(ValueError, match="opponent_move_epsilon"):
            MegaMekConfig(opponent_move_epsilon=bad)

    def test_top_k_non_negative_int(self):
        with pytest.raises(ValueError, match="opponent_move_top_k"):
            MegaMekConfig(opponent_move_top_k=-1)

    def test_sim_only(self):
        with pytest.raises(ValueError, match="backend='sim'"):
            MegaMekConfig(backend="java", opponent_move_epsilon=0.2)

    def test_yaml_roundtrip(self, tmp_path):
        cfg = MegaMekConfig(opponent_move_epsilon=0.25, opponent_move_top_k=5)
        cfg.save(tmp_path / "c.yaml")
        back = MegaMekConfig.load(tmp_path / "c.yaml")
        assert back.opponent_move_epsilon == 0.25 and back.opponent_move_top_k == 5


def _opp_moves(game):
    """Her own candidates, as the game ranks them (``Game._opponent_moves``)."""
    opp = game.opp_units[0]
    return opp, game._opponent_moves(opp, True)


def _legal(game, opp):
    from megamek_gym.sim.movement import enumerate_moves
    return enumerate_moves(opp, game.board, [game.rl_unit])


def _key(m):
    return (m["dest_x"], m["dest_y"], m["facing"], m["mp_used"], m["hexes_moved"],
            m.get("is_jump", False), tuple(m.get("path", ())))


def _ctx(game, opp):
    return dict(enemy_has_moved=True, friends_coords=None, enemy_reachable_hexes=set(),
                tie_break=game.princess_tie_break(opp))


class TestSelection:
    def test_rank_moves_best_first_matches_select_move(self):
        game = Game(rng=random.Random(1))
        game.reset(seed=1)
        opp, moves = _opp_moves(game)
        args = (moves, princess_view(opp), princess_view(game.rl_unit),
                game.board, game.board_hexes, game.los_table)
        ranked = rank_moves(*args)
        assert sorted(ranked) == list(range(len(moves)))
        assert ranked[0] == select_move(*args)

    def test_epsilon_zero_is_princess(self):
        game = Game(rng=random.Random(3))
        game.reset(seed=3)
        opp, moves = _opp_moves(game)
        expected = select_move(moves, princess_view(opp), princess_view(game.rl_unit),
                               game.board, game.board_hexes, game.los_table, **_ctx(game, opp))
        assert game._perturbed_opponent_move(opp, moves, True) is None
        assert game._select_opponent_move(opp, moves, rl_has_moved=True) == expected

    def test_epsilon_one_top_k_restricts_to_her_best_k_candidates(self):
        """top-k > 0: the k best-ranked of her own validated candidates."""
        game = Game(rng=random.Random(5), opponent_move_epsilon=1.0, opponent_move_top_k=3)
        game.reset(seed=5)
        opp, moves = _opp_moves(game)
        top3 = set(rank_moves(moves, princess_view(opp), princess_view(game.rl_unit),
                              game.board, game.board_hexes, game.los_table,
                              **_ctx(game, opp))[:3])
        picks = set()
        for _ in range(30):
            pool, i = game._perturbed_opponent_move(opp, moves, True)
            assert pool is moves
            picks.add(i)
        assert picks <= top3 and len(picks) > 1

    def test_epsilon_one_all_moves_draws_from_the_legal_list(self):
        """top-k 0: uniform over the opponent's whole RL-bridge legal-move list
        (as before Princess ranked her own paths), not over her candidates:
        the picks include moves that are no candidate of hers."""
        game = Game(rng=random.Random(7), opponent_move_epsilon=1.0)
        game.reset(seed=7)
        opp, moves = _opp_moves(game)
        legal = _legal(game, opp)
        assert len(legal) > len(moves)
        cand_keys = {_key(m) for m in moves}
        picked = []
        for _ in range(30):
            pool, i = game._perturbed_opponent_move(opp, moves, True)
            assert [_key(m) for m in pool] == [_key(m) for m in legal]
            picked.append(_key(pool[i]))
        assert len(set(picked)) > 3
        assert any(k not in cand_keys for k in picked)

    def test_legal_pool_leaves_out_teammate_hexes(self):
        game = Game(rng=random.Random(7), opponent_move_epsilon=1.0)
        game.reset(seed=7)
        opp, moves = _opp_moves(game)
        legal = _legal(game, opp)
        hexes = {(m["dest_x"], m["dest_y"]) for m in legal if (m["dest_x"], m["dest_y"]) != (opp.x, opp.y)}
        blocked = {sorted(hexes)[0]}
        pool, _ = game._perturbed_opponent_move(opp, moves, True, blocked)
        assert pool and not any((m["dest_x"], m["dest_y"]) in blocked for m in pool)
        assert len(pool) == sum((m["dest_x"], m["dest_y"]) not in blocked for m in legal)

    def test_the_game_executes_the_pick_from_its_own_list(self):
        """Whole games with epsilon 1, top-k 0: every opponent move is one of
        her legal moves (the executed list is the legal list)."""
        game = Game(rng=random.Random(2), opponent_move_epsilon=1.0)
        obs = game.reset(seed=2)
        seen = []
        orig = game._execute_move

        def spy(unit, moves, idx, enemy_xy=None):
            if unit is game.opp_unit:
                seen.append(([_key(m) for m in moves], [_key(m) for m in _legal(game, unit)]))
            return orig(unit, moves, idx, enemy_xy=enemy_xy)
        game._execute_move = spy
        for _ in range(4):
            if obs.get("terminated") or obs.get("truncated"):
                break
            obs = game.step(0)
        assert seen and all(a == b for a, b in seen)

    def test_seeded_and_reproducible(self):
        def run(seed, k):
            g = Game(rng=random.Random(seed), opponent_move_epsilon=0.5, opponent_move_top_k=k)
            g.reset(seed=seed)
            opp, moves = _opp_moves(g)
            out = []
            for _ in range(10):
                r = g._perturbed_opponent_move(opp, moves, True)
                out.append(None if r is None else _key(r[0][r[1]]))
            return out
        for k in (0, 4):
            assert run(11, k) == run(11, k)
            assert run(11, k) != run(12, k)
            assert None in run(11, k) and any(r is not None for r in run(11, k))


class TestEnvPassthrough:
    def test_config_reaches_game(self):
        cfg = MegaMekConfig(backend="sim", opponent_move_epsilon=0.3, opponent_move_top_k=2)
        env = MegaMekSimEnv(config=cfg)
        try:
            assert env._game.opponent_move_epsilon == 0.3
            assert env._game.opponent_move_top_k == 2
            env.reset(seed=1)
            obs, r, term, trunc, info = env.step(env.action_space.sample())
            assert obs is not None
        finally:
            env.close()

    def test_default_env_has_no_noise(self):
        env = MegaMekSimEnv()
        try:
            assert env._game.opponent_move_epsilon == 0.0
        finally:
            env.close()
