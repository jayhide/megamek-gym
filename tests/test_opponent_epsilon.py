"""opponent_move_epsilon: randomized Princess moves as a robustness probe for opponent-specific features."""
import random

import pytest

from megamek_gym.config import MegaMekConfig
from megamek_gym.sim.env import MegaMekSimEnv
from megamek_gym.sim.game import Game
from megamek_gym.sim.princess import rank_moves, select_move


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
    opp = game.opp_units[0]
    from megamek_gym.sim.movement import enumerate_moves
    return opp, enumerate_moves(opp, game.board, [game.rl_unit])


class TestSelection:
    def test_rank_moves_best_first_matches_select_move(self):
        game = Game(rng=random.Random(1))
        game.reset(seed=1)
        opp, moves = _opp_moves(game)
        args = (moves, opp.to_obs_dict(), game.rl_unit.to_obs_dict(),
                game.board, game.board_hexes, game.los_table)
        ranked = rank_moves(*args)
        assert sorted(ranked) == list(range(len(moves)))
        assert ranked[0] == select_move(*args)

    def test_epsilon_zero_is_princess(self):
        game = Game(rng=random.Random(3))
        game.reset(seed=3)
        opp, moves = _opp_moves(game)
        expected = select_move(moves, opp.to_obs_dict(), game.rl_unit.to_obs_dict(),
                               game.board, game.board_hexes, game.los_table,
                               enemy_has_moved=True, friends_coords=None,
                               enemy_reachable_hexes=set(),
                               tie_break=game.princess_tie_break(opp))
        assert game._select_opponent_move(opp, moves, rl_has_moved=True) == expected

    def test_epsilon_one_top_k_restricts_to_best_k(self):
        game = Game(rng=random.Random(5), opponent_move_epsilon=1.0, opponent_move_top_k=3)
        game.reset(seed=5)
        opp, moves = _opp_moves(game)
        top3 = set(rank_moves(moves, opp.to_obs_dict(), game.rl_unit.to_obs_dict(),
                              game.board, game.board_hexes, game.los_table,
                              enemy_has_moved=True, friends_coords=None,
                              enemy_reachable_hexes=set(),
                              tie_break=game.princess_tie_break(opp))[:3])
        picks = {game._select_opponent_move(opp, moves, rl_has_moved=True) for _ in range(30)}
        assert picks <= top3 and len(picks) > 1

    def test_epsilon_one_all_moves_varies(self):
        game = Game(rng=random.Random(7), opponent_move_epsilon=1.0)
        game.reset(seed=7)
        opp, moves = _opp_moves(game)
        picks = {game._select_opponent_move(opp, moves, rl_has_moved=True) for _ in range(30)}
        assert len(picks) > 3

    def test_seeded_and_reproducible(self):
        def run(seed):
            g = Game(rng=random.Random(seed), opponent_move_epsilon=0.5, opponent_move_top_k=4)
            g.reset(seed=seed)
            opp, moves = _opp_moves(g)
            return [g._select_opponent_move(opp, moves, rl_has_moved=True) for _ in range(10)]
        assert run(11) == run(11)
        assert run(11) != run(12)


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
