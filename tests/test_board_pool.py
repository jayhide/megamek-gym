"""board_pool: multi-board training by per-env board assignment (config validation, trainer env factory)."""
import dataclasses

import numpy as np
import pytest

from megamek_gym.config import MegaMekConfig
from train_ppo import board_tag, make_env

WOODLAND = "Map Set 6/16x17 Woodland"
DESERT = "Map Set 3/16x17 Desert Mountain 2"
BF2 = "Map Set 6/16x17 BattleForce 2"
DOWNTOWN = "Map Set 6/16x17 City (Downtown)"
GRASS = "Grasslands BattleMats/32x17 Grasslands C BattleMat"
POOL = [WOODLAND, DESERT, BF2, DOWNTOWN]


class TestConfig:
    def test_default_off(self):
        cfg = MegaMekConfig()
        assert cfg.board_pool is None
        assert cfg.board_for_env(0) == cfg.board_for_env(7) == cfg.board

    def test_round_robin(self):
        cfg = MegaMekConfig(board=WOODLAND, board_pool=POOL)
        assert [cfg.board_for_env(i) for i in range(6)] == POOL + POOL[:2]

    def test_mixed_dimensions_rejected(self):
        with pytest.raises(ValueError, match="one observation shape"):
            MegaMekConfig(board=WOODLAND, board_pool=[WOODLAND, GRASS])

    @pytest.mark.parametrize("bad", [[], "Map Set 6/16x17 Woodland", [WOODLAND, 3], [WOODLAND, WOODLAND]])
    def test_bad_pool_rejected(self, bad):
        with pytest.raises(ValueError, match="board_pool"):
            MegaMekConfig(board=WOODLAND, board_pool=bad)

    def test_sim_only(self):
        with pytest.warns(DeprecationWarning), pytest.raises(ValueError, match="backend='sim'"):
            MegaMekConfig(backend="java", action_space_type="flat", use_cnn=False,
                          board=WOODLAND, board_pool=POOL)

    def test_unsupported_board_warns(self):
        with pytest.warns(UserWarning, match="SUPPORTED_BOARDS"):
            MegaMekConfig(board=WOODLAND, board_pool=[WOODLAND, "Custom/16x17 Nowhere"])

    def test_yaml_roundtrip(self, tmp_path):
        cfg = MegaMekConfig(board=WOODLAND, board_pool=POOL)
        path = tmp_path / "c.yaml"
        cfg.save(str(path))
        assert MegaMekConfig.load(str(path)).board_pool == POOL


class TestTrainerEnvs:
    def _cfg(self):
        return MegaMekConfig(board=WOODLAND, board_pool=POOL, randomize_start=True,
                             enemy_reach_channels=True, reward_mode="expected")

    def test_each_env_gets_its_board(self):
        cfg = self._cfg()
        envs = [make_env(i, cfg)() for i in range(5)]
        try:
            for i, env in enumerate(envs):
                inner = env.unwrapped
                assert inner.config.board == POOL[i % 4]
                assert inner.config.board_pool is None
            shapes = {env.observation_space.shape for env in envs}
            assert len(shapes) == 1
            # Different boards really are loaded: terrain differs between the pool's envs.
            obs = [env.reset(seed=3)[0] for env in envs]
            assert np.array_equal(obs[0], obs[4])          # env 4 wraps round to the first board
            for j in range(1, 4):
                assert not np.array_equal(obs[0], obs[j])
        finally:
            for env in envs:
                env.close()

    def test_env_plays_on_pool_board(self):
        env = make_env(3, self._cfg())()   # Downtown
        try:
            env.reset(seed=1)
            for _ in range(5):
                masks = env.unwrapped.action_masks()
                dest = int(np.flatnonzero(masks["dest_mask"])[0])
                facing = int(np.flatnonzero(masks["facing_mask"][dest])[0])
                _, _, term, trunc, _ = env.step(np.array([dest, facing]))
                if term or trunc:
                    break
        finally:
            env.close()

    def test_no_pool_unchanged(self):
        cfg = dataclasses.replace(self._cfg(), board_pool=None)
        env = make_env(2, cfg)()
        try:
            assert env.unwrapped.config.board == WOODLAND
        finally:
            env.close()


def test_board_tag():
    assert board_tag(DOWNTOWN) == "City_Downtown"
    assert board_tag(DESERT) == "Desert_Mountain_2"
    assert board_tag(GRASS) == "Grasslands_C_BattleMat"
