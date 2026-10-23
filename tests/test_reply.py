"""Princess-reply per-destination channels (``princess_reply_channels``).

Covers: config validation, observation sizing / channel layout, the reply
prediction against the opponent's actual move in the live game, the
moves-second degenerate case, the oracle's ``encode_game`` path, and
checkpoint loading with the extra channels.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
import torch

from megamek_gym.config import MegaMekConfig
from megamek_gym.observation import (BOARD_CHANNELS, OBS_SIZE, REPLY_CHANNELS,
                                     board_channels_for_jump_mode, reply_channel_base)
from megamek_gym.sim.env import MegaMekSimEnv
from megamek_gym.sim.reply import Reply, predict_replies, representative_moves

DESERT = "Map Set 3/16x17 Desert Mountain 2"
WOODLAND = "Map Set 6/16x17 BattleForce 2"


def _cfg(board=DESERT, on=True, **kw):
    cfg = MegaMekConfig(backend="sim", board=board, use_cnn=True, randomize_start=True,
                        max_game_rounds=30, princess_reply_channels=on, **kw)
    cfg.megamek_dir = "../megamek"
    return cfg


@pytest.fixture(scope="module")
def env():
    e = MegaMekSimEnv(config=_cfg())
    yield e
    e.close()


class TestConfig:
    def test_default_off_and_roundtrip(self, tmp_path):
        cfg = MegaMekConfig()
        assert cfg.princess_reply_channels is False
        on = _cfg()
        on.save(tmp_path / "c.yaml")
        assert MegaMekConfig.load(tmp_path / "c.yaml").princess_reply_channels is True

    def test_requires_sim_cnn_1v1(self):
        with pytest.raises(ValueError, match="princess_reply_channels"):
            MegaMekConfig(backend="java", use_cnn=True, princess_reply_channels=True)
        with pytest.raises(ValueError, match="princess_reply_channels"):
            MegaMekConfig(backend="sim", use_cnn=False, action_space_type="hierarchical",
                          princess_reply_channels=True)
        with pytest.raises(ValueError, match="one opponent"):
            MegaMekConfig(backend="sim", num_opponents=2,
                          opponent_unit=["Locust LCT-1V", "Locust LCT-1V"],
                          princess_reply_channels=True)


class TestChannelLayout:
    def test_channel_counts(self):
        assert board_channels_for_jump_mode("heuristic") == BOARD_CHANNELS
        assert board_channels_for_jump_mode("heuristic", True) == BOARD_CHANNELS + REPLY_CHANNELS
        assert board_channels_for_jump_mode("action", True) == BOARD_CHANNELS + 3 + REPLY_CHANNELS
        assert reply_channel_base("heuristic") == BOARD_CHANNELS
        assert reply_channel_base("action") == BOARD_CHANNELS + 3

    def test_obs_size_and_values(self, env):
        H, W = env.board_height, env.board_width
        nch = BOARD_CHANNELS + REPLY_CHANNELS
        obs, info = env.reset(seed=11)
        assert obs.shape[0] == OBS_SIZE + nch * H * W
        assert env.observation_space.shape[0] == obs.shape[0]
        board = obs[OBS_SIZE:].reshape(nch, H, W)
        base = reply_channel_base("heuristic")
        game = env._game
        rep = predict_replies(game, game._cached_rl_moves)
        reach = board[13]  # reachable mask channel
        assert set(rep) == {(x, y) for y in range(H) for x in range(W) if reach[y, x] > 0}
        for (x, y), r in rep.items():
            assert board[base, y, x] == pytest.approx(r.dist / 20.0)
            assert board[base + 1, y, x] == (1.0 if r.los else 0.0)
            assert board[base + 2, y, x] == pytest.approx(r.exp_to_rl / 20.0)
            assert board[base + 3, y, x] == pytest.approx(r.exp_to_opp / 20.0)
            if not r.los:
                assert r.exp_to_rl == 0.0 and r.exp_to_opp == 0.0
        # zero outside reachable hexes
        mask = reach > 0
        for c in range(REPLY_CHANNELS):
            assert np.all(board[base + c][~mask] == 0.0)

    def test_off_config_has_no_reply_block(self):
        e = MegaMekSimEnv(config=_cfg(on=False))
        obs, _ = e.reset(seed=1)
        assert obs.shape[0] == OBS_SIZE + BOARD_CHANNELS * e.board_height * e.board_width
        e.close()


def _play_and_compare(board, seeds, rng_seed=0):
    """Act on a random reachable hex with the representative facing; return
    (hex agreements, facing agreements, comparisons) between the predicted
    reply and the opponent's actual post-movement state on RL-moves-first
    rounds, plus the count of moves-second rounds whose reply is the current
    enemy hex."""
    e = MegaMekSimEnv(config=_cfg(board))
    W = e.board_width
    rng = np.random.default_rng(rng_seed)
    hex_ok = face_ok = n = second_ok = second_n = 0
    for s in seeds:
        obs, info = e.reset(seed=s)
        done = False
        while not done:
            game = e._game
            legal = game._cached_rl_moves
            opp = game.opp_unit
            reps = representative_moves(legal, game.board, opp.x, opp.y)
            rep = predict_replies(game, legal)
            hexes = sorted(reps)
            hx, hy = hexes[rng.integers(len(hexes))]
            m = reps[(hx, hy)]
            pred = rep[(hx, hy)]
            first = game.rl_moves_first
            if not first:
                second_n += 1
                second_ok += (pred.x, pred.y, pred.facing) == (opp.x, opp.y, opp.facing) and not pred.predicted
            obs, _, term, trunc, info = e.step(np.array([hy * W + hx, m["facing"]]))
            done = term or trunc
            if first and pred.predicted and e._game.round_log:
                snaps = e._game.round_log[-1].get("phase_snapshots", {})
                if "post_movement" not in snaps:
                    continue
                rl_s, o = snaps["post_movement"][0], snaps["post_movement"][1]
                if (rl_s["x"], rl_s["y"]) != (hx, hy) or o.get("prone"):
                    continue  # RL fell / was redirected, or Princess fell on her reply
                n += 1
                hex_ok += (o["x"], o["y"]) == (pred.x, pred.y)
                face_ok += (o["x"], o["y"], o["facing"]) == (pred.x, pred.y, pred.facing)
    e.close()
    return hex_ok, face_ok, n, second_ok, second_n


class TestPrediction:
    @pytest.mark.parametrize("board", [DESERT, WOODLAND])
    def test_reply_hex_matches_live_princess(self, board):
        """The predicted reply hex is the hex Princess actually moves to.

        Her facing can differ on a few percent of rounds because her legal
        moves are enumerated once and filtered per destination rather than
        re-enumerated with the RL destination blocked (see reply.py); the
        destination hex has matched on every round measured so far.
        """
        hex_ok, face_ok, n, second_ok, second_n = _play_and_compare(board, seeds=range(100, 106))
        assert n >= 15, "too few RL-moves-first rounds to compare"
        assert hex_ok == n, f"reply hex mismatched on {n - hex_ok}/{n} rounds"
        assert face_ok >= 0.9 * n
        assert second_n > 0 and second_ok == second_n

    def test_moves_second_uses_current_enemy_hex(self, env):
        """When the enemy has already moved, every destination's reply is her current hex."""
        for s in range(20, 40):
            env.reset(seed=s)
            game = env._game
            if game.rl_moves_first:
                continue
            opp = game.opp_unit
            rep = predict_replies(game, game._cached_rl_moves)
            assert rep and all((r.x, r.y, r.facing) == (opp.x, opp.y, opp.facing) and not r.predicted
                               for r in rep.values())
            for (x, y), r in rep.items():
                assert r.dist == game.board.hex_distance(x, y, opp.x, opp.y)
                assert r.los == game.los_table.has_los(x, y, opp.x, opp.y)
            return
        pytest.skip("no moves-second reset in seed range")

    def test_prediction_is_side_effect_free(self, env):
        env.reset(seed=5)
        game = env._game
        before = (game.rl_unit.to_obs_dict(), game.opp_unit.to_obs_dict(), game.rng.getstate())
        predict_replies(game, game._cached_rl_moves)
        after = (game.rl_unit.to_obs_dict(), game.opp_unit.to_obs_dict(), game.rng.getstate())
        assert before == after


class TestIntegration:
    def test_encode_game_matches_env_obs(self, env):
        """The oracle's encode_game path produces the same reply block as env.reset/step."""
        obs, info = env.reset(seed=3)
        enc = env.encode_game(env._game, env._last_raw_obs)
        np.testing.assert_array_equal(enc.obs, obs)

    def test_agent_builds_from_checkpoint_config(self, env, tmp_path):
        from megamek_gym.agent import SpatialHierarchicalAgent, load_spatial_agent
        cfg = _cfg(hidden_size=64)
        n_ch = board_channels_for_jump_mode(cfg.jump_mode, cfg.princess_reply_channels)
        agent = SpatialHierarchicalAgent(board_h=env.board_height, board_w=env.board_width,
                                         cnn_channels=n_ch, hidden_size=64)
        path = tmp_path / "latest.pt"
        torch.save({"model": agent.state_dict(), "config": dataclasses.asdict(cfg), "global_step": 0}, path)
        loaded, _, _ = load_spatial_agent(path, board_h=env.board_height, board_w=env.board_width,
                                          device=torch.device("cpu"))
        assert loaded.cnn_channels == n_ch
        obs, info = env.reset(seed=4)
        with torch.no_grad():
            out = loaded.get_value(torch.as_tensor(obs[None], dtype=torch.float32)) \
                if hasattr(loaded, "get_value") else None
        assert out is None or out.shape[0] == 1
