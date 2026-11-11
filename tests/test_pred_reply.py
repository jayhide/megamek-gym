"""Predicted-reply channels (``predicted_reply_channels``).

Covers: config validation, channel layout / agent sizing, the predictor's
checkpoint checks, the env's block against the oracle's geometry (the
observation prefix is the reach-on observation; the block is nonzero
exactly on reachable hexes; distance / LOS match the predicted hex, which
lies in the reach mask and never on the candidate; with a perfect
predictor the distance / LOS planes equal the oracle's; on moves-second
rounds the block is the oracle's moves-second block), the online accuracy
info fields, the oracle's ``encode_game`` path, the batched head against
the per-row head, the valid-only auxiliary path, the trainer's info helper
and checkpoint loading with the extra channels.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
import torch

from megamek_gym.agent import SpatialHierarchicalAgent, aux_enemy_loss, load_spatial_agent, spatial_agent_kwargs
from megamek_gym.config import MegaMekConfig
from megamek_gym.observation import (BOARD_CHANNELS, OBS_SIZE, PRED_REPLY_CHANNELS, REACH_CHANNELS,
                                     REPLY_CHANNELS, board_channels_for_jump_mode,
                                     pred_reply_channel_base, reach_channel_base)
from megamek_gym.sim.env import MegaMekSimEnv
from megamek_gym.sim.pred_reply import ReplyPredictor, cheapest_moves_by_hex, compute_pred_replies, enemy_legal_moves
from megamek_gym.sim.reach import compute_reach
from megamek_gym.sim.reply import predict_replies
from train_ppo import pred_hits_from_info

WOODLAND = "Map Set 6/16x17 BattleForce 2"
N_PRED = BOARD_CHANNELS + REACH_CHANNELS + PRED_REPLY_CHANNELS


def _cfg(pred="", reach=True, **kw):
    kw.setdefault("rl_unit", "Preta C-PRT-O Invictus")
    kw.setdefault("opponent_unit", ["Hunchback HBK-4G"])
    kw.setdefault("hidden_size", 64)
    cfg = MegaMekConfig(backend="sim", board=WOODLAND, use_cnn=True, randomize_start=True,
                        max_game_rounds=30, enemy_reach_channels=reach,
                        predicted_reply_channels=pred, **kw)
    cfg.megamek_dir = "../megamek"
    return cfg


def _save_agent(path, cfg, seed=0):
    torch.manual_seed(seed)
    agent = SpatialHierarchicalAgent(board_h=17, board_w=16, **spatial_agent_kwargs(dataclasses.asdict(cfg)))
    torch.save({"model": agent.state_dict(), "config": dataclasses.asdict(cfg), "global_step": 0}, path)
    return agent


@pytest.fixture(scope="module")
def predictor_ckpt(tmp_path_factory):
    """A (random-weight) checkpoint with the layout a real predictor has:
    reach on, auxiliary head, no predicted-reply block."""
    path = tmp_path_factory.mktemp("pred") / "latest.pt"
    _save_agent(path, _cfg(aux_enemy_coef=0.1))
    return str(path)


@pytest.fixture(scope="module")
def env(predictor_ckpt):
    e = MegaMekSimEnv(config=_cfg(pred=predictor_ckpt))
    yield e
    e.close()


@pytest.fixture(scope="module")
def reach_env():
    e = MegaMekSimEnv(config=_cfg())
    yield e
    e.close()


def _random_step(env, rng):
    m = env.action_masks()
    idx = rng.choice(np.flatnonzero(m["dest_mask"]))
    return env.step(np.array([idx, 0])), idx


class TestConfig:
    def test_default_off_and_roundtrip(self, tmp_path):
        assert MegaMekConfig().predicted_reply_channels == ""
        on = _cfg(pred="runs/x/checkpoints/latest.pt")
        on.save(tmp_path / "c.yaml")
        assert MegaMekConfig.load(tmp_path / "c.yaml").predicted_reply_channels == "runs/x/checkpoints/latest.pt"

    def test_validation(self):
        with pytest.raises(ValueError, match="predicted_reply_channels"):
            MegaMekConfig(backend="java", use_cnn=True, enemy_reach_channels=False,
                          predicted_reply_channels="x.pt")
        with pytest.raises(ValueError, match="enemy_reach_channels"):
            _cfg(pred="x.pt", reach=False)
        with pytest.raises(ValueError, match="princess_reply_channels"):
            _cfg(pred="x.pt", princess_reply_channels=True)
        with pytest.raises(ValueError, match="one opponent"):
            MegaMekConfig(backend="sim", num_opponents=2, enemy_reach_channels=False,
                          opponent_unit=["Locust LCT-1V", "Locust LCT-1V"], predicted_reply_channels="x.pt")


class TestLayout:
    def test_channel_counts(self):
        assert board_channels_for_jump_mode("heuristic", False, True, True) == N_PRED
        assert board_channels_for_jump_mode("action", True, True, True) == \
            BOARD_CHANNELS + 3 + REPLY_CHANNELS + REACH_CHANNELS + PRED_REPLY_CHANNELS
        assert pred_reply_channel_base("heuristic", False, True) == BOARD_CHANNELS + REACH_CHANNELS
        assert pred_reply_channel_base("heuristic", False, False) == BOARD_CHANNELS
        assert pred_reply_channel_base("action", True, True) == BOARD_CHANNELS + 3 + REPLY_CHANNELS + REACH_CHANNELS

    def test_agent_kwargs(self):
        kw = spatial_agent_kwargs(dataclasses.asdict(_cfg(pred="x.pt")))
        assert kw["cnn_channels"] == N_PRED
        assert kw["enemy_mask_channel"] == reach_channel_base("heuristic")  # reach block unchanged
        assert spatial_agent_kwargs({})["cnn_channels"] == BOARD_CHANNELS


class TestPredictorChecks:
    def test_missing_file(self):
        with pytest.raises(FileNotFoundError):
            ReplyPredictor("/nonexistent/latest.pt", 17, 16, BOARD_CHANNELS + REACH_CHANNELS, "heuristic")

    def test_rejects_checkpoint_without_head_or_reach(self, tmp_path):
        no_head = tmp_path / "nohead.pt"
        _save_agent(no_head, _cfg())
        with pytest.raises(ValueError, match="auxiliary"):
            ReplyPredictor(str(no_head), 17, 16, BOARD_CHANNELS + REACH_CHANNELS, "heuristic")
        no_reach = tmp_path / "noreach.pt"
        _save_agent(no_reach, _cfg(reach=False, aux_enemy_coef=0.1))
        with pytest.raises(ValueError, match="enemy_reach_channels"):
            ReplyPredictor(str(no_reach), 17, 16, BOARD_CHANNELS, "heuristic")

    def test_rejects_layout_mismatch(self, predictor_ckpt):
        with pytest.raises(ValueError, match="board channels"):
            ReplyPredictor(predictor_ckpt, 17, 16, BOARD_CHANNELS, "heuristic")
        with pytest.raises(ValueError, match="jump_mode"):
            ReplyPredictor(predictor_ckpt, 17, 16, BOARD_CHANNELS + REACH_CHANNELS, "action")

    def test_env_rejects_bad_path(self):
        with pytest.raises(FileNotFoundError):
            MegaMekSimEnv(config=_cfg(pred="/nonexistent/latest.pt"))


class TestEnvBlock:
    def test_obs_size_and_prefix_is_reach_observation(self, env, reach_env):
        """The predicted-reply block is last: everything before it is exactly
        the reach-on observation of the same game — the predictor's input."""
        H, W = env.board_height, env.board_width
        rng = np.random.default_rng(0)
        for s in (3, 4):
            obs, _ = env.reset(seed=s)
            obs2, _ = reach_env.reset(seed=s)
            assert obs.shape[0] == OBS_SIZE + N_PRED * H * W == env.observation_space.shape[0]
            np.testing.assert_array_equal(obs[:obs2.shape[0]], obs2)
            for _ in range(4):
                m = env.action_masks()
                idx = rng.choice(np.flatnonzero(m["dest_mask"]))
                obs, _, te, tr, _ = env.step(np.array([idx, 0]))
                obs2, _, te2, tr2, _ = reach_env.step(np.array([idx, 0]))
                np.testing.assert_array_equal(obs[:obs2.shape[0]], obs2)
                assert (te, tr) == (te2, tr2)
                if te or tr:
                    break

    def test_block_geometry(self, env):
        """Nonzero exactly on reachable hexes; the predicted hex is in the reach
        mask and not the candidate; distance / LOS planes match that hex."""
        H, W = env.board_height, env.board_width
        base = pred_reply_channel_base("heuristic", False, True)
        rng = np.random.default_rng(1)
        n_first = 0
        for s in range(20, 26):
            obs, _ = env.reset(seed=s)
            done = False
            while not done:
                game = env._game
                board = obs[OBS_SIZE:].reshape(N_PRED, H, W)
                reach_mask = board[13] > 0
                enemy_mask = board[reach_channel_base("heuristic")] > 0
                for c in range(PRED_REPLY_CHANNELS):
                    assert np.all(board[base + c][~reach_mask] == 0.0)
                assert np.all(board[base][reach_mask] > 0.0)  # distance ≥ 1 everywhere reachable
                if game.rl_moves_first and env._pred_hex_by_dest:
                    n_first += 1
                    assert set(env._pred_hex_by_dest) == {(x, y) for y in range(H) for x in range(W) if reach_mask[y, x]}
                    for (hx, hy), e in env._pred_hex_by_dest.items():
                        ey, ex = divmod(e, W)
                        assert enemy_mask[ey, ex] and (ex, ey) != (hx, hy)
                        assert board[base, hy, hx] == pytest.approx(game.board.hex_distance(hx, hy, ex, ey) / 20.0)
                        assert board[base + 1, hy, hx] == (1.0 if game.los_table.has_los(hx, hy, ex, ey) else 0.0)
                        if board[base + 1, hy, hx] == 0.0:
                            assert board[base + 2, hy, hx] == 0.0 and board[base + 3, hy, hx] == 0.0
                (obs, _, te, tr, _), _ = _random_step(env, rng)
                done = te or tr
        assert n_first >= 10

    def test_moves_second_block_is_oracle_block(self, env):
        """When the enemy's hex is known the block is the oracle's moves-second block."""
        H, W = env.board_height, env.board_width
        base = pred_reply_channel_base("heuristic", False, True)
        rng = np.random.default_rng(2)
        n = 0
        for s in range(30, 36):
            obs, _ = env.reset(seed=s)
            done = False
            while not done:
                game = env._game
                if not game.rl_moves_first:
                    assert env._pred_hex_by_dest == {}
                    rep = predict_replies(game, game._cached_rl_moves)
                    board = obs[OBS_SIZE:].reshape(N_PRED, H, W)
                    for (x, y), r in rep.items():
                        assert not r.predicted
                        np.testing.assert_allclose(board[base:base + 4, y, x], r.channels(), rtol=1e-6)
                    n += 1
                (obs, _, te, tr, _), _ = _random_step(env, rng)
                done = te or tr
        assert n >= 10

    def test_perfect_predictor_matches_oracle_geometry(self, env, monkeypatch):
        """Feeding the oracle's reply hex through the predicted-reply path gives
        the oracle's distance and LOS planes (facing / movement guesses only
        touch the damage planes)."""
        H, W = env.board_height, env.board_width
        for s in range(41, 60):
            obs, _ = env.reset(seed=s)
            game = env._game
            if game.rl_moves_first and env._pred_hex_by_dest:
                break
        assert game.rl_moves_first
        legal = game._cached_rl_moves
        rep = predict_replies(game, legal)
        oracle_flat = {k: r.y * W + r.x for k, r in rep.items()}

        def perfect(obs_prefix, cand_idx):
            return np.array([oracle_flat[divmod(int(c), W)[::-1]] for c in cand_idx])

        monkeypatch.setattr(env._predictor, "predict", perfect)
        feats, pred_hex = compute_pred_replies(game, legal, env._predictor, obs)
        assert pred_hex == oracle_flat
        for k, r in rep.items():
            f = feats[k]
            assert f.predicted and (f.x, f.y) == (r.x, r.y)
            assert f.dist == r.dist and f.los == r.los

    def test_info_fields(self, env):
        """pred_reply_valid is aux_valid; pred_reply_hit says whether the
        prediction for the chosen destination was the enemy's actual hex."""
        W = env.board_width
        rng = np.random.default_rng(3)
        n_valid = n_hit = 0
        for s in range(50, 60):
            obs, info = env.reset(seed=s)
            assert info["pred_reply_valid"] == 0 and info["pred_reply_hit"] == 0
            done = False
            while not done:
                pred_map = dict(env._pred_hex_by_dest)
                (obs, _, te, tr, info), idx = _random_step(env, rng)
                done = te or tr
                assert info["pred_reply_valid"] == info["aux_valid"]
                if info["pred_reply_valid"]:
                    n_valid += 1
                    expect = pred_map[divmod(int(idx), W)[::-1]] == info["aux_target"]
                    assert info["pred_reply_hit"] == int(expect)
                    n_hit += info["pred_reply_hit"]
                else:
                    assert info["pred_reply_hit"] == 0
        assert n_valid >= 20

    def test_encode_game_matches_env_obs(self, env):
        obs, _ = env.reset(seed=5)
        enc = env.encode_game(env._game, env._last_raw_obs)
        np.testing.assert_array_equal(enc.obs, obs)

    def test_reach_block_unchanged_by_shared_enumeration(self, env):
        obs, _ = env.reset(seed=6)
        game = env._game
        a = compute_reach(game, game._cached_rl_moves)
        b = compute_reach(game, game._cached_rl_moves, enemy_moves=enemy_legal_moves(game))
        np.testing.assert_array_equal(a, b)

    def test_cheapest_moves_by_hex(self):
        moves = [dict(dest_x=1, dest_y=1, mp_used=3, is_jump=True),
                 dict(dest_x=1, dest_y=1, mp_used=5),
                 dict(dest_x=1, dest_y=1, mp_used=4),
                 dict(dest_x=2, dest_y=1, mp_used=1)]
        best = cheapest_moves_by_hex(moves)
        assert best[(1, 1)]["mp_used"] == 4 and not best[(1, 1)].get("is_jump")
        assert best[(2, 1)]["mp_used"] == 1


class TestAgent:
    def test_batched_head_equals_per_row(self, reach_env):
        cfg = _cfg(aux_enemy_coef=0.1)
        torch.manual_seed(1)
        agent = SpatialHierarchicalAgent(board_h=17, board_w=16, **spatial_agent_kwargs(dataclasses.asdict(cfg)))
        obs, _ = reach_env.reset(seed=7)
        obs_t = torch.as_tensor(obs[None], dtype=torch.float32)
        dests = torch.as_tensor(np.flatnonzero(reach_env.action_masks()["dest_mask"])[:12])
        with torch.no_grad():
            many = agent.predict_enemy_hex(obs_t, dests)
            rows = torch.cat([agent.aux_enemy_logits(obs_t, d[None]) for d in dests])
        torch.testing.assert_close(many, rows)
        mask = agent.enemy_mask(obs_t)[0]
        assert torch.all(many[:, ~mask] <= -1e7)
        with pytest.raises(ValueError, match="single"):
            agent.predict_enemy_hex(obs_t.repeat(2, 1), dests)

    def test_valid_only_aux_path(self, reach_env):
        cfg = _cfg(aux_enemy_coef=0.1)
        torch.manual_seed(2)
        agent = SpatialHierarchicalAgent(board_h=17, board_w=16, **spatial_agent_kwargs(dataclasses.asdict(cfg)))
        obs_list, dm, fm = [], [], []
        for s in range(4):
            o, _ = reach_env.reset(seed=100 + s)
            m = reach_env.action_masks()
            obs_list.append(o); dm.append(m["dest_mask"]); fm.append(m["facing_mask"])
        obs_t = torch.as_tensor(np.stack(obs_list), dtype=torch.float32)
        dm_t = torch.as_tensor(np.stack(dm)); fm_t = torch.as_tensor(np.stack(fm))
        valid = torch.tensor([True, False, True, False])
        torch.manual_seed(0)
        a, lp, ent, v, full = agent.get_action_and_value(obs_t, dm_t, fm_t, return_aux=True)
        _, lp2, _, _, part = agent.get_action_and_value(obs_t, dm_t, fm_t, action=a, return_aux=True,
                                                        aux_valid=valid)
        torch.testing.assert_close(lp, lp2)
        torch.testing.assert_close(part[valid], full[valid])
        assert torch.all(part[~valid] == 0)
        target = full.argmax(1)
        l1, acc1, n1 = aux_enemy_loss(full, target, valid)
        l2, acc2, n2 = aux_enemy_loss(part, target, valid)
        torch.testing.assert_close(l1, l2); assert n1 == n2 == 2 and acc1 == acc2
        l2.backward()
        assert agent.aux_head.out.weight.grad is not None
        l0, _, n0 = aux_enemy_loss(*agent.get_action_and_value(
            obs_t, dm_t, fm_t, action=a, return_aux=True, aux_valid=torch.zeros(4, dtype=torch.bool))[4:],
            target, torch.zeros(4, dtype=torch.bool))
        assert float(l0) == 0.0 and n0 == 0

    def test_agent_builds_from_checkpoint_config(self, env, tmp_path):
        cfg = _cfg(pred=env._pred_reply_path)
        path = tmp_path / "policy.pt"
        _save_agent(path, cfg)
        loaded, ckpt, _ = load_spatial_agent(path, board_h=17, board_w=16, device=torch.device("cpu"))
        assert loaded.cnn_channels == N_PRED and loaded.aux_head is None
        obs, _ = env.reset(seed=8)
        m = env.action_masks()
        with torch.no_grad():
            act = loaded.greedy_action(torch.as_tensor(obs[None], dtype=torch.float32),
                                       torch.as_tensor(m["dest_mask"][None]),
                                       torch.as_tensor(m["facing_mask"][None]))
        assert act.shape == (1, 2) and m["dest_mask"][int(act[0, 0])]
        # the policy's config carries the predictor path for eval.py
        assert MegaMekConfig(**ckpt["config"]).predicted_reply_channels == env._pred_reply_path


class TestTrainerHelper:
    def test_pred_hits_from_info_with_final_info_overlay(self):
        info = {"pred_reply_hit": np.array([1, 0, 0]), "pred_reply_valid": np.array([1, 1, 0]),
                "final_info": {"pred_reply_hit": np.array([0, 1, 0]), "pred_reply_valid": np.array([0, 1, 0]),
                               "_pred_reply_hit": np.array([False, True, False])},
                "_final_info": np.array([False, True, False])}
        hit, valid = pred_hits_from_info(info, 3)
        np.testing.assert_array_equal(hit, [1, 1, 0])
        np.testing.assert_array_equal(valid, [True, True, False])
        hit, valid = pred_hits_from_info({}, 2)
        assert not valid.any() and not hit.any()
