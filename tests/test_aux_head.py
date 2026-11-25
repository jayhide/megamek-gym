"""Auxiliary enemy-position prediction head (``aux_enemy_coef``).

Covers: config validation, the env's ``aux_target`` / ``aux_valid`` info
fields against the live game (valid exactly on RL-moves-first rounds where
the enemy moved; the target is the enemy's post-movement hex and lies inside
the reach mask unless she fell), the trainer's SameStep ``final_info``
overlay, the head's shapes / masking / gradient flow into the shared
encoder, the masked loss (finite with out-of-mask targets, zero when nothing
is valid), the checkpoint round trip with the extra parameters, and the
equivalence of the fused head with its concatenated-MLP definition.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
import torch

from megamek_gym.agent import (EnemyHexHead, SpatialHierarchicalAgent, aux_enemy_loss,
                               load_spatial_agent, spatial_agent_kwargs)
from megamek_gym.config import MegaMekConfig
from megamek_gym.observation import BOARD_CHANNELS, OBS_SIZE, REACH_CHANNELS, reach_channel_base
from megamek_gym.sim.env import MegaMekSimEnv
from train_ppo import aux_targets_from_info

WOODLAND = "Map Set 6/16x17 BattleForce 2"


def _cfg(reach=True, coef=0.1, **kw):
    kw.setdefault("rl_unit", "Preta C-PRT-O Invictus")
    kw.setdefault("opponent_unit", ["Hunchback HBK-4G"])
    kw.setdefault("hidden_size", 64)
    cfg = MegaMekConfig(backend="sim", board=WOODLAND, use_cnn=True, randomize_start=True,
                        max_game_rounds=30, enemy_reach_channels=reach, aux_enemy_coef=coef, **kw)
    cfg.megamek_dir = "../megamek"
    return cfg


def _agent(env, cfg):
    return SpatialHierarchicalAgent(board_h=env.board_height, board_w=env.board_width,
                                    **spatial_agent_kwargs(dataclasses.asdict(cfg)))


@pytest.fixture(scope="module")
def env():
    e = MegaMekSimEnv(config=_cfg())
    yield e
    e.close()


class TestConfig:
    def test_default_off_and_roundtrip(self, tmp_path):
        assert MegaMekConfig().aux_enemy_coef == 0.0
        on = _cfg(coef=0.3)
        on.save(tmp_path / "c.yaml")
        assert MegaMekConfig.load(tmp_path / "c.yaml").aux_enemy_coef == 0.3

    def test_validation(self):
        with pytest.raises(ValueError, match="aux_enemy_coef"):
            MegaMekConfig(backend="java", use_cnn=True, aux_enemy_coef=0.1)
        with pytest.raises(ValueError, match="aux_enemy_coef"):
            MegaMekConfig(backend="sim", use_cnn=False, action_space_type="hierarchical",
                          aux_enemy_coef=0.1)
        with pytest.raises(ValueError, match="one opponent"):
            MegaMekConfig(backend="sim", num_opponents=2,
                          opponent_unit=["Locust LCT-1V", "Locust LCT-1V"], aux_enemy_coef=0.1)
        with pytest.raises(ValueError, match=">= 0"):
            MegaMekConfig(backend="sim", aux_enemy_coef=-1.0)

    def test_agent_kwargs(self):
        kw = spatial_agent_kwargs(dataclasses.asdict(_cfg()))
        assert kw["aux_enemy_head"] is True
        assert kw["cnn_channels"] == BOARD_CHANNELS + REACH_CHANNELS
        assert kw["enemy_mask_channel"] == reach_channel_base("heuristic")
        kw = spatial_agent_kwargs(dataclasses.asdict(_cfg(reach=False, coef=0.0)))
        assert kw["aux_enemy_head"] is False and kw["enemy_mask_channel"] is None
        kw = spatial_agent_kwargs({})  # pre-aux checkpoint config
        assert kw["aux_enemy_head"] is False and kw["cnn_channels"] == BOARD_CHANNELS


class TestEnvTarget:
    def test_reset_has_no_target(self, env):
        _, info = env.reset(seed=1)
        assert info["aux_target"] == -1 and info["aux_valid"] == 0

    def test_valid_iff_rl_moved_first_and_target_is_enemy_hex(self, env):
        """Random play over several games: on every step the target is valid
        exactly when the RL unit moved first and the enemy got to move, it is
        the enemy's post-movement hex, and (unless she fell) it is inside the
        reach mask the agent saw before acting."""
        W = env.board_width
        rng = np.random.default_rng(0)
        n_first = n_second = n_inside = n_fell = n_moved_again = 0
        for s in range(200, 212):
            obs, _ = env.reset(seed=s)
            done = False
            while not done:
                game = env._game
                first = game.rl_moves_first
                mask_before = obs[OBS_SIZE:].reshape(-1, env.board_height, W)[reach_channel_base("heuristic")] > 0
                m = env.action_masks()
                idx = rng.choice(np.flatnonzero(m["dest_mask"]))
                played = game.round
                step = env.step(np.array([idx, 0]))
                done = step[2] or step[3]
                obs, _, term, trunc, info = step
                entry = next(e for e in env._game.round_log[-2:] if e["round"] == played)
                opp_moved = bool(entry.get("opp_movements"))
                opp = env._game.opp_unit
                post = (entry.get("phase_snapshots") or {}).get("post_movement")
                alive = (not post[1]["destroyed"]) if post else not opp.destroyed
                expect_valid = first and opp_moved and alive
                assert bool(info["aux_valid"]) == expect_valid, (s, entry["round"])
                if not expect_valid:
                    assert info["aux_target"] == -1
                    n_second += 1
                    continue
                n_first += 1
                snaps = entry.get("phase_snapshots", {})
                if "post_movement" in snaps:
                    o = snaps["post_movement"][1]
                    assert info["aux_target"] == o["y"] * W + o["x"]
                # not the unit's hex after the step: when the enemy also moves
                # first in the next round, it has moved again by now
                tx, ty = entry["opp_movements"][0]["to_pos"]
                assert info["aux_target"] == ty * W + tx
                n_moved_again += (opp.x, opp.y) != (tx, ty) and not done
                ty, tx = divmod(info["aux_target"], W)
                if mask_before[ty, tx]:
                    n_inside += 1
                else:
                    n_fell += 1
                    assert entry["opp_movements"][0]["prone"], \
                        "target outside the reach mask without a fall"
        assert n_first >= 15 and n_second >= 15 and n_moved_again >= 5
        assert n_inside >= 0.9 * n_first

    def test_target_comes_from_the_round_log_not_the_current_unit(self, env):
        """An opening move of the next round that kills the enemy (a fall) must
        not invalidate where it stood at this round's firing phase."""
        W = env.board_width
        for s in range(300, 340):
            env.reset(seed=s)
            if env._game.rl_moves_first:
                break
        else:
            pytest.skip("no seed with the RL unit first")
        played = env._game.round
        _, _, term, trunc, info = env.step(np.array([np.flatnonzero(env.action_masks()["dest_mask"])[0], 0]))
        assert not (term or trunc) and info["aux_valid"] == 1
        target = info["aux_target"]
        opp = env._game.opp_unit
        opp.destroyed = True                     # as if it died in its next opening move
        opp.x, opp.y = (opp.x + 1) % W, opp.y    # and is no longer on that hex
        assert env._enemy_firing_hex(True, played) == (target, 1)
        entry = next(e for e in env._game.round_log if e["round"] == played)
        entry["phase_snapshots"]["post_movement"][1]["destroyed"] = True
        assert env._enemy_firing_hex(True, played) == (-1, 0)


class TestTrainerOverlay:
    def test_final_info_overlay(self):
        info = {
            "aux_target": np.array([5, -1, 7]), "aux_valid": np.array([1, 0, 1]),
            "_aux_target": np.array([True, True, True]),
            "final_info": {"aux_target": np.array([0, 42, 0]), "aux_valid": np.array([0, 1, 0])},
            "_final_info": np.array([False, True, False]),
        }
        t, v = aux_targets_from_info(info, 3)
        assert t.tolist() == [5, 42, 7] and v.tolist() == [True, True, True]

    def test_missing_fields_are_invalid(self):
        t, v = aux_targets_from_info({"n_legal_moves": np.zeros(2)}, 2)
        assert t.tolist() == [-1, -1] and not v.any()


class TestHead:
    def test_fused_equals_concat_mlp(self):
        torch.manual_seed(0)
        head = EnemyHexHead(hidden_channels=8, base_size=5, width=16)
        B, H, W = 3, 4, 6
        hexf = torch.randn(B, 8, H, W); dest = torch.randn(B, 8); base = torch.randn(B, 5)
        fused = head(hexf, dest, base)
        # reference: per-hex MLP on [hex_j, dest, base] with the same weights
        w1 = torch.cat([head.hex_proj.weight.flatten(1), head.ctx_proj.weight], dim=1)  # (16, 8+8+5)
        b1 = head.hex_proj.bias + head.ctx_proj.bias
        x = torch.cat([hexf.flatten(2).transpose(1, 2),                   # (B, HW, 8)
                       dest[:, None, :].expand(B, H * W, 8),
                       base[:, None, :].expand(B, H * W, 5)], dim=-1)
        ref = torch.relu(x @ w1.T + b1) @ head.out.weight.flatten(1).T + head.out.bias
        torch.testing.assert_close(fused, ref.squeeze(-1), atol=1e-5, rtol=1e-5)

    def test_shapes_mask_and_gradients(self, env):
        cfg = _cfg()
        agent = _agent(env, cfg)
        # a moves-first observation, so the mask has several hexes
        for s in range(30, 80):
            obs, _ = env.reset(seed=s)
            if env._game.rl_moves_first:
                break
        else:
            pytest.skip("no moves-first reset in seed range")
        m = env.action_masks()
        B = 3
        obs_t = torch.as_tensor(np.stack([obs] * B), dtype=torch.float32)
        dm = torch.as_tensor(np.stack([m["dest_mask"]] * B)); fm = torch.as_tensor(np.stack([m["facing_mask"]] * B))
        out = agent.get_action_and_value(obs_t, dm, fm, return_aux=True)
        assert len(out) == 5
        action, _, _, _, aux = out
        assert aux.shape == (B, env.board_height * env.board_width)
        enemy = agent.enemy_mask(obs_t)
        assert enemy.sum(1).min() > 1
        assert torch.all(aux[~enemy] <= -1e7) and torch.all(aux[enemy] > -1e7)
        # standalone path matches the fused forward for the same destination
        torch.testing.assert_close(agent.aux_enemy_logits(obs_t, action[:, 0]), aux)
        # a valid in-mask target gives a finite loss whose gradient reaches the encoder
        tgt = enemy[0].nonzero()[0].expand(B)
        loss, acc, n = aux_enemy_loss(aux, tgt, torch.ones(B, dtype=torch.bool))
        assert torch.isfinite(loss) and loss > 0 and n == B
        loss.backward()
        assert agent.spatial_encoder.conv[0].weight.grad.abs().sum() > 0
        assert agent.dest_head.weight.grad is None  # the aux loss does not touch the policy heads
        # without the head: the 4-tuple API is unchanged and return_aux refuses
        plain = _agent(env, _cfg(coef=0.0))
        assert plain.aux_head is None and len(plain.get_action_and_value(obs_t, dm, fm)) == 4
        with pytest.raises(ValueError, match="aux_enemy_head"):
            plain.get_action_and_value(obs_t, dm, fm, return_aux=True)

    def test_no_reach_block_means_whole_board_mask(self, env):
        cfg = _cfg(reach=False)
        e = MegaMekSimEnv(config=cfg)
        agent = _agent(e, cfg)
        obs, _ = e.reset(seed=1)
        obs_t = torch.as_tensor(obs[None], dtype=torch.float32)
        assert agent.enemy_mask(obs_t).all()
        e.close()


class TestLoss:
    def test_masked_loss_properties(self):
        logits = torch.full((4, 6), -1e8)
        logits[:, :3] = torch.tensor([[2.0, 0.0, 0.0]] * 4)
        target = torch.tensor([0, 1, 5, 2])      # 5 is outside the mask
        valid = torch.tensor([1, 1, 1, 0])
        loss, acc, n = aux_enemy_loss(logits, target, valid)
        assert n == 2                            # out-of-mask and invalid samples excluded
        p = torch.softmax(torch.tensor([2.0, 0.0, 0.0]), 0)
        assert loss.item() == pytest.approx(float(-(p[0].log() + p[1].log()) / 2), abs=1e-5)
        assert acc.item() == pytest.approx(0.5)
        loss0, acc0, n0 = aux_enemy_loss(logits, target, torch.zeros(4))
        assert loss0.item() == 0.0 and acc0.item() == 0.0 and n0 == 0
        assert torch.isfinite(loss0)


class TestCheckpoint:
    def test_roundtrip_with_and_without_head(self, env, tmp_path):
        for coef in (0.1, 0.0):
            cfg = _cfg(coef=coef)
            agent = _agent(env, cfg)
            path = tmp_path / f"latest_{coef}.pt"
            torch.save({"model": agent.state_dict(), "config": dataclasses.asdict(cfg), "global_step": 0}, path)
            loaded, _, _ = load_spatial_agent(path, board_h=env.board_height, board_w=env.board_width,
                                              device=torch.device("cpu"))
            assert (loaded.aux_head is not None) == (coef > 0)
            assert any(k.startswith("aux_head") for k in loaded.state_dict()) == (coef > 0)
            obs, _ = env.reset(seed=4)
            obs_t = torch.as_tensor(obs[None], dtype=torch.float32)
            m = env.action_masks()
            dm = torch.as_tensor(m["dest_mask"][None]); fm = torch.as_tensor(m["facing_mask"][None])
            a = loaded.greedy_action(obs_t, dm, fm)
            assert a.shape == (1, 2)
