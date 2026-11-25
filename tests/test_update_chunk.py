"""Chunked PPO update (train_ppo.ppo_minibatch_backward): the gradient and the
logged statistics of one minibatch do not depend on the chunk size, and match
the plain mean-loss formulation the trainer used before chunking."""
import types

import numpy as np
import pytest
import torch

from megamek_gym.agent import Agent, SpatialHierarchicalAgent, aux_enemy_loss
from megamek_gym.observation import OBS_SIZE
from train_ppo import ppo_minibatch_backward

H, W, CH = 5, 6, 8
N_HEX = H * W
MASK_CH = CH - 1
N = 96        # rollout samples
N_MB = 80     # minibatch: 5 chunks of 16, or 24+24+24+8


def make_cfg(**kw):
    base = dict(clip_coef=0.2, clip_vloss=False, ent_coef=0.05, vf_coef=0.25, aux_enemy_coef=0.0)
    base.update(kw)
    return types.SimpleNamespace(**base)


def make_spatial(aux=False, seed=0):
    torch.manual_seed(seed)
    agent = SpatialHierarchicalAgent(
        board_h=H, board_w=W, cnn_channels=CH, hidden_channels=8, hidden_size=16,
        aux_enemy_head=aux, enemy_mask_channel=MASK_CH if aux else None)
    g = torch.Generator().manual_seed(seed + 1)
    board = torch.rand(N, CH, H, W, generator=g)
    # Reach-mask channel: about half the hexes, hex 0 always reachable.
    board[:, MASK_CH] = (torch.rand(N, H, W, generator=g) < 0.5).float()
    board[:, MASK_CH, 0, 0] = 1.0
    obs = torch.cat([torch.rand(N, OBS_SIZE, generator=g), board.flatten(1)], dim=1)
    dest_masks = torch.rand(N, N_HEX, generator=g) < 0.4
    dest_masks[:, 0] = True
    facing_masks = torch.rand(N, N_HEX, 6, generator=g) < 0.7
    facing_masks[:, :, 0] = True
    with torch.no_grad():
        actions, logprobs, _, values = agent.get_action_and_value(obs, dest_masks, facing_masks)
    batch = {
        "obs": obs, "dest_masks": dest_masks, "facing_masks": facing_masks, "actions": actions,
        # Perturbed so ratios are not all 1 and some samples fall outside the clip range.
        "logprobs": logprobs + 0.4 * torch.randn(N, generator=g),
        "advantages": torch.randn(N, generator=g),
        "returns": torch.randn(N, generator=g),
        "values": values.flatten() + 0.3 * torch.randn(N, generator=g),
    }
    if aux:
        # Targets anywhere on the board: some land outside the reach mask and
        # must drop out of the loss; about a third of the samples have no target.
        batch["aux_target"] = torch.randint(0, N_HEX, (N,), generator=g)
        batch["aux_valid"] = torch.rand(N, generator=g) < 0.65
    return agent, batch


def grads_of(agent):
    return {n: p.grad.clone() for n, p in agent.named_parameters() if p.grad is not None}


def run(agent, cfg, batch, mb_inds, chunk, **flags):
    agent.zero_grad()
    stats = ppo_minibatch_backward(agent, cfg, batch, mb_inds, chunk, **flags)
    return grads_of(agent), stats


def assert_same_grads(a, b):
    assert a.keys() == b.keys() and a
    for name in a:
        torch.testing.assert_close(a[name], b[name], rtol=1e-4, atol=1e-6, msg=name)


def assert_same_stats(a, b):
    for key in ("pg_loss", "v_loss", "entropy_loss", "approx_kl", "clipfrac"):
        assert float(a[key]) == pytest.approx(float(b[key]), rel=1e-5, abs=1e-7), key
    assert (a["aux"] is None) == (b["aux"] is None)
    if a["aux"]:
        assert a["aux"]["n"] == b["aux"]["n"]
        for key in ("loss", "acc", "uniform_nll"):
            assert a["aux"][key] == pytest.approx(b["aux"][key], rel=1e-5, abs=1e-7), key


def mean_loss_reference(agent, cfg, batch, mb_inds, aux=False):
    """The update as written before chunking: one pass, every term a mean."""
    agent.zero_grad()
    out = agent.get_action_and_value(
        batch["obs"][mb_inds], batch["dest_masks"][mb_inds], batch["facing_masks"][mb_inds],
        batch["actions"][mb_inds],
        **({"return_aux": True, "aux_valid": batch["aux_valid"][mb_inds]} if aux else {}))
    _, newlogprob, entropy, newvalue = out[:4]
    ratio = (newlogprob - batch["logprobs"][mb_inds]).exp()
    adv = batch["advantages"][mb_inds]
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    pg_loss = torch.max(-adv * ratio,
                        -adv * torch.clamp(ratio, 1 - cfg.clip_coef, 1 + cfg.clip_coef)).mean()
    newvalue = newvalue.view(-1)
    if cfg.clip_vloss:
        v_clipped = batch["values"][mb_inds] + torch.clamp(
            newvalue - batch["values"][mb_inds], -cfg.clip_coef, cfg.clip_coef)
        v_loss = 0.5 * torch.max((newvalue - batch["returns"][mb_inds]) ** 2,
                                 (v_clipped - batch["returns"][mb_inds]) ** 2).mean()
    else:
        v_loss = 0.5 * ((newvalue - batch["returns"][mb_inds]) ** 2).mean()
    loss = pg_loss - cfg.ent_coef * entropy.mean() + cfg.vf_coef * v_loss
    aux_loss = None
    if aux:
        aux_loss, _, _ = aux_enemy_loss(out[4], batch["aux_target"][mb_inds], batch["aux_valid"][mb_inds])
        loss = loss + cfg.aux_enemy_coef * aux_loss
    loss.backward()
    return (grads_of(agent), pg_loss.detach(), v_loss.detach(),
            aux_loss.detach() if aux_loss is not None else None)


@pytest.fixture
def mb_inds():
    return np.random.default_rng(3).permutation(N)[:N_MB]


@pytest.mark.parametrize("chunk", [16, 24, 1])
@pytest.mark.parametrize("clip_vloss", [False, True])
def test_chunked_gradient_matches_whole_minibatch(mb_inds, chunk, clip_vloss):
    agent, batch = make_spatial()
    cfg = make_cfg(clip_vloss=clip_vloss)
    whole_g, whole_s = run(agent, cfg, batch, mb_inds, 0)
    chunk_g, chunk_s = run(agent, cfg, batch, mb_inds, chunk)
    assert_same_grads(whole_g, chunk_g)
    assert_same_stats(whole_s, chunk_s)
    assert 0.0 < float(whole_s["clipfrac"]) < 1.0   # the clip is exercised, both sides


@pytest.mark.parametrize("clip_vloss", [False, True])
def test_matches_the_mean_loss_formulation(mb_inds, clip_vloss):
    agent, batch = make_spatial()
    cfg = make_cfg(clip_vloss=clip_vloss)
    ref_g, pg_loss, v_loss, _ = mean_loss_reference(agent, cfg, batch, mb_inds)
    for chunk in (0, 16):
        got_g, stats = run(agent, cfg, batch, mb_inds, chunk)
        assert_same_grads(ref_g, got_g)
        assert float(stats["pg_loss"]) == pytest.approx(float(pg_loss), rel=1e-5, abs=1e-7)
        assert float(stats["v_loss"]) == pytest.approx(float(v_loss), rel=1e-5, abs=1e-7)


@pytest.mark.parametrize("chunk", [16, 24, 1])
def test_auxiliary_head_is_chunked_too(mb_inds, chunk):
    agent, batch = make_spatial(aux=True)
    cfg = make_cfg(aux_enemy_coef=0.5)
    ref_g, _, _, aux_loss = mean_loss_reference(agent, cfg, batch, mb_inds, aux=True)
    whole_g, whole_s = run(agent, cfg, batch, mb_inds, 0, aux_enemy=True)
    chunk_g, chunk_s = run(agent, cfg, batch, mb_inds, chunk, aux_enemy=True)
    assert_same_grads(ref_g, whole_g)
    assert_same_grads(ref_g, chunk_g)
    assert_same_stats(whole_s, chunk_s)
    # Some samples have no target and some targets lie outside the reach mask.
    assert 0 < chunk_s["aux"]["n"] < int(batch["aux_valid"][mb_inds].sum())
    assert chunk_s["aux"]["loss"] == pytest.approx(float(aux_loss), rel=1e-5)
    assert any(n.startswith("aux_head") and g.abs().sum() > 0 for n, g in chunk_g.items())


def test_auxiliary_head_without_any_valid_sample(mb_inds):
    agent, batch = make_spatial(aux=True)
    batch["aux_valid"] = torch.zeros(N, dtype=torch.bool)
    _, stats = run(agent, make_cfg(aux_enemy_coef=0.5), batch, mb_inds, 16, aux_enemy=True)
    assert stats["aux"] is None


def test_flat_agent(mb_inds):
    torch.manual_seed(0)
    agent = Agent(20, 7, hidden_size=16, critic_obs_size=20)
    g = torch.Generator().manual_seed(1)
    obs = torch.rand(N, 20, generator=g)
    masks = torch.rand(N, 7, generator=g) < 0.6
    masks[:, 0] = True
    with torch.no_grad():
        actions, logprobs, _, values = agent.get_action_and_value(obs, masks)
    batch = {"obs": obs, "masks": masks, "actions": actions.float(),
             "logprobs": logprobs + 0.4 * torch.randn(N, generator=g),
             "advantages": torch.randn(N, generator=g), "returns": torch.randn(N, generator=g),
             "values": values.flatten()}
    cfg = make_cfg()
    whole_g, whole_s = run(agent, cfg, batch, mb_inds, 0, hierarchical=False)
    chunk_g, chunk_s = run(agent, cfg, batch, mb_inds, 16, hierarchical=False)
    assert_same_grads(whole_g, chunk_g)
    assert_same_stats(whole_s, chunk_s)
