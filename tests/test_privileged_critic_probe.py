"""tools/analysis/privileged_critic_probe.py: collect on a random-weight checkpoint,
the reply planes against the oracle env's block, return targets, and a mini fit."""
from __future__ import annotations

import dataclasses
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

from megamek_gym.agent import SpatialHierarchicalAgent, spatial_agent_kwargs
from megamek_gym.config import MegaMekConfig
from megamek_gym.observation import (BOARD_CHANNELS, OBS_SIZE, REACH_CHANNELS, REPLY_CHANNELS,
                                     reply_channel_base)

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "privileged_critic_probe", ROOT / "tools/analysis/privileged_critic_probe.py")
pcp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pcp)

WOODLAND = "Map Set 6/16x17 BattleForce 2"
HW = 17 * 16


def _cfg(**kw):
    cfg = MegaMekConfig(backend="sim", board=WOODLAND, use_cnn=True, randomize_start=True,
                        rl_unit="Preta C-PRT-O Invictus", opponent_unit=["Hunchback HBK-4G"],
                        hidden_size=64, max_game_rounds=12, enemy_reach_channels=True, **kw)
    cfg.megamek_dir = "../megamek"
    return cfg


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    d = tmp_path_factory.mktemp("pcp")
    cfg = _cfg(gamma=0.9)
    torch.manual_seed(0)
    agent = SpatialHierarchicalAgent(board_h=17, board_w=16, **spatial_agent_kwargs(dataclasses.asdict(cfg)))
    torch.save({"model": agent.state_dict(), "config": dataclasses.asdict(cfg), "global_step": 0}, d / "p.pt")
    meta = pcp.main(["collect", "--checkpoints", str(d / "p.pt"), "--num-games", "8", "--chunks", "2",
                     "--workers", "1", "--out", str(d / "data")])
    return d, meta


def test_collect(dataset):
    d, meta = dataset
    data, meta2 = pcp.load_dataset(str(d / "data"))
    n = meta["samples"]
    assert meta2["samples"] == n == len(data["reward"]) > 20 and meta["games"] == 8
    assert meta["gamma"] == 0.9 and meta["gae_lambda"] == 0.95
    assert data["obs"].shape == (n, OBS_SIZE + (BOARD_CHANNELS + REACH_CHANNELS) * HW)
    assert data["priv"].shape == (n, REPLY_CHANNELS * HW)
    assert (np.abs(data["priv"]).sum(axis=1) > 0).mean() > 0.9
    # stored game by game, steps counting from 0
    starts = np.flatnonzero(data["step"] == 0)
    assert len(starts) == 8 and (np.diff(data["game"]) >= 0).all()


def test_reply_planes_match_the_oracle_env():
    """The privileged planes are exactly the reply block an oracle env writes for the same state."""
    from megamek_gym.sim.env import MegaMekSimEnv
    plain, oracle = MegaMekSimEnv(config=_cfg()), MegaMekSimEnv(config=_cfg(princess_reply_channels=True))
    base = OBS_SIZE + reply_channel_base() * HW
    rng = np.random.default_rng(0)
    plain.reset(seed=5)
    obs, info = oracle.reset(seed=5)
    for _ in range(6):
        np.testing.assert_array_equal(pcp.reply_planes(plain), obs[base:base + REPLY_CHANNELS * HW])
        dests = np.flatnonzero(info["action_mask"]["dest_mask"])
        dest = int(rng.choice(dests))
        facing = int(np.flatnonzero(info["action_mask"]["facing_mask"][dest])[0])
        plain.step(np.array([dest, facing]))
        obs, _, te, tr, info = oracle.step(np.array([dest, facing]))
        if te or tr:
            break


def test_returns():
    reward = np.array([1.0, 2.0, 3.0, 5.0, 7.0], dtype=np.float32)
    value = np.array([0.5, 0.25, 1.0, 2.0, 4.0], dtype=np.float32)
    game = np.array([0, 0, 0, 1, 1])
    mc, gae = pcp.returns(reward, value, game, gamma=0.5, lam=1.0)
    np.testing.assert_allclose(mc, [1 + 1 + 0.75, 2 + 1.5, 3, 5 + 3.5, 7])
    np.testing.assert_allclose(gae, mc, rtol=1e-6)          # lambda 1: the Monte Carlo return
    _, td = pcp.returns(reward, value, game, gamma=0.5, lam=0.0)
    np.testing.assert_allclose(td, [1 + 0.125, 2 + 0.5, 3, 5 + 2, 7])   # lambda 0: r + gamma * V(s')


def test_split_by_game():
    games = np.repeat(np.arange(20), 3)
    s = pcp.split_by_game(games)
    assert (s["train"].astype(int) + s["val"] + s["test"] == 1).all()
    for a in ("train", "val"):
        assert not set(games[s[a]]) & set(games[s["test"]])


def test_fit(dataset, tmp_path):
    d, _ = dataset
    out = pcp.main(["fit", "--data", str(d / "data"), "--epochs", "1", "--seeds", "1", "--cpu",
                    "--heads", "mean", "--targets", "mc", "--out", str(tmp_path / "fit.json")])
    assert (tmp_path / "fit.json").exists()
    assert [r["inputs"] for r in out["fits"]] == ["actor", "priv", "reward"]
    assert set(out["delta"]["mc"]) == {"actor", "priv", "delta", "reward_control_delta"}
    assert set(out["checkpoint_critic"]) == {"mc", "gae"}
