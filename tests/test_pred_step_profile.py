"""tools/bench/pred_step_profile.py: the timing wrappers only read the clock (games identical to the
unwrapped games, every wrapper removed afterwards), and every piece of the predicted-reply step is
reached (predictor, plan search, planes) on a random-weight predictor / policy pair."""

from __future__ import annotations

import dataclasses

import pytest
import torch

from megamek_gym.agent import SpatialHierarchicalAgent, spatial_agent_kwargs
from megamek_gym.config import MegaMekConfig
from megamek_gym.sim import env as env_mod
from megamek_gym.sim import pred_reply, reply
from megamek_gym.sim.env import MegaMekSimEnv
from megamek_gym.sim.game import Game
from tools.bench import pred_step_profile as psp

WOODLAND = "Map Set 6/16x17 BattleForce 2"


def _pinned(cls) -> set:
    """Inherited methods that a restore left pinned on ``cls`` itself (setattr of the inherited
    function): they would hide any later patch of the base class."""
    return {n for n, v in vars(cls).items()
            if any(n in vars(b) and vars(b)[n] is v for b in cls.__mro__[1:])}


def _cfg(pred="", **kw):
    cfg = MegaMekConfig(backend="sim", board=WOODLAND, use_cnn=True, randomize_start=True,
                        rl_unit="Preta C-PRT-O Invictus", opponent_unit=["Hunchback HBK-4G"],
                        hidden_size=64, max_game_rounds=6, enemy_reach_channels=True,
                        predicted_reply_channels=pred, **kw)
    cfg.megamek_dir = "../megamek"
    return cfg


def _save(path, cfg):
    torch.manual_seed(0)
    agent = SpatialHierarchicalAgent(board_h=17, board_w=16, **spatial_agent_kwargs(dataclasses.asdict(cfg)))
    torch.save({"model": agent.state_dict(), "config": dataclasses.asdict(cfg), "global_step": 0}, path)


@pytest.fixture(scope="module")
def policy_ckpt(tmp_path_factory):
    d = tmp_path_factory.mktemp("psp")
    _save(d / "pred.pt", _cfg(aux_enemy_coef=0.1))
    _save(d / "policy.pt", _cfg(pred=str(d / "pred.pt")))
    return str(d / "policy.pt")


def test_profile_reaches_every_piece_and_leaves_games_unchanged(policy_ckpt):
    originals = [(MegaMekSimEnv, "step"), (MegaMekSimEnv, "reset"), (Game, "step"),
                 (pred_reply, "compute_pred_replies"), (pred_reply.ReplyPredictor, "_logits"),
                 (reply, "select_weapons_under_heat"), (reply, "expected_damage"),
                 (env_mod, "flatten_observation_spatial")]
    before = [getattr(o, n) for o, n in originals]
    timed = psp.play(policy_ckpt, [1, 2, 3])
    assert [getattr(o, n) for o, n in originals] == before          # wrappers removed
    assert not _pinned(Game) and not _pinned(MegaMekSimEnv)          # nothing pinned
    plain = psp.play(policy_ckpt, [1, 2, 3], timed=False)
    assert timed["games"] == plain["games"]                           # record-only
    ms = timed["ms_per_decision"]
    assert set(ms) == set(psp.COMPONENTS) and all(v >= 0 for v in ms.values())
    assert ms["predictor"] > 0 and ms["plan"] > 0 and ms["sim"] > 0
    assert ms["oracle"] == 0
    assert timed["calls_per_decision"]["plan"] > 0
    assert abs(timed["env_ms_per_decision"] - sum(ms.values())) < 1e-6


def test_random_policy_is_seeded_and_record_only(policy_ckpt):
    a = psp.play(policy_ckpt, [4, 5], policy="random")
    b = psp.play(policy_ckpt, [4, 5], timed=False, policy="random")
    assert a["games"] == b["games"] and a["policy"] == "random"


def test_cli(policy_ckpt, tmp_path, capsys):
    out = tmp_path / "p.json"
    assert psp.main(["--checkpoint", policy_ckpt, "--num-games", "1", "--out", str(out), "--check"]) == 0
    assert "predictor" in capsys.readouterr().out
    assert out.exists()
