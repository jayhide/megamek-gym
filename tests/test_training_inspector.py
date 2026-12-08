"""tools/viewer/training_inspector.py: the page shows the trainer's own numbers (no JVM).

Recorded observations and masks are the env's (bit-exact on a replay of the recorded actions),
the displayed distributions reproduce ``get_action_and_value``'s log-probability and value, the
post-game return / advantage follow the trainer's GAE loop, feature and channel names sit on
the indices the encoder writes, and the page embeds the record intact.
"""
from __future__ import annotations

import base64
import dataclasses
import importlib.util
import json
import math
import re
from pathlib import Path

import numpy as np
import pytest
import torch

from megamek_gym.agent import SpatialHierarchicalAgent, masks_to_tensors, spatial_agent_kwargs
from megamek_gym.config import MegaMekConfig
from megamek_gym.observation import (BOARD_CHANNELS, OBS_SIZE, PRED_REPLY_CHANNELS, REACH_CHANNELS,
                                     board_channels_for_jump_mode)
from megamek_gym.sim.env import MegaMekSimEnv

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("training_inspector", ROOT / "tools/viewer/training_inspector.py")
ti = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ti)


def _checkpoint(tmp_path_factory, **overrides) -> Path:
    cfg = MegaMekConfig(backend="sim", max_game_rounds=4, randomize_start=True, **overrides)
    torch.manual_seed(0)
    d = dataclasses.asdict(cfg)
    agent = SpatialHierarchicalAgent(board_h=cfg.resolved_board_height, board_w=cfg.resolved_board_width,
                                     **spatial_agent_kwargs(d))
    path = tmp_path_factory.mktemp("ckpt") / "latest.pt"
    torch.save({"model": agent.state_dict(), "config": d, "global_step": 123, "run_name": "unit-test"}, path)
    return path


def _arr(s: str, dtype) -> np.ndarray:
    return np.frombuffer(base64.b64decode(s), dtype=dtype)


@pytest.fixture(scope="module")
def insp(tmp_path_factory):
    return ti.Inspector(str(_checkpoint(tmp_path_factory, enemy_reach_channels=True)))


@pytest.fixture(scope="module")
def game(insp):
    return insp.play(5, "sample")


def test_recorded_observations_and_masks_are_the_envs(insp, game):
    """Replaying the recorded actions on a fresh env gives the recorded observation, masks
    and reward at every step, bit for bit."""
    env = MegaMekSimEnv(config=insp.cfg)
    obs, info = env.reset(seed=5)
    assert game["steps"], "seed 5 must reach a decision"
    for s in game["steps"]:
        assert np.array_equal(_arr(s["obs"], np.float32), obs.astype(np.float32))
        assert np.array_equal(_arr(s["dest_mask"], np.uint8).astype(bool), info["action_mask"]["dest_mask"])
        assert np.array_equal(_arr(s["facing_mask"], np.uint8).astype(bool),
                              info["action_mask"]["facing_mask"].reshape(-1))
        assert s["round"] == info["round"]
        obs, reward, terminated, truncated, info = env.step(np.array(s["action"]))
        assert s["reward"] == pytest.approx(reward, abs=0)
        assert sum(c["weighted"] for c in s["reward_components"]) == pytest.approx(reward)
        assert (s["terminated"], s["truncated"]) == (terminated, truncated)
    assert terminated or truncated
    assert game["meta"]["episode_return"] == pytest.approx(sum(s["reward"] for s in game["steps"]))


def test_displayed_policy_is_the_trainers(insp, game):
    """Per step: the destination distribution is a distribution on the mask, facing rows are
    distributions on the facing mask, and log-prob / entropy / value equal a fresh
    get_action_and_value on the recorded observation and action."""
    n_hex = insp.agent.n_hexes
    for s in game["steps"]:
        obs_t = torch.tensor(_arr(s["obs"], np.float32).copy()).unsqueeze(0)
        dm = _arr(s["dest_mask"], np.uint8).astype(bool)
        fm = _arr(s["facing_mask"], np.uint8).astype(bool).reshape(n_hex, 6)
        m = masks_to_tensors({"dest_mask": dm, "facing_mask": fm}, torch.device("cpu"))
        action = torch.tensor([s["action"]])
        with torch.no_grad():
            _, lp, ent, val = insp.agent.get_action_and_value(obs_t, m["dest_mask"], m["facing_mask"], action=action)
        assert s["logprob"] == pytest.approx(float(lp[0]), abs=1e-5)
        assert s["logprob_shown"] == pytest.approx(float(lp[0]), abs=ti.CONSISTENCY_TOL)
        assert s["entropy"] == pytest.approx(float(ent[0]), abs=1e-5)
        assert s["value"] == pytest.approx(float(val[0, 0]), abs=1e-5)

        p = _arr(s["dest_p"], np.float32)
        assert p.sum() == pytest.approx(1.0, abs=1e-4) and not p[~dm].any() and (p[dm] > 0).all()
        assert s["n_legal_hexes"] == dm.sum()
        fp = _arr(s["facing_p"], np.float32).reshape(n_hex, 1, 6)[:, 0]
        assert not fp[~fm].any()
        assert np.allclose(fp[dm].sum(1), 1.0, atol=1e-4) and not fp[~dm].any()
        hex_idx, facing = s["action"]
        assert math.log(p[hex_idx]) + math.log(fp[hex_idx, facing]) == pytest.approx(s["logprob"], abs=1e-4)
        # unmasked logits are the head's output: softmax over the legal ones is dest_p
        logits = torch.tensor(_arr(s["dest_logits"], np.float32).copy())
        assert torch.allclose(torch.softmax(logits.masked_fill(~torch.tensor(dm), -1e8), -1),
                              torch.tensor(p.copy()), atol=1e-5)
        mv = s["move"]
        assert (mv["y"] * insp.env.board_width + mv["x"], mv["facing"]) == (hex_idx, facing)


def test_seeded_game_repeats_and_greedy_is_argmax(insp, game):
    again = insp.play(5, "sample")
    assert [s["action"] for s in again["steps"]] == [s["action"] for s in game["steps"]]
    assert again["steps"][0]["obs"] == game["steps"][0]["obs"]
    greedy = insp.play(5, "greedy")
    for s in greedy["steps"]:
        assert s["action"] == s["greedy_action"]
        p = _arr(s["dest_p"], np.float32)
        assert s["action"][0] == int(p.argmax())


def test_gae_matches_the_trainer_loop(game):
    """episode_gae against train_ppo.py's loop on a one-env rollout that ends with the
    episode (next_done = 1)."""
    gamma, lam = game["meta"]["gamma"], game["meta"]["gae_lambda"]
    rewards = torch.tensor([s["reward"] for s in game["steps"]], dtype=torch.float64)
    values = torch.tensor([s["value"] for s in game["steps"]], dtype=torch.float64)
    n = len(rewards)
    dones = torch.zeros(n, dtype=torch.float64)     # dones_buf[t]: the obs at t starts an episode
    next_done, next_value = 1.0, 123.0              # bootstrap value must be ignored
    adv = torch.zeros(n, dtype=torch.float64)
    last = 0.0
    for t in reversed(range(n)):
        if t == n - 1:
            nextnonterminal, nextvalues = 1.0 - next_done, next_value
        else:
            nextnonterminal, nextvalues = 1.0 - dones[t + 1], values[t + 1]
        delta = rewards[t] + gamma * nextvalues * nextnonterminal - values[t]
        adv[t] = last = delta + gamma * lam * nextnonterminal * last
    for t, s in enumerate(game["steps"]):
        assert s["advantage"] == pytest.approx(float(adv[t]))
        assert s["critic_target"] == pytest.approx(float(adv[t] + values[t]))
        assert s["return"] == pytest.approx(sum(gamma ** k * float(rewards[t + k]) for k in range(n - t)))
    assert game["steps"][-1]["td_error"] == pytest.approx(float(rewards[-1] - values[-1]))


def test_feature_names_sit_on_the_encoded_indices(insp, game):
    names = [b["name"] for b in game["base"]]
    assert len(names) == OBS_SIZE == game["obs_size"]
    cfg, w, h = insp.cfg, insp.env.board_width, insp.env.board_height
    for s in game["steps"]:
        obs = _arr(s["obs"], np.float32)
        rl = next(u for u in s["units"] if u["owner"] == game["meta"]["rl_owner"])
        en = next(u for u in s["units"] if u["owner"] != game["meta"]["rl_owner"])
        for off, u in ((0, rl), (60, en)):
            assert names[off] == "x" and obs[off] == pytest.approx(u["x"] / w)
            assert obs[off + 1] == pytest.approx(u["y"] / h)
            assert names[off + 2 + u["facing"]] == f"facing {ti.FACINGS[u['facing']]}" and obs[off + 2 + u["facing"]] == 1
            assert obs[off + names.index("heat")] == pytest.approx(min(u["heat"], 30) / 30)
            assert obs[off + names.index("prone")] == float(u["prone"])
            ct = next(l for l in u["locs"] if l["loc"] == "CT")
            assert obs[off + names.index("CT armor")] == pytest.approx(ct["armor"] / ct["armor_max"])
        assert obs[names.index("RL moves first")] == float(s["rl_moves_first"])
        assert obs[names.index("round")] == pytest.approx(s["round"] / cfg.max_game_rounds)
        # channels: location planes hold the units, the reachable plane is the destination mask
        ch = obs[OBS_SIZE:].reshape(len(game["channels"]), h * w)
        cn = [c["name"] for c in game["channels"]]
        assert ch[cn.index("self location")].argmax() == rl["y"] * w + rl["x"]
        assert ch[cn.index("enemy 1 location")].argmax() == en["y"] * w + en["x"]
        assert np.array_equal(ch[cn.index("reachable")] > 0, _arr(s["dest_mask"], np.uint8).astype(bool))
        assert ch[cn.index("enemy reachable")].sum() >= 1


@pytest.mark.parametrize("kw", [
    {}, {"jump_mode": "action"}, {"enemy_reach_channels": True},
    {"princess_reply_channels": True, "enemy_reach_channels": True, "jump_mode": "action"},
])
def test_channel_specs_cover_the_layout(kw):
    cfg = MegaMekConfig(backend="sim", **kw)
    specs = ti.channel_specs(cfg)
    assert len(specs) == board_channels_for_jump_mode(
        cfg.jump_mode, cfg.princess_reply_channels, cfg.enemy_reach_channels)
    assert len({s["name"] for s in specs}) == len(specs)


@pytest.mark.parametrize("fill, flag", [("zero", False), ("stay", True)])
def test_channel_specs_known_reply(fill, flag):
    """``known_reply_channels``: the predicted-reply block's place and width (4, 5 with the flag),
    its planes named as the known-reply block's, the fill named in their description."""
    cfg = MegaMekConfig(backend="sim", enemy_reach_channels=True, known_reply_channels=True,
                        known_reply_fill=fill, known_reply_flag=flag)
    specs = ti.channel_specs(cfg)
    n = BOARD_CHANNELS + REACH_CHANNELS + PRED_REPLY_CHANNELS + flag
    assert len(specs) == n == board_channels_for_jump_mode("heuristic", False, True, True, flag)
    assert len({s["name"] for s in specs}) == len(specs)
    names = [s["name"] for s in specs]
    tail = names[BOARD_CHANNELS + REACH_CHANNELS:]
    assert tail[:4] == ["known reply: distance at firing", "known reply: LOS at firing",
                        "known reply: expected damage taken", "known reply: expected damage dealt"]
    assert tail[4:] == (["known reply: known"] if flag else [])
    assert {s["group"] for s in specs[BOARD_CHANNELS + REACH_CHANNELS:]} == {"Known reply"}
    assert not any(nm.startswith("predicted reply") for nm in names)
    word = "staying" if fill == "stay" else "0 when"
    assert all(word in s["desc"] for s in specs[BOARD_CHANNELS + REACH_CHANNELS:][:4])


def test_jump_action_checkpoint(tmp_path_factory):
    """Mode stage (jump_mode="action"): per-hex mode and per-mode facing distributions, and
    the three-stage log-probability still matches (checked inside play)."""
    insp = ti.Inspector(str(_checkpoint(tmp_path_factory, jump_mode="action",
                                        rl_unit="Jenner JR7-D", opponent_unit="Jenner JR7-D")))
    g = insp.play(2, "sample")
    n_hex = insp.agent.n_hexes
    assert g["steps"] and g["meta"]["jump_mode"] == "action"
    for s in g["steps"]:
        assert len(s["action"]) == 3
        mp = _arr(s["mode_p"], np.float32).reshape(n_hex, 2)
        mm = _arr(s["mode_mask"], np.uint8).astype(bool).reshape(n_hex, 2)
        dm = _arr(s["dest_mask"], np.uint8).astype(bool)
        assert not mp[~mm].any() and np.allclose(mp[dm].sum(1), 1.0, atol=1e-4)
        fp = _arr(s["facing_p"], np.float32).reshape(n_hex, 2, 6)
        assert np.allclose(fp[mm].sum(1), 1.0, atol=1e-4) and not fp[~mm].any()
        assert s["logprob_shown"] == pytest.approx(s["logprob"], abs=ti.CONSISTENCY_TOL)


def test_mismatch_aborts(insp, monkeypatch):
    """A displayed distribution that disagrees with the trainer's log-probability is never shown."""
    monkeypatch.setattr(ti, "displayed_logprob", lambda *a, **k: -99.0)
    with pytest.raises(RuntimeError, match="disagree"):
        insp.play(5, "sample")


def test_cli_writes_a_page_with_the_record(tmp_path_factory, tmp_path):
    ckpt = _checkpoint(tmp_path_factory)
    out = tmp_path / "page.html"
    assert ti.main(["--checkpoint", str(ckpt), "--seeds", "3", "4", "--mode", "greedy",
                    "--output", str(out), "--no-open"]) == 0
    html = out.read_text()
    assert "/*__DATA__*/" not in html and html.count("</script>") == 1
    payload = re.search(r"const DATA = (.*?);\nconst FAC", html, re.S).group(1)
    data = json.loads(payload.replace("<\\/", "</"))
    assert [g["meta"]["seed"] for g in data["games"]] == [3, 4]
    assert all(g["meta"]["mode"] == "greedy" and g["meta"]["run"] == "unit-test" for g in data["games"])
    assert data["facings"] == ti.FACINGS
