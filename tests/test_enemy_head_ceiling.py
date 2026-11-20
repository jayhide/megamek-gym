"""tools/analysis/enemy_head_ceiling.py: collect on random-weight checkpoints, the
by-game split, the probe against the env's predictor, and a mini fit."""
from __future__ import annotations

import dataclasses
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from megamek_gym.agent import SpatialHierarchicalAgent, spatial_agent_kwargs
from megamek_gym.config import MegaMekConfig
from megamek_gym.observation import BOARD_CHANNELS, OBS_SIZE, REACH_CHANNELS

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("enemy_head_ceiling", ROOT / "tools/analysis/enemy_head_ceiling.py")
ehc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ehc)

WOODLAND = "Map Set 6/16x17 BattleForce 2"


def _cfg(**kw):
    cfg = MegaMekConfig(backend="sim", board=WOODLAND, use_cnn=True, randomize_start=True,
                        rl_unit="Preta C-PRT-O Invictus", opponent_unit=["Hunchback HBK-4G"],
                        hidden_size=64, max_game_rounds=20, enemy_reach_channels=True, **kw)
    cfg.megamek_dir = "../megamek"
    return cfg


def _save(path, cfg, seed):
    torch.manual_seed(seed)
    agent = SpatialHierarchicalAgent(board_h=17, board_w=16, **spatial_agent_kwargs(dataclasses.asdict(cfg)))
    torch.save({"model": agent.state_dict(), "config": dataclasses.asdict(cfg), "global_step": 0}, path)


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    d = tmp_path_factory.mktemp("ehc")
    pred = d / "predictor.pt"
    _save(pred, _cfg(aux_enemy_coef=0.1), 0)
    policy = d / "policy.pt"
    _save(policy, _cfg(predicted_reply_channels=str(pred)), 1)
    meta = ehc.main(["collect", "--checkpoints", str(policy), "--num-games", "6", "--chunks", "2",
                     "--workers", "1", "--out", str(d / "data")])
    return d, meta, str(pred)


def test_collect(dataset):
    d, meta, pred = dataset
    data, meta2 = ehc.load_dataset(str(d / "data"))
    assert meta2["samples"] == meta["samples"] == len(data["target"]) > 10
    assert meta["games"] == 6 and meta["predictor"] == pred and not meta["deterministic"]
    assert data["obs"].shape[1] == OBS_SIZE + (BOARD_CHANNELS + REACH_CHANNELS) * 17 * 16       # base | board + reach, no predicted block
    assert set(np.unique(data["game"])) <= set(range(6))
    assert ((0 <= data["facing"]) & (data["facing"] < 6)).all()
    assert ((0 <= data["dest"]) & (data["dest"] < 272)).all()
    assert meta["online_acc"] == round(float(data["hit"].mean()), 4)


def test_split_by_game():
    games = np.repeat(np.arange(40), 5)
    s = ehc.split_by_game(games, seed=3)
    assert (s["train"] | s["val"] | s["test"]).all()
    assert not (s["train"] & s["val"]).any() and not (s["val"] & s["test"]).any()
    for a in ("train", "val"):
        for b in ("val", "test"):
            if a != b:
                assert not set(games[s[a]]) & set(games[s[b]])
    assert s["train"].sum() == 28 * 5 and s["val"].sum() == 6 * 5


def test_frozen_probe_is_the_env_predictor(dataset):
    """The frozen probe scores exactly what the env's online diagnostic scored."""
    d, _, pred = dataset
    data, _ = ehc.load_dataset(str(d / "data"))
    model = ehc.make_probe(pred, "frozen", torch.device("cpu"), 0)
    r = ehc.evaluate(model, data, None, torch.device("cpu"))
    assert r["n"] == len(data["target"])
    assert r["acc"] == pytest.approx(float(data["hit"].mean()), abs=1e-4)
    # The facing embedding starts at zero: same predictions until trained.
    r2 = ehc.evaluate(ehc.make_probe(pred, "finetune+facing", torch.device("cpu"), 0), data, None,
                      torch.device("cpu"))
    assert r2 == r


def test_fit_cli(dataset, tmp_path):
    d, _, _ = dataset
    out = tmp_path / "fit.json"
    ehc.main(["fit", "--data", str(d / "data"), "--greedy", str(d / "data"), "--epochs", "2",
              "--batch", "8", "--variants", "frozen", "finetune+facing", "scratch", "--fractions", "0.5",
              "--cpu", "--out", str(out), "--save", str(tmp_path / "ft" / "latest.pt"),
              "--save-variant", "scratch"])
    # The saved weights load as a predictor and differ from the source's.
    from megamek_gym.sim.pred_reply import ReplyPredictor
    rp = ReplyPredictor(str(tmp_path / "ft" / "latest.pt"), 17, 16,
                        expected_channels=BOARD_CHANNELS + REACH_CHANNELS, jump_mode="heuristic")
    src = torch.load(d / "predictor.pt", weights_only=False)["model"]
    assert any(not torch.equal(v, src[k]) for k, v in rp.agent.state_dict().items())
    res = json.loads(out.read_text())
    assert [v["variant"] for v in res["variants"]] == ["frozen", "finetune+facing", "scratch"]
    for v in res["variants"]:
        assert 0.0 <= v["test"]["acc"] <= 1.0 and v["greedy"]["n"] == res["data"]["samples"]
    assert len(res["variants"][1]["curve"]) == 2
    assert res["fractions"][0]["fraction"] == 0.5
    assert res["fractions"][0]["train_samples"] < res["variants"][1]["train_samples"]
