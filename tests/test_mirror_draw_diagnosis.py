"""tools/analysis/mirror_draw_diagnosis.py: replay-and-classify on a random-agent checkpoint."""
from __future__ import annotations

import dataclasses
import importlib.util
import json
from pathlib import Path

import pytest
import torch

from megamek_gym.agent import SpatialHierarchicalAgent
from megamek_gym.config import MegaMekConfig

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("mirror_draw_diagnosis", ROOT / "tools/analysis/mirror_draw_diagnosis.py")
mdd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mdd)

KINDS = {"WIN", "LOSS", "DRAW never-met", "DRAW one-sided", "DRAW stalled"}


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory):
    cfg = MegaMekConfig(backend="sim", max_game_rounds=3, use_cnn=True, randomize_start=True)
    torch.manual_seed(0)
    agent = SpatialHierarchicalAgent(board_h=cfg.resolved_board_height, board_w=cfg.resolved_board_width)
    path = tmp_path_factory.mktemp("ckpt") / "latest.pt"
    torch.save({"model": agent.state_dict(), "config": dataclasses.asdict(cfg), "global_step": 0}, path)
    return path


def test_games_are_classified_and_reproducible(ckpt):
    cfg, games = mdd.run(str(ckpt), num_games=3, seed_base=7)
    assert cfg.max_game_rounds == 3 and [g["seed"] for g in games] == [7, 8, 9]
    for g in games:
        assert g["kind"] in KINDS and g["outcome"] in {"WIN", "LOSS", "DRAW"}
        assert 1 <= g["rounds"] <= 3 and g["rl_dmg"] >= 0 and g["opp_dmg"] >= 0
        assert 0 <= g["rl_bldg_frac"] <= 1 and g["dist_min"] is not None and g["dist_min"] >= 0
        assert 0 <= g["los_frac"] <= 1 and 0 <= g["rl_static_frac"] <= 1 and 0 <= g["opp_static_frac"] <= 1
        assert len(g["rl_start"]) == 2 and len(g["opp_start"]) == 2 and g["rl_start"] != g["opp_start"]
        assert len(g["rl_end"]) == 2 and len(g["opp_end"]) == 2
        assert g["rl_ammo_left"] >= 0 and g["opp_ammo_left"] >= 0
        if g["outcome"] == "DRAW":
            assert g["kind"].startswith("DRAW ")
            if g["rl_dmg"] == 0 and g["opp_dmg"] == 0:
                assert g["kind"] == "DRAW never-met"
    # same seed, same game: the per-game record is a deterministic function of the env seed
    _, again = mdd.run(str(ckpt), num_games=1, seed_base=8)
    assert again[0] == games[1]


def test_summary_and_cli(ckpt, tmp_path, capsys):
    _, games = mdd.run(str(ckpt), num_games=2, seed_base=1)
    s = mdd.summarize(games)
    assert s["games"] == 2 and sum(s["kinds"].values()) == 2
    assert set(s) >= {"all", "draws", "decided", "draw_seeds", "loss_seeds", "win_seeds"}
    by_start = s["draws_by_opp_start"]
    assert sum(n for _, n in by_start.values()) == 2
    assert sum(d for d, _ in by_start.values()) == sum(g["outcome"] == "DRAW" for g in games)
    out = tmp_path / "d.json"
    assert mdd.main(["--checkpoint", str(ckpt), "--num-games", "2", "--seed-base", "1", "--out", str(out)]) == 0
    text = capsys.readouterr().out
    assert "2 games" in text and "outcomes:" in text
    rec = json.loads(out.read_text())
    assert rec["summary"]["games"] == 2 and len(rec["games"]) == 2 and rec["games"][0]["seed"] == 1
