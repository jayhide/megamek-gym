"""tools/analysis/heat_capacity_effect.py: the four heat-sink x ammo rule arms on a random-agent checkpoint."""
from __future__ import annotations

import dataclasses
import importlib.util
import json
from pathlib import Path

import pytest
import torch

import megamek_gym.sim.unit as sim_unit
from megamek_gym.agent import SpatialHierarchicalAgent
from megamek_gym.config import MegaMekConfig

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("heat_capacity_effect", ROOT / "tools/analysis/heat_capacity_effect.py")
hce = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hce)

PRETA = "Preta C-PRT-O Invictus"


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory):
    cfg = MegaMekConfig(backend="sim", rl_unit=PRETA, opponent_unit="Hunchback HBK-4G", max_game_rounds=4,
                        use_cnn=True, randomize_start=True)
    torch.manual_seed(0)
    agent = SpatialHierarchicalAgent(board_h=cfg.resolved_board_height, board_w=cfg.resolved_board_width)
    path = tmp_path_factory.mktemp("ckpt") / "latest.pt"
    torch.save({"model": agent.state_dict(), "config": dataclasses.asdict(cfg), "global_step": 0}, path)
    return path


def test_legacy_patch_applies_and_restores():
    assert sim_unit.UNIT_TEMPLATES[PRETA].heat_sink_capacity == 2
    before = dict(sim_unit.UNIT_TEMPLATES)
    with hce.legacy_single_sinks():
        assert all(t.heat_sink_capacity == 1 for t in sim_unit.UNIT_TEMPLATES.values())
        u = sim_unit.Unit(template=sim_unit.UNIT_TEMPLATES[PRETA], entity_id=1, owner=0)
        assert u.heat_capacity == 11
    assert sim_unit.UNIT_TEMPLATES == before
    with pytest.raises(RuntimeError):
        with hce.legacy_single_sinks():
            raise RuntimeError("boom")
    assert sim_unit.UNIT_TEMPLATES == before


def test_legacy_ammo_patch_applies_and_restores():
    saved = (sim_unit.Unit.has_ammo_for, sim_unit.Unit.consume_ammo)
    hbk = sim_unit.Unit(template=sim_unit.UNIT_TEMPLATES["Hunchback HBK-4G"], entity_id=1, owner=0)
    ac20 = next(i for i, w in enumerate(hbk.template.weapons) if w.name == "AC/20")
    total = sum(hbk.ammo_remaining)
    with hce.legacy_infinite_ammo():
        for _ in range(total + 3):
            assert hbk.has_ammo_for(ac20)
            hbk.consume_ammo(ac20)
        assert sum(hbk.ammo_remaining) == total  # never spent
    assert (sim_unit.Unit.has_ammo_for, sim_unit.Unit.consume_ammo) == saved
    for _ in range(total):
        assert hbk.has_ammo_for(ac20)
        hbk.consume_ammo(ac20)
    assert not hbk.has_ammo_for(ac20)  # finite again outside the patch


def test_arm_table():
    assert hce.ARMS == {"trained": (True, True), "ammo": (True, False), "heat": (False, True), "fixed": (False, False)}


def test_arms_play_the_same_seeds_and_are_reproducible(ckpt):
    cfg, fixed = hce.run_arm("fixed", str(ckpt), 3, 11)
    _, legacy = hce.run_arm("trained", str(ckpt), 3, 11)
    assert cfg.rl_unit == PRETA
    assert [g["seed"] for g in fixed] == [g["seed"] for g in legacy] == [11, 12, 13]
    for g in fixed + legacy:
        assert g["outcome"] in {"WIN", "LOSS", "DRAW"} and 1 <= g["rounds"] <= 4
        assert 0 <= g["rl_multi_rounds"] <= g["rl_fire_rounds"] <= g["rounds"]
        assert g["rl_weapons"] >= g["rl_fire_rounds"] and g["rl_weapons"] <= 2 * g["rl_fire_rounds"]
    _, again = hce.run_arm("fixed", str(ckpt), 1, 12)
    assert again[0] == fixed[1]
    with pytest.raises(ValueError):
        hce.run_arm("nope", str(ckpt), 1, 1)


def test_summary_and_cli(ckpt, tmp_path, capsys):
    _, games = hce.run_arm("fixed", str(ckpt), 2, 1)
    s = hce.summarize(games)
    assert s["games"] == 2 and s["win"] + s["loss"] + s["draw"] == 2
    assert s["win_pct"] + s["loss_pct"] + s["draw_pct"] == pytest.approx(100.0)
    assert hce.summarize([])["games"] == 0
    out = tmp_path / "e.json"
    assert hce.main(["--checkpoint", str(ckpt), "--num-games", "2", "--arms", "trained,ammo,heat,fixed",
                     "--seed-base", "1", "--out", str(out)]) == 0
    text = capsys.readouterr().out
    assert "trained n=2" in text and "fixed   n=2" in text
    rec = json.loads(out.read_text())
    assert rec["rl_unit"] == PRETA and set(rec["arms"]) == set(hce.ARMS)
    assert all(len(a["games"]) == 2 for a in rec["arms"].values())
