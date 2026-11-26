"""tools/analysis/fire_variants.py: scripted RL firing variants under a frozen checkpoint."""
from __future__ import annotations

import dataclasses
import importlib.util
from pathlib import Path

import pytest
import torch

import megamek_gym.sim.firing as firing
from megamek_gym.agent import SpatialHierarchicalAgent
from megamek_gym.config import MegaMekConfig
from megamek_gym.sim.game_combat import CombatPhaseMixin
from megamek_gym.sim.unit import UNIT_TEMPLATES, Unit

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("fire_variants", ROOT / "tools/analysis/fire_variants.py")
fv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fv)

JENNER = "Jenner JR7-D"


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory):
    cfg = MegaMekConfig(backend="sim", rl_unit=JENNER, opponent_unit=JENNER, max_game_rounds=6,
                        use_cnn=True, randomize_start=True, board="Map Set 6/16x17 Woodland")
    torch.manual_seed(0)
    agent = SpatialHierarchicalAgent(board_h=cfg.resolved_board_height, board_w=cfg.resolved_board_width)
    path = tmp_path_factory.mktemp("ckpt") / "latest.pt"
    torch.save({"model": agent.state_dict(), "config": dataclasses.asdict(cfg), "global_step": 0}, path)
    return path


def _duel(dist=3, heat=6):
    from megamek_gym.sim.board import BOARD
    from megamek_gym.sim.los import LosTable
    a = Unit(template=UNIT_TEMPLATES[JENNER], entity_id=1, owner=0)
    t = Unit(template=UNIT_TEMPLATES[JENNER], entity_id=2, owner=1)
    a.x, a.y, a.facing = 7, 5, 3
    t.x, t.y, t.facing = 7, 5 + dist, 0
    a.heat = heat
    return a, t, BOARD, LosTable(BOARD)


def test_variant_plans_change_only_their_input():
    a, t, board, los = _duel(heat=6)
    p = fv.variant_plan("princess", a, t, board, los)
    assert p == firing.best_firing_plan(a, t, board, los)
    alpha = fv.variant_plan("alpha", a, t, board, los)
    cool = fv.variant_plan("cool", a, t, board, los)
    assert fv.variant_plan("none", a, t, board, los) == firing.FirePlan()
    # Hot Jenner: no overheat penalty fires more heat, the cool plan less.
    assert alpha.heat >= p.heat >= cool.heat
    assert alpha.heat > cool.heat
    neutral = fv.variant_plan("neutral", a, t, board, los)
    assert cool.heat > a.heat_capacity - a.heat   # a soft penalty: worth running hot here
    assert 0 < neutral.heat <= a.heat_capacity - a.heat
    assert firing._OVERHEAT_DISUTILITY == 5.0
    # Patches are restored.
    assert firing.heat_tolerance(a) == a.heat_capacity - a.heat + 5
    assert firing.ammo_conservation_threshold(None) == firing._NON_AMMO_TO_HIT_THRESHOLD


def test_hold_ammo_only_drops_ammo_weapons():
    a, t, board, los = _duel(dist=8, heat=0)
    ammo = {i for i in range(len(a.template.weapons)) if a.shots_left_for(i) is not None}
    assert ammo  # the Jenner's SRM 4
    p = fv.variant_plan("princess", a, t, board, los)
    h = fv.variant_plan("hold_ammo", a, t, board, los)
    assert ammo & set(p.weapons)          # Princess fires the SRM at long range (TN 8)...
    assert not ammo & set(h.weapons)      # ...the variant holds it
    assert set(h.weapons) == set(p.weapons) - ammo


def test_hook_installs_and_restores(ckpt):
    saved = CombatPhaseMixin._fire_plan
    with fv.variant_fire_control():
        assert CombatPhaseMixin._fire_plan is fv._fire_plan_patched
    assert CombatPhaseMixin._fire_plan is saved


def test_princess_variant_is_the_unpatched_game(ckpt):
    r = fv.Runner(str(ckpt))
    patched = r.run("princess", 3, 21)
    # Same games without the hook installed.
    import megamek_gym.oracle as oracle
    env = r.worker.env
    for g in patched:
        obs, info = env.reset(seed=g["seed"])
        done = False
        while not done:
            enc = oracle.EncodedState(obs=obs, masks=info["action_mask"], lookup=env._hex_move_lookup)
            obs, _, te, tr, info = env.step(r.worker.greedy_actions([enc])[0])
            done = te or tr
        assert len(env._game.round_log) == g["rounds"]
        assert fv.OUTCOME_MAP.get(info.get("game_outcome", 0), "DRAW") == g["outcome"]


def test_variants_seeded_and_none_never_fires(ckpt):
    r = fv.Runner(str(ckpt), rollouts=2, max_rollout_rounds=3)
    a = r.run("cool", 2, 31)
    b = r.run("cool", 2, 31)
    assert a == b
    none = r.run("none", 2, 31)
    assert all(g["rl_dmg"] == 0 for g in none)
    s = r.run("search", 2, 31)
    assert [g["seed"] for g in s] == [31, 32]
    assert all(set(g["picks"]) <= set(fv.SEARCH_SET) for g in s)
    summ = fv.summarize(s)
    assert summ["games"] == 2 and "non_princess_choices" in summ
    p = fv.paired(a, none)
    assert set(p) == {"d_win", "se_win", "d_wl", "se_wl", "changed_games"}


def test_cli(ckpt, tmp_path):
    out = tmp_path / "x.json"
    assert fv.main(["--checkpoint", str(ckpt), "--num-games", "2", "--variants", "princess,alpha",
                    "--out", str(out)]) == 0
    import json
    rec = json.loads(out.read_text())
    assert set(rec["variants"]) == {"princess", "alpha"} and "paired" in rec["variants"]["alpha"]


def test_search_over_princess_only_is_the_princess_game(ckpt, monkeypatch):
    r = fv.Runner(str(ckpt), rollouts=2, max_rollout_rounds=3)
    base = r.run("princess", 2, 41)
    monkeypatch.setattr(fv, "SEARCH_SET", ("princess",))
    s = r.run("search", 2, 41)
    for b, g in zip(base, s):
        assert g["non_princess"] == 0 and g["searched"] == 0
        assert {k: b[k] for k in b} == {k: g[k] for k in b}
