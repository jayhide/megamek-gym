"""Entropy-coefficient anneal (D-015, docs/experiments/2026-12-15-ent-coef-anneal.md):
``ent_coef_end`` / ``ent_anneal_start`` config keys, ``train_ppo.ent_coef_at`` schedule and the
coefficient ``ppo_minibatch_backward`` applies. Unset, the trainer uses ``cfg.ent_coef`` itself
on every update (the whole-trainer bit-identity run is in the entry)."""
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from megamek_gym.config import MegaMekConfig
from tests.test_update_chunk import N_MB, grads_of, make_cfg, make_spatial
from train_ppo import ent_coef_at, ppo_minibatch_backward

ROOT = Path(__file__).resolve().parent.parent
N_UP = 616   # updates of a 3M-step scoreboard run (38 envs x 128 steps)


def test_default_is_constant_ent_coef():
    cfg = MegaMekConfig()
    assert cfg.ent_coef_end is None and cfg.ent_anneal_start == 0.0
    for u in (1, 2, 308, N_UP):
        assert ent_coef_at(cfg, u, N_UP) is cfg.ent_coef


def test_linear_from_start():
    cfg = MegaMekConfig(ent_coef=0.05, ent_coef_end=0.005)
    assert ent_coef_at(cfg, 1, N_UP) == pytest.approx(0.05)
    assert ent_coef_at(cfg, 309, N_UP) == pytest.approx(0.0275)          # progress 0.5
    assert ent_coef_at(cfg, N_UP, N_UP) == pytest.approx(0.005 + 0.045 / N_UP)
    vals = [ent_coef_at(cfg, u, N_UP) for u in range(1, N_UP + 1)]
    assert all(a > b for a, b in zip(vals, vals[1:]))


def test_late_start_holds_then_decays():
    cfg = MegaMekConfig(ent_coef=0.05, ent_coef_end=0.005, ent_anneal_start=0.5)
    for u in (1, 100, 309):                                              # progress <= 0.5
        assert ent_coef_at(cfg, u, N_UP) == pytest.approx(0.05)
    assert ent_coef_at(cfg, 463, N_UP) == pytest.approx(0.0275)          # progress 0.75
    assert ent_coef_at(cfg, N_UP, N_UP) == pytest.approx(0.005 + 0.045 * 2 / N_UP)


@pytest.mark.parametrize("kw", [dict(ent_coef_end=-0.01), dict(ent_coef_end=0.005, ent_anneal_start=1.0),
                                dict(ent_coef_end=0.005, ent_anneal_start=-0.1),
                                dict(ent_anneal_start=0.5)])
def test_validation(kw):
    with pytest.raises(ValueError):
        MegaMekConfig(**kw)


def test_yaml_round_trip_and_old_configs(tmp_path):
    cfg = MegaMekConfig(ent_coef_end=0.005, ent_anneal_start=0.5)
    cfg.save(tmp_path / "c.yaml")
    back = MegaMekConfig.load(tmp_path / "c.yaml")
    assert (back.ent_coef_end, back.ent_anneal_start) == (0.005, 0.5)
    # a config saved before the keys existed loads with the constant coefficient
    data = yaml.safe_load((ROOT / "configs/open_board_retrain_1202/jenner_desert.yaml").read_text())
    assert "ent_coef_end" not in data
    old = MegaMekConfig.from_saved(data)
    assert old.ent_coef_end is None and ent_coef_at(old, 600, N_UP) is old.ent_coef


def test_minibatch_uses_the_passed_coefficient():
    """None and cfg.ent_coef give the same gradient bit for bit; another value
    changes it by exactly the entropy term's gradient."""
    cfg = make_cfg()
    mb = np.arange(N_MB)
    out = {}
    for name, coef in (("none", None), ("same", cfg.ent_coef), ("low", 0.005)):
        agent, batch = make_spatial(seed=3)
        agent.zero_grad()
        stats = ppo_minibatch_backward(agent, cfg, batch, mb, 0, ent_coef=coef)
        out[name] = (grads_of(agent), stats)
    g_none, g_same, g_low = out["none"][0], out["same"][0], out["low"][0]
    assert all(torch.equal(g_none[k], g_same[k]) for k in g_none)
    assert any(not torch.equal(g_none[k], g_low[k]) for k in g_none)
    # the logged losses do not depend on the coefficient
    for key in ("pg_loss", "v_loss", "entropy_loss"):
        assert float(out["none"][1][key]) == float(out["low"][1][key])


def test_queue_configs():
    """The experiment's arms differ from their control only in the anneal keys and exp_name."""
    d = ROOT / "configs/ent_anneal_1215"
    controls = sorted(d.glob("*_const_s*.yaml"))
    assert controls
    for c in controls:
        base = yaml.safe_load(c.read_text())
        assert "ent_coef_end" not in base and base["ent_coef"] == 0.05
        for arm, keys in (("lin", {"ent_coef_end": 0.005}),
                          ("late", {"ent_coef_end": 0.005, "ent_anneal_start": 0.5})):
            other = yaml.safe_load((d / c.name.replace("_const_", f"_{arm}_")).read_text())
            diff = {k for k in base.keys() | other.keys() if base.get(k) != other.get(k)}
            assert diff == {"exp_name", *keys}
            assert all(other[k] == v for k, v in keys.items())
            MegaMekConfig.from_dict(other)
