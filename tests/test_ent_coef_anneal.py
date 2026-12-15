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


# --- review follow-ups (2026-12-15) ------------------------------------------

def _entropy_grad(agent, batch, mb):
    """Gradient of the entropy term as the loss defines it: the minibatch mean
    of the policy entropy (the loss subtracts ``ent_coef`` times it)."""
    agent.zero_grad()
    _, _, entropy, _ = agent.get_action_and_value(
        batch["obs"][mb], batch["dest_masks"][mb], batch["facing_masks"][mb], batch["actions"][mb])
    entropy.mean().backward()
    return grads_of(agent)


def test_coefficient_sign_and_size_in_the_loss():
    """g(c) = g(0) - c * grad(mean entropy): g(0) - g(c) = c * the entropy gradient
    (an anneal lowers the bonus, not the penalty), and the gradient is linear in c."""
    cfg = make_cfg()
    mb = np.arange(N_MB)
    g = {}
    for c in (0.0, 0.05, 0.1):
        agent, batch = make_spatial(seed=5)
        agent.zero_grad()
        ppo_minibatch_backward(agent, cfg, batch, mb, 0, ent_coef=c)
        g[c] = grads_of(agent)
    agent, batch = make_spatial(seed=5)
    e = _entropy_grad(agent, batch, mb)
    assert g[0.0].keys() == g[0.05].keys() == g[0.1].keys()
    moved = 0
    for k in g[0.0]:
        ek = e.get(k, torch.zeros_like(g[0.0][k]))
        torch.testing.assert_close(g[0.0][k] - g[0.05][k], 0.05 * ek, rtol=1e-4, atol=1e-7)
        torch.testing.assert_close(g[0.1][k] - g[0.05][k], g[0.05][k] - g[0.0][k],
                                   rtol=1e-4, atol=1e-7)
        moved += bool((ek.abs() > 1e-6).any())
    assert moved, "the entropy term has no gradient (no control)"


#: Runs train_ppo.py as __main__ with ppo_minibatch_backward wrapped to append the
#: ent_coef keyword of every call to $MB_LOG (tests/test_trainer_hygiene.py's harness).
_COEF_LOGGER = r'''
import sys
path = sys.argv[1]
sys.argv = sys.argv[1:]
src = open(path).read()
marker = 'if __name__ == "__main__":'
assert src.count(marker) == 1
hook = """
def _coef_record(f):
    def g(*a, **k):
        with open(__import__("os").environ["MB_LOG"], "a") as fh:
            fh.write(repr(k["ent_coef"]) + "\\n")
        return f(*a, **k)
    return g
ppo_minibatch_backward = _coef_record(ppo_minibatch_backward)
"""
exec(compile(src.replace(marker, hook + marker), path, "exec"), {"__name__": "__main__", "__file__": path})
'''


def test_trainer_passes_the_schedule(tmp_path, pytestconfig):
    """A 4-update train_ppo.py run with the anneal set hands ppo_minibatch_backward
    ent_coef_at(cfg, u, 4) on every minibatch of every update u; resumed from its
    update-2 checkpoint, the session's updates 3 and 4 get the same values."""
    import os
    import subprocess
    import sys

    from megamek_gym.pytest_plugin import megamek_dir_for
    n_env, n_steps, epochs, n_mb, n_up = 2, 24, 2, 3, 4
    cfg = {"backend": "sim", "megamek_dir": str(megamek_dir_for(pytestconfig)),
           "rl_unit": "Trebuchet TBT-5S", "opponent_unit": "Trebuchet TBT-5S",
           "board": "Map Set 6/16x17 Woodland", "randomize_start": True, "swap_start_sides": True,
           "exp_name": "ent-anneal-test", "cuda": False, "seed": 7,
           "num_envs": n_env, "num_steps": n_steps, "num_minibatches": n_mb,
           "update_epochs": epochs, "max_game_rounds": 6, "target_kl": None,
           "total_timesteps": n_up * n_env * n_steps, "save_interval": 2,
           "ent_coef": 0.05, "ent_coef_end": 0.005, "ent_anneal_start": 0.25}
    (tmp_path / "cfg.yaml").write_text(yaml.safe_dump(cfg))
    (tmp_path / "logger.py").write_text(_COEF_LOGGER)
    mcfg = MegaMekConfig.from_dict({k: v for k, v in cfg.items() if k != "megamek_dir"})
    want = [ent_coef_at(mcfg, u, n_up) for u in range(1, n_up + 1)]
    assert len(set(want)) == 3            # held, held, then two decayed values

    def train(log, *args):
        env = {**os.environ, "MEGAMEK_TORCH_THREADS": "1", "PYTHONPATH": str(ROOT),
               "MB_LOG": str(tmp_path / log)}
        proc = subprocess.run([sys.executable, "logger.py", str(ROOT / "train_ppo.py"), *args],
                              cwd=tmp_path, env=env, capture_output=True, text=True, timeout=600)
        assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
        return [float(x) for x in (tmp_path / log).read_text().split()]

    per_update = epochs * n_mb
    got = train("fresh.log", "--config", "cfg.yaml")
    assert got == [c for c in want for _ in range(per_update)]

    (run,) = list((tmp_path / "runs").glob("ent-anneal-test__*"))
    mid = run / "checkpoints" / f"step_{2 * n_env * n_steps}.pt"
    assert torch.load(mid, map_location="cpu", weights_only=False)["update"] == 2
    got = train("resumed.log", "--resume", str(mid))
    assert got == [c for c in want[2:] for _ in range(per_update)]


def test_controls_equal_their_sources_and_queue_paths():
    """Each const config = its open_board_retrain_1202 source except exp_name; the
    queue file names existing configs whose seed matches the _s1 / _s2 suffix."""
    d = ROOT / "configs/ent_anneal_1215"
    src_dir = ROOT / "configs/open_board_retrain_1202"
    controls = sorted(d.glob("*_const_s*.yaml"))
    assert len(controls) == 6
    for c in controls:
        cell, s = c.stem.split("_const_")
        src = src_dir / (f"{cell}.yaml" if s == "s1" else f"{cell}_s9402.yaml")
        a, b = yaml.safe_load(c.read_text()), yaml.safe_load(src.read_text())
        assert {k for k in a.keys() | b.keys() if a.get(k) != b.get(k)} == {"exp_name"}, c.name
    queue = yaml.safe_load((ROOT / "configs/queue_ent_anneal_1215.yaml").read_text())
    paths = [r["config"] for r in queue["runs"]]
    assert len(paths) == len(set(paths)) == 18
    assert set(paths) == {str(p.relative_to(ROOT)) for p in d.glob("*.yaml")}
    for p in paths:
        seed = yaml.safe_load((ROOT / p).read_text())["seed"]
        assert seed == {"s1": 9401, "s2": 9402}[Path(p).stem.rsplit("_", 1)[1]], p


def test_run_echo_shows_the_keys():
    """experiments.py show / compare echo IMPORTANT_CONFIG_KEYS: the anneal keys are
    among them, and every key there is a config field."""
    import dataclasses

    from megamek_gym.run_records import IMPORTANT_CONFIG_KEYS
    assert {"ent_coef", "ent_coef_end", "ent_anneal_start"} <= set(IMPORTANT_CONFIG_KEYS)
    assert set(IMPORTANT_CONFIG_KEYS) <= {f.name for f in dataclasses.fields(MegaMekConfig)}
