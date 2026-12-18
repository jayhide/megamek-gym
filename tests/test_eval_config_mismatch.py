"""eval.py warns when ``--config`` gives a checkpoint observation keys (``eval.OBS_KEYS``)
other than its own saved config's: a YAML loads with the current defaults, a checkpoint's
config with ``LEGACY_DEFAULTS`` (e.g. ``obs_divided_java``, default on since 2026-12-17,
off for a checkpoint saved before it), so an old run's training YAML would silently feed
the policy inputs it was not trained on. A warning, not an error: a deliberate ablation
passes --config on purpose."""
from __future__ import annotations

import dataclasses
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from megamek_gym.agent import SpatialHierarchicalAgent
from megamek_gym.config import MegaMekConfig

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("eval_script_mismatch", ROOT / "eval.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)


def _legacy_saved(cfg: MegaMekConfig) -> dict:
    """A checkpoint config saved before obs_divided_java existed."""
    d = dataclasses.asdict(cfg)
    del d["obs_divided_java"]
    return d


def test_mismatch_names_the_key():
    cfg = MegaMekConfig(backend="sim", max_game_rounds=4)
    assert cfg.obs_divided_java is True
    diff = ev.observation_mismatch(cfg, _legacy_saved(cfg))
    assert diff == ["obs_divided_java: --config True, checkpoint False"]
    assert ev.observation_mismatch(cfg, dataclasses.asdict(cfg)) == []
    other = dataclasses.replace(cfg, obs_los_rule=True)      # any observation key
    assert [d.split(":")[0] for d in ev.observation_mismatch(other, dataclasses.asdict(cfg))] \
        == ["obs_los_rule"]
    assert all(hasattr(cfg, k) for k in ev.OBS_KEYS)


@pytest.mark.parametrize("legacy", [True, False])
def test_eval_warns_and_runs(legacy, tmp_path, pytestconfig):
    from megamek_gym.pytest_plugin import megamek_dir_for
    cfg = MegaMekConfig(backend="sim", max_game_rounds=4, megamek_dir=str(megamek_dir_for(pytestconfig)))
    torch.manual_seed(0)
    agent = SpatialHierarchicalAgent(board_h=cfg.resolved_board_height, board_w=cfg.resolved_board_width)
    ckpt = tmp_path / "latest.pt"
    saved = _legacy_saved(cfg) if legacy else dataclasses.asdict(cfg)
    torch.save({"model": agent.state_dict(), "config": saved, "global_step": 0}, ckpt)
    yaml_path = tmp_path / "cfg.yaml"
    cfg.save(yaml_path)
    proc = subprocess.run(
        [sys.executable, str(ROOT / "eval.py"), "--checkpoint", str(ckpt), "--config", str(yaml_path),
         "--num-episodes", "1", "--cuda", "false", "--out", str(tmp_path / "out.json")],
        cwd=ROOT, capture_output=True, text=True, timeout=600,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(
            [str(ROOT)] + [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p])})
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    warned = "obs_divided_java: --config True, checkpoint False" in proc.stderr
    assert warned is legacy, proc.stderr[-3000:]
