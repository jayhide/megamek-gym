"""eval.py's ``--override-facing`` (and ``--random``) in every action layout:
[hex, (mode if jump_mode="action"), facing, (target if firing_mode="agent_target")].

The facing goes in the facing slot, chosen from the destination's (and, with a
mode slot, the chosen mode's) facing mask; the other slots are kept.  Until
2026-12-06 the override wrote the facing into ``action[1]``, the mode slot of
the jump-action layout, and eval.py crashed there.
"""
from __future__ import annotations

import dataclasses
import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from megamek_gym.agent import SpatialHierarchicalAgent, spatial_agent_kwargs
from megamek_gym.config import MegaMekConfig
from megamek_gym.sim.env import MegaMekSimEnv, decode_spatial_action

ROOT = Path(__file__).resolve().parents[1]
MEGAMEK_DIR = str(ROOT.parent / "megamek")   # replaced by the session's --megamek-dir resolution


@pytest.fixture(scope="module", autouse=True)
def _megamek_dir(pytestconfig):
    from megamek_gym.pytest_plugin import megamek_dir_for
    global MEGAMEK_DIR
    MEGAMEK_DIR = str(megamek_dir_for(pytestconfig))
spec = importlib.util.spec_from_file_location("eval_script", ROOT / "eval.py")
eval_script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(eval_script)

LAYOUTS = [("heuristic", "princess"), ("action", "princess"),
           ("heuristic", "agent_target"), ("action", "agent_target")]


def _cfg(jump_mode: str, firing_mode: str) -> MegaMekConfig:
    # the Jenner jumps, so the jump-action layout has jump destinations
    return MegaMekConfig(backend="sim", max_game_rounds=4, randomize_start=True,
                         jump_mode=jump_mode, firing_mode=firing_mode,
                         rl_unit="Jenner JR7-D", opponent_unit="Jenner JR7-D",
                         megamek_dir=MEGAMEK_DIR)


@pytest.fixture(scope="module", params=LAYOUTS, ids=["-".join(p) for p in LAYOUTS])
def checkpoint(request, tmp_path_factory):
    cfg = _cfg(*request.param)
    torch.manual_seed(0)
    d = dataclasses.asdict(cfg)
    agent = SpatialHierarchicalAgent(board_h=cfg.resolved_board_height, board_w=cfg.resolved_board_width,
                                     **spatial_agent_kwargs(d))
    path = tmp_path_factory.mktemp("ckpt") / "latest.pt"
    torch.save({"model": agent.state_dict(), "config": d, "global_step": 1, "run_name": "unit-test"}, path)
    return cfg, agent, path


def test_override_writes_the_facing_slot(checkpoint):
    """On every decision of seeded games of a random-weight agent: the
    override's facing is the legal facing closest to the enemy for the chosen
    destination and mode, and hex, mode and target are the agent's."""
    cfg, agent, _ = checkpoint
    env = MegaMekSimEnv(config=cfg)
    jump = cfg.jump_mode == "action"
    agent_firing = cfg.firing_mode == "agent_target"
    seen_jump_mode = False
    for seed in range(3):
        obs, info = env.reset(seed=seed)
        done = False
        while not done:
            action = eval_script._select_twostage(agent, obs, info["action_mask"], torch.device("cpu"),
                                                  deterministic=False, is_random=False)
            opp = env._game.opp_unit
            new = eval_script.override_facing_toward_enemy(
                action, info["action_mask"], cfg.jump_mode, env._game.board.width, (opp.x, opp.y))
            assert len(new) == len(action) == 2 + jump + agent_firing
            hex_idx, mode, facing, target = decode_spatial_action(new, cfg.jump_mode, agent_firing)
            old_hex, old_mode, _, old_target = decode_spatial_action(action, cfg.jump_mode, agent_firing)
            assert (hex_idx, mode, target) == (old_hex, old_mode, old_target)
            mask = info["action_mask"]["facing_mask"][hex_idx]
            if jump:
                mask = mask[mode]
                seen_jump_mode |= mode == 1
            assert mask[facing]
            w = env._game.board.width
            assert facing == eval_script._facing_toward_enemy(hex_idx % w, hex_idx // w, opp.x, opp.y, mask)
            obs, _, terminated, truncated, info = env.step(new)
            done = terminated or truncated
    assert not jump or seen_jump_mode, "no jump decision in the sample: the mode slot is not exercised"


def _run_eval(*args) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(ROOT / "eval.py"), *args, "--num-episodes", "2",
                           "--no-save", "--cuda", "false", "--megamek-dir", MEGAMEK_DIR],
                          cwd=ROOT, capture_output=True, text=True, timeout=300,
                          env={**__import__("os").environ, "PYTHONPATH": str(ROOT)})


def test_eval_override_facing_runs(checkpoint):
    _, _, path = checkpoint
    proc = _run_eval("--checkpoint", str(path), "--override-facing")
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    assert proc.stdout.count("Episode ") >= 2


def test_eval_random_policy_runs(checkpoint, tmp_path):
    """``--random`` builds an action in the config's layout too."""
    cfg, _, _ = checkpoint
    cfg_path = tmp_path / "cfg.yaml"
    cfg.save(str(cfg_path))
    proc = _run_eval("--random", "--config", str(cfg_path))
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    assert proc.stdout.count("Episode ") >= 2
