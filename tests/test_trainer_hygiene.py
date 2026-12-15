"""PPO trainer hygiene (former backlog row 'PPO trainer hygiene', items 2-4).

* The ``losses/*`` scalars (policy / value loss, entropy, approx_kl) are the
  means over every minibatch of the update, as ``losses/clipfrac`` and the
  gradient norms are; until 2026-12-09 they were the last minibatch's values.
  The ``target_kl`` early stop still reads the last minibatch's approx_kl
  (CleanRL's rule; unchanged).
* A batch whose minibatch slicing leaves a one-sample minibatch (a tail of one, or
  minibatches of one throughout) is refused at start
  (``train_ppo.minibatch_layout_error``): its advantage normalisation is
  ``std()`` of one value, NaN; the optimizer step turned every weight NaN and
  the run crashed at the next forward pass (Categorical's logit check).
* The ``agent_target`` fire-target mask (``sim/env.py::spatial_target_mask``)
  no longer masks out a mobile opponent on a decision before it moves: its
  line at the firing phase is not known then (the firing phase's own gate
  decides).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent
MEGAMEK_DIR = str(ROOT.parent / "megamek")   # replaced by the session's --megamek-dir resolution


@pytest.fixture(scope="module", autouse=True)
def _megamek_dir(pytestconfig):
    from megamek_gym.pytest_plugin import megamek_dir_for
    global MEGAMEK_DIR
    MEGAMEK_DIR = str(megamek_dir_for(pytestconfig))


def _config(**over) -> dict:
    cfg = {
        "backend": "sim", "megamek_dir": MEGAMEK_DIR,
        "rl_unit": "Trebuchet TBT-5S", "opponent_unit": "Trebuchet TBT-5S",
        "board": "Map Set 6/16x17 Woodland",
        "randomize_start": True, "swap_start_sides": True,
        "exp_name": "hygiene-test", "cuda": False, "seed": 7,
        "num_envs": 2, "num_steps": 24, "num_minibatches": 3, "update_epochs": 2,
        "max_game_rounds": 6, "target_kl": None,
        "total_timesteps": 2 * 2 * 24, "save_interval": 100,
    }
    cfg.update(over)
    return cfg


# --- (a) loss statistics: means over the update's minibatches -----------------

#: Runs train_ppo.py as ``__main__`` with ``ppo_minibatch_backward`` wrapped to
#: append each minibatch's statistics to $MB_LOG (the wrapper is put in front
#: of the script's main block; nothing else of the script changes).
_MB_LOGGER = r'''
import json, os, sys
path = sys.argv[1]
sys.argv = sys.argv[1:]
src = open(path).read()
marker = 'if __name__ == "__main__":'
assert src.count(marker) == 1
hook = """
def _mb_record(f):
    def g(*a, **k):
        s = f(*a, **k)
        with open(__import__("os").environ["MB_LOG"], "a") as fh:
            fh.write(__import__("json").dumps({n: float(s[n]) for n in
                     ("pg_loss", "v_loss", "entropy_loss", "approx_kl", "clipfrac")}) + "\\n")
        return s
    return g
ppo_minibatch_backward = _mb_record(ppo_minibatch_backward)
"""
code = compile(src.replace(marker, hook + marker), path, "exec")
exec(code, {"__name__": "__main__", "__file__": path})
'''

_LOGGED = {"pg_loss": "losses/policy_loss", "v_loss": "losses/value_loss",
           "entropy_loss": "losses/entropy", "approx_kl": "losses/approx_kl",
           "clipfrac": "losses/clipfrac"}


def test_loss_scalars_are_update_means(tmp_path):
    """Every losses/* scalar of an update = the mean of its minibatches' values
    (2 updates x 2 epochs x 3 minibatches, target_kl off so every update runs
    all of them); controls: the last minibatch's value differs from the mean."""
    cfg = _config()
    (tmp_path / "cfg.yaml").write_text(yaml.safe_dump(cfg))
    (tmp_path / "mb_logger.py").write_text(_MB_LOGGER)
    env = {**os.environ, "MEGAMEK_TORCH_THREADS": "1", "PYTHONPATH": str(ROOT),
           "MB_LOG": str(tmp_path / "mb.jsonl")}
    proc = subprocess.run([sys.executable, "mb_logger.py", str(ROOT / "train_ppo.py"),
                           "--config", "cfg.yaml"], cwd=tmp_path, env=env,
                          capture_output=True, text=True, timeout=600)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    (run,) = list((tmp_path / "runs").glob("hygiene-test__*"))
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    acc = EventAccumulator(str(run), size_guidance={"scalars": 0})
    acc.Reload()

    rows = [json.loads(line) for line in (tmp_path / "mb.jsonl").read_text().splitlines()]
    per_update = cfg["update_epochs"] * cfg["num_minibatches"]
    n_updates = cfg["total_timesteps"] // (cfg["num_envs"] * cfg["num_steps"])
    assert len(rows) == per_update * n_updates
    for key, tag in _LOGGED.items():
        logged = [e.value for e in acc.Scalars(tag)]
        assert len(logged) == n_updates, tag
        differs = 0
        for u in range(n_updates):
            vals = [r[key] for r in rows[u * per_update:(u + 1) * per_update]]
            assert logged[u] == pytest.approx(np.mean(vals), rel=1e-5, abs=1e-7), (tag, u)
            differs += vals[-1] != pytest.approx(np.mean(vals), rel=1e-4, abs=1e-6)
        if key != "clipfrac":   # clipfrac may be 0 in every minibatch
            assert differs, f"{tag}: last minibatch = mean in every update (no control)"


# --- (b) one-sample tail minibatch ------------------------------------------

def test_layout_error_rule():
    import train_ppo
    err = train_ppo.minibatch_layout_error
    # divisible batches and tails of more than one sample train as before
    for b, m in ((4864, 4), (2816, 4), (48, 2), (10, 4), (14, 4), (7, 1), (8, 4)):
        assert err(b, m) is None, (b, m)
    # one-sample tails: batch % (batch // m) == 1
    for b, m in ((9, 4), (10, 3), (17, 8), (129, 4), (4865, 4)):
        assert b % (b // m) == 1
        assert "one-sample tail" in err(b, m), (b, m)
    # one-sample minibatches throughout
    assert "one sample" in err(4, 4) and "one sample" in err(1, 1) and "one sample" in err(5, 3)
    # no minibatch at all
    assert "exceeds" in err(3, 4)
    assert err(8, 0) is not None


def test_layout_rule_matches_the_update_loop():
    """The rule flags exactly the layouts whose update loop (train_ppo's
    ``range(0, batch, batch // num_minibatches)`` slices) has a one-sample
    slice, over every batch up to 300 and num_minibatches up to 16."""
    import train_ppo
    for b in range(1, 301):
        for m in range(1, 17):
            mbs = b // m
            if mbs < 1:
                assert train_ppo.minibatch_layout_error(b, m)
                continue
            sizes = [len(range(b)[s:s + mbs]) for s in range(0, b, mbs)]
            one = 1 in sizes
            assert (train_ppo.minibatch_layout_error(b, m) is not None) == one, (b, m, sizes)


def test_one_sample_minibatch_gradient_is_nan():
    """The mechanism: a one-sample minibatch's normalised advantage is NaN,
    and so is every gradient it accumulates (what the refusal prevents)."""
    import dataclasses
    import train_ppo
    from megamek_gym.agent import SpatialHierarchicalAgent, spatial_agent_kwargs
    from megamek_gym.config import MegaMekConfig
    from megamek_gym.sim.env import MegaMekSimEnv

    cfg = MegaMekConfig(**{k: v for k, v in _config().items()})
    env = MegaMekSimEnv(config=cfg)
    obs, _ = env.reset(seed=3)
    masks = env.action_masks()
    torch.manual_seed(0)
    agent = SpatialHierarchicalAgent(board_h=cfg.resolved_board_height,
                                     board_w=cfg.resolved_board_width,
                                     **spatial_agent_kwargs(dataclasses.asdict(cfg)))
    o = torch.as_tensor(np.asarray(obs), dtype=torch.float32)[None].repeat(2, 1)
    dm = torch.as_tensor(masks["dest_mask"])[None].repeat(2, 1)
    fm = torch.as_tensor(masks["facing_mask"])[None].repeat(2, 1, 1)
    with torch.no_grad():
        action, logprob, _, value = agent.get_action_and_value(o, dm, fm)
    batch = {"obs": o, "logprobs": logprob, "advantages": torch.tensor([0.5, -0.25]),
             "returns": torch.tensor([1.0, 0.0]), "values": value.view(-1), "actions": action,
             "dest_masks": dm, "facing_masks": fm}

    def grads(inds):
        agent.zero_grad()
        stats = train_ppo.ppo_minibatch_backward(agent, cfg, batch, np.asarray(inds), 0)
        return stats, [p.grad for p in agent.parameters() if p.grad is not None]

    stats, g = grads([0, 1])
    assert all(torch.isfinite(x).all() for x in g)
    stats, g = grads([1])
    assert torch.isnan(stats["pg_loss"])
    assert any(torch.isnan(x).any() for x in g)


def test_trainer_refuses_one_sample_tail(tmp_path):
    """num_envs 1 x num_steps 9 in 4 minibatches (slices 2, 2, 2, 2, 1): the
    trainer exits before building envs or a run directory (before 2026-12-09
    it crashed in the first update, at the forward pass after the tail:
    Categorical's check on the NaN logits)."""
    (tmp_path / "cfg.yaml").write_text(yaml.safe_dump(
        _config(num_envs=1, num_steps=9, num_minibatches=4, total_timesteps=9)))
    env = {**os.environ, "MEGAMEK_TORCH_THREADS": "1", "PYTHONPATH": str(ROOT)}
    proc = subprocess.run([sys.executable, str(ROOT / "train_ppo.py"), "--config", "cfg.yaml"],
                          cwd=tmp_path, env=env, capture_output=True, text=True, timeout=300)
    assert proc.returncode != 0
    assert "one-sample tail" in proc.stderr
    assert not (tmp_path / "runs").exists()


def test_checked_in_configs_lay_out():
    """No checked-in training config has a refused layout."""
    import train_ppo
    from megamek_gym.config import MegaMekConfig
    d = MegaMekConfig()
    for path in sorted((ROOT / "configs").rglob("*.yaml")):
        data = yaml.safe_load(path.read_text())
        if not isinstance(data, dict) or "runs" in data or "kind" in data:
            continue
        b = int(data.get("num_envs", d.num_envs)) * int(data.get("num_steps", d.num_steps))
        assert train_ppo.minibatch_layout_error(
            b, int(data.get("num_minibatches", d.num_minibatches))) is None, path


# --- (c) agent_target fire-target mask on decisions before the enemy moves --------

def _target_env(seed: int, **over):
    from megamek_gym.config import MegaMekConfig
    from megamek_gym.sim.env import MegaMekSimEnv
    cfg = MegaMekConfig(**{**{k: v for k, v in _config().items()
                              if k not in ("target_kl",)},
                           "firing_mode": "agent_target", "max_game_rounds": 12, **over})
    env = MegaMekSimEnv(config=cfg)
    env.reset(seed=seed)
    return env


def _random_action(env, rng, masks):
    """A legal (hex, facing, target) action with the target from the mask."""
    W = env.board_width
    hexes = np.flatnonzero(masks["dest_mask"])
    h = int(rng.choice(hexes))
    f = int(rng.choice(np.flatnonzero(masks["facing_mask"][h])))
    t = int(rng.choice(np.flatnonzero(masks["target_mask"][h])))
    return np.array([h, f, t]), (h % W, h // W)


def test_target_mask_before_and_after_the_enemy_moves():
    """Moves-first decisions: the live, mobile opponent's slot is valid at every
    reachable hex. Moves-second decisions (the opponent has moved) and an
    immobile opponent: the slot is the line of sight from the hex to where it
    stands, as before. And the case
    the old mask got wrong is played: a moves-first hex without a line to the
    enemy's pre-move hex from which the RL unit, standing there at the firing
    phase, has a line to the enemy's post-move hex."""
    first = second = missed = 0
    for seed in range(1, 13):
        env = _target_env(seed)
        rng = np.random.default_rng(seed)
        game = env._game
        for _ in range(12):
            masks = env.action_masks()
            tm = masks["target_mask"]
            W = env.board_width
            e = game.opp_unit
            reach = np.flatnonzero(masks["dest_mask"])
            assert tm[reach, 0].all() and not tm[~masks["dest_mask"]].any()
            if game.rl_moves_first and not e.immobile:
                first += 1
                assert tm[reach, 1].all()
            else:
                # the opponent has moved, or will not (immobile: shut down here)
                second += 1
                for h in reach:
                    assert tm[h, 1] == game.los_table.has_los(h % W, h // W, e.x, e.y)
            pre = (e.x, e.y)
            moves_first = game.rl_moves_first
            action, dest = _random_action(env, rng, masks)
            _, _, term, trunc, _ = env.step(action)
            entry = game.round_log[-1] if game.round_log else None
            post = (entry or {}).get("phase_snapshots", {}).get("post_movement")
            if moves_first and post and len(post) > 1 and (post[0]["x"], post[0]["y"]) == dest:
                o = post[1]
                if (not game.los_table.has_los(*dest, *pre)
                        and game.los_table.has_los(*dest, o["x"], o["y"])):
                    missed += 1
            if term or trunc:
                break
    assert first and second
    assert missed, "no moves-first decision found whose enemy moved into the line"


def test_target_mask_immobile_enemy_keeps_the_line():
    """A moves-first decision with the opponent immobile (shut down): it will
    not move, so its slot keeps the line from where it stands."""
    for seed in range(1, 30):
        env = _target_env(seed)
        game = env._game
        if not game.rl_moves_first:
            continue
        e = game.opp_unit
        e.shutdown = True
        tm = env.action_masks()["target_mask"]
        W = env.board_width
        reach = np.flatnonzero(env.action_masks()["dest_mask"])
        vals = [game.los_table.has_los(h % W, h // W, e.x, e.y) for h in reach]
        if all(vals):
            continue
        assert [bool(tm[h, 1]) for h in reach] == vals
        return
    pytest.fail("no moves-first opening with a hex out of the enemy's line")
