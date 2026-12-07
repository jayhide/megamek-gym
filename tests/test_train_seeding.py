"""A training run is a deterministic function of its config ``seed``.

Every RNG a training env worker owns (the game's dice stream, from which
Princess's tie-break seed is read; the deployment / side-swap stream; the
predicted-reply dose stream) is seeded from ``train_ppo.env_stream_seed``
(config seed, env index, first update), so two runs with one config produce
the same games, weights and logged scalars; another seed or env index gives
another stream.  The trainer's own RNGs (torch / numpy / ``random``) take
``train_ppo.trainer_seed`` (the config seed on a fresh run, a hash of it and
the first update on a resume).  ``eval.py``'s seeding (``env.reset(seed=...)``) is unchanged.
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

#: Scalars that measure wall time or the machine, not the run.
_TIMING_PREFIXES = ("timing/", "sys/", "charts/SPS")


def _config(seed: int) -> dict:
    return {
        "backend": "sim", "megamek_dir": MEGAMEK_DIR,
        "rl_unit": "Trebuchet TBT-5S", "opponent_unit": "Trebuchet TBT-5S",
        "board": "Map Set 6/16x17 Woodland",
        "randomize_start": True, "swap_start_sides": True,
        "exp_name": "seeding-test", "cuda": False, "seed": seed,
        "num_envs": 2, "num_steps": 24, "num_minibatches": 2, "update_epochs": 2,
        "max_game_rounds": 6,   # several games per env per rollout: auto-resets
        "total_timesteps": 2 * 24 * 2, "save_interval": 100,
    }


#: Runs train_ppo.py as ``__main__`` and logs the seeds the trainer process
#: (not its env workers) hands to ``random`` / numpy / torch.
_SEED_LOGGER = """
import json, os, random, runpy, sys
import numpy as np
import torch
main_pid, log = os.getpid(), os.environ["SEED_LOG"]
def logged(name, f):
    def seed(*a, **k):
        if os.getpid() == main_pid:
            with open(log, "a") as fh:
                fh.write(json.dumps([name, a[0] if a else k.get("seed", k.get("a"))]) + "\\n")
        return f(*a, **k)
    return seed
random.seed = logged("random", random.seed)
np.random.seed = logged("numpy", np.random.seed)
torch.manual_seed = logged("torch", torch.manual_seed)
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
"""


def _train(tmp_path: Path, name: str, seed: int, resume: Path | None = None,
           total_timesteps: int | None = None) -> tuple[dict, dict, dict, Path]:
    """(model state dict, {tag: [(step, value)]}, {rng: first seed the trainer
    gave it}, checkpoint) of a short training run; *resume*: a checkpoint to go on from."""
    run_dir = tmp_path / name
    run_dir.mkdir()
    (run_dir / "cfg.yaml").write_text(yaml.safe_dump(_config(seed)))
    (run_dir / "seed_logger.py").write_text(_SEED_LOGGER)
    env = {**os.environ, "MEGAMEK_TORCH_THREADS": "1", "PYTHONPATH": str(ROOT),
           "SEED_LOG": str(run_dir / "seeds.jsonl")}
    args = ["--resume", str(resume)] if resume else ["--config", "cfg.yaml"]
    if total_timesteps:
        args += ["--total-timesteps", str(total_timesteps)]
    proc = subprocess.run([sys.executable, "seed_logger.py", str(ROOT / "train_ppo.py"), *args],
                          cwd=run_dir, env=env, capture_output=True, text=True, timeout=600)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    (run,) = list((run_dir / "runs").glob("seeding-test__*"))
    latest = run / "checkpoints" / "latest.pt"
    ckpt = torch.load(latest, map_location="cpu", weights_only=False)
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    acc = EventAccumulator(str(run), size_guidance={"scalars": 0})
    acc.Reload()
    scalars = {tag: [(e.step, e.value) for e in acc.Scalars(tag)]
               for tag in acc.Tags()["scalars"] if not tag.startswith(_TIMING_PREFIXES)}
    seeds = {}
    for line in (run_dir / "seeds.jsonl").read_text().splitlines():
        rng, value = json.loads(line)
        seeds.setdefault(rng, value)
    return ckpt["model"], scalars, seeds, latest


def _same_weights(m1: dict, m2: dict) -> bool:
    return m1.keys() == m2.keys() and all(torch.equal(m1[k], m2[k]) for k in m1)


def test_trainer_runs(tmp_path):
    """One test for every whole-trainer comparison: its runs are subprocesses
    (~10 s each), and a module-scoped fixture shared by several tests would run
    them once per xdist worker that collects one of the tests (``-n auto``
    distributes by test, ``--dist load``)."""
    import train_ppo
    runs = {name: _train(tmp_path, name, seed) for name, seed in
            (("a", 11), ("b", 11), ("c", 12))}

    # same seed, same run; a fresh run seeds the trainer with the config seed
    (wa, sa, seeds_a, ckpt_a), (wb, sb, _, _) = runs["a"], runs["b"]
    assert _same_weights(wa, wb)
    assert "charts/game_outcome" in sa and "losses/policy_loss" in sa
    assert sa == sb
    assert seeds_a == {"random": 11, "numpy": 11, "torch": 11}

    # run.json's scalar summary = the final-window mean / last value of the
    # same scalars in the TensorBoard event file (float32 there: approx)
    from megamek_gym import run_records
    summary = json.loads((ckpt_a.parent.parent / "run.json").read_text())["scalar_summary"]
    assert summary["window"] == run_records.SUMMARY_SCALAR_WINDOW
    logged = {t for t in run_records.SUMMARY_SCALARS if t in sa}
    assert "losses/entropy" in logged and set(summary["scalars"]) == logged
    for tag, s in summary["scalars"].items():
        vals = [v for _, v in sa[tag]][-summary["window"]:]
        assert s["n"] == len(vals) == 2 and s["last_update"] == 2
        assert s["mean"] == pytest.approx(sum(vals) / len(vals), rel=1e-5, abs=1e-6)
        assert s["last"] == pytest.approx(vals[-1], rel=1e-5, abs=1e-6)

    # other seed, other run
    (wc, sc, _, _) = runs["c"]
    assert not _same_weights(wa, wc)
    assert sa != sc

    # A resumed segment (updates 3 on, from a's update-2 checkpoint) seeds the
    # trainer from the first update it plays, not with the fresh run's seed
    # (whose policy samples and minibatch order it would replay), and is
    # itself deterministic.
    assert torch.load(ckpt_a, map_location="cpu", weights_only=False)["update"] == 2
    (w1, s1, seeds_r1, _), (w2, s2, seeds_r2, _) = (
        _train(tmp_path, name, 11, resume=ckpt_a, total_timesteps=3 * 2 * 24) for name in ("r1", "r2"))
    resumed = train_ppo.trainer_seed(11, 3)
    assert resumed != 11
    assert seeds_r1 == seeds_r2 == {"random": resumed, "numpy": resumed, "torch": resumed}
    assert _same_weights(w1, w2) and s1 == s2
    assert not _same_weights(w1, wa)


def test_trainer_runs_in_one_test():
    """The trainer subprocesses stay in ``test_trainer_runs``: no test or
    fixture besides ``_train``'s one caller runs them (a fixture shared by two
    tests ran them on two workers)."""
    import ast
    tree = ast.parse(Path(__file__).read_text())
    callers = {f.name for f in ast.walk(tree) if isinstance(f, ast.FunctionDef)
               for c in ast.walk(f) if isinstance(c, ast.Call) and getattr(c.func, "id", "") == "_train"}
    assert callers == {"test_trainer_runs"}


# --- the per-env streams, without a trainer -----------------------------------

def _first_games(env_index: int, seed: int, start_update: int = 1, games: int = 3):
    """Start hexes and per-game dice-stream fingerprints of an env's first
    games as a training worker builds and resets it."""
    from megamek_gym.config import MegaMekConfig
    import train_ppo
    cfg = MegaMekConfig(**{k: v for k, v in _config(seed).items()})
    env = train_ppo.make_env(env_index, cfg, train_ppo.env_stream_seed(cfg.seed, env_index, start_update))()
    out = []
    try:
        for _ in range(games):
            _, info = env.reset()
            game = env.unwrapped._game
            out.append(((game.rl_unit.x, game.rl_unit.y), tuple((u.x, u.y) for u in game.opp_units),
                        game.princess_tie_seed))
            game.rng.random()   # a game consumes dice: the next reset continues the stream
    finally:
        env.close()
    return out


def test_env_stream_deterministic():
    assert _first_games(0, 5) == _first_games(0, 5)


def test_env_index_changes_stream():
    assert _first_games(0, 5) != _first_games(1, 5)


def test_seed_changes_stream():
    assert _first_games(0, 5) != _first_games(0, 6)


def test_trainer_seed():
    """Fresh runs keep the config seed (seeded fresh runs unchanged); a resume
    point gives another seed, a function of seed and first update."""
    import train_ppo
    assert [train_ppo.trainer_seed(s, 1) for s in (0, 5, 2**31 - 1)] == [0, 5, 2**31 - 1]
    resumed = {train_ppo.trainer_seed(5, u) for u in range(2, 50)}
    assert len(resumed) == 48 and 5 not in resumed
    assert all(0 <= r < 2**31 for r in resumed)
    assert train_ppo.trainer_seed(5, 40) == train_ppo.trainer_seed(5, 40) != train_ppo.trainer_seed(6, 40)


def test_resume_point_changes_stream():
    """A resumed run (first update > 1) does not replay the fresh run's games."""
    assert _first_games(0, 5, start_update=1) != _first_games(0, 5, start_update=40)


def test_stream_seeds_independent_of_neighbours():
    """Per-env seeds are hashed, not ``seed + index``: env 1 of seed s is not
    env 0 of seed s + 1 (replicate runs on adjacent seeds share no stream)."""
    import train_ppo
    assert train_ppo.env_stream_seed(5, 1, 1) != train_ppo.env_stream_seed(6, 0, 1)
    seeds = {train_ppo.env_stream_seed(s, i, 1) for s in range(4) for i in range(8)}
    assert len(seeds) == 32


def test_seed_streams_seeds_each_rng_apart():
    """The game's dice, the deployment stream and the predicted-reply dose
    stream get different seeds (``env.reset(seed)`` seeds the first two alike,
    eval.py's semantics, kept)."""
    from megamek_gym.config import MegaMekConfig
    from megamek_gym.sim.env import MegaMekSimEnv
    env = MegaMekSimEnv(config=MegaMekConfig(**_config(3)))
    env.seed_streams(123)
    draws = [env._game.rng.random(), env._deploy_rng.random(), env._pred_correct_rng.random()]
    assert len(set(draws)) == 3
    env.seed_streams(123)
    assert [env._game.rng.random(), env._deploy_rng.random(), env._pred_correct_rng.random()] == draws


def test_eval_reset_seed_semantics_unchanged():
    """``reset(seed=s)`` still seeds the dice and deployment streams with ``s``
    itself, whatever ``seed_streams`` set before (eval records stay comparable)."""
    import random
    from megamek_gym.config import MegaMekConfig
    from megamek_gym.sim.env import MegaMekSimEnv
    fresh = MegaMekSimEnv(config=MegaMekConfig(**_config(3)))
    env = MegaMekSimEnv(config=MegaMekConfig(**_config(3)))
    env.seed_streams(999)   # overridden by an explicit reset seed
    obs, _ = env.reset(seed=42)
    obs_fresh, _ = fresh.reset(seed=42)
    assert np.array_equal(obs, obs_fresh)
    assert env._game.princess_tie_seed == fresh._game.princess_tie_seed
    ref = random.Random(42)   # deployment draws as in MegaMekSimEnv.reset
    zone_rl = env._zone_a
    if ref.random() < 0.5:
        zone_rl = env._zone_b
    assert (env._game.rl_unit.x, env._game.rl_unit.y) == tuple(ref.choice(zone_rl))
