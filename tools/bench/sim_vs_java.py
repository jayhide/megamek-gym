"""Environment steps per second: the Python sim against the Java bridge.

Plays random legal actions (a uniformly random legal destination, then a
uniformly random legal facing there) in one config's env on each backend and
reports per-step and per-reset latency and steps per second. A "step" is one
RL movement decision: ``env.step()`` plays the rest of the round (Princess's
move, both sides' fire, physical attacks, heat, end checks) and returns the
next observation and reward. Wall time includes the resets between games and
the random policy (no network forward); the JVM start and the sim's one-time
tables are left out (the first reset is timed apart).

``--parallel K`` runs K independent single-env processes at once and adds up
their steps (the closest stand-in for K envs of a training run: one JVM per
env on the Java side). Java envs lease their ports from the workstation
scheduler.

Usage:
    poetry run python tools/bench/sim_vs_java.py --backend sim --seconds 120
    poetry run python tools/bench/sim_vs_java.py --backend java --megamek-dir ../megamek --seconds 300
    poetry run python tools/bench/sim_vs_java.py --backend sim --parallel 8 --seconds 120
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

DEFAULT_CONFIG = ROOT / "configs" / "default.yaml"


def random_action(masks, rng):
    import numpy as np
    dests = np.flatnonzero(masks["dest_mask"])
    d = int(rng.choice(dests))
    facings = np.flatnonzero(masks["facing_mask"][d])
    return np.array([d, int(rng.choice(facings))])


def make_env(cfg):
    if cfg.backend == "sim":
        from megamek_gym.sim.env import MegaMekSimEnv
        return MegaMekSimEnv(config=cfg)
    from megamek_gym.env import MegaMekEnv
    return MegaMekEnv(config=cfg)


def run_one(args_tuple):
    """One env, for *seconds* of stepping after its first reset. Returns a dict."""
    config_path, backend, megamek_dir, port, seconds, seed, overrides = args_tuple
    import numpy as np
    from megamek_gym.config import MegaMekConfig

    cfg = MegaMekConfig.load(config_path) if config_path else MegaMekConfig()
    cfg = dataclasses.replace(cfg, backend=backend, **overrides)
    if megamek_dir:
        cfg = dataclasses.replace(cfg, megamek_dir=str(megamek_dir))
    if port is not None:
        cfg = dataclasses.replace(cfg, rl_port=port)
    rng = np.random.default_rng(seed)
    env = make_env(cfg)
    out = {"backend": backend, "port": port, "step_s": [], "reset_s": [], "errors": 0}
    try:
        t0 = time.perf_counter()
        _obs, info = env.reset(seed=seed)
        out["first_reset_s"] = time.perf_counter() - t0
        start = time.perf_counter()
        games = 0
        while time.perf_counter() - start < seconds:
            action = random_action(info["action_mask"] if "action_mask" in info
                                   else env.action_masks(), rng)
            t = time.perf_counter()
            _obs, _r, term, trunc, info = env.step(action)
            out["step_s"].append(time.perf_counter() - t)
            if info.get("java_crash"):
                out["errors"] += 1
            if term or trunc:
                games += 1
                t = time.perf_counter()
                _obs, info = env.reset()
                out["reset_s"].append(time.perf_counter() - t)
        out["wall_s"] = time.perf_counter() - start
        out["games"] = games
    finally:
        env.close()
    if backend == "sim":
        from megamek_gym.sim.movement import pathfind_status
        out["pathfind"] = pathfind_status().get("form")
    return out


def summarize(results, parallel):
    import numpy as np
    steps = [s for r in results for s in r["step_s"]]
    resets = [s for r in results for s in r["reset_s"]]
    wall = max(r["wall_s"] for r in results)
    n = len(steps)
    return {
        "backend": results[0]["backend"],
        "parallel": parallel,
        "steps": n,
        "games": sum(r["games"] for r in results),
        "errors": sum(r["errors"] for r in results),
        "wall_s": round(wall, 1),
        "sps_total": round(n / wall, 2),
        "sps_per_env": round(n / wall / parallel, 2),
        "step_ms_mean": round(1000 * float(np.mean(steps)), 2),
        "step_ms_median": round(1000 * float(np.median(steps)), 2),
        "reset_ms_mean": round(1000 * float(np.mean(resets)), 1) if resets else None,
        "first_reset_s": round(max(r["first_reset_s"] for r in results), 2),
        "pathfind": results[0].get("pathfind"),
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--backend", choices=("sim", "java"), required=True)
    p.add_argument("--config", default=str(DEFAULT_CONFIG),
                   help="config YAML (default configs/default.yaml; '' for MegaMekConfig())")
    p.add_argument("--megamek-dir", default=None, help="megamek checkout (Java backend)")
    p.add_argument("--seconds", type=float, default=120.0, help="stepping time per env")
    p.add_argument("--parallel", type=int, default=1, help="independent envs at once")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--set", action="append", default=[], metavar="KEY=YAML",
                   help="config override, e.g. --set opponent_unit='Hunchback HBK-4G'")
    p.add_argument("--json", default=None, help="write the summary and raw per-env results here")
    args = p.parse_args(argv)

    import yaml
    overrides = {}
    for item in args.set:
        k, v = item.split("=", 1)
        overrides[k] = yaml.safe_load(v)

    from megamek_gym import workstation
    workstation.ensure_job("tool", workers=args.parallel, base_gb=1,
                           per_worker_gb=1.5 if args.backend == "java" else 0.6)
    base = workstation.lease_port_blocks(1) if args.backend == "java" else None
    if args.backend == "java" and base is None:
        base = 53000
    jobs = [(args.config, args.backend, args.megamek_dir,
             None if base is None else base + i, args.seconds, args.seed + i, overrides)
            for i in range(args.parallel)]
    if args.parallel == 1:
        results = [run_one(jobs[0])]
    else:
        with mp.get_context("spawn").Pool(args.parallel) as pool:
            results = pool.map(run_one, jobs)
    summary = summarize(results, args.parallel)
    summary["config"] = args.config
    summary["overrides"] = overrides
    print(json.dumps(summary, indent=2))
    if args.json:
        Path(args.json).write_text(json.dumps({"summary": summary, "raw": results}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
