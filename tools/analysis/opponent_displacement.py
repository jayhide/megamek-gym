"""Measure how far `opponent_move_epsilon` actually moves Princess.

Before choosing an epsilon / top-k for a randomized-opponent probe
(``docs/experiments/2026-11-10-reply-robustness.md``), size the perturbation by
its effect on the board rather than by epsilon alone: a top-5 pick on the
Hunchback moves her about one hex, because her best-scored moves are mostly
the same few hexes with different facings.

Plays N greedy (or random) games with ``opponent_move_epsilon`` forced to 1.0 so
every opponent move is a perturbed pick, and reports for each perturbed move the
hex displacement from the deterministic reply, the number of distinct hexes in
the pool, and the change in range to the RL unit.

The deterministic reply is Princess's pick among her own candidate paths
(``Game._opponent_moves``); the pool is the top k of those candidates, or with
``top_k`` 0 the opponent's whole legal-move list (``Game._perturbed_opponent_move``,
megamek_gym/sim/CLAUDE.md "opponent_move_epsilon").

    poetry run python tools/analysis/opponent_displacement.py --config configs/probe_preta_on_e50.yaml \\
        --checkpoint runs/<run>/checkpoints/latest.pt --num-games 12
    poetry run python tools/analysis/opponent_displacement.py --config configs/default.yaml --random --top-k 0
"""
from __future__ import annotations

import argparse
import collections
import dataclasses
import random
from typing import Optional

import numpy as np
import torch

import sys
from pathlib import Path
# Run from a worktree, import this tree: the shared virtualenv's editable
# install points at the main checkout (tests/test_scripts_help.py).
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from megamek_gym import MegaMekConfig
from megamek_gym.agent import OUTCOME_MAP
from megamek_gym.reward import hex_distance
from megamek_gym.sim import game_movement
from megamek_gym.sim.game import Game


def measure_displacement(cfg: MegaMekConfig, checkpoint: Optional[str], num_games: int,
                         seed: int = 1, top_k: Optional[int] = None) -> dict:
    """Run ``num_games`` with every opponent move perturbed; return displacement stats.

    ``cfg`` is copied with ``opponent_move_epsilon = 1.0`` (and ``top_k`` if given).
    ``checkpoint`` None plays uniformly random legal moves for the RL side.
    """
    from megamek_gym.sim.env import MegaMekSimEnv
    from eval import _select_twostage

    overrides = {"opponent_move_epsilon": 1.0}
    if top_k is not None:
        overrides["opponent_move_top_k"] = top_k
    cfg = dataclasses.replace(cfg, **overrides)
    pool_k = cfg.opponent_move_top_k

    captured: dict = {}
    orig_rank = game_movement.rank_moves
    orig_perturb = Game._perturbed_opponent_move
    # Game's own attribute or an inherited mixin method: restoring an inherited one by setattr
    # would pin it on Game and hide later patches of the mixin (as 5b65c5a for three other tools)
    perturb_own = "_perturbed_opponent_move" in vars(Game)
    disp: list[int] = []
    distinct: list[int] = []
    range_delta: list[int] = []

    def rank_wrap(moves, *a, **k):
        ranked = orig_rank(moves, *a, **k)
        captured["ranked"] = ranked
        return ranked

    def perturb_wrap(self, opp, moves, rl_has_moved, blocked=frozenset()):
        captured.clear()
        out = orig_perturb(self, opp, moves, rl_has_moved, blocked)
        ranked = captured.get("ranked")
        if out is not None and ranked:
            pool_moves, idx = out
            # the deterministic reply: Princess's pick among her candidates
            best = moves[Game._select_opponent_move(self, opp, moves, rl_has_moved)]
            pick = pool_moves[idx]
            disp.append(hex_distance(best["dest_x"], best["dest_y"], pick["dest_x"], pick["dest_y"]))
            pool = ranked[:pool_k] if pool_k > 0 else ranked
            distinct.append(len({(pool_moves[i]["dest_x"], pool_moves[i]["dest_y"]) for i in pool}))
            rl = self.rl_unit
            range_delta.append(hex_distance(rl.x, rl.y, pick["dest_x"], pick["dest_y"])
                               - hex_distance(rl.x, rl.y, best["dest_x"], best["dest_y"]))
        return out

    game_movement.rank_moves = rank_wrap
    Game._perturbed_opponent_move = perturb_wrap
    try:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        env = MegaMekSimEnv(config=cfg)
        agent, device = None, torch.device("cpu")
        if checkpoint:
            from megamek_gym.agent import load_spatial_agent
            agent, _, device = load_spatial_agent(checkpoint, device=device)
        results: collections.Counter = collections.Counter()
        for ep in range(num_games):
            obs, info = env.reset(seed=seed if ep == 0 else None)
            done = False
            while not done:
                action = _select_twostage(agent, obs, info["action_mask"], device, True, agent is None)
                obs, _, terminated, truncated, info = env.step(action)
                done = terminated or truncated
            results[OUTCOME_MAP.get(info.get("game_outcome", 0), "DRAW")] += 1
        env.close()
    finally:
        game_movement.rank_moves = orig_rank
        if perturb_own:
            Game._perturbed_opponent_move = orig_perturb
        else:
            del Game._perturbed_opponent_move

    d = np.array(disp, dtype=float)
    rd = np.array(range_delta, dtype=float)
    n = len(d)
    return {
        "games": num_games,
        "results": dict(results),
        "perturbed_moves": n,
        "top_k": pool_k,
        "same_hex_frac": float(np.mean(d == 0)) if n else 0.0,
        "displacement_mean": float(d.mean()) if n else 0.0,
        "displacement_median": float(np.median(d)) if n else 0.0,
        "displacement_ge2_frac": float(np.mean(d >= 2)) if n else 0.0,
        "displacement_ge3_frac": float(np.mean(d >= 3)) if n else 0.0,
        "distinct_hexes_mean": float(np.mean(distinct)) if n else 0.0,
        "range_delta_mean": float(rd.mean()) if n else 0.0,
        "range_delta_abs_ge1_frac": float(np.mean(np.abs(rd) >= 1)) if n else 0.0,
        "range_delta_abs_ge2_frac": float(np.mean(np.abs(rd) >= 2)) if n else 0.0,
    }


def format_report(s: dict) -> str:
    return (
        f"games {s['games']} {s['results']}; perturbed opponent moves {s['perturbed_moves']} "
        f"(top-k {s['top_k'] or 'all'})\n"
        f"same hex as deterministic reply: {s['same_hex_frac']:.1%}; displacement mean "
        f"{s['displacement_mean']:.2f} hexes, median {s['displacement_median']:.0f}, "
        f">=2 hexes {s['displacement_ge2_frac']:.1%}, >=3 {s['displacement_ge3_frac']:.1%}\n"
        f"distinct hexes in the pool: mean {s['distinct_hexes_mean']:.2f}\n"
        f"range-to-RL change vs deterministic reply: mean {s['range_delta_mean']:+.2f}, "
        f"|delta|>=1 {s['range_delta_abs_ge1_frac']:.1%}, |delta|>=2 {s['range_delta_abs_ge2_frac']:.1%}"
    )


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--config", required=True, help="YAML config (sim backend); its epsilon is overridden to 1.0")
    p.add_argument("--checkpoint", default=None, help="spatial agent checkpoint for the RL side (greedy)")
    p.add_argument("--random", action="store_true", help="RL side plays uniformly random legal moves")
    p.add_argument("--num-games", type=int, default=10)
    p.add_argument("--top-k", type=int, default=None, help="override opponent_move_top_k (0 = all legal moves)")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--megamek-dir", default="../megamek")
    args = p.parse_args(argv)
    if bool(args.checkpoint) == args.random:
        p.error("give exactly one of --checkpoint or --random")
    cfg = MegaMekConfig.load(args.config)
    cfg.megamek_dir = args.megamek_dir
    stats = measure_displacement(cfg, args.checkpoint, args.num_games, seed=args.seed, top_k=args.top_k)
    print(format_report(stats))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
