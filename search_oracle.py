#!/usr/bin/env python
"""Greedy 1-ply search oracle: per-decision regret diagnostic for a trained checkpoint.

At each RL movement decision of a sim eval game, candidate actions (policy
top-k hexes, alternative facings, random legal moves) are scored by the win
fraction of M independently-seeded rollouts in which the trained policy acts
greedily and Princess opposes.  Reports the oracle's value of the agent's
action vs the best candidate (regret), broken down by situation, and — with
--drive oracle — the win rate when the live game plays the oracle's choice.

Usage:
    # Dry run (tiny search, one game, nothing saved)
    poetry run python search_oracle.py --checkpoint runs/<run>/checkpoints/latest.pt \\
        --num-games 1 --k 2 --n-random 1 --rollouts 2 --max-rollout-rounds 3 --no-save --verbose

    # Regret along the agent's own trajectory
    poetry run python search_oracle.py --checkpoint runs/<run>/checkpoints/latest.pt \\
        --num-games 100 --k 8 --n-random 4 --rollouts 32 --drive agent --workers 12

    # Oracle win rate (live game plays the oracle's best candidate)
    poetry run python search_oracle.py --checkpoint runs/<run>/checkpoints/latest.pt \\
        --num-games 100 --drive oracle --workers 12

    # Behavior-cloning dataset: also store each decision's observation + masks.
    # Agent-drive (on-policy states) with sharper rescoring of best + agent
    poetry run python search_oracle.py --checkpoint runs/<run>/checkpoints/latest.pt \
        --num-games 200 --drive agent --save-obs --no-facing-alts \
        --rollouts 32 --rescore-rollouts 128 --workers 12 --seed 3

Results are persisted to runs/<run>/oracle/oracle_<ts>.json (summary) and
oracle_<ts>_decisions.jsonl (one line per decision) unless --no-save;
--save-obs adds oracle_<ts>_obs.npz (row i = jsonl line i; see
megamek_gym/bc.py and train_bc.py).  Compare the live win rate against
`eval.py --deterministic` on the same checkpoint: both the live agent and
the rollouts act greedily here.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import random
import sys
import time
import warnings

import numpy as np
import torch

from megamek_gym import bc, run_records
from megamek_gym.checkpoints import load_checkpoint
from megamek_gym.agent import load_config_from_checkpoint
from megamek_gym.config import MegaMekConfig
from megamek_gym.oracle import OracleConfig, run_oracle


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True, help="Path to .pt checkpoint")
    p.add_argument("--config", default=None, help="Config YAML (default: reconstruct from checkpoint)")
    p.add_argument("--megamek-dir", default="../megamek", help="Sibling megamek repo (board files, git capture)")
    p.add_argument("--num-games", type=int, default=100)
    p.add_argument("--seed", type=int, default=1, help="Master seed for live games and rollouts")
    p.add_argument("--k", type=int, default=8, help="Policy top-k hexes as candidates")
    p.add_argument("--n-random", type=int, default=4, help="Random legal moves as candidates")
    p.add_argument("--rollouts", type=int, default=32, help="Rollouts per candidate (M)")
    p.add_argument("--facing-alts", dest="facing_alts", action="store_true", default=True,
                   help="Add every other legal facing at the agent's hex (default)")
    p.add_argument("--no-facing-alts", dest="facing_alts", action="store_false")
    p.add_argument("--rescore", dest="rescore", action="store_true", default=True,
                   help="Re-score best + agent with fresh rollouts (default)")
    p.add_argument("--no-rescore", dest="rescore", action="store_false")
    p.add_argument("--rescore-rollouts", type=int, default=None,
                   help="Rollouts per rescored candidate (best + agent); default: --rollouts. "
                        "128 makes a 0.1 rescored difference ~2 SE instead of ~1 at 32")
    p.add_argument("--drive", choices=("agent", "oracle"), default="agent",
                   help="Which action the live game plays")
    p.add_argument("--max-rollout-rounds", type=int, default=40,
                   help="Rollout depth cap; capped rollouts score as draws")
    p.add_argument("--workers", type=int, default=1, help="Processes (games are distributed)")
    p.add_argument("--forward-chunk", type=int, default=64)
    p.add_argument("--out", default=None, help="Write results under DIR/oracle/ (default: the checkpoint's runs/<run>/oracle/)")
    p.add_argument("--label", default=None)
    p.add_argument("--no-save", action="store_true")
    p.add_argument("--save-obs", action="store_true",
                   help="Also write oracle_<ts>_obs.npz (each decision's observation + masks) "
                        "for behavior cloning")
    p.add_argument("--verbose", action="store_true", help="One line per decision (workers=1 only)")
    args = p.parse_args(argv)
    if args.save_obs and args.no_save:
        p.error("--save-obs cannot be combined with --no-save")
    return args


def resolve_config(checkpoint_path, config_path=None,
                   megamek_dir="../megamek") -> tuple[MegaMekConfig, dict]:
    """(MegaMekConfig, raw checkpoint dict) for a spatial sim checkpoint.

    The config comes from ``config_path`` when given, else from the
    checkpoint's stored config.  Shared with oracle_replay.py.
    """
    checkpoint = load_checkpoint(checkpoint_path)
    if config_path:
        cfg = MegaMekConfig.load(config_path)
    else:
        ckpt_config = load_config_from_checkpoint(checkpoint_path, device=torch.device("cpu"))
        valid_fields = {f.name for f in dataclasses.fields(MegaMekConfig)}
        cfg = MegaMekConfig(**{k: v for k, v in ckpt_config.items() if k in valid_fields})
    cfg.megamek_dir = megamek_dir
    cfg.env_index = 0
    if cfg.backend != "sim":
        raise SystemExit("search_oracle.py requires backend: sim")
    if not cfg.use_cnn:
        raise SystemExit("search_oracle.py requires use_cnn: true (spatial agent)")
    if getattr(cfg, "normalize_obs", False):
        warnings.warn("checkpoint was trained with normalize_obs=true; the oracle feeds "
                      "un-normalized observations, so values may not reflect the trained policy")
    return cfg, checkpoint


def _fmt_breakdown(name: str, table: dict) -> str:
    lines = [f"  {name}:"]
    for key, row in table.items():
        lines.append(f"    {key:>12}  n={row['n']:5d}  regret={row['mean_regret']:+.3f}  "
                     f"agent={row['mean_agent_value']:.3f}  best={row['mean_best_value']:.3f}")
    return "\n".join(lines)


def print_summary(summary: dict, drive: str) -> None:
    print()
    print(f"=== Search oracle summary ({summary['games']} games, drive={drive}) ===")
    print(f"Live win rate:      {summary['live_win_rate']}% "
          f"({summary['wins']}W / {summary['losses']}L / {summary['draws']}D), "
          f"avg rounds {summary['avg_rounds']}")
    if summary.get("decisions", 0) == 0:
        print("No decisions recorded.")
        return
    print(f"Decisions:          {summary['decisions']}  ({summary['seconds_per_decision']} s each)")
    print(f"Mean regret:        {summary['mean_regret']:+.4f}  (median {summary['median_regret']:+.4f}, "
          f"initial/un-rescored {summary['mean_regret_initial']:+.4f})")
    print(f"Regret > 0.1:       {100 * summary['frac_regret_gt_0_1']:.1f}% of decisions")
    print(f"Mean value:         agent {summary['mean_agent_value']:.3f}, best {summary['mean_best_value']:.3f}")
    for name in ("by_round_bucket", "by_range_band", "by_approach", "by_facing_rel",
                 "by_initiative", "by_best_differs_by", "by_hp_bucket"):
        print(_fmt_breakdown(name, summary[name]))
    print(f"  agent_rank_hist: {summary['agent_rank_hist']}")
    print(f"  best_source_hist: {summary['best_source_hist']}")


def main(argv=None) -> int:
    args = parse_args(argv)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    torch.set_num_threads(1)

    mm_cfg, checkpoint = resolve_config(args.checkpoint, args.config, args.megamek_dir)
    cfg = OracleConfig(k=args.k, n_random=args.n_random, rollouts=args.rollouts,
                       rescore=args.rescore, rescore_rollouts=args.rescore_rollouts,
                       drive=args.drive,
                       max_rollout_rounds=args.max_rollout_rounds,
                       facing_alts=args.facing_alts, forward_chunk=args.forward_chunk,
                       seed=args.seed, save_obs=args.save_obs)
    print(f"Checkpoint: {args.checkpoint} (global_step={checkpoint.get('global_step')})")
    print(f"Matchup: {mm_cfg.rl_unit} vs {mm_cfg.opponent_unit} on {mm_cfg.board}")
    print(f"Oracle: {dataclasses.asdict(cfg)}; games={args.num_games}, workers={args.workers}")

    t_start = time.time()
    done = 0

    def on_decision(rec):
        if args.verbose:
            print(f"  game {rec.game} round {rec.round:2d}: agent={rec.agent.value:.3f} "
                  f"best={rec.best.value:.3f} ({rec.best.source}) regret={rec.regret:+.3f} "
                  f"differs_by={rec.best_differs_by} cands={len(rec.candidates)} "
                  f"{rec.seconds:.1f}s", flush=True)

    def on_game(g):
        nonlocal done
        done += 1
        regrets = [d["regret"] for d in g["decisions"]]
        secs = [d["seconds"] for d in g["decisions"]]
        print(f"game {g['game']:3d} ({done}/{args.num_games}): {g['outcome']:4s} rounds={g['rounds']:2d} "
              f"decisions={len(regrets)} mean_regret={np.mean(regrets) if regrets else 0:+.3f} "
              f"({np.mean(secs) if secs else 0:.1f} s/decision, {time.time() - t_start:.0f} s elapsed)",
              flush=True)

    summary, games = run_oracle(mm_cfg, args.checkpoint, cfg, args.num_games,
                                workers=args.workers, on_game=on_game, on_decision=on_decision)
    print_summary(summary, args.drive)

    if args.no_save:
        return 0
    record = {
        "schema_version": run_records.SCHEMA_VERSION,
        "created_at": run_records.now_iso(),
        "checkpoint": {"path": str(args.checkpoint),
                       "global_step": checkpoint.get("global_step"),
                       "update": checkpoint.get("update")},
        "args": {**dataclasses.asdict(cfg), "num_games": args.num_games,
                 "workers": args.workers, "config": args.config, "label": args.label},
        "git": run_records.collect_git(args.megamek_dir),
        "games": [{k: v for k, v in g.items() if k not in ("decisions", "obs_rows")}
                  for g in games],
        "summary": summary,
    }
    decisions = [d for g in games for d in g["decisions"]]
    obs_rows = [r for g in games for r in g.get("obs_rows", [])]
    if args.out:
        out_dir = args.out
    else:
        out_dir = run_records.find_run_dir_for_checkpoint(args.checkpoint, checkpoint)
        if out_dir is None:
            print("\nNOTE: oracle result not persisted (checkpoint not inside a run directory; use --out)")
            return 0
    json_path, jsonl_path = run_records.append_oracle_record(out_dir, record, decisions)
    print(f"\nOracle record saved: {json_path}\nDecisions: {jsonl_path}")
    if args.save_obs and decisions:
        meta = bc.dataset_meta(mm_cfg, record, "live", json_path, jsonl_path)
        obs_path = bc.write_obs_dataset(bc.obs_path_for(jsonl_path), obs_rows, decisions,
                                        record["games"], meta)
        print(f"Observations: {obs_path} ({len(obs_rows)} rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
