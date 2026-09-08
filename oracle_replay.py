#!/usr/bin/env python
"""Regenerate observations for recorded search-oracle games (behavior-cloning data).

The oracle's decision records (runs/<run>/oracle/oracle_<ts>_decisions.jsonl)
carry every candidate's rollout values but not the observation the agent saw.
Each recorded game stores its live seed and the action played at every
decision, and the sim is deterministic under that seed, so the game can be
re-played to rebuild the exact observations.  Every decision is checked
against the record (round, initiative, legal-move counts, state features,
move index) and the game's outcome must match; any divergence aborts with a
nonzero exit — never a silently different dataset.

Usage:
    poetry run python oracle_replay.py runs/<run>/oracle/oracle_<ts>.json [more.json ...] \\
        [--workers 4] [--checkpoint override.pt] [--config cfg.yaml] [--force]

Writes oracle_<ts>_obs.npz next to each record (row i = jsonl line i).
Use `search_oracle.py --save-obs` to write the same file live for new runs.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import torch

from megamek_gym import bc, run_records
from search_oracle import resolve_config


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("records", nargs="+", help="oracle_<ts>.json summary files")
    p.add_argument("--checkpoint", default=None,
                   help="Checkpoint for the env config (default: the one recorded in each file)")
    p.add_argument("--config", default=None, help="Config YAML (default: reconstruct from checkpoint)")
    p.add_argument("--megamek-dir", default="../megamek")
    p.add_argument("--workers", type=int, default=1, help="Processes (games are distributed)")
    p.add_argument("--force", action="store_true", help="Overwrite an existing _obs.npz")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    torch.set_num_threads(1)
    for record_path in args.records:
        json_path = Path(record_path)
        out_path = bc.obs_path_for(json_path)
        if out_path.exists() and not args.force:
            print(f"ERROR: {out_path} exists (use --force to overwrite)")
            return 1
        record, _ = bc.read_oracle_record(json_path)
        ckpt_path = args.checkpoint or record["checkpoint"]["path"]
        if not Path(ckpt_path).exists():
            print(f"ERROR: checkpoint {ckpt_path} not found (pass --checkpoint)")
            return 1
        mm_cfg, _ = resolve_config(ckpt_path, args.config, args.megamek_dir)
        n_games = len(record["games"])
        print(f"{json_path}: {n_games} games, {record['summary']['decisions']} decisions, "
              f"checkpoint {ckpt_path}, {mm_cfg.rl_unit} vs {mm_cfg.opponent_unit} on {mm_cfg.board}")
        t0 = time.time()
        done = 0

        def on_game(g, n_rows):
            nonlocal done
            done += 1
            if done % 25 == 0 or done == n_games:
                print(f"  {done}/{n_games} games replayed ({time.time() - t0:.0f} s)", flush=True)

        try:
            record, decisions, obs_rows = bc.replay_record(json_path, mm_cfg, args.workers, on_game)
        except bc.ReplayMismatch as e:
            print(f"ERROR: {e}")
            print("       The sim no longer reproduces this record; regenerate it with "
                  "search_oracle.py --save-obs instead.")
            return 1
        jsonl_path = json_path.with_name(json_path.name[: -len(".json")] + "_decisions.jsonl")
        meta = bc.dataset_meta(mm_cfg, record, "replay", json_path, jsonl_path)
        meta["replay_git"] = run_records.collect_git(args.megamek_dir)
        bc.write_obs_dataset(out_path, obs_rows, decisions, record["games"], meta)
        print(f"  wrote {out_path} ({len(obs_rows)} rows, {time.time() - t0:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
