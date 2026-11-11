#!/usr/bin/env python
"""Behavior-clone the search oracle into the spatial agent's destination head.

Trains the destination head (and by default the shared spatial encoder) of a
`SpatialHierarchicalAgent` toward the search oracle's chosen hex on
oracle-labelled datasets (`oracle_<ts>_obs.npz`, written by
`search_oracle.py --save-obs` or `oracle_replay.py`).  The loss is the
cross-entropy of the policy's hex distribution renormalised over the hexes
the oracle scored (``--loss-mask candidates``); unlabelled legal hexes get
zero gradient.  Facing/mode/target heads and the critic stay frozen unless
``--train-facing`` (default on for ``--init fresh``, whose random facing head
would otherwise be incoherent).

Usage:
    # Fine-tune the trained checkpoint (encoder + dest head)
    poetry run python train_bc.py --checkpoint runs/<run>/checkpoints/latest.pt \\
        --data 'runs/<run>/oracle/oracle_*_obs.npz' --exp-name bc-desert-ft

    # Destination head only (encoder frozen): is the information already linearly present?
    poetry run python train_bc.py --checkpoint ... --data ... --train head --lr 1e-3

    # Fresh network of the same architecture (config from the checkpoint)
    poetry run python train_bc.py --checkpoint ... --data ... --init fresh --lr 3e-4

Writes runs/<exp>__<seed>__<ts>/ with config.yaml, run.json, TensorBoard
scalars under bc/, and checkpoints/latest.pt (best epoch by held-out CE) in
the same layout as train_ppo.py, so eval.py and search_oracle.py load it.
The held-out split is by game (see megamek_gym/bc.py).
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import os
import random
import sys
import time
import traceback
import warnings
from pathlib import Path

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from megamek_gym import bc, run_records
from megamek_gym.agent import SpatialHierarchicalAgent, load_spatial_agent
from megamek_gym.config import MegaMekConfig
from megamek_gym.observation import OBS_SIZE, board_channels_for_jump_mode
from search_oracle import resolve_config

VAL_METRICS = ("ce", "top1_cand", "top1_legal", "agree_agent", "noncand_frac", "regret_proxy")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True,
                   help="Source checkpoint: weights for --init checkpoint, config for both")
    p.add_argument("--init", choices=("checkpoint", "fresh"), default="checkpoint")
    p.add_argument("--data", nargs="+", required=True, help="_obs.npz paths or globs")
    p.add_argument("--holdout-frac", type=float, default=0.15, help="Held-out fraction, by game")
    p.add_argument("--split-seed", type=int, default=0)
    p.add_argument("--max-train-games", type=int, default=None,
                   help="Subsample the training split to this many games (learning curve)")
    p.add_argument("--label-rule", choices=bc.LABEL_RULES, default="best_cand")
    p.add_argument("--label-threshold", type=float, default=bc.DEFAULT_LABEL_THRESHOLD,
                   help="--label-rule confirmed: minimum rescored best − agent value for the oracle's "
                        "hex to be the label (else the agent's own hex)")
    p.add_argument("--loss-mask", choices=bc.LOSS_MASKS, default="candidates")
    p.add_argument("--train", choices=bc.TRAIN_GROUPS, default="dest",
                   help="dest = encoder + dest head; head = dest head only")
    p.add_argument("--train-facing", dest="train_facing", action="store_true", default=None,
                   help="Also clone the facing head (default: on for --init fresh)")
    p.add_argument("--no-train-facing", dest="train_facing", action="store_false")
    p.add_argument("--critic", choices=("freeze",), default="freeze")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--patience", type=int, default=15, help="Epochs without val improvement before stopping")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--max-grad-norm", type=float, default=0.5, help="0 disables clipping")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    p.add_argument("--exp-name", default=None, help="Run name prefix (default: bc-<source exp_name>)")
    p.add_argument("--label", default=None, help="Free-text note stored in the checkpoint and run.json")
    p.add_argument("--megamek-dir", default="../megamek")
    p.add_argument("--config", default=None, help="Config YAML (default: reconstruct from checkpoint)")
    p.add_argument("--out", default="runs", help="Root directory for the run dir")
    args = p.parse_args(argv)
    if args.train_facing is None:
        args.train_facing = args.init == "fresh"
    return args


def build_agent(args, mm_cfg: MegaMekConfig, checkpoint: dict, device) -> SpatialHierarchicalAgent:
    board_h, board_w = mm_cfg.resolved_board_height, mm_cfg.resolved_board_width
    if args.init == "checkpoint":
        agent, _, _ = load_spatial_agent(args.checkpoint, board_h=board_h, board_w=board_w, device=device)
        return agent
    ckpt_cfg = checkpoint.get("config", checkpoint.get("args", {}))
    agent = SpatialHierarchicalAgent(
        board_h=board_h, board_w=board_w,
        cnn_channels=board_channels_for_jump_mode(mm_cfg.jump_mode, mm_cfg.princess_reply_channels,
                                                  mm_cfg.enemy_reach_channels,
                                                  bool(getattr(mm_cfg, 'predicted_reply_channels', '')),
                                                  bool(getattr(mm_cfg, 'predicted_reply_channels', ''))
                                                  and getattr(mm_cfg, 'predicted_reply_mode', 'argmax') == 'conf'),
        hidden_channels=ckpt_cfg.get("hidden_channels", 32),
        hidden_size=mm_cfg.hidden_size,
        agent_firing=mm_cfg.firing_mode == "agent_target",
        jump_mode=mm_cfg.jump_mode,
    ).to(device)
    agent.eval()
    return agent


def to_tensors(ds: bc.BCDataset, label_rule: str, device,
               label_threshold: float = bc.DEFAULT_LABEL_THRESHOLD) -> dict[str, torch.Tensor | None]:
    """Move a dataset to ``device`` as the tensors the loss and metrics need."""
    target_cand, target_hex = ds.labels(label_rule, label_threshold)
    rows = np.arange(ds.n)
    t = {
        "obs": torch.from_numpy(ds.obs).to(device),
        "dest_mask": torch.from_numpy(ds.dest_mask).to(device),
        "facing_mask": torch.from_numpy(ds.facing_mask).to(device),
        "mode_mask": None if ds.mode_mask is None else torch.from_numpy(ds.mode_mask).to(device),
        "cand_hex_mask": torch.from_numpy(ds.cand_hex_mask()).to(device),
        "target_hex": torch.from_numpy(target_hex).to(device),
        "target_facing": torch.from_numpy(ds.cand_facing[rows, target_cand].astype(np.int64)).to(device),
        "target_mode": None,
        "agent_hex": torch.from_numpy(ds.agent_hex()).to(device),
        "hex_value": torch.from_numpy(ds.hex_value()).to(device),
        "best_value": torch.from_numpy(ds.best_value().astype(np.float32)).to(device),
    }
    if ds.mode_mask is not None:
        t["target_mode"] = torch.from_numpy(ds.cand_mode[rows, target_cand].astype(np.int64)).to(device)
    return t


def _loss_mask(t: dict, idx: torch.Tensor, kind: str) -> torch.Tensor:
    return t["cand_hex_mask"][idx] if kind == "candidates" else t["dest_mask"][idx]


def _batch_losses(agent, t: dict, idx: torch.Tensor, args) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(dest CE per row, facing CE per row or None, dest logits) for a batch of row indices."""
    logits, feats, base = bc.dest_logits(agent, t["obs"][idx])
    dest_loss = bc.candidate_ce(logits, _loss_mask(t, idx, args.loss_mask), t["target_hex"][idx])
    facing_loss = None
    if args.train_facing:
        mode = None if t["target_mode"] is None else t["target_mode"][idx]
        facing_loss = bc.facing_ce(agent, feats, base, t["target_hex"][idx], t["facing_mask"][idx],
                                   t["target_facing"][idx], mode=mode)
    return dest_loss, facing_loss, logits


@torch.no_grad()
def evaluate(agent, t: dict, rows: torch.Tensor, args) -> dict[str, float]:
    """Row-weighted means of the loss and diagnostics over ``rows``."""
    if rows.numel() == 0:
        return {k: float("nan") for k in VAL_METRICS + ("facing_ce", "loss")}
    sums: dict[str, float] = {}
    counts: dict[str, float] = {}

    def add(key, value, n):
        if value == value:  # skip NaN
            sums[key] = sums.get(key, 0.0) + value * n
            counts[key] = counts.get(key, 0.0) + n

    for start in range(0, rows.numel(), args.batch_size):
        idx = rows[start:start + args.batch_size]
        dest_loss, facing_loss, logits = _batch_losses(agent, t, idx, args)
        n = idx.numel()
        add("ce", dest_loss.mean().item(), n)
        total = dest_loss.mean()
        if facing_loss is not None:
            add("facing_ce", facing_loss.mean().item(), n)
            total = total + facing_loss.mean()
        add("loss", total.item(), n)
        m = bc.bc_metrics(logits, t["dest_mask"][idx], t["cand_hex_mask"][idx], t["target_hex"][idx],
                          t["agent_hex"][idx], t["hex_value"][idx], t["best_value"][idx])
        for k, v in m.items():
            if k == "regret_proxy":
                add(k, v, n * (1.0 - m["noncand_frac"]))  # weight by labelled rows
            else:
                add(k, v, n)
    return {k: sums[k] / counts[k] for k in sums}


def train_epoch(agent, optimizer, params, t: dict, rows: torch.Tensor, args, gen: torch.Generator) -> float:
    perm = rows[torch.randperm(rows.numel(), generator=gen, device="cpu").to(rows.device)]
    total, n_rows = 0.0, 0
    for start in range(0, perm.numel(), args.batch_size):
        idx = perm[start:start + args.batch_size]
        dest_loss, facing_loss, _ = _batch_losses(agent, t, idx, args)
        loss = dest_loss.mean()
        if facing_loss is not None:
            loss = loss + facing_loss.mean()
        optimizer.zero_grad()
        loss.backward()
        if args.max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(params, args.max_grad_norm)
        optimizer.step()
        total += loss.item() * idx.numel()
        n_rows += idx.numel()
    return total / max(n_rows, 1)


def _fmt(m: dict) -> str:
    return " ".join(f"{k}={m[k]:.3f}" for k in ("ce", "top1_cand", "top1_legal", "agree_agent",
                                                  "regret_proxy") if k in m)


def main(argv=None) -> int:
    args = parse_args(argv)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    mm_cfg, checkpoint = resolve_config(args.checkpoint, args.config, args.megamek_dir)
    ds = bc.load_datasets(args.data)
    expected_obs = OBS_SIZE + board_channels_for_jump_mode(mm_cfg.jump_mode, mm_cfg.princess_reply_channels,
                                                           mm_cfg.enemy_reach_channels,
                                                           bool(getattr(mm_cfg, 'predicted_reply_channels', '')),
                                                  bool(getattr(mm_cfg, 'predicted_reply_channels', ''))
                                                  and getattr(mm_cfg, 'predicted_reply_mode', 'argmax') == 'conf') * \
        mm_cfg.resolved_board_height * mm_cfg.resolved_board_width
    if ds.obs.shape[1] != expected_obs:
        raise SystemExit(f"dataset obs width {ds.obs.shape[1]} != {expected_obs} expected by the "
                         f"checkpoint config (board/jump_mode mismatch?)")
    for m in ds.meta:
        for key in ("jump_mode", "firing_mode"):
            if m.get(key) is not None and m[key] != getattr(mm_cfg, key):
                raise SystemExit(f"{m['path']}: {key}={m[key]!r} but checkpoint config has "
                                 f"{getattr(mm_cfg, key)!r}")

    val_rows = ds.holdout_mask(args.holdout_frac, args.split_seed)
    train_rows = ds.subsample_games(~val_rows, args.max_train_games, seed=args.split_seed)
    n_train_games = int(np.unique(ds.game_seed[train_rows]).size)
    n_val_games = int(np.unique(ds.game_seed[val_rows]).size)
    if train_rows.sum() == 0:
        raise SystemExit("empty training split")
    if val_rows.sum() == 0:
        warnings.warn("empty held-out split: early stopping uses the training loss")

    agent = build_agent(args, mm_cfg, checkpoint, device)
    params = bc.select_trainable(agent, args.train, args.train_facing)
    optimizer = torch.optim.Adam(params, lr=args.lr, weight_decay=args.weight_decay)
    t = to_tensors(ds, args.label_rule, device, args.label_threshold)
    confirmed = ds.confirmed_mask(args.label_threshold)
    override = ds.labels(args.label_rule, args.label_threshold)[0] != ds.agent_cand
    label_audit = {
        "threshold": args.label_threshold,
        "confirmed_train": int((confirmed & train_rows).sum()),
        "confirmed_val": int((confirmed & val_rows).sum()),
        "override_train": int((override & train_rows).sum()),
        "override_val": int((override & val_rows).sum()),
    }
    train_idx = torch.from_numpy(np.flatnonzero(train_rows)).to(device)
    val_idx = torch.from_numpy(np.flatnonzero(val_rows)).to(device)
    gen = torch.Generator().manual_seed(args.seed)

    source_exp = mm_cfg.exp_name
    exp_name = args.exp_name or f"bc-{source_exp}"
    run_name = f"{exp_name}__{args.seed}__{time.strftime('%Y%m%d_%H%M%S')}"
    run_dir = Path(args.out) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg_dict = dict(checkpoint.get("config", checkpoint.get("args", {})))
    cfg_dict.update(dataclasses.asdict(mm_cfg))
    cfg_dict["exp_name"] = exp_name
    cfg_dict["seed"] = args.seed
    run_cfg = copy.copy(mm_cfg)
    run_cfg.exp_name = exp_name
    run_cfg.seed = args.seed
    run_cfg.save(run_dir / "config.yaml")
    writer = SummaryWriter(str(run_dir))
    writer.add_text("bc_args", "|arg|value|\n|-|-|\n" + "\n".join(
        f"|{k}|{v}|" for k, v in vars(args).items()))
    run_records.create_record(run_dir, run_cfg, argv=sys.argv,
                              git=run_records.collect_git(args.megamek_dir))

    n_params = sum(p.numel() for p in params)
    print(f"Source: {args.checkpoint} (global_step={checkpoint.get('global_step')}), init={args.init}")
    print(f"Data: {ds.n} decisions / {ds.n_games()} games from {len(ds.meta)} file(s); "
          f"train {int(train_rows.sum())} rows / {n_train_games} games, "
          f"val {int(val_rows.sum())} rows / {n_val_games} games; label={args.label_rule}, "
          f"loss_mask={args.loss_mask}")
    print(f"Labels: {label_audit['override_train']} train / {label_audit['override_val']} val rows "
          f"label a hex other than the agent's; {label_audit['confirmed_train']} / "
          f"{label_audit['confirmed_val']} are confirmed at rescored regret >= {args.label_threshold}")
    print(f"Trainable: {args.train}{' + facing' if args.train_facing else ''} ({n_params} params), "
          f"lr={args.lr}, batch={args.batch_size}, device={device}")
    print(f"Run dir: {run_dir}")

    def log(epoch, train_loss, tr, va):
        writer.add_scalar("bc/train_loss", train_loss, epoch)
        for k, v in tr.items():
            writer.add_scalar(f"bc/train_{k}", v, epoch)
        for k, v in va.items():
            writer.add_scalar(f"bc/val_{k}", v, epoch)
        writer.add_scalar("bc/lr", optimizer.param_groups[0]["lr"], epoch)
        print(f"epoch {epoch:3d}  train: {_fmt(tr)}  |  val: {_fmt(va)}", flush=True)

    best_val: dict = {}
    best_epoch = -1
    best_state = None
    epochs_run = 0
    epoch0_val: dict = {}
    status = "completed"
    try:
        tr = evaluate(agent, t, train_idx, args)
        va = evaluate(agent, t, val_idx, args)
        epoch0_val = va
        log(0, tr["loss"], tr, va)
        monitor = "val" if val_idx.numel() else "train"
        best_score = (va if monitor == "val" else tr)["loss"]
        best_val, best_epoch, best_state = va, 0, copy.deepcopy(agent.state_dict())
        since_best = 0
        for epoch in range(1, args.epochs + 1):
            train_loss = train_epoch(agent, optimizer, params, t, train_idx, args, gen)
            tr = evaluate(agent, t, train_idx, args)
            va = evaluate(agent, t, val_idx, args)
            log(epoch, train_loss, tr, va)
            epochs_run = epoch
            score = (va if monitor == "val" else tr)["loss"]
            if score < best_score:
                best_score, best_epoch, best_val = score, epoch, va
                best_state = copy.deepcopy(agent.state_dict())
                since_best = 0
            else:
                since_best += 1
                if since_best >= args.patience:
                    print(f"early stop: no {monitor} improvement for {args.patience} epochs "
                          f"(best epoch {best_epoch})")
                    break
        agent.load_state_dict(best_state)

        ckpt_dir = run_dir / "checkpoints"
        ckpt_dir.mkdir(exist_ok=True)
        source_run = run_records.find_run_dir_for_checkpoint(args.checkpoint, checkpoint)
        save = {
            "model": agent.state_dict(),
            "optimizer": optimizer.state_dict(),
            "global_step": int(checkpoint.get("global_step", 0) or 0) if args.init == "checkpoint" else 0,
            "update": None,
            "config": cfg_dict,
            "run_name": run_name,
            "total_games": 0, "total_wins": 0, "total_losses": 0, "total_draws": 0,
            "total_crashes": 0, "total_early_terms": 0,
            "total_moves_truncated_steps": 0, "total_moves_truncated_count": 0,
            "rolling_outcomes": [],
            "bc": {
                "source_checkpoint": str(args.checkpoint),
                "source_run": None if source_run is None else str(source_run),
                "source_global_step": checkpoint.get("global_step"),
                "init": args.init,
                "datasets": [m["path"] for m in ds.meta],
                "n_train": int(train_rows.sum()), "n_val": int(val_rows.sum()),
                "train_games": n_train_games, "val_games": n_val_games,
                "label_rule": args.label_rule, "label_threshold": args.label_threshold,
                "label_audit": label_audit, "loss_mask": args.loss_mask,
                "train": args.train, "train_facing": bool(args.train_facing),
                "critic": args.critic,
                "epochs_run": epochs_run, "best_epoch": best_epoch,
                "best_val": {k: float(v) for k, v in best_val.items()},
                "epoch0_val": {k: float(v) for k, v in epoch0_val.items()},
                "label": args.label,
                "args": {k: (v if isinstance(v, (int, float, str, bool, type(None))) else list(v))
                         for k, v in vars(args).items()},
            },
        }
        torch.save(save, ckpt_dir / "latest.pt")
        print(f"\nBest epoch {best_epoch}: val {_fmt(best_val)}")
        print(f"Checkpoint: {ckpt_dir / 'latest.pt'}")
        print("\n  Greedy eval (compare with the source checkpoint's baseline and oracle-drive win rates):")
        print(f"    poetry run python eval.py --checkpoint {ckpt_dir / 'latest.pt'} --deterministic --num-episodes 1000 --seed 1")
        print("\n  Remaining regret of the clone:")
        print(f"    poetry run python search_oracle.py --checkpoint {ckpt_dir / 'latest.pt'} --drive agent --num-games 100 --workers 12")
    except BaseException:
        status = "crashed"
        run_records.finalize_record(run_dir, "crashed", error=traceback.format_exc()[-2000:])
        raise
    finally:
        writer.close()
    metrics = {f"bc_val_{k}": float(v) for k, v in best_val.items()}
    metrics.update({"bc_best_epoch": best_epoch, "bc_epochs_run": epochs_run,
                    "bc_n_train": int(train_rows.sum()), "bc_n_val": int(val_rows.sum())})
    run_records.update_record(run_dir, progress={"last_checkpoint": "checkpoints/latest.pt",
                                                 "last_checkpoint_at": run_records.now_iso()})
    run_records.finalize_record(run_dir, status, metrics=metrics)
    return 0


if __name__ == "__main__":
    sys.exit(main())
