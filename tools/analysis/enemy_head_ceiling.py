"""Offline accuracy ceiling of the enemy-hex predictor behind ``predicted_reply_channels``.

How accurate can an ``EnemyHexHead``-style predictor be made on the states the
predicted-reply policies actually visit?  No policy training: play games with
the policies, record every valid prediction target, then fit predictor
variants supervised and score top-1 on held-out games.

Two steps (docs/experiments/2026-11-20-predictor-accuracy.md):

    # 1. collect (sampled play = the training distribution; --deterministic = greedy play)
    poetry run python tools/analysis/enemy_head_ceiling.py collect \
        --checkpoints runs/<pred run>/checkpoints/latest.pt ... --num-games 1200 --out <dir>/sampled
    poetry run python tools/analysis/enemy_head_ceiling.py collect --deterministic \
        --checkpoints ... --num-games 300 --seed-base 500000 --out <dir>/greedy

    # 2. fit
    poetry run python tools/analysis/enemy_head_ceiling.py fit --data <dir>/sampled \
        --greedy <dir>/greedy --out <dir>/fit.json

A sample is one RL-moves-first decision whose reply the env could score
(``info["pred_reply_valid"]``): the predictor's input (the observation up to
the predicted-reply block), the chosen destination hex and facing, and the
enemy's actual firing-phase hex (``info["aux_target"]``).  Splits are by game
(70 / 15 / 15 train / val / test); the epoch is chosen on val and reported on
test and on the greedy set.

Variants: ``frozen`` (the predictor checkpoint as is), ``finetune`` (the same
weights trained on these states), ``scratch`` (same architecture, fresh
weights), and ``+facing`` forms whose head context also gets an embedding of
the RL unit's chosen facing (Princess's reply depends on it; the env's block
could supply the representative move's facing).  ``--fractions`` reruns the
best variant on subsets of the training games (is the fit data-limited?).
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from megamek_gym.agent import (SpatialHierarchicalAgent, aux_enemy_loss, load_config_from_checkpoint,  # noqa: E402
                               load_spatial_agent, masks_to_tensors, select_action_greedy,
                               spatial_agent_kwargs)
from megamek_gym.config import MegaMekConfig  # noqa: E402


# --------------------------------------------------------------------------
# collect
# --------------------------------------------------------------------------

def _play(job: tuple) -> dict:
    """Worker: play ``n_games`` with one checkpoint, return the samples' file."""
    ckpt, game_ids, seed_base, deterministic, out_path, megamek_dir = job
    torch.set_num_threads(1)
    from megamek_gym.sim.env import MegaMekSimEnv
    raw = load_config_from_checkpoint(ckpt)
    cfg = MegaMekConfig.from_saved(raw)
    cfg.megamek_dir = megamek_dir
    if not cfg.predicted_reply_channels:
        raise ValueError(f"{ckpt} was not trained with predicted_reply_channels")
    env = MegaMekSimEnv(config=cfg)
    device = torch.device("cpu")
    agent, _, _ = load_spatial_agent(ckpt, board_h=cfg.resolved_board_height,
                                     board_w=cfg.resolved_board_width, device=device)
    n_in = env._predictor.input_size
    obs_l, dest_l, face_l, tgt_l, hit_l, game_l = [], [], [], [], [], []
    wins = 0
    for g in game_ids:
        torch.manual_seed(seed_base + g)
        obs, info = env.reset(seed=seed_base + g)
        done = False
        while not done:
            if deterministic:
                action = select_action_greedy(agent, obs, info["action_mask"], device)
            else:
                m = masks_to_tensors(info["action_mask"], device)
                with torch.no_grad():
                    a, _, _, _ = agent.get_action_and_value(
                        torch.as_tensor(obs, dtype=torch.float32)[None], m["dest_mask"],
                        m["facing_mask"], target_mask=m.get("target_mask"),
                        mode_mask=m.get("mode_mask"))
                action = a[0].numpy()
            prev = obs
            obs, _, te, tr, info = env.step(action)
            done = te or tr
            if info["pred_reply_valid"]:
                obs_l.append(prev[:n_in].astype(np.float32))
                dest_l.append(int(action[0]))
                face_l.append(int(action[-1]))
                tgt_l.append(int(info["aux_target"]))
                hit_l.append(int(info["pred_reply_hit"]))
                game_l.append(g)
        wins += int(info.get("game_outcome", 0) == 1)
    env.close()
    np.savez(out_path, obs=np.asarray(obs_l, dtype=np.float32), dest=np.asarray(dest_l, dtype=np.int64),
             facing=np.asarray(face_l, dtype=np.int64), target=np.asarray(tgt_l, dtype=np.int64),
             hit=np.asarray(hit_l, dtype=np.int8), game=np.asarray(game_l, dtype=np.int64))
    return {"file": str(out_path), "samples": len(tgt_l), "hits": int(sum(hit_l)),
            "games": len(game_ids), "wins": wins}


def collect(args) -> dict:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = []
    for ci, ckpt in enumerate(args.checkpoints):
        raw = load_config_from_checkpoint(ckpt)
        ids = np.arange(args.num_games) + ci * 1_000_000   # game ids unique across checkpoints
        for wi, chunk in enumerate(np.array_split(ids, args.chunks)):
            if len(chunk):
                jobs.append((ckpt, chunk.tolist(), args.seed_base, args.deterministic,
                             out / f"part_c{ci}_{wi:03d}.npz", args.megamek_dir))
    t0 = time.time()
    if args.workers <= 1:
        parts = [_play(j) for j in jobs]
    else:
        with mp.get_context("spawn").Pool(args.workers) as pool:
            parts = pool.map(_play, jobs, chunksize=1)
    n = sum(p["samples"] for p in parts)
    meta = {
        "checkpoints": list(args.checkpoints),
        "predictor": str(raw.get("predicted_reply_channels", "")),
        "deterministic": bool(args.deterministic), "seed_base": args.seed_base,
        "games": sum(p["games"] for p in parts), "samples": n,
        "online_acc": round(sum(p["hits"] for p in parts) / max(n, 1), 4),
        "win_rate": round(100 * sum(p["wins"] for p in parts) / sum(p["games"] for p in parts), 1),
        "files": [Path(p["file"]).name for p in parts], "seconds": round(time.time() - t0, 1),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps({k: v for k, v in meta.items() if k != "files"}, indent=2))
    return meta


# --------------------------------------------------------------------------
# fit
# --------------------------------------------------------------------------

def load_dataset(path: str) -> tuple[dict, dict]:
    d = Path(path)
    meta = json.loads((d / "meta.json").read_text())
    parts = [np.load(d / f) for f in meta["files"]]
    data = {k: np.concatenate([p[k] for p in parts]) for k in ("obs", "dest", "facing", "target", "hit", "game")}
    return data, meta


def split_by_game(games: np.ndarray, seed: int = 0, fracs=(0.70, 0.15)) -> dict[str, np.ndarray]:
    """Boolean sample masks ``train`` / ``val`` / ``test``; a game's samples never straddle a split."""
    ids = np.unique(games)
    rng = np.random.default_rng(seed)
    rng.shuffle(ids)
    a, b = int(len(ids) * fracs[0]), int(len(ids) * (fracs[0] + fracs[1]))
    return {"train": np.isin(games, ids[:a]), "val": np.isin(games, ids[a:b]),
            "test": np.isin(games, ids[b:])}


class Probe(nn.Module):
    """The predictor's encoder + ``EnemyHexHead``, masked as ``ReplyPredictor``
    masks it (the enemy's reachable set, minus the chosen destination), with an
    optional embedding of the chosen facing added to the head's context."""

    def __init__(self, agent: SpatialHierarchicalAgent, facing: bool):
        super().__init__()
        self.agent = agent
        self.face = None
        if facing:
            self.face = nn.Embedding(6, agent.aux_head.ctx_proj.out_features)
            nn.init.zeros_(self.face.weight)   # starts as the facing-blind head

    def forward(self, obs, dest, facing):
        ag = self.agent
        base, board = ag._split_obs(obs)
        hf = ag.spatial_encoder(board)
        idx = torch.arange(obs.shape[0], device=obs.device)
        dest_feats = hf[idx, :, dest // ag.board_w, dest % ag.board_w]
        head = ag.aux_head
        ctx = head.ctx_proj(torch.cat([dest_feats, base], dim=-1))
        if self.face is not None:
            ctx = ctx + self.face(facing)
        logits = head.out(torch.relu(head.hex_proj(hf) + ctx[:, :, None, None])).flatten(1)
        logits = logits.masked_fill(~ag.enemy_mask(obs), -1e8)
        logits[idx, dest] = -1e8
        return logits


def make_probe(predictor_ckpt: str, variant: str, device, seed: int) -> Probe:
    agent, ckpt, _ = load_spatial_agent(predictor_ckpt, device=device)
    if variant.startswith("scratch"):
        torch.manual_seed(seed)
        cfg = ckpt.get("config", {})
        agent = SpatialHierarchicalAgent(board_h=agent.board_h, board_w=agent.board_w,
                                         **spatial_agent_kwargs(cfg)).to(device)
    torch.manual_seed(seed + 1)
    return Probe(agent, variant.endswith("+facing")).to(device)


@torch.no_grad()
def evaluate(model: Probe, data: dict, mask: np.ndarray | None, device, batch: int = 1024) -> dict:
    model.eval()
    idx = np.flatnonzero(mask) if mask is not None else np.arange(len(data["target"]))
    hit = n = 0
    nll = 0.0
    for i in range(0, len(idx), batch):
        j = idx[i:i + batch]
        logits = model(torch.as_tensor(data["obs"][j], device=device),
                       torch.as_tensor(data["dest"][j], device=device),
                       torch.as_tensor(data["facing"][j], device=device))
        tgt = torch.as_tensor(data["target"][j], device=device)
        loss, acc, k = aux_enemy_loss(logits, tgt, torch.ones_like(tgt))
        # Targets outside the mask count as misses (the online diagnostic counts them too).
        hit += float(acc) * int(k)
        nll += float(loss) * int(k)
        n += len(j)
    return {"acc": round(hit / max(n, 1), 4), "nll": round(nll / max(n, 1), 4), "n": int(n)}


def fit_variant(predictor_ckpt: str, variant: str, data: dict, splits: dict, greedy: dict | None,
                device, epochs: int, lr: float, batch: int, seed: int,
                train_mask: np.ndarray | None = None, save: str = "") -> dict:
    model = make_probe(predictor_ckpt, variant, device, seed)
    if save and model.face is not None:
        raise ValueError("--save writes a predictor checkpoint; '+facing' variants are not loadable as one")
    tr = np.flatnonzero(splits["train"] if train_mask is None else train_mask)
    res = {"variant": variant, "train_samples": int(len(tr)), "curve": []}
    if variant == "frozen":
        res.update(epoch=0, val=evaluate(model, data, splits["val"], device),
                   test=evaluate(model, data, splits["test"], device),
                   greedy=evaluate(model, greedy, None, device) if greedy else None)
        return res
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    steps = epochs * max(1, len(tr) // batch)
    warm = max(1, steps // 10)   # linear warm-up, then cosine to zero
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + np.cos(np.pi * min(s, steps) / steps)))
    rng = np.random.default_rng(seed)
    best = None
    for ep in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(tr)
        for i in range(0, len(perm) - batch + 1, batch):
            j = np.sort(perm[i:i + batch])
            logits = model(torch.as_tensor(data["obs"][j], device=device),
                           torch.as_tensor(data["dest"][j], device=device),
                           torch.as_tensor(data["facing"][j], device=device))
            tgt = torch.as_tensor(data["target"][j], device=device)
            loss, _, _ = aux_enemy_loss(logits, tgt, torch.ones_like(tgt))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        val = evaluate(model, data, splits["val"], device)
        res["curve"].append({"epoch": ep, "val_acc": val["acc"], "val_nll": val["nll"]})
        if best is None or val["acc"] > best["val"]["acc"]:
            best = {"epoch": ep, "val": val, "test": evaluate(model, data, splits["test"], device),
                    "greedy": evaluate(model, greedy, None, device) if greedy else None}
            if save:
                best_state = {k: v.detach().cpu().clone() for k, v in model.agent.state_dict().items()}
        print(f"  {variant:18s} ep {ep:2d}  val {val['acc']:.4f}  nll {val['nll']:.3f}", flush=True)
    res.update(best)
    if save:
        # A predictor checkpoint ReplyPredictor loads (predicted_reply_channels: <save>).
        src = torch.load(predictor_ckpt, map_location="cpu", weights_only=False)
        Path(save).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model": best_state, "config": src.get("config", {}), "global_step": src.get("global_step"),
                    "update": src.get("update"),
                    "enemy_head_ceiling": {"source": predictor_ckpt, "variant": variant, "epoch": best["epoch"],
                                           "val": best["val"], "test": best["test"], "greedy": best["greedy"]}},
                   save)
        res["saved"] = save
    res["train"] = evaluate(model, data, np.isin(np.arange(len(data["target"])), tr[:5000]), device)
    return res


def fit(args) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    data, meta = load_dataset(args.data)
    greedy, gmeta = load_dataset(args.greedy) if args.greedy else (None, None)
    predictor = args.predictor or meta["predictor"]
    splits = split_by_game(data["game"], seed=args.seed)
    out = {
        "predictor": predictor, "data": {k: v for k, v in meta.items() if k != "files"},
        "greedy_data": {k: v for k, v in gmeta.items() if k != "files"} if gmeta else None,
        "splits": {k: int(v.sum()) for k, v in splits.items()},
        "online_acc": {k: round(float(data["hit"][v].mean()), 4) for k, v in splits.items()},
        "greedy_online_acc": round(float(greedy["hit"].mean()), 4) if greedy else None,
        "epochs": args.epochs, "lr": args.lr, "variants": [], "fractions": [],
    }
    print(f"samples {out['splits']}  online acc {out['online_acc']}  greedy {out['greedy_online_acc']}")
    for v in args.variants:
        r = fit_variant(predictor, v, data, splits, greedy, device, args.epochs, args.lr, args.batch, args.seed,
                        save=args.save if v == args.save_variant else "")
        out["variants"].append(r)
        print(f"{v:18s} epoch {r['epoch']:2d}  val {r['val']['acc']:.4f}  test {r['test']['acc']:.4f}"
              + (f"  greedy {r['greedy']['acc']:.4f}" if r.get("greedy") else ""), flush=True)
    trained = [r for r in out["variants"] if r["variant"] != "frozen"]
    if trained and args.fractions:
        bestv = max(trained, key=lambda r: r["val"]["acc"])["variant"]
        train_games = np.unique(data["game"][splits["train"]])
        for f in args.fractions:
            sub = np.isin(data["game"], train_games[:int(len(train_games) * f)])
            r = fit_variant(predictor, bestv, data, splits, greedy, device, args.epochs, args.lr,
                            args.batch, args.seed, train_mask=sub)
            r["fraction"] = f
            del r["curve"]
            out["fractions"].append(r)
            print(f"{bestv} @ {f:.2f} of train games ({r['train_samples']} samples): "
                  f"val {r['val']['acc']:.4f}  test {r['test']['acc']:.4f}", flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=2))
        print(f"wrote {args.out}")
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--checkpoints", nargs="+", required=True)
    c.add_argument("--num-games", type=int, default=1200, help="games per checkpoint")
    c.add_argument("--seed-base", type=int, default=100000)
    c.add_argument("--deterministic", action="store_true", help="greedy play (default: sampled)")
    c.add_argument("--workers", type=int, default=12)
    c.add_argument("--chunks", type=int, default=8, help="files per checkpoint")
    c.add_argument("--megamek-dir", default="../megamek")
    c.add_argument("--out", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--data", required=True)
    f.add_argument("--greedy", default="")
    f.add_argument("--predictor", default="", help="default: the predictor the data's policies used")
    f.add_argument("--variants", nargs="+",
                   default=["frozen", "finetune", "finetune+facing", "scratch", "scratch+facing"])
    f.add_argument("--fractions", nargs="*", type=float, default=[0.25, 0.5])
    f.add_argument("--epochs", type=int, default=20)
    f.add_argument("--lr", type=float, default=1e-3)
    f.add_argument("--batch", type=int, default=256)
    f.add_argument("--seed", type=int, default=0)
    f.add_argument("--save", default="", help="write --save-variant's best-epoch weights as a predictor "
                   "checkpoint (usable as predicted_reply_channels)")
    f.add_argument("--save-variant", default="finetune")
    f.add_argument("--cpu", action="store_true")
    f.add_argument("--out", default="")
    args = p.parse_args(argv)
    return collect(args) if args.cmd == "collect" else fit(args)


if __name__ == "__main__":
    # A workstation job: waits for room in the memory budget, runs capped (megamek_gym/workstation.py).
    from megamek_gym import workstation
    workstation.ensure_job("tool", default_workers=12)
    main()
