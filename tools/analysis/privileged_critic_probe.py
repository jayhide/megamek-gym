"""Offline precheck for a privileged critic: would a value head that also sees the
Princess-reply planes predict returns better than one on the actor's observation?

A privileged (asymmetric) critic can only help the actor through a better
baseline, i.e. a lower-variance advantage.  That needs the privileged input to
explain return variance the actor's observation does not.  This measures it
without training a policy: play sampled games with trained checkpoints (the
training distribution), record each decision's observation, the four
``princess_reply_channels`` planes for the same state, the reward and the
checkpoint's own value, then fit fresh critics with and without the planes and
compare held-out R² of the return (docs/experiments/2026-11-24-privileged-critic-probe.md).

    poetry run python tools/analysis/privileged_critic_probe.py collect \
        --checkpoints runs/<run>/checkpoints/latest.pt ... --num-games 500 --out <dir>/data
    poetry run python tools/analysis/privileged_critic_probe.py fit --data <dir>/data --out <dir>/fit.json

Targets: ``mc`` = discounted return to the end of the game, ``gae`` = the
trainer's regression target (GAE(λ) advantage + the checkpoint's value), both
with the checkpoint's gamma; a truncated game ends the return, as in
``train_ppo.py``.  Splits are by game (70 / 15 / 15); the epoch is chosen on
val and reported on test.  Inputs: ``actor`` (the observation as trained),
``priv`` (the same plus the four reply planes as extra board channels) and
``reward`` (the observation plus the step's own reward: a positive control, the
value of one round of hindsight, which bounds what any privileged input about
that round can add).  Heads:
``mean`` (the agent's critic: global mean pool of the encoder + base features)
and ``meanmax`` (mean and max pool, so a per-destination plane is not diluted
over the board).  Every model is a fresh ``SpatialEncoder`` + 512-512 MLP.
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

from megamek_gym.agent import (SpatialEncoder, load_config_from_checkpoint,  # noqa: E402
                               load_spatial_agent, masks_to_tensors)
from megamek_gym.config import MegaMekConfig  # noqa: E402
from megamek_gym.observation import OBS_SIZE, REPLY_CHANNELS, _encode_reply_channels  # noqa: E402

KEYS = ("obs", "priv", "reward", "value", "first", "game", "step")


# --------------------------------------------------------------------------
# collect
# --------------------------------------------------------------------------

def reply_planes(env) -> np.ndarray:
    """The four ``princess_reply_channels`` planes (flat, 4 * H * W) for the
    state the env's current observation shows."""
    from megamek_gym.sim.reply import predict_replies
    hw = env.board_height * env.board_width
    buf = np.zeros(REPLY_CHANNELS * hw, dtype=np.float32)
    feats = predict_replies(env._game, env._curr_obs.get("legal_moves", []))
    if feats:
        _encode_reply_channels(buf, 0, env.board_width, env.board_height, 0, feats)
    return buf


def _play(job: tuple) -> dict:
    ckpt, game_ids, seed_base, out_path, megamek_dir = job
    torch.set_num_threads(1)
    from megamek_gym.sim.env import MegaMekSimEnv
    raw = load_config_from_checkpoint(ckpt)
    cfg = MegaMekConfig.from_saved(raw)
    cfg.megamek_dir = megamek_dir
    if cfg.princess_reply_channels:
        raise ValueError(f"{ckpt} already observes the reply channels")
    env = MegaMekSimEnv(config=cfg)
    device = torch.device("cpu")
    agent, _, _ = load_spatial_agent(ckpt, board_h=cfg.resolved_board_height,
                                     board_w=cfg.resolved_board_width, device=device)
    rows = {k: [] for k in KEYS}
    wins = 0
    for g in game_ids:
        torch.manual_seed(seed_base + g)
        obs, info = env.reset(seed=seed_base + g)
        done, t = False, 0
        while not done:
            m = masks_to_tensors(info["action_mask"], device)
            with torch.no_grad():
                a, _, _, v = agent.get_action_and_value(
                    torch.as_tensor(obs, dtype=torch.float32)[None], m["dest_mask"],
                    m["facing_mask"], target_mask=m.get("target_mask"),
                    mode_mask=m.get("mode_mask"))
            rows["obs"].append(obs.astype(np.float32))
            rows["priv"].append(reply_planes(env))
            rows["value"].append(float(v))
            rows["first"].append(int(bool(env._game.rl_moves_first)))
            rows["game"].append(g)
            rows["step"].append(t)
            obs, reward, te, tr, info = env.step(a[0].numpy())
            rows["reward"].append(float(reward))
            done = te or tr
            t += 1
        wins += int(info.get("game_outcome", 0) == 1)
    env.close()
    np.savez_compressed(
        out_path, obs=np.asarray(rows["obs"], dtype=np.float32),
        priv=np.asarray(rows["priv"], dtype=np.float32),
        reward=np.asarray(rows["reward"], dtype=np.float32),
        value=np.asarray(rows["value"], dtype=np.float32),
        first=np.asarray(rows["first"], dtype=np.int8),
        game=np.asarray(rows["game"], dtype=np.int64), step=np.asarray(rows["step"], dtype=np.int32))
    return {"file": str(out_path), "samples": len(rows["game"]), "games": len(game_ids), "wins": wins}


def collect(args) -> dict:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs, gammas, lams = [], set(), set()
    for ci, ckpt in enumerate(args.checkpoints):
        raw = load_config_from_checkpoint(ckpt)
        gammas.add(float(raw.get("gamma", 0.9)))
        lams.add(float(raw.get("gae_lambda", 0.95)))
        ids = np.arange(args.num_games) + ci * 1_000_000   # game ids unique across checkpoints
        for wi, chunk in enumerate(np.array_split(ids, args.chunks)):
            if len(chunk):
                jobs.append((ckpt, chunk.tolist(), args.seed_base,
                             out / f"part_c{ci}_{wi:03d}.npz", args.megamek_dir))
    if len(gammas) != 1 or len(lams) != 1:
        raise ValueError(f"checkpoints disagree on gamma / gae_lambda: {gammas} / {lams}")
    t0 = time.time()
    if args.workers <= 1:
        parts = [_play(j) for j in jobs]
    else:
        with mp.get_context("spawn").Pool(args.workers) as pool:
            parts = pool.map(_play, jobs, chunksize=1)
    games = sum(p["games"] for p in parts)
    meta = {
        "checkpoints": list(args.checkpoints), "seed_base": args.seed_base,
        "gamma": gammas.pop(), "gae_lambda": lams.pop(),
        "games": games, "samples": sum(p["samples"] for p in parts),
        "win_rate": round(100 * sum(p["wins"] for p in parts) / games, 1),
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
    return {k: np.concatenate([p[k] for p in parts]) for k in KEYS}, meta


def returns(reward: np.ndarray, value: np.ndarray, game: np.ndarray, gamma: float,
            lam: float) -> tuple[np.ndarray, np.ndarray]:
    """(mc, gae) return targets.  Samples must be stored game by game in step
    order (as ``collect`` writes them); every game ends in a terminal step."""
    n = len(reward)
    mc = np.zeros(n, dtype=np.float32)
    gae = np.zeros(n, dtype=np.float32)
    run = adv = 0.0
    for i in range(n - 1, -1, -1):
        last = i == n - 1 or game[i + 1] != game[i]
        if last:
            run = adv = 0.0
        next_v = 0.0 if last else float(value[i + 1])
        run = float(reward[i]) + gamma * run
        adv = float(reward[i]) + gamma * next_v - float(value[i]) + gamma * lam * adv
        mc[i] = run
        gae[i] = adv + float(value[i])
    return mc, gae


def split_by_game(games: np.ndarray, seed: int = 0, fracs=(0.70, 0.15)) -> dict[str, np.ndarray]:
    """Boolean sample masks ``train`` / ``val`` / ``test``; a game's samples never straddle a split."""
    ids = np.unique(games)
    rng = np.random.default_rng(seed)
    rng.shuffle(ids)
    a, b = int(len(ids) * fracs[0]), int(len(ids) * (fracs[0] + fracs[1]))
    return {"train": np.isin(games, ids[:a]), "val": np.isin(games, ids[a:b]),
            "test": np.isin(games, ids[b:])}


class Critic(nn.Module):
    """Fresh encoder over ``channels`` board planes + a 512-512 value MLP."""

    def __init__(self, channels: int, board_h: int, board_w: int, head: str = "mean",
                 hidden_channels: int = 32, hidden_size: int = 512):
        super().__init__()
        if head not in ("mean", "meanmax"):
            raise ValueError(f"unknown head {head!r}")
        self.channels, self.board_h, self.board_w, self.head = channels, board_h, board_w, head
        self.encoder = SpatialEncoder(channels, hidden_channels)
        pooled = hidden_channels * (2 if head == "meanmax" else 1)
        self.mlp = nn.Sequential(nn.Linear(pooled + OBS_SIZE, hidden_size), nn.ReLU(),
                                 nn.Linear(hidden_size, hidden_size), nn.ReLU(),
                                 nn.Linear(hidden_size, 1))

    def forward(self, base: torch.Tensor, board: torch.Tensor) -> torch.Tensor:
        hf = self.encoder(board.view(-1, self.channels, self.board_h, self.board_w))
        parts = [hf.mean(dim=(2, 3))]
        if self.head == "meanmax":
            parts.append(hf.amax(dim=(2, 3)))
        return self.mlp(torch.cat(parts + [base], dim=-1)).squeeze(-1)


EXTRA_CHANNELS = {"actor": 0, "priv": REPLY_CHANNELS, "reward": 1}


def _batch(data: dict, idx: np.ndarray, inputs: str, device):
    """(base, flat board) for ``inputs``: ``actor`` = the observation, ``priv``
    = + the four reply planes, ``reward`` = + one plane holding the step's own
    reward (a positive control: what one round of hindsight is worth)."""
    obs = torch.as_tensor(data["obs"][idx], device=device)
    board = obs[:, OBS_SIZE:]
    if inputs == "priv":
        board = torch.cat([board, torch.as_tensor(data["priv"][idx], device=device)], dim=1)
    elif inputs == "reward":
        hw = data["priv"].shape[1] // REPLY_CHANNELS
        r = torch.as_tensor(data["reward"][idx], device=device)
        board = torch.cat([board, r[:, None].expand(-1, hw)], dim=1)
    return obs[:, :OBS_SIZE], board


def r2(pred: np.ndarray, target: np.ndarray) -> float:
    var = float(np.var(target))
    return float(1.0 - np.mean((pred - target) ** 2) / var) if var > 0 else 0.0


@torch.no_grad()
def predict(model: Critic, data: dict, idx: np.ndarray, inputs: str, device, batch: int = 2048) -> np.ndarray:
    model.eval()
    out = [model(*_batch(data, idx[i:i + batch], inputs, device)).cpu().numpy()
           for i in range(0, len(idx), batch)]
    return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)


def fit_one(data: dict, target: np.ndarray, splits: dict, inputs: str, head: str, board_hw: tuple,
            device, seed: int, epochs: int, lr: float, batch: int) -> dict:
    """Train one critic; returns R² on test (and its moves-first / moves-second
    halves) at the epoch with the best val R²."""
    torch.manual_seed(seed)
    hw = board_hw[0] * board_hw[1]
    channels = (data["obs"].shape[1] - OBS_SIZE) // hw + EXTRA_CHANNELS[inputs]
    model = Critic(channels, board_hw[0], board_hw[1], head).to(device)
    idx = {k: np.flatnonzero(m) for k, m in splits.items()}
    mu, sd = float(target[idx["train"]].mean()), float(target[idx["train"]].std()) or 1.0
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    steps = epochs * max(1, int(np.ceil(len(idx["train"]) / batch)))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    rng = np.random.default_rng(seed)
    best = {"val": -np.inf}
    for epoch in range(epochs):
        model.train()
        perm = rng.permutation(idx["train"])
        for i in range(0, len(perm), batch):
            j = np.sort(perm[i:i + batch])
            y = torch.as_tensor((target[j] - mu) / sd, device=device)
            loss = ((model(*_batch(data, j, inputs, device)) - y) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        val = r2(predict(model, data, idx["val"], inputs, device) * sd + mu, target[idx["val"]])
        if val > best["val"]:
            p = predict(model, data, idx["test"], inputs, device) * sd + mu
            y = target[idx["test"]]
            first = data["first"][idx["test"]].astype(bool)
            tr = idx["train"][:len(idx["test"])]
            best = {"val": val, "epoch": epoch + 1, "test": r2(p, y),
                    "test_first": r2(p[first], y[first]), "test_second": r2(p[~first], y[~first]),
                    "train": r2(predict(model, data, tr, inputs, device) * sd + mu, target[tr])}
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in best.items()}


def fit(args) -> dict:
    data, meta = load_dataset(args.data)
    cfg = load_config_from_checkpoint(meta["checkpoints"][0])
    from megamek_gym.agent import checkpoint_board_dims
    board_hw = checkpoint_board_dims(cfg)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    mc, gae = returns(data["reward"], data["value"], data["game"], meta["gamma"], meta["gae_lambda"])
    targets = {"mc": mc, "gae": gae}
    splits = split_by_game(data["game"], seed=0)
    test = splits["test"]
    out = {
        "data": args.data, "samples": int(len(mc)), "games": int(len(np.unique(data["game"]))),
        "split": {k: int(m.sum()) for k, m in splits.items()},
        "moves_first_share": round(float(data["first"].mean()), 3),
        "priv_nonzero_share": round(float((np.abs(data["priv"]).sum(axis=1) > 0).mean()), 3),
        # The checkpoints' own critics on the same test games (trained on 3M steps each).
        "checkpoint_critic": {t: round(r2(data["value"][test], y[test]), 4) for t, y in targets.items()},
        "fits": [],
    }
    for tname in args.targets:
        for head in args.heads:
            for inputs in args.inputs:
                runs = [fit_one(data, targets[tname], splits, inputs, head, board_hw, device,
                                args.seed + s, args.epochs, args.lr, args.batch)
                        for s in range(args.seeds)]
                row = {"target": tname, "head": head, "inputs": inputs, "runs": runs}
                for k in ("test", "test_first", "test_second", "val", "train"):
                    row[k] = round(float(np.mean([r[k] for r in runs])), 4)
                out["fits"].append(row)
                print(f"{tname:4s} {head:8s} {inputs:6s} test {row['test']:.4f} "
                      f"(first {row['test_first']:.4f} second {row['test_second']:.4f}) "
                      f"val {row['val']:.4f} train {row['train']:.4f} "
                      f"seeds {[r['test'] for r in runs]}", flush=True)
    # Headline: per target, best priv head minus best actor head (test R²).
    out["delta"] = {}
    for tname in args.targets:
        rows = [r for r in out["fits"] if r["target"] == tname]
        a = max(r["test"] for r in rows if r["inputs"] == "actor")
        p = max(r["test"] for r in rows if r["inputs"] == "priv")
        out["delta"][tname] = {"actor": a, "priv": p, "delta": round(p - a, 4)}
        ctrl = [r["test"] for r in rows if r["inputs"] == "reward"]
        if ctrl:
            out["delta"][tname]["reward_control_delta"] = round(max(ctrl) - a, 4)
    print(json.dumps({k: v for k, v in out.items() if k != "fits"}, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=2))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--checkpoints", nargs="+", required=True)
    c.add_argument("--num-games", type=int, default=500, help="games per checkpoint")
    c.add_argument("--seed-base", type=int, default=700000)
    c.add_argument("--workers", type=int, default=12)
    c.add_argument("--chunks", type=int, default=8, help="files per checkpoint")
    c.add_argument("--megamek-dir", default="../megamek")
    c.add_argument("--out", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--data", required=True)
    f.add_argument("--targets", nargs="+", default=["mc", "gae"], choices=["mc", "gae"])
    f.add_argument("--heads", nargs="+", default=["mean", "meanmax"], choices=["mean", "meanmax"])
    f.add_argument("--inputs", nargs="+", default=["actor", "priv", "reward"],
                   choices=["actor", "priv", "reward"], help="actor and priv are required for the delta")
    f.add_argument("--seeds", type=int, default=2)
    f.add_argument("--epochs", type=int, default=12)
    f.add_argument("--lr", type=float, default=1e-3)
    f.add_argument("--batch", type=int, default=512)
    f.add_argument("--seed", type=int, default=0)
    f.add_argument("--cpu", action="store_true")
    f.add_argument("--out", default="")
    args = ap.parse_args(argv)
    return collect(args) if args.cmd == "collect" else fit(args)


if __name__ == "__main__":
    # A workstation job: waits for room in the memory budget, runs capped (megamek_gym/workstation.py).
    from megamek_gym import workstation
    workstation.ensure_job("tool", default_workers=12)
    main()
