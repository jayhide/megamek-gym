"""Is the short disengagement after first contact worth W - L?  A frozen policy with its
out-of-sight destinations taken away, against a control that perturbs it the same way.

The no-contact pre-reading (docs/experiments/2026-12-08-no-contact-prereading.md) found the
Jenner / Trebuchet Desert Mountain 2 controls' ``time_cost`` tax in fewer short disengagements
(a round or two out of the enemy's sight after first contact, then a re-engagement), an
association.  This tool intervenes on a frozen checkpoint's greedy policy at the decisions where
it would disengage:

  trigger       first contact has happened (some finished round with line of sight either way as
                the firing phase reads it, ``mirror_draw_diagnosis.firing_los``) and the policy's
                greedy destination hex is *out of sight*: no legal move to it has ``has_los`` (the
                observation's own per-destination line of sight to the enemy's current hex)

Arms (``--arms``; the first is the baseline the others are compared with):

  policy        the checkpoint, greedy (never intervenes)
  stay          at every trigger: the greedy action among the *in-sight* hexes (the disengagement
                removed); no in-sight hex -> the policy's own action ("unforced")
  swap          at every trigger: the greedy action among the *other out-of-sight* hexes (a
                disengagement kept, the policy pushed off its first choice the same way); none ->
                the policy's own action
  swapm         at every trigger: the greedy action among the out-of-sight hexes whose logit is not
                above the best in-sight hex's (a disengagement kept, the policy pushed at least as far
                down its own preference list as ``stay`` pushes it); none -> the policy's own action
  stay1, swap1, swapm1
                as stay / swap / swapm, at the game's first trigger only (one deviation each, at the
                same state)

"Greedy among a set" = ``select_action_greedy`` with the destination mask cut to the set: the
highest-logit hex of the set, then the policy's greedy facing on it.  ``swapm - stay`` is the
value of disengaging net of the cost of being pushed off the argmax by as much; ``policy - swapm``
is that cost (``swap``: the smallest push that keeps a disengagement).  Every arm's game equals the policy's until its first intervention
(``tests/test_disengage_value.py``).  Env seeds are those of ``loss_anatomy.py run`` (same starts
and dice).

Usage::

    disengage_value.py run --checkpoint runs/<run>/checkpoints/latest.pt \\
        --arms policy stay swap stay1 swap1 --seeds 1-1000 --workers 6 --out rec.json.gz
    disengage_value.py report rec_a.json.gz rec_b.json.gz ...   # pooled over records
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import multiprocessing
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from engage_value import load_config  # noqa: E402
from mirror_draw_diagnosis import analyze_game, firing_los, round_series  # noqa: E402

from megamek_gym.agent import OUTCOME_MAP, load_spatial_agent, select_action_greedy  # noqa: E402
from megamek_gym.sim.env import MegaMekSimEnv  # noqa: E402

ARMS = ("policy", "stay", "swap", "swapm", "stay1", "swap1", "swapm1")
CPU = torch.device("cpu")


def parse_seeds(text: str) -> list[int]:
    out: list[int] = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out.extend(range(int(a), int(b) + 1) if b else [int(a)])
    return out


def hex_sight(env: MegaMekSimEnv) -> dict[int, bool]:
    """Flat hex index -> any legal move to it has ``has_los`` (the observation's field)."""
    w = env.board_width
    moves = env._last_raw_obs.get("legal_moves") or []
    out: dict[int, bool] = {}
    for key, idx in env._hex_move_lookup.items():
        h = key[1] * w + key[0]
        los = bool(moves[idx].get("has_los")) if idx < len(moves) else False
        out[h] = out.get(h, False) or los
    return out


def dest_logits(agent, obs) -> torch.Tensor:
    with torch.no_grad():
        obs_t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
        _, board = agent._split_obs(obs_t)
        return agent.dest_head(agent.spatial_encoder(board)).view(-1)


class Driver:
    def __init__(self, arm: str, env: MegaMekSimEnv, agent):
        if arm not in ARMS:
            raise ValueError(f"unknown arm {arm!r}: expected one of {ARMS}")
        self.arm, self.env, self.agent = arm, env, agent
        self.kind = arm.rstrip("1")
        self.once = arm.endswith("1")
        self.contact = False
        self.steps = 0             # decisions so far (1-based index of the current one)
        self._seen_rounds = 0
        self.triggers = 0          # decisions with the trigger
        self.forced = 0            # of them, the action replaced
        self.unforced = 0          # of them, no hex in the arm's set
        self.first_trigger_round = None
        self.subs: list[dict] = []  # per forced decision: probabilities of greedy / substitute hex

    def _update_contact(self) -> None:
        game = self.env._game
        log = game.round_log
        while not self.contact and self._seen_rounds < len(log):
            e = log[self._seen_rounds]
            self._seen_rounds += 1
            snap = (e.get("phase_snapshots") or {}).get("post_movement") or e.get("unit_states") or []
            if len(snap) >= 2 and snap[0]["x"] >= 0 and snap[1]["x"] >= 0 \
                    and any(firing_los(game.board, game.los_table, e)):
                self.contact = True
        self._seen_rounds = len(log)

    def act(self, obs, info) -> np.ndarray:
        self.steps += 1
        mask = info["action_mask"]
        greedy = select_action_greedy(self.agent, obs, mask, CPU)
        if self.kind == "policy":
            return greedy
        self._update_contact()
        if not self.contact or (self.once and self.triggers > 0):
            return greedy
        sight = hex_sight(self.env)
        g_hex = int(greedy[0])
        if sight.get(g_hex, False):
            return greedy
        self.triggers += 1
        if self.first_trigger_round is None:
            self.first_trigger_round = int(info.get("round", 0))
        dest = np.asarray(mask["dest_mask"], dtype=bool)
        logits = dest_logits(self.agent, obs)
        legal = torch.tensor(dest)
        in_sight = [h for h, s in sight.items() if s and dest[h]]
        if self.kind == "stay":
            allowed = in_sight
        else:
            allowed = [h for h, s in sight.items() if not s and h != g_hex and dest[h]]
            if self.kind == "swapm":
                top = max((float(logits[h]) for h in in_sight), default=None)
                allowed = [] if top is None else [h for h in allowed if float(logits[h]) <= top]
        if not allowed:
            self.unforced += 1
            return greedy
        cut = np.zeros_like(dest)
        cut[allowed] = True
        action = select_action_greedy(self.agent, obs, dict(mask, dest_mask=cut), CPU)
        p = torch.softmax(logits.masked_fill(~legal, -1e8), 0)
        s_hex = int(action[0])
        assert s_hex in allowed
        rank = int((logits[legal] > logits[s_hex]).sum())  # 0 = the argmax
        self.forced += 1
        self.subs.append({"r": int(info.get("round", 0)), "step": self.steps, "g_hex": g_hex, "s_hex": s_hex,
                          "p_greedy": round(float(p[g_hex]), 4),
                          "p_sub": round(float(p[s_hex]), 4), "rank_sub": rank})
        return action


def play_game(env: MegaMekSimEnv, agent, arm: str, seed: int, obs_info=None) -> dict:
    obs, info = obs_info if obs_info is not None else env.reset(seed=seed)
    game = env._game
    starts = [list(h) for h in game.deploy_hexes[:2]]
    driver = Driver(arm, env, agent)
    done = False
    actions = []
    while not done:
        a = driver.act(obs, info)
        actions.append([int(v) for v in a])
        obs, r, term, trunc, info = env.step(a)
        done = term or trunc
    outcome = OUTCOME_MAP.get(info.get("game_outcome", 0), "DRAW")
    g = analyze_game(game, outcome)
    g.update(seed=seed, arm=arm, starts=starts, round_series=round_series(game), actions=actions,
             triggers=driver.triggers, forced=driver.forced, unforced=driver.unforced,
             first_trigger_round=driver.first_trigger_round, subs=driver.subs)
    return g


def run_task(task: dict) -> list[dict]:
    torch.set_num_threads(1)
    if task.get("worker"):
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    cfg = load_config(task["checkpoint"], task.get("config"))
    env = MegaMekSimEnv(config=cfg)
    agent, _, _ = load_spatial_agent(task["checkpoint"], board_h=cfg.resolved_board_height,
                                     board_w=cfg.resolved_board_width, device=CPU)
    games = []
    for seed in task["seeds"]:
        for arm in task["arms"]:
            games.append(play_game(env, agent, arm, seed))
    env.close()
    return games


def run(checkpoint: str, arms: list[str], seeds: list[int], config_path: str | None = None,
        workers: int = 1):
    for a in arms:
        if a not in ARMS:
            raise ValueError(f"unknown arm {a!r}: expected one of {ARMS}")
    cfg = load_config(checkpoint, config_path)
    base = dict(checkpoint=checkpoint, config=config_path, arms=arms)
    n = max(1, min(workers, len(seeds)))
    tasks = [dict(base, seeds=seeds[i::n]) for i in range(n)]
    if n == 1:
        results = [run_task(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=n, mp_context=multiprocessing.get_context("spawn")) as pool:
            results = list(pool.map(run_task, [dict(t, worker=True) for t in tasks]))
    order = {a: i for i, a in enumerate(arms)}
    games = sorted((g for res in results for g in res), key=lambda g: (order[g["arm"]], g["seed"]))
    return cfg, games


# ---------------------------------------------------------------------------
# Readings
# ---------------------------------------------------------------------------

def phases(g: dict) -> dict:
    """P / O / I rounds and re-contacts (the pre-reading's A1r split: line of sight either way
    as the firing phase reads it)."""
    P = O = I = rec = 0
    seen = prev = False
    for r in sorted(g["round_series"], key=lambda x: x["r"]):
        s = any(r["sees"])
        if s:
            I += 1
            if seen and not prev:
                rec += 1
            seen = True
        elif seen:
            O += 1
        else:
            P += 1
        prev = s
    return {"P": P, "O": O, "I": I, "recontacts": rec}


def score(g: dict) -> int:
    return (g["outcome"] == "WIN") - (g["outcome"] == "LOSS")


def paired(a: list[dict], b: list[dict]) -> dict | None:
    """a - b in W - L points, paired on (record, seed)."""
    bb = {(g["_rec"], g["seed"]): g for g in b}
    d = np.array([score(g) - score(bb[(g["_rec"], g["seed"])]) for g in a
                  if (g["_rec"], g["seed"]) in bb], dtype=float)
    if len(d) < 2:
        return None
    return {"pairs": len(d), "diff": float(100 * d.mean()), "se": float(100 * d.std(ddof=1) / math.sqrt(len(d)))}


def summarize_arm(games: list[dict]) -> dict:
    n = len(games)
    w = sum(g["outcome"] == "WIN" for g in games)
    l = sum(g["outcome"] == "LOSS" for g in games)
    ph = [phases(g) for g in games]
    subs = [s for g in games for s in g["subs"]]
    mean = (lambda xs: float(np.mean(xs)) if len(xs) else None)
    return dict(games=n, wins=w, losses=l, draws=n - w - l, margin_pct=100 * (w - l) / n if n else None,
                rounds=mean([g["rounds"] for g in games]),
                P=mean([p["P"] for p in ph]), O=mean([p["O"] for p in ph]), I=mean([p["I"] for p in ph]),
                recontacts=mean([p["recontacts"] for p in ph]),
                triggers=mean([g["triggers"] for g in games]), forced=mean([g["forced"] for g in games]),
                unforced=mean([g["unforced"] for g in games]),
                games_forced_pct=100 * sum(g["forced"] > 0 for g in games) / n if n else None,
                p_greedy=mean([s["p_greedy"] for s in subs]), p_sub=mean([s["p_sub"] for s in subs]),
                rank_sub=mean([s["rank_sub"] for s in subs]))


def summarize(games: list[dict], arms: list[str]) -> dict:
    by = {a: [g for g in games if g["arm"] == a] for a in arms}
    out = {"arms": {a: summarize_arm(by[a]) for a in arms}, "paired": {}}
    pairs = [("stay", "policy"), ("swap", "policy"), ("swapm", "policy"), ("swap", "stay"), ("swapm", "stay"),
             ("stay1", "policy"), ("swap1", "policy"), ("swapm1", "policy"), ("swap1", "stay1"),
             ("swapm1", "stay1")]
    for a, b in pairs:
        if by.get(a) and by.get(b):
            out["paired"][f"{a} - {b}"] = paired(by[a], by[b])
    return out


def format_summary(s: dict) -> str:
    def f(v, spec="{:.2f}"):
        return "-" if v is None else spec.format(v)

    lines = [f"{'arm':7s} {'n':>5s} {'W / L / D':>15s} {'W-L%':>6s} {'rounds':>6s} {'P':>5s} {'O':>5s} {'I':>5s} "
             f"{'recon':>5s} {'trig':>5s} {'forced':>6s} {'unf':>5s} {'g%':>5s} {'p_gr':>5s} {'p_sub':>5s} {'rank':>5s}"]
    for a, r in s["arms"].items():
        lines.append(f"{a:7s} {r['games']:5d} {r['wins']:5d}/{r['losses']:4d}/{r['draws']:4d} "
                     f"{f(r['margin_pct'], '{:+.1f}'):>6s} {f(r['rounds'], '{:.1f}'):>6s} {f(r['P']):>5s} "
                     f"{f(r['O']):>5s} {f(r['I']):>5s} {f(r['recontacts']):>5s} {f(r['triggers']):>5s} "
                     f"{f(r['forced']):>6s} {f(r['unforced']):>5s} {f(r['games_forced_pct'], '{:.0f}'):>5s} "
                     f"{f(r['p_greedy']):>5s} {f(r['p_sub']):>5s} {f(r['rank_sub'], '{:.1f}'):>5s}")
    lines.append("")
    for k, v in s["paired"].items():
        if v:
            lines.append(f"  {k:16s} W-L {v['diff']:+6.2f} ± {v['se']:.2f}  ({v['pairs']} pairs)")
    return "\n".join(lines)


def write_json(path: str, obj) -> None:
    data = json.dumps(obj).encode()
    Path(path).write_bytes(gzip.compress(data) if path.endswith(".gz") else data)


def read_json(path: str):
    data = Path(path).read_bytes()
    return json.loads(gzip.decompress(data) if path.endswith(".gz") else data)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="play the arms on seeded greedy games")
    r.add_argument("--checkpoint", required=True)
    r.add_argument("--config", default=None, help="config YAML (default: the checkpoint's)")
    r.add_argument("--arms", nargs="+", default=list(ARMS), help=f"of {ARMS}; the first is the baseline")
    r.add_argument("--seeds", default="1-1000", help="env seeds, e.g. 1-1000 or 3,7,9")
    r.add_argument("--workers", type=int, default=1)
    r.add_argument("--out", default=None, help="summary + per-game records as JSON (.gz compressed)")
    p = sub.add_parser("report", help="pooled summary of run records (paired on record and seed)")
    p.add_argument("records", nargs="+")
    args = ap.parse_args(argv)
    if args.cmd == "run":
        cfg, games = run(args.checkpoint, args.arms, parse_seeds(args.seeds), args.config, args.workers)
        for g in games:
            g["_rec"] = 0
        print(f"{cfg.rl_unit} vs {cfg.opponent_unit[0]} on {cfg.board}: {len(games) // len(args.arms)} games per arm")
        print(format_summary(summarize(games, args.arms)))
        if args.out:
            for g in games:
                g.pop("_rec", None)
            write_json(args.out, {"checkpoint": args.checkpoint, "arms": args.arms, "seeds": args.seeds,
                                  "games": games})
        return 0
    games, arms = [], []
    for i, path in enumerate(args.records):
        d = read_json(path)
        arms = arms or d["arms"]
        for g in d["games"]:
            g["_rec"] = i
            games.append(g)
    print(f"{len(args.records)} records")
    print(format_summary(summarize(games, arms)))
    return 0


if __name__ == "__main__":
    # A workstation job: waits for room in the memory budget, runs capped (megamek_gym/workstation.py).
    from megamek_gym import workstation
    workstation.ensure_job("tool", default_workers=1)
    sys.exit(main())
