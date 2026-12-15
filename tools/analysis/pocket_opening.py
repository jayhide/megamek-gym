"""Is going into the open early worth it?  A scripted opening, then the checkpoint's own policy.

On Desert Mountain 2 the UrbanMech and Hunchback mirror standoffs start in the north-west
*pocket* behind the ridge (RL start hexes (0..4,0) (0..2,1)); from there the reply-informed
Hunchback runs into the open south of the ridge by round 3 and wins, the reply-informed UrbanMech
holds at the pocket mouth and draws (docs/experiments/2026-12-07-urbie-standoff-pred.md).  This
tool plays the same seeded games under *opening arms* that take the first decisions on the fastest
path to a target hex in the open and then hand control to the checkpoint's own greedy policy, and
compares them paired with the policy's own games (W / L / D, Δ(W − L), return under the
checkpoint's training reward).

Arms (``--arms``; the first one is the baseline the others are compared with):

  policy        the checkpoint, greedy
  go:X,Y        scripted on the fastest path to hex (X, Y) until the unit stands on it, the enemy
                is in sight at the decision, or the round exceeds ``--go-cap``; then the policy
  hold:X,Y      as ``go`` but the script also stays on (X, Y), facing the enemy, until the enemy
                is in sight at the decision or the round exceeds ``--hold-cap``; then the policy
  open:X,Y@fire as ``hold`` but sight does not hand back: the script goes to (X, Y) and stays there
                facing the enemy until the first round in which either side fired a weapon while the
                RL unit stood in the open (rows y >= 4) at fire time has been played, or the round
                exceeds ``--hold-cap``; then the policy (from the next decision)
  open:X,Y@N    the script (as ``open``) plays every decision of rounds 1..N; the policy from N + 1
  stay:X,Y      the script (as ``open``) plays the whole game: the open hex as a fixed position

The script's move at a decision: among the legal destinations (hex, facing), the one with the
fewest rounds left to (X, Y) on the empty board (``RouteTable``: the unit's pristine move graph over
(hex, facing) states, ``movement.enumerate_moves`` per state), then the highest success
probability, then the nearest to (X, Y), then facing the enemy, then the lowest index.  "In sight" is
the firing phase's line (``firing.unit_los`` on the units as they stand), either way.

Until its first scripted decision an opening game is the policy's game; after the hand-back the
policy plays from whatever state the opening left (``tests/test_pocket_opening.py`` shows a no-op
script reproduces the policy's game exactly, and that games are a function of the seed).

Only seeds whose RL start hex is in ``--rl-starts`` (default the pocket) are kept; the env seed is
the one of ``loss_anatomy.py run`` / ``mirror_draw_diagnosis.py`` (same start hexes and dice).

Usage::

    pocket_opening.py --checkpoint runs/<run>/checkpoints/latest.pt \\
        --arms policy go:2,4 hold:2,4 --seeds 1-1000 --workers 6 --out rec.json.gz
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import multiprocessing
import os
import sys
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from engage_value import game_terms, load_config  # noqa: E402
from loss_anatomy import cap_class  # noqa: E402
from mirror_draw_diagnosis import analyze_game, round_series  # noqa: E402

from megamek_gym.agent import OUTCOME_MAP, load_spatial_agent, select_action_greedy  # noqa: E402
from megamek_gym.oracle import facing_relative  # noqa: E402
from megamek_gym.sim import firing  # noqa: E402
from megamek_gym.sim.env import MegaMekSimEnv  # noqa: E402
from megamek_gym.sim.movement import enumerate_moves  # noqa: E402
from megamek_gym.sim.unit import Unit  # noqa: E402

POCKET = ((0, 0), (1, 0), (2, 0), (3, 0), (4, 0), (0, 1), (1, 1), (2, 1))
MOUTH = ((0, 2), (0, 3), (1, 3), (1, 2))
OPEN_Y = 4  # rows y >= 4: south of the ridge
ARM_KINDS = ("policy", "go", "hold", "open", "stay")
GO_CAP = 5
HOLD_CAP = 12
FAR = 10 ** 6


@dataclass(frozen=True)
class Arm:
    name: str
    kind: str
    target: tuple[int, int] | None = None
    until: str | int | None = None  # open arms: "fire" or the last scripted round


def parse_arm(spec: str) -> Arm:
    kind, _, rest = spec.partition(":")
    bad = ValueError(f"unknown arm {spec!r}: expected policy | go:X,Y | hold:X,Y | open:X,Y@fire | "
                     f"open:X,Y@N | stay:X,Y")
    if kind not in ARM_KINDS or (kind == "policy") != (rest == ""):
        raise bad
    if kind == "policy":
        return Arm(spec, kind)
    rest, _, until = rest.partition("@")
    if (kind == "open") != (until != ""):
        raise bad
    try:
        x, y = rest.split(",")
        target = (int(x), int(y))
        if kind == "open" and until != "fire":
            until = int(until)
            if until < 1:
                raise ValueError
    except ValueError:
        raise bad from None
    return Arm(spec, kind, target, until if kind == "open" else None)


def parse_seeds(text: str) -> list[int]:
    """``1-1000`` / ``1,5,9`` / ``1-3,7`` -> seed list."""
    out: list[int] = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out.extend(range(int(a), int(b) + 1) if b else [int(a)])
    return out


# ---------------------------------------------------------------------------
# The route: rounds to a target hex over the pristine unit's move graph
# ---------------------------------------------------------------------------

class RouteTable:
    """Rounds needed to stand on a target hex from every (x, y, facing) state of the board.

    The graph is the unit's pristine move set per state on the empty board (one
    ``enumerate_moves`` per state, no enemy, no heat or damage); ``rounds_to(goal)`` is a reverse
    BFS from every facing of the goal hex.
    """

    def __init__(self, template, board):
        self.template, self.board = template, board
        self._succ: dict[tuple[int, int, int], set[tuple[int, int, int]]] = {}
        self._pred: dict[tuple[int, int, int], set[tuple[int, int, int]]] | None = None
        self._dist: dict[tuple[int, int], dict[tuple[int, int, int], int]] = {}

    def successors(self, state: tuple[int, int, int]) -> set[tuple[int, int, int]]:
        s = self._succ.get(state)
        if s is None:
            u = Unit(template=self.template, entity_id=1, owner=0)
            u.deploy(state[0], state[1], state[2])
            s = {(m["dest_x"], m["dest_y"], m["facing"]) for m in enumerate_moves(u, self.board)}
            self._succ[state] = s
        return s

    def _build(self) -> None:
        pred: dict[tuple[int, int, int], set[tuple[int, int, int]]] = {}
        for x in range(self.board.width):
            for y in range(self.board.height):
                for f in range(6):
                    for t in self.successors((x, y, f)):
                        pred.setdefault(t, set()).add((x, y, f))
        self._pred = pred

    def rounds_to(self, goal: tuple[int, int]) -> dict[tuple[int, int, int], int]:
        d = self._dist.get(goal)
        if d is None:
            if self._pred is None:
                self._build()
            d = {(goal[0], goal[1], f): 0 for f in range(6)}
            q = deque(d)
            while q:
                s = q.popleft()
                for p in self._pred.get(s, ()):
                    if p not in d:
                        d[p] = d[s] + 1
                        q.append(p)
            self._dist[goal] = d
        return d


_TABLES: dict[tuple[str, str], RouteTable] = {}


def route_table(env: MegaMekSimEnv) -> RouteTable:
    game = env._game
    key = (game.rl_unit.template.name, str(getattr(env.config, "board", "")))
    t = _TABLES.get(key)
    if t is None:
        t = _TABLES[key] = RouteTable(game.rl_unit.template, game.board)
    return t


def route_action(env: MegaMekSimEnv, table: RouteTable, goal: tuple[int, int]) -> np.ndarray:
    """Spatial action of the legal destination with the fewest rounds left to ``goal``."""
    game = env._game
    enemy, board, w = game.opp_units[0], game.board, env.board_width
    dist = table.rounds_to(goal)
    moves = env._last_raw_obs.get("legal_moves") or []
    best, best_key = None, None
    for key, idx in env._hex_move_lookup.items():
        x, y, f = key[0], key[1], key[2]
        m = moves[idx] if idx < len(moves) else {}
        rank = (dist.get((x, y, f), FAR), -float(m.get("success_probability", 1.0)),
                board.hex_distance(x, y, *goal), facing_relative(board, x, y, f, enemy), idx)
        if best_key is None or rank < best_key:
            best, best_key = (x, y, f), rank
    if best is None:
        rl = game.rl_unit
        return np.array([rl.y * w + rl.x, rl.facing])
    return np.array([best[1] * w + best[0], best[2]])


def fired_in_open(entry: dict) -> bool:
    """A round-log entry in which either side fired a weapon while the RL unit stood (at fire time)
    in the open rows y >= ``OPEN_Y``."""
    snap = (entry.get("phase_snapshots") or {}).get("post_movement") or entry.get("unit_states") or []
    if not snap or snap[0].get("y", -1) < OPEN_Y:
        return False
    fires = [entry.get("rl_firing") or {}, ((entry.get("opp_firings") or [None])[0]) or {}]
    return any(f.get("hits") for f in fires)


def in_sight(game) -> bool:
    rl, opp = game.rl_unit, game.opp_units[0]
    return bool(firing.unit_los(rl, opp, game.board, game.los_table)[0]
                or firing.unit_los(opp, rl, game.board, game.los_table)[0])


# ---------------------------------------------------------------------------
# Playing games
# ---------------------------------------------------------------------------

class Driver:
    """Who plays each decision of one game for an arm (module docstring)."""

    def __init__(self, arm: Arm, env: MegaMekSimEnv, agent, go_cap: int = GO_CAP, hold_cap: int = HOLD_CAP):
        self.arm, self.env, self.agent = arm, env, agent
        self.go_cap, self.hold_cap = go_cap, hold_cap
        self.handed_back = arm.kind == "policy"
        self.handback_round = None
        self.handback_reason = None
        self.script_steps = 0
        self.goal_round = None  # first decision at which the unit stood on the target

    def scripted(self, rnd: int) -> bool:
        if self.handed_back:
            return False
        game = self.env._game
        rl = game.rl_unit
        at_goal = (rl.x, rl.y) == self.arm.target
        if at_goal and self.goal_round is None:
            self.goal_round = rnd
        reason = None
        if self.arm.kind == "stay":
            return True
        if self.arm.kind == "open":
            if self.arm.until == "fire":
                if any(fired_in_open(e) for e in game.round_log):
                    reason = "fire"
                elif rnd > self.hold_cap:
                    reason = "cap"
            elif rnd > self.arm.until:
                reason = "round"
        elif in_sight(game):
            reason = "sight"
        elif self.arm.kind == "go" and at_goal:
            reason = "goal"
        elif rnd > (self.go_cap if self.arm.kind == "go" else self.hold_cap):
            reason = "cap"
        if reason:
            self.handed_back, self.handback_round, self.handback_reason = True, rnd, reason
            return False
        return True

    def script(self) -> np.ndarray:
        return route_action(self.env, route_table(self.env), self.arm.target)

    def act(self, obs, info) -> np.ndarray:
        if self.scripted(int(info.get("round", 0))):
            self.script_steps += 1
            return self.script()
        return select_action_greedy(self.agent, obs, info["action_mask"], torch.device("cpu"))


def play_game(env: MegaMekSimEnv, agent, arm: Arm, seed: int, go_cap: int = GO_CAP,
              hold_cap: int = HOLD_CAP, obs_info=None) -> dict:
    obs, info = obs_info if obs_info is not None else env.reset(seed=seed)
    game = env._game
    starts = [list(h) for h in game.deploy_hexes[:2]]
    driver = Driver(arm, env, agent, go_cap, hold_cap)
    rewards = []
    done = False
    while not done:
        obs, r, term, trunc, info = env.step(driver.act(obs, info))
        rewards.append(round(float(r), 5))
        done = term or trunc
    outcome = OUTCOME_MAP.get(info.get("game_outcome", 0), "DRAW")
    g = analyze_game(game, outcome)
    g.update(seed=seed, arm=arm.name, starts=starts, rewards=rewards,
             round_series=round_series(game), script_steps=driver.script_steps,
             handback_round=driver.handback_round, handback_reason=driver.handback_reason,
             goal_round=driver.goal_round,
             components={k: round(float(v), 4) for k, v in (info.get("reward_components") or {}).items()})
    return g


def run_task(task: dict) -> list[dict]:
    torch.set_num_threads(1)
    if task.get("worker"):
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    cfg = load_config(task["checkpoint"], task.get("config"))
    env = MegaMekSimEnv(config=cfg)
    arms = [parse_arm(a) for a in task["arms"]]
    agent, _, _ = load_spatial_agent(task["checkpoint"], board_h=cfg.resolved_board_height,
                                     board_w=cfg.resolved_board_width, device=torch.device("cpu"))
    starts = {tuple(h) for h in task["rl_starts"]} if task.get("rl_starts") else None
    games = []
    for seed in task["seeds"]:
        obs_info = env.reset(seed=seed)
        if starts is not None and tuple(env._game.deploy_hexes[0]) not in starts:
            continue
        for i, arm in enumerate(arms):
            g = play_game(env, agent, arm, seed, task["go_cap"], task["hold_cap"],
                          obs_info if i == 0 else None)
            games.append(g)
    env.close()
    return games


def run(checkpoint: str, arms: list[str], seeds: list[int], rl_starts=POCKET, config_path: str | None = None,
        go_cap: int = GO_CAP, hold_cap: int = HOLD_CAP, workers: int = 1):
    for a in arms:
        parse_arm(a)
    cfg = load_config(checkpoint, config_path)
    base = dict(checkpoint=checkpoint, config=config_path, arms=arms, go_cap=go_cap, hold_cap=hold_cap,
                rl_starts=[list(h) for h in rl_starts] if rl_starts else None)
    n = max(1, min(workers, len(seeds)))
    tasks = [dict(base, seeds=seeds[i::n]) for i in range(n)]
    if workers <= 1 or n == 1:
        results = [run_task(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=n, mp_context=multiprocessing.get_context("spawn")) as pool:
            results = list(pool.map(run_task, [dict(t, worker=True) for t in tasks]))
    order = {a: i for i, a in enumerate(arms)}
    games = sorted((g for res in results for g in res), key=lambda g: (order[g["arm"]], g["seed"]))
    return cfg, games


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

def first_in_sight(g: dict) -> int | None:
    return next((r["r"] for r in g["round_series"] if any(r["sees"])), None)


def pos_at(g: dict, rnd: int) -> tuple[int, int] | None:
    rs = [r for r in g["round_series"] if r["r"] <= rnd]
    return tuple(rs[-1]["pos"][0]) if rs else None


def paired(games: list[dict], base: list[dict]) -> dict | None:
    b = {g["seed"]: g for g in base}
    pairs = [(g, b[g["seed"]]) for g in games if g["seed"] in b]
    if len(pairs) < 2:
        return None

    def stat(score):
        d = np.array([score(x) - score(y) for x, y in pairs], dtype=float)
        return float(100 * d.mean()), float(100 * d.std(ddof=1) / math.sqrt(len(d)))

    win = stat(lambda g: g["outcome"] == "WIN")
    margin = stat(lambda g: (g["outcome"] == "WIN") - (g["outcome"] == "LOSS"))
    return dict(pairs=len(pairs), win_diff=win[0], win_se=win[1], margin_diff=margin[0], margin_se=margin[1])


def summarize_arm(games: list[dict], gammas: list[float]) -> dict:
    n = len(games)
    w = sum(g["outcome"] == "WIN" for g in games)
    l = sum(g["outcome"] == "LOSS" for g in games)
    pct = (lambda k: 100 * k / n) if n else (lambda k: None)
    fis = [first_in_sight(g) for g in games]
    stand = sum(cap_class(g) in ("P", "E") for g in games)
    out = dict(games=n, wins=w, losses=l, draws=n - w - l, win_pct=pct(w), loss_pct=pct(l),
               fight_win_share=100 * w / (w + l) if w + l else None,
               margin_pct=pct(w - l), standoff_pct=pct(stand),
               fis_le5_pct=pct(sum(f is not None and f <= 5 for f in fis)),
               never_in_sight_pct=pct(sum(f is None for f in fis)),
               goal_reached_pct=pct(sum(g["goal_round"] is not None for g in games)),
               handback=dict(Counter(str(g["handback_reason"]) for g in games)),
               handback_round=float(np.mean([g["handback_round"] for g in games if g["handback_round"]]))
               if any(g["handback_round"] for g in games) else None,
               open_at={}, pocket_or_mouth_at={}, returns={})
    for k in (3, 6, 10):
        ps = [pos_at(g, k) for g in games]
        out["open_at"][k] = pct(sum(p is not None and p[1] >= OPEN_Y for p in ps))
        out["pocket_or_mouth_at"][k] = pct(sum(p is not None and (p in POCKET or p in MOUTH) for p in ps))
    for gm in gammas:
        out["returns"][str(gm)] = float(np.mean([game_terms(g, gm)[0] for g in games])) if n else None
    return out


def summarize(games: list[dict], arms: list[str], gammas: list[float]) -> dict:
    by = {a: [g for g in games if g["arm"] == a] for a in arms}
    out = {"baseline": arms[0], "gammas": gammas, "arms": {}}
    for a in arms:
        s = summarize_arm(by[a], gammas)
        if a != arms[0]:
            s["vs_baseline"] = paired(by[a], by[arms[0]])
        out["arms"][a] = s
    return out


def format_summary(s: dict) -> str:
    def f(v, spec="{:.1f}"):
        return "-" if v is None else spec.format(v)

    lines = [f"{'arm':14s} {'n':>4s} {'W / L / D':>13s} {'W-L%':>6s} {'stand%':>6s} {'fis<=5':>6s} "
             f"{'never':>5s} {'goal%':>5s} {'open r3/6/10':>16s} {'pocket+mouth r6/10':>18s} {'W/(W+L)':>7s}  hand-back"]
    for a, r in s["arms"].items():
        lines.append(f"{a:14s} {r['games']:4d} {r['wins']:4d}/{r['losses']:3d}/{r['draws']:3d} "
                     f"{f(r['margin_pct'], '{:+.1f}'):>6s} {f(r['standoff_pct']):>6s} {f(r['fis_le5_pct']):>6s} "
                     f"{f(r['never_in_sight_pct']):>5s} {f(r['goal_reached_pct']):>5s} "
                     f"{'/'.join(f(r['open_at'][k], '{:.0f}') for k in (3, 6, 10)):>16s} "
                     f"{'/'.join(f(r['pocket_or_mouth_at'][k], '{:.0f}') for k in (6, 10)):>18s} "
                     f"{f(r['fight_win_share']):>7s}  "
                     f"{dict(sorted(r['handback'].items()))} r{f(r['handback_round'])}")
    lines.append("")
    lines.append(f"vs {s['baseline']} (paired on seed), return at gamma {', '.join(str(g) for g in s['gammas'])}:")
    for a, r in s["arms"].items():
        v = r.get("vs_baseline")
        rets = "  ".join(f(r["returns"][str(g)], "{:+.3f}") for g in s["gammas"])
        if v:
            lines.append(f"  {a:14s} win {v['win_diff']:+6.1f} ± {v['win_se']:.1f}   "
                         f"W-L {v['margin_diff']:+6.1f} ± {v['margin_se']:.1f}   ({v['pairs']} pairs)   return {rets}")
        else:
            lines.append(f"  {a:14s} {'':48s}   return {rets}")
    return "\n".join(lines)


def write_json(path: str, obj) -> None:
    data = json.dumps(obj).encode()
    Path(path).write_bytes(gzip.compress(data) if path.endswith(".gz") else data)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--config", default=None, help="config YAML (default: the checkpoint's)")
    ap.add_argument("--arms", nargs="+", default=["policy", "go:2,4", "hold:2,4"],
                    help="policy | go:X,Y | hold:X,Y | open:X,Y@fire | open:X,Y@N | stay:X,Y; "
                         "the first is the baseline")
    ap.add_argument("--seeds", default="1-1000", help="env seeds, e.g. 1-1000 or 3,7,9")
    ap.add_argument("--rl-starts", nargs="*", default=None,
                    help="keep seeds whose RL start hex is one of these x,y (default: the pocket; "
                         "'all' keeps every seed)")
    ap.add_argument("--go-cap", type=int, default=GO_CAP)
    ap.add_argument("--hold-cap", type=int, default=HOLD_CAP)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", default=None, help="summary + per-game records as JSON (.gz compressed)")
    args = ap.parse_args(argv)
    if args.rl_starts is None:
        starts = POCKET
    elif args.rl_starts == ["all"]:
        starts = None
    else:
        starts = tuple(tuple(int(v) for v in t.split(",")) for t in args.rl_starts)
    cfg, games = run(args.checkpoint, args.arms, parse_seeds(args.seeds), starts, args.config,
                     args.go_cap, args.hold_cap, args.workers)
    gammas = list(dict.fromkeys([float(cfg.gamma), 0.99, 1.0]))
    s = summarize(games, args.arms, gammas)
    print(f"{cfg.rl_unit} vs {cfg.opponent_unit[0]} on {cfg.board}: "
          f"{len(games) // len(args.arms)} games per arm")
    print(format_summary(s))
    if args.out:
        write_json(args.out, {"checkpoint": args.checkpoint, "arms": args.arms, "seeds": args.seeds,
                              "rl_starts": [list(h) for h in starts] if starts else None,
                              "go_cap": args.go_cap, "hold_cap": args.hold_cap,
                              "summary": s, "games": games})
    return 0


if __name__ == "__main__":
    # A workstation job: waits for room in the memory budget, runs capped (megamek_gym/workstation.py).
    from megamek_gym import workstation
    workstation.ensure_job("tool", default_workers=1)
    sys.exit(main())
