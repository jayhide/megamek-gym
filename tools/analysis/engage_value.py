"""What is engaging a parked opponent worth?  Scripted go-round arms vs a trained checkpoint.

On City (Downtown) Princess walks into a cul-de-sac from some of her start hexes and stays
there; the trained Hunchback / UrbanMech specialists then wait out of sight and the game is a
never-met draw (docs/experiments/2026-11-16-downtown-draw-cause.md).  This tool plays the same
seeded games under several *arms* and compares W / L / D and the return under the checkpoint's
own training reward, so a ``time_cost`` / ``draw_penalty`` training arm can be sized (or
rejected) without training anything.

Arms (``--arms``, the first one is the baseline the others are compared with):

  policy      the checkpoint, greedy (what the scoreboard measures)
  walk[:R]    scripted: every round move to the legal destination nearest the enemy by street
              distance, facing it; never ends closer than R hexes when it has a choice (R=1)
  hybrid[:R]  the checkpoint, except on decisions where the game is in a *standoff* (no line of
              sight and the enemy has not changed hex for ``--stall-rounds`` decisions): those
              are played by ``walk``.  The policy gets the decision back as soon as there is
              line of sight, so the fight is the trained policy's.
  latch[:R]   as ``hybrid`` but once the standoff triggers the script plays the rest of the game.

Every arm plays the same env seeds from the same opponent start hexes (``--opp-starts``: a
preset or ``x,y`` pairs; the RL unit's start stays random per seed), so differences are paired.
``--opp-starts all`` plays the config's normal random deployment instead.

Standoff reading (every arm): how many games reach a standoff, on what share of standoff
decisions the unit's destination is nearer the enemy by street distance, and the nearest it ever
stood (against where it was when the standoff began).  For a retrained policy this says whether it never tries the walk, starts it and stops,
or arrives.

Standoff subset (``summary["standoff_subset"]``): the same summary restricted to the games in
which the *baseline* reached a standoff.  Until its first standoff decision a ``hybrid`` / ``latch``
game is the baseline policy's game move for move, so on this subset the arms start from the very
states the policy stood in.  This is the reading for boards where the parking does not depend on
the opponent's start (Desert Mountain 2: Princess parks behind the ridge from every start once the
RL unit stands north of it, docs/experiments/2026-12-04-desert-princess-parking.md): play
``--opp-starts all`` and read the subset.  ``--skip-unstalled`` (needs ``policy`` as the first
arm) does not replay a ``hybrid`` / ``latch`` game whose baseline game never reached a standoff:
it is that game, so the policy's record is copied under the arm's name (``copied: true``).

Sizing: per arm the mean return at ``gamma`` (the config's, 0.99 and 1) and, against the
baseline arm, the smallest ``time_cost`` and the smallest ``draw_penalty`` at which the arm's
mean return from round 1 is at least the baseline's (``-`` when no value does it).

Usage:
    poetry run python tools/analysis/engage_value.py --checkpoint runs/<run>/checkpoints/latest.pt \
        --opp-starts culdesac --games-per-start 100 --workers 6 --out engage.json
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing
import os
import sys
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from mirror_draw_diagnosis import analyze_game  # noqa: E402

from megamek_gym.agent import OUTCOME_MAP, load_config_from_checkpoint, load_spatial_agent, select_action_greedy  # noqa: E402
from megamek_gym.config import MegaMekConfig  # noqa: E402
from megamek_gym.oracle import facing_relative  # noqa: E402
from megamek_gym.sim.env import MegaMekSimEnv  # noqa: E402
from megamek_gym.sim.movement import reachable_closure  # noqa: E402

# Opponent start hexes on Map Set 6/16x17 City (Downtown) from which Princess parks out of sight
START_PRESETS = {
    "culdesac": [(9, 15), (10, 15), (11, 16), (12, 15), (12, 16), (13, 16)],  # ends at (9,12) / (10,12)
    "pocket": [(0, 16), (1, 15), (1, 16)],  # south-west pocket (UrbanMech only; sealed for heavier units)
}
ARM_KINDS = ("policy", "walk", "hybrid", "latch")
DEFAULT_ARMS = ["policy", "walk", "walk:2", "walk:3", "hybrid", "latch"]


@dataclass(frozen=True)
class Arm:
    name: str
    kind: str
    min_range: int = 1

    @property
    def needs_agent(self) -> bool:
        return self.kind != "walk"


def parse_arm(spec: str) -> Arm:
    kind, _, r = spec.partition(":")
    if kind not in ARM_KINDS or (kind == "policy" and r):
        raise ValueError(f"unknown arm {spec!r}: expected policy | walk[:R] | hybrid[:R] | latch[:R]")
    min_range = int(r) if r else 1
    if min_range < 1:
        raise ValueError(f"arm {spec!r}: R must be >= 1")
    return Arm(spec, kind, min_range)


def parse_starts(tokens: list[str] | None) -> list[tuple[int, int]] | None:
    """Preset names and ``x,y`` pairs -> hex list; ``None`` (or ``all``) = random deployment."""
    if not tokens or tokens == ["all"]:
        return None
    out: list[tuple[int, int]] = []
    for t in tokens:
        if t in START_PRESETS:
            out.extend(START_PRESETS[t])
        else:
            x, y = t.split(",")
            out.append((int(x), int(y)))
    return out


# ---------------------------------------------------------------------------
# The scripted walker
# ---------------------------------------------------------------------------

class StreetMap:
    """Street distance: BFS over the hexes the unit can ever stand on.

    Nodes are the unit's ``reachable_closure`` from its start (so buildings it cannot enter are
    walls), minus building hexes it *could* enter when ``avoid_buildings`` (walking through a
    building costs piloting rolls); edges join adjacent nodes at most 2 levels apart.
    """

    def __init__(self, template, board, start: tuple[int, int], avoid_buildings: bool = True):
        self.board = board
        nodes = reachable_closure(template, board, start)
        if avoid_buildings:
            nodes = {h for h in nodes if not board.has_building(*h)}
        self.nodes = nodes | {start}
        self._cache: dict[tuple[int, int], dict[tuple[int, int], int]] = {}

    def distances_to(self, target: tuple[int, int]) -> dict[tuple[int, int], int]:
        d = self._cache.get(target)
        if d is None:
            b = self.board
            d = {target: 0}
            q = deque([target])
            while q:
                h = q.popleft()
                for nb in b.neighbors(*h):
                    if nb in d or nb not in self.nodes:
                        continue
                    if abs(b.elevation(*nb) - b.elevation(*h)) > 2:
                        continue
                    d[nb] = d[h] + 1
                    q.append(nb)
            self._cache[target] = d
        return d


def walk_action(env: MegaMekSimEnv, street: StreetMap, min_range: int = 1) -> np.ndarray:
    """Spatial action for the legal destination nearest the enemy by street distance.

    Destinations closer than ``min_range`` hexes are skipped while any other exists.  Ties:
    fewer MP, then hex index.  Facing: the legal one that points most nearly at the enemy.
    Hexes off the street graph rank after every hex on it, by straight-line distance.
    """
    game = env._game
    enemy = game.opp_units[0]
    board = game.board
    dist = street.distances_to((enemy.x, enemy.y))
    moves = env._last_raw_obs.get("legal_moves") or []
    by_hex: dict[tuple[int, int], list[int]] = {}
    mp: dict[tuple[int, int], int] = {}
    for key, idx in env._hex_move_lookup.items():
        h = (key[0], key[1])
        by_hex.setdefault(h, []).append(key[2])
        mp[h] = min(mp.get(h, 10 ** 6), moves[idx].get("mp_used", 0))
    if not by_hex:
        return np.array([game.rl_unit.y * env.board_width + game.rl_unit.x, game.rl_unit.facing])
    hexes = list(by_hex)
    far_enough = [h for h in hexes if board.hex_distance(h[0], h[1], enemy.x, enemy.y) >= min_range]

    def rank(h):
        on = h in dist
        return (0 if on else 1, dist[h] if on else board.hex_distance(h[0], h[1], enemy.x, enemy.y),
                mp.get(h, 0), h[1] * env.board_width + h[0])

    hx, hy = min(far_enough or hexes, key=rank)
    facing = min(by_hex[(hx, hy)], key=lambda f: (facing_relative(board, hx, hy, f, enemy), f))
    return np.array([hy * env.board_width + hx, facing])


class Driver:
    """Chooses who plays each decision of one game for an arm (see the module docstring)."""

    def __init__(self, arm: Arm, env: MegaMekSimEnv, agent, street: StreetMap, stall_rounds: int):
        self.arm, self.env, self.agent, self.street, self.stall_rounds = arm, env, agent, street, stall_rounds
        self.static = 0          # consecutive decisions at which the enemy was in the same hex
        self._last_opp = None
        self.latched = False
        self.script_steps = 0
        self.first_script_round = None
        # Standoff bookkeeping, whoever plays the decision: how often the chosen destination is
        # nearer the enemy by street distance, and the nearest the unit ever stood to it
        self.standoff_decisions = 0
        self.standoff_closing = 0
        self.first_standoff_round = None
        self.street_min = None
        self.street_at_standoff = None  # street distance to the enemy at the first standoff decision
        self.standoff_hexes = None      # (RL unit's hex, enemy's hex) at the first standoff decision

    def standoff(self) -> bool:
        g = self.env._game
        rl, opp = g.rl_unit, g.opp_units[0]
        # the line as the firing phase draws it (the units' current heights: prone, in water)
        from megamek_gym.sim import firing
        return (self.static >= self.stall_rounds
                and not firing.unit_los(rl, opp, g.board, g.los_table)[0])

    def act(self, obs, info) -> np.ndarray:
        opp = self.env._game.opp_units[0]
        pos = (opp.x, opp.y)
        self.static = self.static + 1 if pos == self._last_opp else 0
        self._last_opp = pos
        kind = self.arm.kind
        standoff = self.standoff()
        scripted = kind == "walk" or self.latched
        if not scripted and kind in ("hybrid", "latch") and standoff:
            scripted = True
            self.latched = kind == "latch"
        if scripted:
            self.script_steps += 1
            if self.first_script_round is None:
                self.first_script_round = int(info.get("round", 0))
            action = walk_action(self.env, self.street, self.arm.min_range)
        else:
            action = select_action_greedy(self.agent, obs, info["action_mask"], torch.device("cpu"))
        self._note(action, standoff, pos, info)
        return action

    def _note(self, action, standoff: bool, enemy_hex, info) -> None:
        if self.street is None:
            return
        rl = self.env._game.rl_unit
        dist = self.street.distances_to(enemy_hex)
        here = dist.get((rl.x, rl.y))
        if here is not None:
            self.street_min = here if self.street_min is None else min(self.street_min, here)
        if not standoff:
            return
        self.standoff_decisions += 1
        if self.first_standoff_round is None:
            self.first_standoff_round = int(info.get("round", 0))
            self.street_at_standoff = here
            self.standoff_hexes = [[rl.x, rl.y], list(enemy_hex)]
        w = self.env.board_width
        there = dist.get((int(action[0]) % w, int(action[0]) // w))
        if here is not None and there is not None and there < here:
            self.standoff_closing += 1


# ---------------------------------------------------------------------------
# Playing games
# ---------------------------------------------------------------------------

def load_config(checkpoint: str | None, config_path: str | None) -> MegaMekConfig:
    if config_path:
        cfg = MegaMekConfig.load(config_path)
    else:
        raw = load_config_from_checkpoint(checkpoint)
        cfg = MegaMekConfig.from_saved(raw)
    cfg.env_index = 0
    return cfg


def restrict_opp_start(env: MegaMekSimEnv, start: tuple[int, int]) -> None:
    """Pin the opponent's deployment to one hex of its zone; the RL unit's stays random."""
    if not env._randomize_start or env._swap_start_sides:
        raise ValueError("--opp-starts needs a config with randomize_start and without swap_start_sides")
    if tuple(start) not in set(env._zone_b):
        raise ValueError(f"{tuple(start)} is not in the opponent's deployment zone for this pairing")
    # the opponent's list (MegaMekSimEnv keeps one per side since 2026-11-25); pinning
    # overrides the passive-start exclusion, which is what this tool studies
    env._opp_zone_b = [tuple(start)]


def play_game(env: MegaMekSimEnv, agent, arm: Arm, seed: int, stall_rounds: int = 3,
              avoid_buildings: bool = True) -> dict:
    obs, info = env.reset(seed=seed)
    game = env._game
    rl = game.rl_unit
    starts = tuple(list(h) for h in game.deploy_hexes[:2])
    street = _street_for(env, (rl.x, rl.y), avoid_buildings)
    driver = Driver(arm, env, agent, street, stall_rounds)
    rewards = []
    done = False
    while not done:
        obs, r, term, trunc, info = env.step(driver.act(obs, info))
        rewards.append(round(float(r), 5))
        done = term or trunc
    outcome = OUTCOME_MAP.get(info.get("game_outcome", 0), "DRAW")
    g = analyze_game(game, outcome)
    g.update(seed=seed, arm=arm.name, rl_start=starts[0], opp_start=starts[1], rewards=rewards,
             script_steps=driver.script_steps, first_script_round=driver.first_script_round,
             standoff_decisions=driver.standoff_decisions, standoff_closing=driver.standoff_closing,
             first_standoff_round=driver.first_standoff_round, street_min=driver.street_min,
             street_at_standoff=driver.street_at_standoff, standoff_hexes=driver.standoff_hexes,
             components={k: round(float(v), 4) for k, v in info.get("reward_components", {}).items()})
    return g


def _street_for(env: MegaMekSimEnv, start: tuple[int, int], avoid_buildings: bool) -> StreetMap:
    """One street graph per env and connected component (closures within one graph agree)."""
    cache = env.__dict__.setdefault("_engage_streets", [])
    for avoid, s in cache:
        if avoid == avoid_buildings and start in s.nodes:
            return s
    s = StreetMap(env._game.rl_unit.template, env._game.board, start, avoid_buildings)
    cache.append((avoid_buildings, s))
    return s


def run_task(task: dict) -> list[dict]:
    """One worker task: an env (optionally pinned to one opponent start), every arm, a seed list."""
    torch.set_num_threads(1)
    if task.get("worker"):
        os.environ["CUDA_VISIBLE_DEVICES"] = ""  # CPU workers: never initialise CUDA in a pool process
    cfg = load_config(task["checkpoint"], task["config"])
    env = MegaMekSimEnv(config=cfg)
    if task["opp_start"] is not None:
        restrict_opp_start(env, task["opp_start"])
    arms = [parse_arm(a) for a in task["arms"]]
    agent = None
    if any(a.needs_agent for a in arms):
        agent, _, _ = load_spatial_agent(task["checkpoint"], board_h=cfg.resolved_board_height,
                                         board_w=cfg.resolved_board_width, device=torch.device("cpu"))
    games = []
    base: dict[int, dict] = {}
    for arm in arms:
        for seed in task["seeds"]:
            b = base.get(seed)
            if (task.get("skip_unstalled") and arm.kind in ("hybrid", "latch") and b is not None
                    and not b["standoff_decisions"]):
                # never a standoff in the baseline game: the hybrid / latch game is that game
                games.append(dict(b, arm=arm.name, copied=True))
                continue
            g = play_game(env, agent, arm, seed, task["stall_rounds"], task["avoid_buildings"])
            if arm.kind == "policy" and arm.name == task["arms"][0]:
                base[seed] = g
            games.append(g)
    env.close()
    return games


def run(checkpoint: str | None, arms: list[str], opp_starts: list[tuple[int, int]] | None,
        games_per_start: int, seed_base: int = 1000, config_path: str | None = None,
        stall_rounds: int = 3, avoid_buildings: bool = True, workers: int = 1,
        skip_unstalled: bool = False) -> tuple[MegaMekConfig, list[dict]]:
    """Play every arm on the same seeds.  Returns (config, per-game records)."""
    parsed = [parse_arm(a) for a in arms]
    if skip_unstalled and parsed[0].kind != "policy":
        raise ValueError("--skip-unstalled needs policy as the first (baseline) arm")
    if checkpoint is None and (config_path is None or any(a.needs_agent for a in parsed)):
        raise ValueError("a checkpoint is required unless every arm is walk[:R] and --config is given")
    cfg = load_config(checkpoint, config_path)
    seeds = list(range(seed_base, seed_base + games_per_start))
    base = dict(checkpoint=checkpoint, config=config_path, arms=arms, stall_rounds=stall_rounds,
                avoid_buildings=avoid_buildings, skip_unstalled=skip_unstalled)
    if opp_starts is None:
        n_chunks = max(1, min(workers, len(seeds)))
        tasks = [dict(base, opp_start=None, seeds=seeds[i::n_chunks]) for i in range(n_chunks)]
    else:
        tasks = [dict(base, opp_start=tuple(s), seeds=seeds) for s in opp_starts]
    if workers <= 1 or len(tasks) == 1:
        results = [run_task(t) for t in tasks]
    else:
        # spawn: the parent may have initialised CUDA reading the checkpoint's config
        with ProcessPoolExecutor(max_workers=min(workers, len(tasks)),
                                 mp_context=multiprocessing.get_context("spawn")) as pool:
            results = list(pool.map(run_task, [dict(t, worker=True) for t in tasks]))
    games = [g for res in results for g in res]
    order = {a: i for i, a in enumerate(arms)}
    games.sort(key=lambda g: (order[g["arm"]], tuple(g["opp_start"]), g["seed"]))
    return cfg, games


# ---------------------------------------------------------------------------
# Summaries and sizing
# ---------------------------------------------------------------------------

def game_terms(g: dict, gamma: float) -> tuple[float, float, float]:
    """(discounted return, discounted length, discounted draw indicator) of one game.

    Under a per-round ``time_cost`` c and a draw penalty d (the game was played with d0) the
    return is ``S - c * T + (d0 - d) * G``.
    """
    r = g["rewards"]
    w = [gamma ** t for t in range(len(r))]
    s = sum(x * y for x, y in zip(r, w))
    return s, sum(w), (w[-1] if g["outcome"] == "DRAW" and w else 0.0)


def summarize_arm(games: list[dict], gammas: list[float]) -> dict:
    n = len(games)
    w = sum(g["outcome"] == "WIN" for g in games)
    l = sum(g["outcome"] == "LOSS" for g in games)
    d = n - w - l
    kinds: dict[str, int] = {}
    for g in games:
        kinds[g["kind"]] = kinds.get(g["kind"], 0) + 1

    def mean(vals):
        vals = [v for v in vals if v is not None]
        return float(np.mean(vals)) if vals else None

    out = dict(
        games=n, wins=w, losses=l, draws=d,
        win_pct=100 * w / n, loss_pct=100 * l / n, draw_pct=100 * d / n,
        margin_pct=100 * (w - l) / n, decided_win_pct=(100 * w / (w + l)) if w + l else None,
        kinds=kinds, rounds=mean(g["rounds"] for g in games),
        first_dmg=mean(g["first_dmg"] for g in games),
        scripted_games=sum(g["script_steps"] > 0 for g in games),
        script_steps=mean(g["script_steps"] for g in games),
        first_script_round=mean(g["first_script_round"] for g in games),
        returns={}, terms={},
    )
    so = [g for g in games if g.get("standoff_decisions")]
    n_dec = sum(g["standoff_decisions"] for g in so)
    out["standoff"] = dict(
        games=len(so), decisions=n_dec,
        closing_rate=(sum(g["standoff_closing"] for g in so) / n_dec) if n_dec else None,
        first_round=mean(g["first_standoff_round"] for g in so),
        street_min=mean(g["street_min"] for g in so),
        street_at_standoff=mean(g["street_at_standoff"] for g in so),
        wins=sum(g["outcome"] == "WIN" for g in so), losses=sum(g["outcome"] == "LOSS" for g in so),
        draws=sum(g["outcome"] == "DRAW" for g in so),
    )
    for gamma in gammas:
        terms = [game_terms(g, gamma) for g in games]
        out["terms"][str(gamma)] = [float(np.mean([t[i] for t in terms])) for i in range(3)]
        by = {}
        for oc in ("WIN", "LOSS", "DRAW"):
            by[oc] = mean(t[0] for t, g in zip(terms, games) if g["outcome"] == oc)
        out["returns"][str(gamma)] = dict(mean=out["terms"][str(gamma)][0], **by)
    return out


def break_even(arm_terms: list[float], base_terms: list[float], draw_penalty0: float) -> dict:
    """Smallest time_cost / draw_penalty at which the arm's mean return >= the baseline's.

    0 (or the current draw penalty) when it already is; ``None`` when no value achieves it.
    """
    a_s, a_t, a_g = arm_terms
    b_s, b_t, b_g = base_terms
    gap = b_s - a_s  # what the arm is short of the baseline at the reward the games were played with
    if gap <= 0:
        return dict(gap=gap, time_cost=0.0, draw_penalty=draw_penalty0)
    tc = gap / (b_t - a_t) if b_t - a_t > 1e-9 else None
    dp = draw_penalty0 + gap / (b_g - a_g) if b_g - a_g > 1e-9 else None
    return dict(gap=gap, time_cost=tc, draw_penalty=dp)


def paired_win_diff(games: list[dict], base: list[dict]) -> dict | None:
    """Win-rate and margin difference vs the baseline on the games both arms played."""
    key = lambda g: (tuple(g["opp_start"]), g["seed"])  # noqa: E731
    b = {key(g): g for g in base}
    pairs = [(g, b[key(g)]) for g in games if key(g) in b]
    if len(pairs) < 2:
        return None

    def stat(score):
        diffs = np.array([score(x) - score(y) for x, y in pairs], dtype=float)
        return float(100 * diffs.mean()), float(100 * diffs.std(ddof=1) / math.sqrt(len(diffs)))

    win = stat(lambda g: g["outcome"] == "WIN")
    margin = stat(lambda g: (g["outcome"] == "WIN") - (g["outcome"] == "LOSS"))
    return dict(pairs=len(pairs), win_diff=win[0], win_se=win[1], margin_diff=margin[0], margin_se=margin[1])


def _key(g: dict) -> tuple:
    return tuple(g["opp_start"]), g["seed"]


def summarize(games: list[dict], arms: list[str], cfg: MegaMekConfig, subset: bool = True) -> dict:
    gammas = list(dict.fromkeys([float(cfg.gamma), 0.99, 1.0]))
    d0 = float(cfg.draw_penalty) * float(getattr(cfg, "win_loss_scale", 1.0))
    by_arm = {a: [g for g in games if g["arm"] == a] for a in arms}
    out = {"arms": {}, "baseline": arms[0], "gammas": gammas, "draw_penalty": d0,
           "time_cost": float(cfg.time_cost)}
    base = by_arm[arms[0]]
    for a in arms:
        s = summarize_arm(by_arm[a], gammas)
        by_start: dict[str, list[int]] = {}
        for g in by_arm[a]:
            cell = by_start.setdefault("{},{}".format(*g["opp_start"]), [0, 0, 0])
            cell[("WIN", "LOSS", "DRAW").index(g["outcome"])] += 1
        s["by_opp_start"] = by_start
        if a != arms[0]:
            s["vs_baseline"] = paired_win_diff(by_arm[a], base)
            s["break_even"] = {str(gm): break_even(s["terms"][str(gm)],
                                                   out["arms"][arms[0]]["terms"][str(gm)], d0)
                               for gm in gammas}
        out["arms"][a] = s
    if subset:
        stalled = {_key(g) for g in base if g["standoff_decisions"]}
        sub = [g for g in games if _key(g) in stalled]
        out["standoff_subset"] = summarize(sub, arms, cfg, subset=False) if stalled else None
        if stalled:
            hexes: dict[str, int] = {}
            for g in base:
                if g["standoff_decisions"] and g.get("standoff_hexes"):
                    k = "{},{} / {},{}".format(*g["standoff_hexes"][0], *g["standoff_hexes"][1])
                    hexes[k] = hexes.get(k, 0) + 1
            out["standoff_subset"]["baseline_standoff_hexes"] = dict(
                sorted(hexes.items(), key=lambda kv: -kv[1]))
    return out


def format_summary(s: dict) -> str:
    text = _format_one(s)
    sub = s.get("standoff_subset")
    if sub:
        n = sub["arms"][sub["baseline"]]["games"]
        top = ", ".join(f"{k} {v}" for k, v in list(sub.get("baseline_standoff_hexes", {}).items())[:5])
        text += (f"\n\n=== standoff subset: the {n} games in which {sub['baseline']} reached a standoff "
                 f"(RL hex / enemy hex at its first: {top}) ===\n" + _format_one(sub))
    return text


def _format_one(s: dict) -> str:
    def f(v, spec="{:.2f}"):
        return "-" if v is None else spec.format(v)

    lines = [f"{'arm':10s} {'games':>5s} {'W / L / D':>15s} {'win%':>6s} {'draw%':>6s} {'W-L%':>6s} "
             f"{'dec.win%':>8s} {'rounds':>6s} {'1st dmg':>7s} {'scripted':>8s}"]
    for a, r in s["arms"].items():
        lines.append(f"{a:10s} {r['games']:5d} {r['wins']:5d}/{r['losses']:4d}/{r['draws']:4d} "
                     f"{r['win_pct']:6.1f} {r['draw_pct']:6.1f} {r['margin_pct']:+6.1f} "
                     f"{f(r['decided_win_pct'], '{:.1f}'):>8s} {f(r['rounds'], '{:.1f}'):>6s} "
                     f"{f(r['first_dmg'], '{:.1f}'):>7s} {r['scripted_games']:8d}")
    lines.append("")
    lines.append("standoffs (no line of sight, enemy parked): games reaching one, share of standoff "
                 "decisions that step nearer the enemy by street distance, street distance at the first "
                 "standoff -> nearest ever reached in those games, their W / L / D")
    for a, r in s["arms"].items():
        so = r["standoff"]
        lines.append(f"  {a:10s} {so['games']:5d} games  closing {f(so['closing_rate'], '{:.0%}'):>4s}  "
                     f"street {f(so['street_at_standoff'], '{:.1f}'):>5s} -> {f(so['street_min'], '{:.1f}'):>5s}  {so['wins']}/{so['losses']}/{so['draws']}")
    lines.append("")
    lines.append(f"vs {s['baseline']} (paired on start + seed):")
    for a, r in s["arms"].items():
        v = r.get("vs_baseline")
        if v:
            lines.append(f"  {a:10s} win {v['win_diff']:+6.1f} ± {v['win_se']:.1f}   "
                         f"W-L {v['margin_diff']:+6.1f} ± {v['margin_se']:.1f}   ({v['pairs']} pairs)")
    for gm in s["gammas"]:
        lines.append("")
        lines.append(f"return under the training reward, gamma {gm:g} (draw_penalty {s['draw_penalty']:g}, "
                     f"time_cost {s['time_cost']:g}):")
        lines.append(f"  {'arm':10s} {'mean':>7s} {'win':>7s} {'loss':>7s} {'draw':>7s} "
                     f"{'gap':>7s} {'time_cost*':>10s} {'draw_pen*':>9s}")
        for a, r in s["arms"].items():
            ret = r["returns"][str(gm)]
            be = (r.get("break_even") or {}).get(str(gm), {})
            lines.append(f"  {a:10s} {ret['mean']:+7.3f} {f(ret['WIN'], '{:+.2f}'):>7s} "
                         f"{f(ret['LOSS'], '{:+.2f}'):>7s} {f(ret['DRAW'], '{:+.2f}'):>7s} "
                         f"{f(be.get('gap'), '{:+.3f}'):>7s} {f(be.get('time_cost'), '{:.4f}'):>10s} "
                         f"{f(be.get('draw_penalty'), '{:.2f}'):>9s}")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--config", default=None, help="config YAML (default: the checkpoint's)")
    ap.add_argument("--arms", nargs="+", default=DEFAULT_ARMS,
                    help="policy | walk[:R] | hybrid[:R] | latch[:R]; the first is the baseline")
    ap.add_argument("--opp-starts", nargs="+", default=["culdesac"],
                    help=f"opponent start hexes: presets {sorted(START_PRESETS)}, x,y pairs, or 'all' "
                         "for the config's random deployment")
    ap.add_argument("--games-per-start", type=int, default=100,
                    help="games per opponent start hex (with 'all': total games)")
    ap.add_argument("--seed-base", type=int, default=1000)
    ap.add_argument("--stall-rounds", type=int, default=3,
                    help="hybrid / latch: decisions the enemy must have stayed in its hex, without LOS")
    ap.add_argument("--through-buildings", action="store_true",
                    help="let the walker route through buildings the unit can enter")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--skip-unstalled", action="store_true",
                    help="copy the baseline game for hybrid / latch arms whose baseline game never "
                         "reached a standoff (identical by construction) instead of replaying it")
    ap.add_argument("--out", default=None, help="write the summary + per-game records as JSON")
    args = ap.parse_args(argv)
    starts = parse_starts(args.opp_starts)
    cfg, games = run(args.checkpoint, args.arms, starts, args.games_per_start, args.seed_base,
                     args.config, args.stall_rounds, not args.through_buildings, args.workers,
                     args.skip_unstalled)
    s = summarize(games, args.arms, cfg)
    where = "random deployment" if starts is None else f"{len(starts)} opponent start hexes"
    print(f"{cfg.rl_unit} vs {cfg.opponent_unit[0]} on {cfg.board}: {where}, "
          f"{len(games) // len(args.arms)} games per arm")
    print(format_summary(s))
    if args.out:
        Path(args.out).write_text(json.dumps(
            {"checkpoint": args.checkpoint, "config": args.config, "opp_starts": starts,
             "stall_rounds": args.stall_rounds, "seed_base": args.seed_base,
             "skip_unstalled": args.skip_unstalled,
             "summary": s, "games": games}, indent=1))
    return 0


if __name__ == "__main__":
    # A workstation job: waits for room in the memory budget, runs capped (megamek_gym/workstation.py).
    from megamek_gym import workstation
    workstation.ensure_job("tool", default_workers=1)
    sys.exit(main())
