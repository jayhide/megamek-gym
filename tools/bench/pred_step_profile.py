"""Where an env step's time goes under the predicted-reply layout (``predicted_reply_channels``).

Plays seeded greedy (or ``--policy random``) games of a checkpoint in its own config (the policy's own states) with
record-only timing wrappers on the pieces of ``MegaMekSimEnv.step`` / ``reset`` and prints, per
decision, the exclusive milliseconds of each:

* ``sim``: ``Game.step`` (the round: the RL move, Princess's move choice and move, fire, physical
  phase, end phase, the next round's opening, the RL legal-move list);
* ``enemy_moves``: ``pred_reply.enemy_legal_moves`` (the enemy's legal moves, shared by the reach and
  predicted-reply blocks; the pathfinder);
* ``reach``: ``reach.compute_reach`` without the enemy moves;
* ``flatten``: ``observation.flatten_observation_spatial`` without the reach / oracle features;
* ``oracle``: ``reply.predict_replies`` (``princess_reply_channels``; exclusive of its reply planes);
* ``pred_other``: ``pred_reply.compute_pred_replies`` exclusive of the parts below (ghosts,
  representative / cheapest moves);
* ``predictor``: ``ReplyPredictor._logits`` (the frozen predictor's encoder + batched head);
* ``plan``: ``firing.select_weapons_under_heat`` called from ``reply.expected_damage`` (Princess's
  fire-control plan per candidate, both directions; the plan search since ``054ebdd``);
* ``to_hit``: the per-weapon ``compute_to_hit`` of ``reply.expected_damage`` after the plan;
* ``planes_other``: ``reply.reply_from_ghosts`` / ``expected_damage`` exclusive of plan and to-hit
  (distance, line of sight, hit probability, damage);
* ``env_other``: the rest of ``step`` (reward, info, masks, the block writer);
* ``reset``: the rest of ``reset`` (a new game; the process's first reset, which builds the board's
  tables, is played untimed before the games), spread over the decisions;
* ``policy`` (outside the env step; in training the policy runs batched in the trainer process):
  ``select_action_greedy`` on one observation.

Counts per decision: candidates (destination hexes of the planes), plan calls, and the number of
distinct plan inputs within the decision (``plan_keys``: attacker / target hex, facing, movement
state, heat — an upper bound on what a per-decision cache of the plan could save).

Nothing is changed: the wrappers only read the clock and call through; the games are the
unwrapped games (``--check`` replays them without wrappers and compares outcomes / rounds).

Usage:
    poetry run python tools/bench/pred_step_profile.py --checkpoint runs/<run>/checkpoints/latest.pt \\
        --num-games 30 --seed-base 1 [--out profile.json] [--check]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from megamek_gym.agent import (OUTCOME_MAP, load_config_from_checkpoint, load_spatial_agent,  # noqa: E402
                               select_action_greedy)
from megamek_gym.config import MegaMekConfig  # noqa: E402
from megamek_gym.sim import env as env_mod  # noqa: E402
from megamek_gym.sim import pred_reply, reach, reply  # noqa: E402
from megamek_gym.sim.env import MegaMekSimEnv  # noqa: E402
from megamek_gym.sim.game import Game  # noqa: E402

COMPONENTS = ("sim", "enemy_moves", "reach", "flatten", "oracle", "pred_other", "predictor", "plan",
              "to_hit", "planes_other", "env_other", "reset")


class Clock:
    """Exclusive time per label with a call stack: a wrapped call's time is charged to its label
    minus the time of wrapped calls inside it."""

    def __init__(self):
        self.excl = defaultdict(float)
        self.calls = defaultdict(int)
        self.stack: list[list] = []   # [label, child_time]
        self.plan_keys: set = set()

    def wrap(self, label: str, fn):
        def wrapped(*a, **k):
            self.stack.append([label, 0.0])
            t0 = time.perf_counter()
            try:
                return fn(*a, **k)
            finally:
                dt = time.perf_counter() - t0
                _, child = self.stack.pop()
                self.excl[label] += dt - child
                self.calls[label] += 1
                if self.stack:
                    self.stack[-1][1] += dt
        wrapped.__wrapped__ = fn
        return wrapped


def _plan_key(attacker, target) -> tuple:
    return tuple((u.x, u.y, u.facing, getattr(u, "movement_type", None), getattr(u, "mp_used", None),
                  getattr(u, "moved_hexes", None), getattr(u, "heat", None)) for u in (attacker, target))


class Patches:
    """Install / remove the timing wrappers (module attributes at their call sites)."""

    def __init__(self, clock: Clock):
        self.clock = clock
        self.saved: list[tuple[object, str, object]] = []

    def _patch(self, obj, name: str, label: str, fn=None):
        orig = getattr(obj, name)
        # restore an inherited attribute by deleting the override (setattr would pin it on the class)
        self.saved.append((obj, name, vars(obj).get(name), name in vars(obj)))
        setattr(obj, name, self.clock.wrap(label, fn or orig))

    def __enter__(self):
        c = self.clock
        self._patch(MegaMekSimEnv, "step", "env_other")
        self._patch(MegaMekSimEnv, "reset", "reset")
        self._patch(Game, "step", "sim")
        self._patch(pred_reply, "enemy_legal_moves", "enemy_moves")
        self._patch(reach, "compute_reach", "reach")
        self._patch(env_mod, "flatten_observation_spatial", "flatten")
        self._patch(reply, "predict_replies", "oracle")
        self._patch(pred_reply, "compute_pred_replies", "pred_other")
        self._patch(pred_reply.ReplyPredictor, "_logits", "predictor")
        self._patch(pred_reply, "reply_from_ghosts", "planes_other")
        self._patch(reply, "reply_from_ghosts", "planes_other")
        self._patch(reply, "expected_damage", "planes_other")
        orig_plan = reply.select_weapons_under_heat

        def plan(attacker, target, *a, **k):
            c.plan_keys.add(_plan_key(attacker, target))
            return orig_plan(attacker, target, *a, **k)
        self._patch(reply, "select_weapons_under_heat", "plan", plan)
        self._patch(reply, "compute_to_hit", "to_hit")
        return self

    def __exit__(self, *exc):
        for obj, name, orig, own in reversed(self.saved):
            if own:
                setattr(obj, name, orig)
            else:
                delattr(obj, name)
        self.saved.clear()


def _make(checkpoint: str, config_path: str | None):
    cfg = MegaMekConfig.load(config_path) if config_path else MegaMekConfig.from_saved(
        load_config_from_checkpoint(checkpoint))
    cfg.env_index = 0
    env = MegaMekSimEnv(config=cfg)
    agent, _, _ = load_spatial_agent(checkpoint, board_h=cfg.resolved_board_height,
                                     board_w=cfg.resolved_board_width, device=torch.device("cpu"))
    return cfg, env, agent


def play(checkpoint: str, seeds: list[int], config_path: str | None = None, timed: bool = True,
         policy: str = "greedy") -> dict:
    """Games on ``seeds`` (``policy``: ``greedy`` = the checkpoint's argmax actions, ``random`` = a
    uniformly random legal destination hex, seeded per game: the states of early training); with
    ``timed`` the per-decision profile."""
    import numpy as np
    cfg, env, agent = _make(checkpoint, config_path)
    dev = torch.device("cpu")
    clock = Clock()
    per_decision = []          # (candidates, plan calls, plan keys) per decision with a pred block
    games = []
    policy_s = 0.0
    decisions = 0
    # The first reset of a process builds the board's tables (seconds); a training env worker pays
    # it once per run, so it is played untimed before the games.
    env.reset(seed=seeds[0])
    patches = Patches(clock) if timed else None
    if patches:
        patches.__enter__()
    try:
        for seed in seeds:
            obs, info = env.reset(seed=seed)
            rng = np.random.default_rng(seed)
            decisions += 1
            done = False
            while not done:
                t0 = time.perf_counter()
                if policy == "random":
                    dest = rng.choice(np.flatnonzero(info["action_mask"]["dest_mask"]))
                    action = np.array([dest, 0])   # the env takes any available facing
                else:
                    action = select_action_greedy(agent, obs, info["action_mask"], dev)
                policy_s += time.perf_counter() - t0
                n_plan, clock.plan_keys = clock.calls["plan"], set()
                obs, _, term, trunc, info = env.step(action)
                done = term or trunc
                if not done:
                    decisions += 1
                if timed:
                    per_decision.append((clock.calls["plan"] - n_plan, len(clock.plan_keys)))
            games.append({"seed": seed, "outcome": OUTCOME_MAP.get(info.get("game_outcome", 0), "DRAW"),
                          "rounds": len(env._game.round_log)})
    finally:
        if patches:
            patches.__exit__()
        env.close()
    out = {"checkpoint": checkpoint, "rl_unit": cfg.rl_unit, "board": cfg.board,
           "layout": {"enemy_reach": bool(cfg.enemy_reach_channels),
                      "predicted_reply": bool(cfg.predicted_reply_channels),
                      "princess_reply": bool(cfg.princess_reply_channels),
                      "known_reply": bool(getattr(cfg, "known_reply_channels", False))},
           "policy": policy, "seeds": [seeds[0], seeds[-1]], "games": games, "decisions": decisions,
           "compiled_pathfinder": _compiled()}
    if timed:
        ms = {k: 1000.0 * clock.excl.get(k, 0.0) / decisions for k in COMPONENTS}
        out["ms_per_decision"] = ms
        out["env_ms_per_decision"] = sum(ms.values())
        out["policy_ms_per_decision"] = 1000.0 * policy_s / decisions
        out["calls_per_decision"] = {k: clock.calls.get(k, 0) / decisions
                                     for k in ("predictor", "plan", "to_hit", "oracle")}
        out["plan_calls_total"] = sum(p[0] for p in per_decision)
        out["plan_keys_total"] = sum(p[1] for p in per_decision)
    return out


def _compiled() -> bool:
    from megamek_gym.sim import movement
    return movement._pathfind is not None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--config")
    ap.add_argument("--num-games", type=int, default=30)
    ap.add_argument("--seed-base", type=int, default=1)
    ap.add_argument("--policy", choices=("greedy", "random"), default="greedy")
    ap.add_argument("--out")
    ap.add_argument("--check", action="store_true",
                    help="replay the games without wrappers and require the same outcomes / rounds")
    a = ap.parse_args(argv)
    torch.set_num_threads(1)
    seeds = list(range(a.seed_base, a.seed_base + a.num_games))
    res = play(a.checkpoint, seeds, a.config, policy=a.policy)
    if a.check:
        plain = play(a.checkpoint, seeds, a.config, timed=False, policy=a.policy)
        res["check_identical"] = plain["games"] == res["games"]
        if not res["check_identical"]:
            print("CHECK FAILED: timed games differ from plain games", file=sys.stderr)
    ms = res["ms_per_decision"]
    print(f"{res['rl_unit']} | {res['board']} | layout {res['layout']} | {res['decisions']} decisions, "
          f"pathfinder {'compiled' if res['compiled_pathfinder'] else 'PYTHON'}")
    for k in COMPONENTS:
        print(f"  {k:13s} {ms[k]:8.2f} ms")
    print(f"  {'env total':13s} {res['env_ms_per_decision']:8.2f} ms   policy {res['policy_ms_per_decision']:.2f} ms")
    print(f"  calls/decision {res['calls_per_decision']}; plan calls {res['plan_calls_total']}, "
          f"distinct inputs within decisions {res['plan_keys_total']}")
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))
    return 0 if res.get("check_identical", True) else 1


if __name__ == "__main__":
    sys.exit(main())
