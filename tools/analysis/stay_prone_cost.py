"""What does the missing "stay prone" choice cost?  T-146 measurement
(docs/experiments/2026-12-18-stay-prone-cost.md).

The action is (destination hex, facing). A prone unit's legal list holds the stay (empty path, mp 0,
its own hex and facing; ``movement._enumerate_prone_moves``) and the get-ups; the (hex, facing)
lookup (``sim.env.build_hex_move_lookup``) lets a walk-speed get-up ending on the stay's own
(hex, facing) replace the stay's entry, so the stay is then unselectable (*denied*).

``run``: plays a checkpoint greedily on the sim (seeds 1..N, the checkpoint's own config) and, at
every RL decision with the unit prone, records whether the stay is in the list and selectable, what
the policy chose (stay / get up in place / move away) and, after the step, whether it is still prone
and how many get-up attempts it made. At each *denied* decision (``--rollouts`` > 0) it clones the
game and scores three candidates by rollouts (the policy greedy after the first move, Princess
opposing, dice from per-rollout seeds shared by the candidates: paired): the policy's move
(``agent``), the stay (``stay``) and the move holding the stay's key (``collide``, the get-up in
place at the stay's facing, when it is not the policy's move). Batch 1 decides whether the stay
beats the policy's move; where it does, a fresh batch 2 re-scores both, so the *rule gain*
(batch-2 difference where batch 1 preferred the stay, 0 elsewhere) is not biased upward by the
selection (as ``megamek_gym.oracle``'s rescore). ``Δ1`` alone estimates "always stay".

The rollout policy never trained with the option: the values are an indication (a lower bound of
what a policy trained with the stay could make of it), not a verdict against the action.

``report``: per cell, frequency (games / decisions with the unit prone, share denied, the policy's
choices where the stay is selectable) and value (mean Δ1, rule gain per denied decision and per
game in win-rate points, with a 95 % bootstrap interval over games).

Usage::

    stay_prone_cost.py run --checkpoint runs/<run>/checkpoints/latest.pt --games 200 \
        --rollouts 32 --workers 6 --out cell.jsonl
    stay_prone_cost.py report cell1.jsonl cell2.jsonl ... [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from megamek_gym.oracle import Candidate, OracleConfig, OracleWorker, Score, derive_seed  # noqa: E402

OUTCOMES = {1: "WIN", -1: "LOSS", 0: "DRAW"}


# ---------------------------------------------------------------------------
# Pure helpers (unit-tested)
# ---------------------------------------------------------------------------

def stay_index(legal_moves: list[dict], x: int, y: int) -> int | None:
    """Index of a prone unit's stay in its legal list: the move that spends no MP and ends in the
    unit's own hex (``movement._enumerate_prone_moves``: the empty path, Java's empty MovePath,
    RLBotClient.java:1677-1678). None when the list has none."""
    for i, m in enumerate(legal_moves):
        if (m.get("mp_used", 0) == 0 and m.get("hexes_moved", 0) == 0 and not m.get("is_jump")
                and (m.get("dest_x"), m.get("dest_y")) == (x, y)):
            return i
    return None


def stay_status(legal_moves: list[dict], lookup: dict, x: int, y: int) -> dict:
    """Whether the stay is selectable under *lookup*, and which move holds its key instead."""
    si = stay_index(legal_moves, x, y)
    if si is None:
        return {"stay_idx": None, "selectable": False, "collide_idx": None}
    selectable = si in set(lookup.values())
    collide = None
    if not selectable:
        f = legal_moves[si].get("facing", 0)
        keys = [k for k in lookup if k[0] == x and k[1] == y and k[2] == f]
        collide = lookup[keys[0]] if keys else None
    return {"stay_idx": si, "selectable": selectable, "collide_idx": collide}


def choice_kind(move: dict, x: int, y: int) -> str:
    """The policy's move at a prone decision: ``stay`` (no MP), ``getup_in_place`` (its own hex,
    MP spent) or ``move`` (another hex)."""
    if (move.get("dest_x"), move.get("dest_y")) != (x, y):
        return "move"
    return "stay" if move.get("mp_used", 0) == 0 else "getup_in_place"


def rule_gain(d1: float, d2: float | None) -> float:
    """Gain of the rule "stay where batch 1 says the stay is better": batch 2's difference where
    batch 1 preferred the stay (strictly), else 0."""
    if d1 > 0:
        if d2 is None:
            raise ValueError("batch 2 missing for a decision batch 1 preferred the stay")
        return d2
    return 0.0


def bootstrap_mean_per_game(per_game: list[float], boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95 % percentile interval of the mean of *per_game* (games resampled)."""
    if not per_game:
        return (0.0, 0.0)
    rng = np.random.default_rng(seed)
    arr = np.asarray(per_game, dtype=float)
    means = arr[rng.integers(0, len(arr), size=(boot, len(arr)))].mean(axis=1)
    return (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


def _score_dict(s: Score) -> dict:
    return {"w": s.wins, "d": s.draws, "l": s.losses, "c": s.capped, "n": s.n}


def _wv(d: dict) -> float:
    return d["w"] / d["n"] if d["n"] else 0.0


def _wl(d: dict) -> float:
    return (d["w"] - d["l"]) / d["n"] if d["n"] else 0.0


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------

_W: dict = {}


def _init(checkpoint: str, rollouts: int, seed: int) -> None:
    import torch
    torch.set_num_threads(1)
    from search_oracle import resolve_config  # repo root, on sys.path
    mm_cfg, _ = resolve_config(checkpoint)
    cfg = OracleConfig(rollouts=max(1, rollouts), max_rollout_rounds=60, seed=seed)
    _W["worker"] = OracleWorker.create(mm_cfg, checkpoint, cfg)
    _W["rollouts"] = rollouts
    _W["seed"] = seed
    _W["attempts"] = 0
    from megamek_gym.sim.game_movement import MovementPhaseMixin
    orig = MovementPhaseMixin._stand_up

    def counted(self, unit, move, enemy_xy, retry=True):
        before = unit.standup_attempts
        out = orig(self, unit, move, enemy_xy, retry=retry)
        if unit is self.rl_unit:
            _W["attempts"] += unit.standup_attempts - before
        return out

    MovementPhaseMixin._stand_up = counted   # record only: counts the RL unit's get-up rolls


def _cand(idx: int, target) -> Candidate:
    return Candidate(hex=-1, x=-1, y=-1, facing=-1, mode=None, target=target, move_idx=idx, source="")


def _score(worker: OracleWorker, game, idxs: list[int], target, seeds: list[int]) -> list[dict]:
    cands = [_cand(i, target) for i in idxs]
    return [_score_dict(s) for s in worker.run_rollouts(game, cands, [seeds] * len(cands))]


def play_one(game_seed: int) -> dict:
    from megamek_gym.sim.env import EncodedState
    w: OracleWorker = _W["worker"]
    env = w.env
    obs, info = env.reset(seed=game_seed)
    decisions = []
    n_dec = 0
    done = False
    while not done:
        game = env._game
        rl = game.rl_unit
        enc = EncodedState(obs=obs, masks=info["action_mask"], lookup=env._hex_move_lookup)
        action = w.greedy_actions([enc])[0]
        move_idx, target = env.move_index_for(enc.lookup, action)
        rec = None
        if rl.prone:
            moves = game._cached_rl_moves
            st = stay_status(moves, enc.lookup, rl.x, rl.y)
            mv = moves[move_idx]
            rec = {"decision": n_dec, "round": game.round, "x": rl.x, "y": rl.y,
                   "walk_mp": rl.walk_mp, "run_mp": rl.run_mp, "n_moves": len(moves),
                   "stay_in_list": st["stay_idx"] is not None, "selectable": st["selectable"],
                   "choice": choice_kind(mv, rl.x, rl.y), "chose_collide": move_idx == st["collide_idx"],
                   "collide_mp": moves[st["collide_idx"]]["mp_used"] if st["collide_idx"] is not None else None,
                   "agent_p": round(float(mv.get("success_probability", 1.0)), 4)}
            if st["stay_idx"] is not None and not st["selectable"] and _W["rollouts"] > 0:
                rng_state = game.rng.getstate()
                m = _W["rollouts"]
                idxs = [move_idx, st["stay_idx"]]
                if st["collide_idx"] is not None and st["collide_idx"] != move_idx:
                    idxs.append(st["collide_idx"])
                s1 = [derive_seed(_W["seed"], game_seed, n_dec, r, 1) for r in range(m)]
                b1 = _score(w, game, idxs, target, s1)
                rec["b1"] = {"agent": b1[0], "stay": b1[1], "collide": b1[2] if len(b1) > 2 else None}
                d1 = _wv(b1[1]) - _wv(b1[0])
                rec["d1"] = round(d1, 5)
                rec["d1_wl"] = round(_wl(b1[1]) - _wl(b1[0]), 5)
                if d1 > 0:
                    s2 = [derive_seed(_W["seed"], game_seed, n_dec, r, 2) for r in range(m)]
                    b2 = _score(w, game, idxs[:2], target, s2)
                    rec["b2"] = {"agent": b2[0], "stay": b2[1]}
                    rec["d2"] = round(_wv(b2[1]) - _wv(b2[0]), 5)
                    rec["d2_wl"] = round(_wl(b2[1]) - _wl(b2[0]), 5)
                rec["gain"] = round(rule_gain(d1, rec.get("d2")), 5)
                rec["gain_wl"] = round(rec["d2_wl"] if d1 > 0 else 0.0, 5)
                if game.rng.getstate() != rng_state:
                    raise RuntimeError("rollouts touched the live game's RNG")
        _W["attempts"] = 0
        obs, _, term, trunc, info = env.step(action)
        done = term or trunc
        if rec is not None:
            rec["prone_after"] = bool(rl.prone)
            rec["attempts"] = _W["attempts"]
            decisions.append(rec)
        n_dec += 1
    return {"seed": game_seed, "outcome": OUTCOMES.get(info.get("game_outcome", 0), "DRAW"),
            "rounds": int(info.get("game_rounds", env._game.round)), "n_decisions": n_dec,
            "prone": decisions}


def cmd_run(a) -> int:
    from search_oracle import resolve_config
    mm_cfg, _ = resolve_config(a.checkpoint)
    header = {"header": True, "checkpoint": a.checkpoint, "cell": a.label or Path(a.checkpoint).parents[1].name,
              "rl_unit": mm_cfg.rl_unit, "opponent": mm_cfg.opponent_unit, "board": mm_cfg.board,
              "games": a.games, "first_seed": a.first_seed, "rollouts": a.rollouts, "seed": a.seed}
    seeds = list(range(a.first_seed, a.first_seed + a.games))
    with open(a.out, "w") as f, ProcessPoolExecutor(a.workers, initializer=_init,
                                                    initargs=(a.checkpoint, a.rollouts, a.seed)) as pool:
        f.write(json.dumps(header) + "\n")
        for g in pool.map(play_one, seeds, chunksize=1):
            f.write(json.dumps(g) + "\n")
            f.flush()
    return 0


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------

def load(path: str) -> tuple[dict, list[dict]]:
    header, games = None, []
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            if r.get("header"):
                header = r
            else:
                games.append(r)
    return header, games


def summarize_cell(header: dict, games: list[dict]) -> dict:
    decs = [d for g in games for d in g["prone"]]
    n_dec = sum(g["n_decisions"] for g in games)
    in_list = [d for d in decs if d["stay_in_list"]]
    denied = [d for d in in_list if not d["selectable"]]
    sel = [d for d in in_list if d["selectable"]]
    scored = [d for d in denied if "d1" in d]
    per_game = []
    for g in games:
        per_game.append(sum(d.get("gain", 0.0) for d in g["prone"] if not d["selectable"]))
    lo, hi = bootstrap_mean_per_game(per_game)
    getup = [d for d in decs if d["choice"] != "stay"]
    out = {
        "cell": header["cell"], "games": len(games), "decisions": n_dec,
        "win_rate": sum(g["outcome"] == "WIN" for g in games) / max(1, len(games)),
        "games_prone": sum(bool(g["prone"]) for g in games),
        "prone_decisions": len(decs), "stay_in_list": len(in_list), "denied": len(denied),
        "games_denied": sum(any(d["stay_in_list"] and not d["selectable"] for d in g["prone"]) for g in games),
        "selectable": len(sel), "stay_only": sum(d["n_moves"] == 1 for d in sel),
        "chose_stay_when_optional": sum(d["choice"] == "stay" for d in sel if d["n_moves"] > 1),
        "denied_choice": {k: sum(d["choice"] == k for d in denied) for k in ("getup_in_place", "move")},
        "chose_collide": sum(d["chose_collide"] for d in denied),
        "standup_attempts": sum(d["attempts"] for d in getup),
        "standup_moves": len(getup),
        "still_prone_after_getup": sum(d["prone_after"] for d in getup),
        "scored": len(scored),
    }
    if scored:
        out.update({
            "mean_d1": float(np.mean([d["d1"] for d in scored])),
            "mean_d1_wl": float(np.mean([d["d1_wl"] for d in scored])),
            "share_d1_pos": sum(d["d1"] > 0 for d in scored) / len(scored),
            "mean_gain": float(np.mean([d["gain"] for d in scored])),
            "mean_gain_wl": float(np.mean([d["gain_wl"] for d in scored])),
            "gain_per_game_pp": 100 * float(np.mean(per_game)),
            "gain_per_game_ci_pp": (100 * lo, 100 * hi),
            "stay_vs_collide": float(np.mean([_wv(d["b1"]["stay"]) - _wv(d["b1"]["collide"])
                                              for d in scored if d["b1"].get("collide")]))
            if any(d["b1"].get("collide") for d in scored) else None,
            "by_choice": {k: {"n": len(ds), "stay_pref": sum(d["d1"] > 0 for d in ds),
                              "gain_sum": float(sum(d["gain"] for d in ds))}
                          for k in ("getup_in_place", "move")
                          for ds in [[d for d in scored if d["choice"] == k]]},
        })
    return out


def format_cell(s: dict) -> str:
    pd = s["prone_decisions"]
    lines = [f"{s['cell']}: {s['games']} games, win {100 * s['win_rate']:.1f} %, {s['decisions']} decisions",
             f"  prone: {s['games_prone']} games, {pd} decisions ({100 * pd / max(1, s['decisions']):.1f} %); "
             f"with a choice {s['stay_in_list'] - s['stay_only']}, stay denied {s['denied']} "
             f"({100 * s['denied'] / max(1, s['stay_in_list'] - s['stay_only']):.0f} %) "
             f"in {s['games_denied']} games; selectable {s['selectable']} (the only move {s['stay_only']}; "
             f"policy stays on {s['chose_stay_when_optional']} of the other {s['selectable'] - s['stay_only']})",
             f"  denied: policy gets up in place {s['denied_choice']['getup_in_place']}, moves away "
             f"{s['denied_choice']['move']}, picks the stay's key {s['chose_collide']}; get-up moves {s['standup_moves']}, "
             f"attempts {s['standup_attempts']}, still prone after {s['still_prone_after_getup']}"]
    if s.get("scored"):
        ci = s["gain_per_game_ci_pp"]
        lines.append(f"  value ({s['scored']} scored): mean Δ1 win {100 * s['mean_d1']:+.1f} pp (W-L {100 * s['mean_d1_wl']:+.1f}), "
                     f"stay better in batch 1 {100 * s['share_d1_pos']:.0f} %, rule gain {100 * s['mean_gain']:+.1f} pp / decision "
                     f"(W-L {100 * s['mean_gain_wl']:+.1f}), {s['gain_per_game_pp']:+.2f} pp / game [{ci[0]:+.2f}, {ci[1]:+.2f}]"
                     + (f"; stay - collide {100 * s['stay_vs_collide']:+.1f} pp" if s.get("stay_vs_collide") is not None else ""))
        bc = s["by_choice"]
        lines.append("  by the policy's choice: " + ", ".join(
            f"{k} {v['n']} (stay preferred {v['stay_pref']}, gain sum {100 * v['gain_sum']:+.1f} pp)" for k, v in bc.items()))
    return "\n".join(lines)


def cmd_report(a) -> int:
    cells = [summarize_cell(*load(p)) for p in a.files]
    for s in cells:
        print(format_cell(s))
    pooled_games = []
    for p in a.files:
        _, games = load(p)
        pooled_games += [sum(d.get("gain", 0.0) for d in g["prone"] if not d["selectable"]) for g in games]
    if pooled_games:
        lo, hi = bootstrap_mean_per_game(pooled_games)
        print(f"pooled: {len(pooled_games)} games, rule gain {100 * np.mean(pooled_games):+.2f} pp / game "
              f"[{100 * lo:+.2f}, {100 * hi:+.2f}]")
    if a.json:
        Path(a.json).write_text(json.dumps({"cells": cells}, indent=1, default=list))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="play a checkpoint, record prone decisions, score the stay by rollouts")
    r.add_argument("--checkpoint", required=True)
    r.add_argument("--games", type=int, default=200)
    r.add_argument("--first-seed", type=int, default=1)
    r.add_argument("--rollouts", type=int, default=32, help="rollouts per candidate and batch (0: frequency only)")
    r.add_argument("--seed", type=int, default=146, help="master seed of the rollout dice")
    r.add_argument("--workers", type=int, default=4)
    r.add_argument("--label", default=None)
    r.add_argument("--out", required=True)
    q = sub.add_parser("report", help="summarize run outputs")
    q.add_argument("files", nargs="+")
    q.add_argument("--json", default=None)
    a = p.parse_args(argv)
    random.seed(0)
    return cmd_run(a) if a.cmd == "run" else cmd_report(a)


if __name__ == "__main__":
    sys.exit(main())
