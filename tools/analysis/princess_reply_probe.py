#!/usr/bin/env python
"""Princess-reply precheck: does the opponent's reply to a candidate hex carry
information the current per-destination channels do not?

For every decision of a recorded oracle run (replayed deterministically from
its seed, as the removed ``oracle_replay.py`` did), every scored candidate is applied on
a ``Game.clone`` and — when the RL unit moves first — Princess's reply move
is executed.  The post-movement state gives each candidate a set of
"reply features" (distance / LOS / expected exchange after the reply) next
to the "current features" the observation already encodes (distance / LOS
from the destination to the enemy's *current* hex).  The script then asks:

1. Within a decision, how much of the candidate-value variance do the current
   features explain, and how much more do the reply features add (OLS on
   within-decision deviations)?
2. Among the oracle's confirmed overrides (rescored best − agent ≥ t), how
   often are best and agent identical on the current features but different
   on the reply features?

Usage:
    poetry run python tools/analysis/princess_reply_probe.py runs/<run>/oracle/oracle_<ts>.json \\
        --workers 12 --out runs/<run>/oracle/reply_probe_<ts>.npz
"""

from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

import sys
# Run from a worktree, import this tree: the shared virtualenv's editable
# install points at the main checkout (tests/test_scripts_help.py).
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from megamek_gym.oracle import candidate_action, group_decisions, read_oracle_record
from megamek_gym.oracle import derive_seed
from megamek_gym.sim.env import EncodedState, MegaMekSimEnv
from megamek_gym.sim.reply import expected_damage

FIELDS = ("game", "decision", "cand", "is_agent", "is_best", "rl_moves_first",
          "value", "rescored", "pre_dist", "pre_los", "post_dist", "post_los",
          "opp_moved", "exp_rl", "exp_opp", "reply_ms", "pre_exp_rl", "pre_exp_opp")


def probe_candidate(live, rl_moves, cand: dict, seed: int) -> dict:
    """Apply one candidate on a clone, let Princess reply, return reply features."""
    clone = live.clone(seed)
    board, los = clone.board, clone.los_table
    opp0 = live.opp_unit
    # Current-feature equivalents (what channels 16/18 see): the destination
    # against the enemy's current hex.
    pre_dist = board.hex_distance(cand["x"], cand["y"], opp0.x, opp0.y)
    pre_los = los.has_los(cand["x"], cand["y"], opp0.x, opp0.y)
    clone._move_rl(rl_moves, cand["move_idx"])
    rl, opp = clone.rl_unit, clone.opp_unit
    # Control: the exchange computed at the destination against the enemy's
    # current hex (no reply) — "richer current features" rather than reply.
    if rl.destroyed or opp.destroyed:
        pre_exp_rl = pre_exp_opp = 0.0
    else:
        pre_exp_rl = expected_damage(rl, opp, board, los)
        pre_exp_opp = expected_damage(opp, rl, board, los)
    t0 = time.perf_counter()
    if clone.rl_moves_first and not clone._check_game_end():
        clone._move_all_opponents(rl_has_moved=True)
    ms = (time.perf_counter() - t0) * 1000.0
    post_dist = board.hex_distance(rl.x, rl.y, opp.x, opp.y)
    post_los = los.has_los(rl.x, rl.y, opp.x, opp.y)
    opp_moved = board.hex_distance(opp0.x, opp0.y, opp.x, opp.y)
    if rl.destroyed or opp.destroyed:
        exp_rl = exp_opp = 0.0
    else:
        exp_rl = expected_damage(rl, opp, board, los)
        exp_opp = expected_damage(opp, rl, board, los)
    return dict(pre_dist=pre_dist, pre_los=float(pre_los), post_dist=post_dist,
                post_los=float(post_los), opp_moved=opp_moved, exp_rl=exp_rl,
                exp_opp=exp_opp, reply_ms=ms, pre_exp_rl=pre_exp_rl, pre_exp_opp=pre_exp_opp)


def probe_game(env: MegaMekSimEnv, game: dict, decisions: list[dict]) -> list[tuple]:
    g = int(game["game"])
    decisions = sorted(decisions, key=lambda d: d["decision"])
    obs, info = env.reset(seed=int(game["seed"]))
    rows: list[tuple] = []
    for d in decisions:
        live = env._game
        enc = EncodedState(obs=obs, masks=info["action_mask"], lookup=env._hex_move_lookup)
        if d["round"] != live.round or d["rl_moves_first"] != live.rl_moves_first:
            raise RuntimeError(f"game {g} decision {d['decision']}: replay diverged from record")
        rl_moves = live._cached_rl_moves
        for ci, c in enumerate(d["candidates"]):
            f = probe_candidate(live, rl_moves, c, derive_seed(7, g, d["decision"], ci))
            rows.append((g, d["decision"], ci, ci == d["agent_cand"], ci == d["best_cand"],
                         bool(live.rl_moves_first), c["value"],
                         c["rescored"]["value"] if c.get("rescored") else np.nan,
                         f["pre_dist"], f["pre_los"], f["post_dist"], f["post_los"],
                         f["opp_moved"], f["exp_rl"], f["exp_opp"], f["reply_ms"],
                         f["pre_exp_rl"], f["pre_exp_opp"]))
        played = d["candidates"][d["played_cand"]]
        action = candidate_action(played)
        move_idx, _ = env.move_index_for(enc.lookup, action)
        if move_idx != played["move_idx"]:
            raise RuntimeError(f"game {g} decision {d['decision']}: move_idx {move_idx} != {played['move_idx']}")
        obs, _, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            break
    return rows


_ENV: MegaMekSimEnv | None = None


def _init(mm_cfg) -> None:
    global _ENV
    import torch
    torch.set_num_threads(1)
    _ENV = MegaMekSimEnv(config=mm_cfg)


def _task(game: dict, decisions: list[dict]) -> list[tuple]:
    assert _ENV is not None
    return probe_game(_ENV, game, decisions)


def collect(json_path, mm_cfg, workers: int) -> np.ndarray:
    record, decisions = read_oracle_record(json_path)
    by_game = group_decisions(decisions)
    games = {int(g["game"]): g for g in record["games"]}
    rows: list[tuple] = []
    t0 = time.time()
    if workers <= 1:
        env = MegaMekSimEnv(config=mm_cfg)
        for i, g in enumerate(sorted(games)):
            rows.extend(probe_game(env, games[g], by_game[g]))
            print(f"game {g} ({i + 1}/{len(games)}) rows={len(rows)} {time.time() - t0:.0f}s", flush=True)
    else:
        import multiprocessing
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx,
                                 initializer=_init, initargs=(mm_cfg,)) as pool:
            futs = [pool.submit(_task, games[g], by_game[g]) for g in sorted(games)]
            for i, fut in enumerate(as_completed(futs)):
                rows.extend(fut.result())
                if (i + 1) % 20 == 0 or i + 1 == len(futs):
                    print(f"{i + 1}/{len(futs)} games, rows={len(rows)}, {time.time() - t0:.0f}s", flush=True)
    arr = np.array(rows, dtype=np.float64)
    return arr


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------

def _col(arr, name):
    return arr[:, FIELDS.index(name)]


def _within_r2(y, X, groups) -> float:
    """R² of OLS on within-group (decision) deviations."""
    _, inv = np.unique(groups, return_inverse=True)
    def demean(v):
        sums = np.bincount(inv, weights=v)
        cnt = np.bincount(inv)
        return v - (sums / cnt)[inv]
    yd = demean(y)
    Xd = np.column_stack([demean(X[:, j]) for j in range(X.shape[1])])
    beta, *_ = np.linalg.lstsq(Xd, yd, rcond=None)
    resid = yd - Xd @ beta
    tss = float(yd @ yd)
    return 1.0 - float(resid @ resid) / tss if tss > 0 else float("nan")


def feature_sets(arr):
    """Three nested feature sets: current (dist/LOS to the enemy's current hex,
    what the observation encodes), + exchange at the destination without the
    reply (richer current features), + the post-reply state."""
    cur = np.column_stack([_col(arr, "pre_dist"), _col(arr, "pre_los"),
                           _col(arr, "pre_dist") ** 2])
    cur_exch = np.column_stack([_col(arr, "pre_exp_rl"), _col(arr, "pre_exp_opp"),
                                _col(arr, "pre_exp_rl") - _col(arr, "pre_exp_opp")])
    reply = np.column_stack([_col(arr, "post_dist"), _col(arr, "post_los"),
                             _col(arr, "exp_rl"), _col(arr, "exp_opp"),
                             _col(arr, "exp_rl") - _col(arr, "exp_opp")])
    return cur, cur_exch, reply


def analyze(arr: np.ndarray, label: str) -> None:
    gid = _col(arr, "game") * 10000 + _col(arr, "decision")
    y = _col(arr, "value")
    first = _col(arr, "rl_moves_first") > 0.5
    print(f"\n=== {label}: {len(arr)} candidate rows, {len(np.unique(gid))} decisions, "
          f"{first.mean() * 100:.0f}% RL-moves-first ===")
    print(f"Princess reply cost: {np.mean(_col(arr, 'reply_ms')[first]):.1f} ms per candidate "
          f"(median {np.median(_col(arr, 'reply_ms')[first]):.1f}); "
          f"opponent moved {np.mean(_col(arr, 'opp_moved')[first]):.1f} hexes on average")
    cur, cur_exch, reply = feature_sets(arr)
    print("\nWithin-decision R² of candidate value (initial, M rollouts), nested feature sets:")
    print(f"  {'subset':<18}{'n':>7}{'current':>9}{'+exchange(no reply)':>21}{'+reply':>9}"
          f"{'reply gain':>12}{'noise-ceiling R²':>18}")
    for name, m in (("all", np.ones(len(arr), bool)), ("rl moves first", first),
                    ("rl moves second", ~first)):
        if m.sum() < 50:
            continue
        r_cur = _within_r2(y[m], cur[m], gid[m])
        r_exch = _within_r2(y[m], np.column_stack([cur[m], cur_exch[m]]), gid[m])
        r_all = _within_r2(y[m], np.column_stack([cur[m], cur_exch[m], reply[m]]), gid[m])
        # Rollout-noise ceiling: 1 - Var(binomial noise) / Var(within-decision value)
        n_roll = 32
        _, inv = np.unique(gid[m], return_inverse=True)
        yy = y[m]; mean = (np.bincount(inv, weights=yy) / np.bincount(inv))[inv]
        noise = np.mean(yy * (1 - yy) / n_roll)
        ceiling = 1 - noise / max(1e-9, np.mean((yy - mean) ** 2))
        print(f"  {name:<18}{int(m.sum()):>7}{r_cur:>9.3f}{r_exch:>21.3f}{r_all:>9.3f}"
              f"{r_all - r_exch:>+12.3f}{ceiling:>18.2f}")

    # Confirmed overrides: best vs agent
    print("\nBest vs agent on confirmed overrides (rescored best − agent ≥ t):")
    rows_by_dec: dict[float, dict] = {}
    for i in range(len(arr)):
        d = rows_by_dec.setdefault(gid[i], {})
        if _col(arr, "is_agent")[i] > 0.5:
            d["agent"] = i
        if _col(arr, "is_best")[i] > 0.5:
            d["best"] = i
    pairs = [(d["agent"], d["best"]) for d in rows_by_dec.values()
             if "agent" in d and "best" in d and d["agent"] != d["best"]]
    a_idx = np.array([p[0] for p in pairs]); b_idx = np.array([p[1] for p in pairs])
    rr = _col(arr, "rescored")[b_idx] - _col(arr, "rescored")[a_idx]
    ok = ~np.isnan(rr)
    net = _col(arr, "exp_rl") - _col(arr, "exp_opp")
    print(f"  {'set':<26}{'n':>6}{'same cur dist&LOS':>19}{'…and reply differs':>20}"
          f"{'Δdist(post)':>12}{'Δnet dmg':>10}{'ΔLOS(post)':>11}")
    for name, m in (("confirmed ≥0.2", ok & (rr >= 0.2)), ("confirmed ≥0.1", ok & (rr >= 0.1)),
                    ("neutral |rr|<0.05", ok & (np.abs(rr) < 0.05)),
                    ("negative ≤−0.1", ok & (rr <= -0.1))):
        if m.sum() == 0:
            continue
        a, b = a_idx[m], b_idx[m]
        same_pre = ((_col(arr, "pre_dist")[a] == _col(arr, "pre_dist")[b])
                    & (_col(arr, "pre_los")[a] == _col(arr, "pre_los")[b]))
        reply_diff = ((_col(arr, "post_dist")[a] != _col(arr, "post_dist")[b])
                      | (np.abs(net[a] - net[b]) > 0.5))
        print(f"  {name:<26}{int(m.sum()):>6}{same_pre.mean() * 100:>18.0f}%"
              f"{(same_pre & reply_diff).sum() / max(1, same_pre.sum()) * 100:>19.0f}%"
              f"{np.mean(_col(arr, 'post_dist')[b] - _col(arr, 'post_dist')[a]):>+12.2f}"
              f"{np.mean(net[b] - net[a]):>+10.2f}"
              f"{np.mean(_col(arr, 'post_los')[b] - _col(arr, 'post_los')[a]):>+11.2f}")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("records", nargs="+", help="oracle_<ts>.json path(s); each is probed and analysed separately")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--megamek-dir", default="../megamek")
    p.add_argument("--out", default=None, help="Save rows to this .npz (single record only)")
    p.add_argument("--load", default=None, help="Skip collection; analyse a saved .npz")
    args = p.parse_args(argv)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    if args.load:
        arr = np.load(args.load)["rows"]
        analyze(arr, args.load)
        return 0
    from search_oracle import resolve_config
    for rec in args.records:
        record, _ = read_oracle_record(rec)
        mm_cfg, _ = resolve_config(record["checkpoint"]["path"], record["args"].get("config"), args.megamek_dir)
        print(f"Probing {rec} ({record['summary']['decisions']} decisions, drive={record['args']['drive']})")
        arr = collect(rec, mm_cfg, args.workers)
        out = args.out if (args.out and len(args.records) == 1) else \
            str(Path(rec).with_name(Path(rec).stem + "_reply_probe.npz"))
        np.savez_compressed(out, rows=arr, fields=np.array(FIELDS))
        print(f"Saved {out}")
        analyze(arr, rec)
    return 0


if __name__ == "__main__":
    # A workstation job: waits for room in the memory budget, runs capped (megamek_gym/workstation.py).
    from megamek_gym import workstation
    workstation.ensure_job("tool", default_workers=1)
    raise SystemExit(main())
