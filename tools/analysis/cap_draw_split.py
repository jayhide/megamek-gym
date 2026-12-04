"""Split round-cap draws by what the last rounds looked like, and follow them across checkpoints.

Reads the JSON of several ``mirror_draw_diagnosis.py --rounds --out`` runs played on the same
env seeds (one per checkpoint, labelled ``ARM:SEED``) and prints:

* per run: W / L / D, draws at the round cap;
* per arm, over its cap draws: the class of the last ``--window`` rounds (line of sight either
  way and the mean distance between the units as they stand to fire)

  - ``standoff``: line of sight in >= 75 % of the window's rounds, mean distance >= 5;
  - ``close``: line of sight in >= 75 %, mean distance < 5;
  - ``hidden``: line of sight in < 25 %;
  - ``mixed``: the rest;

  and, in the window, each side's weapon shots, hits and damage per round, the RL unit's mean
  to-hit number, the share of rounds the RL unit stood still, the round each side's first
  ammunition-fed weapon ran dry, hit points lost by game end, and how many weapons each side had
  lost (destroyed or dry) before the window, against the arm's decided games that lasted longer
  than the window, read at the same point (records with ``ok``);
* the RL unit's firing in the window: ``holds`` (< 0.5 volleys per round), ``misses`` (fires,
  < 0.3 hits per shot), ``hits`` (the rest);
* per weapon of the RL unit: the games in which it was lost (destroyed or dry), the median round,
  the outcome after (``CAP`` = a draw at the round cap) against the games that kept it;
* matched seeds: for every ordered pair of runs, of the games run A drew at the cap, the share
  run B drew (any draw) / won / lost on the same env seed, averaged per arm pair over the seed
  pairs (same-arm pairs leave out a run against itself);
* cap draws by start hexes (RL start, opponent start), most drawn first, and per arm how many of
  its runs cap-drew each env seed (a draw that every seed's policy repeats is a start-hex fact).

Usage:
    poetry run python tools/analysis/cap_draw_split.py reach:9501=a.json pred:9501=b.json ... \\
        [--window 20] [--out split.json]
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def load(spec: str) -> tuple[str, str, dict]:
    label, path = spec.split("=", 1)
    arm, seed = label.split(":", 1)
    raw = Path(path).read_bytes()
    if path.endswith(".gz"):
        import gzip
        raw = gzip.decompress(raw)
    data = json.loads(raw)
    games = {g["seed"]: g for g in data["games"]}
    if any("round_series" not in g for g in games.values()):
        raise SystemExit(f"{path}: no per-round series (run mirror_draw_diagnosis.py with --rounds)")
    return arm, seed, {"checkpoint": data.get("checkpoint"), "cap": data.get("max_game_rounds"),
                       "games": games}


def is_cap_draw(g: dict, cap: int) -> bool:
    return g["outcome"] == "DRAW" and g["rounds"] >= cap


def window_stats(g: dict, window: int) -> dict:
    rs = g["round_series"][-window:]
    n = len(rs)
    los = [r["sees"][0] or r["sees"][1] for r in rs]
    dists = [r["d"] for r in rs if r["d"] is not None]
    los_frac = sum(los) / n
    dmean = float(np.mean(dists)) if dists else None
    if los_frac >= 0.75:
        cls = "standoff" if dmean is not None and dmean >= 5 else "close"
    elif los_frac < 0.25:
        cls = "hidden"
    else:
        cls = "mixed"
    out = {"class": cls, "los_frac": los_frac, "dist_mean": dmean}
    for i, side in enumerate(("rl", "opp")):
        out[f"{side}_volleys"] = sum(r["shots"][i] > 0 for r in rs) / n
        out[f"{side}_shots"] = sum(r["shots"][i] for r in rs) / n
        out[f"{side}_hits"] = sum(r["hits"][i] for r in rs) / n
        out[f"{side}_dmg"] = sum(r["dmg"][i] + r["phys"][i] for r in rs) / n
    tns = [r["tn"][0] for r in rs if r["tn"][0] is not None]
    out["rl_tn"] = float(np.mean(tns)) if tns else None
    out["rl_static"] = sum(r["rl_static"] for r in rs) / n
    shots, hits = out["rl_shots"], out["rl_hits"]
    out["rl_fire"] = ("holds" if out["rl_volleys"] < 0.5 else
                      "misses" if hits < 0.3 * shots else "hits")
    for i, side in enumerate(("rl", "opp")):
        dry = [r["r"] for r in g["round_series"] if r["dry"][i] > 0]
        out[f"{side}_dry_round"] = dry[0] if dry else None
        out[f"{side}_weapons_lost"] = weapons_lost(g, i, len(g["round_series"]) - n)
    return out


def weapons_lost(g: dict, side: int, upto: int) -> int | None:
    """Weapons of ``side`` usable after round 1's start but not after round ``upto`` (the
    round before the window; destroyed or dry). None for a record without ``ok``."""
    rs = g["round_series"]
    if not rs or "ok" not in rs[0]:
        return None
    start = set(rs[0]["ok"][side]) | {i for r in rs for i in r["ok"][side]}
    at = set(rs[max(upto, 1) - 1]["ok"][side])
    return len(start - at)


def mean(vals):
    vals = [v for v in vals if v is not None]
    return float(np.mean(vals)) if vals else None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("runs", nargs="+", help="ARM:SEED=path.json (mirror_draw_diagnosis --rounds --out)")
    ap.add_argument("--window", type=int, default=20)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    runs = [load(s) for s in args.runs]
    seeds_common = set.intersection(*(set(r[2]["games"]) for r in runs))
    report: dict = {"window": args.window, "games_per_run": len(seeds_common), "runs": {}, "arms": {},
                    "matched": {}, "starts": {}}
    by_arm = defaultdict(list)
    print(f"{len(runs)} runs, {len(seeds_common)} common env seeds, window = last {args.window} rounds")
    print("\nPer run: W / L / D %, cap draws")
    for arm, seed, d in runs:
        cap = d["cap"]
        gs = [d["games"][s] for s in sorted(seeds_common)]
        n = len(gs)
        w, lo, dr = (sum(g["outcome"] == o for g in gs) for o in ("WIN", "LOSS", "DRAW"))
        caps = [g for g in gs if is_cap_draw(g, cap)]
        report["runs"][f"{arm}:{seed}"] = {"checkpoint": d["checkpoint"], "W": w, "L": lo, "D": dr,
                                           "cap_draws": len(caps), "n": n}
        print(f"  {arm}:{seed:<6} {100*w/n:5.1f} / {100*lo/n:4.1f} / {100*dr/n:4.1f}   "
              f"cap draws {len(caps)} ({100*len(caps)/n:.1f} %)  [{d['checkpoint']}]")
        by_arm[arm].append((seed, d, caps))

    keys = ("los_frac", "dist_mean", "rl_volleys", "rl_shots", "rl_hits", "rl_dmg", "rl_tn", "rl_static",
            "opp_volleys", "opp_shots", "opp_hits", "opp_dmg")
    print(f"\nPer arm, cap draws: class of the last {args.window} rounds, per-round means in the window")
    for arm, items in by_arm.items():
        stats = [window_stats(g, args.window) | {"rl_hp_lost": g["rl_hp_lost"], "opp_hp_lost": g["opp_hp_lost"]}
                 for _, _, caps in items for g in caps]
        n = len(stats)
        cls = {c: sum(s["class"] == c for s in stats) for c in ("standoff", "close", "hidden", "mixed")}
        fire = {c: sum(s["rl_fire"] == c for s in stats) for c in ("holds", "misses", "hits")}
        opp_dry = [s["opp_dry_round"] for s in stats]
        rl_dry = [s["rl_dry_round"] for s in stats]
        means = {k: mean(s[k] for s in stats) for k in keys + ("rl_hp_lost", "opp_hp_lost")}
        entry = {"cap_draws": n, "class": cls, "rl_fire": fire,
                 "opp_dry": sum(r is not None for r in opp_dry),
                 "opp_dry_round_median": float(np.median([r for r in opp_dry if r is not None]))
                 if any(r is not None for r in opp_dry) else None,
                 "rl_dry": sum(r is not None for r in rl_dry), "means": means}
        report["arms"][arm] = entry
        if not n:
            print(f"  {arm}: no cap draws")
            continue
        print(f"  {arm}: {n} cap draws; class " + ", ".join(f"{c} {v} ({100*v/n:.0f} %)" for c, v in cls.items()))
        print(f"      RL fire " + ", ".join(f"{c} {v}" for c, v in fire.items())
              + f"; opponent has a dry ammo weapon in {entry['opp_dry']} (median round "
              f"{entry['opp_dry_round_median']}), RL in {entry['rl_dry']}")
        print("      " + "  ".join(f"{k}={v:.2f}" for k, v in means.items() if v is not None))
        # weapons each side has lost (destroyed or dry) before the window, cap draws vs the
        # arm's decided games at the same round (games that lasted that long)
        for i, side in enumerate(("rl", "opp")):
            lost = [s[f"{side}_weapons_lost"] for s in stats]
            if any(v is None for v in lost):
                continue
            dec = [weapons_lost(g, i, len(g["round_series"]) - args.window)
                   for _, d, _ in items for g in d["games"].values()
                   if g["outcome"] != "DRAW" and len(g["round_series"]) > args.window]
            entry[f"{side}_weapons_lost"] = {k: sum(v == k for v in lost) for k in sorted(set(lost))}
            entry[f"{side}_weapons_lost_decided_ge{args.window}"] = (
                {k: sum(v == k for v in dec) for k in sorted(set(dec))} if dec else {})
            print(f"      {side} weapons lost before the window: cap draws "
                  + ", ".join(f"{k}: {v}" for k, v in entry[f"{side}_weapons_lost"].items())
                  + f"; decided games longer than {args.window} rounds (at the same point) "
                  + ", ".join(f"{k}: {v}" for k, v in entry[f"{side}_weapons_lost_decided_ge{args.window}"].items()))

    print("\nRL weapons lost (destroyed or dry) during the game, per weapon index: games, median round, "
          "outcome after (CAP = draw at the round cap) vs the games that kept it")
    for arm, items in by_arm.items():
        gs = [g for _, d, _ in items for g in d["games"].values()]
        if not gs or "ok" not in (gs[0]["round_series"] or [{}])[0]:
            continue
        cap = items[0][1]["cap"]
        out_of = lambda g: "CAP" if is_cap_draw(g, cap) else g["outcome"]  # noqa: E731
        report.setdefault("rl_weapon_loss", {})[arm] = {}
        for w in sorted({i for g in gs for i in g["round_series"][0]["ok"][0]}):
            lost, kept, when = defaultdict(int), defaultdict(int), []
            for g in gs:
                r = next((r["r"] for r in g["round_series"] if w not in r["ok"][0]), None)
                if r is None:
                    kept[out_of(g)] += 1
                else:
                    lost[out_of(g)] += 1
                    when.append(r)
            nl, nk = sum(lost.values()), sum(kept.values())
            report["rl_weapon_loss"][arm][w] = {"lost": dict(lost), "kept": dict(kept),
                                                "median_round": float(np.median(when)) if when else None}
            fmt = lambda c, n: ", ".join(f"{k} {v} ({100*v/n:.1f} %)" for k, v in sorted(c.items()))  # noqa: E731
            print(f"  {arm} weapon {w}: lost in {nl} of {len(gs)} games ({100*nl/len(gs):.1f} %), median round "
                  f"{np.median(when) if when else None}; after: {fmt(lost, nl) if nl else '-'}; kept: {fmt(kept, nk)}")

    print("\nMatched seeds: of A's cap draws, share B drew / won / lost (mean over seed pairs)")
    arms = list(by_arm)
    for a, b in itertools.product(arms, arms):
        rows = []
        for (sa, da, caps), (sb, db, _) in itertools.product(by_arm[a], by_arm[b]):
            if a == b and sa == sb:
                continue
            if not caps:
                continue
            outs = [db["games"][g["seed"]]["outcome"] for g in caps]
            rows.append([sum(o == x for o in outs) / len(outs) for x in ("DRAW", "WIN", "LOSS")])
        if not rows:
            continue
        m = np.mean(rows, axis=0)
        base = np.mean([sum(g["outcome"] == "DRAW" for g in d["games"].values()) / len(d["games"])
                        for _, d, _ in by_arm[b]])
        report["matched"][f"{a}->{b}"] = {"draw": m[0], "win": m[1], "loss": m[2], "pairs": len(rows),
                                          "b_draw_rate": base}
        print(f"  {a:>8} -> {b:<8} draw {100*m[0]:5.1f}  win {100*m[1]:5.1f}  loss {100*m[2]:5.1f}   "
              f"(B's own draw rate {100*base:.1f}; {len(rows)} pairs)")

    print("\nCap draws by start hexes (RL start / opponent start): draws over all runs of the arm")
    for arm, items in by_arm.items():
        cnt = defaultdict(int)
        for _, _, caps in items:
            for g in caps:
                cnt[(tuple(g["rl_start"]), tuple(g["opp_start"]))] += 1
        top = sorted(cnt.items(), key=lambda kv: -kv[1])[:8]
        report["starts"][arm] = [[list(k[0]), list(k[1]), v] for k, v in top]
        print(f"  {arm}: " + "  ".join(f"{k[0]}/{k[1]} {v}" for k, v in top))
        # how many of the arm's runs cap-drew each env seed that any of them cap-drew
        per_seed = defaultdict(int)
        for _, _, caps in items:
            for g in caps:
                per_seed[g["seed"]] += 1
        hist = {k: sum(v == k for v in per_seed.values()) for k in range(1, len(items) + 1)}
        report["starts"][arm + ":runs_per_seed"] = hist
        print(f"      env seeds cap-drawn by k of its {len(items)} runs: "
              + ", ".join(f"k={k}: {v}" for k, v in hist.items()))
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=1, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
