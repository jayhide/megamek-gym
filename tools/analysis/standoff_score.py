"""Standoff score: the "no stalling" success measure of a checkpoint's greedy games, read from records.

Reads ``tools/analysis/loss_anatomy.py run`` records (one JSON per checkpoint, every game with its
``round_series``; plain or gzipped) and reports per checkpoint W, L, D, W − L and the **standoff
share** s: the share of games that end as round-cap draws with line of sight in ≤ 20 % of the last 10
rounds (``loss_anatomy.cap_class`` P + E). The definition reads line of sight and the round cap only,
not the opponent's state, so it means the same against any opponent. Also the never-in-sight share.

``compare`` applies the per-cell rule of docs/experiments/2026-12-06-desert-standoff-scope.md to an
arm's records against a baseline's (two-seed means; a cell's seeds pooled by mean):

- **solved**: s ≤ ``--s-max`` (5) on every arm seed and Δ(W − L) ≥ −``--wl-margin`` (2.5);
  **solved well** if also Δ(W − L) ≥ +``--wl-gain`` (5);
- **trades**: mean s ≤ 2 × ``--s-max`` and Δ(W − L) ≤ −``--wl-gain``: the stand is gone, paid in W − L;
- **partial**: mean s at most half the baseline's;
- **no effect**: otherwise.

Usage::

    standoff_score.py score REC [REC ...]
    standoff_score.py compare --base REC [REC ...] --arm REC [REC ...] [--json OUT]
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from loss_anatomy import cap_class  # noqa: E402


def load_record(path: str) -> dict:
    raw = Path(path).read_bytes()
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    return json.loads(raw)


def score_games(games: list[dict], cap: int) -> dict:
    """W / L / D / W − L / s / P / E / never-in-sight, in % of games."""
    n = len(games)
    if not n:
        raise ValueError("no games")
    w = sum(g["outcome"] == "WIN" for g in games)
    loss = sum(g["outcome"] == "LOSS" for g in games)
    cls = [cap_class(g, cap) for g in games]
    p, e = cls.count("P"), cls.count("E")
    never = sum(not any(any(r["sees"]) for r in g["round_series"]) for g in games)
    pct = lambda k: 100.0 * k / n  # noqa: E731
    return {"games": n, "W": pct(w), "L": pct(loss), "D": pct(n - w - loss), "WL": pct(w - loss),
            "s": pct(p + e), "P": pct(p), "E": pct(e), "never": pct(never)}


def score_record(path: str) -> dict:
    rec = load_record(path)
    out = score_games(rec["games"], rec.get("cap", 40))
    out["record"] = path
    out["checkpoint"] = rec.get("checkpoint")
    return out


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs)


def verdict(arm: list[dict], base: list[dict], s_max: float = 5.0, wl_margin: float = 2.5,
            wl_gain: float = 5.0) -> dict:
    """Per-cell rule on per-seed scores (``score_games`` dicts) of an arm and its baseline."""
    if not arm or not base:
        raise ValueError("need at least one arm and one baseline record")
    s_arm, s_base = _mean([a["s"] for a in arm]), _mean([b["s"] for b in base])
    d_wl = _mean([a["WL"] for a in arm]) - _mean([b["WL"] for b in base])
    d_w = _mean([a["W"] for a in arm]) - _mean([b["W"] for b in base])
    if all(a["s"] <= s_max for a in arm) and d_wl >= -wl_margin:
        v = "solved well" if d_wl >= wl_gain else "solved"
    elif s_arm <= 2 * s_max and d_wl <= -wl_gain:
        v = "trades"
    elif s_arm <= 0.5 * s_base:
        v = "partial"
    else:
        v = "no effect"
    return {"verdict": v, "s_arm": s_arm, "s_base": s_base, "dWL": d_wl, "dW": d_w,
            "s_arm_seeds": [a["s"] for a in arm]}


def _fmt(r: dict) -> str:
    return (f"W {r['W']:5.1f}  L {r['L']:5.1f}  D {r['D']:5.1f}  W-L {r['WL']:+5.1f}  "
            f"s {r['s']:5.1f} (P {r['P']:4.1f} E {r['E']:4.1f})  never {r['never']:5.1f}  n {r['games']}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sp = sub.add_parser("score")
    sp.add_argument("records", nargs="+")
    cp = sub.add_parser("compare")
    cp.add_argument("--base", nargs="+", required=True)
    cp.add_argument("--arm", nargs="+", required=True)
    cp.add_argument("--s-max", type=float, default=5.0)
    cp.add_argument("--wl-margin", type=float, default=2.5)
    cp.add_argument("--wl-gain", type=float, default=5.0)
    cp.add_argument("--json")
    a = ap.parse_args(argv)
    if a.cmd == "score":
        for p in a.records:
            print(f"{Path(p).name}: {_fmt(score_record(p))}")
        return 0
    base = [score_record(p) for p in a.base]
    arm = [score_record(p) for p in a.arm]
    for lab, rs in (("base", base), ("arm", arm)):
        for r in rs:
            print(f"{lab:4s} {Path(r['record']).name}: {_fmt(r)}")
    v = verdict(arm, base, a.s_max, a.wl_margin, a.wl_gain)
    print(f"verdict: {v['verdict']}  s {v['s_base']:.1f} -> {v['s_arm']:.1f}  "
          f"dW {v['dW']:+.1f}  d(W-L) {v['dWL']:+.1f}")
    if a.json:
        Path(a.json).write_text(json.dumps({"base": base, "arm": arm, "verdict": v}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
