"""Rebuild the mirror-survey results tables from the run records.

Reads ``runs/<prefix>-<unit>-<board>-<suffix>__<seed>__*/run.json`` (newest run dir per
pairing) and its ``evals/eval_*.json`` and prints the unit × board greedy table plus the
per-pairing detail table as Markdown — the tables in ``docs/experiments/BASELINES.md``.

Usage:
    poetry run python tools/analysis/survey_table.py                       # the 2026-11-12 survey
    poetry run python tools/analysis/survey_table.py --prefix cnn-mir --suffix reach --seed 9401
    poetry run python tools/analysis/survey_table.py --boards woodland,grassew  # a subset / new boards
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import sys
from pathlib import Path

UNITS = [("locust", "Locust LCT-1V"), ("jenner", "Jenner JR7-D"), ("preta", "Preta C-PRT-O Invictus"),
         ("treb", "Trebuchet TBT-5S"), ("hbk", "Hunchback HBK-4G"), ("urbie", "UrbanMech UM-R60")]
BOARDS = [("woodland", "Woodland"), ("desert", "Desert Mtn 2"), ("bf2", "BattleForce 2"),
          ("downtown", "Downtown"), ("grass", "Grasslands 32×17"), ("grassew", "Grasslands 32×17 E/W")]


def load(runs_dir: str, prefix: str, suffix: str, seed: int) -> dict:
    pat = re.compile(rf"{re.escape(prefix)}-([a-z]+)-([a-z0-9]+)-{re.escape(suffix)}__{seed}__")
    out = {}
    for d in sorted(glob.glob(f"{runs_dir}/{prefix}-*-{suffix}__{seed}__*")):
        m = pat.search(Path(d).name)
        if not m or not Path(d, "run.json").exists():
            continue
        r = json.loads(Path(d, "run.json").read_text())
        if r.get("status") != "completed":
            continue
        evs = []
        for f in sorted(glob.glob(f"{d}/evals/eval_*.json")):
            e = json.loads(Path(f).read_text())
            if (e.get("args") or {}).get("config"):
                continue  # evaluated under another config (cross-board transfer), not the pairing's own board
            s = e.get("summary", e)
            evs.append(((e.get("args") or {}).get("seed"), s["win_rate"], s["wins"], s["losses"], s["draws"], s["avg_length"]))
        evs.sort(key=lambda x: (x[0] is None, x[0]))
        met = r.get("metrics") or {}
        out[(m.group(1), m.group(2))] = dict(
            name=Path(d).name, hours=(r.get("progress") or {}).get("elapsed_seconds", 0) / 3600,
            sps=met.get("sps"), train=met.get("win_rate"), evs=evs)
    return out


def agg(v: dict) -> dict | None:
    e = v["evs"]
    if not e:
        return None
    n = sum(x[2] + x[3] + x[4] for x in e)
    return dict(win=sum(x[1] for x in e) / len(e), draw=100 * sum(x[4] for x in e) / n,
                loss=100 * sum(x[3] for x in e) / n, rounds=sum(x[5] for x in e) / len(e), games=n)


def tables(R: dict, boards: list[tuple[str, str]]) -> tuple[str, str]:
    boards = [b for b in boards if any((u, b[0]) in R for u, _ in UNITS)]
    units = [u for u in UNITS if any((u[0], b) in R for b, _ in boards)]
    main = "| Unit \\ Board | " + " | ".join(bn for _, bn in boards) + " | Mean |\n|---|" + "---|" * (len(boards) + 1) + "\n"
    col = {b: [] for b, _ in boards}
    for u, un in units:
        cells, ws = [], []
        for b, _ in boards:
            a = agg(R[(u, b)]) if (u, b) in R else None
            if a is None:
                cells.append("—")
                continue
            ws.append(a["win"]); col[b].append(a["win"])
            cells.append(f"**{a['win']:.1f}** ({a['draw']:.0f} % d, {a['rounds']:.0f} r)")
        main += f"| {un} | " + " | ".join(cells) + (f" | {sum(ws) / len(ws):.1f} |\n" if ws else " | — |\n")
    means = [sum(col[b]) / len(col[b]) if col[b] else None for b, _ in boards]
    main += "| Mean | " + " | ".join(f"{m:.1f}" if m is not None else "—" for m in means) + \
        (f" | {sum(m for m in means if m is not None) / len([m for m in means if m is not None]):.1f} |\n" if any(m is not None for m in means) else " | — |\n")
    det = "| Pairing | Run | Train h | SPS | Train win % | Greedy per eval seed | W / L / D | Rounds |\n|---|---|---|---|---|---|---|---|\n"
    for u, un in units:
        for b, bn in boards:
            if (u, b) not in R:
                continue
            v = R[(u, b)]; a = agg(v)
            if a is None:
                det += f"| {un.split()[0]} / {bn} | `{v['name']}` | {v['hours']:.1f} | {v['sps']} | {v['train']} | (no evals) | | |\n"
                continue
            e = v["evs"]
            W, L, D = (sum(x[i] for x in e) for i in (2, 3, 4))
            det += (f"| {un.split()[0]} / {bn} | `{v['name']}` | {v['hours']:.1f} | {v['sps']} | {v['train']:.1f} | "
                    f"{' / '.join(f'{x[1]:.1f}' for x in e)} | {W} / {L} / {D} | {a['rounds']:.1f} |\n")
    return main, det


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--prefix", default="cnn-mir")
    ap.add_argument("--suffix", default="reach")
    ap.add_argument("--seed", type=int, default=9401)
    ap.add_argument("--boards", default=None, help="comma-separated board keys (default: all known)")
    args = ap.parse_args(argv)
    boards = BOARDS if not args.boards else [b for b in BOARDS if b[0] in args.boards.split(",")]
    R = load(args.runs_dir, args.prefix, args.suffix, args.seed)
    if not R:
        print("no completed runs found", file=sys.stderr)
        return 1
    main_t, det_t = tables(R, boards)
    print(main_t)
    print(det_t)
    return 0


if __name__ == "__main__":
    sys.exit(main())
