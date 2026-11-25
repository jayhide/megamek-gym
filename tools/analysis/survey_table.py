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
import functools
import glob
import json
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
# The commit that first cut passive opponent starts out of the zones, with one list per
# board and unit (pooled across strips); eval records written from it until the
# per-strip fix carry no ``deploy_zones`` field.
FIRST_FILTER_COMMIT = "44d9392"

UNITS = [("locust", "Locust LCT-1V"), ("jenner", "Jenner JR7-D"), ("preta", "Preta C-PRT-O Invictus"),
         ("treb", "Trebuchet TBT-5S"), ("hbk", "Hunchback HBK-4G"), ("urbie", "UrbanMech UM-R60")]
BOARDS = [("woodland", "Woodland"), ("desert", "Desert Mtn 2"), ("bf2", "BattleForce 2"),
          ("downtown", "Downtown"), ("grass", "Grasslands 32×17"), ("grassew", "Grasslands 32×17 E/W")]


@functools.lru_cache(maxsize=None)
def _has_first_filter(commit: str) -> bool | None:
    r = subprocess.run(["git", "-C", str(REPO), "merge-base", "--is-ancestor", FIRST_FILTER_COMMIT, commit],
                       capture_output=True)
    return {0: True, 1: False}.get(r.returncode)


def zones_tag(rec: dict) -> str:
    """Which deployment zones an eval record was played on.

    ``old`` -- the zones before any opponent start was cut (no ``deploy_zones``
    field and a commit before 44d9392, or a recorded summary with nothing cut:
    the same lists); ``cut<N>-<hash>`` -- N opponent start hexes cut (per-strip
    lists, recorded); ``44d9392`` -- no field at a commit with the first, pooled
    lists (zones unknown; the pairing may or may not have changed); ``unknown``.
    """
    z = rec.get("deploy_zones")
    if z:
        n = sum(len(v) for v in (z.get("opp_excluded") or {}).values())
        return "old" if n == 0 else f"cut{n}-{z.get('hash', '?')}"
    commit = (((rec.get("git") or {}).get("megamek_gym")) or {}).get("commit")
    if not commit:
        return "unknown"
    has = _has_first_filter(commit)
    return "unknown" if has is None else FIRST_FILTER_COMMIT if has else "old"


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
            evs.append(((e.get("args") or {}).get("seed"), s["win_rate"], s["wins"], s["losses"], s["draws"],
                        s["avg_length"], zones_tag(e)))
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


def zones_marker(v: dict) -> str:
    """'' when every eval of the pairing ran on the pre-filter zones; otherwise a
    visible marker: '‡' mixed zones across evals, '§' zones not recorded (the
    44d9392 window), '†' every eval on one changed zone."""
    tags = {x[6] for x in v["evs"]}
    if len(tags) > 1:
        return "‡"
    if tags <= {"old"}:
        return ""
    return "§" if tags & {FIRST_FILTER_COMMIT, "unknown"} else "†"


ZONES_NOTE = ("Zones: † every eval on changed opponent zones (exclude_passive_opponent_starts cut hexes); "
              "‡ evals on different zones mixed in the cell; § zones not recorded (eval made with the "
              "first, pooled lists, 44d9392 until the per-strip fix). No marker: the pre-filter zones.")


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
            cells.append(f"**{a['win']:.1f}**{zones_marker(R[(u, b)])} ({a['draw']:.0f} % d, {a['rounds']:.0f} r)")
        main += f"| {un} | " + " | ".join(cells) + (f" | {sum(ws) / len(ws):.1f} |\n" if ws else " | — |\n")
    means = [sum(col[b]) / len(col[b]) if col[b] else None for b, _ in boards]
    main += "| Mean | " + " | ".join(f"{m:.1f}" if m is not None else "—" for m in means) + \
        (f" | {sum(m for m in means if m is not None) / len([m for m in means if m is not None]):.1f} |\n" if any(m is not None for m in means) else " | — |\n")
    det = ("| Pairing | Run | Train h | SPS | Train win % | Greedy per eval seed | W / L / D | Rounds | Zones |\n"
           "|---|---|---|---|---|---|---|---|---|\n")
    for u, un in units:
        for b, bn in boards:
            if (u, b) not in R:
                continue
            v = R[(u, b)]; a = agg(v)
            if a is None:
                det += f"| {un.split()[0]} / {bn} | `{v['name']}` | {v['hours']:.1f} | {v['sps']} | {v['train']} | (no evals) | | | |\n"
                continue
            e = v["evs"]
            W, L, D = (sum(x[i] for x in e) for i in (2, 3, 4))
            det += (f"| {un.split()[0]} / {bn} | `{v['name']}` | {v['hours']:.1f} | {v['sps']} | {v['train']:.1f} | "
                    f"{' / '.join(f'{x[1]:.1f}' for x in e)} | {W} / {L} / {D} | {a['rounds']:.1f} | "
                    f"{' / '.join(x[6] for x in e)} |\n")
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
    print(ZONES_NOTE + "\n")
    print(det_t)
    return 0


if __name__ == "__main__":
    sys.exit(main())
