"""Cross-board transfer tables from the mirror-survey eval records.

Each survey checkpoint (``runs/<prefix>-<unit>-<board>-<suffix>__<seed>__*``) was evaluated on
the other boards with ``eval.py --config configs/mirror_survey/<unit>_<dst>.yaml``; those records
sit in the *source* run's ``evals/`` with ``args.config`` set, while the run's own-board evals have
``args.config: null``. This prints, per unit, a trained-on (rows) × evaluated-on (columns) table of
greedy win % with the own-board diagonal from the own-board evals, plus a cross-unit summary
(own-board mean, off-board mean, transfer loss, best single source board).

Usage:
    poetry run python tools/analysis/transfer_table.py
    poetry run python tools/analysis/transfer_table.py --units treb,hbk --boards woodland,desert,bf2,downtown,grass
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from survey_table import BOARDS, UNITS, ZONES_NOTE, seeding_mark  # noqa: E402  (puts the repo root on sys.path)
from megamek_gym import run_records  # noqa: E402

# the seeding half of survey_table.ZONES_NOTE
SEEDING_NOTE = ZONES_NOTE[ZONES_NOTE.index("Seeding:"):]
CONFIG_RE = re.compile(r"([a-z]+)_([a-z0-9]+)\.ya?ml$")


def _summ(e: dict) -> dict:
    s = e.get("summary", e)
    return dict(win=s["win_rate"], wins=s["wins"], losses=s["losses"], draws=s["draws"], rounds=s["avg_length"],
                seeding=run_records.eval_seeding(e))


def _agg(evs: list[dict]) -> dict | None:
    if not evs:
        return None
    n = sum(x["wins"] + x["losses"] + x["draws"] for x in evs)
    return dict(win=sum(x["win"] for x in evs) / len(evs),
                draw=100 * sum(x["draws"] for x in evs) / n,
                rounds=sum(x["rounds"] for x in evs) / len(evs), n=len(evs),
                # survey_table's seeding marker (° per-episode, ¶ mixed / coupled; T-198)
                mark=seeding_mark({x.get("seeding", "stream") for x in evs}))


def load(runs_dir: str, prefix: str, suffix: str, seed: int) -> dict:
    """``{(unit, trained_on, evaluated_on): agg}`` over completed runs' eval records."""
    pat = re.compile(rf"{re.escape(prefix)}-([a-z]+)-([a-z0-9]+)-{re.escape(suffix)}__{seed}__")
    cells: dict[tuple, list[dict]] = {}
    for d in sorted(glob.glob(f"{runs_dir}/{prefix}-*-{suffix}__{seed}__*")):
        m = pat.search(Path(d).name)
        if not m or not Path(d, "run.json").exists():
            continue
        if json.loads(Path(d, "run.json").read_text()).get("status") != "completed":
            continue
        unit, src = m.group(1), m.group(2)
        for f in sorted(glob.glob(f"{d}/evals/eval_*.json")):
            e = json.loads(Path(f).read_text())
            if run_records.is_altered_eval(e):
                continue  # another predictor (eval.py --predictor) or the block ablated: not the checkpoint's own
            cfg = (e.get("args") or {}).get("config")
            if cfg:
                cm = CONFIG_RE.search(str(cfg))
                if not cm or cm.group(1) != unit:
                    continue  # some other config (a horizon probe, ...), not a board transfer
                dst = cm.group(2)
            else:
                dst = src
            cells.setdefault((unit, src, dst), []).append(_summ(e))
    return {k: _agg(v) for k, v in cells.items()}


def tables(R: dict, units: list[tuple[str, str]], boards: list[tuple[str, str]]) -> str:
    out = ""
    summary = []
    for u, un in units:
        bs = [b for b in boards if any((u, b[0], d) in R or (u, d, b[0]) in R for d, _ in boards)]
        if not bs:
            continue
        out += f"### {un}\n\n| Trained on \\ Evaluated on | " + " | ".join(bn for _, bn in bs) + " | Off-board mean |\n|---|" + "---|" * (len(bs) + 1) + "\n"
        col_best: dict[str, tuple[float, str]] = {}
        own, off = [], []
        for src, sn in bs:
            cells, offs = [], []
            for dst, _ in bs:
                a = R.get((u, src, dst))
                if a is None:
                    cells.append("—")
                    continue
                txt = f"{a['win']:.1f}{a.get('mark', '')} ({a['draw']:.0f} % d, {a['rounds']:.0f} r)"
                if src == dst:
                    own.append(a["win"])
                    cells.append(f"**{txt}**")
                else:
                    offs.append(a["win"]); off.append(a["win"])
                    cells.append(txt)
                    if dst not in col_best or a["win"] > col_best[dst][0]:
                        col_best[dst] = (a["win"], sn)
            out += f"| {sn} | " + " | ".join(cells) + (f" | {sum(offs) / len(offs):.1f} |\n" if offs else " | — |\n")
        out += "| Own-board (diagonal) − best transfer | " + " | ".join(
            (f"{R[(u, d, d)]['win'] - col_best[d][0]:+.1f} (from {col_best[d][1]})" if d in col_best and (u, d, d) in R else "—")
            for d, _ in bs) + " | |\n\n"
        if own and off:
            best_src = max(bs, key=lambda b: sum(R[(u, b[0], d)]["win"] for d, _ in bs if (u, b[0], d) in R) / max(1, sum(1 for d, _ in bs if (u, b[0], d) in R)))
            bsrc_mean = sum(R[(u, best_src[0], d)]["win"] for d, _ in bs if (u, best_src[0], d) in R) / sum(1 for d, _ in bs if (u, best_src[0], d) in R)
            summary.append((un, sum(own) / len(own), sum(off) / len(off), best_src[1], bsrc_mean))
    if summary:
        head = "| Unit | Own-board mean | Off-board mean | Transfer loss | Best single source (mean over all boards) |\n|---|---|---|---|---|\n"
        rows = "".join(f"| {un} | {o:.1f} | {f:.1f} | {o - f:+.1f} | {bs} ({bm:.1f}) |\n" for un, o, f, bs, bm in summary)
        o = sum(s[1] for s in summary) / len(summary); f = sum(s[2] for s in summary) / len(summary)
        rows += f"| Mean | {o:.1f} | {f:.1f} | {o - f:+.1f} | |\n"
        out = "### Summary\n\n" + head + rows + "\n" + out
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--prefix", default="cnn-mir")
    ap.add_argument("--suffix", default="reach")
    ap.add_argument("--seed", type=int, default=9401)
    ap.add_argument("--units", default=None, help="comma-separated unit keys (default: all known)")
    ap.add_argument("--boards", default="woodland,desert,bf2,downtown,grass",
                    help="comma-separated board keys, in column order")
    args = ap.parse_args(argv)
    units = UNITS if not args.units else [u for u in UNITS if u[0] in args.units.split(",")]
    keys = args.boards.split(",")
    boards = sorted([b for b in BOARDS if b[0] in keys], key=lambda b: keys.index(b[0]))
    R = load(args.runs_dir, args.prefix, args.suffix, args.seed)
    if not R:
        print("no eval records found", file=sys.stderr)
        return 1
    print(tables(R, units, boards))
    print(SEEDING_NOTE)
    return 0


if __name__ == "__main__":
    sys.exit(main())
