"""Rebuild the mirror-survey results tables from the run records.

Reads ``runs/<prefix>-<unit>-<board>-<suffix>__<seed>__*/run.json`` (newest run dir per
pairing) and its ``evals/eval_*.json`` and prints the unit × board greedy table plus the
per-pairing detail table as Markdown — the tables in ``docs/experiments/BASELINES.md``.

Each cell: greedy win % in bold (with the zone markers, ``ZONES_NOTE``), then the draw share,
the mean game length and **W − L** (wins minus losses, points of the eval games; user decision
2026-12-06: reported beside the win %).  On Desert Mountain 2 (``PARKED_BOARDS``) the draw share
carries its measured **Princess parked** share (``PARKED_NOTE``) when ``--parked`` names the
records to read it from, and says "parked not measured" for a run without one.

``--cap80 REC_DIR`` adds an eval-only **cap-80 reading** from the same ``weapon_loss.py run``
records (cap ≥ 80, ``round_feature: train``): per cell the paired change of the per-seed games
from cap 40 to cap 80, ΔW and Δ(W − L) in points, in a compact table of its own
(``cap80_table``), and as a suffix in the main tables only where it moves the cell by
``CAP80_SHOWN`` points or more (``CAP80_NOTE``). The win % column is unchanged.

Usage:
    poetry run python tools/analysis/survey_table.py                       # the 2026-11-12 survey
    poetry run python tools/analysis/survey_table.py --prefix cnn-mir --suffix reach --seed 9401
    poetry run python tools/analysis/survey_table.py --boards woodland,grassew  # a subset / new boards
    poetry run python tools/analysis/survey_table.py --suffix sb1202 --seed 9401,9402 \
        --boards woodland,desert,grass,grassew --parked runs/analysis/cap80_1204/rec \
        --cap80 runs/analysis/cap80_1204/rec                                              # the sb1202 section
"""
from __future__ import annotations

import argparse
import functools
import glob
import gzip
import json
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from megamek_gym import run_records  # noqa: E402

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
            if run_records.is_altered_eval(e):
                continue  # another predictor (eval.py --predictor) or the block ablated: not the checkpoint's own
            s = e.get("summary", e)
            evs.append(((e.get("args") or {}).get("seed"), s["win_rate"], s["wins"], s["losses"], s["draws"],
                        s["avg_length"], zones_tag(e), run_records.eval_seeding(e)))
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
    W, L = sum(x[2] for x in e), sum(x[3] for x in e)
    return dict(win=sum(x[1] for x in e) / len(e), draw=100 * sum(x[4] for x in e) / n,
                loss=100 * L / n, wl=100 * (W - L) / n, rounds=sum(x[5] for x in e) / len(e), games=n)


# Seeds of one cell further apart than this (greedy win points) are shown side by side in
# the pooled table, marked "seed-split", instead of as one value (the BASELINES rule for
# Locust Desert: "no single value; do not compare against it").
SEED_SPLIT = 10.0


def merge_seeds(per_seed: list[dict]) -> dict:
    """One pairing table over several training seeds: every seed's evals pooled
    (the cell's win % = mean over its evals, as for one seed), run names listed."""
    out: dict = {}
    for R in per_seed:
        for key, v in R.items():
            m = out.setdefault(key, dict(names=[], evs=[], seed_wins=[]))
            m["names"].append(v["name"])
            m["evs"] = m["evs"] + v["evs"]
            a = agg(v)
            if a is not None:
                m["seed_wins"].append(a["win"])
    for m in out.values():
        m["name"] = " / ".join(m["names"])
    return out


def parked_text(board: str, names: list[str], parked: dict | None) -> str:
    """", N % parked" for a ``PARKED_BOARDS`` cell measured in *parked* (pooled over
    the runs *names*), ", parked not measured" when any run lacks a record; ''
    elsewhere or without ``--parked``."""
    if parked is None or board not in PARKED_BOARDS:
        return ""
    recs = [parked.get(n) for n in names]
    if any(r is None for r in recs):
        return ", parked not measured"
    draws = sum(r["draws"] for r in recs)
    return f", {100 * sum(r['parked'] for r in recs) / draws:.0f} % parked" if draws else ", 0 draws"


def _names(v: dict) -> list[str]:
    return v.get("names") or [v["name"]]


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


def seeding_mark(tags: set[str]) -> str:
    """'' when every eval is stream-seeded (every record before 2026-12-15); '°'
    every eval seeded per episode with independent streams (``episode-streams``);
    '¶' schemes mixed, or the coupled 6f672b8 ``episode`` scheme among them
    (``run_records.eval_seeding``, T-198 / T-237)."""
    if len(tags) > 1 or run_records.EVAL_SEEDING_COUPLED in tags:
        return "¶"
    return "°" if tags == {run_records.EVAL_SEEDING_EPISODE_STREAMS} else ""


def seeding_marker(v: dict) -> str:
    """``seeding_mark`` of a pairing's evals."""
    return seeding_mark({x[7] if len(x) > 7 else "stream" for x in v["evs"]})


# Boards whose draw share is labelled with its measured "Princess parked" share (user
# decision 2026-12-06: Desert Mountain 2, docs/experiments/2026-12-04-desert-princess-parking.md).
PARKED_BOARDS = {"desert"}
PARKED_NOTE = (
    "W−L: wins minus losses, points of the eval games. Desert Mtn 2 draws: \"N % parked\" = share of the "
    "run's draws in which Princess is parked out of sight (class P at the cap: over rounds 31–40 line of sight "
    "in ≤ 20 % of the rounds and her unit ending ≥ 80 % of them on the hex it began on; the cap-80 entry's "
    "classes, docs/experiments/2026-12-04-scoreboard-cap80.md), measured on the run's own checkpoint in "
    "per-seed greedy games (`weapon_loss.py run`, env seeds 1–1000, not the eval records' games) and "
    "pooled over the cell's seeds; \"parked not measured\": no such record for the run. Java's Princess parks "
    "on the same states (docs/experiments/2026-12-04-desert-princess-parking.md).")


def window_class(g: dict, lo: int = 31, hi: int = 40) -> str | None:
    """The cap-80 entry's class of a game over rounds *lo*..*hi* of its round series
    (``weapon_loss.py run`` records): P (no sight, Princess still), E (no sight, she
    moves), S-fight / S-idle (in sight, damage dealt or not); None without rounds."""
    rs = g["round_series"]
    w = [r for r in rs if lo <= r["r"] <= hi]
    if not w:
        return None
    prev = {r["r"]: r for r in rs}
    los = sum(1 for r in w if any(r["sees"])) / len(w)
    still = [prev.get(r["r"] - 1) is not None and prev[r["r"] - 1]["pos"][1] == r["pos"][1] for r in w]
    if los <= 0.2:
        return "P" if sum(still) / len(still) >= 0.8 else "E"
    return "S-fight" if sum(sum(r["dmg"]) + sum(r["phys"]) for r in w) > 0 else "S-idle"


def _outcome_at(g: dict, cap: int) -> str:
    """``weapon_loss.outcome_at``: the game's outcome under a cap of *cap* rounds."""
    if g["rounds"] > cap or (g["outcome"] == "DRAW" and g["rounds"] >= cap):
        return "CAP"
    return g["outcome"]


def parked_counts(rec_dir: str, run_names) -> dict:
    """{run name: {games, draws, parked, source}} from ``weapon_loss.py run --out``
    records in *rec_dir* whose checkpoint is ``runs/<run name>/checkpoints/...``.

    A record counts when its games keep their own cap (``own_cap`` 40) up to round 40:
    ``round_feature: train`` or ``cap == own_cap``; the record with the most games per
    run is used.  draws = games drawn at the 40-round cap or before it; parked = cap
    draws of class P over rounds 31–40 (``window_class``)."""
    out: dict = {}
    for run in run_names:
        stem, seed = run.split("__")[:2]
        best = None
        for p in sorted(glob.glob(f"{rec_dir}/*_{stem}_{seed}.json.gz")):
            rec = json.loads(gzip.decompress(Path(p).read_bytes()))
            if Path(rec.get("checkpoint", "")).parent.parent.name != run:
                continue
            own = rec.get("own_cap", 40)
            if own != 40 or rec.get("cap", 0) < own or not (rec.get("round_feature") == "train" or rec["cap"] == own):
                continue
            if best is None or len(rec["games"]) > len(best[1]["games"]):
                best = (p, rec)
        if best is None:
            continue
        games = best[1]["games"]
        at40 = [_outcome_at(g, 40) for g in games]
        parked = sum(1 for g, o in zip(games, at40) if o == "CAP" and window_class(g) == "P")
        out[run] = {"games": len(games), "draws": sum(o in ("CAP", "DRAW") for o in at40),
                    "parked": parked, "source": best[0]}
    return out


# A cell's cap-80 reading is shown in the main tables when it moves the cell by at least this
# many points (ΔW or Δ(W − L)): about a cell's seed-to-seed sd (s = 1.51 from 46 seed pairs,
# BASELINES "Reach-on recipe ... 39f3d84") plus eval noise; smaller shifts do not change how a
# cell reads (docs/experiments/2026-12-06-obs-los-gap-and-cap80-column.md, part B).
CAP80_SHOWN = 2.0
CAP80_NOTE = (
    "Cap 80 (eval-only reading, not the recipe): the same checkpoints' per-seed greedy games (`weapon_loss.py run`, "
    "env seeds 1–1000, played on to round 160 with the round feature at its training scale, `--round-feature train`; "
    "not the eval records' games) read at a 40- and an 80-round cap: ΔW = win points gained, Δ(W−L) = net change, "
    "pooled over the cell's seeds (docs/experiments/2026-12-04-scoreboard-cap80.md). In the main tables only where "
    f"|ΔW| or |Δ(W−L)| ≥ {CAP80_SHOWN:.0f} points (\"cap 80: …\"); every cell in the cap-80 table; \"not measured\": no "
    "such record for a run of the cell.")


def cap80_counts(rec_dir: str, run_names) -> dict:
    """{run name: {games, w40, l40, w80, l80, d80, source}} from ``weapon_loss.py run --out``
    records in *rec_dir* of the run's own checkpoint that play at least to round 80 with the
    round feature at its training scale (``round_feature: train``, own cap 40); the record with
    the most games per run is used.  Outcomes at each cap by ``_outcome_at``."""
    out: dict = {}
    for run in run_names:
        stem, seed = run.split("__")[:2]
        best = None
        for p in sorted(glob.glob(f"{rec_dir}/*_{stem}_{seed}.json.gz")):
            rec = json.loads(gzip.decompress(Path(p).read_bytes()))
            if Path(rec.get("checkpoint", "")).parent.parent.name != run:
                continue
            if rec.get("own_cap", 40) != 40 or rec.get("cap", 0) < 80 or rec.get("round_feature") != "train":
                continue
            if best is None or len(rec["games"]) > len(best[1]["games"]):
                best = (p, rec)
        if best is None:
            continue
        games = best[1]["games"]
        at40 = [_outcome_at(g, 40) for g in games]
        at80 = [_outcome_at(g, 80) for g in games]
        out[run] = {"games": len(games), "w40": at40.count("WIN"), "l40": at40.count("LOSS"),
                    "w80": at80.count("WIN"), "l80": at80.count("LOSS"),
                    "d80": sum(o in ("CAP", "DRAW") for o in at80), "source": best[0]}
    return out


def cap80_delta(names: list[str], cap80: dict | None) -> dict | None:
    """Pooled cap-80 reading of the runs *names*: {dw, dwl, d80} in points / %, or None when a
    run has no record."""
    if cap80 is None:
        return None
    recs = [cap80.get(n) for n in names]
    if not recs or any(r is None for r in recs):
        return None
    n = sum(r["games"] for r in recs)
    dw = sum(r["w80"] - r["w40"] for r in recs)
    dl = sum(r["l80"] - r["l40"] for r in recs)
    return {"dw": 100 * dw / n, "dwl": 100 * (dw - dl) / n, "d80": 100 * sum(r["d80"] for r in recs) / n}


def cap80_suffix(names: list[str], cap80: dict | None) -> str:
    """"; cap 80: W +x.x, W−L +y.y" when the cell's reading moves it by ``CAP80_SHOWN`` or more."""
    c = cap80_delta(names, cap80)
    if c is None or max(abs(c["dw"]), abs(c["dwl"])) < CAP80_SHOWN:
        return ""
    return f"; cap 80: W {c['dw']:+.1f}, W−L {c['dwl']:+.1f}"


def cap80_table(R: dict, boards: list[tuple[str, str]], cap80: dict) -> str:
    """Unit × board: ``ΔW / Δ(W−L)`` and the cap-80 draw share per cell (pooled seeds); a
    seed-split cell per seed; "not measured" without records."""
    boards = [b for b in boards if any((u, b[0]) in R for u, _ in UNITS)]
    units = [u for u in UNITS if any((u[0], b) in R for b, _ in boards)]
    t = ("| Cap 80 − cap 40 (ΔW / Δ(W−L), points; draws at 80) | " + " | ".join(bn for _, bn in boards) + " |\n|---|"
         + "---|" * len(boards) + "\n")
    for u, un in units:
        cells = []
        for b, _ in boards:
            if (u, b) not in R:
                cells.append("—")
                continue
            v = R[(u, b)]
            names = _names(v)
            sw = v.get("seed_wins") or []
            groups = [[n] for n in names] if len(sw) > 1 and max(sw) - min(sw) > SEED_SPLIT else [names]
            parts = []
            for g in groups:
                c = cap80_delta(g, cap80)
                if c is None:
                    parts.append("not measured")
                    continue
                txt = f"{c['dw']:+.1f} / {c['dwl']:+.1f} ({c['d80']:.0f} % d)"
                big = max(abs(c["dw"]), abs(c["dwl"])) >= CAP80_SHOWN
                parts.append(f"**{txt}**" if big else txt)
            cells.append(" · ".join(parts) + (" (per seed)" if len(groups) > 1 else ""))
        t += f"| {un} | " + " | ".join(cells) + " |\n"
    return t


ZONES_NOTE = ("Zones: † every eval on changed opponent zones (exclude_passive_opponent_starts cut hexes); "
              "‡ evals on different zones mixed in the cell; § zones not recorded (eval made with the "
              "first, pooled lists, 44d9392 until the per-strip fix). No marker: the pre-filter zones. "
              "Seeding: ° every eval seeded per episode (eval.py --seeding episode-streams, the default since "
              "2026-12-15: each game its own seed, starts and dice drawn independently, as in training and in "
              "every stream game after the first); ¶ seeding schemes mixed in the cell, or the coupled "
              "per-episode scheme of 6f672b8 (different games). No marker: stream-seeded.")


def tables(R: dict, boards: list[tuple[str, str]], parked: dict | None = None,
           detail: bool = True, cap80: dict | None = None) -> tuple[str, str]:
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
            sw = R[(u, b)].get("seed_wins") or []
            split = len(sw) > 1 and max(sw) - min(sw) > SEED_SPLIT
            win = " / ".join(f"{w:.1f}" for w in sw) if split else f"{a['win']:.1f}"
            if split:   # no pooled value of a seed-split cell: the per-seed tables carry its numbers
                cells.append(f"**{win}**{zones_marker(R[(u, b)])}{seeding_marker(R[(u, b)])} (seed-split: per-seed tables)")
                continue
            cells.append(f"**{win}**{zones_marker(R[(u, b)])}{seeding_marker(R[(u, b)])} ({a['draw']:.0f} % d"
                         f"{parked_text(b, _names(R[(u, b)]), parked)}, {a['rounds']:.0f} r; W−L {a['wl']:+.1f}"
                         f"{cap80_suffix(_names(R[(u, b)]), cap80)})")
        main += f"| {un} | " + " | ".join(cells) + (f" | {sum(ws) / len(ws):.1f} |\n" if ws else " | — |\n")
    means = [sum(col[b]) / len(col[b]) if col[b] else None for b, _ in boards]
    main += "| Mean | " + " | ".join(f"{m:.1f}" if m is not None else "—" for m in means) + \
        (f" | {sum(m for m in means if m is not None) / len([m for m in means if m is not None]):.1f} |\n" if any(m is not None for m in means) else " | — |\n")
    if not detail:
        return main, ""
    det = ("| Pairing | Run | Train h | SPS | Train win % | Greedy per eval seed | W / L / D | W−L | Rounds | Zones |\n"
           "|---|---|---|---|---|---|---|---|---|---|\n")
    for u, un in units:
        for b, bn in boards:
            if (u, b) not in R:
                continue
            v = R[(u, b)]; a = agg(v)
            if a is None:
                det += f"| {un.split()[0]} / {bn} | `{v['name']}` | {v['hours']:.1f} | {v['sps']} | {v['train']} | (no evals) | | | | |\n"
                continue
            e = v["evs"]
            W, L, D = (sum(x[i] for x in e) for i in (2, 3, 4))
            det += (f"| {un.split()[0]} / {bn} | `{v['name']}` | {v['hours']:.1f} | {v['sps']} | {v['train']:.1f} | "
                    f"{' / '.join(f'{x[1]:.1f}' for x in e)} | {W} / {L} / {D}{parked_text(b, [v['name']], parked)} | "
                    f"{a['wl']:+.1f} | {a['rounds']:.1f} | {' / '.join(x[6] for x in e)} |\n")
    return main, det


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--prefix", default="cnn-mir")
    ap.add_argument("--suffix", default="reach")
    ap.add_argument("--seed", default="9401",
                    help="training seed, or several comma-separated: a table pooled over them first, then one per seed")
    ap.add_argument("--boards", default=None, help="comma-separated board keys (default: all known)")
    ap.add_argument("--parked", default=None, metavar="REC_DIR",
                    help="weapon_loss.py run records to read the Princess-parked share of the draws from "
                         "(PARKED_BOARDS cells; e.g. runs/analysis/cap80_1204/rec)")
    ap.add_argument("--cap80", default=None, metavar="REC_DIR",
                    help="weapon_loss.py run records (cap >= 80, --round-feature train) to read an eval-only "
                         "cap-80 reading from (e.g. runs/analysis/cap80_1204/rec)")
    args = ap.parse_args(argv)
    boards = BOARDS if not args.boards else [b for b in BOARDS if b[0] in args.boards.split(",")]
    seeds = [int(x) for x in str(args.seed).split(",")]
    per_seed = [load(args.runs_dir, args.prefix, args.suffix, sd) for sd in seeds]
    if not any(per_seed):
        print("no completed runs found", file=sys.stderr)
        return 1
    keys = {b for b, _ in boards}
    parked = None
    if args.parked:
        parked = parked_counts(args.parked, [v["name"] for R in per_seed for (u, b), v in R.items()
                                             if b in PARKED_BOARDS and b in keys])
    cap80 = None
    if args.cap80:
        cap80 = cap80_counts(args.cap80, [v["name"] for R in per_seed for (u, b), v in R.items() if b in keys])
    det_all = ""
    if len(seeds) > 1:
        main_t, _ = tables(merge_seeds(per_seed), boards, parked, detail=False, cap80=cap80)
        print(f"Seeds {' + '.join(map(str, seeds))} (evals pooled):\n")
        print(main_t)
    for sd, R in zip(seeds, per_seed):
        if not R:
            continue
        main_t, det_t = tables(R, boards, parked, cap80=cap80)
        if len(seeds) > 1:
            print(f"Seed {sd}:\n")
        print(main_t)
        det_all += det_t if not det_all else det_t.split("\n", 2)[2]
    print(ZONES_NOTE + "\n")
    print(PARKED_NOTE + "\n")
    if cap80 is not None:
        pooled = merge_seeds(per_seed) if len(seeds) > 1 else per_seed[0]
        print(cap80_table(pooled, boards, cap80))
        print(CAP80_NOTE + "\n")
    print(det_all)
    return 0


if __name__ == "__main__":
    sys.exit(main())
