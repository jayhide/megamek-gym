"""Write (or check) the D-035 queue file: the nc / grace tie-break on UrbanMech Desert at 3M.

docs/experiments/2026-12-18-urbie-hiding-tiebreak.md. Every config is the D-030 3M configuration
(``hiding_next_configs.config``: the cell's ``sb1202`` config + the new recipe + the known-reply block of the screen's
queue header, 3M steps) on fresh training seeds, with its own run-name tag so the close-out globs cannot pick up the
D-030 confirmation's runs. 8 runs fill the box's 8 lanes: ``ctl`` x 2 (the step-1 gate and the Δ baseline),
``nc`` x 3 and ``grace`` x 3 (the contrast the rule decides on needs no control).

    hiding_tiebreak_configs.py              # write configs/hiding_tiebreak_1218/ + the queue file
    hiding_tiebreak_configs.py --check      # exit 1 unless the files on disk are what it would write
    hiding_tiebreak_configs.py --estimate   # lane-hours and wall time (8 lanes)
"""

from __future__ import annotations

import argparse
import heapq
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import hiding_next_configs as hn  # noqa: E402

OUT_DIR = "configs/hiding_tiebreak_1218"
QUEUE = "configs/queue_hiding_tiebreak_1218.yaml"
INBOX = "99zi-hiding-tiebreak.yaml"
CELL = "urbie"
TAG = "tb1218"
#: Fresh seeds: 9401 / 9402 (screen, older Desert runs), 9403 (Locust b6m), 9405 / 9406 (D-030 3M) are taken.
RUNS = [("ctl", 9407), ("ctl", 9408),
        ("nc", 9407), ("nc", 9408), ("nc", 9409),
        ("grace", 9407), ("grace", 9408), ("grace", 9409)]

#: Box wall hours per 1M steps, 8 lanes busy: the D-030 3M UrbanMech runs at 1b7f6a9 (created -> ended of
#: run.json): ctl 1.17 / 1.20, nc and grace 1.07-1.20 (hiding_next_configs.HOURS_PER_M).
HOURS_PER_M = {"ctl": hn.HOURS_PER_M[CELL][0], "nc": hn.HOURS_PER_M[CELL][1], "grace": hn.HOURS_PER_M[CELL][1]}
EVAL_H = hn.EVAL_H[CELL]


def config(arm: str, seed: int, reply: str) -> dict:
    cfg = hn.config(CELL, arm, seed, reply)
    cfg["exp_name"] = cfg["exp_name"].replace(f"-{hn.TAG}", f"-{TAG}")
    return cfg


def config_path(arm: str, seed: int) -> str:
    return f"{OUT_DIR}/{CELL}_{arm}_s{seed}.yaml"


def files(reply: str) -> dict[str, str]:
    out: dict[str, str] = {}
    runs = []
    for arm, seed in RUNS:
        out[config_path(arm, seed)] = yaml.safe_dump(config(arm, seed, reply), sort_keys=False)
        runs.append({"name": f"{TAG}-{CELL}-{arm}-s{seed - 9400}",
                     "config": config_path(arm, seed),
                     "evals": {"seeds": [1, 2],
                               "label": f"hiding tie-break 2026-12 | UrbanMech desert {arm} {reply} | seed {seed}"}})
    head = (
        f"# D-035 nc / grace tie-break (docs/experiments/2026-12-18-urbie-hiding-tiebreak.md). Inbox name {INBOX}.\n"
        f"# Written by tools/analysis/hiding_tiebreak_configs.py (reply {reply}, as the D-030 files): do not edit by "
        "hand.\n"
        f"# UrbanMech Desert Mountain 2 mirror: ctl x 2, nc x 3, grace x 3 = {len(runs)} runs of "
        f"{hn.TOTAL_TIMESTEPS:,} steps,\n"
        f"# each with 2 x 1000 greedy evals chained (eval seeds 1, 2): {3 * len(runs)} commands.\n")
    out[QUEUE] = head + yaml.safe_dump({"runs": runs}, sort_keys=False, width=200)
    return out


def schedule(scale: float = 1.0, lanes: int = 8) -> tuple[float, float]:
    """(wall h, lane-h): file order, a free lane takes a waiting eval before the next run."""
    train = [(HOURS_PER_M[a] - hn.STARTUP_H) * hn.TOTAL_TIMESTEPS / 1e6 * scale + hn.STARTUP_H for a, _ in RUNS]
    clock = lane_h = 0.0
    busy: list[tuple[float, str]] = []
    evals = i = 0
    while i < len(train) or evals or busy:
        while len(busy) < lanes and (evals or i < len(train)):
            if evals:
                evals -= 1
                d, kind = EVAL_H * scale, "eval"
            else:
                d, kind = train[i], "train"
                i += 1
            heapq.heappush(busy, (clock + d, kind))
            lane_h += d
        clock, kind = heapq.heappop(busy)
        if kind == "train":
            evals += 2
    return clock, lane_h


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="compare with the files on disk, write nothing")
    ap.add_argument("--estimate", action="store_true", help="print the file's lane-hours and wall time")
    args = ap.parse_args(argv)
    if args.estimate:
        for scale in (1.0, 1.15):
            wall, lane_h = schedule(scale)
            print(f"x{scale:.2f}: {len(RUNS)} runs + {2 * len(RUNS)} evals: {lane_h:.1f} lane-h, {wall:.1f} h wall")
        return 0
    want = files(hn.screen_reply())
    if args.check:
        bad = [p for p, text in want.items() if not (ROOT / p).exists() or (ROOT / p).read_text() != text]
        extra = sorted(str(p.relative_to(ROOT)) for p in (ROOT / OUT_DIR).glob("*.yaml")
                       if str(p.relative_to(ROOT)) not in want)
        for p in bad + extra:
            print(f"differs: {p}")
        return 1 if bad or extra else 0
    (ROOT / OUT_DIR).mkdir(parents=True, exist_ok=True)
    for p in (ROOT / OUT_DIR).glob("*.yaml"):
        if str(p.relative_to(ROOT)) not in want:
            p.unlink()
    for p, text in want.items():
        (ROOT / p).write_text(text)
    print(f"wrote {len(want) - 1} configs and {QUEUE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
