"""Write (or check) the queue files that can follow the D-030 hiding screen, prepared before its results.

docs/experiments/2026-12-17-hiding-screen.md, "Decision rule" and "Next files (prepared before the results)":
the rule leads to at most one of these files, all at the recipe's 3M steps on fresh training seeds 9405 / 9406:

- ``s3m``: step 1 branch S (screen too short): UrbanMech and Hunchback x the four arms x two seeds.
- ``grace`` / ``fade``: step 4 chose that arm: it and ``ctl`` on the four cells x two seeds, plus the constant
  charge ``nc`` on the Trebuchet (two seeds).
- ``nc``: step 4 chose the constant charge: it and ``ctl`` on the four cells x two seeds.
- ``nc_grace``: the ``nc`` file plus ``grace`` on the four cells, added after the screen was read (grace missed
  step 2 by one game in 1,000); the dispatched file. Entry, "Confirmation file".

Branch N (moot) and step 5 (no arm) need no file. Every config is the screen's config of the cell and arm
(``hiding_screen_configs.arm_config``, the reply block of the screen's queue header) with only the length (3M),
the training seed and the run name changed; the fade's schedule keys are fractions of training and so scale with
the length as they stand. One config set (4 cells x 4 arms x 2 seeds) serves every file.

    hiding_next_configs.py              # write configs/hiding_next_1217/ + the queue files
    hiding_next_configs.py --check      # exit 1 unless the files on disk are what it would write
    hiding_next_configs.py --estimate   # lane-hours and wall time of each file (8 lanes, measured rates)
"""

from __future__ import annotations

import argparse
import heapq
import re
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import hiding_screen_configs as hs  # noqa: E402

OUT_DIR = "configs/hiding_next_1217"
TAG = "hs3m"
TOTAL_TIMESTEPS = 3_000_000
#: Fresh training seeds: 9401 / 9402 are the screen's (and every older Desert run's), 9403 is a Locust Desert
#: b6m run; 9404 is skipped so that no Locust Desert seed is adjacent to an older one. A confirmation on the
#: screen's own seeds would re-test the draws the arm was chosen on.
SEEDS = (9405, 9406)
CELLS = hs.CELLS  # longest first: Locust, Trebuchet, Hunchback, UrbanMech
ARMS = list(hs.ARMS)  # ctl, nc, grace, fade

#: branch -> (inbox name, [(cell, arm), ...] in queue order: longest cells first, the control beside its arm)
FILES = {
    "s3m": ("99zg-hiding-3m.yaml",
            [(c, a) for c in ("hbk", "urbie") for a in ARMS]),
    "grace": ("99zg-hiding-confirm-grace.yaml",
              [(c, a) for c in CELLS for a in (("ctl", "grace", "nc") if c == "treb" else ("ctl", "grace"))]),
    "fade": ("99zg-hiding-confirm-fade.yaml",
             [(c, a) for c in CELLS for a in (("ctl", "fade", "nc") if c == "treb" else ("ctl", "fade"))]),
    "nc": ("99zg-hiding-confirm-nc.yaml",
           [(c, a) for c in CELLS for a in ("ctl", "nc")]),
    "nc_grace": ("99zg-hiding-confirm-nc-grace.yaml",
                 [(c, a) for c in CELLS for a in ("ctl", "nc", "grace")]),
}
WHAT = {
    "s3m": "step 1 branch S: the two hiding cells x the four arms x two seeds",
    "grace": "step 4 chose grace: grace and ctl on the four cells x two seeds, plus nc on the Trebuchet",
    "fade": "step 4 chose fade: fade and ctl on the four cells x two seeds, plus nc on the Trebuchet",
    "nc": "step 4 chose nc: nc and ctl on the four cells x two seeds",
    "nc_grace": "step 4 chose nc; grace (missed step 2 by one game) as a secondary arm: four cells x two seeds",
}

#: Box wall hours per 1M steps of one run, start-up included, 8 lanes busy (measured on the screen's own runs,
#: b08f455, created_at -> ended_at of run.json: Locust 2.72-2.78, Trebuchet 1.60-1.76, Hunchback 1.21-1.27; the
#: charged arms within 3 % of ctl on those three cells; UrbanMech ctl 1.19, its charged arms 1.13-1.19, mean
#: 1.17: no charged-arm slowdown on this recipe, unlike the old nc01 / sb1202 ratio of 1.13 assumed before).
HOURS_PER_M = {"locust": (2.75, 2.75), "treb": (1.72, 1.72), "hbk": (1.25, 1.25), "urbie": (1.20, 1.17)}
STARTUP_H = 0.05
#: One 1,000-game eval, hours (the screen's: Locust ~9 min, the others ~3 min).
EVAL_H = {"locust": 9 / 60, "treb": 3.5 / 60, "hbk": 3 / 60, "urbie": 3 / 60}


def config(cell: str, arm: str, seed: int, reply: str) -> dict:
    cfg = hs.arm_config(cell, arm, 9401, reply)
    assert cfg == {**hs.arm_config(cell, arm, 9402, reply), "seed": 9401}, cell  # base seeds differ by seed only
    cfg["total_timesteps"] = TOTAL_TIMESTEPS
    cfg["seed"] = seed
    cfg["exp_name"] = f"cnn-mir-{cell}-desert-{arm}-{reply}-{TAG}"
    return cfg


def config_path(cell: str, arm: str, seed: int) -> str:
    return f"{OUT_DIR}/{cell}_{arm}_s{seed}.yaml"


def queue_path(branch: str) -> str:
    return f"configs/queue_hiding_next_1217_{branch}.yaml"


def screen_reply() -> str:
    """The reply block the screen ran with, from its queue file's header."""
    return re.search(r"--reply (\w+)", (ROOT / hs.QUEUE).read_text()).group(1)


def files(reply: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for cell in CELLS:
        for arm in ARMS:
            for seed in SEEDS:
                out[config_path(cell, arm, seed)] = yaml.safe_dump(config(cell, arm, seed, reply), sort_keys=False)
    for branch, (inbox, pairs) in FILES.items():
        runs = [{"name": f"{TAG}-{cell}-{arm}-s{seed - 9400}",
                 "config": config_path(cell, arm, seed),
                 "evals": {"seeds": [1, 2],
                           "label": f"hiding next 2026-12 {branch} | {hs.LABEL_UNIT[cell]} desert {arm} {reply} "
                                    f"| seed {seed}"}}
                for cell, arm in pairs for seed in SEEDS]
        head = (
            f"# D-030 next file '{branch}' (docs/experiments/2026-12-17-hiding-screen.md, \"Next files\"). "
            f"Inbox name {inbox}.\n"
            f"# Written by tools/analysis/hiding_next_configs.py (reply {reply}, as the screen): do not edit by hand.\n"
            f"# {WHAT[branch]}: {len(runs)} runs of {TOTAL_TIMESTEPS:,} steps on seeds "
            f"{SEEDS[0]} / {SEEDS[1]},\n"
            f"# each with 2 x 1000 greedy evals chained (eval seeds 1, 2): {3 * len(runs)} commands, "
            "longest cells first.\n")
        out[queue_path(branch)] = head + yaml.safe_dump({"runs": runs}, sort_keys=False, width=200)
    return out


def run_hours(cell: str, arm: str, scale: float = 1.0) -> float:
    per_m = HOURS_PER_M[cell][0 if arm == "ctl" else 1]
    return ((per_m - STARTUP_H) * TOTAL_TIMESTEPS / 1e6) * scale + STARTUP_H


def schedule(branch: str, scale: float = 1.0, lanes: int = 8) -> tuple[float, float]:
    """(wall h, lane-h) of a file: file order, a free lane takes a waiting eval before the next run."""
    train = [(c, run_hours(c, a, scale)) for c, a in FILES[branch][1] for _ in SEEDS]
    clock = lane_h = 0.0
    busy: list[tuple[float, str, str]] = []
    evals: list[str] = []
    i = 0
    while i < len(train) or evals or busy:
        while len(busy) < lanes and (evals or i < len(train)):
            if evals:
                c = evals.pop(0)
                d = EVAL_H[c] * scale
                kind = "eval"
            else:
                c, d = train[i]
                i += 1
                kind = "train"
            heapq.heappush(busy, (clock + d, c, kind))
            lane_h += d
        clock, c, kind = heapq.heappop(busy)
        if kind == "train":
            evals += [c, c]
    return clock, lane_h


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="compare with the files on disk, write nothing")
    ap.add_argument("--estimate", action="store_true", help="print each file's lane-hours and wall time")
    args = ap.parse_args(argv)
    if args.estimate:
        for branch in FILES:
            (w1, l1), (w2, l2) = schedule(branch), schedule(branch, 1.15)
            n = len(FILES[branch][1]) * len(SEEDS)
            print(f"{branch:6s} {n} runs + {2 * n} evals: {l1:.1f} lane-h, {w1:.1f} h wall "
                  f"(+15 %: {l2:.1f} lane-h, {w2:.1f} h)")
        return 0
    want = files(screen_reply())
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
    print(f"wrote {len(want) - len(FILES)} configs and {len(FILES)} queue files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
