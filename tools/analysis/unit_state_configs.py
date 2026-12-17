"""Write (or check) the D-010 / D-011 unit-state configs and queue file.

docs/experiments/2026-12-17-unit-state-block.md: a 2 x 2 factorial of the two opt-in observation
blocks (``unit_state_channels`` x ``dest_move_channels``: ctl / us / dm / both) on four mirrors x
two seeds, every config = the cell's ``sb1202`` config (configs/open_board_retrain_1202/
<cell>_<board>[_s9402].yaml) plus the retrain recipe as D-030 ran it (entropy anneal
``ent_coef_end`` 0.005, the known-reply block with zero fill), the screen's length and the arm's
keys.

The no-contact charge D-030's 3M confirmation may add to the recipe (``--no-contact``): ``none``
(default), ``nc`` or ``grace``, D-030's arm keys (``hiding_screen_configs.ARMS``), added to every arm
of every cell; the tag is part of every run name and is named in the queue file's header.

    unit_state_configs.py                     # write configs/unit_state_1217/ + the queue file
    unit_state_configs.py --no-contact grace  # the same with D-030's grace charge in every arm
    unit_state_configs.py --check             # exit 1 unless the files on disk are what this writes
                                              #   (for the --no-contact named in the queue header)
    unit_state_configs.py --estimate          # lane-hours and wall time on 8 lanes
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

BASE_DIR = "configs/open_board_retrain_1202"
OUT_DIR = "configs/unit_state_1217"
QUEUE = "configs/queue_unit_state_1217.yaml"
TAG = "us1217"
TOTAL_TIMESTEPS = 1_000_000

RECIPE = {"ent_coef_end": 0.005, "total_timesteps": TOTAL_TIMESTEPS,
          "known_reply_channels": True, "known_reply_fill": "zero"}
ARMS = {
    "ctl": {},
    "us": {"unit_state_channels": True},
    "dm": {"dest_move_channels": True},
    "both": {"unit_state_channels": True, "dest_move_channels": True},
}
#: the recipe's no-contact charge: none, or one of D-030's arms (one definition: hiding_screen_configs)
NO_CONTACT = {"none": {}, "nc": hs.ARMS["nc"], "grace": hs.ARMS["grace"]}
#: (cell, board file tag, board name) longest runs first (box hours per 1M steps below)
CELLS = [("jenner", "woodland"), ("treb", "desert"), ("hbk", "woodland"), ("urbie", "woodland")]
BOARDS = {"woodland": "Map Set 6/16x17 Woodland", "desert": "Map Set 3/16x17 Desert Mountain 2"}
SEEDS = {9401: "", 9402: "_s9402"}
LABEL_UNIT = {"jenner": "Jenner", "treb": "Trebuchet", "hbk": "Hunchback", "urbie": "UrbanMech"}

#: Box wall hours per 1M steps, 8 lanes busy, start-up included. Trebuchet Desert measured (D-030's
#: screen on b08f455, ctl kzero 1M: 1.60 / 1.70). The Woodland cells are the sb1202 3M hours / 3 x the
#: new-Princess + known-reply factor D-030 measured on Desert for the same unit (Hunchback 1.18,
#: UrbanMech 1.62) or, for the Jenner (no Desert reading), the four-unit mean 1.58:
#: Jenner 5.06 / 3 x 1.58, Hunchback 3.09 / 3 x 1.18, UrbanMech 2.23 / 3 x 1.62.
HOURS_PER_M = {"jenner": 2.66, "treb": 1.72, "hbk": 1.22, "urbie": 1.20}
#: the arms' own slowdown (both blocks: +18 input planes; tests/test_unit_state_block.py::test_speed_cost
#: bounds the env side at 15 %, measured 0-10 %; the network update +0-5 %)
ARM_FACTOR = {"ctl": 1.0, "us": 1.05, "dm": 1.05, "both": 1.08}
STARTUP_H = 0.05
EVAL_H = {"jenner": 6 / 60, "treb": 3.5 / 60, "hbk": 3 / 60, "urbie": 3 / 60}


def base_config(cell: str, board: str, seed: int) -> dict:
    return yaml.safe_load((ROOT / BASE_DIR / f"{cell}_{board}{SEEDS[seed]}.yaml").read_text())


def arm_config(cell: str, board: str, arm: str, seed: int, no_contact: str = "none") -> dict:
    cfg = base_config(cell, board, seed)
    assert cfg["seed"] == seed and cfg["board"] == BOARDS[board], (cell, board, seed)
    assert cfg.get("enemy_reach_channels") is True, cell
    cfg.update(RECIPE)
    cfg.update(NO_CONTACT[no_contact])
    cfg.update(ARMS[arm])
    nc_tag = "" if no_contact == "none" else f"-{no_contact}"
    cfg["exp_name"] = f"cnn-mir-{cell}-{board}-{arm}-kzero{nc_tag}-{TAG}"
    return cfg


def config_path(cell: str, arm: str, seed: int) -> str:
    return f"{OUT_DIR}/{cell}_{arm}{SEEDS[seed]}.yaml"


def files(no_contact: str = "none") -> dict[str, str]:
    """Relative path -> file text for every config and the queue file."""
    out: dict[str, str] = {}
    runs = []
    for cell, board in CELLS:
        for arm in ARMS:
            for seed in SEEDS:
                path = config_path(cell, arm, seed)
                out[path] = yaml.safe_dump(arm_config(cell, board, arm, seed, no_contact), sort_keys=False)
                nc_tag = "" if no_contact == "none" else f"-{no_contact}"
                runs.append({
                    "name": f"{TAG}{nc_tag}-{cell}-{arm}-s{seed - 9400}",
                    "config": path,
                    "evals": {"seeds": [1, 2],
                              "label": f"unit state 2026-12 | {LABEL_UNIT[cell]} {board} {arm} kzero"
                                       f"{'' if no_contact == 'none' else ' ' + no_contact} | seed {seed}"},
                })
    head = (
        "# D-010 / D-011 unit-state factorial (docs/experiments/2026-12-17-unit-state-block.md). "
        "Inbox name 99zh-unit-state.yaml.\n"
        f"# Written by tools/analysis/unit_state_configs.py --no-contact {no_contact}: do not edit by hand.\n"
        f"# {len(CELLS)} mirrors x {len(ARMS)} arms ({', '.join(ARMS)}) x seeds 9401 / 9402 = "
        f"{len(runs)} runs of {TOTAL_TIMESTEPS:,} steps,\n"
        f"# each with 2 x 1000 greedy evals chained (eval seeds 1, 2): {3 * len(runs)} commands, "
        "longest cells first.\n")
    out[QUEUE] = head + yaml.safe_dump({"runs": runs}, sort_keys=False, width=200)
    return out


def estimate(lanes: int = 8) -> tuple[float, float]:
    """(lane-hours, wall hours): file order onto the first free lane, a run's two evals into the
    next free lanes when it ends (train_queue's chained evals go first)."""
    jobs = [(cell, arm) for cell, _ in CELLS for arm in ARMS for _ in SEEDS]
    free = [0.0] * lanes
    heapq.heapify(free)
    pending_evals: list[tuple[float, float]] = []   # (ready time, duration)
    total = 0.0
    end = 0.0
    queue = list(jobs)
    while queue or pending_evals:
        t = heapq.heappop(free)
        ready = [e for e in pending_evals if e[0] <= t]
        if ready:
            e = min(ready)
            pending_evals.remove(e)
            dur = e[1]
        elif queue:
            cell, arm = queue.pop(0)
            dur = STARTUP_H + HOURS_PER_M[cell] * TOTAL_TIMESTEPS / 1e6 * ARM_FACTOR[arm]
            pending_evals += [(t + dur, EVAL_H[cell])] * 2
        else:
            e = min(pending_evals)
            pending_evals.remove(e)
            t = max(t, e[0])
            dur = e[1]
        total += dur
        end = max(end, t + dur)
        heapq.heappush(free, t + dur)
    return total, end


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-contact", choices=sorted(NO_CONTACT), default=None,
                    help="the recipe's no-contact charge in every arm (default none; with --check: the "
                         "queue header's)")
    ap.add_argument("--check", action="store_true", help="compare with the files on disk, write nothing")
    ap.add_argument("--estimate", action="store_true", help="print lane-hours and wall time (8 lanes)")
    args = ap.parse_args(argv)
    if args.estimate:
        lh, wall = estimate()
        print(f"{lh:.1f} lane-h, {wall:.1f} h wall on 8 lanes")
        return 0
    no_contact = args.no_contact
    if no_contact is None:
        no_contact = "none"
        if args.check and (ROOT / QUEUE).exists():
            m = re.search(r"--no-contact (\w+)", (ROOT / QUEUE).read_text())
            no_contact = m.group(1) if m else "none"
    want = files(no_contact)
    if args.check:
        bad = [p for p, text in want.items()
               if not (ROOT / p).exists() or (ROOT / p).read_text() != text]
        extra = sorted(str(p.relative_to(ROOT)) for p in (ROOT / OUT_DIR).glob("*.yaml")
                       if str(p.relative_to(ROOT)) not in want)
        for p in bad + extra:
            print(f"differs: {p}")
        return 1 if bad or extra else 0
    (ROOT / OUT_DIR).mkdir(parents=True, exist_ok=True)
    for p, text in want.items():
        (ROOT / p).write_text(text)
    print(f"wrote {len(want) - 1} configs and {QUEUE} (no-contact {no_contact})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
