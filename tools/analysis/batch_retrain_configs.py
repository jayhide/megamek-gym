"""Write (or check) the batch scoreboard retrain's configs and queue file(s) (D-036).

docs/experiments/2026-12-18-batch-retrain.md. Every standing scoreboard cell of BASELINES.md, retrained once on the
upstream-MegaMek sim with the recipe decided 2026-12-16 / 2026-12-18 (``RECIPE``): six mirrors x Woodland, Desert
Mountain 2, Grasslands N/S and E/W, BattleForce 2 and Downtown at seeds 9401 / 9402, plus Preta vs Hunchback and
its reverse at seeds 9501-9503; 3M steps, 2 x 1000 greedy evals chained per run (eval seeds 1, 2). Every config is
its cell's last scoreboard config (``base_path``) with the recipe keys set, the retired keys dropped and the run name
``...-br1218``.

The two recipe choices still open are one switch each, applied to every config:

- ``--penalty none | nc | grace`` (default ``grace``): the no-contact charge D-035's rule picks
  (docs/experiments/2026-12-18-urbie-hiding-tiebreak.md); the keys are D-030's arms (``hiding_screen_configs.ARMS``).
- ``--planes none | us | dm | both`` (default ``none``): the D-010 observation blocks its rule adopts
  (docs/experiments/2026-12-17-unit-state-block.md; ``unit_state_configs.ARMS``).

``--split none | board | ew | seed`` (default ``none``) writes one queue file or two (part a, then part b; entry,
"Box time"): ``board`` = the 16x17 boards, then both Grasslands layouts; ``ew`` = all but Grasslands E/W, then E/W;
``seed`` = each cell's first seed, then the rest. The choices are recorded in the queue header, and ``--check`` reads them back from it.

``--d038`` adds D-038's two runs (docs/experiments/2026-12-17-unit-state-block.md): the UrbanMech Woodland configs of
seeds 9401 / 9402 with ``unit_state_channels`` on and the run name ``...-br1218us`` (``survey_table.py --suffix
br1218`` does not read them), in ``d038/`` beside the retrain's configs, queued in the first file right after the
retrain's own UrbanMech Woodland runs; the retrain's two are their control.

    batch_retrain_configs.py                                   # grace, no planes, one queue file
    batch_retrain_configs.py --penalty nc --planes us --split board
    batch_retrain_configs.py --penalty grace --planes none --split board --d038
    batch_retrain_configs.py --check                           # exit 1 unless the files on disk are what the
                                                               #   header's choices would write
    batch_retrain_configs.py --estimate [--split ...]          # lane-hours and wall time on 8 lanes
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
import unit_state_configs as usc  # noqa: E402

from megamek_gym.config import RETIRED_KEYS  # noqa: E402

OUT_DIR = "configs/batch_retrain_1218"
QUEUE_STEM = "configs/queue_batch_retrain_1218"
TAG = "br1218"
TOTAL_TIMESTEPS = 3_000_000

#: The recipe (STATE.md "Retrain recipe"; DECISIONS.md 2026-12-16 / 2026-12-18). Keys whose default already is the
#: recipe's value are written anyway, so the config states the recipe and a later default change cannot move it.
RECIPE = {
    "total_timesteps": TOTAL_TIMESTEPS,
    "ent_coef_end": 0.005,                 # linear entropy anneal from ent_coef 0.05
    "enemy_reach_channels": True,          # needed by the known-reply block
    "known_reply_channels": True,          # known reply, zero fill (user 2026-12-18: in, kept as a flag)
    "known_reply_fill": "zero",
    "obs_divided_java": True,              # T-023: Java's side of a divided line (observation + Cover gate)
    "water_cover_channel": True,           # T-683: depth-1 water leg cover as an input plane
    "auto_wake_pilot": False,              # T-361: off (the base configs pin it true)
    "exclude_passive_opponent_starts": True,
    "cover_requires_los": True,
}
PENALTY = {"none": {}, "nc": hs.ARMS["nc"], "grace": hs.ARMS["grace"]}
PLANES = {"none": usc.ARMS["ctl"], "us": usc.ARMS["us"], "dm": usc.ARMS["dm"], "both": usc.ARMS["both"]}
DEFAULTS = {"penalty": "grace", "planes": "none", "split": "none"}
#: D-038: (cell, board, seeds, plane switch, run-name tag); its control is the retrain's own run of the cell
D038 = ("urbie", "woodland", (9401, 9402), "us", "br1218us")
D038_DIR = f"{OUT_DIR}/d038"

UNITS = {"locust": "Locust", "jenner": "Jenner", "preta": "Preta", "treb": "Trebuchet", "hbk": "Hunchback",
         "urbie": "UrbanMech"}
BOARDS = {"woodland": "Map Set 6/16x17 Woodland", "desert": "Map Set 3/16x17 Desert Mountain 2",
          "grass": "Grasslands BattleMats/32x17 Grasslands C BattleMat",
          "grassew": "Grasslands BattleMats/32x17 Grasslands C BattleMat",
          "bf2": "Map Set 6/16x17 BattleForce 2", "downtown": "Map Set 6/16x17 City (Downtown)"}
#: The asymmetric pairings (Woodland): name -> (rl cell, opponent cell, base config stem per seed)
ASYM = {"preta-hb": "configs/pred_reply_pr1201/reach_s{i}.yaml",
        "hb-preta": "configs/open_board_retrain_1202/hb_preta_reach_s{i}.yaml"}
MIRROR_SEEDS = (9401, 9402)
ASYM_SEEDS = (9501, 9502, 9503)
#: queue files of each split: (suffix, inbox name) of part a, part b
INBOX = {"none": [("", "99zj-batch-retrain.yaml")],
         "board": [("_a", "99zj-batch-retrain-a.yaml"), ("_b", "99zk-batch-retrain-b.yaml")],
         "ew": [("_a", "99zj-batch-retrain-a.yaml"), ("_b", "99zk-batch-retrain-b.yaml")],
         "seed": [("_a", "99zj-batch-retrain-a.yaml"), ("_b", "99zk-batch-retrain-b.yaml")]}


def base_path(cell: str, board: str, seed: int) -> str:
    """The cell's last scoreboard config: sb1202 (open boards), sb1130 (BattleForce 2), sb1125 (Downtown)."""
    if cell in ASYM:
        return ASYM[cell].format(i=seed - 9500)
    suffix = "" if seed == 9401 else f"_s{seed}"
    if board == "bf2":
        return f"configs/bf2_retrain/{cell}_bf2{suffix}.yaml"
    if board == "downtown":
        p = f"configs/scoreboard_retrain/{cell}_downtown{suffix}.yaml"
        return p if (ROOT / p).exists() else f"configs/scoreboard_retrain/{cell}_downtown.yaml"
    return f"configs/open_board_retrain_1202/{cell}_{board}{suffix}.yaml"


def cells() -> list[tuple[str, str, int]]:
    """(cell, board, seed) of every run, in no particular order."""
    out = [(c, b, s) for c in UNITS for b in BOARDS for s in MIRROR_SEEDS]
    out += [(c, "woodland", s) for c in ASYM for s in ASYM_SEEDS]
    return out


def exp_name(cell: str, board: str) -> str:
    return f"cnn-{cell}-{TAG}" if cell in ASYM else f"cnn-mir-{cell}-{board}-{TAG}"


def config(cell: str, board: str, seed: int, penalty: str, planes: str) -> dict:
    cfg = yaml.safe_load((ROOT / base_path(cell, board, seed)).read_text())
    assert cfg["board"] == BOARDS[board], (cell, board, cfg["board"])
    for k in RETIRED_KEYS:
        cfg.pop(k, None)
    cfg["seed"] = seed
    cfg["exp_name"] = exp_name(cell, board)
    cfg.update(RECIPE)
    cfg.update(PENALTY[penalty])
    cfg.update(PLANES[planes])
    return cfg


def config_path(cell: str, board: str, seed: int) -> str:
    return f"{OUT_DIR}/{cell}_{board}_s{seed}.yaml"


def d038_runs() -> list[tuple[str, str, int]]:
    cell, board, seeds, _, _ = D038
    return [(cell, board, s) for s in seeds]


def d038_config(seed: int, penalty: str) -> dict:
    """The retrain's UrbanMech Woodland config of ``seed`` (its planes ``none``) with D-038's planes and run name."""
    cell, board, _, planes, tag = D038
    cfg = config(cell, board, seed, penalty, "none")
    cfg.update(PLANES[planes])
    cfg["exp_name"] = f"cnn-mir-{cell}-{board}-{tag}"
    return cfg


def d038_path(seed: int) -> str:
    return f"{D038_DIR}/{D038[0]}_{D038[1]}_s{seed}.yaml"


# --- box time ------------------------------------------------------------------------------------------------------
#: Box wall hours per 1M steps, 8 lanes busy, start-up included, on the new sim with known reply (zero fill),
#: measured (created_at -> ended_at of run.json, box runs of 2026-12-16 .. 18):
MEASURED = {
    ("locust", "desert"): 2.62,    # D-030 3M, 6 runs 2.58-2.65
    ("locust", "woodland"): 3.07,  # D-028 kzero 3M, 3.06 / 3.08
    ("jenner", "woodland"): 4.89,  # D-010 us1217 1M, 8 runs 4.81-4.96 (all 8 lanes Jenner)
    ("preta", "woodland"): 2.41,   # D-028 kzero 3M, 2.38 / 2.44
    ("treb", "desert"): 1.72,      # D-030 / D-010 1M, 16 runs 1.60-1.79 (3M: 1.56-2.24)
    ("hbk", "woodland"): 1.35,     # D-010 us1217 1M, 8 runs 1.26-1.40
    ("hbk", "desert"): 1.30,       # D-030 3M + D-028 kzero, 8 runs 1.17-1.40
    ("urbie", "desert"): 1.13,     # D-030 3M, 8 runs 1.04-1.20
}
#: The cell's last scoreboard runs, h per 1M (two-seed mean): sb1202 open boards, sb1130 BattleForce 2; Downtown
#: sb1125 scaled by the unit's sb1202 / sb1125 Woodland ratio (the Jenner and Locust were ~1.7x slower in sb1125).
PRECEDENT = {
    "locust": {"woodland": 2.19, "desert": 1.36, "grass": 3.16, "grassew": 3.20, "bf2": 2.25, "downtown": 1.52},
    "jenner": {"woodland": 1.69, "desert": 1.47, "grass": 2.72, "grassew": 3.02, "bf2": 2.07, "downtown": 1.52},
    "preta": {"woodland": 1.34, "desert": 1.22, "grass": 2.30, "grassew": 2.61, "bf2": 1.69, "downtown": 0.82},
    "treb": {"woodland": 1.22, "desert": 1.14, "grass": 2.42, "grassew": 2.47, "bf2": 1.74, "downtown": 0.97},
    "hbk": {"woodland": 1.03, "desert": 1.06, "grass": 2.12, "grassew": 2.51, "bf2": 0.98, "downtown": 1.51},
    "urbie": {"woodland": 0.74, "desert": 0.74, "grass": 2.21, "grassew": 2.39, "bf2": 0.93, "downtown": 0.74},
    "preta-hb": {"woodland": 1.61}, "hb-preta": {"woodland": 1.17},
}
#: the unit's new-sim + known-reply factor where a cell is not measured: mean of measured / precedent over the
#: unit's measured cells (Locust 1.93 / 1.40, Jenner 2.89, Preta 1.80, Trebuchet 1.51, Hunchback 1.31 / 1.23,
#: UrbanMech 1.53); the asymmetric pairings take the Preta's.
UNIT_OF = {"preta-hb": "preta", "hb-preta": "preta"}
#: the recipe's extra planes over the measured runs (water cover; grace's counter; D-010's blocks):
#: tests/test_unit_state_block.py bounds the env side at 15 %, the box runs measured 0-5 %
PLANE_FACTOR = {"none": 1.0, "us": 1.05, "dm": 1.05, "both": 1.08}
STARTUP_H = 0.05
#: Estimate, not measured on the box: the fire-plan sharing merged at ee1fadeb cut the Jenner's known-on env step by
#: 21 % (docs/experiments/2026-12-18-jenner-known-reply-cost.md, workstation timing); with the trainer's share
#: unchanged that entry puts the Jenner's 4.9 box h per 1M at ~4.0, applied to every Jenner cell
SPEEDUP = {"jenner": 4.0 / 4.89}
#: one 1,000-game greedy eval, hours per (h per 1M of training): Locust Desert ~9 min at 2.6, UrbanMech ~3 min at 1.1
EVAL_PER_RATE = 0.055


def unit_factor(cell: str) -> float:
    u = UNIT_OF.get(cell, cell)
    r = [MEASURED[k] / PRECEDENT[u][k[1]] for k in MEASURED if k[0] == u]
    return sum(r) / len(r)


def rate(cell: str, board: str) -> float:
    if (cell, board) in MEASURED:
        return MEASURED[(cell, board)] * SPEEDUP.get(cell, 1.0)
    return PRECEDENT[cell][board] * unit_factor(cell) * SPEEDUP.get(cell, 1.0)


def run_hours(cell: str, board: str, planes: str = "none", scale: float = 1.0) -> float:
    return (rate(cell, board) * PLANE_FACTOR[planes] - STARTUP_H) * TOTAL_TIMESTEPS / 1e6 * scale + STARTUP_H


def eval_hours(cell: str, board: str, scale: float = 1.0) -> float:
    return rate(cell, board) * EVAL_PER_RATE * scale


def ordered(planes: str = "none") -> list[tuple[str, str, int]]:
    """Every run, longest first (ties: the cell's seeds together)."""
    return sorted(cells(), key=lambda r: (-round(run_hours(r[0], r[1], planes), 3), r[0], r[1], r[2]))


def parts(split: str, planes: str = "none", d038: bool = False) -> list[list[tuple]]:
    """The runs of each queue file; with ``d038`` its runs, as (cell, board, seed, planes), go into the first file
    right after the retrain's own runs of the cell."""
    runs = ordered(planes)
    if split == "none":
        out = [runs]
    else:
        if split == "board":  # a: every 16x17 board; b: the two Grasslands layouts
            a = [r for r in runs if not r[1].startswith("grass")]
        elif split == "ew":  # a: everything but Grasslands E/W; b: the E/W layout (can be dropped)
            a = [r for r in runs if r[1] != "grassew"]
        else:  # seed: a: each cell's first seed (9401 / 9501); b: the rest
            a = [r for r in runs if r[2] in (9401, 9501)]
        out = [a, [r for r in runs if r not in a]]
    if d038:
        first = out[0]
        at = max(k for k, r in enumerate(first) if r[:2] == D038[:2]) + 1
        out[0] = first[:at] + [r + (D038[3],) for r in d038_runs()] + first[at:]
    return out


def schedule(runs: list[tuple[str, str, int]], planes: str = "none", scale: float = 1.0,
             lanes: int = 8) -> tuple[float, float]:
    """(wall h, lane-h) of one queue file: file order, a free lane takes a waiting eval before the next run."""
    clock = lane_h = 0.0
    busy: list[tuple[float, int, tuple]] = []
    evals: list[tuple] = []
    i = n = 0
    while i < len(runs) or evals or busy:
        while len(busy) < lanes and (evals or i < len(runs)):
            if evals:
                r = evals.pop(0)
                d, kind = eval_hours(r[0], r[1], scale), None
            else:
                r = runs[i]
                i += 1
                d, kind = run_hours(r[0], r[1], r[3] if len(r) > 3 else planes, scale), r
            n += 1
            heapq.heappush(busy, (clock + d, n, kind))
            lane_h += d
        clock, _, kind = heapq.heappop(busy)
        if kind is not None:
            evals += [kind, kind]
    return clock, lane_h


# --- files ---------------------------------------------------------------------------------------------------------
def queue_paths(split: str) -> list[tuple[str, str]]:
    return [(f"{QUEUE_STEM}{sfx}.yaml", inbox) for sfx, inbox in INBOX[split]]


def label(cell: str, board: str, seed: int) -> str:
    who = {"preta-hb": "Preta vs Hunchback", "hb-preta": "Hunchback vs Preta"}.get(cell, UNITS.get(cell))
    return f"batch retrain 2026-12 | {who} {board} | seed {seed}"


def entry(run: tuple) -> dict:
    cell, board, seed = run[:3]
    if len(run) > 3:  # D-038
        return {"name": f"d038-{cell}-{board}-{D038[3]}-s{seed % 100}", "config": d038_path(seed),
                "evals": {"seeds": [1, 2], "label": f"D-038 unit-state planes | UrbanMech {board} | seed {seed}"}}
    return {"name": f"br-{cell}-{board}-s{seed % 100}" if cell not in ASYM else f"br-{cell}-s{seed % 100}",
            "config": config_path(cell, board, seed),
            "evals": {"seeds": [1, 2], "label": label(cell, board, seed)}}


def files(penalty: str, planes: str, split: str, d038: bool = False) -> dict[str, str]:
    out: dict[str, str] = {}
    for cell, board, seed in cells():
        out[config_path(cell, board, seed)] = yaml.safe_dump(config(cell, board, seed, penalty, planes),
                                                             sort_keys=False)
    if d038:
        for _, _, seed in d038_runs():
            out[d038_path(seed)] = yaml.safe_dump(d038_config(seed, penalty), sort_keys=False)
    split_parts = parts(split, planes, d038)
    flag = " --d038" if d038 else ""
    for k, ((path, inbox), runs) in enumerate(zip(queue_paths(split), split_parts)):
        entries = [entry(r) for r in runs]
        wall, lane_h = schedule(runs, planes)
        part = "" if split == "none" else f" Part {'ab'[k]} of split '{split}'."
        n038 = sum(len(r) > 3 for r in runs)
        d038_line = (f"# Includes D-038's {n038} UrbanMech Woodland unit-state runs (run name ...-br1218us) right after "
                     f"the retrain's own UrbanMech Woodland runs.\n" if n038 else "")
        head = (
            f"# Batch scoreboard retrain (D-036, docs/experiments/2026-12-18-batch-retrain.md). Inbox name {inbox}.{part}\n"
            f"# Written by tools/analysis/batch_retrain_configs.py --penalty {penalty} --planes {planes} "
            f"--split {split}{flag}: do not edit by hand.\n"
            f"{d038_line}"
            f"# {len(entries)} runs of {TOTAL_TIMESTEPS:,} steps, longest first, each with 2 x 1000 greedy evals "
            f"chained (eval seeds 1, 2): {3 * len(entries)} commands.\n"
            f"# Estimate (8 lanes, measured rates; the Jenner's with the estimated T-1070 speed-up): {lane_h:.0f} "
            f"lane-h, {wall:.0f} h wall (+15 %: {schedule(runs, planes, 1.15)[0]:.0f} h).\n")
        out[path] = head + yaml.safe_dump({"runs": entries}, sort_keys=False, width=200)
    return out


def header_choices() -> dict:
    """The choices named in the header of the queue file(s) on disk (the defaults if there is none); ``d038`` is
    whether the header names ``--d038``."""
    for p in sorted((ROOT / "configs").glob(Path(QUEUE_STEM).name + "*.yaml")):
        m = re.search(r"--penalty (\w+) --planes (\w+) --split (\w+)( --d038)?", p.read_text())
        if m:
            return dict(zip(("penalty", "planes", "split"), m.groups()[:3]), d038=bool(m[4]))
    return dict(DEFAULTS, d038=False)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--penalty", choices=sorted(PENALTY), help=f"no-contact charge (default {DEFAULTS['penalty']})")
    ap.add_argument("--planes", choices=sorted(PLANES), help=f"D-010 blocks (default {DEFAULTS['planes']})")
    ap.add_argument("--split", choices=sorted(INBOX), help=f"queue files (default {DEFAULTS['split']})")
    ap.add_argument("--check", action="store_true",
                    help="compare with the files on disk (choices from their header unless given), write nothing")
    ap.add_argument("--d038", action="store_true",
                    help="add D-038's two UrbanMech Woodland unit-state runs (with --check: also if the header names it)")
    ap.add_argument("--estimate", action="store_true", help="print lane-hours and wall time per queue file")
    args = ap.parse_args(argv)
    base = header_choices() if args.check else dict(DEFAULTS, d038=False)
    ch = {k: getattr(args, k) or base[k] for k in DEFAULTS}
    d038 = args.d038 or base["d038"]
    if args.estimate:
        for sp in ([ch["split"]] if args.split else list(INBOX)):
            for (path, _), runs in zip(queue_paths(sp), parts(sp, ch["planes"], d038)):
                (w1, l1), (w2, l2) = schedule(runs, ch["planes"]), schedule(runs, ch["planes"], 1.15)
                print(f"split {sp:5s} {Path(path).name:38s} {len(runs):2d} runs + {2 * len(runs):3d} evals: "
                      f"{l1:6.1f} lane-h, {w1:5.1f} h wall (+15 %: {l2:6.1f} lane-h, {w2:5.1f} h)")
        return 0
    want = files(ch["penalty"], ch["planes"], ch["split"], d038)
    queues = sorted((ROOT / "configs").glob(Path(QUEUE_STEM).name + "*.yaml"))
    present = list((ROOT / OUT_DIR).glob("*.yaml")) + list((ROOT / D038_DIR).glob("*.yaml")) + queues
    if args.check:
        bad = [p for p, text in want.items() if not (ROOT / p).exists() or (ROOT / p).read_text() != text]
        extra = sorted(str(p.relative_to(ROOT)) for p in present if str(p.relative_to(ROOT)) not in want)
        for p in bad + extra:
            print(f"differs: {p}")
        return 1 if bad or extra else 0
    (ROOT / OUT_DIR).mkdir(parents=True, exist_ok=True)
    if d038:
        (ROOT / D038_DIR).mkdir(parents=True, exist_ok=True)
    for p in present:
        if str(p.relative_to(ROOT)) not in want:
            p.unlink()
    for p, text in want.items():
        (ROOT / p).write_text(text)
    n_q = len(queue_paths(ch["split"]))
    print(f"wrote {len(want) - n_q} configs and {n_q} queue file(s): penalty {ch['penalty']}, planes {ch['planes']}, "
          f"split {ch['split']}{', D-038 runs' if d038 else ''}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
