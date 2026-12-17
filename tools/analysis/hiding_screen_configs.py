"""Write (or check) the D-030 hiding-screen configs and queue file.

docs/experiments/2026-12-17-hiding-screen.md: four arms (no charge / constant no-contact cost /
the cost with a grace period and its contact-counter input / the cost faded out on its own
schedule) x four Desert Mountain 2 mirrors x two seeds, every config = the cell's ``sb1202`` config
(configs/open_board_retrain_1202/<cell>_desert[_s9402].yaml) plus the new recipe (entropy anneal
``ent_coef_end`` 0.005; the reply block), the screen's length and the arm's keys.

Whether the known-reply block is in the base recipe waits on D-028: ``--reply kzero`` (default,
``known_reply_channels`` + zero fill) or ``--reply reach`` (reach channels only) switches it in
every arm at once; the reply tag is part of every run name.

    hiding_screen_configs.py                 # write configs/hiding_screen_1217/ + the queue file (kzero)
    hiding_screen_configs.py --reply reach   # the same without the known-reply block
    hiding_screen_configs.py --check         # exit 1 unless the files on disk are what --reply would write
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

BASE_DIR = "configs/open_board_retrain_1202"
OUT_DIR = "configs/hiding_screen_1217"
QUEUE = "configs/queue_hiding_screen_1217.yaml"
TAG = "hs1217"

#: The screen's length (entry "Run length"): every arm runs its own full schedules over it.
TOTAL_TIMESTEPS = 1_000_000
#: The dose of every charged arm (nc01: solved both hiding cells at 3M, entry "Arms").
COST = 0.1
#: Grace: rounds 1-2 of a spell out of contact free, round 3 on charged (the pre-reading's B2 "k = 3").
GRACE = 2
#: Fade: full weight to 20 % of training, linear to 0 at 50 %, nothing after.
FADE = (0.2, 0.5)

RECIPE = {"ent_coef_end": 0.005, "total_timesteps": TOTAL_TIMESTEPS}
REPLY = {"kzero": {"known_reply_channels": True, "known_reply_fill": "zero"},
         "reach": {}}
ARMS = {
    "ctl": {},
    "nc": {"no_contact_cost": COST},
    "grace": {"no_contact_cost": COST, "no_contact_grace": GRACE, "contact_counter_channel": True},
    "fade": {"no_contact_cost": COST, "no_contact_fade_start": FADE[0], "no_contact_fade_end": FADE[1]},
}
#: Longest runs first (box hours per 1M steps, entry "Cost"): Locust, Trebuchet, Hunchback, UrbanMech.
CELLS = ["locust", "treb", "hbk", "urbie"]
SEEDS = {9401: "", 9402: "_s9402"}
LABEL_UNIT = {"locust": "Locust", "treb": "Trebuchet", "hbk": "Hunchback", "urbie": "UrbanMech"}


def base_config(cell: str, seed: int) -> dict:
    return yaml.safe_load((ROOT / BASE_DIR / f"{cell}_desert{SEEDS[seed]}.yaml").read_text())


def arm_config(cell: str, arm: str, seed: int, reply: str) -> dict:
    cfg = base_config(cell, seed)
    assert cfg["seed"] == seed and cfg["board"] == "Map Set 3/16x17 Desert Mountain 2", (cell, seed)
    cfg.update(RECIPE)
    cfg.update(REPLY[reply])
    cfg.update(ARMS[arm])
    cfg["exp_name"] = f"cnn-mir-{cell}-desert-{arm}-{reply}-{TAG}"
    return cfg


def config_path(cell: str, arm: str, seed: int) -> str:
    return f"{OUT_DIR}/{cell}_{arm}{SEEDS[seed]}.yaml"


def files(reply: str) -> dict[str, str]:
    """Relative path -> file text for every config and the queue file."""
    out: dict[str, str] = {}
    runs = []
    for cell in CELLS:
        for arm in ARMS:
            for seed in SEEDS:
                path = config_path(cell, arm, seed)
                out[path] = yaml.safe_dump(arm_config(cell, arm, seed, reply), sort_keys=False)
                runs.append({
                    "name": f"hs-{cell}-{arm}-s{seed - 9400}",
                    "config": path,
                    "evals": {"seeds": [1, 2],
                              "label": f"hiding screen 2026-12 | {LABEL_UNIT[cell]} desert {arm} {reply} "
                                       f"| seed {seed}"},
                })
    head = (
        "# D-030 hiding screen (docs/experiments/2026-12-17-hiding-screen.md). Inbox name 99zf-hiding-screen.yaml.\n"
        f"# Written by tools/analysis/hiding_screen_configs.py --reply {reply}: do not edit by hand.\n"
        f"# {len(CELLS)} Desert Mountain 2 mirrors x {len(ARMS)} arms ({', '.join(ARMS)}) x seeds 9401 / 9402 = "
        f"{len(runs)} runs of {TOTAL_TIMESTEPS:,} steps,\n"
        f"# each with 2 x 1000 greedy evals chained (eval seeds 1, 2): {len(runs) + 2 * len(runs)} commands, "
        "longest cells first.\n")
    out[QUEUE] = head + yaml.safe_dump({"runs": runs}, sort_keys=False, width=200)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reply", choices=sorted(REPLY), default="kzero",
                    help="the reply block of every arm (default kzero: known reply, zero fill)")
    ap.add_argument("--check", action="store_true", help="compare with the files on disk, write nothing")
    args = ap.parse_args(argv)
    want = files(args.reply)
    if args.check:
        bad = [p for p, text in want.items()
               if not (ROOT / p).exists() or (ROOT / p).read_text() != text]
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
    print(f"wrote {len(want) - 1} configs and {QUEUE} (reply {args.reply})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
