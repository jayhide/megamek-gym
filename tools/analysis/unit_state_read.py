"""Read the D-010 / D-011 unit-state factorial (docs/experiments/2026-12-17-unit-state-block.md).

Offline, read-only: run records and eval records under ``--runs``; no game is played.

Validity (rule step 0), per run: status completed, 205 / 205 updates, the deploy commit (``--commit``)
clean in run.json and in each eval, compiled pathfinder, the saved config.yaml equal on every key to
what ``unit_state_configs.arm_config`` writes for its cell / arm / seed (the arm's planes on or off
included; keys retired since, ``config.RETIRED_KEYS``, left out), and exactly two greedy 1,000-game evals with eval seeds 1 and 2 on the final checkpoint.

Result: W − L (percentage points) per run pooled over its two evals; per key (``unit_state_channels``
= us, ``dest_move_channels`` = dm) the main effect E (mean of the 16 runs with it − the 16 without),
the per-cell effects (the same over a cell's 8 runs) and the worst C; the interaction
``both − us − dm + ctl`` pooled; each key's single arm − ctl pooled; then the rule's steps 1–6.
Training time per arm from ``progress.elapsed_seconds``.

    unit_state_read.py [--runs runs] [--commit d59c89d1] [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import unit_state_configs as usc  # noqa: E402
from megamek_gym.config import RETIRED_KEYS  # noqa: E402

KEYS = {"us": ("us", "both"), "dm": ("dm", "both")}
UPDATES = 205


def find_run(runs: Path, exp_name: str, seed: int) -> list[Path]:
    return sorted(p for p in runs.glob(f"{exp_name}__{seed}__*") if (p / "run.json").exists())


def read_run(runs: Path, cell: str, board: str, arm: str, seed: int, commit: str) -> dict:
    want = usc.arm_config(cell, board, arm, seed)
    found = find_run(runs, want["exp_name"], seed)
    problems: list[str] = []
    if len(found) != 1:
        return {"cell": cell, "arm": arm, "seed": seed, "run": None,
                "problems": [f"{len(found)} run directories"]}
    rdir = found[0]
    rec = json.loads((rdir / "run.json").read_text())
    prog = rec.get("progress", {})
    git = rec["git"]["megamek_gym"]
    if rec.get("status") != "completed":
        problems.append(f"status {rec.get('status')}")
    if prog.get("update") != UPDATES or prog.get("num_updates") != UPDATES:
        problems.append(f"updates {prog.get('update')} / {prog.get('num_updates')}")
    if not git["commit"].startswith(commit) or git.get("dirty"):
        problems.append(f"commit {git['commit'][:8]} dirty={git.get('dirty')}")
    if rec.get("pathfind", {}).get("form") != "compiled":
        problems.append(f"pathfind {rec.get('pathfind', {}).get('form')}")
    saved = yaml.safe_load((rdir / "config.yaml").read_text())
    # the base configs still name keys retired since (config.RETIRED_KEYS): the trainer drops them
    diff = {k: (saved.get(k), v) for k, v in want.items() if k not in RETIRED_KEYS and saved.get(k) != v}
    if diff:
        problems.append(f"config differs: {diff}")
    planes = {"unit_state_channels": bool(saved.get("unit_state_channels")),
              "dest_move_channels": bool(saved.get("dest_move_channels"))}
    evals = []
    for p in sorted((rdir / "evals").glob("*.json")):
        e = json.loads(p.read_text())
        a, s = e["args"], e["summary"]
        ok = (a.get("deterministic") and a.get("config") is None and a.get("predictor") is None
              and e["checkpoint"]["update"] == UPDATES and s["episodes"] == 1000
              and e["git"]["megamek_gym"]["commit"].startswith(commit)
              and not e["git"]["megamek_gym"].get("dirty"))
        if not ok:
            problems.append(f"eval {p.name} not a clean greedy 1,000-game eval of the final checkpoint")
        evals.append({"file": p.name, "eval_seed": a.get("seed"), "wins": s["wins"],
                      "losses": s["losses"], "draws": s["draws"], "episodes": s["episodes"]})
    if sorted(e["eval_seed"] for e in evals) != [1, 2]:
        problems.append(f"eval seeds {[e['eval_seed'] for e in evals]}")
    n = sum(e["episodes"] for e in evals) or 1
    w, lo, d = (sum(e[k] for e in evals) for k in ("wins", "losses", "draws"))
    return {"cell": cell, "arm": arm, "seed": seed, "run": rdir.name, "planes": planes,
            "elapsed_h": prog.get("elapsed_seconds", 0) / 3600, "evals": evals,
            "win": 100 * w / n, "loss": 100 * lo / n, "draw": 100 * d / n,
            "wl": 100 * (w - lo) / n, "problems": problems}


def mean(xs):
    return statistics.fmean(xs) if xs else float("nan")


def effects(rows: list[dict]) -> dict:
    cells = [c for c, _ in usc.CELLS]

    def wl(arms, cell=None):
        return [r["wl"] for r in rows if r["arm"] in arms and (cell is None or r["cell"] == cell)]

    out = {}
    for key, with_ in KEYS.items():
        without = tuple(a for a in usc.ARMS if a not in with_)
        e = mean(wl(with_)) - mean(wl(without))
        per_cell = {c: mean(wl(with_, c)) - mean(wl(without, c)) for c in cells}
        single = mean(wl((key,))) - mean(wl(("ctl",)))
        out[key] = {"E": e, "cells": per_cell, "C": min(per_cell.values()), "single_vs_ctl": single}
    arm_mean = {a: mean(wl((a,))) for a in usc.ARMS}
    out["interaction"] = arm_mean["both"] - arm_mean["us"] - arm_mean["dm"] + arm_mean["ctl"]
    out["arm_mean"] = arm_mean
    return out


def rule(eff: dict) -> dict:
    steps = {}
    for key in KEYS:
        e, c = eff[key]["E"], eff[key]["C"]
        if e >= 2.0:
            steps[key] = 1 if c > -3.5 else 2
        elif e > 0:
            steps[key] = 3
        else:
            steps[key] = 4
    notes = []
    if all(steps[k] == 1 for k in KEYS) and eff["interaction"] <= -3:
        loser = min(KEYS, key=lambda k: eff[k]["E"])
        steps[loser] = 3
        notes.append(f"step 5: interaction {eff['interaction']:+.2f}: {loser} read as step 3")
    for key in KEYS:
        if steps[key] == 1 and eff[key]["single_vs_ctl"] <= 0:
            steps[key] = 3
            notes.append(f"step 6: {key} single arm vs ctl {eff[key]['single_vs_ctl']:+.2f}: step 3")
    big = {k: [c for c, v in eff[k]["cells"].items() if v >= 4] for k in KEYS}
    return {"steps": steps, "notes": notes, "cells_ge_4": big}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--commit", default="d59c89d1")
    ap.add_argument("--json")
    args = ap.parse_args(argv)
    runs = Path(args.runs)
    rows = [read_run(runs, cell, board, arm, seed, args.commit)
            for cell, board in usc.CELLS for arm in usc.ARMS for seed in usc.SEEDS]
    bad = [r for r in rows if r["problems"]]
    print(f"validity: {len(rows) - len(bad)} / {len(rows)} runs clean (commit {args.commit})")
    for r in bad:
        print(f"  {r['cell']} {r['arm']} {r['seed']}: {'; '.join(r['problems'])}")
    print("\ncell   arm   seed  planes(us,dm)  eval s1 W/L/D    eval s2 W/L/D    win%   W-L   draw%  train h")
    for r in rows:
        if r["run"] is None:
            continue
        ev = {e["eval_seed"]: e for e in r["evals"]}
        f = lambda s: f"{ev[s]['wins']:>4}/{ev[s]['losses']:>3}/{ev[s]['draws']:>3}" if s in ev else "-"  # noqa: E731
        p = r["planes"]
        print(f"{r['cell']:<6} {r['arm']:<5} {r['seed']}  "
              f"{int(p['unit_state_channels'])},{int(p['dest_move_channels'])}            "
              f"{f(1):<16} {f(2):<16} {r['win']:5.1f}  {r['wl']:+5.1f}  {r['draw']:5.1f}  {r['elapsed_h']:5.2f}")
    print("\nper cell x arm (seed mean W-L; seeds)")
    for cell, _ in usc.CELLS:
        parts = []
        for arm in usc.ARMS:
            v = [r["wl"] for r in rows if r["cell"] == cell and r["arm"] == arm]
            parts.append(f"{arm} {mean(v):+5.1f} ({', '.join(f'{x:+.1f}' for x in v)})")
        print(f"  {cell:<6} " + " | ".join(parts))
    eff = effects([r for r in rows if r["run"] is not None])
    print("\narm means (W-L): " + ", ".join(f"{a} {v:+.2f}" for a, v in eff["arm_mean"].items()))
    for key in KEYS:
        k = eff[key]
        print(f"{key}: E {k['E']:+.2f}  C {k['C']:+.2f}  single vs ctl {k['single_vs_ctl']:+.2f}  cells "
              + ", ".join(f"{c} {v:+.2f}" for c, v in k["cells"].items()))
    print(f"interaction both - us - dm + ctl: {eff['interaction']:+.2f}")
    verdict = rule(eff)
    print(f"rule: {verdict['steps']}  cells with effect >= +4: {verdict['cells_ge_4']}")
    for n in verdict["notes"]:
        print("  " + n)
    print("\ntraining hours per arm (mean over 8 runs; per cell)")
    for arm in usc.ARMS:
        hs = [r["elapsed_h"] for r in rows if r["arm"] == arm and r["run"]]
        ctl = {c: mean([r["elapsed_h"] for r in rows if r["arm"] == "ctl" and r["cell"] == c])
               for c, _ in usc.CELLS}
        ratio = mean([r["elapsed_h"] / ctl[r["cell"]] for r in rows if r["arm"] == arm and r["run"]])
        print(f"  {arm:<5} {mean(hs):5.2f} h  x{ratio:.3f} vs ctl  " + ", ".join(
            f"{c} {mean([r['elapsed_h'] for r in rows if r['arm'] == arm and r['cell'] == c]):.2f}"
            for c, _ in usc.CELLS))
    if args.json:
        Path(args.json).write_text(json.dumps({"rows": rows, "effects": eff, "rule": verdict}, indent=1))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
