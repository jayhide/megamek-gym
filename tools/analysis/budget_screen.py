"""End-of-training curve screen for a longer budget (docs/experiments/2026-12-14-budget-screen.md).

Offline, read-only: TensorBoard event files and eval records of stored runs, no game is played.

Per run: the training outcome shares (``charts/game_outcome``, sampling policy, every episode) in
``--windows`` windows of the run's ``total_timesteps``, the least-squares slope per 1M steps of the
last ``--tail`` windows for win / draw / loss, and the last window's shares. Per cell (a run-name
prefix such as ``cnn-mir-locust-desert``): the seed mean of those, and the greedy eval outcome
(``evals/*.json`` with ``deterministic``, 1,000 episodes, on the run's final checkpoint, eval seeds
pooled) of each arm suffix given.

``validate``  cells that have runs of both ``--base`` and ``--long`` suffixes: curve statistics of the
              base runs against Δ = long − base (W and W − L), Spearman per statistic.
``screen``    cells with ``--base`` runs and no ``--long`` runs (or ``--cells``): the curve statistics
              only, flagged by ``--draw-slope-max``.

Usage:
    poetry run python tools/analysis/budget_screen.py validate --base sb1202 --long b6m [--json out]
    poetry run python tools/analysis/budget_screen.py screen --base sb1202,sb1130 --long b6m \
        --draw-slope-max -0.10 [--json out]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from exposure_readings import outcome_shares  # noqa: E402

TAG = "charts/game_outcome"
CACHE = Path("runs/analysis/budget_screen_cache")

RUN_RE = re.compile(r"^(?P<cell>.+)-(?P<arm>[a-z0-9]+)__(?P<seed>\d+)__\d{8}_\d{6}$")


def tail_slope(vals: list[float], total: float, windows: int, tail: int) -> float:
    """Least-squares slope per 1M steps of the last ``tail`` windows (window centres)."""
    w = total / windows
    x = np.array([(i + 0.5) * w / 1e6 for i in range(windows - tail, windows)])
    y = np.array(vals[windows - tail:])
    return float(np.polyfit(x, y, 1)[0])


def load_outcomes(run_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """(steps, values) of ``charts/game_outcome`` from the run's event files; a raw-record scan with a
    byte filter (EventAccumulator parses every tag: ~10x slower on the 100-200 MB files), cached."""
    cache = CACHE / f"{run_dir.name}.npz"
    if cache.exists():
        z = np.load(cache)
        return z["steps"], z["vals"]
    from tensorboard.backend.event_processing.event_file_loader import RawEventFileLoader
    from tensorboard.compat.proto import event_pb2
    from tensorboard.util import tensor_util
    out = []
    key = TAG.encode()
    for f in sorted(run_dir.glob("**/events.out.tfevents*")):
        for raw in RawEventFileLoader(str(f)).Load():
            if key not in raw:
                continue
            e = event_pb2.Event.FromString(raw)
            for v in e.summary.value:
                if v.tag == TAG:
                    val = v.simple_value if v.HasField("simple_value") else float(tensor_util.make_ndarray(v.tensor))
                    out.append((e.step, val))
    out.sort()
    steps = np.array([s for s, _ in out], dtype=float)
    vals = np.array([x for _, x in out], dtype=float)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(cache, steps=steps, vals=vals)
    return steps, vals


def run_curve(run_dir: Path, windows: int, tail: int) -> dict:
    total = float(yaml.safe_load((run_dir / "config.yaml").read_text())["total_timesteps"])
    steps, vals = load_outcomes(run_dir)
    sh = outcome_shares(steps, vals, total, windows)
    out = {"total": total, "episodes": int(len(vals))}
    for k in ("win", "draw", "loss"):
        out[f"slope_{k}"] = tail_slope(sh[k], total, windows, tail)
        out[f"end_{k}"] = sh[k][-1]
        out[f"curve_{k}"] = sh[k]
    return out


def run_eval(run_dir: Path) -> dict | None:
    run = json.loads((run_dir / "run.json").read_text())
    final = (run.get("progress") or {}).get("global_step")
    w = l = d = n = 0
    seeds = []
    for f in sorted((run_dir / "evals").glob("*.json")):
        e = json.loads(f.read_text())
        a = e.get("args", {})
        if not a.get("deterministic") or a.get("config") or e.get("predictor_override"):
            continue
        if final and e["checkpoint"].get("global_step") != final:
            continue
        if a.get("seed") in seeds:
            continue
        s = e["summary"]
        w, l, d, n = w + s["wins"], l + s["losses"], d + s["draws"], n + s["episodes"]
        seeds.append(a.get("seed"))
    if not n:
        return None
    return {"W": 100 * w / n, "L": 100 * l / n, "D": 100 * d / n, "WL": 100 * (w - l) / n, "n": n,
            "eval_seeds": seeds}


def find_runs(runs_dir: Path, arms: set[str]) -> dict[str, dict[str, list[Path]]]:
    """cell -> arm -> run dirs (latest dir per seed)."""
    by: dict[tuple[str, str, str], Path] = {}
    for p in sorted(runs_dir.iterdir()):
        m = RUN_RE.match(p.name)
        if not m or m["arm"] not in arms or not (p / "run.json").exists():
            continue
        by[(m["cell"], m["arm"], m["seed"])] = p  # sorted: the latest stamp wins
    out: dict[str, dict[str, list[Path]]] = defaultdict(lambda: defaultdict(list))
    for (cell, arm, _), p in sorted(by.items()):
        out[cell][arm].append(p)
    return out


def prefetch(dirs: list[Path], jobs: int) -> None:
    """Fill the outcome cache in ``jobs`` processes."""
    todo = [p for p in dirs if not (CACHE / f"{p.name}.npz").exists()]
    if jobs <= 1 or len(todo) <= 1:
        return
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(jobs) as ex:
        list(ex.map(load_outcomes, todo))


def cell_stats(dirs: list[Path], windows: int, tail: int, seeds: set[str] | None) -> dict:
    dirs = [p for p in dirs if seeds is None or RUN_RE.match(p.name)["seed"] in seeds]
    curves = [run_curve(p, windows, tail) for p in dirs]
    evals = [run_eval(p) for p in dirs]
    res = {"runs": [p.name for p in dirs], "per_run": []}
    for p, c, e in zip(dirs, curves, evals, strict=True):
        res["per_run"].append({"run": p.name, **{k: v for k, v in c.items() if not k.startswith("curve_")},
                               "eval": e})
    for k in ("slope_win", "slope_draw", "slope_loss", "end_win", "end_draw", "end_loss"):
        res[k] = float(np.mean([c[k] for c in curves]))
    ev = [e for e in evals if e]
    if len(ev) == len(evals) and ev:
        for k in ("W", "L", "D", "WL"):
            res[k] = float(np.mean([e[k] for e in ev]))
    return res


def spearman(x, y) -> float:
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    return float(np.corrcoef(rx, ry)[0, 1])


STATS = ("slope_draw", "slope_win", "slope_loss", "end_draw")


def cmd_validate(a) -> dict:
    base_arms = set(a.base.split(","))
    found = find_runs(Path(a.runs_dir), base_arms | {a.long})
    seeds = set(a.seeds.split(",")) if a.seeds else None
    sel = {c: arms for c, arms in found.items() if a.long in arms and base_arms & set(arms)}
    prefetch([p for arms in sel.values() for ps in arms.values() for p in ps
              if seeds is None or RUN_RE.match(p.name)["seed"] in seeds], a.jobs)
    rows = []
    for cell, arms in sorted(sel.items()):
        b = cell_stats([p for arm in base_arms for p in arms.get(arm, [])], a.windows, a.tail, seeds)
        lg = cell_stats(arms[a.long], a.windows, a.tail, seeds)
        rows.append({"cell": cell, "base": b, "long": lg, "dW": lg["W"] - b["W"], "dWL": lg["WL"] - b["WL"],
                     "dD": lg["D"] - b["D"]})
    print(f"{'cell':32s} {'slopeD':>7s} {'slopeW':>7s} {'slopeL':>7s} {'endD':>5s} | "
          f"{'W3M':>6s} {'W6M':>6s} {'dW':>6s} {'dWL':>6s} {'D3M':>5s} {'D6M':>5s}")
    for r in sorted(rows, key=lambda r: r["base"]["slope_draw"]):
        b, lg = r["base"], r["long"]
        print(f"{r['cell']:32s} {b['slope_draw']:+7.3f} {b['slope_win']:+7.3f} {b['slope_loss']:+7.3f} "
              f"{b['end_draw']:5.2f} | {b['W']:6.2f} {lg['W']:6.2f} {r['dW']:+6.2f} {r['dWL']:+6.2f} "
              f"{b['D']:5.1f} {lg['D']:5.1f}")
    rho = {}
    for s in STATS:
        x = [r["base"][s] for r in rows]
        # a falling draw share / loss share or a high end draw share is the "gain" direction for a
        # negative slope: report rho against -stat for the draw / loss slopes so that + = predicts
        sign = -1.0 if s in ("slope_draw", "slope_loss") else 1.0
        rho[s] = {"dW": spearman([sign * v for v in x], [r["dW"] for r in rows]),
                  "dWL": spearman([sign * v for v in x], [r["dWL"] for r in rows])}
    print("\nSpearman (sign: + = predicts a gain; draw / loss slopes negated):")
    for s, v in rho.items():
        print(f"  {s:11s} dW {v['dW']:+.2f}  dWL {v['dWL']:+.2f}")
    return {"rows": rows, "spearman": rho}


def cmd_screen(a) -> dict:
    base_arms = set(a.base.split(","))
    found = find_runs(Path(a.runs_dir), base_arms | ({a.long} if a.long else set()))
    seeds = set(a.seeds.split(",")) if a.seeds else None
    want = set(a.cells.split(",")) if a.cells else None
    sel = {c: arms for c, arms in found.items() if base_arms & set(arms)
           and (c in want if want is not None else not (a.long and a.long in arms))}
    prefetch([p for arms in sel.values() for arm in base_arms for p in arms.get(arm, [])
              if seeds is None or RUN_RE.match(p.name)["seed"] in seeds], a.jobs)
    rows = []
    for cell, arms in sorted(sel.items()):
        dirs = [p for arm in base_arms for p in arms.get(arm, [])
                if seeds is None or RUN_RE.match(p.name)["seed"] in seeds]
        if not dirs:
            continue
        b = cell_stats(dirs, a.windows, a.tail, None)
        per_seed = [r["slope_draw"] for r in b["per_run"]]
        flag = b["slope_draw"] <= a.draw_slope_max and all(s < 0 for s in per_seed)
        rows.append({"cell": cell, "base": b, "flag": flag})
    print(f"{'cell':32s} {'slopeD':>7s} {'per seed':>16s} {'slopeW':>7s} {'endD':>5s} {'W':>6s} {'D':>5s} flag")
    for r in sorted(rows, key=lambda r: r["base"]["slope_draw"]):
        b = r["base"]
        ps = ",".join(f"{x['slope_draw']:+.3f}" for x in b["per_run"])
        print(f"{r['cell']:32s} {b['slope_draw']:+7.3f} {ps:>16s} {b['slope_win']:+7.3f} {b['end_draw']:5.2f} "
              f"{b.get('W', float('nan')):6.2f} {b.get('D', float('nan')):5.1f} {'FLAG' if r['flag'] else ''}")
    return {"rows": rows, "draw_slope_max": a.draw_slope_max}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("validate", "screen"):
        p = sub.add_parser(name)
        p.add_argument("--runs-dir", default="runs")
        p.add_argument("--base", default="sb1202,sb1130", help="comma-separated arm suffixes of the 3M runs")
        p.add_argument("--long", default="b6m", help="arm suffix of the longer-budget runs")
        p.add_argument("--seeds", default="9401,9402", help="run seeds to use (empty: all)")
        p.add_argument("--windows", type=int, default=20)
        p.add_argument("--tail", type=int, default=5)
        p.add_argument("--jobs", type=int, default=4, help="processes for reading event files")
        p.add_argument("--json")
        if name == "screen":
            p.add_argument("--draw-slope-max", type=float, default=-0.10)
            p.add_argument("--cells", help="comma-separated cell prefixes (default: every cell without --long)")
    a = ap.parse_args(argv)
    res = cmd_validate(a) if a.cmd == "validate" else cmd_screen(a)
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
