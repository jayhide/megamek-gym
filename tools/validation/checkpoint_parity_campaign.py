"""Checkpoint parity, full measurement (T-083): several cells, staged Java
collection with pre-registered sequential looks, resumable and detached.

A *campaign* is a directory holding ``plan.json`` and one sub-directory per
cell in ``checkpoint_parity.py``'s own layout (``java.jsonl``, ``sim.jsonl``,
``java_games/``, ``meta.json``: ``checkpoint_parity.py report <root>/<cell>``
reads it). The Java arm goes breadth first: batches of ``batch`` games round
robin over the cells up to each stage's count (episodes 1..n of eval's
episode-streams starts, the sim arm's first n), then a *look* at every cell
still running: Java's first n games against the cell's whole sim arm, its win
share's z against the stage's boundary; a cell that crosses it, or whose
policy moves are not ``exact`` in at least ``min_exact`` of its decisions,
stops (``looks.json``). The rule is the entry's:
docs/experiments/2026-12-17-checkpoint-parity-full.md.

    # the plan (once)
    checkpoint_parity_campaign.py init <root> --cell NAME=CHECKPOINT ... \\
        [--stages 400,1000,1700] [--sim-games 8000] [--batch 100]
    # Java arm: one process, JVMs at once read from <root>/lanes before every batch
    checkpoint_parity_campaign.py java <root> --megamek-dir <dir holding megamek/rl_classpath.txt>
    # sim arm: one process per group of cells
    checkpoint_parity_campaign.py sim <root> --cells NAME,NAME
    # counts, exactness, the looks so far, the current reading
    checkpoint_parity_campaign.py status <root>

Resumable: stored games are skipped. The Java driver logs progress (games, rate,
ETA) to ``<root>/progress.log`` every ``--report-every`` seconds.
"""
from __future__ import annotations

import argparse
import json
import math
import signal
import sys
import threading
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.append(str(Path(__file__).resolve().parent))    # checkpoint_parity

#: two-sided z boundaries on a cell's Java - sim win share at the looks
#: (per-cell type-I error 0.011 for stages 400 / 1000 / 1700 against 8,000 sim
#: games, simulated: entry "Decision rule")
CELL_BOUNDS = (3.3, 3.0, 2.65)
#: the same on the mean of the cells' differences (type-I 0.042)
POOLED_BOUNDS = (3.0, 2.6, 2.1)
MAX_LANES = 4
DEFAULT_SECS = 12.0      # a Java game's seconds before a cell has its own mean


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------

def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.open():
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:   # a line cut by a kill: the game is replayed
                pass
    return out


def plan_of(root: Path) -> dict:
    return json.loads((root / "plan.json").read_text())


def java_recs(root: Path, cell: str) -> dict[int, dict]:
    return {r["k"]: r for r in load_jsonl(root / cell / "java.jsonl")}


def sim_recs(root: Path, cell: str) -> dict[int, dict]:
    return {r["k"]: r for r in load_jsonl(root / cell / "sim.jsonl")}


def share(recs: list[dict], outcome: str) -> tuple[float, float]:
    n = len(recs)
    p = sum(r["outcome"] == outcome for r in recs) / n
    return p, math.sqrt(p * (1 - p) / n)


def mean_se(xs: list[float]) -> tuple[float, float]:
    n = len(xs)
    m = sum(xs) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1)) if n > 1 else 0.0
    return m, sd / math.sqrt(n)


def reading(java: list[dict], sim: list[dict]) -> dict:
    """Java - sim of the win, loss and draw shares (points) and the mean
    rounds, each with its SE (unpooled) and z; the policy-move counts."""
    out = {"n_java": len(java), "n_sim": len(sim)}
    for key in ("WIN", "LOSS", "DRAW"):
        (pj, sj), (ps, ss) = share(java, key), share(sim, key)
        se = math.sqrt(sj ** 2 + ss ** 2)
        out[key] = {"java": 100 * pj, "sim": 100 * ps, "diff": 100 * (pj - ps),
                    "se": 100 * se, "z": (pj - ps) / se if se > 0 else 0.0}
    (mj, sj), (ms, ss) = (mean_se([r["rounds"] for r in x]) for x in (java, sim))
    se = math.sqrt(sj ** 2 + ss ** 2)
    out["rounds"] = {"java": mj, "sim": ms, "diff": mj - ms, "se": se,
                     "z": (mj - ms) / se if se > 0 else 0.0}
    c = Counter()
    for r in java:
        c.update(r.get("counts", {}))
    out["java_counts"] = dict(c)
    pol = c.get("decisions", 0)
    out["exact_share"] = c.get("move_exact", 0) / pol if pol else 1.0
    s = Counter()
    for r in sim:
        s.update(r.get("counts", {}))
    out["sim_input_differs"] = s.get("input_differs", 0)
    return out


# ---------------------------------------------------------------------------
# init
# ---------------------------------------------------------------------------

def cmd_init(args) -> int:
    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)
    if (root / "plan.json").exists():
        print(f"{root}/plan.json exists: a plan is never rewritten", file=sys.stderr)
        return 1
    cells = {}
    for spec in args.cell:
        name, ck = spec.split("=", 1)
        if not Path(ck).exists():
            print(f"no checkpoint {ck}", file=sys.stderr)
            return 1
        cells[name] = {"checkpoint": str(Path(ck).resolve())}
    stages = [int(x) for x in args.stages.split(",")]
    if len(stages) != len(CELL_BOUNDS):
        print(f"{len(CELL_BOUNDS)} stages expected (the boundaries)", file=sys.stderr)
        return 1
    plan = {"cells": cells, "order": list(cells), "stages": stages, "sim_games": args.sim_games,
            "batch": args.batch, "seed": args.seed, "cell_bounds": list(CELL_BOUNDS),
            "pooled_bounds": list(POOLED_BOUNDS), "min_exact": args.min_exact,
            "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    (root / "plan.json").write_text(json.dumps(plan, indent=1))
    if not (root / "lanes").exists():
        (root / "lanes").write_text("2\n")
    print(json.dumps(plan, indent=1))
    return 0


# ---------------------------------------------------------------------------
# Looks
# ---------------------------------------------------------------------------

def take_look(root: Path, plan: dict, stage_i: int, cells: list[str], log) -> dict:
    """The look after stage *stage_i* over *cells* (the ones still running):
    each cell's first n Java games against its whole sim arm."""
    n = plan["stages"][stage_i]
    bound = plan["cell_bounds"][stage_i]
    look = {"stage": stage_i + 1, "n": n, "bound": bound, "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "cells": {}, "stopped": {}}
    for c in cells:
        jr = java_recs(root, c)
        java = [jr[k] for k in range(1, n + 1) if k in jr]
        sim = list(sim_recs(root, c).values())
        r = reading(java, sim)
        look["cells"][c] = r
        if r["exact_share"] < plan["min_exact"]:
            look["stopped"][c] = f"void: exact {100 * r['exact_share']:.1f} % of policy moves"
        elif abs(r["WIN"]["z"]) >= bound:
            look["stopped"][c] = f"gap: win {r['WIN']['diff']:+.1f} points, z {r['WIN']['z']:+.2f}"
        log(f"look {stage_i + 1} {c}: java {r['WIN']['java']:.1f} sim {r['WIN']['sim']:.1f} "
            f"win {r['WIN']['diff']:+.1f}±{r['WIN']['se']:.1f} (z {r['WIN']['z']:+.2f}, bound {bound}); "
            f"loss z {r['LOSS']['z']:+.2f}; rounds z {r['rounds']['z']:+.2f}; "
            f"exact {100 * r['exact_share']:.2f} %; {look['stopped'].get(c, 'continues')}")
    look["pooled"] = pooled(look["cells"], plan["pooled_bounds"][stage_i])
    log(f"look {stage_i + 1} pooled ({len(cells)} cells): win {look['pooled']['diff']:+.2f}"
        f"±{look['pooled']['se']:.2f} (z {look['pooled']['z']:+.2f}, bound {look['pooled']['bound']})")
    return look


def pooled(readings: dict, bound: float) -> dict:
    """The equal-weight mean of the cells' Java - sim win differences."""
    ds = [r["WIN"]["diff"] for r in readings.values()]
    ses = [r["WIN"]["se"] for r in readings.values()]
    if not ds:
        return {"diff": 0.0, "se": 0.0, "z": 0.0, "bound": bound}
    d = sum(ds) / len(ds)
    se = math.sqrt(sum(s ** 2 for s in ses)) / len(ses)
    return {"diff": d, "se": se, "z": d / se if se > 0 else 0.0, "bound": bound}


def looks_of(root: Path) -> list[dict]:
    p = root / "looks.json"
    return json.loads(p.read_text()) if p.exists() else []


def stopped_cells(looks: list[dict]) -> dict[str, str]:
    out = {}
    for lk in looks:
        out.update(lk["stopped"])
    return out


# ---------------------------------------------------------------------------
# Java arm
# ---------------------------------------------------------------------------

class Progress:
    def __init__(self, root: Path):
        self.f = open(root / "progress.log", "a", buffering=1)
        self.lock = threading.Lock()

    def log(self, msg: str) -> None:
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        with self.lock:
            self.f.write(line + "\n")
        print(line, flush=True)


def read_lanes(root: Path) -> int:
    try:
        return max(1, min(MAX_LANES, int((root / "lanes").read_text().split()[0])))
    except (OSError, ValueError, IndexError):
        return 2


def remaining_secs(root: Path, plan: dict, stopped: dict, lanes: int) -> float:
    """Seconds left to the last stage over the running cells, at each cell's
    mean game time so far, *lanes* JVMs at once."""
    tot = 0.0
    last = plan["stages"][-1]
    for c in plan["order"]:
        if c in stopped:
            continue
        jr = java_recs(root, c)
        secs = [r["secs"] for r in jr.values()]
        per = sum(secs) / len(secs) if secs else DEFAULT_SECS
        tot += per * sum(1 for k in range(1, last + 1) if k not in jr)
    return tot / max(1, lanes)


def cmd_java(args) -> int:
    import checkpoint_parity as CP
    from megamek_gym import workstation
    from megamek_gym.sim import movement
    movement.require_compiled_if_expected()
    root = Path(args.root)
    plan = plan_of(root)
    prog = Progress(root)
    base = workstation.lease_port_blocks() or args.port
    stop = threading.Event()

    def on_signal(signum, _frame):
        prog.log(f"signal {signum}: stopping after the games in flight (they are replayed on resume)")
        stop.set()
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)
    pin = (REPO / "PINNED_COMMIT").read_text().strip() if (REPO / "PINNED_COMMIT").exists() else "unpinned"
    prog.log(f"java driver start: code {REPO} ({pin}), ports {base}.., plan stages {plan['stages']}, "
             f"cells {plan['order']}")
    policies: dict[str, object] = {}       # main thread: the starts of each cell
    meta_done: set[str] = set()
    t0 = time.time()
    games_this_start = 0
    last_report = 0.0
    window: list[tuple[float, int]] = [(t0, 0)]
    batch = plan["batch"]
    for si, target in enumerate(plan["stages"]):
        looks = looks_of(root)
        if any(lk["stage"] == si + 1 for lk in looks):
            continue
        stopped = stopped_cells(looks)
        running = [c for c in plan["order"] if c not in stopped]
        lo = plan["stages"][si - 1] if si else 0
        upto = min(target, lo + batch)
        while True:
            for c in running:
                jr = java_recs(root, c)
                ks = [k for k in range(1, upto + 1) if k not in jr]
                if not ks:
                    continue
                cdir = root / c
                (cdir / "java_games").mkdir(parents=True, exist_ok=True)
                ck = plan["cells"][c]["checkpoint"]
                if c not in policies:
                    policies[c] = CP.Policy(ck)
                pol = policies[c]
                if c not in meta_done:
                    CP._write_meta(cdir, "java", SimpleNamespace(megamek_dir=args.megamek_dir), pol)
                    meta_done.add(c)
                starts = {k: CP.episode_starts(pol, k, plan["seed"])[0] for k in ks}
                lanes = read_lanes(root)
                lanes_ks = [ks[i::lanes] for i in range(lanes)]
                lock = threading.Lock()
                progress: list = []
                threads = [threading.Thread(target=CP._java_lane, daemon=True,
                                            args=(ck, args.megamek_dir, base + i, lk, starts, cdir,
                                                  lock, progress))
                           for i, lk in enumerate(lanes_ks) if lk]
                for t in threads:
                    t.start()
                seen = 0
                while any(t.is_alive() for t in threads):
                    for t in threads:
                        t.join(timeout=2)
                    while seen < len(progress):
                        kind, k, msg = progress[seen]
                        seen += 1
                        if kind == "done":
                            games_this_start += 1
                        else:
                            prog.log(f"{c} game {k}: {kind} {msg}")
                    now = time.time()
                    if now - last_report >= args.report_every:
                        last_report = now
                        window.append((now, games_this_start))
                        window[:] = [w for w in window if now - w[0] <= 3600] or [window[-1]]
                        w0 = window[0]
                        rate = 3600 * (games_this_start - w0[1]) / max(1.0, now - w0[0])
                        st = stopped_cells(looks_of(root))
                        eta = remaining_secs(root, plan, st, lanes) / 3600
                        counts = ", ".join(f"{x} {len(java_recs(root, x))}" for x in plan["order"])
                        prog.log(f"progress stage {si + 1} ({target}/cell), batch to {upto}: {counts}; "
                                 f"{games_this_start} games this start, {rate:.0f} games/h (last hour), "
                                 f"{lanes} JVMs; ETA to the last stage {eta:.2f} h")
            if upto >= target:
                break
            upto = min(target, upto + batch)
        # every running cell has its first `target` games (failed ones aside)
        missing = {c: [k for k in range(1, target + 1) if k not in java_recs(root, c)] for c in running}
        if any(missing.values()):
            prog.log(f"stage {si + 1}: games failed three times, look not taken: "
                     f"{ {c: m for c, m in missing.items() if m} }; resume to retry")
            return 1
        while True:
            short = [c for c in running if len(sim_recs(root, c)) < plan["sim_games"]]
            if not short:
                break
            prog.log(f"stage {si + 1} done; waiting for the sim arm of {short}")
            time.sleep(300)
        look = take_look(root, plan, si, running, prog.log)
        looks = looks_of(root)
        looks.append(look)
        (root / "looks.json").write_text(json.dumps(looks, indent=1))
    prog.log(f"java driver finished: {games_this_start} games this start in "
             f"{(time.time() - t0) / 3600:.2f} h")
    return 0


# ---------------------------------------------------------------------------
# Sim arm
# ---------------------------------------------------------------------------

def cmd_sim(args) -> int:
    import checkpoint_parity as CP
    from megamek_gym.sim import movement
    movement.require_compiled_if_expected()
    root = Path(args.root)
    plan = plan_of(root)
    for c in args.cells.split(","):
        cdir = root / c
        cdir.mkdir(parents=True, exist_ok=True)
        pol = CP.Policy(plan["cells"][c]["checkpoint"])
        done = set(sim_recs(root, c))
        t0, n = time.time(), 0
        with (cdir / "sim.jsonl").open("a") as f:
            for k in range(1, plan["sim_games"] + 1):
                if k in done:
                    continue
                rec = CP.play_sim(pol, k, plan["seed"])
                f.write(json.dumps(rec) + "\n")
                f.flush()
                n += 1
                if n % 500 == 0:
                    rate = 3600 * n / (time.time() - t0)
                    left = plan["sim_games"] - len(done) - n
                    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] sim {c} {len(done) + n}/"
                          f"{plan['sim_games']}, {rate:.0f} games/h, ETA {left / rate:.2f} h", flush=True)
        CP._write_meta(cdir, "sim", SimpleNamespace(), pol)
        print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] sim {c} done", flush=True)
    return 0


# ---------------------------------------------------------------------------
# status
# ---------------------------------------------------------------------------

def cmd_status(args) -> int:
    root = Path(args.root)
    plan = plan_of(root)
    looks = looks_of(root)
    stopped = stopped_cells(looks)
    print(f"plan: stages {plan['stages']}, sim {plan['sim_games']} games a cell, lanes file "
          f"{read_lanes(root)}; looks taken: {[lk['stage'] for lk in looks]}")
    hdr = (f"{'cell':10s} {'java':>5s} {'sim':>5s}  {'java W':>6s} {'sim W':>6s} {'diff':>12s} {'z':>6s}  "
           f"{'loss z':>6s} {'rnd z':>6s}  {'exact':>7s} {'non-exact policy moves':s}")
    print(hdr)
    readings = {}
    for c in plan["order"]:
        java = list(java_recs(root, c).values())
        sim = list(sim_recs(root, c).values())
        if not java or not sim:
            print(f"{c:10s} {len(java):5d} {len(sim):5d}")
            continue
        r = readings[c] = reading(java, sim)
        jc = r["java_counts"]
        odd = {k: v for k, v in jc.items() if k.startswith(("move_end", "move_fallback", "mask",
                                                            "end_state", "success", "mp_", "no_enemy",
                                                            "continued"))}
        print(f"{c:10s} {len(java):5d} {len(sim):5d}  {r['WIN']['java']:6.1f} {r['WIN']['sim']:6.1f} "
              f"{r['WIN']['diff']:+6.1f}±{r['WIN']['se']:4.1f} {r['WIN']['z']:+6.2f}  "
              f"{r['LOSS']['z']:+6.2f} {r['rounds']['z']:+6.2f}  {100 * r['exact_share']:6.2f}% "
              f"{odd or ''}{'  sim input differs ' + str(r['sim_input_differs']) if r['sim_input_differs'] else ''}"
              f"{'  STOPPED: ' + stopped[c] if c in stopped else ''}")
    if readings:
        p = pooled(readings, float("nan"))
        print(f"pooled (all games so far, not a look): win {p['diff']:+.2f}±{p['se']:.2f} (z {p['z']:+.2f})")
    lp = root / "progress.log"
    if lp.exists():
        tail = [ln for ln in lp.read_text().splitlines() if "progress" in ln or "start" in ln
                or "look" in ln or "finished" in ln or "signal" in ln][-3:]
        print("\n".join(tail))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("init")
    p.add_argument("root")
    p.add_argument("--cell", action="append", required=True, help="NAME=CHECKPOINT (in order)")
    p.add_argument("--stages", default="400,1000,1700", help="Java games a cell at each look")
    p.add_argument("--sim-games", type=int, default=8000)
    p.add_argument("--batch", type=int, default=100, help="Java games of a cell between switches")
    p.add_argument("--seed", type=int, default=1, help="eval --seed of the starts")
    p.add_argument("--min-exact", type=float, default=0.95, help="share of policy moves sent exact")
    p = sub.add_parser("java")
    p.add_argument("root")
    p.add_argument("--megamek-dir", required=True)
    p.add_argument("--port", type=int, default=46000, help="base port when the workstation leases none")
    p.add_argument("--report-every", type=float, default=300.0, help="seconds between progress lines")
    p = sub.add_parser("sim")
    p.add_argument("root")
    p.add_argument("--cells", required=True, help="comma-separated cell names")
    p = sub.add_parser("status")
    p.add_argument("root")
    args = ap.parse_args(argv)
    return {"init": cmd_init, "java": cmd_java, "sim": cmd_sim, "status": cmd_status}[args.cmd](args)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] in ("java", "sim"):
        from megamek_gym import workstation
        if sys.argv[1] == "java":
            workstation.ensure_job("tool", workers=MAX_LANES, base_gb=2, per_worker_gb=1.5)
        else:
            workstation.ensure_job("tool", workers=1, base_gb=1.5, per_worker_gb=0)
    sys.exit(main())
