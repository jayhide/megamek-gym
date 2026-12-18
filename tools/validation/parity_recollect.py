"""Resumable re-collection of the Java games behind the whole-game parity gate
(T-208 parity part, feeding T-581; docs/experiments/2026-12-16-recollect-parity-reference.md).

``outcome_parity.py run`` writes a cell's Java file only when the whole cell is
done and plays one cell at a time; this driver plays the same games with the
same code (``outcome_parity.JavaLane``, the scripted policy, the record format)
but

- appends every finished game to its cell's ``<cell_key>__java.jsonl`` at once
  (flushed and fsynced), and on restart skips every seed already there;
- keeps all lanes busy across cell boundaries (one work queue of (cell, seed)
  in plan order; a lane restarts its JVM when its next seed is of another cell);
- writes, per set directory, the ``meta.json`` that ``reference build`` reads
  (an ``outcome_parity.py run`` argv per arm/units, the megamek commit);
- checks every game's JVM log segment: the game started under Total Warfare
  (``[rl-rules] game start: Total Warfare``) and, from the second game of a JVM
  on, a new Princess was connected for it (``[persistent] New Princess``); both
  are stored in the record (``jvm_check``);
- logs progress to ``<out>/progress.log``.

Subcommands::

    parity_recollect.py plan   --out DIR [--counts ...]     # write DIR/plan.json, print it
    parity_recollect.py run    --out DIR --megamek-dir M [--lanes 4] [--max-games N]
    parity_recollect.py status --out DIR

The plan fixes the cells (from ``parity_reference.json``), their order and the
games per cell; ``run`` only reads it. The lane count may change on every
restart. A workstation job (``megamek_gym/workstation.py``): JVM slots, a port
block and a memory cap.
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
for p in (str(HERE), str(REPO)):
    if p not in sys.path:
        sys.path.insert(0, p)

import outcome_parity as op  # noqa: E402

REFERENCE = HERE / "parity_reference.json"
BOARD_DIR = {"Map Set 6/16x17 Woodland": "woodland", "Map Set 6/16x17 BattleForce 2": "bf2",
             "Map Set 6/16x17 City (Downtown)": "downtown", "Map Set 3/16x17 Desert Mountain 2": "desert"}

# The 12 groups the gate flags on the integrated tree (T-581), collected first:
# BRANCH, then MOVED (docs/experiments/2026-12-16-recollect-p4-fire-melee-sets.md).
FLAGGED = [
    "princess__locust_v_locust__citydowntown",
    "princess__preta_v_preta__citydowntown",
    "princess__trebuchet_v_trebuchet__citydowntown",
    "princess__urbanmech_v_urbanmech__citydowntown",
    "princess__preta_v_preta__woodland",
    "princess__urbanmech_v_urbanmech__woodland",
    "dual__jenner_v_jenner__battleforce2",
    "princess__hunchback_v_hunchback__citydowntown",
    "princess__jenner_v_jenner__battleforce2__park3-13",
    "princess__jenner_v_jenner__woodland__park6-5",
    "princess__trebuchet_v_trebuchet__woodland",
    "princess__urbanmech_v_urbanmech__battleforce2",
]

TW_RE = re.compile(r"\[rl-rules\] game start: Total Warfare")
# the server's line for every Princess that joins: on the persistent reset
# (``[persistent] New Princess connected``) and after a capped game, which tears
# the server down and builds a new one with a new Princess
PRINCESS_RE = re.compile(r"Princess connected from")
# Princess's honor check, every phase she ends: forced withdrawal is off
WITHDRAW_OFF_RE = re.compile(r"Forced withdrawal turned off")


def set_dir(cell: dict) -> str:
    """Relative set directory of a cell: board / start pair, park cells apart
    (their file name would otherwise be the engage cell's)."""
    b = BOARD_DIR[cell["board"]]
    park = op.parse_policy(cell.get("policy"))
    if park is not None:
        b += f"-park{park[0]}-{park[1]}"
    (a, c), (d, e) = cell["rl_start"], cell["opp_start"]
    return f"{b}/rl{a}-{c}_opp{d}-{e}"


def cell_id(cell: dict) -> str:
    (a, b), (c, d) = cell["rl_start"], cell["opp_start"]
    return f"{op.cell_key(cell)}__rl{a}-{b}_opp{c}-{d}"


# ---------------------------------------------------------------------------
# plan
# ---------------------------------------------------------------------------

def cmd_plan(args) -> int:
    ref = json.loads(Path(args.reference).read_text())
    counts = json.loads(args.counts) if args.counts else {}
    groups: dict[str, list[dict]] = {}
    for cid, c in ref["cells"].items():
        groups.setdefault(c["group"], []).append({"id": cid, "cell": c["cell"],
                                                   "old_games": sum(s["used"] for s in c["sources"])})
    missing = [g for g in FLAGGED if g not in groups]
    if missing:
        raise SystemExit(f"flagged groups not in the reference: {missing}")
    rest = sorted(g for g in groups if g not in FLAGGED)
    order = FLAGGED + rest
    cells = []
    for gi, g in enumerate(order):
        pairs = len(groups[g])
        for ent in sorted(groups[g], key=lambda e: e["id"]):
            cell = ent["cell"]
            n = games_for(cell, pairs, counts)
            cells.append({"id": ent["id"], "group": g, "flagged": g in FLAGGED, "priority": gi,
                          "cell": cell, "set_dir": set_dir(cell), "games": n,
                          "old_games": ent["old_games"]})
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    plan_p = out / "plan.json"
    if plan_p.exists() and not args.force:
        raise SystemExit(f"{plan_p} exists (--force to rewrite)")
    plan = {"made": time.strftime("%Y-%m-%d %H:%M:%S"), "reference": str(args.reference),
            "reference_built": ref["built"], "counts_rule": COUNTS_RULE, "cells": cells}
    plan_p.write_text(json.dumps(plan, indent=1))
    print_plan(plan)
    return 0


#: Games per cell by the group's number of start pairs, either arm: the same
#: resolution for every group (the gate pools a group's pairs with equal
#: weights; SE of a 50 % share's gap about 3 points with the gate's sim count,
#: 2 x Java clamped to [300, 800]). Argued in the entry.
COUNTS = {1: 400, 2: 200, 4: 100}
COUNTS_RULE = "400 Java games per cell in a 1-start group, 200 in a 2-start group, 100 in a 4-start group"


def cell_seeds(c: dict) -> range:
    """A plan cell's policy seeds: ``games`` seeds from ``seed_base`` (default
    0). A top-up set names a base past the stored set's seeds, so that the
    reference build adds its games instead of shadowing them
    (docs/experiments/2026-12-17-t887-dual-topup-desert-cells.md)."""
    base = int(c.get("seed_base", 0))
    return range(base, base + c["games"])


def games_for(cell: dict, pairs: int, counts: dict) -> int:
    key = f"{cell['arm']}:{pairs}"
    if key in counts:
        return int(counts[key])
    return COUNTS[pairs]


def print_plan(plan: dict) -> None:
    tot = old = 0
    print(f"{'#':>3} {'cell':66} {'old':>5} {'new':>5}")
    for i, c in enumerate(plan["cells"]):
        tot += c["games"]
        old += c["old_games"]
        print(f"{i:>3} {c['id']:66} {c['old_games']:>5} {c['games']:>5}{'  flagged' if c['flagged'] else ''}")
    print(f"total {old} old -> {tot} new games, {len(plan['cells'])} cells")


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------

class Out:
    """The output tree: per-cell jsonl files (append), meta.json per set dir,
    progress.log. All writes under one lock."""

    def __init__(self, root: Path, plan: dict):
        self.root = root
        self.plan = plan
        self.lock = threading.Lock()
        self.log_f = open(root / "progress.log", "a", buffering=1)

    def path(self, c: dict) -> Path:
        return self.root / c["set_dir"] / (op.cell_key(c["cell"]) + "__java.jsonl")

    def done_seeds(self, c: dict) -> set[int]:
        p = self.path(c)
        if not p.exists():
            return set()
        raw = p.read_bytes()
        if raw and not raw.endswith(b"\n"):
            # a game cut off mid-write by a kill: drop the partial line
            cut = raw.rfind(b"\n") + 1
            p.write_bytes(raw[:cut])
            self.log(f"truncated a partial line in {p.relative_to(self.root)}")
            raw = raw[:cut]
        seeds = set()
        for line in raw.decode().splitlines():
            if line.strip():
                r = json.loads(line)
                if "error" not in r:
                    seeds.add(r["seed"])
        return seeds

    def append(self, c: dict, rec: dict) -> None:
        with self.lock:
            p = self.path(c)
            p.parent.mkdir(parents=True, exist_ok=True)
            with open(p, "a") as f:
                f.write(json.dumps(rec) + "\n")
                f.flush()
                os.fsync(f.fileno())

    def log(self, msg: str) -> None:
        with self.lock:
            self.log_f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}\n")
            self.log_f.flush()


def git_head(path: Path, n: int = 10) -> str | None:
    try:
        return subprocess.run(["git", "-C", str(path), "rev-parse", f"--short={n}", "HEAD"],
                              capture_output=True, text=True, timeout=10).stdout.strip() or None
    except Exception:
        return None


def write_meta(root: Path, plan: dict, megamek_dir: str, megamek: str, driver_git: str | None,
               note: str) -> None:
    """One ``outcome_parity.py run``-form argv per (set dir, arm, policy): what
    ``parity_gate.build_reference`` checks the cells against."""
    by_dir: dict[str, dict] = {}
    for c in plan["cells"]:
        cell = c["cell"]
        d = by_dir.setdefault(c["set_dir"], {})
        k = (cell["arm"], cell.get("policy") or op.ENGAGE)
        d.setdefault(k, {"cell": cell, "units": []})["units"].append(cell["rl_unit"].split()[0])
    for sd, runs in by_dir.items():
        p = root / sd / "meta.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        meta = json.loads(p.read_text()) if p.exists() else {"runs": []}
        for (arm, policy), r in sorted(runs.items()):
            cell = r["cell"]
            argv = ["run", "--out", str(root / sd), "--megamek-dir", megamek_dir,
                    "--backends", "java", "--arms", arm, "--units", *r["units"],
                    "--board", cell["board"],
                    "--rl-start", *map(str, cell["rl_start"]), "--opp-start", *map(str, cell["opp_start"]),
                    "--max-rounds", str(cell["max_rounds"]), "--epsilon", str(cell["epsilon"])]
            if cell.get("standoff") is not None:
                argv += ["--standoff", str(cell["standoff"])]
            if policy != op.ENGAGE:
                argv += ["--policy", policy]
            wake = bool(cell.get("java_auto_wake_pilot", False))
            if wake:
                argv += ["--java-auto-wake-pilot"]
            meta["runs"].append({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "argv": argv,
                                 "git": driver_git, "megamek_git": megamek,
                                 "driver": "tools/validation/parity_recollect.py", "note": note,
                                 "rules_system": "Total Warfare (checked per game in the JVM log)",
                                 "forced_withdrawal": False,
                                 # the bridge's autoWakePilot (T-361 / T-800); the
                                 # 6463b6e96d reference of 2026-12-16 had it on
                                 "auto_wake_pilot": wake})
        p.write_text(json.dumps(meta, indent=1))


class Lane:
    """One JVM lane: plays (cell, seed) items from the shared queue."""

    def __init__(self, idx: int, port: int, megamek_dir: str, out: Out, logs_dir: Path,
                 stop: threading.Event, stats: dict, rotate: int = 25):
        self.idx, self.port, self.megamek_dir = idx, port, megamek_dir
        self.out, self.logs_dir, self.stop, self.stats = out, logs_dir, stop, stats
        self.rotate = rotate
        self.lane: op.JavaLane | None = None
        self.cur: str | None = None
        self.jvm_games = 0
        self.log_off = 0
        self.jvm_n = 0
        self.started = False

    def _log_path(self) -> Path:
        return Path(self.megamek_dir) / f"rl_java_{self.port}.log"

    def close(self) -> None:
        if self.lane is not None:
            self.lane.close()
        self.lane = None
        self.cur = None
        # keep the JVM's log with the records instead of in ../megamek (only a
        # log of a JVM this lane started: the port's file may be another run's)
        lp = self._log_path()
        if self.started and lp.exists():
            self.started = False
            self.logs_dir.mkdir(parents=True, exist_ok=True)
            dst = self.logs_dir / f"lane{self.idx}_jvm{self.jvm_n:03d}_{int(time.time())}.log"
            try:
                shutil.move(str(lp), dst)
                subprocess.run(["gzip", "-1", "-q", str(dst)], timeout=120, check=False)
            except OSError:
                pass

    def _read_log(self) -> str:
        lp = self._log_path()
        try:
            with open(lp, "rb") as f:
                f.seek(self.log_off)
                data = f.read()
            self.log_off += len(data)
            return data.decode("utf-8", "replace")
        except OSError:
            return ""

    def play(self, c: dict, seed: int) -> dict:
        dead = self.lane is not None and self.jvm_games and not (
            self.lane.java is not None and self.lane.java.is_alive())
        if (self.cur != c["id"] or self.lane is None or dead
                or (self.rotate and self.jvm_games >= self.rotate)):
            # a new JVM: another cell, a JVM that died between games, or the
            # rotation that bounds the size of its (debug-level) log
            self.close()
            self.lane = op.JavaLane(dict(c["cell"]), self.megamek_dir, self.port)
            self.cur = c["id"]
            self.jvm_games = 0
            self.log_off = 0
            self.jvm_n += 1
        self.started = True
        rec = self.lane.play(seed)
        self.jvm_games += 1
        seg = self._read_log()
        tw = len(TW_RE.findall(seg))
        npr = len(PRINCESS_RE.findall(seg))
        wd_off = len(WITHDRAW_OFF_RE.findall(seg))
        want_princess = c["cell"]["arm"] == "princess"
        rec["jvm_check"] = {"jvm_game": self.jvm_games, "tw_game_start": tw, "princess_joined": npr,
                            "withdrawal_off_lines": wd_off,
                            "ok": tw == 1 and npr == (1 if want_princess else 0)
                            and (wd_off > 0 or not want_princess)}
        return rec

    def run(self, q: "queue.Queue") -> None:
        try:
            while not self.stop.is_set():
                try:
                    c, seed = q.get_nowait()
                except queue.Empty:
                    return
                t0 = time.time()
                for attempt in range(4):
                    if self.stop.is_set():
                        return
                    try:
                        rec = self.play(c, seed)
                        break
                    except Exception as e:  # bridge drop, timeout, startup failure
                        self.out.log(f"lane {self.idx} retry {c['id']} seed {seed}: {type(e).__name__}: {e}")
                        self.close()
                        time.sleep(1.0 + attempt)
                else:
                    self.out.log(f"lane {self.idx} FAILED {c['id']} seed {seed} after 4 attempts (not written)")
                    with self.out.lock:
                        self.stats["failed"] += 1
                    continue
                rec["collected"] = time.strftime("%Y-%m-%d %H:%M:%S")
                rec["game_seconds"] = round(time.time() - t0, 1)
                self.out.append(c, rec)
                with self.out.lock:
                    self.stats["done"] += 1
                    self.stats["per_cell"][c["id"]] = self.stats["per_cell"].get(c["id"], 0) + 1
                    if not rec["jvm_check"]["ok"]:
                        self.stats["check_bad"] += 1
                if not rec["jvm_check"]["ok"]:
                    self.out.log(f"lane {self.idx} JVM CHECK {c['id']} seed {seed}: {rec['jvm_check']}")
        finally:
            self.close()


def cmd_run(args) -> int:
    root = Path(args.out).resolve()
    plan = json.loads((root / "plan.json").read_text())
    megamek_dir = str(Path(args.megamek_dir).resolve())
    megamek = git_head(Path(megamek_dir))
    dirty = subprocess.run(["git", "-C", megamek_dir, "status", "--porcelain", "--untracked-files=no"],
                           capture_output=True, text=True).stdout.strip()
    if args.expect_megamek and not (megamek or "").startswith(args.expect_megamek[:10]):
        raise SystemExit(f"megamek is at {megamek}, expected {args.expect_megamek}")
    driver_git = os.environ.get("RECOLLECT_PIN_COMMIT") or git_head(REPO)
    out = Out(root, plan)
    out.log(f"start: pid {os.getpid()} lanes {args.lanes} megamek {megamek}"
            f"{' (DIRTY tracked files)' if dirty else ''} driver {driver_git} code {REPO}")
    write_meta(root, plan, megamek_dir, megamek, driver_git,
               note=f"driver start pid {os.getpid()}, lanes {args.lanes}")

    q: queue.Queue = queue.Queue()
    need_total = 0
    for c in plan["cells"]:
        have = out.done_seeds(c)
        need = [s for s in cell_seeds(c) if s not in have]
        for s in need:
            q.put((c, s))
        need_total += len(need)
    if args.only or args.max_per_cell is not None:
        keep, per = [], {}
        while not q.empty():
            c, sd = q.get_nowait()
            if args.only and not re.search(args.only, c["id"]):
                continue
            per[c["id"]] = per.get(c["id"], 0) + 1
            if args.max_per_cell is None or per[c["id"]] <= args.max_per_cell:
                keep.append((c, sd))
        for it in keep:
            q.put(it)
        need_total = len(keep)
    if args.max_games is not None:
        items = []
        while not q.empty() and len(items) < args.max_games:
            items.append(q.get_nowait())
        q = queue.Queue()
        for it in items:
            q.put(it)
        need_total = len(items)
    out.log(f"queued {need_total} games")
    if need_total == 0:
        out.log("nothing to do")
        return 0

    from megamek_gym import workstation
    base = workstation.lease_port_blocks(1)
    if base is None:
        base = args.port
    out.log(f"ports {base}..{base + args.lanes - 1}")

    stop = threading.Event()
    stats = {"done": 0, "failed": 0, "check_bad": 0, "per_cell": {}}
    lanes = [Lane(i, base + i, megamek_dir, out, root / "jvm_logs", stop, stats, args.jvm_games)
             for i in range(args.lanes)]
    threads = [threading.Thread(target=ln.run, args=(q,), daemon=True) for ln in lanes]

    import signal

    def on_signal(signum, _frame):
        out.log(f"signal {signum}: stopping after the games in flight are abandoned")
        stop.set()
        for ln in lanes:
            try:
                if ln.lane is not None:
                    ln.lane.close()
            except Exception:
                pass

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)
    t0 = time.time()
    for t in threads:
        t.start()
    last = 0.0
    while any(t.is_alive() for t in threads):
        time.sleep(2)
        if time.time() - last >= args.report_every:
            last = time.time()
            el = time.time() - t0
            d = stats["done"]
            rate = d / el * 3600 if el > 0 else 0
            left = need_total - d - stats["failed"]
            eta = left / (d / el) if d else float("nan")
            out.log(f"progress {d}/{need_total} this start ({stats['failed']} failed, "
                    f"{stats['check_bad']} jvm-check bad), {rate:.0f} games/h, "
                    f"ETA {eta / 3600:.2f} h")
    for t in threads:
        t.join(timeout=60)
    el = time.time() - t0
    out.log(f"finished this start: {stats['done']} games in {el / 3600:.2f} h, "
            f"{stats['failed']} failed, {stats['check_bad']} jvm-check bad"
            f"{' (stopped)' if stop.is_set() else ''}")
    return 1 if stats["failed"] or stop.is_set() else 0


def cmd_status(args) -> int:
    root = Path(args.out)
    plan = json.loads((root / "plan.json").read_text())
    out_tot = need_tot = 0
    grp_done: dict[str, list[int]] = {}
    for c in plan["cells"]:
        p = root / c["set_dir"] / (op.cell_key(c["cell"]) + "__java.jsonl")
        n = 0
        bad = 0
        if p.exists():
            for line in p.read_text().splitlines():
                if line.strip().endswith("}"):
                    try:
                        r = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    n += int(r.get("seed") in cell_seeds(c))
                    bad += int(not r.get("jvm_check", {}).get("ok", False))
        out_tot += min(n, c["games"])
        need_tot += c["games"]
        g = grp_done.setdefault(c["group"], [0, 0, 0])
        g[0] += min(n, c["games"])
        g[1] += c["games"]
        g[2] += bad
    for g, (d, n, bad) in grp_done.items():
        mark = "done" if d >= n else ("part" if d else "    ")
        print(f"{mark} {g:58} {d:>5}/{n:<5}{f'  jvm-check bad {bad}' if bad else ''}")
    print(f"total {out_tot}/{need_tot} games ({100 * out_tot / need_tot:.1f} %)")
    lp = root / "progress.log"
    if lp.exists():
        tail = [ln for ln in lp.read_text().splitlines() if "progress" in ln or "start" in ln]
        if tail:
            print(tail[-1])
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--out", required=True)
    p.add_argument("--reference", default=str(REFERENCE))
    p.add_argument("--counts", default=None, help='JSON {"princess:2": 200, ...} overriding COUNTS')
    p.add_argument("--force", action="store_true")
    p.set_defaults(fn=cmd_plan)
    r = sub.add_parser("run")
    r.add_argument("--out", required=True)
    r.add_argument("--megamek-dir", required=True)
    r.add_argument("--lanes", type=int, default=4, help="JVMs at once (may change on every restart)")
    r.add_argument("--jvm-games", type=int, default=25, help="games per JVM before a fresh one (log size)")
    r.add_argument("--max-games", type=int, default=None, help="stop after this many games (a timing sample)")
    r.add_argument("--only", default=None, help="regex on cell ids: play only these (a sample)")
    r.add_argument("--max-per-cell", type=int, default=None, help="at most this many seeds per cell (a sample)")
    r.add_argument("--expect-megamek", default=None, help="refuse unless ../megamek HEAD starts with this")
    r.add_argument("--port", type=int, default=27000, help="only when the workstation system is off")
    r.add_argument("--report-every", type=float, default=300.0, help="seconds between progress lines")
    r.set_defaults(fn=cmd_run)
    s = sub.add_parser("status")
    s.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_status)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "run":
        # A workstation job: waits for room in the memory budget, runs capped; the
        # JVMs are children, so the cap covers them (about 0.8 GB each, measured
        # in the entry). MEGAMEK_WS_MEM overrides.
        from megamek_gym import workstation
        workstation.ensure_job("tool", default_workers=4, base_gb=1.0, per_worker_gb=1.0)
    sys.exit(main())
