"""Whole-game parity gate: a sim tree against stored Java cells, read through an
accepted table (validation-gap audit plan item 3).

Two subcommands of ``outcome_parity.py``:

``reference build``  reads the stored Java records named in
    ``tools/validation/parity_sources.json`` (under ``runs/``, gitignored),
    checks every set's settings against its ``meta.json`` / ``provenance.json``
    and every record's policy seed, and writes the small checked-in summary
    ``tools/validation/parity_reference.json``: per cell (arm, units, board,
    start pair, policy) the Java outcome, ending and round-cap counts, the
    scalar panel's sufficient statistics, the seeds used and each source file's
    sha256 / megamek commit. The gate needs only this file, so it runs on a
    fresh checkout or on the box.

``gate``  plays every reference cell in the sim (seeds 0..sim_games-1, fixed
    per cell in the reference, so two trees play the same seeds), pools the
    start pairs of a group (arm, units, board, policy) with equal weights and
    reads each group's WIN / LOSS / DRAW / CAP (round cap reached: the stall
    ending) gap, sim - Java, against ``docs/experiments/parity_accepted.json``.

Verdicts per group (one line each, every run):
  ``ok``        no quantity flagged, none moved
  ``KNOWN``     a flagged gap that was accepted with a cause (branch B); printed
                with its cause on every run, never silently
  ``MOVED``     a quantity's gap moved >= MOVE_POINTS from the accepted gap
                (toward / away from Java)
  ``BRANCH``    a quantity became flagged (A -> B) or stopped being flagged
                (B -> A)
  ``NEW``       a group the accepted table does not have
  ``UNATTRIBUTED``  an accepted branch-B group without a cause
  ``CRASH``     a sim game raised
  ``REFUSED``   a move from inside a building stopped before a step Java
                compiles to MOVE_ILLEGAL (``game_movement._inside_move_steps``,
                a guard: the sim planned it with other elevations than it
                executes it with)
Exit status 1 when any group is MOVED / BRANCH / NEW / UNATTRIBUTED / CRASH /
REFUSED, else 0. A sim-rule branch names every MOVED / BRANCH group in its
entry with a cause or a docs/TODO.md row before review; it does not re-record the
table to make the gate pass (``--record`` is for after the review, on the
integrated tree).

"Flagged" is the report's pre-registered rule: |z| >= 2.58 and |gap| >= 3
points. Not a pytest: the comparison is statistical, and a correct port may move
a cell away from Java by unmasking another gap.

Panel quantities derived from the ammunition count (``rounds firing ammo``) are
left out of the gate: the Java bridge reports the rounds of a bin in a destroyed
location as usable (docs/experiments/2026-11-28-urbanmech-ac10-fire-rate.md), so
the two backends' counts mean different things. Outcome shares are unaffected.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import outcome_parity as op

REPO = op.REPO
SOURCES = REPO / "tools" / "validation" / "parity_sources.json"
REFERENCE = REPO / "tools" / "validation" / "parity_reference.json"
ACCEPTED = REPO / "docs" / "experiments" / "parity_accepted.json"

QUANTITIES = ("WIN", "LOSS", "DRAW", "CAP")
MOVE_POINTS = 5.0
Z_FLAG = op.Z_OUTCOME
MIN_GAP = op.MIN_GAP
# panel rows not compared: Java's ammunition count includes bins in destroyed locations
EXCLUDED_SCALARS = ("rl rounds firing ammo (share)", "opp rounds firing ammo (share)")
SIM_FACTOR, SIM_MIN, SIM_MAX = 2, 300, 800      # sim games per cell: 2 x Java, clamped
CHUNK = 20                                       # seeds per worker task


# ---------------------------------------------------------------------------
# Cell names
# ---------------------------------------------------------------------------

def group_key(cell: dict) -> str:
    return op.cell_key(cell)


def cell_id(cell: dict) -> str:
    (a, b), (c, d) = cell["rl_start"], cell["opp_start"]
    return f"{group_key(cell)}__rl{a}-{b}_opp{c}-{d}"


def sim_games_for(n_java: int) -> int:
    return max(SIM_MIN, min(SIM_MAX, SIM_FACTOR * n_java))


# ---------------------------------------------------------------------------
# Per-cell statistics (same form from records of either backend)
# ---------------------------------------------------------------------------

def cell_stats(recs: list[dict], merge_crew: bool) -> dict:
    """Counts and sufficient statistics of one backend's games of a cell."""
    recs = [r for r in recs if "error" not in r]
    n = len(recs)
    out = Counter(r["outcome"] for r in recs)
    ends = Counter(op.end_label(r, merge_crew) for r in recs)
    scal = {}
    for name, fn in op.SCALARS:
        if name in EXCLUDED_SCALARS:
            continue
        m, sd, k = op._mean_sd([fn(r) for r in recs])
        scal[name] = [k, m, sd]
    # a part of a skid into a unit the port does not follow (outcome_parity
    # .skid_unported); a skid that ends against a building is ported (B2) and
    # counted apart
    skid_stops = sum(v for r in recs for k, v in (r.get("rolls") or {}).items()
                     if k.startswith("skid_") and k.endswith("_unported"))
    skid_buildings = sum(v for r in recs for k, v in (r.get("rolls") or {}).items()
                         if k.startswith("skid_") and k.endswith("_building"))
    # what the port does not follow around a unit inside a building: a move
    # out of it without Java's exit rules (scope step B3; game_movement
    # ._execute_move ``unported``), Princess's attack at the building of the
    # RL unit inside it (ported in B4: the sim makes the attack, nothing flags it; kept for older records)
    exits = sum(v for r in recs for k, v in (r.get("rolls") or {}).items()
                if k.startswith("exit_") and k.endswith("_unported"))
    bldg_attacks = sum(v for r in recs for k, v in (r.get("rolls") or {}).items()
                       if k.startswith("bldg_attack_") and k.endswith("_unported"))
    # moves from inside stopped before a step Java compiles to MOVE_ILLEGAL
    # (game_movement._inside_move_steps ``refused_step``): a guard that the
    # sim's planning and execution disagree; fails the gate (REFUSED)
    refused = sum(v for r in recs for k, v in (r.get("rolls") or {}).items()
                  if k.startswith("refused_"))
    return {"n": n, "outcome": {o: out.get(o, 0) for o in ("WIN", "LOSS", "DRAW")},
            "cap": sum(1 for r in recs if r["truncated"]),
            "endings": dict(sorted(ends.items())), "scalars": scal, "skid_stops": skid_stops,
            "skid_buildings": skid_buildings, "exits": exits, "bldg_attacks": bldg_attacks,
            "refused_steps": refused}


def _count(st: dict, q: str) -> int:
    return st["cap"] if q == "CAP" else st["outcome"][q]


def _share_var(k: int, n: int) -> tuple[float, float]:
    """Share (points) and its variance; the variance uses (k+0.5)/(n+1) so that
    an empty or full class does not have zero variance."""
    p = k / n
    pa = (k + 0.5) / (n + 1)
    return 100 * p, 1e4 * pa * (1 - pa) / n


def group_quantities(cells: list[tuple[dict, dict]]) -> dict:
    """{q: {sim, java, gap, z, flagged}} over the cells of a group, each start
    pair weighted equally on both sides. *cells* = [(sim stats, java stats)]."""
    res = {}
    k = len(cells)
    for q in QUANTITIES:
        ps = [_share_var(_count(s, q), s["n"]) for s, _ in cells]
        pj = [_share_var(_count(j, q), j["n"]) for _, j in cells]
        sim = sum(p for p, _ in ps) / k
        java = sum(p for p, _ in pj) / k
        var = (sum(v for _, v in ps) + sum(v for _, v in pj)) / (k * k)
        gap = sim - java
        z = gap / math.sqrt(var) if var > 0 else 0.0
        res[q] = {"sim": round(sim, 2), "java": round(java, 2), "gap": round(gap, 2),
                  "z": round(z, 2), "flagged": bool(abs(z) >= Z_FLAG and abs(gap) >= MIN_GAP)}
    return res


def panel_flags(sim: dict, java: dict) -> list[str]:
    """Scalar rows of one cell with |Welch z| >= Z_METRIC (information only)."""
    out = []
    for name, (nj, mj, sj) in java["scalars"].items():
        ns, ms, ss = sim["scalars"].get(name, [0, None, None])
        if not ns or not nj or ms is None or mj is None:
            continue
        se = math.sqrt(ss * ss / ns + sj * sj / nj)
        if abs(ms - mj) <= 1e-9 * max(1.0, abs(ms), abs(mj)):
            continue
        z = (ms - mj) / max(se, 1e-9)
        if abs(z) >= op.Z_METRIC:
            out.append(f"{name}: sim {ms:.2f} vs java {mj:.2f} (z={z:+.1f})")
    return out


# ---------------------------------------------------------------------------
# reference build
# ---------------------------------------------------------------------------

def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def _run_parser():
    import argparse
    ap = argparse.ArgumentParser(add_help=False)
    for k in ("--out", "--megamek-dir", "--board", "--policy", "--backends", "--port"):
        ap.add_argument(k, default=None, nargs="+" if k == "--backends" else None)
    ap.add_argument("--arms", nargs="+", default=["princess", "dual"])
    ap.add_argument("--units", nargs="*", default=None)
    ap.add_argument("--pairings", nargs="*", default=None)
    ap.add_argument("--rl-start", type=int, nargs=2, default=list(op.DEFAULT_RL_START))
    ap.add_argument("--opp-start", type=int, nargs=2, default=list(op.DEFAULT_OPP_START))
    ap.add_argument("--max-rounds", type=int, default=op.DEFAULT_MAX_ROUNDS)
    ap.add_argument("--epsilon", type=float, default=op.EPSILON)
    ap.add_argument("--standoff", type=int, default=None)
    ap.add_argument("--java-forced-withdrawal", action="store_true")
    ap.add_argument("--java-auto-wake-pilot", action="store_true")
    ap.add_argument("--java-fresh-jvm", action="store_true")
    return ap


def _meta_java_runs(meta: dict) -> list[dict]:
    """The Java collection runs of a meta.json, argv parsed. A leading ``X Y``
    before ``run`` is the parking wrapper's hex (policy park:X,Y)."""
    out = []
    for r in meta.get("runs", []):
        argv = list(r["argv"])
        policy = op.ENGAGE
        if len(argv) >= 3 and argv[2] == "run" and all(re.fullmatch(r"-?\d+", a) for a in argv[:2]):
            policy = f"park:{argv[0]},{argv[1]}"
            argv = argv[2:]
        if not argv or argv[0] != "run":
            continue
        a, _ = _run_parser().parse_known_args(argv[1:])
        if a.backends is not None and "java" not in a.backends:
            continue
        out.append({"time": r.get("time"), "git": r.get("git"), "megamek": r.get("megamek_git"),
                    "args": a, "policy": a.policy or policy, "auto_wake": run_auto_wake(r, a)})
    return out


def run_auto_wake(run: dict, args) -> bool:
    """Whether a meta.json Java run had the bridge's ``autoWakePilot`` on
    (T-361 / T-800). A run that does not say (no ``auto_wake_pilot`` key, no
    ``--java-auto-wake-pilot``) was collected before 2026-12-17, when
    ``outcome_parity.JavaLane`` always passed it on."""
    if "auto_wake_pilot" in run:
        return bool(run["auto_wake_pilot"])
    return True


def _check_meta_run(run: dict, cell: dict, auto_wake: bool = False) -> list[str]:
    a = run["args"]
    errs = []
    want = {"board": cell["board"], "rl_start": list(cell["rl_start"]), "opp_start": list(cell["opp_start"]),
            "max_rounds": cell["max_rounds"], "epsilon": cell["epsilon"], "standoff": cell["standoff"],
            "policy": cell["policy"]}
    got = {"board": a.board or op.DEFAULT_BOARD, "rl_start": list(a.rl_start), "opp_start": list(a.opp_start),
           "max_rounds": a.max_rounds, "epsilon": a.epsilon, "standoff": a.standoff, "policy": run["policy"]}
    for k, v in want.items():
        if got[k] != v:
            errs.append(f"{k}: meta {got[k]!r} != cell {v!r}")
    if a.java_forced_withdrawal:
        errs.append("forced withdrawal on")
    if run["auto_wake"] != auto_wake:
        errs.append(f"auto-wake {'on' if run['auto_wake'] else 'off'}, the set says "
                    f"{'on' if auto_wake else 'off'}")
    if a.pairings:
        errs.append("pairings run (not a mirror)")
    return errs


def _covers(run: dict, cell: dict) -> bool:
    a = run["args"]
    if cell["arm"] not in a.arms:
        return False
    if a.units:
        return any(cell["rl_unit"].lower().startswith(u.lower()) for u in a.units)
    return True


def build_reference(sources_path: Path, runs_dir: Path) -> dict:
    src = json.loads(Path(sources_path).read_text())
    ok_mm = src["megamek_ok"]
    cells: dict[str, dict] = {}
    problems: list[str] = []
    for st in src["sets"]:
        d = runs_dir / "outcome_parity" / st["dir"]
        meta_p, prov_p = d / "meta.json", d / "provenance.json"
        meta_runs = _meta_java_runs(json.loads(meta_p.read_text())) if meta_p.exists() else None
        prov = json.loads(prov_p.read_text()) if prov_p.exists() else None
        if meta_runs is None and prov is None:
            problems.append(f"{st['dir']}: neither meta.json nor provenance.json")
            continue
        # the bridge's autoWakePilot the set was collected with (T-361 / T-800):
        # off unless the sources file says on; every record must agree
        set_wake = bool(st.get("auto_wake_pilot", False))
        for arm in st["arms"]:
            for u in st["units"]:
                unit = op._unit_by_prefix(u)
                cell = {"arm": arm, "rl_unit": unit, "opp_unit": unit, "board": st["board"],
                        "rl_start": list(st["rl_start"]), "opp_start": list(st["opp_start"]),
                        "max_rounds": st.get("max_rounds", op.DEFAULT_MAX_ROUNDS),
                        "epsilon": st.get("epsilon", op.EPSILON), "standoff": st.get("standoff"),
                        "policy": st.get("policy", op.ENGAGE)}
                cid = cell_id(cell)
                fname = op.cell_key({**cell, "policy": op.ENGAGE}) + "__java.jsonl"
                path = d / fname
                if not path.exists():
                    path = d / (op.cell_key(cell) + "__java.jsonl")
                where = f"outcome_parity/{st['dir']}/{path.name}"
                if not path.exists():
                    problems.append(f"{where}: missing")
                    continue
                # settings and megamek commit
                if meta_runs is not None:
                    runs = [r for r in meta_runs if _covers(r, cell)]
                    if not runs:
                        problems.append(f"{where}: no Java run in meta.json covers {cid}")
                        continue
                    errs = [e for r in runs for e in _check_meta_run(r, cell, set_wake)]
                    mms = sorted({r["megamek"] for r in runs})
                    tool = sorted({r["git"] for r in runs if r["git"]})
                    when = sorted({r["time"][:10] for r in runs if r["time"]})
                else:
                    pc = prov["cell"]
                    errs = [f"{k}: provenance {pc[k]!r} != cell {cell[k]!r}"
                            for k in ("arm", "board", "rl_start", "opp_start", "max_rounds", "epsilon",
                                      "standoff", "policy") if pc.get(k) != cell[k]]
                    if pc.get("java_forced_withdrawal"):
                        errs.append("forced withdrawal on")
                    wake = [bool(pc.get("java_auto_wake_pilot", True))]
                    if wake != [set_wake]:
                        errs.append(f"auto-wake {wake[0]}, the set says {set_wake}")
                    mms, tool, when = [prov["megamek"]], [prov.get("tool_git")], [prov.get("collected")]
                errs += [f"megamek {m} not in megamek_ok" for m in mms if m not in ok_mm]
                if errs:
                    problems.append(f"{where}: " + "; ".join(errs))
                    continue
                recs = op.load_jsonl(path)
                bad = []
                for r in recs:
                    if r.get("backend") != "java" or "error" in r:
                        bad.append(f"seed {r.get('seed')}: {r.get('error', r.get('backend'))}")
                    elif r["rounds"] > cell["max_rounds"] + 1:     # a capped game ends in round cap + 1
                        bad.append(f"seed {r['seed']}: {r['rounds']} rounds")
                    elif r.get("standoff_rl") != op.rl_policy_state(cell, r["seed"]).standoff:
                        bad.append(f"seed {r['seed']}: standoff {r.get('standoff_rl')} is not the policy seed's")
                    elif prov is not None and prov.get("arm_tag") and r.get("arm") != prov["arm_tag"]:
                        bad.append(f"seed {r['seed']}: arm tag {r.get('arm')!r}")
                    elif bool(r.get("java_auto_wake_pilot", True)) != set_wake:
                        # a record without the field predates T-800 (auto-wake on)
                        bad.append(f"seed {r['seed']}: auto-wake {r.get('java_auto_wake_pilot', True)}")
                if len({r["seed"] for r in recs}) != len(recs):
                    bad.append("a seed twice in one file")
                if bad:
                    problems.append(f"{where}: {len(bad)} bad records, first: {bad[0]}")
                    continue
                ent = cells.setdefault(cid, {"cell": cell, "recs": {}, "sources": []})
                used = 0
                for r in recs:
                    if r["seed"] not in ent["recs"]:
                        ent["recs"][r["seed"]] = r
                        used += 1
                ent["sources"].append({"path": where, "sha256": _sha256(path), "games": len(recs),
                                       "used": used, "megamek": ",".join(m or "?" for m in mms),
                                       "auto_wake_pilot": set_wake,
                                       "tool_git": ",".join(t or "?" for t in tool),
                                       "collected": ",".join(w or "?" for w in when)})
    if problems:
        raise SystemExit("reference build refused:\n  " + "\n  ".join(problems))
    out_cells = {}
    for cid in sorted(cells):
        ent = cells[cid]
        recs = [ent["recs"][s] for s in sorted(ent["recs"])]
        merge = not all(r.get("crew_end_exact") for r in recs)
        seeds = sorted(ent["recs"])
        ranges, lo = [], seeds[0]
        for a, b in zip(seeds, seeds[1:] + [None]):
            if b != a + 1:
                ranges.append([lo, a])
                lo = b
        out_cells[cid] = {"group": group_key(ent["cell"]), "cell": ent["cell"],
                          "sim_games": sim_games_for(len(recs)), "merge_crew": merge,
                          "java_seeds": ranges, "sources": ent["sources"],
                          "java": cell_stats(recs, merge)}
    return {"built": time.strftime("%Y-%m-%d %H:%M:%S"), "tool_git": op._git_head(REPO),
            "sources_file": str(Path(sources_path).resolve().relative_to(REPO))
            if Path(sources_path).resolve().is_relative_to(REPO) else str(sources_path),
            "excluded": src.get("excluded", []), "megamek_ok": ok_mm,
            "sim_games_rule": f"{SIM_FACTOR} x Java games, clamped to [{SIM_MIN}, {SIM_MAX}]",
            "cells": out_cells}


def cmd_reference_build(args) -> int:
    runs_dir = Path(args.runs_dir) if args.runs_dir else _default_runs_dir()
    ref = build_reference(Path(args.sources), runs_dir)
    Path(args.out).write_text(json.dumps(ref, indent=1, sort_keys=False) + "\n")
    groups = Counter(c["group"] for c in ref["cells"].values())
    n_java = sum(c["java"]["n"] for c in ref["cells"].values())
    n_sim = sum(c["sim_games"] for c in ref["cells"].values())
    print(f"{len(ref['cells'])} cells in {len(groups)} groups, {n_java} Java games; "
          f"the gate plays {n_sim} sim games -> {args.out}")
    return 0


def _default_runs_dir() -> Path:
    """<repo>/runs, or the main checkout's runs/ from a worktree."""
    own = REPO / "runs"
    if (own / "outcome_parity").exists():
        return own
    try:
        common = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--git-common-dir"],
                                capture_output=True, text=True, timeout=10).stdout.strip()
        main = (REPO / common).resolve().parent / "runs"
        if (main / "outcome_parity").exists():
            return main
    except Exception:
        pass
    return own


# ---------------------------------------------------------------------------
# gate
# ---------------------------------------------------------------------------

def _gate_worker(task):
    cid, cell, seeds = task
    return cid, op._sim_worker((cell, seeds))


def play_reference(ref: dict, cids: list[str], workers: int, progress=True) -> dict[str, list[dict]]:
    tasks = []
    for cid in cids:
        c = ref["cells"][cid]
        seeds = list(range(c["sim_games"]))
        tasks += [(cid, c["cell"], seeds[i:i + CHUNK]) for i in range(0, len(seeds), CHUNK)]
    # longest cells first so the pool does not end on one slow cell
    tasks.sort(key=lambda t: ("downtown" not in t[0], t[0]))
    recs: dict[str, list[dict]] = defaultdict(list)
    t0, done, last = time.time(), 0, 0.0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_gate_worker, t) for t in tasks]
        for f in as_completed(futs):
            cid, part = f.result()
            recs[cid] += part
            done += 1
            if progress and time.time() - last > 60:
                last = time.time()
                print(f"  [{time.time() - t0:5.0f}s] {done}/{len(tasks)} tasks", flush=True)
    for v in recs.values():
        v.sort(key=lambda r: r["seed"])
    return recs


def evaluate(ref: dict, sim_recs: dict[str, list[dict]]) -> dict:
    """Per group: quantities, sim errors, skid stops, panel flags, per-cell rows."""
    by_group: dict[str, list[str]] = defaultdict(list)
    for cid in sim_recs:
        by_group[ref["cells"][cid]["group"]].append(cid)
    res = {}
    for g, cids in sorted(by_group.items()):
        pairs, cells, errors, panel, skid, n_sim = [], {}, 0, 0, 0, 0
        exits = bldg_attacks = skid_bldg = refused = 0
        for cid in sorted(cids):
            c = ref["cells"][cid]
            recs = sim_recs[cid]
            errors += sum(1 for r in recs if "error" in r)
            s = cell_stats(recs, c["merge_crew"])
            j = c["java"]
            pairs.append((s, j))
            pf = panel_flags(s, j)
            panel += len(pf)
            skid += s["skid_stops"]
            exits += s.get("exits", 0)
            skid_bldg += s.get("skid_buildings", 0)
            bldg_attacks += s.get("bldg_attacks", 0)
            refused += s.get("refused_steps", 0)
            n_sim += s["n"]
            cells[cid] = {"quantities": group_quantities([(s, j)]), "panel_flags": pf,
                          "n_sim": s["n"], "n_java": j["n"]}
        res[g] = {"quantities": group_quantities(pairs) if all(s["n"] for s, _ in pairs) else {},
                  "n_sim": n_sim, "n_java": sum(j["n"] for _, j in pairs), "pairs": len(pairs),
                  "sim_errors": errors, "refused_steps": refused, "panel_flags": panel,
                  "skid_stops_per_1000": round(1000 * skid / max(1, n_sim), 1),
                  "skid_buildings_per_1000": round(1000 * skid_bldg / max(1, n_sim), 1),
                  "exits_per_1000": round(1000 * exits / max(1, n_sim), 1),
                  "bldg_attacks_per_1000": round(1000 * bldg_attacks / max(1, n_sim), 1),
                  "cells": cells}
    return res


def verdicts(res: dict, accepted: dict | None) -> dict:
    """{group: (verdict, [details])}."""
    acc = (accepted or {}).get("groups", {})
    out = {}
    for g, r in res.items():
        a = acc.get(g)
        det = []
        if r["sim_errors"]:
            out[g] = ("CRASH", [f"{r['sim_errors']} sim games raised"])
            continue
        if r.get("refused_steps"):
            out[g] = ("REFUSED", [f"{r['refused_steps']} moves from inside stopped before a step "
                                  "Java compiles to MOVE_ILLEGAL (game_movement._inside_move_steps: "
                                  "planned and executed with different elevations)"])
            continue
        q = r["quantities"]
        flagged = {k for k, v in q.items() if v["flagged"]}
        if a is None:
            out[g] = ("NEW", [f"not in the accepted table; flagged now: {', '.join(sorted(flagged)) or 'none'}"])
            continue
        aq = a["quantities"]
        aflag = {k for k, v in aq.items() if v["flagged"]}
        moved = []
        for k in QUANTITIES:
            d = q[k]["gap"] - aq[k]["gap"]
            if abs(d) >= MOVE_POINTS:
                way = "toward" if abs(q[k]["gap"]) < abs(aq[k]["gap"]) else "away from"
                moved.append(f"{k} gap {aq[k]['gap']:+.1f} -> {q[k]['gap']:+.1f} ({d:+.1f}, {way} Java)")
        branch = []
        for k in sorted(flagged - aflag):
            branch.append(f"{k} now flagged (gap {q[k]['gap']:+.1f}, z {q[k]['z']:+.1f})")
        for k in sorted(aflag - flagged):
            branch.append(f"{k} no longer flagged (gap {q[k]['gap']:+.1f}, z {q[k]['z']:+.1f})")
        new_status = "B" if flagged else "A"
        if branch:
            det = [f"branch {a['status']} -> {new_status}"] + branch + moved
            out[g] = ("BRANCH", det)
        elif moved:
            out[g] = ("MOVED", moved)
        elif a["status"] == "B" and not a.get("cause"):
            out[g] = ("UNATTRIBUTED", ["accepted as a known gap without a cause"])
        elif a["status"] == "B":
            out[g] = ("KNOWN", [a["cause"]])
        else:
            out[g] = ("ok", [])
    return out


FAILING = ("CRASH", "REFUSED", "NEW", "BRANCH", "MOVED", "UNATTRIBUTED")


def _fmt_q(v: dict, a: dict | None) -> str:
    mark = "*" if v["flagged"] else " "
    s = f"{v['gap']:+6.1f}{mark}"
    if a is not None:
        s += f"({v['gap'] - a['gap']:+5.1f})"
    return s


def format_gate(res: dict, verd: dict, accepted: dict | None, verbose: bool = False) -> str:
    acc = (accepted or {}).get("groups", {})
    w = max(len(g) for g in res) if res else 10
    head = (f"{'group':<{w}} {'pairs':>5} {'n sim/java':>11}  "
            + "  ".join(f"{q + ' gap (move)':>14}" for q in QUANTITIES) + "  verdict")
    lines = [head, "-" * len(head)]
    for g, r in res.items():
        v, det = verd[g]
        a = acc.get(g, {}).get("quantities")
        qs = "  ".join(f"{_fmt_q(r['quantities'][q], a.get(q) if a else None):>14}" if r["quantities"] else f"{'-':>14}"
                       for q in QUANTITIES)
        lines.append(f"{g:<{w}} {r['pairs']:>5} {r['n_sim']:>5}/{r['n_java']:<5}  {qs}  {v}")
        if verbose:
            for cid, c in r["cells"].items():
                cq = c["quantities"]
                lines.append(f"    {cid.split('__')[-1]:<{w - 4}} {'':>5} {c['n_sim']:>5}/{c['n_java']:<5}  "
                             + "  ".join(f"{_fmt_q(cq[q], None):>14}" for q in QUANTITIES))
                for pf in c["panel_flags"]:
                    lines.append(f"        panel: {pf}")
    lines.append("")
    lines.append("gap = sim - Java, points, start pairs pooled with equal weights; * = flagged "
                 f"(|z| >= {Z_FLAG}, |gap| >= {MIN_GAP:g}); (move) = gap - accepted gap; MOVED at |move| >= {MOVE_POINTS:g}")
    for kind in ("KNOWN", "UNATTRIBUTED", "CRASH", "REFUSED", "NEW", "BRANCH", "MOVED"):
        rows = [(g, det) for g, (v, det) in verd.items() if v == kind]
        if not rows:
            continue
        lines.append("")
        lines.append(f"{kind} ({len(rows)}):")
        for g, det in rows:
            lines.append(f"  {g}")
            for d in det:
                lines.append(f"      {d}")
            if kind == "KNOWN" and acc.get(g, {}).get("ref"):
                lines.append(f"      see {acc[g]['ref']}")
    info = [(g, r) for g, r in res.items() if r["skid_stops_per_1000"]]
    if info:
        lines.append("")
        lines.append("skids where the port stops short of Java (a part of a skid into a unit "
                     "not ported), per 1000 sim games: "
                     + ", ".join(f"{g} {r['skid_stops_per_1000']:g}" for g, r in info))
    info = [(g, r) for g, r in res.items() if r.get("skid_buildings_per_1000")]
    if info:
        lines.append("")
        lines.append("skids that end against a building (ported, B2), per 1000 sim games: "
                     + ", ".join(f"{g} {r['skid_buildings_per_1000']:g}" for g, r in info))
    info = [(g, r) for g, r in res.items() if r.get("exits_per_1000")]
    if info:
        lines.append("")
        lines.append("moves out of a building without Java's exit rules (B3), per 1000 sim games: "
                     + ", ".join(f"{g} {r['exits_per_1000']:g}" for g, r in info))
    info = [(g, r) for g, r in res.items() if r.get("bldg_attacks_per_1000")]
    if info:
        lines.append("")
        lines.append("Princess's physical attacks at the building of the RL unit inside it (not "
                     "ported, B4 / B5), per 1000 sim games: "
                     + ", ".join(f"{g} {r['bldg_attacks_per_1000']:g}" for g, r in info))
    return "\n".join(lines)


def _tree_desc() -> dict:
    def git(*a):
        try:
            return subprocess.run(["git", "-C", str(REPO), *a], capture_output=True, text=True,
                                  timeout=10).stdout.strip()
        except Exception:
            return None
    from megamek_gym.sim import movement
    return {"commit": git("rev-parse", "--short=10", "HEAD"), "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
            # the sim is what the gate measures: uncommitted changes under megamek_gym/
            "sim_dirty": bool(git("status", "--porcelain", "--", "megamek_gym")),
            "pathfind": movement.pathfind_status().get("form")}


def record_accepted(res: dict, old: dict | None, causes: dict, ref_sha: str,
                    tree: dict | None = None) -> dict:
    old_g = (old or {}).get("groups", {})
    groups = {}
    for g, r in res.items():
        q = r["quantities"]
        status = "B" if any(v["flagged"] for v in q.values()) else "A"
        ent = {"status": status, "quantities": q, "n_sim": r["n_sim"], "n_java": r["n_java"],
               "pairs": r["pairs"], "panel_flags": r["panel_flags"]}
        if status == "B":
            c = causes.get(g) or {}
            prev = old_g.get(g, {})
            ent["cause"] = c.get("cause", prev.get("cause", "")) if isinstance(c, dict) else c
            ent["ref"] = c.get("ref", prev.get("ref", "")) if isinstance(c, dict) else prev.get("ref", "")
        groups[g] = ent
    return {"recorded": {"date": time.strftime("%Y-%m-%d"), "tree": tree or _tree_desc(),
                         "reference_sha256": ref_sha},
            "rule": {"flag": f"|z| >= {Z_FLAG} and |gap| >= {MIN_GAP:g} points",
                     "moved": f"|gap - accepted gap| >= {MOVE_POINTS:g} points",
                     "status": "A = no quantity flagged; B = a known gap, accepted with a cause (printed every run)"},
            "groups": groups}


def cmd_gate(args) -> int:
    ref_path = Path(args.reference)
    ref = json.loads(ref_path.read_text())
    ref_sha = _sha256(ref_path)
    accepted = json.loads(Path(args.accepted).read_text()) if Path(args.accepted).exists() else None
    cids = sorted(ref["cells"])
    if args.only:
        rx = re.compile(args.only)
        cids = [c for c in cids if rx.search(c)]
    if not cids:
        print("no cell matches", args.only)
        return 2
    if args.sim_records:
        # a kept run (--out): re-read it instead of playing (its tree is the one recorded)
        src = Path(args.sim_records)
        tree = json.loads((src / "tree.json").read_text())
    else:
        tree = _tree_desc()
    print(f"tree {tree['commit']} ({tree['branch']}{', sim uncommitted' if tree['sim_dirty'] else ''}), pathfinder {tree['pathfind']}; "
          f"{len(cids)} cells, {sum(ref['cells'][c]['sim_games'] for c in cids)} sim games, {args.workers} workers",
          flush=True)
    if accepted and accepted["recorded"].get("reference_sha256") != ref_sha:
        print(f"WARNING: the accepted table was recorded on reference {accepted['recorded'].get('reference_sha256')}, "
              f"this reference is {ref_sha}", flush=True)
    t0 = time.time()
    if args.sim_records:
        recs = {}
        for cid in cids:
            f = src / f"{cid}__sim.jsonl"
            if not f.exists():
                print(f"{f}: missing")
                return 2
            recs[cid] = op.load_jsonl(f)
            if [r["seed"] for r in recs[cid]] != list(range(ref["cells"][cid]["sim_games"])):
                print(f"{f}: not the reference's seeds")
                return 2
        elapsed = float(tree.get("elapsed_s", 0))
    else:
        recs = play_reference(ref, cids, args.workers)
        elapsed = time.time() - t0
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        for cid, rs in recs.items():
            op.write_jsonl(out / f"{cid}__sim.jsonl", rs)
        (out / "tree.json").write_text(json.dumps({**tree, "elapsed_s": round(elapsed),
                                                   "workers": args.workers}) + "\n")
    res = evaluate(ref, recs)
    verd = verdicts(res, accepted)
    print(format_gate(res, verd, accepted, verbose=args.verbose))
    print(f"\n{len(recs)} cells, {sum(len(v) for v in recs.values())} sim games in {elapsed:.0f}s")
    if args.json:
        Path(args.json).write_text(json.dumps({"tree": tree, "elapsed_s": round(elapsed), "results": res,
                                               "verdicts": verd}, indent=1) + "\n")
    if args.record:
        if args.only:
            print("--record needs the whole reference (no --only)")
            return 2
        causes = json.loads(Path(args.causes).read_text()) if args.causes else {}
        table = record_accepted(res, accepted, causes, ref_sha, tree)
        Path(args.accepted).write_text(json.dumps(table, indent=1) + "\n")
        miss = [g for g, e in table["groups"].items() if e["status"] == "B" and not e.get("cause")]
        print(f"recorded {args.accepted}" + (f"; {len(miss)} known gaps without a cause: {', '.join(miss)}" if miss else ""))
        return 0
    failing = sorted(g for g, (v, _) in verd.items() if v in FAILING)
    if failing:
        print(f"GATE: {len(failing)} groups need a cause in the entry (or a docs/TODO.md row) before review")
        return 1
    print("GATE: no group moved")
    return 0


def add_parsers(sub) -> None:
    rp = sub.add_parser("reference", help="build the checked-in Java reference of the parity gate")
    rsub = rp.add_subparsers(dest="ref_cmd", required=True)
    b = rsub.add_parser("build", help="stored Java records -> parity_reference.json")
    b.add_argument("--sources", default=str(SOURCES))
    b.add_argument("--runs-dir", default=None, help="where the sources' dirs live (default: <repo>/runs, "
                                                    "or the main checkout's from a worktree)")
    b.add_argument("--out", default=str(REFERENCE))
    b.set_defaults(fn=cmd_reference_build)
    g = sub.add_parser("gate", help="sim-only check of this tree against the stored Java cells")
    g.add_argument("--reference", default=str(REFERENCE))
    g.add_argument("--accepted", default=str(ACCEPTED))
    g.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    g.add_argument("--only", default=None, help="regex over cell ids (no --record with it)")
    g.add_argument("--out", default=None, help="keep the sim records per cell in this directory")
    g.add_argument("--json", default=None, help="write results and verdicts here")
    g.add_argument("--verbose", action="store_true", help="per start pair rows and panel flags")
    g.add_argument("--record", action="store_true",
                   help="write the accepted table from this run (after review, on the integrated tree); "
                        "causes of known gaps from --causes, else carried over from the old table")
    g.add_argument("--causes", default=None, help="JSON {group: {cause, ref}} for --record")
    g.add_argument("--sim-records", default=None,
                   help="re-read a run kept with --out instead of playing (same reference seeds)")
    g.set_defaults(fn=cmd_gate)
