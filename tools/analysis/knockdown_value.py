"""What is a knockdown worth in win points?  D-012 sizing (docs/experiments/2026-12-15-knockdown-value.md).

Offline, no training. Two readings of the same quantity, the change in a side's final W - L
(win +1, draw 0, loss -1, from that side's view) when one of its units falls:

``obs`` (observational, Java and sim records): the outcome-parity per-round ``trace`` of every game
(``outcome_parity.GameLog``: state at the RL unit's turn of each round in the Princess arm, at the
round's start in the dual arm, 2026-12-17-dual-opponent-falls.md). A *transition* is a side
from one row to the next with the game still running after it; it is eligible when the side
stood and was not shut down before, is not shut down after, and lost no leg in between (a leg
loss or a shutdown falls by rule: no comparison exists). Treated: prone after. Matching is
coarsened exact (``obs_key``): cell, side, round band, own and enemy hit points in tenths of the
maximum, legs gone, enemy prone, pilot hits, range band and the side's damage taken in the round
(0 / 1-9 / 10-19 / 20+: the 20-damage roll), all *after* the round, so the damage the reward's
term already pays is held equal (``post``); ``pre`` matches on the row before the round (no damage
band): the total effect of the round in which the fall happened. ``raw`` is the unmatched mean
difference. Only the RL side's rows are clean: in the Princess arm the opponent's snapshot is taken
after its own move in rounds it moves first, so it can stand up unseen (its rows are reported, not used).

``dice`` (sim only, records of ``sim``): every piloting roll a *standing* unit makes, recorded by
a record-only wrap of ``Game._resolve_pending_psrs`` (the phase-end batch: 20 damage, kicked,
missed kick, actuator / gyro hits, reactor shutdown) and ``Game._roll_psr`` (in-move checks:
skids, water, run damage, terrain). Whether the unit falls is the dice: given the roll's target
and number of triggers, falling is random, with the probability ``p_fall`` known exactly. The
estimate is stratified on (cell, side, ``p_fall``, class): falling against passing the same
roll, an unconfounded total effect of the fall (its own damage and pilot hit included).
``beyond`` subtracts the fall's damage, valued at the hit-point slope.

Hit-point slope: least squares of W - L on the post-round covariates with cell x side fixed
effects on the control transitions; the coefficient of own hit points as a fraction of the
maximum. ``Δ / slope`` is the knockdown's worth as a fraction of the unit's hit points, and
``x hp_max`` in hit points (``hp_eq``).

Intervals: 95 % percentile bootstrap over games (resampled within each cell).

Usage::

    knockdown_value.py sim --games 1000 --workers 6 --out <dir>/sim.jsonl.gz   # from a pinned worktree
    knockdown_value.py report --sim <dir>/sim.jsonl.gz [--boot 400] [--json out.json]
"""
from __future__ import annotations

import argparse
import gzip
import json
import random
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools" / "validation"))

import outcome_parity as op  # noqa: E402
import parity_gate as pg  # noqa: E402
from megamek_gym.reward import hex_distance  # noqa: E402

REF = REPO / "tools" / "validation" / "parity_reference.json"

# trace columns (outcome_parity.GameLog.finish)
R, HP, HEAT, PRONE, SHUT, XY, LEGS, PILOT = 0, (1, 2), (3, 4), (5, 6), (7, 8), ((9, 10), (11, 12)), (17, 18), (19, 20)
SIDES = ("rl", "opp")


# ---------------------------------------------------------------------------
# outcome, transitions
# ---------------------------------------------------------------------------

def side_wl(outcome: str, side: str) -> int:
    v = {"WIN": 1, "LOSS": -1}.get(outcome, 0)
    return v if side == "rl" else -v


def round_band(r: int) -> int:
    return 0 if r <= 3 else 1 if r <= 6 else 2 if r <= 10 else 3 if r <= 15 else 4


def range_band(d: int | None) -> int:
    if d is None:
        return -1
    return 0 if d <= 1 else 1 if d <= 3 else 2 if d <= 6 else 3


def dmg_band(d: int) -> int:
    return 0 if d <= 0 else 1 if d < 10 else 2 if d < 20 else 3


def _dist(row) -> int | None:
    (ax, ay), (bx, by) = (row[XY[0][0]], row[XY[0][1]]), (row[XY[1][0]], row[XY[1][1]])
    if min(ax, ay, bx, by) < 0:
        return None
    return hex_distance(ax, ay, bx, by)


def state(row, i: int, hp_max: tuple[int, int]) -> dict:
    """Side *i*'s view of a trace row (own / enemy)."""
    j = 1 - i
    return {"r": row[R], "hp": row[HP[i]], "ehp": row[HP[j]], "fhp": row[HP[i]] / hp_max[i],
            "efhp": row[HP[j]] / hp_max[j], "heat": row[HEAT[i]], "prone": row[PRONE[i]],
            "eprone": row[PRONE[j]], "shut": row[SHUT[i]], "legs": row[LEGS[i]],
            "elegs": row[LEGS[j]], "pilot": row[PILOT[i]], "epilot": row[PILOT[j]], "d": _dist(row)}


def transitions(rec: dict, cell: str) -> list[dict]:
    """Eligible transitions of both sides of one game (see the module doc)."""
    tr = rec["trace"]
    hp_max = (rec["sides"]["rl"]["hp_max"], rec["sides"]["opp"]["hp_max"])
    out = []
    for i, side in enumerate(SIDES):
        y = side_wl(rec["outcome"], side)
        for k in range(1, len(tr) - 1):       # row k must not be the final state: the game goes on
            a, b = state(tr[k - 1], i, hp_max), state(tr[k], i, hp_max)
            if a["prone"] or a["shut"] or b["shut"] or b["legs"] != a["legs"]:
                continue
            out.append({"cell": cell, "side": side, "seed": rec["seed"], "y": y, "t": int(b["prone"]),
                        "pre": a, "post": b, "dmg": a["hp"] - b["hp"], "hp_max": hp_max[i]})
    return out


def obs_key(t: dict, mode: str) -> tuple:
    s = t["post"] if mode == "post" else t["pre"]
    k = (t["cell"], t["side"], round_band(s["r"]), min(int(s["fhp"] * 10), 9), min(int(s["efhp"] * 10), 9),
         s["legs"], s["elegs"], s["eprone"], min(t["pre"]["pilot"], 2), min(s["epilot"], 2), range_band(s["d"]))
    return k + (dmg_band(t["dmg"]),) if mode == "post" else k


def stratified_effect(rows: list[dict], key, yk: str = "y") -> tuple[float | None, int, int]:
    """Stratified treated-minus-control mean of ``yk`` (strata with both), weighted by treated count.
    Returns (Δ, treated matched, treated total)."""
    cells: dict = defaultdict(lambda: [0, 0.0, 0, 0.0])
    for r in rows:
        c = cells[key(r)]
        if r["t"]:
            c[0] += 1
            c[1] += r[yk]
        else:
            c[2] += 1
            c[3] += r[yk]
    num = n = tot = 0
    for nt, st, nc, sc in cells.values():
        tot += nt
        if nt and nc:
            num += nt * (st / nt - sc / nc)
            n += nt
    return (num / n if n else None), n, tot


def raw_effect(rows: list[dict]) -> float | None:
    t = [r["y"] for r in rows if r["t"]]
    c = [r["y"] for r in rows if not r["t"]]
    return (sum(t) / len(t) - sum(c) / len(c)) if t and c else None


# ---------------------------------------------------------------------------
# hit-point slope (least squares, cell x side fixed effects, controls)
# ---------------------------------------------------------------------------

def _design(t: dict) -> list[float]:
    s = t["post"]
    rb = [float(round_band(s["r"]) == b) for b in (1, 2, 3, 4)]
    gb = [float(range_band(s["d"]) == b) for b in (0, 1, 2)]
    return [s["fhp"], s["efhp"], s["fhp"] * s["efhp"], s["fhp"] ** 2, s["efhp"] ** 2,
            float(s["legs"]), float(s["elegs"]), float(s["eprone"]), float(min(t["pre"]["pilot"], 2)),
            float(min(s["epilot"], 2))] + rb + gb + [float(dmg_band(t["dmg"]) == b) for b in (1, 2, 3)]


def hp_slope(rows: list[dict], enemy: bool = False) -> float | None:
    """d(W - L) / d(own hit-point fraction) (``enemy``: / d(enemy fraction)), averaged over the treated
    rows' own / enemy fractions."""
    ctl = [r for r in rows if not r["t"]]
    if len(ctl) < 50:
        return None
    groups: dict = defaultdict(list)
    for r in ctl:
        groups[(r["cell"], r["side"])].append(r)
    xs, ys = [], []
    for g in groups.values():
        x = np.array([_design(r) for r in g])
        y = np.array([r["y"] for r in g], dtype=float)
        xs.append(x - x.mean(0))
        ys.append(y - y.mean())
    beta = np.linalg.lstsq(np.vstack(xs), np.concatenate(ys), rcond=None)[0]
    tr = [r for r in rows if r["t"]] or ctl
    f = np.array([r["post"]["fhp"] for r in tr])
    e = np.array([r["post"]["efhp"] for r in tr])
    if enemy:
        return float(np.mean(beta[1] + beta[2] * f + 2 * beta[4] * e))
    return float(np.mean(beta[0] + beta[2] * e + 2 * beta[3] * f))


# ---------------------------------------------------------------------------
# dice design (sim)
# ---------------------------------------------------------------------------

def p_pass(target: int) -> float:
    """P(2d6 >= target)."""
    if target <= 2:
        return 1.0
    if target > 12:
        return 0.0
    return sum(1 for a in range(1, 7) for b in range(1, 7) if a + b >= target) / 36


def p_fall(target: int, n: int) -> float:
    return 1.0 - p_pass(target) ** n


def trigger_class(trig: list[str], kind: str) -> str:
    if kind == "move":
        return "move"
    t = " ".join(trig).lower()
    if "kicked" in t and "missed" not in t:
        return "kicked"
    if "missed kick" in t:
        return "missed_kick"
    if "damage" in t:
        return "damage20"
    if "gyro" in t or "actuator" in t:
        return "crit"
    return "other"


def dice_rows(rec: dict, cell: str) -> list[dict]:
    """One row per dice-decided roll of a standing unit (automatic results left out)."""
    tr = rec["trace"]
    by_round = {row[R]: k for k, row in enumerate(tr)}
    hp_max = (rec["sides"]["rl"]["hp_max"], rec["sides"]["opp"]["hp_max"])
    out = []
    for ev in rec.get("psr", []):
        if ev["auto"]:
            continue
        i = SIDES.index(ev["side"])
        k = by_round.get(ev["r"])
        pre = state(tr[k], i, hp_max) if k is not None else None
        # hit points lost by each side from the roll's round to three rounds on (or the end): the
        # damage flow the reward's damage term pays as it happens, the fall's own damage included
        k3 = tr[min(k + 3, len(tr) - 1)] if k is not None else None
        own3 = (tr[k][HP[i]] - k3[HP[i]]) / hp_max[i] if k is not None else 0.0
        en3 = (tr[k][HP[1 - i]] - k3[HP[1 - i]]) / hp_max[1 - i] if k is not None else 0.0
        out.append({"cell": cell, "side": ev["side"], "seed": rec["seed"], "y": side_wl(rec["outcome"], ev["side"]),
                    "t": int(ev["fell"]), "p": round(p_fall(ev["target"], ev["n"]), 4),
                    "cls": trigger_class(ev["trig"], ev["kind"]), "fall_dmg": ev.get("dhp", 0) if ev["fell"] else 0,
                    "fall_pilot": ev.get("dpilot", 0) if ev["fell"] else 0, "hp_max": hp_max[i], "pre": pre,
                    "own3": own3, "en3": en3})
    return out


def dice_key(r: dict) -> tuple:
    return (r["cell"], r["side"], r["p"], r["cls"])


# ---------------------------------------------------------------------------
# sim games with the record-only roll hook
# ---------------------------------------------------------------------------

_EV: list | None = None
_GAME: list = [None]
_ORIG: list = []


def install_hook() -> None:
    from megamek_gym.sim.game import Game
    from megamek_gym.sim.game_psr import assemble_pending_psrs
    from megamek_gym.sim.unit import AUTOMATIC_FAIL
    if getattr(Game, "_kd_hooked", False):
        return
    orig_res, orig_roll, orig_reset = Game._resolve_pending_psrs, Game._roll_psr, Game.reset

    def _side(game, unit):
        return "rl" if unit is game.rl_unit else "opp"

    def reset(self, *a, **k):
        _GAME[0] = self
        return orig_reset(self, *a, **k)

    def res(self, unit):
        batch = list(unit.pending_psrs)
        keep = _EV is not None and self is _GAME[0] and batch and not unit.prone and not unit.destroyed
        if keep:
            tgt, avoid = assemble_pending_psrs(unit, batch)
            before = op.norm_sim(unit)
        out = orig_res(self, unit)
        if keep and avoid is not None:
            after = op.norm_sim(unit)
            _EV.append({"r": self.round, "side": _side(self, unit), "kind": "phase",
                        "trig": [d for d, _ in batch], "target": int(tgt), "n": len(batch),
                        "auto": bool(tgt >= AUTOMATIC_FAIL), "fell": bool(out),
                        "dhp": before["hp"] - after["hp"], "dpilot": after["pilot_hits"] - before["pilot_hits"]})
        return out

    def roll(self, unit, modifier=0):
        out = orig_roll(self, unit, modifier)
        if _EV is not None and self is _GAME[0] and not unit.prone and not unit.destroyed:
            passed, target, _ = out
            _EV.append({"r": self.round, "side": _side(self, unit), "kind": "move",
                        "trig": [sys._getframe(1).f_code.co_name], "target": int(target), "n": 1,
                        "auto": bool(target >= AUTOMATIC_FAIL), "fell": not passed})
        return out

    # (name, own attribute of Game or None): an inherited method is restored by
    # deleting the hook, not by pinning the base function on Game (it would
    # hide a later patch of the mixin; test_pred_step_profile's _pinned)
    _ORIG[:] = [(n, vars(Game).get(n)) for n in ("reset", "_resolve_pending_psrs", "_roll_psr")]
    Game.reset, Game._resolve_pending_psrs, Game._roll_psr = reset, res, roll
    Game._kd_hooked = True


def uninstall_hook() -> None:
    from megamek_gym.sim.game import Game
    if getattr(Game, "_kd_hooked", False):
        for name, own in _ORIG:
            if own is None:
                delattr(Game, name)
            else:
                setattr(Game, name, own)
        Game._kd_hooked = False


def _worker(task):
    global _EV
    cid, cell, seeds = task
    install_hook()
    out = []
    for s in seeds:
        _EV = []
        try:
            rec = op.play_sim_game(cell, s)
        except Exception as e:  # a crash is a finding, not a reason to stop
            rec = {"backend": "sim", "seed": s, "error": f"{type(e).__name__}: {e}"}
        rec["psr"] = _EV
        rec["cell"] = cid
        _EV = None
        out.append(rec)
    return out


def cmd_sim(a) -> int:
    ref = json.loads(REF.read_text())
    cids = sorted(c for c in ref["cells"] if not a.cells or any(p in c for p in a.cells))
    tasks = []
    for cid in cids:
        seeds = list(range(a.games))
        tasks += [(cid, ref["cells"][cid]["cell"], seeds[i:i + 25]) for i in range(0, len(seeds), 25)]
    tasks.sort(key=lambda t: ("downtown" not in t[0], t[0]))
    n = 0
    with gzip.open(a.out, "wt") as f, ProcessPoolExecutor(max_workers=a.workers) as pool:
        for fut in as_completed([pool.submit(_worker, t) for t in tasks]):
            for rec in fut.result():
                f.write(json.dumps(rec) + "\n")
                n += 1
            if n % 2000 < 25:
                print(f"  {n} games", flush=True)
    print(f"{n} sim games of {len(cids)} cells -> {a.out}")
    return 0


# ---------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------

def load_java(ref_path: Path = REF, runs_dir: Path | None = None) -> list[dict]:
    """The Java games behind the parity reference: per cell, its source files in order, first game per
    seed, the reference's seed ranges; each file checked against the reference's sha256."""
    ref = json.loads(Path(ref_path).read_text())
    runs = runs_dir or pg._default_runs_dir()
    out = []
    for cid, c in ref["cells"].items():
        keep = {s for lo, hi in c["java_seeds"] for s in range(lo, hi + 1)}
        seen = set()
        for src in c["sources"]:
            p = runs / src["path"]
            if pg._sha256(p) != src["sha256"]:
                raise SystemExit(f"{p}: sha256 differs from the reference")
            for rec in op.load_jsonl(p):
                if rec["seed"] in keep and rec["seed"] not in seen:
                    seen.add(rec["seed"])
                    rec["cell"] = cid
                    out.append(rec)
    return out


def load_sim(path: str) -> list[dict]:
    with gzip.open(path, "rt") as f:
        recs = [json.loads(line) for line in f]
    bad = [r for r in recs if "error" in r]
    if bad:
        print(f"  {path}: {len(bad)} sim games crashed, first: {bad[0]['error']}", file=sys.stderr)
    return [r for r in recs if "error" not in r]


def unit_of(cid: str) -> str:
    return cid.split("__")[1].split("_v_")[0]


def arm_of(cid: str) -> str:
    return cid.split("__")[0]


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------

def _bootstrap(rows_by_game: dict, fn, boot: int, seed: int = 0) -> list:
    """fn(rows) over ``boot`` resamples of games within each cell; returns the list of values."""
    rng = random.Random(seed)
    by_cell: dict = defaultdict(list)
    for g in rows_by_game:
        by_cell[g[0]].append(g)
    vals = []
    for _ in range(boot):
        rows = []
        for gs in by_cell.values():
            for _ in range(len(gs)):
                rows += rows_by_game[gs[rng.randrange(len(gs))]]
        vals.append(fn(rows))
    return vals


def _ci(vals: list) -> tuple[float, float] | None:
    v = sorted(x for x in vals if x is not None)
    if len(v) < 20:
        return None
    return v[int(0.025 * len(v))], v[int(0.975 * len(v)) - 1]


def _by_game(rows: list[dict]) -> dict:
    g: dict = defaultdict(list)
    for r in rows:
        g[(r["cell"], r["seed"])].append(r)
    return g


def obs_reading(rows: list[dict], boot: int) -> dict:
    """raw / pre / post Δ, slope and hit-point equivalent with bootstrap intervals."""
    def fn(rs):
        post = stratified_effect(rs, lambda t: obs_key(t, "post"))[0]
        sl = hp_slope(rs)
        hpm = np.mean([r["hp_max"] for r in rs if r["t"]]) if any(r["t"] for r in rs) else None
        return {"raw": raw_effect(rs), "pre": stratified_effect(rs, lambda t: obs_key(t, "pre"))[0],
                "post": post, "slope": sl,
                "frac": (post / sl) if (post is not None and sl) else None,
                "hp_eq": (post / sl * hpm) if (post is not None and sl and hpm) else None}
    point = fn(rows)
    _, n_m, n_t = stratified_effect(rows, lambda t: obs_key(t, "post"))
    _, n_mp, _ = stratified_effect(rows, lambda t: obs_key(t, "pre"))
    out = {"n_rows": len(rows), "n_falls": n_t, "matched_post": n_m, "matched_pre": n_mp,
           "games": len({(r["cell"], r["seed"]) for r in rows})}
    if boot:
        bs = _bootstrap(_by_game(rows), fn, boot)
        for k in point:
            out[k] = {"est": point[k], "ci": _ci([b[k] for b in bs])}
    else:
        out.update({k: {"est": v, "ci": None} for k, v in point.items()})
    return out


def dice_reading(rows: list[dict], slope: float | None, boot: int, eslope: float | None = None) -> dict:
    def fn(rs):
        d = stratified_effect(rs, dice_key)[0]
        do3 = stratified_effect(rs, dice_key, "own3")[0]
        de3 = stratified_effect(rs, dice_key, "en3")[0]
        fd = [r["fall_dmg"] / r["hp_max"] for r in rs if r["t"]]
        fdm = float(np.mean(fd)) if fd else 0.0
        hpm = float(np.mean([r["hp_max"] for r in rs if r["t"]])) if fd else None
        res = {"total": d, "fall_dmg_frac": fdm}
        if d is not None and slope:
            res["beyond"] = d - slope * (-fdm)        # the fall's damage valued at the slope (it lowers W - L)
            res["frac"] = res["beyond"] / slope
            res["hp_eq"] = res["frac"] * hpm if hpm else None
        else:
            res.update(beyond=None, frac=None, hp_eq=None)
        res["own3"], res["en3"] = do3, de3
        if d is not None and slope and eslope is not None and do3 is not None:
            # W - L moved through the next three rounds' damage both ways, valued at the slopes
            res["via3"] = -slope * do3 - eslope * de3
            res["beyond3"] = d - res["via3"]
            res["hp_eq3"] = res["beyond3"] / slope * hpm if hpm else None
        else:
            res.update(via3=None, beyond3=None, hp_eq3=None)
        return res
    point = fn(rows)
    _, n_m, n_t = stratified_effect(rows, dice_key)
    out = {"n_rolls": len(rows), "n_falls": n_t, "matched": n_m,
           "games": len({(r["cell"], r["seed"]) for r in rows}),
           "fall_pilot_mean": float(np.mean([r["fall_pilot"] for r in rows if r["t"]])) if n_t else None}
    if boot:
        bs = _bootstrap(_by_game(rows), fn, boot)
        for k in point:
            out[k] = {"est": point[k], "ci": _ci([b[k] for b in bs])}
    else:
        out.update({k: {"est": v, "ci": None} for k, v in point.items()})
    return out


def _f(v: dict, k: str, scale: float = 100.0, nd: int = 1) -> str:
    x = v.get(k)
    if not isinstance(x, dict) or x["est"] is None:
        return "-"
    s = f"{x['est'] * scale:+.{nd}f}"
    if x["ci"]:
        s += f" [{x['ci'][0] * scale:+.{nd}f}, {x['ci'][1] * scale:+.{nd}f}]"
    return s


def cmd_report(a) -> int:
    sources = {}
    if not a.no_java:
        sources["java"] = load_java(Path(a.ref))
    for p in a.sim or []:
        sources[f"sim:{Path(p).name}"] = load_sim(p)
    res: dict = {}
    for name, recs in sources.items():
        rows = [t for rec in recs for t in transitions(rec, rec["cell"])]
        rl = [r for r in rows if r["side"] == "rl"]
        opp = [r for r in rows if r["side"] == "opp"]
        rd: dict = {"games": len(recs)}
        print(f"\n== {name}: {len(recs)} games")
        print("  obs (W - L points; frac = % of own hp; hp_eq in hit points)")
        print(f"  {'subset':<26}{'falls':>6}{'match':>6}  {'raw':<22}{'pre':<22}{'post':<22}{'slope/hp%':<20}"
              f"{'frac %':<22}hp_eq")
        subsets = [("rl, all", rl), ("opp, all (biased to 0)", opp)]
        for arm in ("princess", "dual"):
            subsets.append((f"rl, {arm}", [r for r in rl if arm_of(r["cell"]) == arm]))
        for u in sorted({unit_of(r["cell"]) for r in rl}):
            subsets.append((f"rl, {u}", [r for r in rl if unit_of(r["cell"]) == u]))
        rd["obs"] = {}
        for label, rs in subsets:
            boot = a.boot if label in ("rl, all", "rl, princess", "rl, dual") or a.boot_all else 0
            v = obs_reading(rs, boot)
            rd["obs"][label] = v
            print(f"  {label:<26}{v['n_falls']:>6}{v['matched_post']:>6}  {_f(v, 'raw'):<22}{_f(v, 'pre'):<22}"
                  f"{_f(v, 'post'):<22}{_f(v, 'slope', 1.0, 2):<20}{_f(v, 'frac'):<22}{_f(v, 'hp_eq', 1.0)}")
        if not any(rec.get("psr") is not None for rec in recs):
            res[name] = rd
            continue
        slope = rd["obs"]["rl, all"]["slope"]["est"]
        eslope = hp_slope([r for r in rl], enemy=True)
        rd["eslope"] = eslope
        drows = [t for rec in recs for t in dice_rows(rec, rec["cell"])]
        print(f"  dice (both sides; slopes own {slope:.2f}, enemy {eslope:.2f} from the obs controls)")
        print(f"  {'subset':<26}{'rolls':>7}{'falls':>6}{'match':>6}  {'total':<22}{'beyond':<22}{'frac %':<22}"
              f"{'hp_eq':<18}{'fall dmg %':<10}{'own3 %':<20}{'en3 %':<20}{'via3':<20}{'beyond3':<22}hp_eq3")
        dsub = [("all", drows), ("phase rolls", [r for r in drows if r["cls"] != "move"]),
                ("rl", [r for r in drows if r["side"] == "rl"]),
                ("opp", [r for r in drows if r["side"] == "opp"])]
        for c in ("kicked", "damage20", "crit", "missed_kick", "move", "other"):
            dsub.append((f"class {c}", [r for r in drows if r["cls"] == c]))
        for u in sorted({unit_of(r["cell"]) for r in drows}):
            dsub.append((f"unit {u}", [r for r in drows if unit_of(r["cell"]) == u]))
        for arm in ("princess", "dual"):
            dsub.append((f"arm {arm}", [r for r in drows if arm_of(r["cell"]) == arm]))
        rd["dice"] = {}
        for label, rs in dsub:
            if not rs:
                continue
            boot = a.boot if label in ("all", "phase rolls", "class kicked") or a.boot_all else 0
            v = dice_reading(rs, slope, boot, eslope)
            rd["dice"][label] = v
            print(f"  {label:<26}{v['n_rolls']:>7}{v['n_falls']:>6}{v['matched']:>6}  {_f(v, 'total'):<22}"
                  f"{_f(v, 'beyond'):<22}{_f(v, 'frac'):<22}{_f(v, 'hp_eq', 1.0):<18}{_f(v, 'fall_dmg_frac', 100, 2):<10}"
                  f"{_f(v, 'own3'):<20}{_f(v, 'en3'):<20}{_f(v, 'via3'):<20}{_f(v, 'beyond3'):<22}{_f(v, 'hp_eq3', 1.0)}")
        res[name] = rd
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1, default=float))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sim", help="play the parity reference cells in the sim with the roll hook")
    s.add_argument("--games", type=int, default=1000, help="seeds 0..N-1 per cell")
    s.add_argument("--workers", type=int, default=6)
    s.add_argument("--cells", nargs="*", help="substrings of cell ids (default: all)")
    s.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_sim)
    r = sub.add_parser("report")
    r.add_argument("--ref", default=str(REF))
    r.add_argument("--no-java", action="store_true")
    r.add_argument("--sim", nargs="*")
    r.add_argument("--boot", type=int, default=400)
    r.add_argument("--boot-all", action="store_true", help="bootstrap every subset, not only the pooled ones")
    r.add_argument("--json")
    r.set_defaults(fn=cmd_report)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    # A workstation job: waits for room in the memory budget, runs capped (megamek_gym/workstation.py).
    from megamek_gym import workstation
    workstation.ensure_job("tool", default_workers=6)
    raise SystemExit(main())
