"""Exposure readings from stored records (docs/experiments/2026-12-04-exposure-readings.md).

Offline, read-only: no game is played.

``bins``        A. Ammunition-bin exposure from ``loss_anatomy.py run`` records: per weapon-fire damage
                call on a unit (one location roll), the probability the hit tables give the unit's
                ammunition-bin location(s) for the side it presented (P, legs left out under partial
                cover), whether the call landed there (R), and the explosions per bin-location call;
                RL unit vs Princess's unit over the same games, RL in losses vs wins; bootstrap by game.
``initiative``  B. Moves-first exposure from the same records: per round from first contact, the fire
                plans' expectations each way, range, line of sight, cover, side presented and realised
                damage, split by who moved first; A = E_in(RL first) - E_in(RL second) vs B =
                E_out(RL second) - E_out(RL first), bootstrap by game.
``curves``      C. Training curves of several runs (TensorBoard events): per window of training,
                outcome shares of the training episodes and the scalar statistics; the window from
                which two groups of runs separate.

Usage:
    poetry run python tools/analysis/exposure_readings.py bins REC_DIR [--json out.json]
    poetry run python tools/analysis/exposure_readings.py initiative REC_DIR [--json out.json]
    poetry run python tools/analysis/exposure_readings.py curves --low RUN... --high RUN... [--windows 20]
"""
from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from megamek_gym.sim import unit as U  # noqa: E402

TABLES = {"front": U.HIT_TABLE_FRONT, "left": U.HIT_TABLE_LEFT, "right": U.HIT_TABLE_RIGHT,
          "rear": U.HIT_TABLE_REAR}
ROLL_P = {r: (6 - abs(r - 7)) / 36 for r in range(2, 13)}
LEGS = {"LL", "RL"}
CLASS = {"woodland": "flat", "grass": "flat", "grassew": "flat", "bf2": "bf2", "desert": "desert"}
UNIT_NAME = {"locust": "Locust LCT-1V", "jenner": "Jenner JR7-D", "urbie": "UrbanMech UM-R60",
             "preta": "Preta C-PRT-O Invictus", "hbk": "Hunchback HBK-4G", "treb": "Trebuchet TBT-5S"}
SIDES = ("rl", "opp")
BOOT = 1000


def read_json(path) -> dict:
    raw = Path(path).read_bytes()
    return json.loads(gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw)


def bin_locations(unit_name: str) -> set[str]:
    return {b.location.name for b in U.UNIT_TEMPLATES[unit_name].ammo}


def p_bin(side: str, bins: set[str], cover: bool = False) -> float:
    """Probability that a hit on ``side``'s table lands on one of ``bins``; under partial cover the leg
    results strike the cover (no damage call), so the probability is conditioned on a non-leg roll."""
    table = TABLES[side]
    num = sum(ROLL_P[r] for r, loc in table.items() if loc.name in bins)
    if not cover:
        return num
    den = sum(ROLL_P[r] for r, loc in table.items() if loc.name not in LEGS)
    return num / den


def record_key(path: Path) -> tuple[str, str, str] | None:
    m = re.match(r"cnn-mir-(\w+?)-(\w+)-sb\d+_(\d+)", path.name)
    return (m.group(1), m.group(2), m.group(3)) if m else None


def load_records(rec_dir: str) -> dict[tuple[str, str, str], dict]:
    out = {}
    for p in sorted(Path(rec_dir).glob("*.json*")):
        k = record_key(p)
        if k:
            out[k] = read_json(p)
    return out


# ---------------------------------------------------------------------------
# A. ammunition-bin exposure
# ---------------------------------------------------------------------------

HAZARD_BANDS = ("armor<1/2", "armor>=1/2", "structure<1/2", "structure>=1/2")


def hazard_band(cum: float, front: int, internal: int) -> int:
    """Band of the damage the bin's location took before a call: against its front armor, then its
    internal structure (``HAZARD_BANDS``)."""
    if cum < front / 2:
        return 0
    if cum < front:
        return 1
    if cum < front + internal / 2:
        return 2
    return 3


def game_bins(g: dict, bins: set[str], armor: dict | None = None) -> dict:
    """Per side: weapon-fire calls n, sum of P, bin calls R, explosions on fire calls (direct = the
    call's location holds a bin; transfer = it does not), explosions in other events (label), punches
    on a bin location, side mix of the calls, and P / R by range (adjacent / >= 2) and cover."""
    volleys = {f["r"]: f.get("volleys", {}) for f in g["rounds_fire"]}
    out = {}
    for s in SIDES:
        shooter = "opp" if s == "rl" else "rl"
        cum = Counter()
        d = {"n": 0, "P": 0.0, "P0": 0.0, "R": 0, "haz_n": [0] * 4, "haz_boom": [0] * 4, "boom": 0, "boom_transfer": 0, "boom_other": Counter(),
             "phys_n": 0, "phys_R": 0, "sides": Counter(),
             "adj_n": 0, "adj_P": 0.0, "adj_R": 0, "far_n": 0, "far_P": 0.0, "far_R": 0,
             "cov_n": 0, "cov_P": 0.0, "cov_R": 0}
        for ev in g["events"]:
            if ev["side"] != s:
                continue
            label = ev["label"]
            if label == "fire":
                v = volleys.get(ev["r"], {}).get(shooter)
                if v is None:
                    continue
                cover = bool(v.get("cover"))
                p = p_bin(v["side"], bins, cover)
                hit = ev.get("loc") in bins
                d["n"] += 1
                d["P"] += p
                d["P0"] += p_bin(v["side"], bins)
                d["R"] += hit
                d["sides"][v["side"]] += 1
                band = "adj" if (v.get("dist") or 99) <= 1 else "far"
                d[band + "_n"] += 1
                d[band + "_P"] += p
                d[band + "_R"] += hit
                if cover:
                    d["cov_n"] += 1
                    d["cov_P"] += p
                    d["cov_R"] += hit
                if ev.get("ammo_boom"):
                    d["boom" if hit else "boom_transfer"] += 1
            else:
                if label == "physical" and ev.get("loc"):
                    d["phys_n"] += 1
                    d["phys_R"] += ev["loc"] in bins
                if ev.get("ammo_boom"):
                    d["boom_other"][label] += 1
            # hazard per call on a bin location (any source) by the damage it took before
            loc = ev.get("loc")
            if armor is not None and loc in bins and not label.startswith("phase:"):
                front, _, internal = armor[loc]
                b = hazard_band(cum[loc], front, internal)
                d["haz_n"][b] += 1
                d["haz_boom"][b] += bool(ev.get("ammo_boom"))
                cum[loc] += ev.get("dmg", 0)
        d["sides"] = dict(d["sides"])
        d["boom_other"] = dict(d["boom_other"])
        out[s] = d
    return out


def _ratio(num: np.ndarray, den: np.ndarray, idx: np.ndarray | None = None):
    if idx is None:
        dn = den.sum()
        return float(num.sum() / dn) if dn else float("nan")
    dn = den[idx].sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return num[idx].sum(axis=1) / dn


def boot_idx(n: int, rng: np.random.Generator, b: int = BOOT) -> np.ndarray:
    return rng.integers(0, n, size=(b, n))


def ci(x: np.ndarray) -> list[float]:
    x = x[np.isfinite(x)]
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))] if len(x) else [float("nan")] * 2


def unit_armor(unit_name: str) -> dict:
    return {loc.name: tuple(v) for loc, v in U.UNIT_TEMPLATES[unit_name].armor.items()}


def summarize_bins(games: list[dict], bins: set[str], seed: int = 0, armor: dict | None = None) -> dict:
    rows = [game_bins(g, bins, armor) for g in games]
    rng = np.random.default_rng(seed)
    out: dict = {"games": len(games), "bins": sorted(bins)}

    def arr(group, side, key):
        return np.array([r[side][key] for r, g in zip(rows, games) if group(g)], dtype=float)

    every = lambda g: True  # noqa: E731
    W = lambda g: g["outcome"] == "WIN"  # noqa: E731
    L = lambda g: g["outcome"] == "LOSS"  # noqa: E731
    for name, grp in (("all", every), ("W", W), ("L", L)):
        for s in SIDES:
            n, P, R = arr(grp, s, "n"), arr(grp, s, "P"), arr(grp, s, "R")
            boom = arr(grp, s, "boom")
            out[f"{name}_{s}"] = {
                "games": int(len(n)), "calls": int(n.sum()), "P": _ratio(P, n), "R": _ratio(R, n),
                "P0": _ratio(arr(grp, s, "P0"), n),
                "haz_n": [int(sum(r[s]["haz_n"][b] for r, g in zip(rows, games) if grp(g))) for b in range(4)],
                "haz_boom": [int(sum(r[s]["haz_boom"][b] for r, g in zip(rows, games) if grp(g)))
                             for b in range(4)],
                "calls_per_game": float(n.mean()) if len(n) else float("nan"),
                "bin_calls": int(R.sum()), "boom": int(boom.sum()),
                "boom_transfer": int(arr(grp, s, "boom_transfer").sum()),
                "conv": _ratio(boom, R),
                "P_adj": _ratio(arr(grp, s, "adj_P"), arr(grp, s, "adj_n")),
                "R_adj": _ratio(arr(grp, s, "adj_R"), arr(grp, s, "adj_n")),
                "P_far": _ratio(arr(grp, s, "far_P"), arr(grp, s, "far_n")),
                "R_far": _ratio(arr(grp, s, "far_R"), arr(grp, s, "far_n")),
                "adj_share": _ratio(arr(grp, s, "adj_n"), n),
                "cov_share": _ratio(arr(grp, s, "cov_n"), n),
                "phys_calls": int(arr(grp, s, "phys_n").sum()), "phys_bin": int(arr(grp, s, "phys_R").sum()),
                "sides": dict(sum((Counter(r[s]["sides"]) for r, g in zip(rows, games) if grp(g)), Counter())),
                "boom_other": dict(sum((Counter(r[s]["boom_other"]) for r, g in zip(rows, games) if grp(g)),
                                       Counter())),
            }
    # paired RL vs Princess over the same games
    n_rl, P_rl, R_rl = arr(every, "rl", "n"), arr(every, "rl", "P"), arr(every, "rl", "R")
    n_op, P_op, R_op = arr(every, "opp", "n"), arr(every, "opp", "P"), arr(every, "opp", "R")
    idx = boot_idx(len(games), rng)
    out["dP_rl_opp"] = {"est": out["all_rl"]["P"] - out["all_opp"]["P"],
                        "ci": ci(_ratio(P_rl, n_rl, idx) - _ratio(P_op, n_op, idx))}
    P0_rl, P0_op = arr(every, "rl", "P0"), arr(every, "opp", "P0")
    out["dP0_rl_opp"] = {"est": out["all_rl"]["P0"] - out["all_opp"]["P0"],
                         "ci": ci(_ratio(P0_rl, n_rl, idx) - _ratio(P0_op, n_op, idx))}
    out["dR_rl_opp"] = {"est": out["all_rl"]["R"] - out["all_opp"]["R"],
                        "ci": ci(_ratio(R_rl, n_rl, idx) - _ratio(R_op, n_op, idx))}
    # RL losses vs RL wins (independent groups)
    nL, PL = arr(L, "rl", "n"), arr(L, "rl", "P")
    nW, PW = arr(W, "rl", "n"), arr(W, "rl", "P")
    if len(nL) and len(nW):
        bl, bw = _ratio(PL, nL, boot_idx(len(nL), rng)), _ratio(PW, nW, boot_idx(len(nW), rng))
        out["dP_L_W"] = {"est": out["L_rl"]["P"] - out["W_rl"]["P"], "ci": ci(bl - bw)}
        P0L, P0W = arr(L, "rl", "P0"), arr(W, "rl", "P0")
        bl0, bw0 = _ratio(P0L, nL, boot_idx(len(nL), rng)), _ratio(P0W, nW, boot_idx(len(nW), rng))
        out["dP0_L_W"] = {"est": out["L_rl"]["P0"] - out["W_rl"]["P0"], "ci": ci(bl0 - bw0)}
    # explosions predicted from Princess's conversion
    conv_op = out["all_opp"]["conv"]
    pred = out["all_rl"]["bin_calls"] * conv_op if np.isfinite(conv_op) else float("nan")
    out["boom_pred_rl"] = pred
    out["boom_obs_over_pred"] = out["all_rl"]["boom"] / pred if pred else float("nan")
    # post hoc: explosions standardised on the damage the bin location had taken (Princess's hazard
    # per band applied to the RL unit's calls per band)
    hn, hb = out["all_opp"]["haz_n"], out["all_opp"]["haz_boom"]
    haz_op = [hb[b] / hn[b] if hn[b] else float("nan") for b in range(4)]
    out["haz_opp"] = haz_op
    out["haz_rl"] = [out["all_rl"]["haz_boom"][b] / out["all_rl"]["haz_n"][b] if out["all_rl"]["haz_n"][b]
                     else float("nan") for b in range(4)]
    std = sum(out["all_rl"]["haz_n"][b] * haz_op[b] for b in range(4) if np.isfinite(haz_op[b]))
    out["haz_boom_rl"] = int(sum(out["all_rl"]["haz_boom"]))
    out["haz_pred_rl"] = float(std)
    out["haz_obs_over_pred"] = out["haz_boom_rl"] / std if std else float("nan")
    out["verdict"] = bins_verdict(out)
    out["verdict_P0"] = bins_verdict(out, key="dP0_rl_opp", boom_key="haz_obs_over_pred")
    return out


def bins_verdict(s: dict, thr: float = 0.010, boom_tol: float = 0.20, key: str = "dP_rl_opp",
                 boom_key: str = "boom_obs_over_pred") -> str:
    """The entry's rule (``key`` dP_rl_opp, ``boom_key`` boom_obs_over_pred); the post-hoc reading
    uses the cover-free presentation (dP0_rl_opp) and the damage-standardised explosions."""
    def sig(d):
        lo, hi = d["ci"]
        return (d["est"] >= thr and lo > 0) - (d["est"] <= -thr and hi < 0)
    a = sig(s[key])
    lw = "dP0_L_W" if key == "dP0_rl_opp" else "dP_L_W"
    b = sig(s[lw]) if lw in s else 0
    if a > 0 or b > 0:
        return "presents the bin more"
    if a < 0 or b < 0:
        return "presents it less"
    r = s[boom_key]
    if np.isfinite(r) and abs(r - 1) <= boom_tol:
        return "flat dice"
    return "conversion differs"


# ---------------------------------------------------------------------------
# B. moves-first exposure
# ---------------------------------------------------------------------------

def initiative_rounds(g: dict) -> list[dict]:
    """Rounds from the game's first contact round on, both units placed and standing at firing start."""
    exp = {r: (a or 0.0, b or 0.0) for r, a, b in g["exp"]}
    contact = [r for r, (a, b) in exp.items() if a + b > 0]
    if not contact:
        return []
    first = min(contact)
    series = {x["r"]: x for x in g["round_series"]}
    out = []
    for f in g["rounds_fire"]:
        if f["r"] < first or "d" not in f or f["rl"]["destroyed"] or f["opp"]["destroyed"]:
            continue
        e_out, e_in = exp.get(f["r"], (0.0, 0.0))
        v_in = f["volleys"].get("opp") or {}
        v_out = f["volleys"].get("rl") or {}
        rs = series.get(f["r"], {})
        dmg, phys = rs.get("dmg") or [0, 0], rs.get("phys") or [0, 0]
        out.append({
            "first": bool(f["rl_first"]), "e_in": e_in, "e_out": e_out, "d": f["d"], "adj": f["d"] <= 1,
            "rl_sees": bool(f["sees"][0]), "opp_sees": bool(f["sees"][1]),
            "shot_in": bool(v_in.get("shots")), "cov_in": bool(v_in.get("shots")) and bool(v_in.get("cover")),
            "shot_out": bool(v_out.get("shots")), "cov_out": bool(v_out.get("shots")) and bool(v_out.get("cover")),
            "side_in": v_in.get("side") if v_in.get("shots") else None,
            "side_out": v_out.get("side") if v_out.get("shots") else None,
            "dmg_in": dmg[1] or 0, "dmg_out": dmg[0] or 0, "phys_in": phys[1] or 0, "phys_out": phys[0] or 0,
            "rl_prone": bool(f["rl"]["prone"]), "opp_prone": bool(f["opp"]["prone"]),
        })
    return out


INIT_KEYS = ("e_in", "e_out", "d", "adj", "rl_sees", "opp_sees", "dmg_in", "dmg_out", "phys_in", "phys_out",
             "rl_prone", "opp_prone", "shot_in", "cov_in", "shot_out", "cov_out")


def _game_sums(rounds_by_game: list[list[dict]]) -> dict[str, np.ndarray]:
    """Per game and order: round count and sums of every key (order 1 = RL first, 0 = second)."""
    n = len(rounds_by_game)
    S = {f"{k}_{o}": np.zeros(n) for k in INIT_KEYS + ("n",) for o in (0, 1)}
    for i, rows in enumerate(rounds_by_game):
        for x in rows:
            o = int(x["first"])
            S[f"n_{o}"][i] += 1
            for k in INIT_KEYS:
                S[f"{k}_{o}"][i] += float(x[k])
    return S


def _ab(S: dict, idx=None):
    def m(k, o, den="n"):
        return _ratio(S[f"{k}_{o}"], S[f"{den}_{o}"], idx)
    A = m("e_in", 1) - m("e_in", 0)
    B = m("e_out", 0) - m("e_out", 1)
    return A, B


def summarize_initiative(games: list[dict], seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    out: dict = {"games": len(games)}
    for name, grp in (("all", lambda g: True), ("W", lambda g: g["outcome"] == "WIN"),
                      ("L", lambda g: g["outcome"] == "LOSS")):
        rbg = [initiative_rounds(g) for g in games if grp(g)]
        if not rbg:
            continue
        S = _game_sums(rbg)
        rec = {"games": len(rbg)}
        for o, oname in ((1, "first"), (0, "second")):
            rec[oname] = {"rounds": int(S[f"n_{o}"].sum())}
            for k in INIT_KEYS:
                if k in ("cov_in",):
                    rec[oname][k] = _ratio(S[f"cov_in_{o}"], S[f"shot_in_{o}"])
                elif k == "cov_out":
                    rec[oname][k] = _ratio(S[f"cov_out_{o}"], S[f"shot_out_{o}"])
                else:
                    rec[oname][k] = _ratio(S[f"{k}_{o}"], S[f"n_{o}"])
        sides = {o: {"in": Counter(), "out": Counter()} for o in ("first", "second")}
        for rows in rbg:
            for x in rows:
                o = "first" if x["first"] else "second"
                if x["side_in"]:
                    sides[o]["in"][x["side_in"]] += 1
                if x["side_out"]:
                    sides[o]["out"][x["side_out"]] += 1
        rec["sides"] = {o: {k: dict(v) for k, v in d.items()} for o, d in sides.items()}
        A, B = _ab(S)
        idx = boot_idx(len(rbg), rng)
        Ab, Bb = _ab(S, idx)
        rec["A"], rec["B"] = float(A), float(B)
        rec["A_minus_B"] = {"est": float(A - B), "ci": ci(Ab - Bb)}
        rec["A_ci"], rec["B_ci"] = ci(Ab), ci(Bb)
        rec["e_in_ratio"] = rec["first"]["e_in"] / rec["second"]["e_in"] if rec["second"]["e_in"] else float("nan")
        rec["_A_boot"] = Ab
        out[name] = rec
    if "L" in out and "W" in out:
        d = out["L"]["_A_boot"] - out["W"]["_A_boot"]
        out["A_L_minus_W"] = {"est": out["L"]["A"] - out["W"]["A"], "ci": ci(d)}
    for k in ("all", "W", "L"):
        out.get(k, {}).pop("_A_boot", None)
    out["verdict"] = initiative_verdict(out)
    return out


def initiative_verdict(s: dict, thr: float = 0.5, rel: float = 1.25) -> str:
    a = s["all"]
    A, B = a["A"], a["B"]
    lo, hi = a["A_minus_B"]["ci"]
    if A - B >= thr and A >= rel * B and lo > 0:
        v = "positioning component"
    elif B - A >= thr and B >= rel * A and hi < 0:
        v = "the policy leaks less"
    else:
        v = "symmetric (information)"
    lw = s.get("A_L_minus_W")
    if lw:
        v += "; A larger in losses" if (lw["est"] >= thr and lw["ci"][0] > 0) else "; A same in losses and wins"
    return v


# ---------------------------------------------------------------------------
# C. training curves
# ---------------------------------------------------------------------------

CURVE_TAGS = ("charts/game_rounds", "losses/entropy", "charts/value_mean", "losses/explained_variance",
              "losses/approx_kl", "charts/episodic_return", "reward/ExpectedDamageReward",
              "reward/LocationDestructionReward", "reward/CoverReward", "reward/PronePenaltyReward",
              "reward/WinLossReward", "reward/shaping_total")


def load_scalars(run_dir: str, tags=None) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    files = sorted(Path(run_dir).glob("**/events.out.tfevents*"))
    out: dict[str, list] = defaultdict(list)
    for f in files:
        ea = EventAccumulator(str(f), size_guidance={"scalars": 0})
        ea.Reload()
        for t in ea.Tags()["scalars"]:
            if tags is None or t in tags:
                out[t].extend((e.step, e.value) for e in ea.Scalars(t))
    res = {}
    for t, v in out.items():
        v.sort()
        res[t] = (np.array([s for s, _ in v], dtype=float), np.array([x for _, x in v], dtype=float))
    return res


def windowed(steps: np.ndarray, vals: np.ndarray, total: float, windows: int) -> list[float]:
    edges = np.linspace(0, total, windows + 1)
    out = []
    for i in range(windows):
        m = (steps > edges[i]) & (steps <= edges[i + 1]) if i else (steps >= 0) & (steps <= edges[1])
        out.append(float(vals[m].mean()) if m.any() else float("nan"))
    return out


def outcome_shares(steps: np.ndarray, vals: np.ndarray, total: float, windows: int) -> dict[str, list[float]]:
    """``charts/game_outcome`` per episode: 1 win, -1 loss, 0 draw (as logged by train_ppo)."""
    return {k: windowed(steps, (vals == v).astype(float), total, windows)
            for k, v in (("win", 1.0), ("draw", 0.0), ("loss", -1.0))}


def separation_window(low: list[list[float]], high: list[list[float]], min_run: int = 5) -> dict:
    """First window from which the low runs' range and the high runs' range stop overlapping for the
    rest of training, and the first run of ``min_run`` consecutive non-overlapping windows."""
    lo, hi = np.array(low), np.array(high)
    n = lo.shape[1]
    sep = []
    for i in range(n):
        a, b = lo[:, i], hi[:, i]
        if np.isnan(a).any() or np.isnan(b).any():
            sep.append(False)
            continue
        sep.append(a.min() > b.max() or a.max() < b.min())
    to_end = next((i for i in range(n) if all(sep[i:])), None)
    run = next((i for i in range(n - min_run + 1) if all(sep[i:i + min_run])), None)
    return {"to_end": to_end, "first_run": run, "sep": sep}


def split_rule(low_draw: list[list[float]], high_draw: list[list[float]], gap: float = 0.10) -> dict:
    """The entry's rule on the draw share: earliest window from which both low runs exceed both high
    runs by >= ``gap`` in every later window; late drift = all four within ``gap`` up to 2/3."""
    lo, hi = np.array(low_draw), np.array(high_draw)
    n = lo.shape[1]
    margin = lo.min(axis=0) - hi.max(axis=0)
    start = next((i for i in range(n) if np.all(margin[i:] >= gap)), None)
    allv = np.vstack([lo, hi])
    spread = allv.max(axis=0) - allv.min(axis=0)
    two_thirds = int(np.floor(n * 2 / 3))
    if start is not None and start < np.ceil(n / 3):
        v = "early discrete split"
    elif np.all(spread[:two_thirds] < gap):
        v = "late drift"
    else:
        v = "gradual"
    return {"verdict": v, "split_window": start, "margin": margin.tolist(), "spread": spread.tolist()}


def curves(low: list[str], high: list[str], windows: int = 20) -> dict:
    runs = {r: load_scalars(r, set(CURVE_TAGS) | {"charts/game_outcome"}) for r in low + high}
    total = max(float(d["charts/game_outcome"][0].max()) for d in runs.values())
    out: dict = {"windows": windows, "total_steps": total, "runs": {}}
    for r, d in runs.items():
        rec = outcome_shares(*d["charts/game_outcome"], total, windows)
        for t in CURVE_TAGS:
            if t in d:
                rec[t] = windowed(*d[t], total, windows)
        out["runs"][r] = rec
    out["rule"] = split_rule([out["runs"][r]["draw"] for r in low], [out["runs"][r]["draw"] for r in high])
    out["separation"] = {}
    for k in ("win", "draw", "loss") + CURVE_TAGS:
        if all(k in out["runs"][r] for r in low + high):
            out["separation"][k] = separation_window([out["runs"][r][k] for r in low],
                                                     [out["runs"][r][k] for r in high])
    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _groups(recs: dict) -> dict[str, list[tuple[str, list[dict]]]]:
    groups: dict[str, list] = defaultdict(list)
    for (u, b, s), r in sorted(recs.items()):
        groups[f"{u} {CLASS.get(b, b)}"].append((f"{b}:{s}", r["games"]))
    return groups


def _f(x, p=3):
    return "nan" if x is None or not np.isfinite(x) else f"{x:.{p}f}"


def cmd_bins(rec_dir: str, json_out: str | None) -> dict:
    recs = load_records(rec_dir)
    out = {}
    for name, runs in _groups(recs).items():
        unit = UNIT_NAME[name.split()[0]]
        bins, armor = bin_locations(unit), unit_armor(unit)
        pooled = [g for _, gs in runs for g in gs]
        s = summarize_bins(pooled, bins, armor=armor)
        s["per_checkpoint"] = {}
        for k, gs in runs:
            p = summarize_bins(gs, bins, armor=armor)
            s["per_checkpoint"][k] = {kk: p[kk] for kk in ("dP_rl_opp", "dP0_rl_opp", "all_rl", "all_opp",
                                                           "boom_obs_over_pred", "haz_obs_over_pred")}
        out[name] = s
        a, o = s["all_rl"], s["all_opp"]
        print(f"{name:16s} P rl {_f(a['P'])} opp {_f(o['P'])} dP {_f(s['dP_rl_opp']['est'])} "
              f"[{_f(s['dP_rl_opp']['ci'][0])},{_f(s['dP_rl_opp']['ci'][1])}]  R rl {_f(a['R'])} opp {_f(o['R'])}  "
              f"dP L-W {_f(s.get('dP_L_W', {}).get('est'))}  boom {a['boom']}/{_f(s['boom_pred_rl'],1)} "
              f"conv rl {_f(a['conv'])} opp {_f(o['conv'])}  -> {s['verdict']}\n{'':16s} P0 rl {_f(a['P0'])} "
              f"opp {_f(o['P0'])} dP0 {_f(s['dP0_rl_opp']['est'])} [{_f(s['dP0_rl_opp']['ci'][0])},"
              f"{_f(s['dP0_rl_opp']['ci'][1])}]  haz rl {[_f(x) for x in s['haz_rl']]} opp "
              f"{[_f(x) for x in s['haz_opp']]}  boom {s['haz_boom_rl']}/{_f(s['haz_pred_rl'],1)}"
              f" = {_f(s['haz_obs_over_pred'],2)}  -> post hoc: {s['verdict_P0']}")
    if json_out:
        Path(json_out).write_text(json.dumps(out, indent=1, default=float))
    return out


def cmd_initiative(rec_dir: str, json_out: str | None) -> dict:
    recs = load_records(rec_dir)
    out = {}
    for name, runs in _groups(recs).items():
        pooled = [g for _, gs in runs for g in gs]
        s = summarize_initiative(pooled)
        s["per_checkpoint"] = {}
        for k, gs in runs:
            p = summarize_initiative(gs)
            s["per_checkpoint"][k] = {"A": p["all"]["A"], "B": p["all"]["B"],
                                      "A_minus_B": p["all"]["A_minus_B"]}
        out[name] = s
        a = s["all"]
        print(f"{name:16s} E_in 1st {_f(a['first']['e_in'],2)} 2nd {_f(a['second']['e_in'],2)}  "
              f"E_out 1st {_f(a['first']['e_out'],2)} 2nd {_f(a['second']['e_out'],2)}  A {_f(a['A'],2)} "
              f"B {_f(a['B'],2)} A-B {_f(a['A_minus_B']['est'],2)} [{_f(a['A_minus_B']['ci'][0],2)},"
              f"{_f(a['A_minus_B']['ci'][1],2)}]  -> {s['verdict']}")
    if json_out:
        Path(json_out).write_text(json.dumps(out, indent=1, default=float))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("bins", "initiative"):
        p = sub.add_parser(c)
        p.add_argument("rec_dir")
        p.add_argument("--json")
    p = sub.add_parser("curves")
    p.add_argument("--low", nargs="+", required=True)
    p.add_argument("--high", nargs="+", required=True)
    p.add_argument("--windows", type=int, default=20)
    p.add_argument("--json")
    a = ap.parse_args(argv)
    if a.cmd == "bins":
        cmd_bins(a.rec_dir, a.json)
    elif a.cmd == "initiative":
        cmd_initiative(a.rec_dir, a.json)
    else:
        out = curves(a.low, a.high, a.windows)
        print(json.dumps(out["rule"]))
        for k, v in out["separation"].items():
            print(f"{k:40s} to_end {v['to_end']} first_run {v['first_run']}")
        if a.json:
            Path(a.json).write_text(json.dumps(out, indent=1, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
