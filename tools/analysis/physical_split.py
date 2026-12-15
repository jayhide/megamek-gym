"""Physical-phase split of an outcome-parity Princess cell, sim against Java.

Reads Java records that carry the per-observation capture of the physical-rate
entry (``obs_cap``: physical attacks and piloting rolls from the roll log, the
firing report's positions, per observation) and plays sim games of the same
cell (the ``outcome_parity.py`` ``princess`` arm, same scripted policy, same
seeds) recording the same fields per round. Both are reduced to one per-round
form and split by:

- ending, game length;
- adjacency (distance 1 at the firing phase): rounds per game, onsets per game
  and who closed (order-free: would Princess's move alone, or the RL unit's
  alone, have made the pair adjacent from the round's starting hexes), spells
  and who broke them;
- Princess's physical attacks: per type / limb, to-hit number, hit rate,
  damage per hit, location per hit;
- piloting rolls after a kick hit ("was kicked") and a missed kick, falls;
- the RL unit's non-physical damage per round (hit points lost minus physical
  damage: weapon fire and falls) at range <= 1 and beyond.

The RL side makes no physical attack on either backend (sim
``Game._resolve_physical``; Java ``RLBotClient.calculatePhysicalTurn``).

Usage::

    python tools/analysis/physical_split.py sim --unit preta --games 1000 \\
        --workers 3 --out <dir>/sim.jsonl
    python tools/analysis/physical_split.py report --java <java.jsonl> ... \\
        --sim <dir>/sim.jsonl [--sim-label 2222747] [--json out.json]

Run ``sim`` from the worktree whose sim is measured (it imports
``megamek_gym`` from this file's repository).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
for p in (REPO, REPO / "tools" / "validation"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import outcome_parity as op  # noqa: E402
from megamek_gym.reward import hex_distance  # noqa: E402
from megamek_gym.sim.unit import LOC_NAMES  # noqa: E402

JAVA_TRIGGER = {"was kicked": "kicked", "missed a kick": "missed_kick"}
SIM_TRIGGER = {"kicked": "kicked", "missed kick": "missed_kick"}


# ---------------------------------------------------------------------------
# Sim collection
# ---------------------------------------------------------------------------

class _LoggedQueue(list):
    """pending_psrs stand-in: remembers the trigger last popped."""
    last = None

    def pop(self, i=-1):
        item = super().pop(i)
        _LoggedQueue.last = item[0]
        return item


_PSR_LOG: list = []
_IN_PHYSICAL = [False]


_HOOKED = ("_resolve_physical", "_resolve_pending_psrs", "_roll_psr")


@contextlib.contextmanager
def _installed():
    """The physical-phase hooks on ``Game`` for the duration of the block, removed after:
    left installed they would hide any later patch of the mixin methods they wrap (an
    inherited method is deleted again rather than set back, which would pin it on Game;
    tests/test_rl_physical.py patches ``CombatPhaseMixin._resolve_physical``)."""
    from megamek_gym.sim.game import Game
    saved = [(n, vars(Game).get(n), n in vars(Game)) for n in _HOOKED]
    orig_phys = Game._resolve_physical
    orig_pending = Game._resolve_pending_psrs
    orig_roll = Game._roll_psr

    def _resolve_physical(self, *args, **kwargs):
        _IN_PHYSICAL[0] = True
        try:
            return orig_phys(self, *args, **kwargs)
        finally:
            _IN_PHYSICAL[0] = False

    def _resolve_pending_psrs(self, unit):
        if not _IN_PHYSICAL[0]:
            return orig_pending(self, unit)
        q = _LoggedQueue(unit.pending_psrs)
        unit.pending_psrs = q
        try:
            return orig_pending(self, unit)
        finally:
            unit.pending_psrs = list(q)

    def _roll_psr(self, unit, modifier=0):
        res = orig_roll(self, unit, modifier)
        if _IN_PHYSICAL[0]:
            _PSR_LOG.append((unit.entity_id, _LoggedQueue.last, bool(res[0]), res[1]))
        return res

    Game._resolve_physical = _resolve_physical
    Game._resolve_pending_psrs = _resolve_pending_psrs
    Game._roll_psr = _roll_psr
    try:
        yield
    finally:
        for name, val, own in saved:
            if own:
                setattr(Game, name, val)
            else:
                delattr(Game, name)


def _limb(r: dict) -> str:
    if r["attack_type"] == "kick":
        return "kick_" + ("right" if r.get("leg_idx") == 0 else "left")
    return "punch_" + ("right" if r.get("arm_idx") == 0 else "left")


def play_sim(cell: dict, seed: int) -> dict:
    """One sim game of the outcome-parity princess arm, with per-round rows."""
    with _installed(), op.instrumented_sim():
        return _play_sim(cell, seed)


def _play_sim(cell: dict, seed: int) -> dict:
    from megamek_gym.sim.game import Game
    game = Game(rl_unit_name=cell["rl_unit"], opponent_unit_names=cell["opp_unit"],
                rl_start=tuple(cell["rl_start"]), opp_starts=tuple(cell["opp_start"]),
                max_rounds=cell["max_rounds"], board=op._sim_board(cell["board"]))
    rl_st = op.PolicyState(seed * 2 + 1, cell.get("standoff"), cell.get("epsilon", op.EPSILON))
    rl, opp = game.rl_unit, game.opp_unit
    rows = []
    obs = game.reset(seed=seed)
    prev_end = (tuple(cell["rl_start"]), tuple(cell["opp_start"]))
    while not (obs.get("terminated") or obs.get("truncated")):
        rnd = game.round
        hp0 = (op.norm_sim(rl)["hp"], op.norm_sim(opp)["hp"])
        prone0 = (bool(rl.prone), bool(opp.prone))
        _PSR_LOG.clear()
        action = op.policy_move(op._unit_view(rl), op._unit_view(opp), obs["legal_moves"], rl_st)
        obs = game.step(action)
        entry = next((e for e in reversed(game.round_log[-2:]) if e["round"] == rnd), None)
        snap = (entry or {}).get("phase_snapshots", {}).get("post_movement")
        if not snap:
            break
        end = ((snap[0]["x"], snap[0]["y"]), (snap[1]["x"], snap[1]["y"]))
        phys = []
        for r in (entry.get("physical_results") or []):
            parts = r["punches"] if r["attack_type"] == "double_punch" else [r]
            for p in parts:
                p = dict(p, attack_type=p.get("attack_type", "punch"))
                phys.append({"att": "rl" if r["attacker"] == rl.entity_id else "opp",
                             "type": _limb(p), "tn": p["tn"], "roll": p["roll"],
                             "hit": bool(p["hit"]),
                             "loc": "" if p.get("location") is None else LOC_NAMES[p["location"]],
                             "dmg": p["damage"]})
        psrs = [("rl" if uid == rl.entity_id else "opp", SIM_TRIGGER.get(t, t), ok)
                for uid, t, ok, _tn in _PSR_LOG]
        rows.append({"r": rnd, "start": prev_end, "end": end, "prone0": prone0,
                     "prone_end": (bool(snap[0]["prone"]), bool(snap[1]["prone"])),
                     "hp0": hp0, "phys": phys, "psrs": psrs,
                     "dd": (snap[0]["delta_distance"], snap[1]["delta_distance"]),
                     "mv": (snap[0]["movement_type"], snap[1]["movement_type"])})
        prev_end = end
    hp_final = (op.norm_sim(rl)["hp"], op.norm_sim(opp)["hp"])
    for a, b in zip(rows, rows[1:] + [None]):
        a["hp1"] = b["hp0"] if b else hp_final
    causes = {"rl": op.end_cause(op.norm_sim(rl), "sim"), "opp": op.end_cause(op.norm_sim(opp), "sim")}
    return {"backend": "sim", "seed": seed, "standoff": rl_st.standoff,
            "outcome": op.outcome_from(causes["rl"], causes["opp"]), "rounds": game.round,
            "end": causes, "rows": rows}


def _sim_worker(args):
    cell, seeds = args
    out = []
    for s in seeds:
        try:
            out.append(play_sim(cell, s))
        except Exception as e:  # noqa: BLE001 - a crash is a finding
            out.append({"backend": "sim", "seed": s, "error": f"{type(e).__name__}: {e}"})
    return out


def mirror_cell(unit: str) -> dict:
    full = op._unit_by_prefix(unit)
    return {"arm": "princess", "rl_unit": full, "opp_unit": full, "board": op.DEFAULT_BOARD,
            "rl_start": list(op.DEFAULT_RL_START), "opp_start": list(op.DEFAULT_OPP_START),
            "max_rounds": op.DEFAULT_MAX_ROUNDS, "epsilon": op.EPSILON, "standoff": None}


def run_sim(unit: str, games: int, workers: int, seed0: int = 0) -> list[dict]:
    cell = mirror_cell(unit)
    seeds = list(range(seed0, seed0 + games))
    chunks = [c for c in (seeds[i::workers] for i in range(workers)) if c]
    if len(chunks) == 1:
        recs = _sim_worker((cell, chunks[0]))
    else:
        with ProcessPoolExecutor(len(chunks)) as pool:
            recs = [r for part in pool.map(_sim_worker, [(cell, c) for c in chunks]) for r in part]
    return sorted(recs, key=lambda r: r["seed"])


# ---------------------------------------------------------------------------
# Java records -> the same per-round form
# ---------------------------------------------------------------------------

def java_rows(rec: dict) -> dict:
    """Per-round rows from a Java record with ``obs_cap``."""
    cap = rec["obs_cap"]
    trace = {row[0]: row for row in rec["trace"]}
    first = {}
    for o in cap:
        first.setdefault(o["round"], o)
    term = next((o for o in cap if o["term"]), cap[-1])
    rl_id = cap[0]["active"]     # the RL client only observes on its own turns
    rows = []
    prev_end = (tuple(op.DEFAULT_RL_START), tuple(op.DEFAULT_OPP_START))
    for rnd in range(1, rec["rounds"] + 1):
        nxt = first.get(rnd + 1) if rnd < rec["rounds"] else term
        if nxt is None:
            nxt = term
        fr_rl, fr_opp = nxt.get("fr_rl"), nxt.get("fr_opp")
        if fr_rl and fr_opp:
            end = ((fr_rl["x"], fr_rl["y"]), (fr_opp["x"], fr_opp["y"]))
            prone_end = (bool(fr_rl["prone"]), bool(fr_opp["prone"]))
            dd = (fr_rl["delta_distance"], fr_opp["delta_distance"])
            mv = (fr_rl["moved"], fr_opp["moved"])
            imm = (bool(fr_rl["immobile"]), bool(fr_opp["immobile"]))
        else:   # the game-ending round: positions from the final units
            us = nxt["units"]
            a = next((u for u in us if u["id"] == rl_id), None)
            b = next((u for u in us if u["id"] != rl_id), None)
            if a is None or b is None:
                break
            end = ((a["x"], a["y"]), (b["x"], b["y"]))
            prone_end = (bool(a["prone"]), bool(b["prone"]))
            dd = mv = imm = None
        phys = [{"att": "rl" if p["attacker_id"] == rl_id else "opp", "type": p["attack_type"],
                 "tn": p["to_hit_tn"], "roll": p["to_hit_roll"], "hit": bool(p["hit"]),
                 "loc": p.get("hit_location") or "", "dmg": p["damage"]} for p in nxt["phys"]]
        psrs = [("rl" if uid == rl_id else "opp", JAVA_TRIGGER.get(t, t), bool(ok))
                for uid, t, ok in nxt["psrs"] if JAVA_TRIGGER.get(t)]
        t0 = trace.get(rnd)
        t1 = trace.get(rnd + 1)
        if t0 is None or t1 is None:
            break
        rows.append({"r": rnd, "start": prev_end, "end": end,
                     "prone0": (bool(t0[5]), bool(t0[6])), "prone_end": prone_end,
                     "hp0": (t0[1], t0[2]), "hp1": (t1[1], t1[2]), "phys": phys, "psrs": psrs,
                     "dd": dd, "mv": mv, "immobile": imm})
        prev_end = end
    return {"backend": "java", "seed": rec["seed"], "standoff": rec.get("standoff_rl"),
            "outcome": rec["outcome"], "rounds": rec["rounds"], "end": rec["end"], "rows": rows}


# ---------------------------------------------------------------------------
# Reduction
# ---------------------------------------------------------------------------

def _d(a, b):
    return hex_distance(a[0], a[1], b[0], b[1])


def game_stats(g: dict) -> dict:
    """Per-game quantities from the per-round rows."""
    s = Counter()
    rows = g["rows"]
    prev_adj = False
    for row in rows:
        (rs, os_), (re_, oe) = row["start"], row["end"]
        adj = _d(re_, oe) == 1
        s["rounds"] += 1
        s["adj"] += adj
        if adj and not prev_adj:
            s["onset"] += 1
            p_alone = _d(rs, oe) == 1
            r_alone = _d(re_, os_) == 1
            s["onset_" + ("both" if p_alone and r_alone else "princess" if p_alone
                          else "rl" if r_alone else "neither")] += 1
            s["onset_from_" + ("1" if _d(rs, os_) == 1 else "2" if _d(rs, os_) == 2 else "3+")] += 1
        if prev_adj and not adj:
            s["broken"] += 1
            p_stay = _d(rs, oe) == 1    # Princess's end next to the RL unit's start
            r_stay = _d(re_, os_) == 1
            s["broken_by_" + ("princess" if r_stay and not p_stay else "rl" if p_stay and not r_stay
                              else "both")] += 1
        prev_adj = adj
        dmg_phys_rl = sum(p["dmg"] for p in row["phys"] if p["att"] == "opp")
        loss_rl = row["hp0"][0] - row["hp1"][0]
        loss_opp = row["hp0"][1] - row["hp1"][1]
        rng = "le1" if _d(re_, oe) <= 1 else "gt1"
        s["rounds_" + rng] += 1
        s["nonphys_rl_" + rng] += loss_rl - dmg_phys_rl
        s["nonphys_opp_" + rng] += loss_opp
        s["phys_dmg_rl"] += dmg_phys_rl
        s["phys_dmg_opp"] += sum(p["dmg"] for p in row["phys"] if p["att"] == "rl")
        s["rl_attacks"] += sum(1 for p in row["phys"] if p["att"] == "rl")
        if adj:
            s["adj_attacks"] += sum(1 for p in row["phys"] if p["att"] == "opp")
            s["adj_rl_prone_end"] += row["prone_end"][0]
            s["adj_opp_prone_end"] += row["prone_end"][1]
        for who, trig, ok in row["psrs"]:
            s[f"psr_{who}_{trig}"] += 1
            s[f"psr_{who}_{trig}_fail"] += (not ok)
    return s


def attack_rows(games: list[dict]):
    for g in games:
        for row in g["rows"]:
            for p in row["phys"]:
                if p["att"] == "opp":
                    yield g["seed"], row, p


def mean_se(xs):
    n = len(xs)
    if n == 0:
        return float("nan"), float("nan")
    m = sum(xs) / n
    v = sum((x - m) ** 2 for x in xs) / max(n - 1, 1)
    return m, math.sqrt(v / n)


def ratio_se(num, den):
    """Ratio of per-game sums, SE clustered by game (delta method)."""
    n = len(num)
    N, D = sum(num), sum(den)
    if D == 0:
        return float("nan"), float("nan")
    r = N / D
    resid = [a - r * b for a, b in zip(num, den)]
    v = sum(e * e for e in resid) * n / max(n - 1, 1)
    return r, math.sqrt(v) / D


def z(a, b):
    (m1, s1), (m2, s2) = a, b
    d = math.sqrt(s1 * s1 + s2 * s2)
    return (m1 - m2) / d if d > 0 else float("nan")


def summarize(games: list[dict]) -> dict:
    games = [g for g in games if "error" not in g and g["rows"]]
    st = [game_stats(g) for g in games]
    n = len(games)
    out = {"n": n}

    def per_game(key):
        return mean_se([s[key] for s in st])

    def ratio(k1, k2):
        return ratio_se([s[k1] for s in st], [s[k2] for s in st])

    out["win"] = mean_se([g["outcome"] == "WIN" for g in games])
    out["loss"] = mean_se([g["outcome"] == "LOSS" for g in games])
    out["draw"] = mean_se([g["outcome"] not in ("WIN", "LOSS") for g in games])
    out["rounds"] = mean_se([g["rounds"] for g in games])
    for k in ("adj", "onset", "onset_princess", "onset_rl", "onset_both", "onset_neither",
              "onset_from_1", "onset_from_2", "onset_from_3+", "broken", "broken_by_princess",
              "broken_by_rl", "broken_by_both", "phys_dmg_rl", "phys_dmg_opp", "rl_attacks",
              "rounds_le1", "rounds_gt1"):
        out[k] = per_game(k)
    out["attacks_per_adj"] = ratio("adj_attacks", "adj")
    out["phys_dmg_per_adj"] = ratio("phys_dmg_rl", "adj")
    out["rl_prone_end_per_adj"] = ratio("adj_rl_prone_end", "adj")
    out["opp_prone_end_per_adj"] = ratio("adj_opp_prone_end", "adj")
    for side in ("rl", "opp"):
        for rg in ("le1", "gt1"):
            out[f"nonphys_{side}_{rg}_per_round"] = ratio(f"nonphys_{side}_{rg}", f"rounds_{rg}")
    for who in ("rl", "opp"):
        for trig in ("kicked", "missed_kick"):
            k = f"psr_{who}_{trig}"
            out[k + "_per_game"] = per_game(k)
            out[k + "_fail_rate"] = ratio(k + "_fail", k)
    # ending by cause
    out["end_rl"] = Counter(g["end"]["rl"] for g in games)
    out["end_opp"] = Counter(g["end"]["opp"] for g in games)
    # per-attack
    by_game = defaultdict(lambda: defaultdict(Counter))
    tn_hist = defaultdict(Counter)
    loc_hist = defaultdict(Counter)
    dmg_hist = defaultdict(Counter)
    for seed, row, p in attack_rows(games):
        t = p["type"]
        c = by_game[t][seed]
        c["n"] += 1
        c["hit"] += p["hit"]
        c["dmg"] += p["dmg"]
        c["tn"] += p["tn"]
        tn_hist[t][p["tn"]] += 1
        if p["hit"]:
            loc_hist[t][p["loc"]] += 1
            dmg_hist[t][p["dmg"]] += 1
    seeds = [g["seed"] for g in games]
    att = {}
    for t, per in by_game.items():
        cols = [per.get(s, Counter()) for s in seeds]
        att[t] = {"per_game": mean_se([c["n"] for c in cols]),
                  "hit_rate": ratio_se([c["hit"] for c in cols], [c["n"] for c in cols]),
                  "tn_mean": ratio_se([c["tn"] for c in cols], [c["n"] for c in cols]),
                  "dmg_per_hit": ratio_se([c["dmg"] for c in cols], [c["hit"] for c in cols]),
                  "tn_hist": dict(sorted(tn_hist[t].items())),
                  "loc_hist": dict(sorted(loc_hist[t].items())),
                  "dmg_hist": dict(sorted(dmg_hist[t].items()))}
    out["attacks"] = att
    # by standoff
    out["by_standoff"] = {}
    for so in sorted({g["standoff"] for g in games}):
        gs = [(g, s) for g, s in zip(games, st) if g["standoff"] == so]
        out["by_standoff"][so] = {"n": len(gs), "win": mean_se([g["outcome"] == "WIN" for g, _ in gs]),
                                  "adj": mean_se([s["adj"] for _, s in gs]),
                                  "phys_dmg_rl": mean_se([s["phys_dmg_rl"] for _, s in gs])}
    return out


def _fmt(x):
    if isinstance(x, tuple) and len(x) == 2:
        return f"{x[0]:.3f} ± {x[1]:.3f}"
    return str(x)


def report(java: dict, sims: dict[str, dict]) -> str:
    lines = []
    keys = [k for k, v in java.items() if isinstance(v, tuple)]
    hdr = f"{'quantity':34s} {'java (n=%d)' % java['n']:>22s}"
    for lab, s in sims.items():
        hdr += f" {lab + ' (n=%d)' % s['n']:>22s} {'z':>6s}"
    lines.append(hdr)
    for k in keys:
        ln = f"{k:34s} {_fmt(java[k]):>22s}"
        for s in sims.values():
            ln += f" {_fmt(s[k]):>22s} {z(s[k], java[k]):6.1f}"
        lines.append(ln)
    for lab, s in [("java", java), *sims.items()]:
        lines.append(f"\n[{lab}] endings rl {dict(s['end_rl'])} opp {dict(s['end_opp'])}")
        for so, v in s["by_standoff"].items():
            lines.append(f"  standoff {so}: n {v['n']} win {_fmt(v['win'])} adj {_fmt(v['adj'])} "
                         f"phys dmg {_fmt(v['phys_dmg_rl'])}")
        for t, a in sorted(s["attacks"].items()):
            lines.append(f"  {t}: per game {_fmt(a['per_game'])} hit {_fmt(a['hit_rate'])} "
                         f"tn {_fmt(a['tn_mean'])} dmg/hit {_fmt(a['dmg_per_hit'])}")
            lines.append(f"     tn {a['tn_hist']}  loc {a['loc_hist']}  dmg {a['dmg_hist']}")
    return "\n".join(lines)


def _load(path):
    return [json.loads(line) for line in open(path) if line.strip()]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("sim")
    a.add_argument("--unit", default="preta")
    a.add_argument("--games", type=int, default=1000)
    a.add_argument("--seed0", type=int, default=0)
    a.add_argument("--workers", type=int, default=3)
    a.add_argument("--out", required=True)
    b = sub.add_parser("report")
    b.add_argument("--java", nargs="+", required=True)
    b.add_argument("--sim", nargs="+", required=True)
    b.add_argument("--sim-label", nargs="*")
    b.add_argument("--json")
    args = ap.parse_args(argv)
    if args.cmd == "sim":
        recs = run_sim(args.unit, args.games, args.workers, args.seed0)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
        errs = sum(1 for r in recs if "error" in r)
        wins = sum(r.get("outcome") == "WIN" for r in recs)
        print(f"{len(recs)} games, {errs} errors, RL win {100 * wins / len(recs):.1f} %")
        return 0
    java_games = [java_rows(r) for p in args.java for r in _load(p) if "error" not in r]
    labels = args.sim_label or [Path(p).stem for p in args.sim]
    sims = {lab: summarize(_load(p)) for lab, p in zip(labels, args.sim)}
    js = summarize(java_games)
    print(report(js, sims))
    if args.json:
        Path(args.json).write_text(json.dumps({"java": js, "sim": sims}, default=str, indent=1))
    return 0


if __name__ == "__main__":
    # A workstation job: waits for room in the memory budget, runs capped (megamek_gym/workstation.py).
    from megamek_gym import workstation
    workstation.ensure_job("tool", default_workers=3)
    sys.exit(main())
