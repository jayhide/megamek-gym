"""How the games of a standoff cell unfold, per checkpoint and per matched seed, from stored
``loss_anatomy.py run`` records (no games played).

Per checkpoint: game classes (WIN / LOSS / ``loss_anatomy.cap_class``), the **first round in sight** (fis:
first ``round_series`` row with line of sight either way), both units' positions and distance at
fixed rounds, the share of games whose RL unit is on the cell's *stand set* / Princess on its
*park set*, and Princess's **park round** (first round from which she stands ``PARK_RUN`` rounds
on one hex out of sight).

Stand / park sets of a cell: the RL unit's (Princess's) hexes over the last ``CAP_WINDOW`` rounds
of the base arm's P-class cap draws, pooled over its seeds, most frequent first, until they cover
``SET_COVER`` of those positions.

Per matched seed (env seed = same start hexes and dice until the policies differ): the cell's
*base-standoff seeds* (P or E cap draws for every base checkpoint), and per other checkpoint the
share of them it exits (any other class), split into *never entered* / *entered and left*
(entered = ``ENTER_RUN`` consecutive rounds out of sight with the RL unit on the stand set), the
exits' W / L, fis and who moved into sight.

Usage::

    standoff_paths.py CELL:ARM:SEED=record.json.gz ... [--base reach] [--json out.json]

(docs/experiments/2026-12-07-urbie-standoff-pred.md)
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from loss_anatomy import CAP_WINDOW, cap_class, read_json  # noqa: E402

from megamek_gym.reward import hex_distance as _hex_distance  # noqa: E402

SET_COVER = 0.8
ENTER_RUN = 5
PARK_RUN = 5
AT_ROUNDS = (3, 5, 10)
FIS_BY = (3, 5, 8)
RL, OPP = 0, 1


def rows(g: dict) -> dict[int, dict]:
    return {r["r"]: r for r in g["round_series"]}


def fis(g: dict) -> int | None:
    """First round with line of sight either way; None if never."""
    for r in sorted(g["round_series"], key=lambda r: r["r"]):
        if any(r["sees"]):
            return r["r"]
    return None


def pos_at(g: dict, rnd: int, side: int) -> tuple | None:
    row = rows(g).get(rnd)
    return tuple(row["pos"][side]) if row else None


def hex_distance(a, b) -> int:
    return _hex_distance(a[0], a[1], b[0], b[1])


def position_set(games: list[dict], side: int, cap: int = 40, cover: float = SET_COVER) -> list[tuple]:
    """Hexes of ``side`` over the last CAP_WINDOW rounds of the P-class cap draws, most frequent
    first, until ``cover`` of those positions."""
    c: Counter = Counter()
    for g in games:
        if cap_class(g, cap) != "P":
            continue
        for r in g["round_series"]:
            if cap - CAP_WINDOW < r["r"] <= cap:
                c[tuple(r["pos"][side])] += 1
    total = sum(c.values())
    out, acc = [], 0
    for h, n in c.most_common():
        if total and acc >= cover * total:
            break
        out.append(h)
        acc += n
    return out


def entered(g: dict, stand: set) -> bool:
    run = 0
    for r in sorted(g["round_series"], key=lambda r: r["r"]):
        if not any(r["sees"]) and tuple(r["pos"][RL]) in stand:
            run += 1
            if run >= ENTER_RUN:
                return True
        else:
            run = 0
    return False


def park_round(g: dict) -> int | None:
    """First round from which Princess stands PARK_RUN consecutive rounds on one hex, out of sight."""
    rs = sorted(g["round_series"], key=lambda r: r["r"])
    for i in range(len(rs) - PARK_RUN + 1):
        w = rs[i:i + PARK_RUN]
        if all(not any(r["sees"]) and r["pos"][OPP] == w[0]["pos"][OPP] for r in w):
            return w[0]["r"]
    return None


def closer(g: dict) -> str | None:
    """Which unit's hex changed in the first round in sight (rl / opp / both / neither)."""
    f = fis(g)
    if f is None:
        return None
    rr = rows(g)
    prev = rr.get(f - 1)
    before = [tuple(h) for h in (prev["pos"] if prev else g.get("starts", [None, None]))]
    now = [tuple(h) for h in rr[f]["pos"]]
    moved = [before[s] != now[s] for s in (RL, OPP)]
    return {(True, True): "both", (True, False): "rl", (False, True): "opp", (False, False): "neither"}[tuple(moved)]


def game_class(g: dict, cap: int = 40) -> str:
    """WIN, LOSS, DRAW:<cap class> (``loss_anatomy.game_class`` without the loss lever)."""
    if g["outcome"] in ("WIN", "LOSS"):
        return g["outcome"]
    return "DRAW:" + (cap_class(g, cap) or "early")


def _pct(n: int, d: int) -> float | None:
    return round(100.0 * n / d, 1) if d else None


def _median(xs: list) -> float | None:
    return statistics.median(xs) if xs else None


def checkpoint_summary(games: list[dict], stand: set, park: set, cap: int = 40) -> dict:
    n = len(games)
    cls = Counter(game_class(g, cap) for g in games)
    f = [fis(g) for g in games]
    out = {"games": n,
           "W": _pct(cls["WIN"], n), "L": _pct(cls["LOSS"], n),
           "P": _pct(cls["DRAW:P"], n), "E": _pct(cls["DRAW:E"], n),
           "s": _pct(cls["DRAW:P"] + cls["DRAW:E"], n),
           "fis_never": _pct(sum(x is None for x in f), n),
           "fis_median": _median([x for x in f if x is not None]),
           "mean_rounds": round(sum(g["rounds"] for g in games) / n, 1) if n else None}
    for k in FIS_BY:
        out[f"fis_le{k}"] = _pct(sum(x is not None and x <= k for x in f), n)
    for k in AT_ROUNDS:
        live = [g for g in games if pos_at(g, k, RL) is not None]
        out[f"r{k}_live"] = _pct(len(live), n)
        out[f"r{k}_rl_on_stand"] = _pct(sum(pos_at(g, k, RL) in stand for g in live), n)
        out[f"r{k}_opp_on_park"] = _pct(sum(pos_at(g, k, OPP) in park for g in live), n)
        ds = [hex_distance(pos_at(g, k, RL), pos_at(g, k, OPP)) for g in live]
        out[f"r{k}_dist"] = round(sum(ds) / len(ds), 2) if ds else None
    pr = [park_round(g) for g in games]
    out["parked"] = _pct(sum(x is not None for x in pr), n)
    out["parked_by8"] = _pct(sum(x is not None and x <= 8 for x in pr), n)
    out["park_median"] = _median([x for x in pr if x is not None])
    out["entered"] = _pct(sum(entered(g, stand) for g in games), n)
    cl = Counter(closer(g) for g in games if fis(g) is not None)
    out["closer"] = {k: _pct(v, sum(cl.values())) for k, v in sorted(cl.items())}
    return out


def standoff_seeds(base_recs: list[list[dict]], cap: int = 40) -> set[int]:
    sets = [{g["seed"] for g in games if cap_class(g, cap) in ("P", "E")} for games in base_recs]
    return set.intersection(*sets) if sets else set()


def matched_summary(games: list[dict], seeds: set[int], stand: set, cap: int = 40) -> dict:
    """On the base-standoff seeds: what this checkpoint does."""
    sel = [g for g in games if g["seed"] in seeds]
    n = len(sel)
    stay = [g for g in sel if cap_class(g, cap) in ("P", "E")]
    ex = [g for g in sel if cap_class(g, cap) not in ("P", "E")]
    ent = [g for g in ex if entered(g, stand)]
    f = [fis(g) for g in ex]
    cl = Counter(closer(g) for g in ex if fis(g) is not None)
    pr_before = [g for g in ex if park_round(g) is not None and (fis(g) is None or park_round(g) < fis(g))]
    return {"seeds": n,
            "exit": _pct(len(ex), n),
            "exit_W": _pct(sum(g["outcome"] == "WIN" for g in ex), n),
            "exit_L": _pct(sum(g["outcome"] == "LOSS" for g in ex), n),
            "exit_entered_left": _pct(len(ent), n),
            "exit_never_entered": _pct(len(ex) - len(ent), n),
            "stay_entered": _pct(sum(entered(g, stand) for g in stay), len(stay)),
            "stay_fis_never": _pct(sum(fis(g) is None for g in stay), len(stay)),
            "stay_fis_median": _median([fis(g) for g in stay if fis(g) is not None]),
            "parked_by8": _pct(sum(park_round(g) is not None and park_round(g) <= 8 for g in sel), n),
            "park_median": _median([park_round(g) for g in sel if park_round(g) is not None]),
            "exit_fis_le5": _pct(sum(x is not None and x <= 5 for x in f), len(ex)),
            "exit_fis_le8": _pct(sum(x is not None and x <= 8 for x in f), len(ex)),
            "exit_fis_median": _median([x for x in f if x is not None]),
            "exit_parked_before_sight": _pct(len(pr_before), len(ex)),
            "exit_closer": {k: _pct(v, sum(cl.values())) for k, v in sorted(cl.items())}}


def fis_curve(games: list[dict], upto: int = 40) -> list[float]:
    f = [fis(g) for g in games]
    return [_pct(sum(x is not None and x <= k for x in f), len(games)) for k in range(1, upto + 1)]


def analyse(specs: list[tuple[str, str, str, str]], base: str = "reach", cap: int = 40) -> dict:
    """specs: (cell, arm, seed, path)."""
    recs: dict = defaultdict(dict)
    for cell, arm, seed, path in specs:
        recs[cell][(arm, seed)] = read_json(path)["games"]
    out = {}
    for cell, by in recs.items():
        base_games = [g for (a, _), gs in by.items() if a == base for g in gs]
        stand = position_set(base_games, RL, cap)
        park = position_set(base_games, OPP, cap)
        seeds = standoff_seeds([gs for (a, _), gs in by.items() if a == base], cap)
        cell_out = {"stand_set": [list(h) for h in stand], "park_set": [list(h) for h in park],
                    "base_standoff_seeds": len(seeds), "checkpoints": {}}
        for (arm, seed), gs in sorted(by.items()):
            cell_out["checkpoints"][f"{arm}:{seed}"] = {
                "summary": checkpoint_summary(gs, set(stand), set(park), cap),
                "matched": matched_summary(gs, seeds, set(stand), cap),
                "fis_curve": fis_curve(gs, cap)}
        out[cell] = cell_out
    return out


def _parse(spec: str) -> tuple[str, str, str, str]:
    key, path = spec.split("=", 1)
    cell, arm, seed = key.split(":")
    return cell, arm, seed, path


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("specs", nargs="+", help="CELL:ARM:SEED=record (loss_anatomy run record)")
    p.add_argument("--base", default="reach", help="arm whose P draws define the stand / park sets")
    p.add_argument("--cap", type=int, default=40)
    p.add_argument("--json", default=None)
    a = p.parse_args(argv)
    res = analyse([_parse(s) for s in a.specs], a.base, a.cap)
    for cell, c in res.items():
        print(f"== {cell}: stand {c['stand_set']} park {c['park_set']} base-standoff seeds {c['base_standoff_seeds']}")
        for k, v in c["checkpoints"].items():
            s, m = v["summary"], v["matched"]
            print(f"  {k:14s} W {s['W']} L {s['L']} s {s['s']} | fis<=3/5/8 {s['fis_le3']}/{s['fis_le5']}/{s['fis_le8']}"
                  f" never {s['fis_never']} med {s['fis_median']} | r10 stand {s['r10_rl_on_stand']} park"
                  f" {s['r10_opp_on_park']} | parked<=8 {s['parked_by8']} | exit {m['exit']}"
                  f" (never-ent {m['exit_never_entered']}, ent-left {m['exit_entered_left']}) fis<=8 {m['exit_fis_le8']}")
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
