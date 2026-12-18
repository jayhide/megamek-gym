"""Per-round, per-side firing / movement quantities of the parity harness's dual
arm in the sim (T-1001; docs/experiments/2026-12-17-dual-rl-path-term.md): which quantity differs between the unit on
the RL code path and the scripted opponent on the opponent code path.

Plays ``outcome_parity._play_sim_game`` games of one dual cell with
``Game._resolve_firing`` wrapped to record, for each side and each round with
a firing phase: distance, line of sight (``unit_fire_los``), the fire plan
(weapons, expected damage, spotted instead), shots declared and hit, mean
to-hit number, damage dealt, the side's own move (type, hexes, its TMM) and
heat at the phase. Prints means per side (and per side x first mover).

``--no-opp-spot``: the scripted opponent never spots instead of firing
(Java's dual opponent is an RL client whose fire is PrincessFireProxy's, which
never spots). A no-op since the T-1000 fix: the sim's ``_fire_plan`` spots
only when ``Game.princess_controls_opponents``, False in the dual arm; kept to
reproduce the entry's commands.

Usage:
  python tools/validation/dual_side_probe.py UNIT BOARD RLX RLY OPPX OPPY \\
      --games N [--seed0 S] [--workers W] [--no-opp-spot] [--out FILE.jsonl]
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import statistics as st
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools", "validation"))

import outcome_parity as op  # noqa: E402

_ROWS: list = []
_NO_OPP_SPOT = False


def _patch(no_opp_spot: bool) -> None:
    from megamek_gym.sim import game_combat
    from megamek_gym.sim.firing import target_movement_modifier, unit_fire_los
    from megamek_gym.sim.game import Game

    global _NO_OPP_SPOT
    _NO_OPP_SPOT = no_opp_spot
    if no_opp_spot:
        orig_spot = game_combat.spots_instead_of_firing
        # only the dual arm runs through here: the opponent is never Princess
        game_combat.spots_instead_of_firing = lambda plan: False
        game_combat._orig_spot = orig_spot

    orig = Game._resolve_firing

    def wrapped(self):
        rl, opp = self.rl_unit, self.opp_unit
        alive = not rl.destroyed and not opp.destroyed
        pre = {}
        if alive:
            for s, u, t in (("rl", rl, opp), ("opp", opp, rl)):
                pre[s] = {
                    "los": bool(unit_fire_los(u, t, self.board, self.los_table)[0]),
                    "mt": u.movement_type, "mh": u.moved_hexes,
                    "tmm": target_movement_modifier(u.moved_hexes, u.movement_type == "jump"),
                    "heat": u.heat, "prone": bool(u.prone), "facing": u.facing,
                }
        res = orig(self)
        if alive:
            rl_res, opp_res = res[0], res[1][0]
            plans = getattr(self, "_fire_plans", {})
            spotters = getattr(self, "_spotters", set())
            row = {"round": self.round, "rl_first": bool(self.rl_moves_first),
                   "dist": self.board.hex_distance(rl.x, rl.y, opp.x, opp.y)}
            for s, u, t, r in (("rl", rl, opp, rl_res), ("opp", opp, rl, opp_res)):
                plan = plans.get((u.entity_id, t.entity_id))
                hits = r.get("hits", []) if r else []
                tns = [h["tn"] for h in hits if "tn" in h]
                row[s] = dict(pre[s],
                              plan_n=len(plan.weapons) if plan else 0,
                              plan_ed=plan.expected_damage if plan else 0.0,
                              spot=u.entity_id in spotters,
                              shots=len(hits), hit=sum(1 for h in hits if h.get("hit")),
                              tn=(sum(tns) / len(tns)) if tns else None,
                              dmg=(r.get("total_damage", 0) if r else 0))
            _ROWS.append(row)
        return res

    Game._resolve_firing = wrapped


def _init(no_opp_spot: bool) -> None:
    _patch(no_opp_spot)


def _play(args):
    cell, seed = args
    _ROWS.clear()
    try:
        rec = op.play_sim_game(cell, seed)
    except Exception as e:  # noqa: BLE001
        return {"seed": seed, "error": repr(e)}
    return {"seed": seed, "outcome": rec["outcome"], "rounds": rec["rounds"],
            "dmg_taken": {s: rec["sides"][s]["dmg_taken"] for s in ("rl", "opp")},
            "ammo_used": {s: rec["sides"][s]["ammo_used"] for s in ("rl", "opp")},
            "rows": list(_ROWS)}


def summarize(games: list[dict], label: str) -> None:
    ok = [g for g in games if "error" not in g]
    print(f"== {label}: {len(ok)} games ({len(games) - len(ok)} errors)")
    out = defaultdict(int)
    for g in ok:
        out[g["outcome"]] += 1
    print("  outcome %:", {k: round(100 * v / len(ok), 1) for k, v in sorted(out.items())})
    for s in ("rl", "opp"):
        print(f"  {s:3s} dmg_taken {st.mean(g['dmg_taken'][s] for g in ok):6.2f}"
              f"  ammo_used {st.mean(g['ammo_used'][s] for g in ok):6.2f}")
    rows = [r for g in ok for r in g["rows"]]
    print(f"  firing phases: {len(rows)}; mean dist {st.mean(r['dist'] for r in rows):.2f}")
    for sub, pred in (("all", lambda r: True), ("rl moved first", lambda r: r["rl_first"]),
                      ("opp moved first", lambda r: not r["rl_first"])):
        rr = [r for r in rows if pred(r)]
        if not rr:
            continue
        print(f"  -- {sub} ({len(rr)} phases)")
        for s in ("rl", "opp"):
            x = [r[s] for r in rr]
            tns = [v["tn"] for v in x if v["tn"] is not None]
            print(f"   {s:3s} los {st.mean(v['los'] for v in x):.3f} plan {st.mean(v['plan_n'] > 0 for v in x):.3f}"
                  f" spot {st.mean(v['spot'] for v in x):.3f} ed {st.mean(v['plan_ed'] for v in x):.3f}"
                  f" shots {st.mean(v['shots'] for v in x):.3f} hits {st.mean(v['hit'] for v in x):.3f}"
                  f" tn {st.mean(tns) if tns else float('nan'):.2f} dmg {st.mean(v['dmg'] for v in x):.3f}"
                  f" tmm {st.mean(v['tmm'] for v in x):.3f} mh {st.mean(v['mh'] for v in x):.2f}"
                  f" heat {st.mean(v['heat'] for v in x):.2f} prone {st.mean(v['prone'] for v in x):.3f}"
                  f" jump {st.mean(v['mt'] == 'jump' for v in x):.3f} run {st.mean(v['mt'] == 'run' for v in x):.3f}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("unit")
    ap.add_argument("board")
    ap.add_argument("rl", nargs=2, type=int)
    ap.add_argument("opp", nargs=2, type=int)
    ap.add_argument("--games", type=int, default=1000)
    ap.add_argument("--seed0", type=int, default=100000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no-opp-spot", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    cell = {"arm": "dual", "rl_unit": a.unit, "opp_unit": a.unit, "board": a.board,
            "rl_start": list(a.rl), "opp_start": list(a.opp), "max_rounds": 40,
            "epsilon": 0.2, "standoff": None, "policy": "engage"}
    jobs = [(cell, a.seed0 + i) for i in range(a.games)]
    with mp.get_context("fork").Pool(a.workers, initializer=_init, initargs=(a.no_opp_spot,)) as pool:
        games = pool.map(_play, jobs, chunksize=10)
    if a.out:
        with open(a.out, "w") as f:
            for g in games:
                f.write(json.dumps(g) + "\n")
    summarize(games, f"{a.unit} {a.board} rl{tuple(a.rl)} opp{tuple(a.opp)}"
                     f"{' no-opp-spot' if a.no_opp_spot else ''}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
