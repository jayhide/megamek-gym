"""How far the ExpectedDamage reward term moves with each weapon's expected
damage on a hit instead of its static full-rack / short-range damage.

``reward.ExpectedDamageReward`` pays ``P(hit) x damage`` per weapon of each side's
fire plan, with ``damage`` the observation's static field: a cluster weapon's whole
rack (SRM 6 = 12), a variable-damage weapon's short-range damage (Snub-Nose PPC =
10). This probe plays seeded greedy games of a stored checkpoint and, per step,
computes the term both ways:

* static: the reward as it is (checked against ``ExpectedDamageReward.compute``);
* expected: cluster weapons at the 2d6 expectation of the cluster table
  (``unit.cluster_hits``) x per-missile damage, variable-damage weapons at
  ``unit.weapon_damage_at_range`` of the volley's effective distance.

The firing report is annotated by wrapping ``Game._build_firing_report`` inside this
process only; nothing in the sim or the reward changes. In the first
``--order-games`` games every decision also scores up to 16 candidate moves (policy
top-k + random, ``oracle.OracleWorker.make_candidates``) on clones of the game with
one shared seed, for the ordering comparison.

    python tools/analysis/expected_damage_probe.py play --checkpoint runs/<run>/checkpoints/latest.pt \\
        --cell treb_woodland --games 100 --order-games 20 --out runs/analysis/d025 \\
        --megamek-dir ../megamek
    python tools/analysis/expected_damage_probe.py summarize runs/analysis/d025

Entry: docs/experiments/2026-12-16-expected-weapon-damage.md.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

BANDS = (("1-3", 0, 3), ("4-6", 4, 6), ("7-9", 7, 9), ("10-13", 10, 13), ("14+", 14, 10 ** 6))
NORMALIZER = 20.0


def _p2d6(total: int) -> float:
    return (6 - abs(total - 7)) / 36.0


def expected_cluster_hits(rack: int) -> float:
    """Expected missiles of a *rack* on an unmodified 2d6 cluster roll."""
    from megamek_gym.sim.unit import cluster_hits
    return sum(_p2d6(r) * cluster_hits(r, rack) for r in range(2, 13))


def weapon_kind(w) -> str:
    if w.is_cluster:
        return "cluster"
    if w.damage_short > 0:
        return "variable"
    return "fixed"


def static_damage(w) -> float:
    """The observation's ``damage`` field (``Unit.to_obs_dict``)."""
    return float(w.damage * w.cluster_size if w.is_cluster else w.damage)


def expected_damage_on_hit(w, dist: int) -> float:
    from megamek_gym.sim.unit import weapon_damage_at_range
    if w.is_cluster:
        return expected_cluster_hits(w.cluster_size) * w.damage
    return float(weapon_damage_at_range(w, dist))


def install_report_annotation() -> None:
    """Wrap ``Game._build_firing_report`` (this process only) so every weapon
    entry carries its static and expected damage on a hit and the distance."""
    from megamek_gym.sim.firing import effective_distance
    from megamek_gym.sim.game import Game

    orig = Game._build_firing_report
    if getattr(orig, "_d025", False):
        return

    def annotate(entries, attacker, target, board):
        d = effective_distance(attacker, target, board)
        for e in entries:
            w = attacker.template.weapons[e["weapon_index"]]
            e["_d025"] = (static_damage(w), expected_damage_on_hit(w, d), d, weapon_kind(w))

    def wrapped(self):
        rep = orig(self)
        tid = rep.get("rl_target_entity_id")
        tgt = next((o for o in self.opp_units if o.entity_id == tid), self.opp_units[0])
        annotate(rep.get("rl_weapons", []), self.rl_unit, tgt, self.board)
        for o, ws in zip(self.opp_units, rep.get("opp_weapons", [])):
            annotate(ws, o, self.rl_unit, self.board)
        return rep

    wrapped._d025 = True
    Game._build_firing_report = wrapped


def side_sums(weapons) -> dict:
    """P(hit)-weighted static / expected damage of one side, by weapon kind."""
    from megamek_gym.reward import hit_probability
    out = {"static": 0.0, "expected": 0.0, "dist": None}
    for k in ("cluster", "variable", "fixed"):
        out[f"static_{k}"] = 0.0
        out[f"expected_{k}"] = 0.0
    for fw in weapons or []:
        if "_d025" in fw:
            out["dist"] = fw["_d025"][2]
        if not fw.get("can_fire", False) or fw.get("impossible", False):
            continue
        tn = fw.get("to_hit_value")
        if tn is None:
            continue
        p = hit_probability(tn)
        if p <= 0:
            continue
        s, e, _, kind = fw["_d025"]
        out["static"] += p * s
        out["expected"] += p * e
        out[f"static_{kind}"] += p * s
        out[f"expected_{kind}"] += p * e
    return out


def step_terms(reward_obs: dict, terminated: bool, rl_owner: int) -> dict | None:
    """Both terms of one step (1v1), or None without a firing report."""
    from megamek_gym.reward import ExpectedDamageReward
    if terminated and not reward_obs.get("units"):
        return None
    fr = reward_obs.get("firing_report")
    if not fr:
        return None
    rl = side_sums(fr.get("rl_weapons"))
    opp_raw = fr.get("opp_weapons", [])
    opp_list = opp_raw[0] if opp_raw and isinstance(opp_raw[0], list) else opp_raw
    if opp_raw and isinstance(opp_raw[0], list) and len(opp_raw) != 1:
        raise SystemExit("1v1 only")
    opp = side_sums(opp_list)
    melee = float(sum(fr.get("opp_melee_expected") or []))
    static = (rl["static"] - opp["static"] - melee) / NORMALIZER
    expected = (rl["expected"] - opp["expected"] - melee) / NORMALIZER
    ref = ExpectedDamageReward(normalizer=NORMALIZER)
    ref.set_rl_owner(rl_owner)
    check = ref.compute({}, reward_obs, terminated)
    if abs(check - static) > 1e-9:
        raise RuntimeError(f"static term {static} != reward's {check}")
    return {"static": static, "expected": expected, "melee": melee,
            "dist": rl["dist"] if rl["dist"] is not None else opp["dist"],
            "rl": {k: v for k, v in rl.items() if k != "dist"},
            "opp": {k: v for k, v in opp.items() if k != "dist"}}


def play(args) -> None:
    import numpy as np
    import torch

    from megamek_gym.agent import load_config_from_checkpoint, load_spatial_agent
    from megamek_gym.config import MegaMekConfig
    from megamek_gym.oracle import OracleConfig, OracleWorker
    from megamek_gym.sim import movement
    from megamek_gym.sim.env import EncodedState, MegaMekSimEnv

    torch.set_num_threads(1)
    install_report_annotation()
    cfg = MegaMekConfig.from_saved(load_config_from_checkpoint(args.checkpoint))
    if args.megamek_dir:
        cfg.megamek_dir = args.megamek_dir   # board files of non-embedded boards
    if cfg.reward_mode != "expected":
        print(f"note: checkpoint trained with reward_mode {cfg.reward_mode!r}")
    env = MegaMekSimEnv(config=cfg)
    agent, ckpt, _ = load_spatial_agent(args.checkpoint, board_h=cfg.resolved_board_height,
                                         board_w=cfg.resolved_board_width,
                                         device=torch.device("cpu"))
    worker = OracleWorker(env, agent, cfg, OracleConfig(k=8, n_random=8, facing_alts=False))
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{args.cell}.jsonl"
    meta = {"cell": args.cell, "checkpoint": str(args.checkpoint), "rl_unit": cfg.rl_unit,
            "opponent_unit": cfg.opponent_unit, "board": cfg.board,
            "pathfind": movement.PATHFIND_STATUS.get("form"), "games": args.games,
            "order_games": args.order_games, "seed0": args.seed0}
    t0 = time.time()
    with path.open("w") as f:
        f.write(json.dumps({"meta": meta}) + "\n")
        for g in range(args.games):
            seed = args.seed0 + g
            obs, info = env.reset(seed=seed)
            done = False
            step = 0
            steps = []
            orders = []
            while not done:
                enc = EncodedState(obs=obs, masks=info["action_mask"], lookup=env._hex_move_lookup)
                game = env._game
                if g < args.order_games:
                    cands = worker.make_candidates(game, enc, random.Random(seed * 1000 + step))
                    cseed = seed * 1000 + step + 7
                    vals = []
                    for c in cands:
                        clone = game.clone(cseed)
                        od = clone.step(c.move_idx, fire_target=c.target)
                        rv = MegaMekSimEnv._reward_view(od)
                        t = step_terms(rv, bool(od.get("terminated")), env._rl_owner)
                        vals.append((c.source, 0.0 if t is None else t["static"],
                                     0.0 if t is None else t["expected"]))
                    orders.append({"step": step, "round": game.round, "cands": vals})
                action = worker.greedy_actions([enc])[0]
                obs, _, term, trunc, info = env.step(np.asarray(action))
                t = step_terms(env._curr_obs, bool(term), env._rl_owner)
                steps.append({"step": step, "t": t})
                step += 1
                done = term or trunc
            f.write(json.dumps({"game": g, "seed": seed, "outcome": info.get("game_outcome", 0),
                                "steps": steps, "orders": orders}) + "\n")
            f.flush()
            print(f"{args.cell} game {g + 1}/{args.games} steps {step} "
                  f"{time.time() - t0:.0f}s", flush=True)


def _band(d):
    for name, lo, hi in BANDS:
        if d is not None and lo <= d <= hi:
            return name
    return "none"


def _kendall(a, b):
    n = len(a)
    conc = disc = 0
    for i in range(n):
        for j in range(i + 1, n):
            s = (a[i] - a[j]) * (b[i] - b[j])
            if s > 0:
                conc += 1
            elif s < 0:
                disc += 1
    return (conc - disc) / (conc + disc) if conc + disc else None


def summarize_cell(path: Path) -> dict:
    lines = [json.loads(x) for x in path.read_text().splitlines()]
    meta = lines[0]["meta"]
    games = lines[1:]
    st, ex = [], []
    ep_st, ep_ex = [], []
    side = {"rl_static": 0.0, "rl_expected": 0.0, "opp_static": 0.0, "opp_expected": 0.0}
    bands = {b[0]: {"n": 0, "d_term": 0.0, "static": 0.0, "d_rl": 0.0, "d_opp": 0.0}
             for b in BANDS}
    kinds = {}
    n_fire = 0
    for g in games:
        s_ep = e_ep = 0.0
        for rec in g["steps"]:
            t = rec["t"]
            s = t["static"] if t else 0.0
            e = t["expected"] if t else 0.0
            st.append(s)
            ex.append(e)
            s_ep += s
            e_ep += e
            if not t:
                continue
            n_fire += 1
            for k in ("static", "expected"):
                side[f"rl_{k}"] += t["rl"][k]
                side[f"opp_{k}"] += t["opp"][k]
            for sd in ("rl", "opp"):
                for kind in ("cluster", "variable", "fixed"):
                    kinds.setdefault(f"{sd}_{kind}", [0.0, 0.0])
                    kinds[f"{sd}_{kind}"][0] += t[sd][f"static_{kind}"]
                    kinds[f"{sd}_{kind}"][1] += t[sd][f"expected_{kind}"]
            b = bands[_band(t["dist"])] if _band(t["dist"]) in bands else None
            if b is not None:
                b["n"] += 1
                b["d_term"] += e - s
                b["static"] += s
                b["d_rl"] += t["rl"]["expected"] - t["rl"]["static"]
                b["d_opp"] += t["opp"]["expected"] - t["opp"]["static"]
        ep_st.append(s_ep)
        ep_ex.append(e_ep)
    n = len(st)
    mean_abs_s = sum(abs(x) for x in st) / n
    c = sum(a * b for a, b in zip(st, ex)) / max(1e-12, sum(a * a for a in st))
    resid = sum(abs(b - c * a) for a, b in zip(st, ex)) / n
    d = [b - a for a, b in zip(st, ex)]
    # ordering
    n_dec = n_qual = n_arg = 0
    pairs = flips = 0
    taus = []
    for g in games:
        for o in g["orders"]:
            n_dec += 1
            ss = [c_[1] for c_ in o["cands"]]
            ee = [c_[2] for c_ in o["cands"]]
            if len(ss) < 2 or max(ss) - min(ss) <= 0.01:
                continue
            n_qual += 1
            tau = _kendall(ss, ee)
            if tau is not None:
                taus.append(tau)
            if max(range(len(ss)), key=lambda i: (ss[i], -i)) != \
                    max(range(len(ee)), key=lambda i: (ee[i], -i)):
                # an argmax change only counts when the expected order really differs
                # (not a tie in the expected term)
                i_s = max(range(len(ss)), key=lambda i: (ss[i], -i))
                if max(ee) - ee[i_s] > 1e-9:
                    n_arg += 1
            for i in range(len(ss)):
                for j in range(i + 1, len(ss)):
                    if abs(ss[i] - ss[j]) > 0.01:
                        pairs += 1
                        if (ss[i] - ss[j]) * (ee[i] - ee[j]) < 0:
                            flips += 1
    taus.sort()
    nf = max(1, n_fire)
    return {
        "cell": meta["cell"], "rl_unit": meta["rl_unit"], "opponent": meta["opponent_unit"],
        "board": meta["board"], "games": len(games), "steps": n, "fire_steps": n_fire,
        "mean_static": sum(st) / n, "mean_expected": sum(ex) / n,
        "mean_abs_static": mean_abs_s, "mean_abs_delta": sum(abs(x) for x in d) / n,
        "mean_delta": sum(d) / n, "c": c, "resid_rel": resid / mean_abs_s if mean_abs_s else 0.0,
        "ep_static": sum(ep_st) / len(ep_st), "ep_expected": sum(ep_ex) / len(ep_ex),
        "ep_mean_abs_delta": sum(abs(b - a) for a, b in zip(ep_st, ep_ex)) / len(ep_st),
        "side_per_fire_step": {k: v / nf for k, v in side.items()},
        "kinds_per_fire_step": {k: [v[0] / nf, v[1] / nf] for k, v in kinds.items()
                                if v[0] or v[1]},
        "bands": {k: {"n": v["n"], "mean_d_term": v["d_term"] / v["n"],
                      "mean_static": v["static"] / v["n"],
                      "mean_d_rl_pts": v["d_rl"] / v["n"], "mean_d_opp_pts": v["d_opp"] / v["n"]}
                  for k, v in bands.items() if v["n"]},
        "order": {"decisions": n_dec, "qualifying": n_qual,
                  "argmax_changed": n_arg, "argmax_changed_share": n_arg / n_qual if n_qual else 0,
                  "pairs": pairs, "flips": flips, "flip_share": flips / pairs if pairs else 0,
                  "tau_median": taus[len(taus) // 2] if taus else None,
                  "tau_p10": taus[len(taus) // 10] if taus else None},
    }


def summarize(args) -> None:
    out = [summarize_cell(p) for p in sorted(Path(args.dir).glob("*.jsonl"))]
    text = json.dumps(out, indent=1)
    (Path(args.dir) / "summary.json").write_text(text)
    print(text)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("play", help="play seeded greedy games and record both terms per step")
    a.add_argument("--checkpoint", required=True)
    a.add_argument("--cell", required=True, help="name of the output file (<cell>.jsonl)")
    a.add_argument("--games", type=int, default=100)
    a.add_argument("--order-games", type=int, default=20)
    a.add_argument("--seed0", type=int, default=1)
    a.add_argument("--out", required=True)
    a.add_argument("--megamek-dir", default="", help="megamek checkout (boards other than Woodland)")
    s = sub.add_parser("summarize", help="summarize every <cell>.jsonl of a directory")
    s.add_argument("dir")
    args = p.parse_args(argv)
    play(args) if args.cmd == "play" else summarize(args)


if __name__ == "__main__":
    main()
