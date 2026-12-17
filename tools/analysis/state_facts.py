"""How often the unit-state facts the observation leaves out are present in play (D-010 / D-011).

Plays greedy sim games of checkpoints (each on its own saved config, on this tree's sim) and
records, at every RL decision, the facts the network cannot see or derive today:

* per unit (RL and enemy): weapons out of ammunition but otherwise usable (the base block's
  weapon flag reads them usable), shut down, pilot hits, pilot unconscious;
* the enemy's finished move on rounds the RL unit moves second (its target movement modifier,
  whether it jumped, its attacker movement modifier);
* per destination, the move the action executes (``build_hex_move_lookup``) against what the
  board planes show: target movement modifier from the hexes moved vs from the minimum MP
  (``dest_mp_used``), a jump executed, the executed move's MP and fall risk vs the planes'.

Usage:
    python tools/analysis/state_facts.py run --checkpoint runs/<run>/checkpoints/latest.pt \\
        --num-games 60 --seed-base 1 --out rec.json
    python tools/analysis/state_facts.py run-many --manifest cells.txt --num-games 60 \\
        --workers 3 --out-dir DIR      # one "label path" per line
    python tools/analysis/state_facts.py report DIR/*.json [--md]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def _tmm(hexes: int, jump: bool) -> int:
    from megamek_gym.sim.firing import target_movement_modifier
    return target_movement_modifier(hexes, jump)


def _amm(m: dict, walk_mp: int) -> int:
    """Attacker movement modifier of a legal move: walk 1, run 2, jump 3, sprint 4 (no fire),
    stand still 0."""
    if m.get("mp_used", 0) == 0 and not m.get("is_jump"):
        return 0
    if m.get("is_jump"):
        return 3
    if m.get("is_sprint"):
        return 4
    return 2 if m.get("mp_used", 0) > walk_mp else 1


def unit_facts(u) -> dict:
    """The per-unit facts of a sim ``Unit``."""
    d = u.to_obs_dict()
    from megamek_gym.reward import weapon_unusable
    dry = [i for i, w in enumerate(d["weapons"]) if w["out_of_ammo"] and not weapon_unusable(w, d)]
    usable = [i for i, w in enumerate(d["weapons"]) if not weapon_unusable(w, d)]
    dmg = lambda idx: sum(d["weapons"][i]["damage"] for i in idx)  # noqa: E731
    return {"dry": len(dry), "dry_dmg_share": (dmg(dry) / dmg(usable)) if usable and dmg(usable) else 0.0,
            "all_dry": bool(usable) and len(dry) == len(usable),
            "shutdown": bool(u.shutdown), "pilot_hits": int(u.pilot_hits),
            "unconscious": bool(u.unconscious), "heat": int(u.heat)}


def decision_facts(env, obs) -> dict:
    """The facts of the decision the env is at (``env._last_raw_obs``, ``env._game``)."""
    from megamek_gym.observation import OBS_SIZE, _CH_FALL_RISK
    game = env._game
    od = env._last_raw_obs
    rl, opp = game.rl_unit, game.opp_units[0]
    rec = {"round": od.get("round", 0), "moves_first": bool(od.get("rl_moves_first", False)),
           "rl": unit_facts(rl), "opp": unit_facts(opp)}
    if not rec["moves_first"]:
        moved = opp.movement_type != "none" or opp.mp_used > 0
        rec["opp_move"] = {"moved": moved, "hexes": int(opp.moved_hexes),
                           "type": opp.movement_type,
                           "tmm": _tmm(opp.moved_hexes, opp.movement_type == "jump") if moved else 0}
    legal = od.get("legal_moves", [])
    lookup = env._hex_move_lookup
    rec["n_choices"] = len(lookup)
    W, H = env.board_width, env.board_height
    hw = W * H
    by_hex: dict = {}
    for (x, y, f), i in lookup.items():
        by_hex.setdefault((x, y), []).append(legal[i])
    walk = rl.walk_mp
    from megamek_gym.observation import dest_move_values
    me = next(u for u in od["units"] if u.get("id") == rl.entity_id)
    shown = dest_move_values(legal, lookup, me)   # what the dest_move block writes
    c = Counter()
    for (x, y), ms in by_hex.items():
        idx = y * W + x
        plane_mp = round(float(obs[OBS_SIZE + 14 * hw + idx]) * 20)
        plane_risk = float(obs[OBS_SIZE + _CH_FALL_RISK * hw + idx])
        tmm_exec = {_tmm(m.get("hexes_moved", 0), bool(m.get("is_jump"))) for m in ms}
        amm_exec = {_amm(m, walk) for m in ms}
        t_blk, a_blk, r_blk = shown[(x, y)]
        t_blk, a_blk = round(t_blk * 6), round(a_blk * 4)
        t_mp = _tmm(plane_mp, False)  # the modifier if every MP were a hex, ground
        t_dist = _tmm(game.board.hex_distance(rl.x, rl.y, x, y), False)  # straight-line hexes
        a_plane = 0 if plane_mp == 0 else (2 if plane_mp > walk else 1)
        c["hexes"] += 1
        c["tmm_varies_facing"] += len(tmm_exec) > 1
        c["amm_varies_facing"] += len(amm_exec) > 1
        c["tmm_rep_ne_mp"] += t_blk != t_mp
        c["tmm_rep_ne_dist"] += t_blk != t_dist
        c["amm_rep_ne_plane"] += a_blk != a_plane
        c["jump_exec"] += any(m.get("is_jump") for m in ms)
        c["jump_rep"] += a_blk == 3
        c["risk_ne_plane"] += abs(r_blk - plane_risk) > 1e-6
        c["risk_pos"] += r_blk > 0
        c[f"tmm_{t_blk}"] += 1
    rec["dest"] = dict(c)
    return rec


def run(checkpoint: str, num_games: int, seed_base: int) -> dict:
    import torch
    from megamek_gym.agent import OUTCOME_MAP, load_config_from_checkpoint, load_spatial_agent, \
        select_action_greedy
    from megamek_gym.config import MegaMekConfig
    from megamek_gym.sim.env import MegaMekSimEnv
    torch.set_num_threads(1)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cfg = MegaMekConfig.from_saved(load_config_from_checkpoint(checkpoint, torch.device("cpu")))
    cfg.env_index = 0
    env = MegaMekSimEnv(config=cfg)
    device = torch.device("cpu")
    agent, _, _ = load_spatial_agent(checkpoint, device=device)
    games = []
    for g in range(num_games):
        obs, info = env.reset(seed=seed_base + g)
        done = False
        decisions = []
        while not done:
            decisions.append(decision_facts(env, obs))
            action = select_action_greedy(agent, obs, info["action_mask"], device)
            obs, _, term, trunc, info = env.step(action)
            done = term or trunc
        games.append({"seed": seed_base + g,
                      "outcome": OUTCOME_MAP.get(info.get("game_outcome", 0), "DRAW"),
                      "decisions": decisions})
    env.close()
    return {"checkpoint": checkpoint, "unit": cfg.rl_unit, "board": cfg.board, "games": games}


def _run_cell(args):
    label, path, n, seed_base, out_dir = args
    out = Path(out_dir) / f"{label}.json"
    if out.exists():
        return label
    rec = run(path, n, seed_base)
    rec["label"] = label
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec))
    tmp.rename(out)
    return label


def summarize(rec: dict) -> dict:
    games = rec["games"]
    dec = [d for g in games for d in g["decisions"]]
    n = len(dec)
    choice = [d for d in dec if d["n_choices"] > 1]
    ms = [d for d in choice if not d["moves_first"]]
    s = {"label": rec.get("label", rec["unit"]), "games": len(games), "decisions": n,
         "choice_decisions": len(choice)}

    def frac(pred, pool):
        return round(100.0 * sum(1 for d in pool if pred(d)) / max(len(pool), 1), 1)

    def gfrac(pred):
        return round(100.0 * sum(1 for g in games if any(pred(d) for d in g["decisions"]
                                                         if d["n_choices"] > 1)) / max(len(games), 1), 1)

    for side in ("rl", "opp"):
        s[f"{side}_dry_pct"] = frac(lambda d: d[side]["dry"] > 0, choice)
        s[f"{side}_alldry_pct"] = frac(lambda d: d[side]["all_dry"], choice)
        s[f"{side}_dry_games_pct"] = gfrac(lambda d: d[side]["dry"] > 0)
        s[f"{side}_shutdown_pct"] = frac(lambda d: d[side]["shutdown"], choice)
        s[f"{side}_shutdown_games_pct"] = gfrac(lambda d: d[side]["shutdown"])
        s[f"{side}_pilot_pct"] = frac(lambda d: d[side]["pilot_hits"] > 0, choice)
        s[f"{side}_pilot_games_pct"] = gfrac(lambda d: d[side]["pilot_hits"] > 0)
        s[f"{side}_uncon_pct"] = frac(lambda d: d[side]["unconscious"], choice)
        s[f"{side}_uncon_games_pct"] = gfrac(lambda d: d[side]["unconscious"])
        s[f"{side}_immobile_pct"] = frac(lambda d: d[side]["shutdown"] or d[side]["unconscious"], choice)
        s[f"{side}_dry_share_mean"] = round(sum(d[side]["dry_dmg_share"] for d in choice) / max(len(choice), 1), 3)
    s["rl_single_action_pct"] = round(100.0 * (n - len(choice)) / max(n, 1), 1)
    s["rl_immobile_single_pct"] = frac(lambda d: d["rl"]["shutdown"] or d["rl"]["unconscious"],
                                       [d for d in dec if d["n_choices"] <= 1])
    s["moves_second_pct"] = round(100.0 * len(ms) / max(len(choice), 1), 1)
    s["opp_moved_pct_of_ms"] = frac(lambda d: d["opp_move"]["moved"], ms)
    tm = Counter(d["opp_move"]["tmm"] for d in ms if d["opp_move"]["moved"])
    s["opp_tmm_dist"] = dict(sorted(tm.items()))
    s["opp_jumped_pct_of_ms"] = frac(lambda d: d["opp_move"]["type"] == "jump", ms)
    dsum = Counter()
    for d in choice:
        dsum.update(d["dest"])
    h = max(dsum["hexes"], 1)
    for k in ("tmm_varies_facing", "amm_varies_facing", "tmm_rep_ne_mp", "tmm_rep_ne_dist",
              "amm_rep_ne_plane", "jump_exec", "jump_rep", "risk_ne_plane", "risk_pos"):
        s[f"dest_{k}_pct"] = round(100.0 * dsum[k] / h, 1)
    s["dest_tmm_dist_pct"] = {k[4:]: round(100.0 * v / h, 1) for k, v in sorted(dsum.items())
                              if k.startswith("tmm_") and k[4:].isdigit()}
    s["outcomes"] = dict(Counter(g["outcome"] for g in games))
    return s


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--checkpoint", required=True)
    r.add_argument("--num-games", type=int, default=60)
    r.add_argument("--seed-base", type=int, default=1)
    r.add_argument("--out", required=True)
    m = sub.add_parser("run-many")
    m.add_argument("--manifest", required=True, help="lines 'label checkpoint_path'")
    m.add_argument("--num-games", type=int, default=60)
    m.add_argument("--seed-base", type=int, default=1)
    m.add_argument("--workers", type=int, default=3)
    m.add_argument("--out-dir", required=True)
    p = sub.add_parser("report")
    p.add_argument("records", nargs="+")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        rec = run(a.checkpoint, a.num_games, a.seed_base)
        Path(a.out).write_text(json.dumps(rec))
    elif a.cmd == "run-many":
        os.makedirs(a.out_dir, exist_ok=True)
        cells = [ln.split(None, 1) for ln in Path(a.manifest).read_text().splitlines() if ln.strip()]
        jobs = [(lab, path.strip(), a.num_games, a.seed_base, a.out_dir) for lab, path in cells]
        from multiprocessing import get_context
        with get_context("spawn").Pool(a.workers) as pool:
            for lab in pool.imap_unordered(_run_cell, jobs):
                print("done", lab, flush=True)
    else:
        for f in a.records:
            print(json.dumps(summarize(json.loads(Path(f).read_text()))))


if __name__ == "__main__":
    main()
