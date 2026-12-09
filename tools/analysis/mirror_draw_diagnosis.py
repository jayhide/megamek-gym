"""Diagnose how a trained checkpoint's games end: never met, met and stalled, or decided.

Plays N greedy games in the sim with one env seed per game (``--seed-base + i``, the
same seeding ``tools/viewer/game_viewer.py --seed`` uses, so any game listed here can
be rendered with the viewer) and reads the sim's ``round_log`` for each:

* weapon-fire damage dealt by each side (``rl_dmg`` / ``opp_dmg``: the firing phase only),
  kick / punch damage dealt (``rl_phys_dmg`` / ``opp_phys_dmg``; today only Princess makes
  physical attacks) and the armor + internal each unit actually lost by game end, from every
  cause incl. falls and ammo explosions (``rl_hp_lost`` / ``opp_hp_lost``); the first round
  with any weapon or physical damage, rounds with no firing at all;
* hex distance per round (min / mean / at game end), rounds either unit spent in a
  building hex, prone, or shut down, peak heat;
* line-of-sight rounds (``los_frac``: the RL unit can see the opponent, ``opp_los_frac``: the
  opponent can see it; the firing phase's reading, ``firing.unit_los`` on the units as they
  stand after movement: a prone unit or one in water is seen at its own height), rounds each unit ended in the hex it started the round in, both
  units' end hexes and remaining ammo, and (from ``run``) both start hexes, so draws can be
  grouped by where the opponent deployed;
* the first round after which each unit is crippled by Java's rule (``Unit.is_crippled``:
  TW crippling damage, or no viable weapon left such as an UrbanMech with a dry AC/10) —
  Java's Princess withdraws from then on and the sim's does not, so the summary counts the
  games where that happened before the end, by sim outcome;
* for draws: ``never-met`` (no weapon or physical damage either way), ``one-sided`` (only one side ever hit),
  ``stalled`` (both sides took damage and the game still reached the round cap).

Usage:
    poetry run python tools/analysis/mirror_draw_diagnosis.py --checkpoint runs/<run>/checkpoints/latest.pt \
        --num-games 100 [--seed-base 1000] [--out summary.json] [--rounds]

``--rounds`` keeps a per-round series in every game record (``round_series``: distance, line of
sight each way, shots / hits / damage each way, heat, dry weapons, standing still), the input of
``tools/analysis/cap_draw_split.py``.
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from megamek_gym.agent import OUTCOME_MAP, load_config_from_checkpoint, load_spatial_agent, select_action_greedy  # noqa: E402
from megamek_gym.config import MegaMekConfig  # noqa: E402
from megamek_gym.reward import weapon_unusable  # noqa: E402
from megamek_gym.sim import firing  # noqa: E402
from megamek_gym.sim.env import MegaMekSimEnv  # noqa: E402


def _stand_in(state: dict):
    """A unit snapshot (``to_obs_dict``) as the object ``firing.unit_los`` reads: hex and
    prone; its elevation is the hex's (where every sim unit stands, scope step B1)."""
    from types import SimpleNamespace
    return SimpleNamespace(x=state["x"], y=state["y"], prone=bool(state.get("prone")))


def firing_los(board, los_table, entry: dict) -> tuple[bool, bool]:
    """(the RL unit sees the opponent, the opponent sees the RL unit) in one round-log entry,
    as the firing phase reads it: ``firing.unit_los`` on the units as they stand when the
    weapons fire (the ``post_movement`` snapshot: prone, in water, on a bridge deck; without
    one, the game ended in the movement phase, the end-of-round states)."""
    snap = (entry.get("phase_snapshots") or {}).get("post_movement") or entry["unit_states"]
    a, b = _stand_in(snap[0]), _stand_in(snap[1])
    return (bool(firing.unit_los(a, b, board, los_table)[0]),
            bool(firing.unit_los(b, a, board, los_table)[0]))


def round_series(game) -> list[dict]:
    """One record per round of ``game.round_log`` (``--rounds``): ``d`` distance and ``sees``
    line of sight [RL sees opponent, opponent sees RL] as the units stand to fire
    (``firing_los``), ``shots`` / ``hits`` / ``dmg`` / ``tn`` (lowest to-hit number fired) of
    each side's weapon fire, ``phys`` kick / punch damage dealt, ``heat`` after the heat phase,
    ``dry`` weapons out of ammunition after the round, ``ok`` the indices of each side's weapons
    still usable after the round (not destroyed, not dry), ``rl_static`` (the RL unit ended the
    round in the hex it began it in), ``prone`` at fire time, ``pos`` at fire time."""
    board, table = game.board, game.los_table
    rl_id = game.rl_unit.entity_id
    out, last = [], None
    for e in game.round_log:
        snap = (e.get("phase_snapshots") or {}).get("post_movement") or e.get("unit_states") or []
        end = e.get("unit_states") or snap
        if len(snap) < 2:
            continue
        a, b = snap[0], snap[1]
        placed = a["x"] >= 0 and b["x"] >= 0
        fires = [e.get("rl_firing") or {}, ((e.get("opp_firings") or [None])[0]) or {}]
        rec = {"r": e["round"],
               "d": board.hex_distance(a["x"], a["y"], b["x"], b["y"]) if placed else None,
               "sees": list(firing_los(board, table, e)) if placed else [False, False],
               "shots": [len(f.get("hits") or []) for f in fires],
               "hits": [sum(bool(h.get("hit")) for h in f.get("hits") or []) for f in fires],
               "dmg": [int(f.get("total_damage", 0) or 0) for f in fires],
               "tn": [min((h["tn"] for h in f.get("hits") or [] if h.get("tn") is not None), default=None)
                      for f in fires],
               "phys": [0, 0],
               "heat": [end[0].get("heat"), end[1].get("heat")],
               "dry": [sum(bool(w.get("out_of_ammo")) for w in u.get("weapons") or []) for u in end[:2]],
               # usable: not destroyed, breached or missing (reward.weapon_unusable)
               # and not dry
               "ok": [[i for i, w in enumerate(u.get("weapons") or [])
                       if not weapon_unusable(w, u) and not w.get("out_of_ammo")] for u in end[:2]],
               "prone": [bool(a.get("prone")), bool(b.get("prone"))],
               "pos": [[a["x"], a["y"]], [b["x"], b["y"]]]}
        for p in e.get("physical_results") or []:
            rec["phys"][0 if p.get("attacker") == rl_id else 1] += p.get("damage", 0) or 0
        rec["rl_static"] = last is not None and rec["pos"][0] == last
        last = rec["pos"][0]
        out.append(rec)
    return out


def _hp_lost(unit) -> int:
    """Armor + internal structure the unit has lost, from every cause."""
    pristine = sum(f + r + i for (f, r, i) in unit.template.armor.values())
    return int(pristine - sum(sum(loc) for loc in unit.armor))


def analyze_game(game, outcome: str) -> dict:
    board = game.board
    log = game.round_log
    rl_dmg = opp_dmg = 0          # weapon fire
    rl_phys = opp_phys = 0        # kicks / punches
    rl_id = game.rl_unit.entity_id
    first_dmg = None
    no_fire_rounds = 0
    dists, rl_bldg, opp_bldg, prone, shut, heat = [], 0, 0, 0, 0, 0
    rl_shots = rl_hits = 0
    tns = []
    los_rounds = opp_los_rounds = rl_static = opp_static = 0
    prev = None
    for e in log:
        rf, ofs = e.get("rl_firing") or {}, e.get("opp_firings") or []
        d_rl = rf.get("total_damage", 0) or 0
        d_opp = sum((f or {}).get("total_damage", 0) or 0 for f in ofs)
        rl_dmg += d_rl
        opp_dmg += d_opp
        p_rl = p_opp = 0
        for p in e.get("physical_results") or []:
            if p.get("attacker") == rl_id:
                p_rl += p.get("damage", 0) or 0
            else:
                p_opp += p.get("damage", 0) or 0
        rl_phys += p_rl
        opp_phys += p_opp
        if (d_rl or d_opp or p_rl or p_opp) and first_dmg is None:
            first_dmg = e["round"]
        if not rf.get("hits") and not any((f or {}).get("hits") for f in ofs):
            no_fire_rounds += 1
        for h in rf.get("hits") or []:
            rl_shots += 1
            rl_hits += bool(h.get("hit"))
            if h.get("tn") is not None:
                tns.append(h["tn"])
        us = e.get("unit_states") or []
        if len(us) >= 2:
            a, b = us[0], us[1]
            if a["x"] >= 0 and b["x"] >= 0:
                dists.append(board.hex_distance(a["x"], a["y"], b["x"], b["y"]))
                rl_bldg += board.has_building(a["x"], a["y"])
                opp_bldg += board.has_building(b["x"], b["y"])
                rl_sees, opp_sees = firing_los(board, game.los_table, e)
                los_rounds += rl_sees
                opp_los_rounds += opp_sees
                pos = ((a["x"], a["y"]), (b["x"], b["y"]))
                if prev is not None:
                    rl_static += pos[0] == prev[0]
                    opp_static += pos[1] == prev[1]
                prev = pos
            prone += a["prone"] or b["prone"]
            shut += a.get("shutdown", False) or b.get("shutdown", False)
            heat = max(heat, a["heat"], b["heat"])
    n = max(len(log), 1)
    kind = outcome
    if outcome == "DRAW":
        if rl_dmg + rl_phys == 0 and opp_dmg + opp_phys == 0:
            kind = "DRAW never-met"
        elif rl_dmg + rl_phys == 0 or opp_dmg + opp_phys == 0:
            kind = "DRAW one-sided"
        else:
            kind = "DRAW stalled"
    return dict(
        outcome=outcome, kind=kind, rounds=len(log), rl_dmg=rl_dmg, opp_dmg=opp_dmg,
        rl_phys_dmg=rl_phys, opp_phys_dmg=opp_phys,
        rl_hp_lost=_hp_lost(game.rl_unit), opp_hp_lost=_hp_lost(game.opp_units[0]),
        first_dmg=first_dmg, no_fire_rounds=no_fire_rounds,
        dist_min=min(dists) if dists else None, dist_mean=float(np.mean(dists)) if dists else None,
        dist_end=dists[-1] if dists else None, rl_bldg_frac=rl_bldg / n, opp_bldg_frac=opp_bldg / n,
        prone_rounds=prone, shutdown_rounds=shut, peak_heat=heat,
        rl_shots=rl_shots, rl_hit_rate=(rl_hits / rl_shots) if rl_shots else None,
        rl_tn_mean=float(np.mean(tns)) if tns else None,
        los_frac=los_rounds / n, opp_los_frac=opp_los_rounds / n, rl_static_frac=rl_static / max(n - 1, 1),
        opp_static_frac=opp_static / max(n - 1, 1),
        rl_end=list(prev[0]) if prev else None, opp_end=list(prev[1]) if prev else None,
        rl_ammo_left=int(sum(game.rl_unit.ammo_remaining)),
        opp_ammo_left=int(sum(game.opp_units[0].ammo_remaining)),
    )


def run(checkpoint: str, num_games: int, seed_base: int, config_path: str | None = None,
        rounds: bool = False):
    if config_path:
        cfg = MegaMekConfig.load(config_path)
    else:
        raw = load_config_from_checkpoint(checkpoint)
        cfg = MegaMekConfig.from_saved(raw)
    cfg.env_index = 0
    env = MegaMekSimEnv(config=cfg)
    device = torch.device("cpu")
    agent, _, _ = load_spatial_agent(checkpoint, board_h=cfg.resolved_board_height,
                                     board_w=cfg.resolved_board_width, device=device)
    games = []
    for i in range(num_games):
        seed = seed_base + i
        obs, info = env.reset(seed=seed)
        starts = tuple(list(h) for h in env._game.deploy_hexes[:2])
        done = False
        # First round after which each unit is crippled by Java's Mek.isCrippled()
        # (Unit.is_crippled), and whether it then had no viable weapon left (a dry
        # bin, or the weapons shot off) rather than crippling damage. Java's Princess withdraws from that round on (forced withdrawal); the
        # sim's fights on, so these games are the ones that diverge from Java.
        crippled = {"rl": None, "opp": None}
        dry = {"rl": False, "opp": False}
        while not done:
            action = select_action_greedy(agent, obs, info["action_mask"], device)
            obs, _, term, trunc, info = env.step(action)
            done = term or trunc
            for side, u in (("rl", env._game.rl_unit), ("opp", env._game.opp_units[0])):
                if crippled[side] is None and not u.destroyed and u.is_crippled():
                    crippled[side] = len(env._game.round_log)
                    dry[side] = not u.has_viable_weapons()
        outcome = OUTCOME_MAP.get(info.get("game_outcome", 0), "DRAW")
        g = analyze_game(env._game, outcome)
        if rounds:
            g["round_series"] = round_series(env._game)
        g["seed"] = seed
        g["rl_start"], g["opp_start"] = starts
        for side in ("rl", "opp"):
            g[f"{side}_crippled_round"] = crippled[side]
            g[f"{side}_crippled_no_weapon"] = dry[side]
        games.append(g)
    env.close()
    return cfg, games


def summarize(games: list[dict]) -> dict:
    n = len(games)
    kinds = {}
    for g in games:
        kinds[g["kind"]] = kinds.get(g["kind"], 0) + 1
    def mean(key, subset=None):
        vals = [g[key] for g in (subset or games) if g.get(key) is not None]
        return float(np.mean(vals)) if vals else None
    draws = [g for g in games if g["outcome"] == "DRAW"]
    decided = [g for g in games if g["outcome"] != "DRAW"]
    out = {"games": n, "kinds": kinds,
           "all": {k: mean(k) for k in ("rounds", "rl_dmg", "opp_dmg", "rl_phys_dmg", "opp_phys_dmg", "rl_hp_lost", "opp_hp_lost",
                                        "first_dmg", "no_fire_rounds",
                                        "dist_min", "dist_mean", "dist_end", "rl_bldg_frac", "opp_bldg_frac",
                                        "prone_rounds", "shutdown_rounds", "peak_heat", "rl_shots",
                                        "rl_hit_rate", "rl_tn_mean")}}
    for lab, sub in (("draws", draws), ("decided", decided)):
        out[lab] = {k: mean(k, sub) for k in ("rounds", "rl_dmg", "opp_dmg", "rl_phys_dmg", "opp_phys_dmg", "rl_hp_lost", "opp_hp_lost",
                                        "first_dmg", "no_fire_rounds",
                                             "dist_min", "dist_mean", "dist_end", "rl_bldg_frac",
                                             "opp_bldg_frac", "prone_rounds", "shutdown_rounds",
                                             "peak_heat", "los_frac", "opp_los_frac", "rl_static_frac",
                                             "opp_static_frac", "rl_ammo_left", "opp_ammo_left")} if sub else None
    # Draws grouped by the opponent's start hex: "x,y" -> [draws, games], most draws first
    by_start: dict[str, list[int]] = {}
    for g in games:
        if g.get("opp_start") is not None:
            cell = by_start.setdefault("{},{}".format(*g["opp_start"]), [0, 0])
            cell[0] += g["outcome"] == "DRAW"
            cell[1] += 1
    out["draws_by_opp_start"] = dict(sorted(by_start.items(), key=lambda kv: -kv[1][0]))
    # Games in which the opponent was crippled (Java: Princess withdraws) with at
    # least `lead` rounds still to play, by the sim's outcome: [WIN, LOSS, DRAW].
    # `no_weapon` counts those crippled for want of a viable weapon (dry bin, weapons lost).
    def withdrawal(lead: int) -> dict:
        sub = [g for g in games if g.get("opp_crippled_round") is not None
               and g["rounds"] - g["opp_crippled_round"] >= lead]
        return {"games": len(sub),
                "no_weapon": sum(bool(g.get("opp_crippled_no_weapon")) for g in sub),
                "sim_outcomes": [sum(g["outcome"] == o for g in sub) for o in ("WIN", "LOSS", "DRAW")],
                "no_weapon_sim_outcomes": [sum(g["outcome"] == o for g in sub if g.get("opp_crippled_no_weapon"))
                                     for o in ("WIN", "LOSS", "DRAW")]}
    out["opp_crippled_before_end"] = {str(lead): withdrawal(lead) for lead in (1, 3)}
    out["rl_crippled_games"] = sum(g.get("rl_crippled_round") is not None for g in games)
    out["draw_seeds"] = [g["seed"] for g in draws][:10]
    out["loss_seeds"] = [g["seed"] for g in games if g["outcome"] == "LOSS"][:5]
    out["win_seeds"] = [g["seed"] for g in games if g["outcome"] == "WIN"][:5]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--config", default=None, help="config YAML (default: the checkpoint's)")
    ap.add_argument("--num-games", type=int, default=100)
    ap.add_argument("--seed-base", type=int, default=1000)
    ap.add_argument("--out", default=None, help="write the summary + per-game records as JSON")
    ap.add_argument("--rounds", action="store_true",
                    help="keep a per-round series in each game record (round_series; for --out)")
    args = ap.parse_args(argv)
    cfg, games = run(args.checkpoint, args.num_games, args.seed_base, args.config, rounds=args.rounds)
    s = summarize(games)
    print(f"{cfg.rl_unit} vs {cfg.opponent_unit[0]} on {cfg.board}: {s['games']} games")
    print("  outcomes:", ", ".join(f"{k} {v}" for k, v in sorted(s["kinds"].items())))
    def fmt(d):
        return "  ".join(f"{k}={v:.2f}" if isinstance(v, float) else f"{k}={v}" for k, v in d.items())
    print("  all:    ", fmt(s["all"]))
    if s["draws"]:
        print("  draws:  ", fmt(s["draws"]))
    if s["decided"]:
        print("  decided:", fmt(s["decided"]))
    for lead, w in s["opp_crippled_before_end"].items():
        print(f"  opponent crippled >= {lead} round(s) before the end (Java: Princess withdraws): "
              f"{w['games']} games, sim W/L/D {'/'.join(map(str, w['sim_outcomes']))}; "
              f"for want of a viable weapon {w['no_weapon']}, sim W/L/D {'/'.join(map(str, w['no_weapon_sim_outcomes']))}")
    if s["draws_by_opp_start"]:
        print("  draws by opp start:", "  ".join(f"({k}) {d}/{n}" for k, (d, n) in s["draws_by_opp_start"].items()))
    print("  draw seeds:", s["draw_seeds"], " loss seeds:", s["loss_seeds"], " win seeds:", s["win_seeds"])
    if args.out:
        Path(args.out).write_text(json.dumps({"checkpoint": args.checkpoint, "max_game_rounds": cfg.max_game_rounds,
                                              "summary": s, "games": games}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
