"""Size the effect of the double-heat-sink fix on a trained checkpoint's games.

Until 2026-11-24 the sim sank one heat point per heat sink whatever its type, so the
Preta C-PRT-O Invictus (11 *double* sinks, capacity 22 in Java MegaMek) ran with a
capacity of 11 and Princess's heat budget dropped its Light PPC every round
(docs/experiments/2026-11-24-preta-double-heat-sinks.md). The same day's
other rules fix made autocannon / machine-gun ammo finite (the sim never spent it
before), which matters to any pairing with a Hunchback in it. This tool plays the
same seeded greedy games under each combination of the two rules:

    arm       heat sinks        autocannon / MG ammo
    trained   1 per sink        never spent      (the sim the checkpoints were trained on)
    ammo      1 per sink        finite           (the ammo fix alone)
    heat      per type          never spent      (the heat fix alone)
    fixed     per type          finite           (the sim as it is now)

and reports per arm:

* W / L / D and mean game length;
* weapons fired per firing round and the share of firing rounds with two or more
  weapons, for the RL unit and the opponent (the Preta's only weapons are its two PPCs);
* damage dealt per round by each side.

One env seed per game (``--seed-base + i``, the seeding of ``mirror_draw_diagnosis.py``
and ``tools/viewer/game_viewer.py --seed``). Nothing is written under ``runs/``.

Usage:
    poetry run python tools/analysis/heat_capacity_effect.py --checkpoint runs/<run>/checkpoints/latest.pt \
        --num-games 500 [--arms trained,ammo,heat,fixed] [--seed-base 1000] [--out effect.json]
"""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import megamek_gym.sim.unit as sim_unit  # noqa: E402
from megamek_gym.agent import OUTCOME_MAP, load_config_from_checkpoint, load_spatial_agent, select_action_greedy  # noqa: E402
from megamek_gym.config import MegaMekConfig  # noqa: E402
from megamek_gym.sim.env import MegaMekSimEnv  # noqa: E402

# arm -> (legacy heat sinks, legacy ammo)
ARMS = {"trained": (True, True), "ammo": (True, False), "heat": (False, True), "fixed": (False, False)}


@contextlib.contextmanager
def legacy_single_sinks():
    """Every heat sink sinks 1 (the sim before the fix); restored on exit."""
    saved = dict(sim_unit.UNIT_TEMPLATES)
    try:
        for name, t in saved.items():
            if t.heat_sink_capacity != 1:
                sim_unit.UNIT_TEMPLATES[name] = t._replace(heat_sink_capacity=1)
        yield
    finally:
        sim_unit.UNIT_TEMPLATES.update(saved)


def _legacy_has_ammo_for(self, weapon_idx: int) -> bool:
    """``Unit.has_ammo_for`` before commit e7f94fe: only missile racks need ammo."""
    w = self.template.weapons[weapon_idx]
    if not w.is_cluster:
        return True
    for i, ab in enumerate(self.template.ammo):
        if ab.weapon_name == w.name and self.ammo_remaining[i] > 0:
            return True
    return False


def _legacy_consume_ammo(self, weapon_idx: int) -> None:
    """``Unit.consume_ammo`` before commit e7f94fe: only missile racks spend ammo."""
    w = self.template.weapons[weapon_idx]
    if not w.is_cluster:
        return
    for i, ab in enumerate(self.template.ammo):
        if ab.weapon_name == w.name and self.ammo_remaining[i] > 0:
            self.ammo_remaining[i] -= 1
            return


@contextlib.contextmanager
def legacy_infinite_ammo():
    """Autocannon / machine-gun ammo is never spent (the sim before e7f94fe); restored on exit."""
    cls = sim_unit.Unit
    saved = (cls.has_ammo_for, cls.consume_ammo)
    try:
        cls.has_ammo_for, cls.consume_ammo = _legacy_has_ammo_for, _legacy_consume_ammo
        yield
    finally:
        cls.has_ammo_for, cls.consume_ammo = saved


def _side(firings: list[dict]) -> tuple[int, int, int, int]:
    """(firing rounds, weapons fired, rounds with >= 2 weapons, damage) for one round."""
    shots = sum(len((f or {}).get("hits") or []) for f in firings)
    dmg = sum((f or {}).get("total_damage", 0) or 0 for f in firings)
    return int(shots > 0), shots, int(shots >= 2), dmg


def analyze_game(game, outcome: str) -> dict:
    rl = [0, 0, 0, 0]
    opp = [0, 0, 0, 0]
    for e in game.round_log:
        for acc, firings in ((rl, [e.get("rl_firing")]), (opp, e.get("opp_firings") or [])):
            for i, v in enumerate(_side(firings)):
                acc[i] += v
    return dict(outcome=outcome, rounds=len(game.round_log),
                rl_fire_rounds=rl[0], rl_weapons=rl[1], rl_multi_rounds=rl[2], rl_dmg=rl[3],
                opp_fire_rounds=opp[0], opp_weapons=opp[1], opp_multi_rounds=opp[2], opp_dmg=opp[3])


def load_cfg(checkpoint: str, config_path: str | None = None) -> MegaMekConfig:
    if config_path:
        cfg = MegaMekConfig.load(config_path)
    else:
        raw = load_config_from_checkpoint(checkpoint)
        valid = {f.name for f in dataclasses.fields(MegaMekConfig)}
        cfg = MegaMekConfig(**{k: v for k, v in raw.items() if k in valid})
    cfg.env_index = 0
    return cfg


def play(checkpoint: str, num_games: int, seed_base: int, config_path: str | None = None) -> tuple[MegaMekConfig, list[dict]]:
    """Greedy games under the unit templates currently installed."""
    cfg = load_cfg(checkpoint, config_path)
    env = MegaMekSimEnv(config=cfg)
    device = torch.device("cpu")
    agent, _, _ = load_spatial_agent(checkpoint, board_h=cfg.resolved_board_height,
                                     board_w=cfg.resolved_board_width, device=device)
    games = []
    for i in range(num_games):
        obs, info = env.reset(seed=seed_base + i)
        done = False
        while not done:
            action = select_action_greedy(agent, obs, info["action_mask"], device)
            obs, _, term, trunc, info = env.step(action)
            done = term or trunc
        g = analyze_game(env._game, OUTCOME_MAP.get(info.get("game_outcome", 0), "DRAW"))
        g["seed"] = seed_base + i
        games.append(g)
    env.close()
    return cfg, games


def run_arm(arm: str, checkpoint: str, num_games: int, seed_base: int, config_path: str | None = None):
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r} (expected one of {sorted(ARMS)})")
    legacy_heat, legacy_ammo = ARMS[arm]
    with contextlib.ExitStack() as stack:
        if legacy_heat:
            stack.enter_context(legacy_single_sinks())
        if legacy_ammo:
            stack.enter_context(legacy_infinite_ammo())
        return play(checkpoint, num_games, seed_base, config_path)


def summarize(games: list[dict]) -> dict:
    n = len(games)
    tot = {k: sum(g[k] for g in games) for k in games[0] if k not in ("outcome", "seed")} if games else {}
    out = {"games": n}
    for o in ("WIN", "LOSS", "DRAW"):
        c = sum(g["outcome"] == o for g in games)
        out[o.lower()] = c
        out[o.lower() + "_pct"] = 100.0 * c / n if n else None
    if not games:
        return out
    out["rounds"] = tot["rounds"] / n
    for s in ("rl", "opp"):
        fr = tot[f"{s}_fire_rounds"]
        out[f"{s}_weapons_per_fire_round"] = tot[f"{s}_weapons"] / fr if fr else None
        out[f"{s}_multi_share"] = tot[f"{s}_multi_rounds"] / fr if fr else None
        out[f"{s}_fire_round_share"] = fr / tot["rounds"]
        out[f"{s}_dmg_per_round"] = tot[f"{s}_dmg"] / tot["rounds"]
        out[f"{s}_dmg_per_game"] = tot[f"{s}_dmg"] / n
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--config", default=None, help="config YAML (default: the checkpoint's)")
    ap.add_argument("--num-games", type=int, default=200)
    ap.add_argument("--arms", default="trained,fixed", help="comma list of: " + ", ".join(ARMS))
    ap.add_argument("--seed-base", type=int, default=1000)
    ap.add_argument("--out", default=None, help="write summaries + per-game records as JSON")
    args = ap.parse_args(argv)
    arms = [a for a in args.arms.split(",") if a]
    rec = {"checkpoint": args.checkpoint, "seed_base": args.seed_base, "arms": {}}
    cfg = None
    for arm in arms:
        cfg, games = run_arm(arm, args.checkpoint, args.num_games, args.seed_base, args.config)
        rec["arms"][arm] = {"summary": summarize(games), "games": games}
    print(f"{cfg.rl_unit} vs {cfg.opponent_unit[0]} on {cfg.board}: {args.checkpoint}")
    for arm in arms:
        s = rec["arms"][arm]["summary"]
        print(f"  {arm:7s} n={s['games']}: W {s['win_pct']:.1f} / L {s['loss_pct']:.1f} / D {s['draw_pct']:.1f}"
              f"  rounds {s['rounds']:.1f}"
              f"  RL weapons/firing round {s['rl_weapons_per_fire_round'] or 0:.2f} (2+: {100 * (s['rl_multi_share'] or 0):.0f} %)"
              f" dmg/round {s['rl_dmg_per_round']:.2f}"
              f"  opp weapons/firing round {s['opp_weapons_per_fire_round'] or 0:.2f} dmg/round {s['opp_dmg_per_round']:.2f}")
    rec.update(rl_unit=cfg.rl_unit, opponent_unit=list(cfg.opponent_unit), board=cfg.board)
    if args.out:
        Path(args.out).write_text(json.dumps(rec, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
