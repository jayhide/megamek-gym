"""What melee for the RL unit could add, without training (the fire / melee scoping probe).

The sim's RL unit never attacks physically (``CombatPhaseMixin._resolve_physical``:
only Princess's units declare). This tool replaces that phase, at tool level (a patch of
``Game._resolve_physical``; nothing under ``megamek_gym/sim/`` changes), and plays the same
seeded greedy games of a frozen checkpoint under each arm (RL fire plan x physical phase):

    arm        RL unit's fire plan        physical phase
    base       automatic (Princess's)     Princess attacks, the RL unit never does (the sim)
    rlphys     automatic                  + the RL unit makes Princess's choice
                                          (``melee.select_best_physical``) when it can
    nophys     automatic                  nobody attacks physically (what her melee costs)
    cool       fire_variants ``cool``     as base
    coolphys   fire_variants ``cool``     as rlphys

The phase follows the sim's (Java's ``resolvePhysicalAttacks``): every attack is chosen
on the state the phase starts with and declared (to-hit number, damage, to-hit roll;
``melee.declare_physical_attack``) before any resolves, in the order of the physical
turns -- the side that lost initiative first (the RL unit's attack first when
``rl_moves_first``) -- then resolved in that order; the 20+ damage piloting rolls and
every pending roll after. Under ``base`` the patched phase is the game's own (pinned by
tests/test_melee_variants.py).

Per game: outcome, rounds, damage dealt / taken by fire, physical attacks / kicks / hits
/ damage per side, falls per side, rounds with the RL unit adjacent to an enemy, and the
physical attacks the RL unit could make (in every arm; ``select_best_physical`` draws no
dice). One env seed per game (``--seed-base + i``). Nothing is written under ``runs/``.
docs/experiments/2026-12-01-fire-and-melee-scope.md has the scoping reading.

Usage:
    python tools/analysis/melee_variants.py --checkpoint runs/<run>/checkpoints/latest.pt \
        --arms base,rlphys,nophys --num-games 500 [--seed-base 1000] [--out x.json]
"""
from __future__ import annotations

import argparse
import contextlib
import importlib.util
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from megamek_gym.agent import OUTCOME_MAP  # noqa: E402
from megamek_gym.sim import game_combat as gc  # noqa: E402
from megamek_gym.sim.env import EncodedState  # noqa: E402
from megamek_gym.sim.melee import (  # noqa: E402
    declare_physical_attack, resolve_declared_attack, select_best_physical,
)

_spec = importlib.util.spec_from_file_location(
    "fire_variants", Path(__file__).resolve().parent / "fire_variants.py")
fv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fv)

ARMS = {
    "base": ("princess", "opp"),
    "rlphys": ("princess", "both"),
    "nophys": ("princess", "none"),
    "cool": ("cool", "opp"),
    "coolphys": ("cool", "both"),
}

_STATS = ("adj_rounds", "rl_attacks", "rl_kicks", "rl_hits", "rl_pdmg", "opp_attacks",
          "opp_kicks", "opp_hits", "opp_pdmg", "rl_fell", "opp_fell", "rl_could",
          "rl_could_kick", "rl_could_xd")

_ORIG_FIRING = gc.CombatPhaseMixin._resolve_firing


def _resolve_firing(self):
    rl, opps = _ORIG_FIRING(self)
    self._probe_rl_firing = rl
    return rl, opps


def _dist(board, a, b) -> int:
    return board.hex_distance(a.x, a.y, b.x, b.y)


def _resolve_physical(self, opp_firing_results):
    """``CombatPhaseMixin._resolve_physical`` with the RL unit's attack per the
    game's ``_phys_mode`` (``opp`` = the game's own phase, ``both``, ``none``)."""
    mode = self.__dict__.get("_phys_mode", "opp")
    stats = self.__dict__.get("_phys_stats")
    results = []
    rl = self.rl_unit
    rl.start_damage_phase()
    for opp in self.opp_units:
        opp.start_damage_phase()
    if rl.destroyed or all(o.destroyed for o in self.opp_units):
        return results
    chosen = []  # (attacker, target, attack, is_rl)
    if mode in ("opp", "both"):
        for i, opp in enumerate(self.opp_units):
            if opp.destroyed or opp.prone or opp.shutdown:
                continue
            fr = opp_firing_results[i] if i < len(opp_firing_results) else {}
            sf, fl = self._torso_after_firing(opp, rl)
            a = select_best_physical(opp, rl, self.rng, arms_fired=fr.get("arms_fired", set()),
                                     board=self.board, secondary_facing=sf, arms_flipped=fl)
            if a is not None:
                chosen.append((opp, rl, a, False))
    if stats is not None:
        stats["adj_rounds"] += int(any(not o.destroyed and _dist(self.board, rl, o) == 1
                                       for o in self.opp_units))
    if not (rl.destroyed or rl.prone or rl.shutdown):
        rf = self.__dict__.get("_probe_rl_firing") or {}
        live = [o for o in self.opp_units if not o.destroyed]
        tgt = min(live, key=lambda o: _dist(self.board, rl, o)) if live else None
        if tgt is not None:
            sf, fl = self._torso_after_firing(rl, tgt) if rf else (rl.facing, False)
            # no dice: computed in every arm for the opportunity count
            a = select_best_physical(rl, tgt, self.rng, arms_fired=rf.get("arms_fired", set()),
                                     board=self.board, secondary_facing=sf, arms_flipped=fl)
            if a is not None and stats is not None:
                stats["rl_could"] += 1
                stats["rl_could_kick"] += a["attack_type"] == "kick"
                stats["rl_could_xd"] += a.get("plain_expected_damage", 0.0)
            if a is not None and mode == "both":
                chosen.append((rl, tgt, a, True))
    # physical turns in initiative order: the side that lost initiative first
    # (a stable sort: Princess's units keep their order)
    chosen.sort(key=lambda c: 0 if c[3] == self.rl_moves_first else 1)
    declared = [declare_physical_attack(att, tgt, a, self.rng, board=self.board)
                for att, tgt, a, _ in chosen]
    for (att, tgt, a, is_rl), decl in zip(chosen, declared):
        r = resolve_declared_attack(decl, self.rng, board=self.board)
        results.append(r)
        if stats is not None:
            k = "rl" if is_rl else "opp"
            stats[k + "_attacks"] += 1
            stats[k + "_kicks"] += a["attack_type"] == "kick"
            hit = r.get("hit") if "hit" in r else any(p.get("hit") for p in r.get("punches", []))
            stats[k + "_hits"] += int(bool(hit))
            stats[k + "_pdmg"] += r.get("damage", 0) or 0
    all_units = [rl, *self.opp_units]
    for u in all_units:
        if u.damage_this_phase >= 20 and not u.prone and not u.destroyed:
            u.pending_psrs.append((f"{u.damage_this_phase} physical damage", 1))
    for u in all_units:
        was_prone = u.prone
        falls = self._resolve_pending_psrs(u)
        if stats is not None and falls and u.prone and not was_prone:
            stats["rl_fell" if u is rl else "opp_fell"] += 1
        if falls:
            for r in results:
                if r.get("attacker") == u.entity_id:
                    r["attacker_falls"] = falls
                    break
                if r.get("target") == u.entity_id:
                    r["target_falls"] = falls
                    break
    return results


@contextlib.contextmanager
def melee_variants():
    """Install the physical-phase and fire-plan hooks; restored on exit."""
    with fv._patched(gc.CombatPhaseMixin, "_resolve_physical", _resolve_physical), \
            fv._patched(gc.CombatPhaseMixin, "_resolve_firing", _resolve_firing), \
            fv.variant_fire_control():
        yield


def play(runner, arm: str, seed: int) -> dict:
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r} (expected one of {tuple(ARMS)})")
    fire, phys = ARMS[arm]
    env, w = runner.worker.env, runner.worker
    obs, info = env.reset(seed=seed)
    stats = {k: 0 for k in _STATS}
    stats["rl_could_xd"] = 0.0
    probe = {"seen": set(), "phases": 0, "differs": {}}
    done = False
    while not done:
        g = env._game
        enc = EncodedState(obs=obs, masks=info["action_mask"], lookup=env._hex_move_lookup)
        action = w.greedy_actions([enc])[0]
        g._fire_variant = fire
        g._fire_probe = probe
        g._phys_mode = phys
        g._phys_stats = stats
        obs, _, term, trunc, info = env.step(action)
        done = term or trunc
    game = env._game
    rl_dmg = sum((e.get("rl_firing") or {}).get("total_damage", 0) or 0 for e in game.round_log)
    opp_dmg = sum(sum((f or {}).get("total_damage", 0) or 0 for f in e.get("opp_firings") or [])
                  for e in game.round_log)
    return dict(seed=seed, outcome=OUTCOME_MAP.get(info.get("game_outcome", 0), "DRAW"),
                rounds=len(game.round_log), fire_phases=probe["phases"], differs=probe["differs"],
                rl_dmg=rl_dmg, opp_dmg=opp_dmg, rl_heat10_rounds=0, **stats)


def run(runner, arm: str, num_games: int, seed_base: int) -> list[dict]:
    with melee_variants():
        return [play(runner, arm, seed_base + i) for i in range(num_games)]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--config", default=None, help="config YAML (default: the checkpoint's)")
    ap.add_argument("--arms", default="base,rlphys,nophys")
    ap.add_argument("--num-games", type=int, default=500)
    ap.add_argument("--seed-base", type=int, default=1000)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    import torch
    torch.set_num_threads(1)
    from megamek_gym import resources
    runner = fv.Runner(a.checkpoint, a.config)
    out = {"checkpoint": a.checkpoint, "arms": {}}
    t0 = time.time()
    first = True
    with melee_variants():
        for arm in a.arms.split(","):
            games = []
            for i in range(a.num_games):
                games.append(play(runner, arm, a.seed_base + i))
                if first:
                    resources.tune_gc()
                    first = False
            out["arms"][arm] = games
            print(arm, fv.summarize(games)["win_pct"], f"{time.time() - t0:.0f}s", flush=True)
    base = out["arms"].get("base")
    out["paired"] = {arm: fv.paired(base, g) for arm, g in out["arms"].items()
                     if base and arm != "base"}
    out["summary"] = {arm: fv.summarize(g) for arm, g in out["arms"].items()}
    if a.out:
        Path(a.out).write_text(json.dumps(out))
    print(json.dumps(out["paired"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
