"""What a firing policy other than the automatic fire control could add, without training.

The sim fires the RL unit with Princess's fire control (``firing.best_firing_plan``, a
port of Java's ``FireControl.getBestFiringPlan``, the same for both sides since
``054ebdd``). This tool replaces the RL unit's plan, and only the RL unit's, with a
scripted variant (a tool-level patch of ``Game._fire_plan``; nothing under
``megamek_gym/sim/`` changes) and plays the same seeded greedy games of a frozen
checkpoint under each:

    variant    the RL unit's plan
    princess   the automatic plan (baseline; the patch is a no-op)
    alpha      Princess's plan with no overheat penalty: every shot worth anything fires
    cool       Princess's plan with heat tolerance = capacity - heat (no +5 buffer; the
               penalty stays 5 per point, so a plan worth it still runs hot)
    neutral    hard heat-neutral: no plan above capacity - heat (penalty 10**6 per point)
    hot        Princess's plan with heat tolerance = capacity - heat + 10
    hold_ammo  Princess's plan, but an ammunition weapon fires only at TN <= 7 (p > 0.5)
    none       the RL unit never fires (instrument check: how much firing matters at all)
    search     per RL decision, the variant (of princess / alpha / cool / neutral /
               hold_ammo) whose
               rollouts from a clone of the game score best (wins - losses, common
               rollout seeds); the rest of each rollout fires with the automatic plan.
               An upper bound: it plans with the sim as a perfect model of the opponent
               (Princess is deterministic); no dice of the live game are used.
               ``--search-base`` names the rule kept on ties and fired by every rollout
               after its first round (default princess); ``--rescore-rollouts N``
               re-scores each switch against the base on N fresh common seeds, which
               never changes the pick: the per-game sum of those advantages is an
               unbiased (performance-difference) estimate of search - base, with far
               less noise than the live outcomes (docs/experiments/2026-12-15-powered-firing-search.md).

Twist and arm flip stay Princess's choice in every variant (her plan already maximises
its utility over them).

Per game: outcome, rounds, the RL unit's firing phases, how many of them had a plan that
differs from the automatic one under each fixed variant (weapon set, twist or flip, all
computed on the same state), damage dealt / taken, RL heat at round end. One env seed per
game (``--seed-base + i``, as ``heat_capacity_effect.py``). Nothing is written under
``runs/``.

Usage:
    python tools/analysis/fire_variants.py --checkpoint runs/<run>/checkpoints/latest.pt \
        --num-games 500 [--variants princess,alpha,cool] [--seed-base 1000] [--out x.json] \
        [--rollouts 12] [--max-rollout-rounds 40] [--search-base cool] [--rescore-rollouts 48] \
        [--games a:b]
"""
from __future__ import annotations

import argparse
import contextlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import megamek_gym.sim.firing as firing  # noqa: E402
from megamek_gym.agent import OUTCOME_MAP, load_config_from_checkpoint  # noqa: E402
from megamek_gym.config import MegaMekConfig  # noqa: E402
from megamek_gym.oracle import OracleConfig, OracleWorker, derive_seed  # noqa: E402
from megamek_gym.sim.env import EncodedState  # noqa: E402
from megamek_gym.sim.game_combat import CombatPhaseMixin  # noqa: E402

FIXED_VARIANTS = ("princess", "alpha", "cool", "neutral", "hot", "hold_ammo", "none")
SEARCH_SET = ("princess", "alpha", "cool", "neutral", "hold_ammo")
VARIANTS = FIXED_VARIANTS + ("search",)
_HOLD_AMMO_THRESHOLD = 0.5   # fire an ammo weapon only when p(hit) > 0.5, i.e. TN <= 7


@contextlib.contextmanager
def _patched(module, name, value):
    saved = getattr(module, name)
    setattr(module, name, value)
    try:
        yield
    finally:
        setattr(module, name, saved)


def variant_plan(variant: str, attacker, target, board, los_table) -> firing.FirePlan:
    """The RL unit's plan under ``variant`` (every variant but ``none`` is Princess's
    fire control with one input changed)."""
    if variant == "princess":
        return firing.best_firing_plan(attacker, target, board, los_table)
    if variant == "none":
        return firing.FirePlan()
    if variant in ("alpha", "cool", "hot"):
        extra = {"alpha": 10 ** 6, "cool": 0, "hot": 10}[variant]
        with _patched(firing, "heat_tolerance", lambda a: a.heat_capacity - a.heat + extra):
            return firing.best_firing_plan(attacker, target, board, los_table)
    if variant == "neutral":
        with _patched(firing, "heat_tolerance", lambda a: a.heat_capacity - a.heat), \
                _patched(firing, "_OVERHEAT_DISUTILITY", 1e6):
            return firing.best_firing_plan(attacker, target, board, los_table)
    if variant == "hold_ammo":
        orig = firing.ammo_conservation_threshold

        def threshold(shots_left):
            base = orig(shots_left)
            return base if shots_left is None else max(base, _HOLD_AMMO_THRESHOLD)
        with _patched(firing, "ammo_conservation_threshold", threshold):
            return firing.best_firing_plan(attacker, target, board, los_table)
    raise ValueError(f"unknown variant {variant!r}")


def _plan_key(p: firing.FirePlan) -> tuple:
    return (frozenset(p.weapons), p.twist if p.weapons else 0, p.flip_arms if p.weapons else False)


_ORIG_FIRE_PLAN = CombatPhaseMixin._fire_plan


def _fire_plan_patched(self, attacker, target):
    variant = self.__dict__.get("_fire_variant", "princess")
    if attacker is not self.rl_unit or variant == "princess":
        plan = _ORIG_FIRE_PLAN(self, attacker, target)
    else:
        plans = self.__dict__.setdefault("_fire_plans", {})
        key = (attacker.entity_id, target.entity_id)
        plan = plans.get(key)
        if plan is None:
            plan = plans[key] = variant_plan(variant, attacker, target, self.board, self.los_table)
    if attacker is self.rl_unit and self.__dict__.get("_fire_probe") is not None:
        probe = self._fire_probe
        if (self.round, key_of(attacker, target)) not in probe["seen"]:
            probe["seen"].add((self.round, key_of(attacker, target)))
            # Not _ORIG_FIRE_PLAN: the phase cache already holds the variant's plan.
            base = _plan_key(firing.best_firing_plan(attacker, target, self.board, self.los_table))
            probe["phases"] += 1 if plan.weapons or base[0] else 0
            for v in FIXED_VARIANTS:
                if v in ("princess", "none"):
                    continue
                if _plan_key(variant_plan(v, attacker, target, self.board, self.los_table)) != base:
                    probe["differs"][v] = probe["differs"].get(v, 0) + 1
    return plan


def key_of(a, t):
    return (a.entity_id, t.entity_id)


@contextlib.contextmanager
def variant_fire_control():
    """Install the per-game variant hook on ``Game._fire_plan``; restored on exit.

    A game fires its RL unit with ``game._fire_variant`` (default ``princess``)."""
    with _patched(CombatPhaseMixin, "_fire_plan", _fire_plan_patched):
        yield


class Runner:
    def __init__(self, checkpoint: str, config_path: str | None = None,
                 rollouts: int = 12, max_rollout_rounds: int = 40, search_seed: int = 1,
                 search_base: str = "princess", rescore_rollouts: int = 0):
        if search_base not in SEARCH_SET:
            raise ValueError(f"search base {search_base!r} is not in {SEARCH_SET}")
        if config_path:
            cfg = MegaMekConfig.load(config_path)
        else:
            cfg = MegaMekConfig.from_saved(load_config_from_checkpoint(checkpoint))
        cfg.env_index = 0
        self.cfg = cfg
        self.worker = OracleWorker.create(
            cfg, checkpoint, OracleConfig(max_rollout_rounds=max_rollout_rounds))
        self.rollouts = rollouts
        self.search_seed = search_seed
        self.search_base = search_base
        self.rescore_rollouts = rescore_rollouts

    # -- search -------------------------------------------------------------

    def _rollouts(self, game, move_idx, fire_target, variants, seeds) -> dict:
        """Per variant, the outcome of each rollout (+1 win, -1 loss, 0 draw / capped):
        the first round fires the variant, every later round the search base; common
        rollout seeds across variants."""
        env, w = self.worker.env, self.worker
        out = {v: [0] * len(seeds) for v in variants}
        active = []
        for v in variants:
            for i, s in enumerate(seeds):
                c = game.clone(s)
                c._fire_variant = v
                c._fire_probe = None
                obs = c.step(move_idx, fire_target=fire_target)
                c._fire_variant = self.search_base
                active.append((v, i, c, obs, 1))
        while active:
            still = []
            for v, i, c, obs, r in active:
                if c.terminated or c.truncated:
                    out[v][i] = {"WIN": 1, "LOSS": -1}.get(c.game_outcome, 0)
                elif r < w.cfg.max_rollout_rounds:
                    still.append((v, i, c, obs, r))
            if not still:
                break
            encs = [env.encode_game(c, obs) for _, _, c, obs, _ in still]
            acts = w.greedy_actions(encs)
            active = []
            for (v, i, c, _, r), enc, a in zip(still, encs, acts):
                mi, ft = env.move_index_for(enc.lookup, a)
                active.append((v, i, c, c.step(mi, fire_target=ft), r + 1))
        return out

    def _plan_groups(self, game, move_idx, fire_target, variants, seed) -> dict:
        """Variants grouped by the plan they fire this round (one probe clone each)."""
        groups: dict = {}
        for v in variants:
            c = game.clone(seed)
            c._fire_variant = v
            c._fire_probe = None
            c.step(move_idx, fire_target=fire_target)
            rl_plan = next((p for (a, _), p in c.__dict__.get("_fire_plans", {}).items()
                            if a == game.rl_unit.entity_id), firing.FirePlan())
            groups.setdefault(_plan_key(rl_plan), []).append(v)
        return groups

    def _rollout_values(self, game, move_idx, fire_target, variants, seeds) -> tuple[dict, int]:
        """value (wins - losses) / n per distinct first-round plan; variants with the
        same plan share one score."""
        groups = self._plan_groups(game, move_idx, fire_target, variants, seeds[0])
        if len(groups) == 1:
            return {v: 0.0 for v in variants}, 1
        reps = [vs[0] for vs in groups.values()]
        res = self._rollouts(game, move_idx, fire_target, reps, seeds)
        out = {}
        for vs in groups.values():
            for v in vs:
                out[v] = sum(res[vs[0]]) / len(seeds)
        return out, len(groups)

    def search_decision(self, game, move_idx, fire_target, seed: int, decision: int) -> dict:
        """One search decision: the pick (stage 1: ``rollouts`` per distinct plan, the
        base unless another plan scores strictly better on W - L) and, when the pick is
        not the base and ``rescore_rollouts`` > 0, its advantage over the base on fresh
        common seeds (stage 2). Stage 2 never changes the pick: it is an unbiased
        estimate of A_base(state, pick), free of the selection's winner's curse."""
        base = self.search_base
        seeds = [derive_seed(self.search_seed, seed, decision, r) for r in range(self.rollouts)]
        vals, n_groups = self._rollout_values(game, move_idx, fire_target, SEARCH_SET, seeds)
        best = max(SEARCH_SET, key=lambda v: (vals[v], v == base))
        if vals[best] <= vals[base]:
            best = base
        rec = {"groups": n_groups, "pick": best, "margin": vals[best] - vals[base]}
        if best != base and self.rescore_rollouts > 0:
            seeds2 = [derive_seed(self.search_seed, seed, decision, r, "rescore")
                      for r in range(self.rescore_rollouts)]
            res = self._rollouts(game, move_idx, fire_target, [best, base], seeds2)
            n = len(seeds2)
            rec["adv_wl"] = (sum(res[best]) - sum(res[base])) / n
            rec["adv_win"] = (sum(o == 1 for o in res[best]) - sum(o == 1 for o in res[base])) / n
            rec["rescore"] = {v: [sum(o == 1 for o in res[v]), sum(o == -1 for o in res[v])]
                              for v in (best, base)}
        return rec

    # -- live game ----------------------------------------------------------

    def play(self, variant: str, seed: int) -> dict:
        if variant not in VARIANTS:
            raise ValueError(f"unknown variant {variant!r} (expected one of {VARIANTS})")
        env, w = self.worker.env, self.worker
        obs, info = env.reset(seed=seed)
        game = env._game
        probe = {"seen": set(), "phases": 0, "differs": {}}
        searched = choices = non_base = 0
        adv_wl = adv_win = 0.0
        dec_log: list = []
        picks: dict = {}
        done = False
        decision = 0
        while not done:
            g = env._game
            enc = EncodedState(obs=obs, masks=info["action_mask"], lookup=env._hex_move_lookup)
            action = w.greedy_actions([enc])[0]
            if variant == "search":
                mi, ft = env.move_index_for(enc.lookup, action)
                state = g.rng.getstate()
                d = self.search_decision(g, mi, ft, seed, decision)
                if g.rng.getstate() != state:
                    raise RuntimeError("search touched the live game's RNG")
                best = d["pick"]
                if d["groups"] > 1:
                    searched += 1
                    d["round"] = g.round
                    dec_log.append(d)
                choices += best != "princess"
                non_base += best != self.search_base
                adv_wl += d.get("adv_wl", 0.0)
                adv_win += d.get("adv_win", 0.0)
                picks[best] = picks.get(best, 0) + 1
                g._fire_variant = best
            else:
                g._fire_variant = variant
            g._fire_probe = probe
            obs, _, term, trunc, info = env.step(action)
            done = term or trunc
            decision += 1
        game = env._game
        rl_dmg = opp_dmg = 0
        heat10 = 0
        for e in game.round_log:
            rl_dmg += (e.get("rl_firing") or {}).get("total_damage", 0) or 0
            opp_dmg += sum((f or {}).get("total_damage", 0) or 0 for f in e.get("opp_firings") or [])
            us = e.get("unit_states") or []
            if us and us[0].get("heat", 0) >= 10:
                heat10 += 1
        rec = dict(seed=seed, outcome=OUTCOME_MAP.get(info.get("game_outcome", 0), "DRAW"),
                   rounds=len(game.round_log), fire_phases=probe["phases"],
                   differs=probe["differs"], rl_dmg=rl_dmg, opp_dmg=opp_dmg, rl_heat10_rounds=heat10)
        if variant == "search":
            rec.update(searched=searched, non_princess=choices, picks=picks,
                       search_base=self.search_base, non_base=non_base,
                       adv_wl=adv_wl, adv_win=adv_win, decisions=dec_log)
        return rec

    def run(self, variant: str, num_games: int, seed_base: int) -> list[dict]:
        with variant_fire_control():
            return [self.play(variant, seed_base + i) for i in range(num_games)]


def summarize(games: list[dict]) -> dict:
    n = len(games)
    out = {"games": n}
    for o in ("WIN", "LOSS", "DRAW"):
        out[o.lower() + "_pct"] = 100.0 * sum(g["outcome"] == o for g in games) / n if n else None
    if not n:
        return out
    rounds = sum(g["rounds"] for g in games)
    phases = sum(g["fire_phases"] for g in games)
    out.update(rounds=rounds / n, fire_phases=phases,
               rl_dmg_per_round=sum(g["rl_dmg"] for g in games) / rounds,
               opp_dmg_per_round=sum(g["opp_dmg"] for g in games) / rounds,
               rl_heat10_share=sum(g["rl_heat10_rounds"] for g in games) / rounds)
    diff = {}
    for g in games:
        for v, c in g["differs"].items():
            diff[v] = diff.get(v, 0) + c
    out["plan_differs_share"] = {v: c / phases for v, c in sorted(diff.items())} if phases else {}
    if "searched" in games[0]:
        out["searched_decisions"] = sum(g["searched"] for g in games)
        out["non_princess_choices"] = sum(g["non_princess"] for g in games)
        picks: dict = {}
        for g in games:
            for v, c in g["picks"].items():
                picks[v] = picks.get(v, 0) + c
        out["picks"] = picks
        if "adv_win" in games[0]:
            # Performance-difference estimate of search - base: per game, the sum of the
            # re-scored advantages of the switches (0 where the base was kept).
            for k in ("adv_win", "adv_wl"):
                a = np.array([g[k] for g in games], dtype=float)
                out[k] = 100 * float(a.mean())
                out["se_" + k] = 100 * float(a.std(ddof=1) / np.sqrt(n)) if n > 1 else None
            out["non_base_choices"] = sum(g["non_base"] for g in games)
    return out


def paired(base: list[dict], other: list[dict]) -> dict:
    """Paired difference in win share (points) and in W - L, with standard errors."""
    assert [g["seed"] for g in base] == [g["seed"] for g in other]
    def w(g):
        return 1.0 if g["outcome"] == "WIN" else 0.0
    def wl(g):
        return {"WIN": 1.0, "LOSS": -1.0}.get(g["outcome"], 0.0)
    out = {}
    for name, f in (("win", w), ("wl", wl)):
        d = np.array([f(o) - f(b) for b, o in zip(base, other)])
        out[f"d_{name}"] = 100 * float(d.mean())
        out[f"se_{name}"] = 100 * float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else None
    out["changed_games"] = sum(b["outcome"] != o["outcome"] for b, o in zip(base, other))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--config", default=None, help="config YAML (default: the checkpoint's)")
    ap.add_argument("--num-games", type=int, default=200)
    ap.add_argument("--variants", default="princess,alpha,cool,neutral,hot,hold_ammo",
                    help="comma list of: " + ", ".join(VARIANTS))
    ap.add_argument("--seed-base", type=int, default=1000)
    ap.add_argument("--rollouts", type=int, default=12, help="search: rollouts per distinct plan")
    ap.add_argument("--max-rollout-rounds", type=int, default=40)
    ap.add_argument("--search-base", default="princess", choices=SEARCH_SET,
                    help="search: the rule kept unless another plan scores strictly better, and "
                         "the rule every rollout fires after its first round")
    ap.add_argument("--rescore-rollouts", type=int, default=0,
                    help="search: fresh common-seed rollouts re-scoring pick vs base (0 = off)")
    ap.add_argument("--games", default=None,
                    help="game index range a:b of the seed block (default 0:num-games), for "
                         "splitting one arm over processes")
    ap.add_argument("--out", default=None, help="write summaries + per-game records as JSON")
    args = ap.parse_args(argv)
    variants = [v for v in args.variants.split(",") if v]
    runner = Runner(args.checkpoint, args.config, args.rollouts, args.max_rollout_rounds,
                    search_base=args.search_base, rescore_rollouts=args.rescore_rollouts)
    if args.games:
        lo, hi = (int(x) for x in args.games.split(":"))
        args.seed_base, args.num_games = args.seed_base + lo, hi - lo
    cfg = runner.cfg
    rec = {"checkpoint": args.checkpoint, "seed_base": args.seed_base, "rl_unit": cfg.rl_unit,
           "opponent_unit": list(cfg.opponent_unit), "board": cfg.board,
           "rollouts": args.rollouts, "rescore_rollouts": args.rescore_rollouts,
           "search_base": args.search_base, "variants": {}}
    print(f"{cfg.rl_unit} vs {cfg.opponent_unit[0]} on {cfg.board}: {args.checkpoint}", flush=True)
    for v in variants:
        t0 = time.time()
        games = runner.run(v, args.num_games, args.seed_base)
        rec["variants"][v] = {"summary": summarize(games), "games": games, "seconds": time.time() - t0}
        s = rec["variants"][v]["summary"]
        line = (f"  {v:9s} n={s['games']}: W {s['win_pct']:.1f} / L {s['loss_pct']:.1f} / D {s['draw_pct']:.1f}"
                f"  rounds {s['rounds']:.1f}  dmg/round {s['rl_dmg_per_round']:.2f} vs {s['opp_dmg_per_round']:.2f}"
                f"  heat>=10 {100 * s['rl_heat10_share']:.1f} %  ({time.time() - t0:.0f} s)")
        if "princess" in rec["variants"] and v != "princess":
            p = paired(rec["variants"]["princess"]["games"], games)
            rec["variants"][v]["paired"] = p
            line += f"  dW {p['d_win']:+.1f} ± {p['se_win']:.1f}"
        print(line, flush=True)
        if args.out:
            Path(args.out).write_text(json.dumps(rec, indent=1, default=list))
    if "princess" in rec["variants"]:
        print("  plan differs from automatic (share of RL firing phases):",
              rec["variants"]["princess"]["summary"]["plan_differs_share"], flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
