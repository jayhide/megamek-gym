"""What melee for the RL unit could add, without training (the fire / melee scoping probe).

The sim's RL unit never attacks physically unless asked (``Game.rl_physical`` /
``rl_physical_policy``, game_combat). This tool plays the same seeded greedy games of a
frozen checkpoint under each arm (RL fire plan x physical phase) through that API -- a
physical-phase hook on the live game (``rl_physical_policy``), and ``princess_physical`` off
for ``nophys``; the fire plan of the ``cool`` arms is still a tool-level patch of
``Game._fire_plan`` (fire_variants):

    arm        RL unit's fire plan        physical phase
    base       automatic (Princess's)     Princess attacks, the RL unit never does (the sim)
    rlphys     automatic                  + the RL unit makes Princess's choice
                                          (the phase's ``rule_choice``: ``rl_physical: princess``)
    nophys     automatic                  nobody attacks physically (what her melee costs)
    cool       fire_variants ``cool``     as base
    coolphys   fire_variants ``cool``     as rlphys
    search     automatic                  as rlphys, but at every RL physical phase with
                                          an option the RL unit takes the option (none,
                                          left / right punch, both, left / right kick)
                                          whose rollouts score best (``PhysicalSearch``)

``search`` (the learned-melee ceiling): per RL physical phase with at least one option
(``rl_options``), every option and "none" is played out from clones of the game made
inside the phase (``Game.clone``, ``Game.resolve_physical_phase`` with the option, then
``finish_round`` = the rest of ``Game.step``), N
rollouts each on common seeds (``--rollouts``, ``--search-seed``), the frozen mover moving
and both sides on the automatic physical rule (``rlphys``) for the rest of the rollout,
capped at ``--max-rollout-rounds`` (scored 0); value = mean wins - losses. The RL unit
takes the best option, Princess's own choice for it (the ``rlphys`` attack, or none)
unless another scores strictly higher. A per-state choice with the sim as a perfect model
of the opponent; no dice of the live game are used (checked).

The phase is the sim's (``CombatPhaseMixin._resolve_physical``, Java's
``resolvePhysicalAttacks``): every attack is chosen on the state the phase starts with and
declared (to-hit number, damage, to-hit roll; ``melee.declare_physical_attack``) before
any resolves, in the order of the physical turns -- the side that lost initiative first
(the RL unit's attack first when ``rl_moves_first``) -- then resolved in that order; the
20+ damage piloting rolls and every pending roll after. Until 2026-12-03 the tool patched
that phase; the games of every arm are the patched tool's (tests/test_melee_variants.py,
tests/test_rl_physical.py).

Per game: outcome, rounds, damage dealt / taken by fire, physical attacks / kicks / hits
/ damage per side, falls per side, rounds with the RL unit adjacent to an enemy (these
from the round log, ``physical_stats``), and the physical attacks the RL unit could make
on Princess's rule (in every arm, from the hook; the phase draws no dice). One env seed per game (``--seed-base + i``). Nothing is written under ``runs/``.
docs/experiments/2026-12-01-fire-and-melee-scope.md has the scoping reading.

Usage:
    python tools/analysis/melee_variants.py --checkpoint runs/<run>/checkpoints/latest.pt \
        --arms base,rlphys,nophys --num-games 500 [--seed-base 1000] [--out x.json] \
        [--rollouts 48] [--max-rollout-rounds 40] [--search-seed 1]
docs/experiments/2026-12-02-learned-melee-ceiling.md has the search reading.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from megamek_gym.agent import OUTCOME_MAP  # noqa: E402
from megamek_gym.sim.env import EncodedState  # noqa: E402
from megamek_gym.oracle import derive_seed  # noqa: E402
from megamek_gym.sim.firing import to_hit_probability  # noqa: E402
from megamek_gym.sim.melee import physical_options  # noqa: E402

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
    "search": ("princess", "search"),
}

_STATS = ("adj_rounds", "rl_attacks", "rl_kicks", "rl_hits", "rl_pdmg", "opp_attacks",
          "opp_kicks", "opp_hits", "opp_pdmg", "rl_fell", "opp_fell", "rl_could",
          "rl_could_kick", "rl_could_xd")

def rl_options(rl, tgt, board, arms_fired, secondary_facing, arms_flipped) -> list[dict]:
    """The RL unit's physical options this phase (``melee.physical_options``: left /
    right punch, both punches, left / right kick, those its rules allow), less any
    with a part that cannot hit (to-hit above 12: a sure miss, dominated by not
    attacking). Not attacking is the search's extra option (None). The search reads
    the same set from the game's phase (``search_options``)."""
    out = []
    for o in physical_options(rl, tgt, board, arms_fired, secondary_facing, arms_flipped):
        tns = o["tn"] if isinstance(o["tn"], tuple) else (o["tn"],)
        if all(to_hit_probability(t) > 0 for t in tns):
            out.append(o)
    return out


def search_options(phase) -> list[dict]:
    """``rl_options`` of an ``RLPhysicalPhase``: its options whose every part can hit."""
    return [o for o in phase.options if o["can_hit"]]


def option_key(o: dict | None) -> tuple:
    """(attack type, limb), with ``"building"`` appended for an attack on the
    building of an opponent inside it (``melee.rl_building_options``)."""
    if o is None:
        return ("none", -1)
    key = (o["attack_type"], o["arm_or_leg_idx"])
    return key + ("building",) if o.get("building") else key


def option_signature(o: dict | None) -> tuple:
    """What decides an option's outcome: kind, to-hit number(s) and P(hit) x damage."""
    if o is None:
        return ("none",)
    if o.get("building"):
        # an automatic hit on the building: its damage decides
        return (o["attack_type"], "building", tuple(p["damage"] for p in o["parts"]))
    return (o["attack_type"], o["tn"], round(o["plain_expected_damage"], 9))


def option_label(o: dict | None) -> str:
    t, i = option_key(o)[:2]
    side = {1: "L", 0: "R"}.get(i, "")
    label = {"none": "none", "double_punch": "both_punch"}.get(t, f"{side}{t}")
    return label + "_building" if o is not None and o.get("building") else label


def finish_round(game) -> dict:
    """The rest of ``Game.step`` after its physical phase (heat, end check, end
    phase, next round up to the RL unit's turn), for a game cloned inside that
    phase. The round-log entry is not written (nothing in the game reads it).
    Pinned to ``Game.step``'s own tail by tests/test_melee_variants.py."""
    game._resolve_heat()
    if game._check_game_end():
        return game._build_terminal_observation()
    game._princess_end_phase()
    game.rl_unit.clear_turn_state()
    for opp in game.opp_units:
        opp.clear_turn_state()
    game.round += 1
    if game.round > game.max_rounds:
        game.truncated = True
        game.game_outcome = "DRAW"
        return game._build_terminal_observation()
    game._roll_initiative()
    return game._open_round()


class PhysicalSearch:
    """Per RL physical phase with an option: rollouts of each option (and of not
    attacking) from clones of the game inside the phase, common seeds across
    options; the rest of each rollout plays the frozen mover with the automatic
    rule (``rlphys``) on both sides' physical phases. Picks the best mean
    wins - losses; Princess's own choice for the RL unit (the ``rlphys`` attack, or
    none) unless another option scores strictly higher. Never draws from the live
    game's dice (checked)."""

    def __init__(self, runner, rollouts: int = 48, max_rollout_rounds: int = 40,
                 search_seed: int = 1):
        self.runner = runner
        self.rollouts = rollouts
        self.max_rounds = max_rollout_rounds
        self.search_seed = search_seed
        self.game_seed = 0
        self.decision = 0
        self.log: list[dict] = []

    def start_game(self, seed: int) -> None:
        self.game_seed, self.decision, self.log = seed, 0, []

    def values(self, game, phase, cands: list) -> list[float]:
        env, w = self.runner.worker.env, self.runner.worker
        seeds = [derive_seed(self.search_seed, self.game_seed, self.decision, r)
                 for r in range(self.rollouts)]
        score = [0] * len(cands)
        active = []
        for ci, cand in enumerate(cands):
            for s in seeds:
                c = game.clone(s)        # no hook: the clone plays on its mode
                c._fire_probe = None
                c._fire_variant = "princess"
                c.rl_physical = "princess"
                c.princess_physical = True
                c.resolve_physical_phase(phase, cand)
                active.append((ci, c, finish_round(c), 1))
        while active:
            still = []
            for ci, c, obs, r in active:
                if c.terminated or c.truncated:
                    score[ci] += {"WIN": 1, "LOSS": -1}.get(c.game_outcome, 0)
                elif r < self.max_rounds:
                    still.append((ci, c, obs, r))
            if not still:
                break
            encs = [env.encode_game(c, obs) for _, c, obs, _ in still]
            acts = w.greedy_actions(encs)
            active = []
            for (ci, c, _, r), enc, a in zip(still, encs, acts):
                mi, ft = env.move_index_for(enc.lookup, a)
                active.append((ci, c, c.step(mi, fire_target=ft), r + 1))
        return [v / len(seeds) for v in score]

    def __call__(self, game, phase, opts: list[dict], default: dict | None):
        state = game.rng.getstate()
        cands = [None, *opts]
        keys = [option_key(o) for o in cands]
        d = keys.index(option_key(default)) if option_key(default) in keys else 0
        # the two kicks (or punches) of a unit with both limbs alike are one attack:
        # the limb enters only through its to-hit number and damage
        # (melee._resolve_part), so one rollout set serves both
        sig = [option_signature(o) for o in cands]
        reps = sorted({sig.index(x) for x in sig})
        rep_vals = self.values(game, phase, [cands[i] for i in reps])
        by_sig = {sig[i]: v for i, v in zip(reps, rep_vals)}
        vals = [by_sig[x] for x in sig]
        if game.rng.getstate() != state:
            raise RuntimeError("search touched the live game's RNG")
        best = max(range(len(cands)), key=lambda i: (vals[i], i == d))
        if vals[best] <= vals[d]:
            best = d
        self.log.append({"round": game.round, "options": [option_label(o) for o in cands],
                         "values": vals, "evaluated": len(reps), "default": option_label(cands[d]),
                         "pick": option_label(cands[best])})
        self.decision += 1
        return cands[best]


def physical_hook(phys: str, stats: dict | None, searcher=None):
    """The live game's ``rl_physical_policy`` for an arm's physical phase (``opp`` /
    ``none``: never; ``both``: Princess's choice; ``search``: ``PhysicalSearch`` when
    an option can hit, else Princess's choice). Counts the RL unit's opportunities
    on Princess's rule in every arm."""
    def hook(game, phase):
        a = phase.rule_choice
        if a is not None and stats is not None:
            stats["rl_could"] += 1
            stats["rl_could_kick"] += a["attack_type"] == "kick"
            stats["rl_could_xd"] += a.get("plain_expected_damage", 0.0)
        if phys == "both":
            return a
        if phys == "search":
            opts = search_options(phase)
            return searcher(game, phase, opts, a) if opts else a
        return None
    return hook


def physical_stats(game, stats: dict) -> None:
    """Add a played game's physical-phase counts to *stats* from its round log:
    rounds whose physical phase began with both sides alive and an enemy adjacent,
    attacks / kicks / hits / damage per side (``physical_results``), and falls per
    side (standing after the fire, prone after the physical phase)."""
    rl_id = game.rl_unit.entity_id
    for e in game.round_log:
        snaps = e.get("phase_snapshots") or {}
        if "post_physical" not in snaps:
            continue
        pre, post = snaps["post_firing"], snaps["post_physical"]
        rl, opps = pre[0], pre[1:]
        if rl["destroyed"] or all(o["destroyed"] for o in opps):
            continue
        stats["adj_rounds"] += int(any(
            not o["destroyed"] and game.board.hex_distance(rl["x"], rl["y"], o["x"], o["y"]) == 1
            for o in opps))
        for r in e.get("physical_results") or []:
            k = "rl" if r["attacker"] == rl_id else "opp"
            stats[k + "_attacks"] += 1
            stats[k + "_kicks"] += r["attack_type"] == "kick"
            hit = r.get("hit") if "hit" in r else any(p.get("hit") for p in r.get("punches", []))
            stats[k + "_hits"] += int(bool(hit))
            stats[k + "_pdmg"] += r.get("damage", 0) or 0
        for i, (a, b) in enumerate(zip(pre, post)):
            if not a["prone"] and b["prone"]:
                stats["rl_fell" if i == 0 else "opp_fell"] += 1


def melee_variants():
    """Install the fire-plan hook (the ``cool`` arms); restored on exit."""
    return fv.variant_fire_control()


def play(runner, arm: str, seed: int, searcher: PhysicalSearch | None = None) -> dict:
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r} (expected one of {tuple(ARMS)})")
    fire, phys = ARMS[arm]
    if phys == "search":
        if searcher is None:
            searcher = PhysicalSearch(runner)
        searcher.start_game(seed)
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
        g.princess_physical = phys != "none"
        g.rl_physical_policy = physical_hook(phys, stats, searcher)
        obs, _, term, trunc, info = env.step(action)
        done = term or trunc
    game = env._game
    game.rl_physical_policy = None
    game.princess_physical = True
    physical_stats(game, stats)
    rl_dmg = sum((e.get("rl_firing") or {}).get("total_damage", 0) or 0 for e in game.round_log)
    opp_dmg = sum(sum((f or {}).get("total_damage", 0) or 0 for f in e.get("opp_firings") or [])
                  for e in game.round_log)
    rec = dict(seed=seed, outcome=OUTCOME_MAP.get(info.get("game_outcome", 0), "DRAW"),
               rounds=len(game.round_log), fire_phases=probe["phases"], differs=probe["differs"],
               rl_dmg=rl_dmg, opp_dmg=opp_dmg, rl_heat10_rounds=0, **stats)
    if phys == "search":
        rec["search"] = list(searcher.log)
    return rec


def run(runner, arm: str, num_games: int, seed_base: int,
        searcher: PhysicalSearch | None = None) -> list[dict]:
    with melee_variants():
        return [play(runner, arm, seed_base + i, searcher) for i in range(num_games)]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--config", default=None, help="config YAML (default: the checkpoint's)")
    ap.add_argument("--arms", default="base,rlphys,nophys")
    ap.add_argument("--num-games", type=int, default=500)
    ap.add_argument("--seed-base", type=int, default=1000)
    ap.add_argument("--rollouts", type=int, default=48, help="search: rollouts per option")
    ap.add_argument("--max-rollout-rounds", type=int, default=40,
                    help="search: rounds a rollout may advance before it is scored 0")
    ap.add_argument("--search-seed", type=int, default=1)
    ap.add_argument("--out", default=None, help="JSON record (rewritten after every game)")
    a = ap.parse_args(argv)
    import torch
    torch.set_num_threads(1)
    from megamek_gym import resources
    runner = fv.Runner(a.checkpoint, a.config)
    searcher = PhysicalSearch(runner, a.rollouts, a.max_rollout_rounds, a.search_seed)
    cfg = runner.cfg
    out = {"checkpoint": a.checkpoint, "rl_unit": cfg.rl_unit, "board": cfg.board,
           "deploy_axis": cfg.deploy_axis, "seed_base": a.seed_base, "rollouts": a.rollouts,
           "max_rollout_rounds": a.max_rollout_rounds, "search_seed": a.search_seed, "arms": {}}
    t0 = time.time()
    first = True
    with melee_variants():
        for arm in a.arms.split(","):
            games = out["arms"].setdefault(arm, [])
            for i in range(a.num_games):
                games.append(play(runner, arm, a.seed_base + i, searcher))
                if first:
                    resources.tune_gc()
                    first = False
                if a.out:
                    Path(a.out).write_text(json.dumps(out, default=list))
            print(arm, fv.summarize(games)["win_pct"], f"{time.time() - t0:.0f}s", flush=True)
    base = out["arms"].get("base")
    out["paired"] = {arm: fv.paired(base, g) for arm, g in out["arms"].items()
                     if base and arm != "base"}
    if "rlphys" in out["arms"] and "search" in out["arms"]:
        out["paired"]["search_vs_rlphys"] = fv.paired(out["arms"]["rlphys"], out["arms"]["search"])
    out["summary"] = {arm: fv.summarize(g) for arm, g in out["arms"].items()}
    if a.out:
        Path(a.out).write_text(json.dumps(out, default=list))
    print(json.dumps(out["paired"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
