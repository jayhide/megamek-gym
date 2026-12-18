"""tools/analysis/melee_variants.py: the RL unit's physical attack under a frozen checkpoint."""
from __future__ import annotations

import dataclasses
import importlib.util
import json
from pathlib import Path

import pytest
import torch

from megamek_gym.agent import SpatialHierarchicalAgent
from megamek_gym.config import MegaMekConfig
from megamek_gym.oracle import EncodedState
from megamek_gym.sim import game_combat as gc
from megamek_gym.sim.game_combat import CombatPhaseMixin
from megamek_gym.sim.melee import (
    declare_physical_attack, resolve_declared_attack, select_best_physical,
)

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("melee_variants",
                                              ROOT / "tools/analysis/melee_variants.py")
mv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mv)

JENNER = "Jenner JR7-D"


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory):
    # a small board corner fight: random-weight movers meet often enough
    cfg = MegaMekConfig(backend="sim", rl_unit=JENNER, opponent_unit=JENNER, max_game_rounds=8,
                        randomize_start=True, board="Map Set 6/16x17 Woodland",
                        # the observation the seeds below were picked on (a random-weight
                        # policy reads it; obs_divided_java since 2026-12-17)
                        obs_divided_java=False)
    torch.manual_seed(0)
    agent = SpatialHierarchicalAgent(board_h=cfg.resolved_board_height,
                                     board_w=cfg.resolved_board_width)
    path = tmp_path_factory.mktemp("ckpt") / "latest.pt"
    torch.save({"model": agent.state_dict(), "config": dataclasses.asdict(cfg),
                "global_step": 0}, path)
    return path


@pytest.fixture(scope="module")
def runner(ckpt):
    return mv.fv.Runner(str(ckpt))


def _unpatched(runner, seed):
    env = runner.worker.env
    env._game.rl_physical_policy = None
    env._game.princess_physical = True
    obs, info = env.reset(seed=seed)
    done = False
    while not done:
        enc = EncodedState(obs=obs, masks=info["action_mask"], lookup=env._hex_move_lookup)
        obs, _, te, tr, info = env.step(runner.worker.greedy_actions([enc])[0])
        done = te or tr
    return env._game


def test_hooks_install_and_restore():
    """Only the fire plan is patched (the ``cool`` arms); the physical phase is the
    game's own, driven through its API (``rl_physical_policy``, ``princess_physical``)."""
    saved = (CombatPhaseMixin._resolve_physical, CombatPhaseMixin._resolve_firing,
             CombatPhaseMixin._fire_plan)
    with mv.melee_variants():
        assert CombatPhaseMixin._fire_plan is mv.fv._fire_plan_patched
        assert (CombatPhaseMixin._resolve_physical, CombatPhaseMixin._resolve_firing) == \
            saved[:2]
    assert (CombatPhaseMixin._resolve_physical, CombatPhaseMixin._resolve_firing,
            CombatPhaseMixin._fire_plan) == saved


def test_play_leaves_the_game_unhooked(runner):
    mv.play(runner, "nophys", 21)
    g = runner.worker.env._game
    assert g.rl_physical_policy is None and g.princess_physical is True


def test_base_arm_is_the_unpatched_game(runner):
    """Under ``base`` the patched phase is the game's own: same rounds, outcome
    and physical results (every attack, roll and fall) on the same seeds."""
    for g in mv.run(runner, "base", 4, 11):
        with mv.melee_variants():
            mv.play(runner, "base", g["seed"])
            patched = runner.worker.env._game
            patched_log = [e.get("physical_results") for e in patched.round_log]
            patched_end = (len(patched.round_log), patched.game_outcome)
        game = _unpatched(runner, g["seed"])
        assert patched_end == (len(game.round_log), game.game_outcome) and \
            patched_end[0] == g["rounds"]
        assert patched_log == [e.get("physical_results") for e in game.round_log]
        assert g["rl_attacks"] == 0


def test_arms_seeded_and_nophys_has_no_attack(runner):
    a = mv.run(runner, "rlphys", 3, 21)
    assert a == mv.run(runner, "rlphys", 3, 21)
    assert all(g["rl_attacks"] <= g["rl_could"] for g in a)
    none = mv.run(runner, "nophys", 3, 21)
    assert all(g["rl_attacks"] == g["opp_attacks"] == 0 for g in none)
    with pytest.raises(ValueError):
        mv.play(runner, "melee", 1)


def test_arm_hooks_declare_per_arm():
    """The live game's hook per arm: ``both`` declares the phase's rule choice,
    ``opp`` / ``none`` never declare, every arm counts the rule's opportunity."""
    from megamek_gym.sim.game_combat import RLPhysicalPhase
    rule = {"attack_type": "kick", "arm_or_leg_idx": 0, "plain_expected_damage": 2.5,
            "can_hit": True}
    phase = RLPhysicalPhase(options=[rule], rule_choice=rule, rl_firing_result={},
                            opp_firing_results=[{}])
    for phys, want in (("both", rule), ("opp", None), ("none", None)):
        stats = {k: 0 for k in mv._STATS}
        assert mv.physical_hook(phys, stats)(None, phase) is want
        assert (stats["rl_could"], stats["rl_could_kick"], stats["rl_could_xd"]) == (1, 1, 2.5)
    # search: only options that can hit are searched; none -> the rule's choice
    cant = dict(rule, can_hit=False)
    phase.options = [cant]
    assert mv.physical_hook("search", None, searcher=None)(None, phase) is rule


def test_physical_stats_read_the_round_log(runner):
    """The per-game physical counts are the round log's: RL attacks = RL results."""
    for seed in range(21, 27):
        g = mv.play(runner, "rlphys", seed)
        game = runner.worker.env._game
        res = [r for e in game.round_log for r in e.get("physical_results", [])]
        assert g["rl_attacks"] == sum(r["attacker"] == game.rl_unit.entity_id for r in res)
        assert g["rl_attacks"] + g["opp_attacks"] == len(res)
        assert g["rl_attacks"] == sum(1 for e in game.round_log
                                      if (e.get("rl_physical") or {}).get("declared"))


# The tool as of b06bbba (before the API): its patch of ``_resolve_physical`` with the
# statistics counted inline, and its ``play`` loop, verbatim but for the search /
# forced modes (not compared here). The reference the round-log statistics must equal.
_OLD_ORIG_FIRING = gc.CombatPhaseMixin._resolve_firing


def _old_resolve_firing(self):
    rl, opps = _OLD_ORIG_FIRING(self)
    self._probe_rl_firing = rl
    return rl, opps


def _old_dist(board, a, b) -> int:
    return board.hex_distance(a.x, a.y, b.x, b.y)


def _old_resolve_physical(self, opp_firing_results, *_):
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
        stats["adj_rounds"] += int(any(not o.destroyed and _old_dist(self.board, rl, o) == 1
                                       for o in self.opp_units))
    if not (rl.destroyed or rl.prone or rl.shutdown):
        rf = self.__dict__.get("_probe_rl_firing") or {}
        live = [o for o in self.opp_units if not o.destroyed]
        tgt = min(live, key=lambda o: _old_dist(self.board, rl, o)) if live else None
        if tgt is not None:
            sf, fl = self._torso_after_firing(rl, tgt) if rf else (rl.facing, False)
            arms_fired = rf.get("arms_fired", set())
            a = select_best_physical(rl, tgt, self.rng, arms_fired=arms_fired,
                                     board=self.board, secondary_facing=sf, arms_flipped=fl)
            if a is not None and stats is not None:
                stats["rl_could"] += 1
                stats["rl_could_kick"] += a["attack_type"] == "kick"
                stats["rl_could_xd"] += a.get("plain_expected_damage", 0.0)
            if a is not None and mode == "both":
                chosen.append((rl, tgt, a, True))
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


def _old_play(runner, arm: str, seed: int) -> dict:
    fire, phys = mv.ARMS[arm]
    env, w = runner.worker.env, runner.worker
    obs, info = env.reset(seed=seed)
    stats = {k: 0 for k in mv._STATS}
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
    return dict(seed=seed, outcome=mv.OUTCOME_MAP.get(info.get("game_outcome", 0), "DRAW"),
                rounds=len(game.round_log), fire_phases=probe["phases"],
                differs=probe["differs"], rl_dmg=rl_dmg, opp_dmg=opp_dmg, rl_heat10_rounds=0,
                **stats)


def test_stats_equal_the_old_inline_counting(runner, monkeypatch):
    """Per game and per field: the record the API-based tool builds from the round log
    (every ``_STATS`` field, outcome, rounds, damage, fire-plan probe) equals the record
    of the b06bbba tool, which counted inside its patched phase, on fixed seeds of
    every non-search arm."""
    # every count exercised on these seeds (31-42 until t001-arm-armor: the
    # blown-off arm's armor changed the games, and 31-42 lost the RL unit's hits)
    seeds = range(40, 52)
    totals = {k: 0 for k in mv._STATS}
    for arm in ("base", "rlphys", "nophys", "cool", "coolphys"):
        new = mv.run(runner, arm, len(seeds), seeds[0])
        with mv.melee_variants(), monkeypatch.context() as m:
            m.setattr(gc.CombatPhaseMixin, "_resolve_physical", _old_resolve_physical)
            m.setattr(gc.CombatPhaseMixin, "_resolve_firing", _old_resolve_firing)
            old = [_old_play(runner, arm, s) for s in seeds]
        for s, a, b in zip(seeds, new, old):
            assert a == b, (arm, s, {k: (a.get(k), b.get(k)) for k in b if a.get(k) != b.get(k)})
            for k in mv._STATS:
                totals[k] += a[k]
    # the games exercise every count (falls of both sides included)
    assert all(totals[k] > 0 for k in mv._STATS), totals


def test_cli(ckpt, tmp_path):
    out = tmp_path / "x.json"
    assert mv.main(["--checkpoint", str(ckpt), "--num-games", "2", "--arms", "base,rlphys",
                    "--out", str(out)]) == 0
    rec = json.loads(out.read_text())
    assert set(rec["arms"]) == {"base", "rlphys"} and "rlphys" in rec["paired"]
    assert set(rec["summary"]) == {"base", "rlphys"}


# -- search arm (the learned-melee ceiling) ------------------------------------

class _TailCheck:
    """A stand-in searcher: at every RL physical decision, a clone with the live
    game's dice continues the phase with the default option and plays the rest of
    the round through ``finish_round``; the live game's own ``step`` must reach the
    same state. Returns the default, so the live game plays ``rlphys``."""

    def __init__(self):
        self.pending = []
        self.decisions = 0

    def start_game(self, seed):
        self.log = []

    def __call__(self, game, phase, opts, default):
        c = game.clone(0)
        c.rng.setstate(game.rng.getstate())
        c._fire_probe = None
        c.rl_physical = "princess"
        c.resolve_physical_phase(phase, default)
        obs = mv.finish_round(c)
        self.pending.append((c, obs))
        self.decisions += 1
        return default


def _state(game):
    return (game.round, game.terminated, game.truncated, game.game_outcome, game.rl_moves_first,
            game.rng.getstate(), [u.to_obs_dict() for u in (game.rl_unit, *game.opp_units)],
            [repr(m) for m in game._cached_rl_moves],
            sorted(game.princess_heatmap.activity._vals.items()),
            sorted(game.princess_heatmap.last.items(), key=repr))


def test_finish_round_is_step_tail(runner):
    """A game cloned inside the physical phase and finished with ``finish_round``
    on the live game's dice reaches the live game's state after ``step``, and the
    live game is the ``rlphys`` game."""
    stub = _TailCheck()
    env, w = runner.worker.env, runner.worker
    with mv.melee_variants():
        for seed in range(30, 60):
            obs, info = env.reset(seed=seed)
            done = False
            while not done:
                g = env._game
                enc = EncodedState(obs=obs, masks=info["action_mask"], lookup=env._hex_move_lookup)
                g._fire_variant, g._fire_probe = "princess", None
                g.rl_physical_policy = mv.physical_hook("search", None, stub)
                stub.pending.clear()
                obs, _, te, tr, info = env.step(w.greedy_actions([enc])[0])
                done = te or tr
                for c, _ in stub.pending:
                    assert _state(c) == _state(env._game)
            if stub.decisions >= 3:
                break
    env._game.rl_physical_policy = None
    assert stub.decisions >= 3
    # the stub returns the default: the game is the rlphys game
    stub2 = _TailCheck()
    with mv.melee_variants():
        a = mv.play(runner, "rlphys", seed, None)
        b = mv.play(runner, "search", seed, stub2)
    b.pop("search")
    assert a == b


def test_search_arm_seeded_and_counts(runner):
    s1 = mv.PhysicalSearch(runner, rollouts=2, max_rollout_rounds=4)
    s2 = mv.PhysicalSearch(runner, rollouts=2, max_rollout_rounds=4)
    # seeds 37, 40, 42, 52, 54, 55, 56: RL physical decisions, 7 against the
    # floor of 3 (8 games and 3 decisions until integ-followups added margin;
    # 39 and 45 until the 2026-12-16 upstream-port integration; 40, 46, 47
    # until Princess's closing incentive changed the games, T-214)
    a = mv.run(runner, "search", 20, 37, s1)
    assert a == mv.run(runner, "search", 20, 37, s2)
    assert sum(len(g["search"]) for g in a) >= 3
    for g in a:
        for d in g["search"]:
            assert d["options"][0] == "none" and len(d["values"]) == len(d["options"])
            assert d["pick"] in d["options"] and d["default"] in d["options"]


def test_search_picks(runner, monkeypatch):
    """Equal values: the default (Princess's choice, the rlphys game); 'none' scored
    best: the RL unit never attacks."""
    eq = mv.PhysicalSearch(runner)
    monkeypatch.setattr(eq, "values", lambda g, f, cands: [0.0] * len(cands))
    none = mv.PhysicalSearch(runner)
    monkeypatch.setattr(none, "values", lambda g, f, cands: [1.0] + [0.0] * (len(cands) - 1))
    seen = 0
    # seeds 40 and 42 have RL physical decisions (45 until the 2026-12-16
    # upstream-port integration; 40, 46 and 47 until T-214's closing
    # incentive; 30-39 until t001-arm-armor changed the games)
    for seed in range(40, 50):
        r = mv.run(runner, "rlphys", 1, seed)[0]
        e = mv.run(runner, "search", 1, seed, eq)[0]
        n = mv.run(runner, "search", 1, seed, none)[0]
        assert all(d["pick"] == d["default"] for d in e.pop("search"))
        assert e == r
        assert n["rl_attacks"] == 0 and all(d["pick"] == "none" for d in n["search"])
        seen += len(n["search"])
    assert seen > 0


def test_rl_options_drop_sure_misses(monkeypatch):
    opts = [{"attack_type": "kick", "arm_or_leg_idx": 1, "tn": 13},
            {"attack_type": "kick", "arm_or_leg_idx": 0, "tn": 8},
            {"attack_type": "double_punch", "arm_or_leg_idx": -1, "tn": (7, 13)}]
    monkeypatch.setattr(mv, "physical_options", lambda *a: opts)
    assert [mv.option_label(o) for o in mv.rl_options(None, None, None, set(), 0, False)] == \
        ["Rkick"]
    assert mv.option_label(None) == "none" and mv.option_label(opts[2]) == "both_punch"


def test_alike_limbs_share_one_rollout_set(runner, monkeypatch):
    """Options with the same kind, to-hit number and damage are evaluated once;
    the dedup changes no pick (full evaluation of every option gives the same
    values on the same seeds)."""
    calls = []
    full = mv.PhysicalSearch(runner, rollouts=3, max_rollout_rounds=3)
    dedup = mv.PhysicalSearch(runner, rollouts=3, max_rollout_rounds=3)
    monkeypatch.setattr(mv, "option_signature", lambda o: id(o) if o is not None else 0)
    # seeds 6 and 8 (0 and 2 until the 2026-12-16 upstream-port integration,
    # 36 until the fire-control port)
    a = mv.run(runner, "search", 5, 6, full)
    monkeypatch.undo()
    real = dedup.values

    def spy(g, f, cands):
        calls.append(len(cands))
        return real(g, f, cands)
    monkeypatch.setattr(dedup, "values", spy)
    b = mv.run(runner, "search", 5, 6, dedup)
    da = [d for g in a for d in g["search"]]
    db = [d for g in b for d in g["search"]]
    assert da and [(d["values"], d["pick"]) for d in da] == [(d["values"], d["pick"]) for d in db]
    assert sum(calls) < sum(len(d["options"]) for d in db)
