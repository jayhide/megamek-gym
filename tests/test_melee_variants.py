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
from megamek_gym.sim.game_combat import CombatPhaseMixin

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
                        use_cnn=True, randomize_start=True, board="Map Set 6/16x17 Woodland")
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
    obs, info = env.reset(seed=seed)
    done = False
    while not done:
        enc = EncodedState(obs=obs, masks=info["action_mask"], lookup=env._hex_move_lookup)
        obs, _, te, tr, info = env.step(runner.worker.greedy_actions([enc])[0])
        done = te or tr
    return env._game


def test_hooks_install_and_restore():
    saved = (CombatPhaseMixin._resolve_physical, CombatPhaseMixin._resolve_firing,
             CombatPhaseMixin._fire_plan)
    with mv.melee_variants():
        assert CombatPhaseMixin._resolve_physical is mv._resolve_physical
    assert (CombatPhaseMixin._resolve_physical, CombatPhaseMixin._resolve_firing,
            CombatPhaseMixin._fire_plan) == saved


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


@pytest.mark.parametrize("rl_moves_first", [True, False])
def test_rl_attack_is_declared_in_initiative_order(monkeypatch, rl_moves_first):
    """Two Jenners adjacent, facing each other: under ``both`` both attack,
    every attack declared before any resolves, the side that lost initiative
    (``rl_moves_first``) first; under ``opp`` only Princess's."""
    from megamek_gym.sim.elevation import place
    from megamek_gym.sim.game import Game
    order = []
    real_decl, real_res = mv.declare_physical_attack, mv.resolve_declared_attack

    def decl(att, tgt, a, rng, board=None):
        order.append(("declare", att.entity_id))
        return real_decl(att, tgt, a, rng, board=board)

    def res(d, rng, board=None):
        order.append(("resolve", d["attacker"].entity_id))
        return real_res(d, rng, board=board)

    monkeypatch.setattr(mv, "declare_physical_attack", decl)
    monkeypatch.setattr(mv, "resolve_declared_attack", res)
    for mode, n in (("both", 2), ("opp", 1)):
        g = Game(rl_unit_name=JENNER, opponent_unit_names=JENNER)
        g.reset(seed=5)
        rl, opp = g.rl_unit, g.opp_units[0]
        place(rl, g.board, 7, 7)
        place(opp, g.board, 7, 8)
        rl.facing, opp.facing = 3, 0
        g.rl_moves_first = rl_moves_first
        g._phys_mode = mode
        order.clear()
        with mv.melee_variants():
            out = mv._resolve_physical(g, [{}])
        assert len(out) == n
        ids = [i for _, i in order]
        assert [k for k, _ in order] == ["declare"] * n + ["resolve"] * n
        assert ids[:n] == ids[n:]
        if n == 2:
            assert (ids[0] == rl.entity_id) == rl_moves_first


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

    def __call__(self, game, opp_firings, opts, default):
        c = game.clone(0)
        c.rng.setstate(game.rng.getstate())
        c._fire_probe = c._phys_stats = None
        c._phys_mode, c._phys_forced = "forced", default
        c._resolve_physical(opp_firings)
        c._phys_mode = "both"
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
                g._phys_mode, g._phys_stats, g._phys_searcher = "search", None, stub
                stub.pending.clear()
                obs, _, te, tr, info = env.step(w.greedy_actions([enc])[0])
                done = te or tr
                for c, _ in stub.pending:
                    assert _state(c) == _state(env._game)
            if stub.decisions >= 3:
                break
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
    a = mv.run(runner, "search", 5, 36, s1)   # seeds 36 and 40: RL physical decisions
    assert a == mv.run(runner, "search", 5, 36, s2)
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
    for seed in range(30, 40):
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
    a = mv.run(runner, "search", 5, 36, full)
    monkeypatch.undo()
    real = dedup.values

    def spy(g, f, cands):
        calls.append(len(cands))
        return real(g, f, cands)
    monkeypatch.setattr(dedup, "values", spy)
    b = mv.run(runner, "search", 5, 36, dedup)
    da = [d for g in a for d in g["search"]]
    db = [d for g in b for d in g["search"]]
    assert da and [(d["values"], d["pick"]) for d in da] == [(d["values"], d["pick"]) for d in db]
    assert sum(calls) < sum(len(d["options"]) for d in db)
