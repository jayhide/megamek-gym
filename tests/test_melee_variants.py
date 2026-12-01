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
