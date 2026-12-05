"""tools/analysis/weapon_loss.py: recording hooks change nothing, the round feature modes, the loss record."""
from __future__ import annotations

import dataclasses
import importlib.util
from pathlib import Path

import pytest
import torch

from megamek_gym.agent import SpatialHierarchicalAgent
from megamek_gym.config import MegaMekConfig

ROOT = Path(__file__).resolve().parents[1]


def _pinned(cls) -> set:
    """Inherited methods that a restore left pinned on ``cls`` itself (setattr of the inherited
    function): they would hide any later patch of the base class."""
    return {n for n, v in vars(cls).items()
            if any(n in vars(b) and vars(b)[n] is v for b in cls.__mro__[1:])}


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


wl = _load("weapon_loss", "tools/analysis/weapon_loss.py")
mdd = _load("mirror_draw_diagnosis", "tools/analysis/mirror_draw_diagnosis.py")

KEYS = ("r", "d", "sees", "shots", "hits", "dmg", "pos", "ok", "heat")


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory):
    cfg = MegaMekConfig(backend="sim", max_game_rounds=4, use_cnn=True, randomize_start=True)
    torch.manual_seed(0)
    agent = SpatialHierarchicalAgent(board_h=cfg.resolved_board_height, board_w=cfg.resolved_board_width)
    path = tmp_path_factory.mktemp("ckpt") / "latest.pt"
    torch.save({"model": agent.state_dict(), "config": dataclasses.asdict(cfg), "global_step": 0}, path)
    return path


def _series(g, upto):
    return [{k: r[k] for k in KEYS} for r in g["round_series"] if r["r"] <= upto]


def test_hooks_record_only_and_are_restored(ckpt):
    import megamek_gym.sim.env as sim_env
    import megamek_gym.sim.firing as firing
    import megamek_gym.sim.game_combat as game_combat
    from megamek_gym.sim.game import Game
    before = (sim_env.flatten_observation_spatial, firing.apply_damage, game_combat.resolve_volley,
              Game._resolve_firing)
    seeds = [3, 4, 5]
    cfg, own_cap, wloc, games = wl.run(str(ckpt), seeds)
    assert not _pinned(Game)   # inherited methods not pinned on Game
    assert own_cap == 4 and cfg.max_game_rounds == 4 and wloc is not None
    after = (sim_env.flatten_observation_spatial, firing.apply_damage, game_combat.resolve_volley,
             Game._resolve_firing)
    assert before == after
    _, ref = mdd.run(str(ckpt), num_games=3, seed_base=3, rounds=True)
    for g, r in zip(games, ref):
        assert g["seed"] == r["seed"] and g["outcome"] == r["outcome"] and g["rounds"] == r["rounds"]
        assert _series(g, 99) == _series(r, 99)
        for rf in g["rounds_fire"]:
            assert set(rf) >= {"r", "rl", "opp", "volleys"}


def test_longer_cap_keeps_the_games_to_the_own_cap(ckpt):
    """``train``: the observation up to the checkpoint's cap is the checkpoint's own, so every
    game is the same game up to that round; ``clamp`` is identical to ``train`` up to it."""
    seeds = [3, 4, 5, 6]
    _, _, _, own = wl.run(str(ckpt), seeds)
    _, own_cap, _, train = wl.run(str(ckpt), seeds, cap=8, feature="train")
    _, _, _, clamp = wl.run(str(ckpt), seeds, cap=8, feature="clamp")
    for a, b, c in zip(own, train, clamp):
        assert _series(a, own_cap) == _series(b, own_cap) == _series(c, own_cap)
        if a["rounds"] < own_cap or a["outcome"] != "DRAW":
            assert (b["outcome"], b["rounds"]) == (a["outcome"], a["rounds"])
        assert wl.outcome_at(b, own_cap) == wl.outcome_at(a, own_cap)
    assert any(g["rounds"] > own_cap for g in train)   # the random agent rarely finishes in 4 rounds


def test_round_feature_patch_is_scoped():
    import megamek_gym.sim.env as sim_env
    orig = sim_env.flatten_observation_spatial
    with wl.round_feature("train", 40):
        f = sim_env.flatten_observation_spatial
        assert f is not orig
    assert sim_env.flatten_observation_spatial is orig
    with wl.round_feature("native", 40):
        assert sim_env.flatten_observation_spatial is orig
    with pytest.raises(ValueError):
        with wl.round_feature("bogus", 40):
            pass


def test_loss_record_names_the_call():
    from megamek_gym.sim import firing
    from megamek_gym.sim.env import MegaMekSimEnv
    env = MegaMekSimEnv(config=MegaMekConfig(backend="sim", rl_unit="Preta C-PRT-O Invictus",
                                             opponent_unit="Hunchback HBK-4G", max_bv_ratio=0))
    env.reset(seed=1)
    game = env._game
    rl = game.rl_unit
    widx = [w.name for w in rl.template.weapons].index("Snub-Nose PPC")
    rec = wl.Recorder(widx)
    rec.start(game)
    loc = rl.template.weapons[widx].location
    with wl.hooks(rec):
        firing.apply_damage(rl, firing.Location.LA, 3)          # elsewhere: nothing recorded
        assert rec.loss is None
        firing.apply_damage(rl, loc, 30)
    assert rec.loss["mech"] == "arm" and rec.loss["loc"] == "RA" and rec.loss["src"] == "fire-other"
    assert rec.loss["loc_hp_before"] == [13, 7]
    assert wl.weapon_lost(rl, widx)
    env.close()


def test_report_reads_runs(ckpt, tmp_path):
    _, _, wloc, games = wl.run(str(ckpt), [3, 4], cap=6)
    p = tmp_path / "a.json.gz"
    wl.write_json(str(p), {"own_cap": 4, "cap": 6, "weapon_location": wloc, "games": games})
    rep = wl.report([f"x:1={p}"], own_cap=4, caps=[4, 6], opp_weapon="LRM 15", early=3)
    A = rep["arms"]["x"]
    assert A["games"] == 2 and A["cap_draws"] == sum(wl.outcome_at(g, 4) == "CAP" for g in games)
    assert sum(A["cap_draws_at"][4].values()) == A["cap_draws"]
    assert wl.main(["report", f"x:1={p}", "--own-cap", "4", "--caps", "4,6"]) == 0
