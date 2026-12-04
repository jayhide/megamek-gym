"""tools/analysis/loss_anatomy.py: record-only hooks on a random-agent checkpoint, destruction causes."""
from __future__ import annotations

import dataclasses
import importlib.util
import sys
from pathlib import Path

import pytest
import torch

from megamek_gym.agent import OUTCOME_MAP, SpatialHierarchicalAgent, load_spatial_agent, select_action_greedy
from megamek_gym.config import MegaMekConfig
from megamek_gym.sim import firing, game_movement, game_psr, melee
from megamek_gym.sim.env import MegaMekSimEnv
from megamek_gym.sim.game import Game

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools/analysis"))
spec = importlib.util.spec_from_file_location("loss_anatomy", ROOT / "tools/analysis/loss_anatomy.py")
la = importlib.util.module_from_spec(spec)
spec.loader.exec_module(la)

SEEDS = [3, 4, 5, 6]


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory):
    cfg = MegaMekConfig(backend="sim", max_game_rounds=25, use_cnn=True, randomize_start=True,
                        board="Map Set 6/16x17 Woodland", rl_unit="Hunchback HBK-4G", opponent_unit="Hunchback HBK-4G")
    torch.manual_seed(0)
    agent = SpatialHierarchicalAgent(board_h=cfg.resolved_board_height, board_w=cfg.resolved_board_width)
    path = tmp_path_factory.mktemp("ckpt") / "latest.pt"
    torch.save({"model": agent.state_dict(), "config": dataclasses.asdict(cfg), "global_step": 0}, path)
    return path


@pytest.fixture(scope="module")
def recorded(ckpt):
    return la.run(str(ckpt), SEEDS)


def _plain(ckpt, cfg, seed):
    """The same game without any hook."""
    env = MegaMekSimEnv(config=cfg)
    agent, _, _ = load_spatial_agent(str(ckpt), board_h=cfg.resolved_board_height,
                                     board_w=cfg.resolved_board_width, device=torch.device("cpu"))
    obs, info = env.reset(seed=seed)
    done = False
    while not done:
        obs, _, term, trunc, info = env.step(select_action_greedy(agent, obs, info["action_mask"],
                                                                   torch.device("cpu")))
        done = term or trunc
    g = env._game
    out = (OUTCOME_MAP.get(info.get("game_outcome", 0), "DRAW"), len(g.round_log),
           [u.to_obs_dict() for u in (g.rl_unit, g.opp_units[0])])
    env.close()
    return out


def test_hooks_restored_and_games_unchanged(ckpt, recorded):
    cfg, games = recorded
    names = [(firing, "apply_damage"), (melee, "apply_damage"), (game_psr, "apply_damage"),
             (game_movement, "apply_damage")] + [(Game, n) for n in la.PHASES + ("_fire_plan",)]
    before = [getattr(o, n) for o, n in names]
    with la.hooks(la.Anatomy()):
        assert any(getattr(o, n) is not b for (o, n), b in zip(names, before))
    assert all(getattr(o, n) is b for (o, n), b in zip(names, before))
    cfg.env_index = 0
    for g in games[:2]:
        outcome, rounds, _ = _plain(ckpt, cfg, g["seed"])
        assert (g["outcome"], g["rounds"]) == (outcome, rounds)


def test_end_recorded_for_the_destroyed_side(recorded):
    _, games = recorded
    assert any(g["outcome"] != "DRAW" for g in games), "no decided game in the sample"
    for g in games:
        if g["outcome"] == "LOSS":
            assert "rl" in g["end"]
        if g["outcome"] == "WIN":
            assert "opp" in g["end"]
        for side, e in g["end"].items():
            assert side in la.SIDES and 1 <= e["r"] <= g["rounds"]
            assert e["cause"] in {"ammo_explosion", "head", "ct", "engine", "pilot", "off_board", "breach", "other"}
            assert e["change"]["destroyed"] is True
        for r, *e in g["exp"]:
            assert 1 <= r <= g["rounds"] and all(x is None or x >= 0 for x in e)
        # damage recorded on the calls = hit points the unit lost
        for i, side in enumerate(la.SIDES):
            calls = sum(ev.get("dmg", 0) for ev in g["events"]
                        if ev["side"] == side and not ev["label"].startswith("phase:"))
            assert calls <= g["hp0"][i]


def test_reproducible(ckpt, recorded):
    _, games = recorded
    _, again = la.run(str(ckpt), [SEEDS[1]])
    assert again[0] == games[1]


def _st(**kw):
    s = {"destroyed": False, "loc_destroyed": [False] * 8, "hp": [10] * 8, "engine": 0, "gyro": 0,
         "pilot": 0, "unconscious": False, "crew_dead": False, "ejected": False, "cockpit": 0,
         "prone": False, "shutdown": False, "hip": [False, False], "leg_act": [0, 0],
         "ammo_hit": [False], "ammo": [5], "off_board": False, "breaches": 0, "weapons_lost": 0}
    s.update(kw)
    return s


@pytest.mark.parametrize("after,expected", [
    (dict(destroyed=True, ammo_hit=[True], ammo=[0], ejected=True), ("ammo_explosion", None)),
    (dict(destroyed=True, loc_destroyed=[True] + [False] * 7), ("head", None)),       # HD = 0
    (dict(destroyed=True, loc_destroyed=[False, True] + [False] * 6), ("ct", None)),  # CT = 1
    (dict(destroyed=True, engine=3), ("engine", "critical")),
    (dict(destroyed=True, engine=3, loc_destroyed=[False, False, True] + [False] * 5), ("engine", "side_torso")),
    (dict(destroyed=True, crew_dead=True, pilot=6), ("pilot", None)),
    (dict(destroyed=True, off_board=True), ("off_board", None)),
    (dict(destroyed=True), ("other", None)),
])
def test_cause(after, expected):
    b, a = _st(), _st(**after)
    assert la.cause(la.diff(b, a), b, a) == expected


def test_spent_bin_is_not_an_explosion():
    b, a = _st(ammo=[0]), _st(ammo=[0], ammo_hit=[True], destroyed=True, loc_destroyed=[False, True] + [False] * 6)
    assert la.cause(la.diff(b, a), b, a) == ("ct", None)


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------

def _game(outcome="LOSS", exp=(), phys_recv=0, fire_recv=10, end=None, events=(), seed=1, rounds=10):
    rs = [{"r": 1, "dmg": [0, fire_recv], "phys": [0, phys_recv], "heat": [0, 0]}]
    return {"seed": seed, "outcome": outcome, "rounds": rounds, "exp": [list(e) for e in exp],
            "round_series": rs, "end": end or {}, "events": list(events),
            "rounds_fire": [{"r": r, "rl_first": r % 2 == 0} for r, *_ in exp]}


def test_rho_early_first_contact_rounds():
    g = _game(exp=[(1, 0, 0), (2, 4, 2), (3, 2, 2), (4, None, 2), (5, 100, 0)])
    assert la.rho_early(g) == pytest.approx(6 / 6)
    assert la.rho_class(la.rho_early(g)) == "even"
    assert la.rho_early(_game(exp=[(1, 0, 0)])) is None
    assert la.rho_early(_game(exp=[(1, 3, 0)])) == float("inf")


def test_melee_rule_and_lever():
    exp = [(1, 1.0, 4.0)]                                      # unfavourable exchange
    assert la.lever(_game(exp=exp)) == "unfav"
    # her kicks 40 % of what it received: M (c)
    g = _game(exp=exp, phys_recv=4, fire_recv=6)
    assert la.melee_involved(g, "rl")["c"] and la.lever(g) == "M"
    # small kick share, but kicked into a fall in the last rounds: M (b)
    fall = {"r": 9, "side": "rl", "label": "phase:_resolve_physical", "phase": "_resolve_physical", "prone": True}
    g = _game(exp=[(1, 4.0, 2.0)], phys_recv=1, fire_recv=20, end={"rl": {"r": 10, "label": "fire"}}, events=[fall])
    assert la.melee_involved(g, "rl")["b"] and la.lever(g) == "M"
    # the same fall long before the end, a favourable exchange: dice
    fall_early = dict(fall, r=2)
    g = _game(exp=[(1, 4.0, 2.0)], phys_recv=1, fire_recv=20, end={"rl": {"r": 10, "label": "fire"}},
              events=[fall_early])
    assert not la.melee_involved(g, "rl")["M"] and la.lever(g) == "D"
    # no physical damage at all: never M
    g = _game(exp=exp, end={"rl": {"r": 10, "label": "physical"}})
    assert not la.melee_involved(g, "rl")["M"]
    # the opponent's lever reads the exchange from its side
    g = _game(outcome="WIN", exp=[(1, 4.0, 1.0)])
    assert la.lever(g, "opp") == "unfav"


def test_paired_concordance():
    a = [_game("LOSS", seed=1), _game("WIN", seed=2), _game("LOSS", seed=3), _game("WIN", seed=4)]
    b = [_game("LOSS", seed=1), _game("LOSS", seed=2), _game("WIN", seed=3), _game("WIN", seed=4)]
    p = la.paired(a, b)
    assert p["seeds"] == 4 and p["both_lose"] == 0.25 and p["independent"] == 0.25 and p["discordant"] == 2


def test_summarize_on_recorded_games(recorded):
    _, games = recorded
    s = la.summarize(games)
    assert s["W"] + s["L"] + s["D"] == len(games)
    if s["L"]:
        assert sum(s["loss_lever"].values()) == pytest.approx(1.0)
        assert sum(s["loss_cause"].values()) == pytest.approx(1.0)


def test_read_json_sniffs_gzip(tmp_path):
    import gzip as _gz
    import json as _json
    (tmp_path / "a.json.gz").write_bytes(b'{"games": []}')
    (tmp_path / "b.json").write_bytes(_gz.compress(_json.dumps({"games": [1]}).encode()))
    assert la.read_json(str(tmp_path / "a.json.gz")) == {"games": []}
    assert la.read_json(str(tmp_path / "b.json")) == {"games": [1]}
