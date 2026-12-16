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


def _pinned(cls) -> set:
    """Inherited methods that a restore left pinned on ``cls`` itself (setattr of the inherited
    function): they would hide any later patch of the base class."""
    return {n for n, v in vars(cls).items()
            if any(n in vars(b) and vars(b)[n] is v for b in cls.__mro__[1:])}


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory):
    cfg = MegaMekConfig(backend="sim", max_game_rounds=25, randomize_start=True,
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
    # inherited phase methods are not pinned on Game (a later patch of the mixin must still apply)
    assert not _pinned(Game)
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


def test_nested_damage_call_is_recorded_once():
    """An ``apply_damage`` nested in one on the same unit (an ammunition explosion inside the hit
    that set it off: once counted twice, 310 recorded against 243 hit points) is part of the outer
    call's change, counted once; a nested call on the other unit is its own event."""
    from megamek_gym.sim.unit import Location
    game = Game(rl_unit_name="Hunchback HBK-4G", opponent_unit_names="Hunchback HBK-4G")
    game.reset(seed=0)
    rec = la.Anatomy()
    rec.start(game)
    rl, opp = game.rl_unit, game.opp_units[0]

    def hit(u, n, then=None):
        def call():
            u.armor[Location.CT][0] -= n
            if then:
                then()
        return call
    inner = hit(rl, 3)
    other = hit(opp, 4)
    rec.wrap_damage("fire", rl, Location.CT, 2, hit(rl, 2, lambda: (
        rec.wrap_damage("fire", rl, Location.CT, 3, inner),
        rec.wrap_damage("physical", opp, Location.CT, 4, other))))
    assert [(e["side"], e["label"], e["dmg"]) for e in rec.events] == [("opp", "physical", 4), ("rl", "fire", 5)]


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


# ---------------------------------------------------------------------------
# melee arms (run --arm, compare)
# ---------------------------------------------------------------------------

MELEE_SEEDS = [1, 3, 5]      # a random Locust mirror on Woodland: seeds 3 / 5 have RL kicks under rlphys


@pytest.fixture(scope="module")
def locust_ckpt(tmp_path_factory):
    cfg = MegaMekConfig(backend="sim", max_game_rounds=25, randomize_start=True,
                        board="Map Set 6/16x17 Woodland", rl_unit="Locust LCT-1V", opponent_unit="Locust LCT-1V",
                        reward_mode="expected")
    torch.manual_seed(0)
    agent = SpatialHierarchicalAgent(board_h=cfg.resolved_board_height, board_w=cfg.resolved_board_width)
    path = tmp_path_factory.mktemp("ckpt") / "latest.pt"
    torch.save({"model": agent.state_dict(), "config": dataclasses.asdict(cfg), "global_step": 0}, path)
    return path


@pytest.fixture(scope="module")
def arms(locust_ckpt):
    return {arm: la.run(str(locust_ckpt), MELEE_SEEDS, arm=arm) for arm in la.ARMS}


def _plain_game(ckpt, cfg, seed, setup=None):
    """The game without any hook (``setup(game)`` after reset); per step the firing report's
    Princess melee expectation."""
    env = MegaMekSimEnv(config=cfg)
    agent, _, _ = load_spatial_agent(str(ckpt), board_h=cfg.resolved_board_height,
                                     board_w=cfg.resolved_board_width, device=torch.device("cpu"))
    obs, info = env.reset(seed=seed)
    if setup:
        setup(env._game)
    done, charged = False, []
    while not done:
        env._game._last_firing_report = None
        obs, _, term, trunc, info = env.step(select_action_greedy(agent, obs, info["action_mask"],
                                                                   torch.device("cpu")))
        rep = env._game._last_firing_report
        if rep is not None:
            charged.append(round(float(sum(rep.get("opp_melee_expected") or [])), 4))
        done = term or trunc
    g = env._game
    out = (OUTCOME_MAP.get(info.get("game_outcome", 0), "DRAW"), len(g.round_log),
           [u.to_obs_dict() for u in (g.rl_unit, g.opp_units[0])], charged,
           [r.get("physical_results") for r in g.round_log])
    env.close()
    return out


def test_arms_hooks_restored(arms):
    names = [(Game, "_build_firing_report")]
    before = [getattr(o, n) for o, n in names]
    with la.hooks(la.Anatomy()):
        assert all(getattr(o, n) is not b for (o, n), b in zip(names, before))
    assert all(getattr(o, n) is b for (o, n), b in zip(names, before))


def test_base_arm_is_the_unhooked_game(locust_ckpt, arms):
    """The record-only hook and the RL melee mirror draw no dice: the base arm = the sim's game,
    unit state included; the charged term = the firing report's opp_melee_expected per round."""
    cfg, games = arms["base"]
    cfg.env_index = 0
    for g in games:
        outcome, rounds, _, charged, phys = _plain_game(locust_ckpt, cfg, g["seed"])
        assert (g["outcome"], g["rounds"]) == (outcome, rounds)
        assert [x[1] for x in g["xm"]] == charged
        assert g["phys"]["attacks"][0] == 0 and not any(t[4] for t in g["phys_turns"])
        assert g["phys"]["attacks"][1] == sum(len(p or []) for p in phys)


def test_rlphys_arm_is_rl_physical_princess(locust_ckpt, arms):
    """rlphys (the hook declaring the phase's rule_choice) = the config's ``rl_physical: princess``."""
    cfg, games = arms["rlphys"]
    cfg2 = dataclasses.replace(cfg, rl_physical="princess")
    cfg2.env_index = 0
    assert any(t[4] for g in games for t in g["phys_turns"]), "no RL attack in the sample"
    for g in games:
        outcome, rounds, units, _, phys = _plain_game(locust_ckpt, cfg2, g["seed"])
        assert (g["outcome"], g["rounds"]) == (outcome, rounds)
        assert g["phys"]["attacks"][0] == sum(t[4] for t in g["phys_turns"])
        assert sum(g["phys"]["attacks"]) == sum(len(p or []) for p in phys)
        # every declared attack is the rule's choice and has an expectation
        assert all(t[2] is not None and t[3] > 0 for t in g["phys_turns"] if t[4])


def test_nophys_arm(locust_ckpt, arms):
    cfg, games = arms["nophys"]
    cfg.env_index = 0
    for g in games:
        assert g["phys"]["attacks"] == [0, 0]
        outcome, rounds, *_ = _plain_game(locust_ckpt, cfg, g["seed"],
                                          setup=lambda game: setattr(game, "princess_physical", False))
        assert (g["outcome"], g["rounds"]) == (outcome, rounds)
    with pytest.raises(ValueError):
        la.run("x.pt", [1], arm="search")


def test_expected_reward_constants():
    from megamek_gym.reward import ExpectedDamageReward, build_composite_reward
    comp = build_composite_reward(MegaMekConfig(backend="sim", reward_mode="expected"))
    (fn, w), = [(f, w) for f, w in comp.components if isinstance(f, ExpectedDamageReward)]
    assert (fn.normalizer, fn.scale * w) == (la.EXPECTED_NORMALIZER, la.EXPECTED_WEIGHT)


def test_melee_reward_terms():
    g = {"xm": [[1, 4.0, 2.0], [2, 6.0, 0.0]], "phys_turns": [[1, 2, "kick", 3.0, True], [2, 1, "punch", 1.0, False],
                                                               [3, 1, None, 0.0, False]]}
    t = la.melee_reward_terms(g)
    assert t == pytest.approx({"charged": 0.5, "missing": 0.1, "declared": 0.15, "rule": 0.2})


def _rs(r, sees=(True, True), dmg=(0, 0), phys=(0, 0), opp=(5, 5)):
    return {"r": r, "sees": list(sees), "dmg": list(dmg), "phys": list(phys), "pos": [[1, 1], list(opp)]}


def test_cap_class():
    g = {"outcome": "DRAW", "rounds": 40, "round_series": [_rs(r) for r in range(1, 41)]}
    assert la.cap_class(g) == "S-idle"
    g["round_series"][35] = _rs(36, phys=(2, 0))
    assert la.cap_class(g) == "S-fight"
    g = {"outcome": "DRAW", "rounds": 40, "round_series": [_rs(r, sees=(False, False)) for r in range(1, 41)]}
    assert la.cap_class(g) == "P"
    g["round_series"] = [_rs(r, sees=(False, False), opp=(r, 5)) for r in range(1, 41)]
    assert la.cap_class(g) == "E"
    assert la.cap_class({"outcome": "DRAW", "rounds": 12, "round_series": []}) is None
    assert la.cap_class({"outcome": "WIN", "rounds": 40, "round_series": []}) is None
    assert la.game_class({"outcome": "DRAW", "rounds": 12, "round_series": []}) == "DRAW:early"


def test_paired_arm():
    exp = [(1, 1.0, 4.0)]
    base = [_game("LOSS", exp=exp, phys_recv=4, fire_recv=6, seed=1),        # M loss
            _game("LOSS", exp=exp, seed=2),                                   # unfav loss
            _game("WIN", exp=exp, seed=3), _game("WIN", exp=exp, seed=4)]
    arm = [_game("WIN", exp=exp, seed=1), _game("LOSS", exp=exp, seed=2),
           _game("LOSS", exp=exp, phys_recv=4, fire_recv=6, seed=3), _game("WIN", exp=exp, seed=4, rounds=11)]
    p = la.paired_arm(base, arm)
    assert p["pairs"] == 4 and p["same_outcome_and_length"] == 1
    assert p["d_W"] == pytest.approx(0.0) and p["d_L"] == pytest.approx(0.0)
    assert p["d_L_M"] == pytest.approx(0.0) and p["d_L_nonM"] == pytest.approx(0.0)
    assert p["moves"] == {"LOSS:M": {"WIN": 1}, "LOSS:unfav": {"LOSS:unfav": 1}, "WIN": {"LOSS:M": 1, "WIN": 1}}
    s = la.arm_summary(base)
    assert (s["W"], s["L"], s["loss_lever_counts"]) == (50.0, 50.0, {"M": 1, "unfav": 1})


def test_compare_cli(arms, tmp_path, capsys):
    specs = []
    for arm, (_, games) in arms.items():
        p = tmp_path / f"{arm}.json"
        p.write_text(__import__("json").dumps({"games": games}))
        specs.append(f"cell:{arm}:1={p}")
    out = tmp_path / "c.json"
    assert la.main(["compare", *specs, "--json", str(out)]) == 0
    rec = __import__("json").loads(out.read_text())["cell"]
    assert set(rec["vs_base"]) == {"rlphys", "nophys"}
    assert rec["vs_base"]["rlphys"]["pairs"] == len(MELEE_SEEDS)
    assert "rlphys - base" in capsys.readouterr().out
