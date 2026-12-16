"""tools/analysis/engage_value.py: scripted go-round arms vs a (random-weight) checkpoint."""
from __future__ import annotations

import dataclasses
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from megamek_gym.agent import SpatialHierarchicalAgent
from megamek_gym.config import MegaMekConfig
from megamek_gym.sim.env import MegaMekSimEnv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools/analysis"))
spec = importlib.util.spec_from_file_location("engage_value", ROOT / "tools/analysis/engage_value.py")
ev = importlib.util.module_from_spec(spec)
sys.modules["engage_value"] = ev  # dataclasses and spawned workers resolve the module by name
spec.loader.exec_module(ev)

DOWNTOWN = "Map Set 6/16x17 City (Downtown)"


def _cfg(**kw):
    base = dict(backend="sim", randomize_start=True, max_game_rounds=6,
                rl_unit="Hunchback HBK-4G", opponent_unit=["Hunchback HBK-4G"], board=DOWNTOWN,
                reward_mode="expected", gamma=0.9)
    base.update(kw)
    return MegaMekConfig(**base)


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory):
    cfg = _cfg()
    torch.manual_seed(0)
    agent = SpatialHierarchicalAgent(board_h=cfg.resolved_board_height, board_w=cfg.resolved_board_width)
    path = tmp_path_factory.mktemp("ckpt") / "latest.pt"
    torch.save({"model": agent.state_dict(), "config": dataclasses.asdict(cfg), "global_step": 0}, path)
    return path


@pytest.fixture(scope="module")
def env():
    e = MegaMekSimEnv(config=_cfg(max_game_rounds=12))
    yield e
    e.close()


def test_parse_arms_and_starts():
    assert ev.parse_arm("policy") == ev.Arm("policy", "policy", 1)
    assert ev.parse_arm("walk:3") == ev.Arm("walk:3", "walk", 3)
    assert ev.parse_arm("hybrid").needs_agent and not ev.parse_arm("walk").needs_agent
    for bad in ("stroll", "policy:2", "walk:0"):
        with pytest.raises(ValueError):
            ev.parse_arm(bad)
    assert ev.parse_starts(None) is None and ev.parse_starts(["all"]) is None
    assert ev.parse_starts(["culdesac"]) == ev.START_PRESETS["culdesac"]
    assert ev.parse_starts(["3,4", "pocket"]) == [(3, 4)] + ev.START_PRESETS["pocket"]


def test_street_map_is_a_walkable_metric(env):
    env.reset(seed=1000)
    game = env._game
    board = game.board
    start = (game.rl_unit.x, game.rl_unit.y)
    street = ev.StreetMap(game.rl_unit.template, board, start)
    assert start in street.nodes and not any(board.has_building(*h) for h in street.nodes)
    target = (10, 12)  # the cul-de-sac
    d = street.distances_to(target)
    assert d[target] == 0 and d[start] >= board.hex_distance(*start, *target)
    for h, k in d.items():
        assert k >= board.hex_distance(*h, *target)  # walls only ever lengthen the way
        if k:  # every hex has a neighbour one step nearer: the distance is a path
            assert any(d.get(nb) == k - 1 for nb in board.neighbors(*h))
    # the cul-de-sac is only open to the south: reaching it from the north edge is a detour
    assert d[start] > board.hex_distance(*start, *target)
    assert street.distances_to(target) is d  # cached


def test_walk_action_is_legal_and_closes_by_street_distance(env):
    obs, info = env.reset(seed=1001)
    game = env._game
    street = ev.StreetMap(game.rl_unit.template, game.board, (game.rl_unit.x, game.rl_unit.y))
    for _ in range(4):
        enemy = game.opp_units[0]
        dist = street.distances_to((enemy.x, enemy.y))
        action = ev.walk_action(env, street)
        hx, hy = int(action[0]) % env.board_width, int(action[0]) // env.board_width
        assert (hx, hy, int(action[1])) in env._hex_move_lookup
        legal = {(k[0], k[1]) for k in env._hex_move_lookup}
        assert dist[(hx, hy)] == min(dist[h] for h in legal if h in dist)
        assert dist[(hx, hy)] <= dist[(game.rl_unit.x, game.rl_unit.y)]
        # min_range keeps the destination that far from the enemy when it can
        far = ev.walk_action(env, street, min_range=4)
        fx, fy = int(far[0]) % env.board_width, int(far[0]) // env.board_width
        if any(game.board.hex_distance(h[0], h[1], enemy.x, enemy.y) >= 4 for h in legal):
            assert game.board.hex_distance(fx, fy, enemy.x, enemy.y) >= 4
        obs, _, term, trunc, info = env.step(action)
        if term or trunc:
            break


def test_restrict_opp_start_pins_the_opponent_only(env):
    e = MegaMekSimEnv(config=_cfg())
    ev.restrict_opp_start(e, (10, 15))
    rl_starts = set()
    for seed in range(5):
        e.reset(seed=seed)
        assert e._game.deploy_hexes[1] == (10, 15)
        rl_starts.add((e._game.rl_unit.x, e._game.rl_unit.y))
    assert len(rl_starts) > 1
    # the RL unit starts where it would in the unpinned game of the same seed
    env.reset(seed=3)
    e.reset(seed=3)
    assert (e._game.rl_unit.x, e._game.rl_unit.y) == (env._game.rl_unit.x, env._game.rl_unit.y)
    with pytest.raises(ValueError):  # a sealed-pocket hex is not in the Hunchback's zone
        ev.restrict_opp_start(MegaMekSimEnv(config=_cfg()), (1, 15))
    with pytest.raises(ValueError):
        ev.restrict_opp_start(MegaMekSimEnv(config=_cfg(randomize_start=False)), (10, 15))


class _Stub:
    """A game the Driver can read: an enemy that never moves and switchable line of sight."""

    def __init__(self, los):
        unit = type("U", (), {"x": 5, "y": 5})
        self.rl_unit, self.opp_units = unit(), [unit()]
        self.board = self.los_table = None


def test_standoff_reads_the_firing_phase_line(monkeypatch):
    """The standoff test reads ``firing.unit_los`` on the live units (their current heights:
    a prone or submerged unit), not the standing-height table."""
    from megamek_gym.sim import firing
    d = _driver("hybrid", monkeypatch, [False])
    seen = []
    monkeypatch.setattr(firing, "unit_los",
                        lambda a, b, board, table: seen.append((a, b, board, table)) or (True, 0, False))
    d.static = 5
    assert d.standoff() is False
    g = d.env._game
    assert seen == [(g.rl_unit, g.opp_units[0], g.board, g.los_table)]


def _driver(kind, monkeypatch, los):
    from megamek_gym.sim import firing
    env = type("E", (), {"_game": _Stub(los)})()
    monkeypatch.setattr(firing, "unit_los", lambda *a: (los[0], 0, False))
    monkeypatch.setattr(ev, "walk_action", lambda *a, **k: "script")
    monkeypatch.setattr(ev, "select_action_greedy", lambda *a, **k: "policy")
    return ev.Driver(ev.parse_arm(kind), env, None, None, stall_rounds=2)


def test_driver_hands_decisions_to_the_script_only_in_a_standoff(monkeypatch):
    info = {"round": 1, "action_mask": {}}
    los = [False]
    d = _driver("hybrid", monkeypatch, los)
    # the enemy must be seen in the same hex on 2 further decisions before the script acts
    assert [d.act(None, info) for _ in range(4)] == ["policy", "policy", "script", "script"]
    los[0] = True   # line of sight: the policy fights
    assert d.act(None, info) == "policy"
    los[0] = False  # lost it again, enemy still parked: back to the script
    assert d.act(None, info) == "script"
    d.env._game.opp_units[0].x = 6  # the enemy moved: no standoff
    assert d.act(None, info) == "policy"
    assert d.script_steps == 3 and d.first_script_round == 1
    assert d.standoff_decisions == 0  # no street map in this stub: nothing is recorded

    los = [False]
    d = _driver("latch", monkeypatch, los)
    assert [d.act(None, info) for _ in range(3)] == ["policy", "policy", "script"]
    los[0] = True   # latched: the script keeps the game
    assert d.act(None, info) == "script"

    d = _driver("walk", monkeypatch, [True])
    assert d.act(None, info) == "script"
    d = _driver("policy", monkeypatch, [False])
    assert [d.act(None, info) for _ in range(5)] == ["policy"] * 5 and d.script_steps == 0


def test_returns_and_break_even():
    draw = {"rewards": [0.0] * 9 + [-0.5], "outcome": "DRAW"}
    win = {"rewards": [0.1, 0.2, 1.0], "outcome": "WIN"}
    s, t, g = ev.game_terms(draw, 0.9)
    assert s == pytest.approx(-0.5 * 0.9 ** 9) and t == pytest.approx((1 - 0.9 ** 10) / 0.1)
    assert g == pytest.approx(0.9 ** 9)
    s, t, g = ev.game_terms(win, 1.0)
    assert (s, t, g) == (pytest.approx(1.3), 3.0, 0.0)
    # arm: short games worth -0.2; baseline: 10-round draws worth -0.5 * g at draw penalty 0.5
    base = list(ev.game_terms(draw, 0.9))
    arm = [-0.3, 3.0, 0.0]
    be = ev.break_even(arm, base, 0.5)
    c, d = be["time_cost"], be["draw_penalty"]
    assert be["gap"] == pytest.approx(base[0] + 0.3) and c > 0 and d > 0.5
    # at the break-even values the two returns are equal: S - c*T + (d0 - d)*G
    assert arm[0] - c * arm[1] == pytest.approx(base[0] - c * base[1])
    assert arm[0] + (0.5 - d) * arm[2] == pytest.approx(base[0] + (0.5 - d) * base[2])
    assert ev.break_even([0.2, 3.0, 0.0], base, 0.5) == dict(gap=pytest.approx(base[0] - 0.2),
                                                           time_cost=0.0, draw_penalty=0.5)
    # an arm that is longer and draws more can never be bought by either lever
    none = ev.break_even([-1.0, 9.0, 0.9], base, 0.5)
    assert none["time_cost"] is None and none["draw_penalty"] is None


def test_time_cost_term_matches_the_env_reward(ckpt):
    """S - c*T is what the env pays when the same game is played with time_cost c."""
    games = {}
    for c in (0.0, 0.1):
        e = MegaMekSimEnv(config=_cfg(time_cost=c))
        games[c] = ev.play_game(e, None, ev.parse_arm("walk"), seed=1002)
    s0, t0, _ = ev.game_terms(games[0.0], 0.9)
    s1, _, _ = ev.game_terms(games[0.1], 0.9)
    assert games[0.0]["rounds"] == games[0.1]["rounds"]
    assert s1 == pytest.approx(s0 - 0.1 * t0, abs=1e-4)


def test_run_pairs_arms_on_seeds_and_is_reproducible(ckpt):
    arms = ["policy", "walk", "hybrid"]
    cfg, games = ev.run(str(ckpt), arms, [(10, 15), (12, 16)], games_per_start=2, seed_base=1000,
                        stall_rounds=1)
    assert cfg.rl_unit == "Hunchback HBK-4G" and len(games) == 3 * 2 * 2
    by_arm = {a: [g for g in games if g["arm"] == a] for a in arms}
    for a in arms:
        assert [(tuple(g["opp_start"]), g["seed"]) for g in by_arm[a]] == [
            ((10, 15), 1000), ((10, 15), 1001), ((12, 16), 1000), ((12, 16), 1001)]
        # same seed and start hex in every arm: the RL unit deploys in the same hex too
        assert [g["rl_start"] for g in by_arm[a]] == [g["rl_start"] for g in by_arm["policy"]]
    for g in games:
        assert g["outcome"] in {"WIN", "LOSS", "DRAW"} and len(g["rewards"]) == g["rounds"] <= 6
        assert sum(g["components"].values()) == pytest.approx(sum(g["rewards"]), abs=1e-3)
    assert all(g["script_steps"] == 0 for g in by_arm["policy"])
    assert all(g["script_steps"] == g["rounds"] and g["first_script_round"] == 1 for g in by_arm["walk"])
    assert all(g["script_steps"] <= g["rounds"] for g in by_arm["hybrid"])
    for g in games:
        assert 0 <= g["standoff_closing"] <= g["standoff_decisions"] <= g["rounds"]
        assert g["street_min"] is not None and g["street_min"] >= 1
        assert (g["first_standoff_round"] is None) == (g["standoff_decisions"] == 0)
        if g["standoff_decisions"]:
            assert g["street_at_standoff"] >= g["street_min"]
    # stall_rounds=1 and a cul-de-sac start: the walker is out of sight of a parked enemy at
    # some decision, and every one of its standoff decisions steps nearer
    walk_so = [g for g in by_arm["walk"] if g["standoff_decisions"]]
    assert walk_so and all(g["standoff_closing"] == g["standoff_decisions"] for g in walk_so)
    # until its first standoff the hybrid's game is the policy's: both reach it in the same round
    assert [g["first_standoff_round"] for g in by_arm["hybrid"]] == [
        g["first_standoff_round"] for g in by_arm["policy"]]
    _, again = ev.run(str(ckpt), arms, [(10, 15), (12, 16)], games_per_start=2, seed_base=1000,
                      stall_rounds=1, workers=2)
    assert again == games  # worker processes change nothing

    s = ev.summarize(games, arms, cfg)
    assert s["baseline"] == "policy" and s["gammas"] == [0.9, 0.99, 1.0] and s["draw_penalty"] == 0.5
    for a in arms:
        r = s["arms"][a]
        assert r["games"] == 4 and r["wins"] + r["losses"] + r["draws"] == 4
        assert sum(sum(c) for c in r["by_opp_start"].values()) == 4
        assert r["returns"]["1.0"]["mean"] == pytest.approx(np.mean([sum(g["rewards"]) for g in by_arm[a]]))
    so = s["arms"]["walk"]["standoff"]
    assert so["games"] == len(walk_so) and so["closing_rate"] == 1.0
    assert so["wins"] + so["losses"] + so["draws"] == so["games"]
    assert "vs_baseline" not in s["arms"]["policy"] and s["arms"]["walk"]["vs_baseline"]["pairs"] == 4
    assert set(s["arms"]["walk"]["break_even"]) == {"0.9", "0.99", "1.0"}
    text = ev.format_summary(s)
    assert "vs policy" in text and "time_cost*" in text and "standoffs (" in text


def test_walk_only_needs_no_checkpoint_and_cli(ckpt, tmp_path, capsys):
    cfg_path = tmp_path / "cfg.yaml"
    _cfg().save(str(cfg_path))
    _, games = ev.run(None, ["walk", "walk:2"], None, games_per_start=2, config_path=str(cfg_path))
    assert len(games) == 4 and {g["arm"] for g in games} == {"walk", "walk:2"}
    with pytest.raises(ValueError):
        ev.run(None, ["policy"], None, games_per_start=1, config_path=str(cfg_path))
    out = tmp_path / "e.json"
    assert ev.main(["--checkpoint", str(ckpt), "--arms", "policy", "latch", "--opp-starts", "all",
                    "--games-per-start", "2", "--seed-base", "5", "--out", str(out)]) == 0
    text = capsys.readouterr().out
    assert "random deployment, 2 games per arm" in text and "latch" in text
    rec = json.loads(out.read_text())
    assert rec["opp_starts"] is None and len(rec["games"]) == 4 and rec["summary"]["baseline"] == "policy"


DESERT = "Map Set 3/16x17 Desert Mountain 2"


@pytest.fixture(scope="module")
def desert_ckpt(tmp_path_factory):
    cfg = _cfg(board=DESERT, rl_unit="UrbanMech UM-R60", opponent_unit=["UrbanMech UM-R60"],
               max_game_rounds=10)
    torch.manual_seed(1)
    agent = SpatialHierarchicalAgent(board_h=cfg.resolved_board_height, board_w=cfg.resolved_board_width)
    path = tmp_path_factory.mktemp("ckpt_desert") / "latest.pt"
    torch.save({"model": agent.state_dict(), "config": dataclasses.asdict(cfg), "global_step": 0}, path)
    return path


def test_skip_unstalled_copies_exactly_the_games_it_would_play(desert_ckpt):
    """Desert: a hybrid / latch game whose baseline game never reached a standoff is the baseline
    game; --skip-unstalled copies it, and the copy equals the replayed game."""
    arms = ["policy", "hybrid", "latch:2"]
    # seeds 2016-2023: 2020 and 2023 never stall (seed base 2000 until the 2026-12-16
    # upstream-port integration, where every game of 2000-2007 stalled)
    kw = dict(games_per_start=8, seed_base=2016, stall_rounds=1)
    cfg, played = ev.run(str(desert_ckpt), arms, None, **kw)
    _, skipped = ev.run(str(desert_ckpt), arms, None, skip_unstalled=True, **kw)
    assert cfg.board == DESERT and len(played) == len(skipped) == 3 * 8
    base = {g["seed"]: g for g in played if g["arm"] == "policy"}
    stalled = {s for s, g in base.items() if g["standoff_decisions"]}
    assert stalled and len(stalled) < len(base)  # both kinds of game occur in this sample
    for p, k in zip(played, skipped):
        assert (p["arm"], p["seed"]) == (k["arm"], k["seed"])
        copied = k.pop("copied", False)
        assert copied == (k["arm"] != "policy" and k["seed"] not in stalled)
        assert k == p  # copied or replayed, the record is the game the arm plays
    with pytest.raises(ValueError):
        ev.run(str(desert_ckpt), ["hybrid", "policy"], None, skip_unstalled=True, **kw)

    # the standoff subset: only the baseline's stalled games, every arm on the same keys
    s = ev.summarize(skipped, arms, cfg)
    sub = s["standoff_subset"]
    for a in arms:
        assert sub["arms"][a]["games"] == len(stalled)
        if a != "policy":
            assert sub["arms"][a]["vs_baseline"]["pairs"] == len(stalled)
    assert sum(sub["baseline_standoff_hexes"].values()) == len(stalled)
    for g in base.values():
        if g["standoff_decisions"]:
            (rx, ry), (ox, oy) = g["standoff_hexes"]
            assert g["street_at_standoff"] is None or g["street_at_standoff"] >= 1
            assert (rx, ry) != (ox, oy)
        else:
            assert g["standoff_hexes"] is None
    assert "standoff_subset" not in sub  # one level only
    assert "=== standoff subset" in ev.format_summary(s)
