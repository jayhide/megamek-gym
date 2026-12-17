"""tools/analysis/obs_los_gap.py: record-only, the table / rule comparison per destination,
causes, the at-fire reading and the report."""
from __future__ import annotations

import dataclasses
import gzip
import importlib.util
import json
from pathlib import Path

import torch

from megamek_gym.agent import SpatialHierarchicalAgent
from megamek_gym.config import MegaMekConfig
from megamek_gym.sim import firing
from megamek_gym.sim.env import MegaMekSimEnv

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("obs_los_gap", ROOT / "tools/analysis/obs_los_gap.py")
olg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(olg)

BF2 = "Map Set 6/16x17 BattleForce 2"
WOODLAND = "Map Set 6/16x17 Woodland"


def _cfg(board, rounds=6):
    return MegaMekConfig(backend="sim", board=board, max_game_rounds=rounds, randomize_start=True,
                         enemy_reach_channels=True, rl_unit="Jenner JR7-D", opponent_unit="Jenner JR7-D")


def _game(board, seed=3):
    env = MegaMekSimEnv(config=_cfg(board))
    env.reset(seed=seed)
    return env, env._game


def _chosen(game):
    m = game._cached_rl_moves[0]
    return m["dest_x"], m["dest_y"]


def test_standing_on_dry_ground_reads_the_table():
    env, game = _game(WOODLAND)
    assert not game.rl_unit.prone and not game.opp_units[0].prone
    d = olg.decision_reading(game, _chosen(game), reach_on=True)
    assert d["n_dest"] > 0 and d["n_cand"] == d["n_dest"]
    # obs_divided_java (the default): on dry ground the observation is the rule's
    assert d["diff"] == {} and d["chosen"] == {} and d["cur"] is None and d["reach_diff"] == {}
    # the legacy observation (either side's cover on a divided line, where the rule takes the
    # side Java takes): seed 3, 7 destinations, offensive cover
    game.obs_divided_java = False
    d = olg.decision_reading(game, _chosen(game), reach_on=True)
    assert {f: dict(c) for f, c in d["diff"].items()} == {"off_cover": {"divided line": 7}}
    assert d["chosen"] == {} and d["cur"] is None and d["reach_diff"] == {}
    env.close()


def test_prone_enemy_differences_are_the_rule_and_named():
    env, game = _game(WOODLAND)
    e = game.opp_units[0]
    e.prone = True
    d = olg.decision_reading(game, _chosen(game), reach_on=True)
    board, table = game.board, game.obs_los_table
    dests = {(m["dest_x"], m["dest_y"]) for m in game._cached_rl_moves}
    want = sum(1 for (x, y) in dests
               if table.has_los(x, y, e.x, e.y) != firing.unit_los(olg.self_at(game, x, y), e, board, table)[0])
    got = sum((d["diff"].get("los") or {}).values())
    assert got == want
    for f, cs in d["diff"].items():
        assert set(cs) == {"enemy prone"}, f
    # a prone target has no partial cover in the rule: every table cover enemy-ward is a difference
    off = sum(1 for (x, y) in dests if table.has_partial_cover(x, y, e.x, e.y))
    assert sum((d["diff"].get("off_cover") or {}).values()) == off
    env.close()


def test_seeded_error_control(monkeypatch):
    """The rule replaced by the table: nothing differs, also with a prone enemy."""
    env, game = _game(WOODLAND)
    game.opp_units[0].prone = True
    monkeypatch.setattr(firing, "unit_los", lambda a, t, b, tab: (tab.has_los(a.x, a.y, t.x, t.y),
                                                                  0, tab.has_partial_cover(a.x, a.y, t.x, t.y)))
    monkeypatch.setattr(firing, "target_has_partial_cover",
                        lambda a, t, b, tab: tab.has_partial_cover(a.x, a.y, t.x, t.y))
    d = olg.decision_reading(game, _chosen(game), reach_on=False)
    assert d["diff"] == {} and d["cur"] is None
    env.close()


def test_depth_one_water_cover_is_counted_as_water():
    """BattleForce 2: a mek standing in depth-1 water has partial cover in the rule (Java's water
    cover), not in the table: every such destination with no table cover is a water difference."""
    found = False
    for seed in range(1, 40):
        env, game = _game(BF2, seed)
        e = game.opp_units[0]
        if e.prone or game.board.water_depth(e.x, e.y) > 0:
            env.close()
            continue
        board, table = game.board, game.obs_los_table
        dests = {(m["dest_x"], m["dest_y"]) for m in game._cached_rl_moves}
        wet = [(x, y) for (x, y) in dests if board.water_depth(x, y) == 1 and board._bridge_cf[x][y] <= 0
               and (x, y) != (game.rl_unit.x, game.rl_unit.y)]
        if not wet:
            env.close()
            continue
        d = olg.decision_reading(game, _chosen(game), reach_on=False)
        want = sum(1 for (x, y) in wet if not table.has_partial_cover(e.x, e.y, x, y))
        assert (d["diff"].get("def_cover") or {}).get("water", 0) >= want > 0
        found = True
        env.close()
        break
    assert found


def test_fire_reading_on_a_prone_snapshot():
    env, game = _game(WOODLAND)
    rl, e = game.rl_unit, game.opp_units[0]
    snap = [{"x": rl.x, "y": rl.y, "prone": True}, {"x": e.x, "y": e.y, "prone": False}]
    game.round_log.append({"round": 9, "phase_snapshots": {"post_movement": snap}})
    f = olg.fire_reading(game)
    table = game.los_table
    a = olg._ghost(rl.x, rl.y, True, 0)
    want = table.has_los(rl.x, rl.y, e.x, e.y) != firing.unit_los(a, e, game.board, table)[0]
    assert ("rl_sees" in f) == want and f.get("rl_sees") in (None, "self prone")
    game.round_log.pop()
    env.close()


def _random_ckpt(tmp_path, board):
    from megamek_gym.observation import board_channels_for_jump_mode
    cfg = _cfg(board)
    cfg.hidden_size = 64
    n_ch = board_channels_for_jump_mode(cfg.jump_mode, cfg.princess_reply_channels, cfg.enemy_reach_channels)
    torch.manual_seed(0)
    agent = SpatialHierarchicalAgent(board_h=cfg.resolved_board_height, board_w=cfg.resolved_board_width,
                                     cnn_channels=n_ch, hidden_size=64)
    d = tmp_path / "runs" / "cnn-mir-jenner-bf2-sbT__9401__20261206_000000" / "checkpoints"
    d.mkdir(parents=True)
    path = d / "latest.pt"
    torch.save({"model": agent.state_dict(), "config": dataclasses.asdict(cfg), "global_step": 0}, path)
    return path


def test_record_only_and_report(tmp_path, capsys):
    path = _random_ckpt(tmp_path, BF2)
    seeds = [1, 2, 3]
    _, plain = olg.run(str(path), seeds, instrument=False)
    _, inst = olg.run(str(path), seeds)
    for a, b in zip(plain, inst):
        assert (a["actions"], a["outcome"], a["rounds"]) == (b["actions"], b["outcome"], b["rounds"])
    assert sum(len(g["decisions"]) for g in inst) > 0 and sum(len(g["fires"]) for g in inst) > 0
    out = tmp_path / "rec.json.gz"
    assert olg.main(["run", "--checkpoint", str(path), "--num-games", "2", "--out", str(out)]) == 0
    rec = json.loads(gzip.decompress(out.read_bytes()))
    assert [g["seed"] for g in rec["games"]] == [1, 2] and rec["games"][0]["actions"] == inst[0]["actions"]
    capsys.readouterr()
    assert olg.main(["report", str(out)]) == 0
    txt = capsys.readouterr().out
    assert "| bf2 | 2 |" in txt and "| jenner | bf2 |" in txt


def test_verdict_rule():
    A = {"decisions": 100, "fires": 100, "chosen": {"los": {"water": 0}}, "fire": {"either": {}}}
    assert olg.verdict(A) == "no arm"
    A["chosen"]["los"] = {"water": 2}
    assert olg.verdict(A) == "between"
    A["fire"]["either"] = {"self prone": 3}
    assert olg.verdict(A) == "worth an arm"
