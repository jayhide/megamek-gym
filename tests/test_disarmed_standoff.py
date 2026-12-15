"""tools/analysis/disarmed_standoff.py: hooks change nothing, the close arm's move is legal, the
stretch / spacing reading on hand-made records."""
from __future__ import annotations

import dataclasses
import importlib.util
from pathlib import Path

import pytest
import torch

from megamek_gym.agent import SpatialHierarchicalAgent
from megamek_gym.config import MegaMekConfig

ROOT = Path(__file__).resolve().parents[1]


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ds = _load("disarmed_standoff", "tools/analysis/disarmed_standoff.py")


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory):
    cfg = MegaMekConfig(backend="sim", rl_unit="UrbanMech UM-R60", opponent_unit="UrbanMech UM-R60",
                        max_game_rounds=6, randomize_start=True)
    torch.manual_seed(0)
    agent = SpatialHierarchicalAgent(board_h=cfg.resolved_board_height, board_w=cfg.resolved_board_width)
    path = tmp_path_factory.mktemp("ckpt") / "latest.pt"
    torch.save({"model": agent.state_dict(), "config": dataclasses.asdict(cfg), "global_step": 0}, path)
    return path


def test_hooks_record_only_and_are_restored(ckpt):
    from megamek_gym.sim.game import Game
    before = (Game._move_all_opponents, Game._resolve_firing)
    seeds = [1, 2, 3]
    _, plain = ds.run(str(ckpt), seeds, "base", cap=8, instrument=False)
    _, rec = ds.run(str(ckpt), seeds, "base", cap=8)
    assert (Game._move_all_opponents, Game._resolve_firing) == before
    assert "_move_all_opponents" not in vars(Game) or before[0] is vars(Game)["_move_all_opponents"]
    assert [(g["outcome"], g["rounds"]) for g in plain] == [(g["outcome"], g["rounds"]) for g in rec]
    r = rec[0]["series"][0]
    for k in ("rl_first", "rl_min_d", "rl_kick_avail", "d", "sees", "reach", "dmg", "rl_end_d"):
        assert k in r


def test_close_action_is_legal_and_kicks_when_it_can(ckpt):
    import megamek_gym.sim.env as sim_env
    from megamek_gym.agent import load_config_from_checkpoint
    from megamek_gym.sim.melee import can_kick
    cfg = MegaMekConfig.from_saved(load_config_from_checkpoint(str(ckpt)))
    env = sim_env.MegaMekSimEnv(config=cfg)
    _, info = env.reset(seed=5)
    game = env._game
    rl, opp = game.rl_unit, game.opp_units[0]
    keys = list(env._hex_move_lookup.keys())
    a = ds.close_action(game, keys, env.board_width)
    assert info["action_mask"]["facing_mask"][a[0], a[1]]
    # move the enemy next to a reachable hex: some placement must kick, and the arm takes one
    x, y, _ = next(k for k in keys if (k[0], k[1]) != (rl.x, rl.y))
    opp.x, opp.y = next((nx, ny) for nx in range(x - 1, x + 2) for ny in range(y - 1, y + 2)
                        if 0 <= nx < env.board_width and 0 <= ny < env.board_height
                        and game.board.hex_distance(x, y, nx, ny) == 1 and (nx, ny) != (rl.x, rl.y))
    dmin, avail, legal = ds.kick_placements(game, True, keys)
    assert dmin <= 1
    if avail:
        a = ds.close_action(game, keys, env.board_width)
        assert (a[0] % env.board_width, a[0] // env.board_width, a[1]) in legal
    for lx, ly, lf in legal:
        c = game.clone(0)
        c.rl_unit.x, c.rl_unit.y, c.rl_unit.facing, c.rl_unit.prone = lx, ly, lf, False
        assert can_kick(c.rl_unit, c.opp_units[0], c.board)
    assert (rl.x, rl.y) == (game.rl_unit.x, game.rl_unit.y)   # the live game untouched
    assert avail == bool(legal) and (dmin > 1 or not avail or legal)
    env.close()


def _r(r, d, reach=(3, 3), dmg=(0, 0), sees=(True, True), **kw):
    base = {"r": r, "d": d, "reach": list(reach), "dmg": list(dmg), "sees": list(sees),
            "rl_first": True, "rl_min_d": 1, "rl_kick_avail": True, "rl_end_d": d,
            "opp_min_d": 2, "opp_end_d": d, "pos": [[0, 0, 0], [0, 4, 0]]}
    base.update(kw)
    return base


def test_stretch_and_spacing():
    series = [_r(r, 2, dmg=(5, 0)) for r in range(1, 25)] + [_r(r, 5) for r in range(25, 41)]
    g = {"seed": 1, "outcome": "DRAW", "rounds": 40, "series": series}
    st = ds.standoff_stretch(g, 40)
    assert [r["r"] for r in st] == list(range(25, 41))
    sp = ds.spacing(st)
    assert sp["rounds"] == 16 and sp["rl_could"] == 16 and sp["rl_did"] == 0 and sp["opp_could"] == 0
    # damage in the last ten rounds, out of sight at the cap, or decided: not a standoff
    assert ds.standoff_stretch({**g, "series": series[:-1] + [_r(40, 5, sees=(False, False))]}, 40) is None
    assert ds.standoff_stretch({**g, "series": series[:-3] + [_r(38, 5, dmg=(0, 6)), _r(39, 5), _r(40, 5)]},
                               40) is None
    assert ds.standoff_stretch({**g, "outcome": "WIN", "rounds": 39}, 40) is None
    # a usable weapon reaching the distance breaks the stretch
    s2 = series[:-5] + [_r(36, 3, reach=(3, 0))] + [_r(r, 5) for r in range(37, 41)]
    assert [r["r"] for r in ds.standoff_stretch({**g, "series": s2}, 40)] == [37, 38, 39, 40]
