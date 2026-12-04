"""tools/analysis/mirror_draw_diagnosis.py: replay-and-classify on a random-agent checkpoint."""
from __future__ import annotations

import dataclasses
import importlib.util
import json
from pathlib import Path

import pytest
import torch

from megamek_gym.agent import SpatialHierarchicalAgent
from megamek_gym.config import MegaMekConfig

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("mirror_draw_diagnosis", ROOT / "tools/analysis/mirror_draw_diagnosis.py")
mdd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mdd)

KINDS = {"WIN", "LOSS", "DRAW never-met", "DRAW one-sided", "DRAW stalled"}


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory):
    cfg = MegaMekConfig(backend="sim", max_game_rounds=3, use_cnn=True, randomize_start=True)
    torch.manual_seed(0)
    agent = SpatialHierarchicalAgent(board_h=cfg.resolved_board_height, board_w=cfg.resolved_board_width)
    path = tmp_path_factory.mktemp("ckpt") / "latest.pt"
    torch.save({"model": agent.state_dict(), "config": dataclasses.asdict(cfg), "global_step": 0}, path)
    return path


def test_games_are_classified_and_reproducible(ckpt):
    cfg, games = mdd.run(str(ckpt), num_games=3, seed_base=7)
    assert cfg.max_game_rounds == 3 and [g["seed"] for g in games] == [7, 8, 9]
    for g in games:
        assert g["kind"] in KINDS and g["outcome"] in {"WIN", "LOSS", "DRAW"}
        assert 1 <= g["rounds"] <= 3 and g["rl_dmg"] >= 0 and g["opp_dmg"] >= 0
        assert 0 <= g["rl_bldg_frac"] <= 1 and g["dist_min"] is not None and g["dist_min"] >= 0
        assert 0 <= g["los_frac"] <= 1 and 0 <= g["rl_static_frac"] <= 1 and 0 <= g["opp_static_frac"] <= 1
        assert len(g["rl_start"]) == 2 and len(g["opp_start"]) == 2 and g["rl_start"] != g["opp_start"]
        assert len(g["rl_end"]) == 2 and len(g["opp_end"]) == 2
        assert g["rl_ammo_left"] >= 0 and g["opp_ammo_left"] >= 0
        for side in ("rl", "opp"):
            r = g[f"{side}_crippled_round"]
            assert r is None or 1 <= r <= g["rounds"]
            assert isinstance(g[f"{side}_crippled_no_weapon"], bool)
        assert g["rl_phys_dmg"] >= 0 and g["opp_phys_dmg"] >= 0
        # weapon + physical damage dealt is damage the other unit lost (falls etc. come on top)
        assert g["rl_hp_lost"] >= g["opp_dmg"] + g["opp_phys_dmg"]
        assert g["opp_hp_lost"] >= g["rl_dmg"] + g["rl_phys_dmg"]
        if g["outcome"] == "DRAW":
            assert g["kind"].startswith("DRAW ")
            if g["rl_dmg"] == 0 and g["opp_dmg"] == 0:
                assert g["kind"] == "DRAW never-met"
    # same seed, same game: the per-game record is a deterministic function of the env seed
    _, again = mdd.run(str(ckpt), num_games=1, seed_base=8)
    assert again[0] == games[1]


def test_summary_and_cli(ckpt, tmp_path, capsys):
    _, games = mdd.run(str(ckpt), num_games=2, seed_base=1)
    s = mdd.summarize(games)
    assert s["games"] == 2 and sum(s["kinds"].values()) == 2
    assert set(s) >= {"all", "draws", "decided", "draw_seeds", "loss_seeds", "win_seeds"}
    for lead in ("1", "3"):
        w = s["opp_crippled_before_end"][lead]
        assert sum(w["sim_outcomes"]) == w["games"] <= 2 and w["no_weapon"] <= w["games"]
    by_start = s["draws_by_opp_start"]
    assert sum(n for _, n in by_start.values()) == 2
    assert sum(d for d, _ in by_start.values()) == sum(g["outcome"] == "DRAW" for g in games)
    out = tmp_path / "d.json"
    assert mdd.main(["--checkpoint", str(ckpt), "--num-games", "2", "--seed-base", "1", "--out", str(out)]) == 0
    text = capsys.readouterr().out
    assert "2 games" in text and "outcomes:" in text
    rec = json.loads(out.read_text())
    assert rec["summary"]["games"] == 2 and len(rec["games"]) == 2 and rec["games"][0]["seed"] == 1


def test_physical_damage_is_counted_apart_from_weapon_fire(ckpt):
    """rl_dmg / opp_dmg are the firing phase only; kicks and punches have their own fields
    and count toward "did the units meet"."""
    cfg = MegaMekConfig(backend="sim", max_game_rounds=2, use_cnn=True, randomize_start=True,
                        rl_unit="Hunchback HBK-4G", opponent_unit=["Hunchback HBK-4G"],
                        board="Map Set 6/16x17 City (Downtown)",
                        # seed 3 deploys the opponent on a cul-de-sac start, which the
                        # default zone no longer contains (2026-11-25)
                        exclude_passive_opponent_starts=False)
    env = mdd.MegaMekSimEnv(config=cfg)
    obs, info = env.reset(seed=3)
    done = False
    while not done:  # stand still: across Downtown nobody sees anybody in two rounds
        rl = env._game.rl_unit
        obs, _, term, trunc, info = env.step([rl.y * env.board_width + rl.x, rl.facing])
        done = term or trunc
    game = env._game
    base = mdd.analyze_game(game, "DRAW")
    assert base["kind"] == "DRAW never-met" and base["first_dmg"] is None
    assert base["rl_dmg"] == base["opp_dmg"] == base["rl_phys_dmg"] == base["opp_phys_dmg"] == 0
    assert base["rl_hp_lost"] == base["opp_hp_lost"] == 0
    rl_id, opp_id = game.rl_unit.entity_id, game.opp_units[0].entity_id
    game.round_log[1]["physical_results"] = [
        {"attacker": opp_id, "target": rl_id, "attack_type": "kick", "hit": True, "damage": 10},
        {"attacker": opp_id, "target": rl_id, "attack_type": "kick", "hit": False, "damage": 0}]
    g = mdd.analyze_game(game, "DRAW")
    assert g["opp_phys_dmg"] == 10 and g["rl_phys_dmg"] == 0 and g["opp_dmg"] == 0
    assert g["kind"] == "DRAW one-sided" and g["first_dmg"] == game.round_log[1]["round"]
    game.round_log[0]["physical_results"] = [
        {"attacker": rl_id, "target": opp_id, "attack_type": "double_punch", "damage": 7, "punches": []}]
    g = mdd.analyze_game(game, "DRAW")
    assert g["rl_phys_dmg"] == 7 and g["kind"] == "DRAW stalled" and g["first_dmg"] == game.round_log[0]["round"]
    s = mdd.summarize([dict(base, seed=0), dict(g, seed=1)])
    assert s["all"]["opp_phys_dmg"] == 5.0 and s["draws"]["rl_phys_dmg"] == 3.5
    env.close()


def test_firing_los_reads_the_units_as_they_stand():
    """``los_frac`` counts the firing phase's line (``firing.unit_los`` on the post-movement
    states), not the standing-height table: a prone target behind a hill, a unit submerged."""
    import warnings
    from megamek_gym.sim.env import MegaMekSimEnv
    from megamek_gym.sim.los import LosTable
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        board = MegaMekSimEnv._load_board(MegaMekConfig(board="Map Set 6/16x17 BattleForce 2",
                                                        backend="sim", megamek_dir="../megamek"))
    table = LosTable(board)

    def entry(a, b, end=None):
        s = lambda x, y, p: {"x": x, "y": y, "prone": p}  # noqa: E731
        snap = [s(*a), s(*b)]
        return {"phase_snapshots": {"post_movement": snap}, "unit_states": end or snap}

    assert table.has_los(0, 0, 1, 3)                      # standing: a line
    assert mdd.firing_los(board, table, entry((0, 0, False), (1, 3, False))) == (True, True)
    assert mdd.firing_los(board, table, entry((0, 0, False), (1, 3, True))) == (False, False)
    assert mdd.firing_los(board, table, entry((8, 8, False), (3, 13, True))) == (False, False)
    # the firing-time state counts, not the end of the round (a unit that fell in the
    # physical phase was standing when the weapons fired)
    later = [{"x": 0, "y": 0, "prone": False}, {"x": 1, "y": 3, "prone": True}]
    assert mdd.firing_los(board, table, entry((0, 0, False), (1, 3, False), later)) == (True, True)
    # no snapshot (game ended in the movement phase): the end-of-round states
    assert mdd.firing_los(board, table, {"unit_states": later}) == (False, False)


def test_round_series_follows_the_round_log(ckpt):
    """``--rounds``: one record per round, the summed series equal the game's totals."""
    _, games = mdd.run(str(ckpt), num_games=2, seed_base=7, rounds=True)
    for g in games:
        rs = g["round_series"]
        assert len(rs) == g["rounds"]
        assert sum(r["dmg"][0] for r in rs) == g["rl_dmg"] and sum(r["dmg"][1] for r in rs) == g["opp_dmg"]
        assert sum(r["phys"][0] for r in rs) == g["rl_phys_dmg"]
        assert sum(r["shots"][0] for r in rs) == g["rl_shots"]
        assert sum(r["sees"][0] for r in rs) == round(g["los_frac"] * g["rounds"])
        assert all(r["hits"][i] <= r["shots"][i] for r in rs for i in (0, 1))
        assert rs[0]["rl_static"] is False
        # usable weapons only ever shrink (destroyed / dry stays so)
        for i in (0, 1):
            assert all(set(b["ok"][i]) <= set(a["ok"][i]) for a, b in zip(rs, rs[1:]))
    _, plain = mdd.run(str(ckpt), num_games=1, seed_base=7)
    assert "round_series" not in plain[0]


def test_cap_draw_split_cli(ckpt, tmp_path):
    """tools/analysis/cap_draw_split.py on two --rounds runs of the same seeds."""
    import subprocess
    import sys
    paths = []
    for name in ("a", "b"):
        out = tmp_path / f"{name}.json"
        assert mdd.main(["--checkpoint", str(ckpt), "--num-games", "3", "--seed-base", "7",
                         "--rounds", "--out", str(out)]) == 0
        paths.append(out)
    split = tmp_path / "split.json"
    run = subprocess.run([sys.executable, str(ROOT / "tools/analysis/cap_draw_split.py"),
                          f"x:1={paths[0]}", f"x:2={paths[1]}", "--window", "2", "--out", str(split)],
                         capture_output=True, text=True, cwd=ROOT)
    assert run.returncode == 0, run.stderr
    rep = json.loads(split.read_text())
    assert rep["games_per_run"] == 3 and set(rep["runs"]) == {"x:1", "x:2"}
    caps = rep["runs"]["x:1"]["cap_draws"]
    assert rep["arms"]["x"]["cap_draws"] == caps + rep["runs"]["x:2"]["cap_draws"]
    sys.path.insert(0, str(ROOT / "tools/analysis"))
    import cap_draw_split
    g = {"round_series": [{"ok": [[0, 1], [0]]}, {"ok": [[1], [0]]}, {"ok": [[], [0]]}]}
    assert [cap_draw_split.weapons_lost(g, 0, u) for u in (1, 2, 3)] == [0, 1, 2]
    assert cap_draw_split.weapons_lost(g, 1, 3) == 0
    w = rep["rl_weapon_loss"]["x"]
    assert set(w) and all(sum(v["lost"].values()) + sum(v["kept"].values()) == 6 for v in w.values())
    # gzipped records read the same
    import gzip
    gz = tmp_path / "a.json.gz"
    gz.write_bytes(gzip.compress(paths[0].read_bytes()))
    again = subprocess.run([sys.executable, str(ROOT / "tools/analysis/cap_draw_split.py"), f"x:1={gz}"],
                           capture_output=True, text=True, cwd=ROOT)
    assert again.returncode == 0, again.stderr
    if caps:   # a same-policy, same-seed replay draws the same games
        assert rep["matched"]["x->x"]["draw"] == 1.0
