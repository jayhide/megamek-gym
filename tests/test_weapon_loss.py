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
    cfg = MegaMekConfig(backend="sim", max_game_rounds=4, randomize_start=True)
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
    rep = wl.report([f"x:1={p}"], own_cap=4, caps=[4, 6], opp_weapon="SRM 6", early=3)
    A = rep["arms"]["x"]
    assert A["games"] == 2 and A["cap_draws"] == sum(wl.outcome_at(g, 4) == "CAP" for g in games)
    assert sum(A["cap_draws_at"][4].values()) == A["cap_draws"]
    assert wl.main(["report", f"x:1={p}", "--own-cap", "4", "--caps", "4,6"]) == 0


# ---------------------------------------------------------------------------
# --opp-weapon as a list; the "early" block's labels from the weapons
# ---------------------------------------------------------------------------

HBK = ["AC/20", "Medium Laser", "Medium Laser", "Small Laser"]
PRETA = ["Snub-Nose PPC", "Light PPC"]


def test_names_label_reach():
    assert wl._names("AC/20") == ("AC/20",)
    assert wl._names("Snub-Nose PPC, Light PPC") == ("Snub-Nose PPC", "Light PPC")
    assert wl._names(["AC/10"]) == ("AC/10",)
    assert wl.weapon_label("AC/20") == "ac"                       # the key the AC/20 call always had
    assert wl.weapon_label("Snub-Nose PPC,Light PPC") == "snub-nose+light"
    assert wl.weapon_label("AC/20,Medium Laser,Small Laser") == "ac+medium+small"
    assert wl.weapon_label("Medium Laser,Medium Laser") == "medium"
    assert wl.weapon_reach("AC/20") == 9
    assert wl.weapon_reach("AC/10") == 15
    assert wl.weapon_reach("Small Laser") == 3
    assert wl.weapon_reach("Snub-Nose PPC,Light PPC") == 18
    with pytest.raises(ValueError):
        wl.weapon_reach("LRM 15")


def _round(r, opp_ok, shots, side="front", d=5, rl_ok=True, hexes=2):
    return {"r": r, "rl_first": False, "d": d, "sees": [True, True],
            "rl": {"facing": 0, "move": "walk", "hexes": hexes, "prone": False, "ok": [0, 1],
                   "weapon_ok": rl_ok},
            "opp": {"facing": 3, "move": "walk", "hexes": 2, "prone": False, "ok": opp_ok},
            "volleys": {"opp": {"side": side, "cover": False, "dist": d, "twist": 0, "flip": False,
                                "shots": shots}}}


def _game(seed, rounds, loss=None):
    return {"seed": seed, "outcome": "LOSS" if loss else "DRAW", "rounds": len(rounds), "weapon": "Snub-Nose PPC",
            "loss": loss, "rounds_fire": rounds, "round_series": [], "starts": [[0, 0], [1, 1]]}


def _games():
    """Princess's Preta fires her Snub-Nose and Light PPC; game 2 loses the RL arm to the Light PPC."""
    g1 = _game(1, [_round(1, [0, 1], [["Snub-Nose PPC", 7, True, "RA", 10], ["Light PPC", 8, False, None, 0]]),
                   _round(2, [1], [["Light PPC", 6, True, "CT", 5]], side="left", d=12)])
    loss = {"round": 2, "src": "fire", "mech": "arm", "weapon": "Light PPC", "tn": 8, "table": "front",
            "cover": False, "dist": 4, "loc": "RA", "dmg": 5, "wloc_hp_before": [0, 3], "loc_hp_before": [0, 3]}
    g2 = _game(2, [_round(1, [0, 1], [["Snub-Nose PPC", 8, True, "RA", 10]]),
                   _round(2, [0, 1], [["Light PPC", 8, True, "RA", 5]], rl_ok=False, d=4),
                   _round(3, [0, 1], [["Snub-Nose PPC", 5, True, "RA", 10]], rl_ok=False)], loss)
    for g in (g1, g2):
        g["_wloc"] = "RA"
    return [g1, g2]


def test_exposure_of_a_list_is_the_sum_of_its_weapons():
    for g in _games():
        both = wl.exposure(g, "Snub-Nose PPC,Light PPC", 40)
        one = [wl.exposure(g, n, 40) for n in PRETA]
        for k in ("shots", "hits", "loc_hits"):
            assert both[k] == one[0][k] + one[1][k]
        assert both["expected_loc_hits"] == pytest.approx(one[0]["expected_loc_hits"] + one[1]["expected_loc_hits"])
        assert sorted(both["tns"]) == sorted(one[0]["tns"] + one[1]["tns"])
        assert wl.exposure(g, ["Snub-Nose PPC", "Light PPC"], 40)["shots"] == both["shots"]
    g1 = _games()[0]
    assert wl.exposure(g1, "Snub-Nose PPC", 40)["shots"] == 1   # the round after the loss is not counted
    g2 = _games()[1]
    assert wl.exposure(g2, "Snub-Nose PPC,Light PPC", 40)["shots"] == 1


def _write(tmp_path, name, games, **meta):
    p = tmp_path / name
    wl.write_json(str(p), {"own_cap": 40, "cap": 40, "weapon_location": "RA", "games": games, **meta})
    return p


def test_report_with_a_list(tmp_path):
    p = _write(tmp_path, "a.json", _games(), opp_weapons=PRETA)
    both = wl.report([f"x:1={p}"], own_cap=40, caps=[40], opp_weapon="Snub-Nose PPC,Light PPC", early=15)["arms"]["x"]
    snub = wl.report([f"x:1={p}"], own_cap=40, caps=[40], opp_weapon="Snub-Nose PPC", early=15)["arms"]["x"]
    lppc = wl.report([f"x:1={p}"], own_cap=40, caps=[40], opp_weapon="Light PPC", early=15)["arms"]["x"]
    for k in ("shots", "hits", "loc_hits", "losses"):
        assert both["decomp"][k] == snub["decomp"][k] + lppc["decomp"][k]
    assert both["decomp"]["losses"] == 1 and lppc["decomp"]["losses"] == 1 and snub["decomp"]["losses"] == 0
    assert both["runs"]["1"]["decomp"]["losses"] == 1
    E = both["early"]
    # rounds with the RL weapon intact: g1 r1, r2 and g2 r1 (g2 r2 lost it)
    assert E["rounds"] == 3
    # within 18 hexes, seen, a listed weapon usable: all three
    assert E["d_le_18_seen_snub-nose+light"] == 1
    assert E["snub-nose+light_shot_rounds"] == 1
    # Snub-Nose alone: reach 15, g1 r2 at 12 hexes but the Snub-Nose not usable (ok [1])
    assert snub["early"]["d_le_15_seen_snub-nose"] == pytest.approx(2 / 3)
    assert snub["early"]["snub-nose_shot_rounds"] == pytest.approx(2 / 3)
    assert lppc["early"]["d_le_18_seen_light"] == 1


def test_usable_weapon_found_by_name(tmp_path):
    """The Hunchback's AC/20 is index 0; listed elsewhere in another opponent's list, ``ok`` is read
    at that index (the old code always read index 0)."""
    g = _game(1, [_round(1, [1], [["AC/20", 7, False, None, 0]], d=5)])
    p = _write(tmp_path, "h.json", [g], opp_weapons=["Medium Laser", "AC/20"])
    E = wl.report([f"x:1={p}"], own_cap=40, caps=[40], opp_weapon="AC/20", early=15)["arms"]["x"]["early"]
    assert E["d_le_9_seen_ac"] == 1 and E["ac_shot_rounds"] == 1
    p0 = _write(tmp_path, "h0.json", [g], opp_weapons=HBK)
    assert wl.report([f"x:1={p0}"], own_cap=40, caps=[40], opp_weapon="AC/20", early=15)["arms"]["x"]["early"][
        "d_le_9_seen_ac"] == 0
    assert wl.opp_weapon_indices({"opp_weapons": HBK}, "Medium Laser,Small Laser") == [1, 2, 3]
    with pytest.raises(ValueError):
        wl.opp_weapon_indices({"opp_weapons": HBK}, "Snub-Nose PPC")


def test_indices_without_the_record_field(ckpt, capsys):
    """A record from before ``opp_weapons``: the opponent's list from its checkpoint's config; no
    readable checkpoint: index 0 (the behaviour before) with a warning."""
    # the fixture checkpoint is a Trebuchet mirror
    assert wl.opp_weapon_indices({"checkpoint": str(ckpt)}, "SRM 6") == [3, 4]
    assert wl.opp_weapon_indices({"checkpoint": "/nonexistent/latest.pt"}, "AC/20") == [0]
    assert wl.opp_weapon_indices({}, "AC/20") == [0]
    assert "first weapon" in capsys.readouterr().err


def test_run_records_the_opponent_weapons(ckpt, tmp_path):
    out = tmp_path / "r.json.gz"
    assert wl.main(["run", "--checkpoint", str(ckpt), "--num-games", "1", "--seed-base", "3", "--out", str(out)]) == 0
    data = wl.read_json(str(out))
    assert data["opp_weapons"] == ["Medium Laser", "Medium Laser", "Medium Laser", "SRM 6", "SRM 6"]
    assert wl.main(["report", f"x:1={out}", "--opp-weapon", "Medium Laser,SRM 6", "--caps", "4"]) == 0


def test_main_parses_the_list(tmp_path):
    p = _write(tmp_path, "a.json", _games(), opp_weapons=PRETA)
    o = tmp_path / "rep.json"
    assert wl.main(["report", f"x:1={p}", "--opp-weapon", "Snub-Nose PPC,Light PPC", "--caps", "40",
                    "--out", str(o)]) == 0
    import json
    rep = json.loads(o.read_text())
    assert rep["arms"]["x"]["decomp"]["losses"] == 1
