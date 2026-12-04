"""tools/analysis/exposure_readings.py: hit-table bin probabilities, per-game bin counts, RL vs Princess
bootstrap and verdicts, moves-first rounds and A / B, curve windows and the split rule, CLI."""
from __future__ import annotations

import gzip
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("exposure_readings", ROOT / "tools/analysis/exposure_readings.py")
er = importlib.util.module_from_spec(spec)
spec.loader.exec_module(er)


def test_bin_locations_from_templates():
    assert er.bin_locations("Locust LCT-1V") == {"CT"}
    assert er.bin_locations("Hunchback HBK-4G") == {"LT"}
    assert er.bin_locations("Trebuchet TBT-5S") == {"LT", "RT"}
    assert er.bin_locations("UrbanMech UM-R60") == {"RT"}


def test_p_bin_tables():
    assert er.p_bin("front", {"CT"}) == pytest.approx(7 / 36)
    assert er.p_bin("rear", {"CT"}) == pytest.approx(7 / 36)
    assert er.p_bin("left", {"CT"}) == pytest.approx(5 / 36)
    assert er.p_bin("left", {"LT"}) == pytest.approx(7 / 36)
    assert er.p_bin("right", {"LT"}) == pytest.approx(4 / 36)
    assert er.p_bin("front", {"LT", "RT"}) == pytest.approx(10 / 36)
    assert er.p_bin("left", {"LT", "RT"}) == pytest.approx(11 / 36)
    # partial cover: leg rolls strike the cover; front legs are rolls 5 and 9 (8/36)
    assert er.p_bin("front", {"CT"}, cover=True) == pytest.approx(7 / 28)
    # every location sums to one
    for side in er.TABLES:
        locs = {loc.name for loc in er.TABLES[side].values()}
        assert er.p_bin(side, locs) == pytest.approx(1.0)


def _game(outcome="WIN", rl_side="front", opp_side="front", rl_locs=("CT", "LA"), opp_locs=("CT", "LA"),
          rl_boom=None, opp_boom=None, cover=False, dist=3):
    """One firing round: Princess's volley at the RL unit (table ``rl_side``) and the RL unit's at hers."""
    events = []
    for side, locs, boom in (("rl", rl_locs, rl_boom), ("opp", opp_locs, opp_boom)):
        for i, loc in enumerate(locs):
            ev = {"r": 2, "side": side, "label": "fire", "phase": "_resolve_firing", "dmg": 5, "loc": loc, "hit": 5}
            if boom == i:
                ev["ammo_boom"] = [0]
            events.append(ev)
    return {"seed": 1, "outcome": outcome, "rounds": 2, "events": events,
            "exp": [[1, 0.0, 0.0], [2, 4.0, 4.0]],
            "rounds_fire": [{"r": 2, "rl_first": True, "d": dist, "sees": [True, True],
                             "rl": {"destroyed": False, "prone": False}, "opp": {"destroyed": False, "prone": False},
                             "volleys": {"opp": {"side": rl_side, "cover": cover, "dist": dist, "shots": [["x"]]},
                                         "rl": {"side": opp_side, "cover": False, "dist": dist, "shots": [["x"]]}}}],
            "round_series": [{"r": 2, "dmg": [5, 5], "phys": [0, 0]}]}


def test_game_bins_counts():
    g = _game(rl_side="left", rl_locs=("CT", "LA", "CT"), rl_boom=2, opp_boom=1, opp_locs=("CT", "RT"))
    b = er.game_bins(g, {"CT"})
    assert b["rl"]["n"] == 3 and b["rl"]["R"] == 2 and b["rl"]["boom"] == 1 and b["rl"]["boom_transfer"] == 0
    assert b["rl"]["P"] == pytest.approx(3 * 5 / 36)
    assert b["rl"]["sides"] == {"left": 3}
    # Princess's explosion came on an RT call: transfer, not direct
    assert b["opp"]["boom"] == 0 and b["opp"]["boom_transfer"] == 1
    g2 = _game(cover=True, dist=1)
    b2 = er.game_bins(g2, {"CT"})
    assert b2["rl"]["cov_n"] == 2 and b2["rl"]["adj_n"] == 2 and b2["opp"]["cov_n"] == 0


def test_summarize_bins_symmetric_is_flat_dice():
    games = [_game(outcome=("WIN" if i % 2 else "LOSS"), rl_boom=0, opp_boom=0) for i in range(40)]
    s = er.summarize_bins(games, {"CT"})
    assert s["dP_rl_opp"]["est"] == pytest.approx(0.0)
    assert s["boom_obs_over_pred"] == pytest.approx(1.0)
    assert s["verdict"] == "flat dice"


def test_summarize_bins_presents_more():
    # the RL unit shows its front (CT 7/36), Princess her side (CT 5/36)
    games = [_game(rl_side="front", opp_side="left") for _ in range(30)]
    games += [_game(outcome="LOSS", rl_side="front", opp_side="left") for _ in range(30)]
    s = er.summarize_bins(games, {"CT"})
    assert s["dP_rl_opp"]["est"] == pytest.approx(2 / 36)
    assert s["verdict"] == "presents the bin more"
    games = [_game(rl_side="left", opp_side="front") for _ in range(60)]
    games[0]["outcome"] = "LOSS"
    assert er.summarize_bins(games, {"CT"})["verdict"] == "presents it less"


def test_initiative_rounds_and_ab():
    g = _game()
    rows = er.initiative_rounds(g)
    assert len(rows) == 1 and rows[0]["first"] and rows[0]["e_in"] == 4.0
    # no contact: no rounds
    g0 = _game()
    g0["exp"] = [[2, 0.0, None]]
    assert er.initiative_rounds(g0) == []

    def game(first, e_out, e_in, outcome="WIN"):
        x = _game(outcome=outcome)
        x["rounds_fire"][0]["rl_first"] = first
        x["exp"] = [[2, e_out, e_in]]
        return x
    # RL first: E_in 6, E_out 2; RL second: E_in 2, E_out 4 -> A = 4, B = 2
    games = [game(True, 2.0, 6.0), game(False, 4.0, 2.0)] * 20
    s = er.summarize_initiative(games)
    assert s["all"]["A"] == pytest.approx(4.0) and s["all"]["B"] == pytest.approx(2.0)
    assert s["all"]["first"]["rounds"] == 20
    assert s["verdict"].startswith("positioning component")
    games = [game(True, 2.0, 4.0), game(False, 4.0, 2.0)] * 20
    assert er.summarize_initiative(games)["verdict"].startswith("symmetric")


def test_split_rule_and_separation():
    low = [[0.1, 0.3, 0.5, 0.5, 0.5, 0.5], [0.1, 0.25, 0.4, 0.45, 0.5, 0.5]]
    high = [[0.1, 0.1, 0.1, 0.1, 0.1, 0.1], [0.12, 0.12, 0.1, 0.1, 0.1, 0.1]]
    r = er.split_rule(low, high)
    assert r["verdict"] == "early discrete split" and r["split_window"] == 1
    sep = er.separation_window(low, high, min_run=3)
    assert sep["to_end"] == 1 and sep["first_run"] == 1
    late = [[0.1, 0.1, 0.1, 0.12, 0.1, 0.4], [0.1, 0.1, 0.1, 0.1, 0.12, 0.5]]
    assert er.split_rule(late, high)["verdict"] == "late drift"
    grad = [[0.1, 0.15, 0.2, 0.25, 0.3, 0.35], [0.1, 0.15, 0.2, 0.25, 0.3, 0.35]]
    assert er.split_rule(grad, high)["verdict"] == "gradual"


def test_curves_from_event_files(tmp_path):
    from torch.utils.tensorboard import SummaryWriter
    runs = []
    for i, draw_p in enumerate((0.6, 0.6, 0.0, 0.0)):
        d = tmp_path / f"run{i}"
        w = SummaryWriter(str(d))
        rng = np.random.default_rng(i)
        for step in range(1, 1001):
            late = step > 200
            o = 0 if (late and rng.random() < draw_p) else 1
            w.add_scalar("charts/game_outcome", o, step)
            w.add_scalar("charts/game_rounds", 30 if o == 0 else 10, step)
            w.add_scalar("losses/entropy", 1.0, step)
        w.close()
        runs.append(str(d))
    out = er.curves(runs[:2], runs[2:], windows=10)
    assert out["rule"]["verdict"] == "early discrete split"
    assert out["rule"]["split_window"] in (1, 2)
    assert out["separation"]["charts/game_rounds"]["to_end"] in (1, 2)
    assert out["separation"]["losses/entropy"]["to_end"] is None
    assert out["runs"][runs[2]]["draw"][5] == 0.0


def test_cli_bins_and_initiative(tmp_path, capsys):
    rec = {"rl_unit": "Locust LCT-1V", "games": [_game(rl_boom=0, opp_boom=0) for _ in range(10)]}
    p = tmp_path / "cnn-mir-locust-woodland-sb1202_9401.json.gz"
    p.write_bytes(gzip.compress(json.dumps(rec).encode()))
    j = tmp_path / "b.json"
    assert er.main(["bins", str(tmp_path), "--json", str(j)]) == 0
    out = json.loads(j.read_text())
    assert "locust flat" in out and out["locust flat"]["verdict"] == "flat dice"
    assert "woodland:9401" in out["locust flat"]["per_checkpoint"]
    assert er.main(["initiative", str(tmp_path)]) == 0
    assert "locust flat" in capsys.readouterr().out


def test_cover_free_presentation_and_hazard_bands():
    # under partial cover P (conditioned on a non-leg call) rises, P0 (the side's table) does not
    g = _game(cover=True, rl_locs=("CT", "CT", "LA"), rl_boom=1)
    armor = er.unit_armor("Locust LCT-1V")  # CT front 10, internal 6
    b = er.game_bins(g, {"CT"}, armor)
    assert b["rl"]["P"] == pytest.approx(3 * 7 / 28) and b["rl"]["P0"] == pytest.approx(3 * 7 / 36)
    # first CT call: 0 damage before (band 0); second: 5 before (band 1, >= half the front armor)
    assert b["rl"]["haz_n"] == [1, 1, 0, 0] and b["rl"]["haz_boom"] == [0, 1, 0, 0]
    assert [er.hazard_band(x, 10, 6) for x in (0, 4, 5, 9, 10, 12, 13, 30)] == [0, 0, 1, 1, 2, 2, 3, 3]
    # standardised explosions: equal hazards per band -> observed = predicted
    games = [_game(rl_locs=("CT", "CT"), opp_locs=("CT", "CT"), rl_boom=1, opp_boom=1) for _ in range(20)]
    s = er.summarize_bins(games, {"CT"}, armor=armor)
    assert s["haz_obs_over_pred"] == pytest.approx(1.0)
    assert s["verdict_P0"] == "flat dice"
