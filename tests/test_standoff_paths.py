"""tools/analysis/standoff_paths.py on synthetic loss_anatomy-style records: first round in sight,
stand / park sets, entered vs never entered, park round, who closed, matched-seed exits, CLI."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "analysis"))

import standoff_paths as sp  # noqa: E402


def _game(seed, outcome="DRAW", rounds=40, rl=None, opp=None, sight_from=None):
    """rl / opp: functions round -> hex; sight from round ``sight_from`` on (None: never)."""
    rl = rl or (lambda r: [4, 0])
    opp = opp or (lambda r: [4, 3])
    rs = [{"r": r, "sees": [sight_from is not None and r >= sight_from] * 2, "dmg": [0, 0], "phys": [0, 0],
           "pos": [rl(r), opp(r)]} for r in range(1, rounds + 1)]
    return {"seed": seed, "outcome": outcome, "rounds": rounds, "round_series": rs, "events": [], "end": {},
            "starts": [[4, 0], [4, 3]]}


def _standoff(seed):
    return _game(seed)  # P draw: never in sight, both still


def _fight(seed, outcome="WIN"):
    # RL walks south from round 1, in sight from round 4, game ends at 12
    return _game(seed, outcome, rounds=12, rl=lambda r: [4, min(r, 2)], opp=lambda r: [4, 3], sight_from=4)


def test_fis_and_closer():
    g = _fight(1)
    assert sp.fis(g) == 4
    assert sp.closer(g) == "neither"  # RL stopped at (4,2) on round 2
    g2 = _game(2, "WIN", 10, rl=lambda r: [4, 0], opp=lambda r: [4, max(3 - (r - 5), 1)] if r >= 5 else [4, 3],
               sight_from=6)
    assert sp.closer(g2) == "opp"
    assert sp.fis(_standoff(3)) is None


def test_sets_entered_park():
    games = [_standoff(s) for s in range(5)] + [_fight(9)]
    assert sp.position_set(games, sp.RL) == [(4, 0)]
    assert sp.position_set(games, sp.OPP) == [(4, 3)]
    assert sp.entered(_standoff(1), {(4, 0)})
    assert not sp.entered(_fight(1), {(4, 0)})
    assert sp.park_round(_standoff(1)) == 1
    assert sp.park_round(_fight(1)) is None  # in sight from round 4: no 5 still rounds out of sight


def test_entered_and_left_counts_as_exit_entered():
    # 6 rounds on the stand out of sight, then walks out and fights
    g = _game(1, "LOSS", 15, rl=lambda r: [4, 0] if r <= 6 else [4, 2], sight_from=8)
    assert sp.entered(g, {(4, 0)})
    m = sp.matched_summary([g], {1}, {(4, 0)})
    assert m["exit"] == 100.0 and m["exit_entered_left"] == 100.0 and m["exit_never_entered"] == 0.0
    assert m["exit_L"] == 100.0 and m["exit_parked_before_sight"] == 100.0


def test_analyse_matched_seeds(tmp_path):
    base1 = [_standoff(1), _standoff(2), _fight(3)]
    base2 = [_standoff(1), _fight(2), _fight(3)]
    arm = [_fight(1), _standoff(2), _fight(3, "LOSS")]
    paths = {}
    for name, gs in (("b1", base1), ("b2", base2), ("a1", arm)):
        p = tmp_path / f"{name}.json"
        p.write_text(json.dumps({"games": gs}))
        paths[name] = str(p)
    res = sp.analyse([("c", "reach", "1", paths["b1"]), ("c", "reach", "2", paths["b2"]),
                      ("c", "pred", "1", paths["a1"])])
    c = res["c"]
    assert c["base_standoff_seeds"] == 1  # only seed 1 is a standoff for both base checkpoints
    m = c["checkpoints"]["pred:1"]["matched"]
    assert m["seeds"] == 1 and m["exit"] == 100.0 and m["exit_never_entered"] == 100.0 and m["exit_W"] == 100.0
    s = c["checkpoints"]["pred:1"]["summary"]
    assert s["s"] == round(100 / 3, 1) and s["fis_le5"] == round(200 / 3, 1)
    assert s["r10_rl_on_stand"] == round(100 / 3, 1)  # the standoff game; fights stand on (4,2)
    assert c["checkpoints"]["reach:1"]["fis_curve"][3] == round(100 / 3, 1)


def test_cli(tmp_path, capsys):
    p = tmp_path / "r.json"
    p.write_text(json.dumps({"games": [_standoff(1), _fight(2)]}))
    out = tmp_path / "o.json"
    assert sp.main([f"c:reach:1={p}", "--json", str(out)]) == 0
    assert "stand [[4, 0]]" in capsys.readouterr().out
    assert json.loads(out.read_text())["c"]["base_standoff_seeds"] == 1
