"""tools/analysis/standoff_score.py: the standoff share on synthetic loss_anatomy-style records, the
per-cell rule's branches, plain and gzipped records, CLI."""

import gzip
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "analysis"))

import standoff_score as ss  # noqa: E402


def _game(outcome: str, rounds: int = 40, sees: bool = False, opp_moves: bool = False) -> dict:
    rs = []
    for r in range(1, rounds + 1):
        opp = [r % 5, 3] if opp_moves else [4, 3]
        rs.append({"r": r, "sees": [sees, sees], "dmg": [0, 0], "phys": [0, 0], "pos": [[4, 0], opp]})
    return {"outcome": outcome, "rounds": rounds, "round_series": rs}


def _games(w: int, l: int, p: int, e: int = 0, sfight: int = 0) -> list[dict]:
    gs = [_game("WIN", 12, sees=True) for _ in range(w)] + [_game("LOSS", 12, sees=True) for _ in range(l)]
    gs += [_game("DRAW") for _ in range(p)] + [_game("DRAW", opp_moves=True) for _ in range(e)]
    for _ in range(sfight):
        g = _game("DRAW", sees=True)
        g["round_series"][-1]["dmg"] = [3, 0]
        gs.append(g)
    return gs


def test_score_games_counts_classes():
    r = ss.score_games(_games(5, 2, 2, 1), cap=40)
    assert r["games"] == 10
    assert (r["W"], r["L"], r["D"], r["WL"]) == (50.0, 20.0, 30.0, 30.0)
    assert (r["s"], r["P"], r["E"]) == (30.0, 20.0, 10.0)
    assert r["never"] == 30.0


def test_draw_in_sight_is_not_a_standoff():
    r = ss.score_games(_games(0, 0, 0, sfight=4), cap=40)
    assert r["D"] == 100.0 and r["s"] == 0.0 and r["never"] == 0.0


def test_draw_before_the_cap_is_not_a_standoff():
    g = _game("DRAW", rounds=20)
    assert ss.score_games([g], cap=40)["s"] == 0.0


def _s(w, l, s):
    return {"W": w, "L": l, "WL": w - l, "s": s}


@pytest.mark.parametrize("arm,expected", [
    ([_s(60, 20, 2), _s(58, 19, 4)], "solved"),          # s gone, W-L +0.5
    ([_s(66, 18, 2), _s(64, 17, 3)], "solved well"),     # W-L +7.5
    ([_s(60, 26, 3), _s(61, 27, 4)], "trades"),          # W-L -5.5
    ([_s(60, 20, 2), _s(58, 19, 7)], "partial"),         # one seed above 5: not solved
    ([_s(52, 13, 25), _s(53, 14, 27)], "no effect"),
])
def test_verdict_branches(arm, expected):
    base = [_s(52, 13, 30), _s(53, 13, 28)]                # W-L 39.5, s 29
    assert ss.verdict(arm, base)["verdict"] == expected


def test_verdict_needs_records():
    with pytest.raises(ValueError):
        ss.verdict([], [_s(50, 10, 20)])


def test_cli_reads_plain_and_gzipped(tmp_path, capsys):
    rec = {"cap": 40, "checkpoint": "x.pt", "games": _games(6, 2, 2)}
    plain = tmp_path / "a.json.gz"           # loss_anatomy can leave plain JSON under a .gz name
    plain.write_text(json.dumps(rec))
    gz = tmp_path / "b.json.gz"
    with gzip.open(gz, "wt") as f:
        json.dump({"cap": 40, "games": _games(7, 3, 0)}, f)
    assert ss.main(["score", str(plain), str(gz)]) == 0
    out = capsys.readouterr().out
    assert "s  20.0" in out and "s   0.0" in out
    js = tmp_path / "v.json"
    assert ss.main(["compare", "--base", str(plain), "--arm", str(gz), "--json", str(js)]) == 0
    v = json.loads(js.read_text())["verdict"]
    assert v["verdict"] == "solved" and v["dWL"] == pytest.approx(0.0)
