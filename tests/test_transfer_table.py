"""tools/analysis/transfer_table.py and the own-board filter in survey_table.py."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "analysis"))
import survey_table  # noqa: E402
import transfer_table  # noqa: E402


def _eval(run_dir: Path, ts: str, *, seed: int, config: str | None, wins: int, losses: int, draws: int, length: float):
    n = wins + losses + draws
    rec = {"schema_version": 1, "created_at": ts,
           "checkpoint": {"path": str(run_dir / "checkpoints/latest.pt")},
           "args": {"num_episodes": n, "deterministic": True, "seed": seed, "config": config, "label": None},
           "episodes": [],
           "summary": {"episodes": n, "wins": wins, "losses": losses, "draws": draws,
                       "win_rate": round(100 * wins / n, 1), "avg_return": 0.0, "std_return": 0.0,
                       "avg_length": length, "std_length": 0.0}}
    (run_dir / "evals").mkdir(exist_ok=True)
    (run_dir / "evals" / f"eval_{ts}.json").write_text(json.dumps(rec))


@pytest.fixture
def runs(tmp_path):
    runs = tmp_path / "runs"
    specs = {("treb", "woodland"): dict(own=(820, 830), xfer={"desert": 700, "downtown": 300}),
             ("treb", "desert"): dict(own=(770, 780), xfer={"woodland": 750, "downtown": 250})}
    for i, ((u, b), s) in enumerate(specs.items()):
        d = runs / f"cnn-mir-{u}-{b}-reach__9401__2026111300000{i}"
        d.mkdir(parents=True)
        (d / "run.json").write_text(json.dumps({"status": "completed", "metrics": {"sps": 100, "win_rate": 60.0},
                                                "progress": {"elapsed_seconds": 3600}}))
        for k, w in enumerate(s["own"]):
            _eval(d, f"2026111314000{k}", seed=k + 1, config=None, wins=w, losses=1000 - w - 10, draws=10, length=8.0)
        for k, (dst, w) in enumerate(s["xfer"].items()):
            _eval(d, f"2026111315000{k}", seed=1, config=f"configs/mirror_survey/{u}_{dst}.yaml",
                  wins=w, losses=1000 - w - 100, draws=100, length=12.0)
        # a non-board config (horizon probe) must be ignored by both tools
        _eval(d, "20261113160000", seed=1, config=f"configs/downtown60/{u}_downtown_r60.yaml",
              wins=10, losses=10, draws=980, length=60.0)
    # an aborted duplicate run dir must be skipped
    bad = runs / "cnn-mir-treb-woodland-reach__9401__20261113000009"
    bad.mkdir()
    (bad / "run.json").write_text(json.dumps({"status": "aborted"}))
    return runs


def test_survey_table_uses_only_own_board_evals(runs):
    R = survey_table.load(str(runs), "cnn-mir", "reach", 9401)
    assert set(R) == {("treb", "woodland"), ("treb", "desert")}
    assert [e[0] for e in R[("treb", "woodland")]["evs"]] == [1, 2]
    assert survey_table.agg(R[("treb", "woodland")])["win"] == pytest.approx(82.5)


def test_transfer_table_cells_and_summary(runs):
    R = transfer_table.load(str(runs), "cnn-mir", "reach", 9401)
    assert R[("treb", "woodland", "woodland")]["win"] == pytest.approx(82.5)
    assert R[("treb", "woodland", "woodland")]["n"] == 2
    assert R[("treb", "woodland", "desert")]["win"] == pytest.approx(70.0)
    assert R[("treb", "desert", "downtown")]["win"] == pytest.approx(25.0)
    assert ("treb", "woodland", "downtown60") not in R and not any(k[2].startswith("downtown6") for k in R)
    boards = [b for b in transfer_table.BOARDS if b[0] in ("woodland", "desert", "downtown")]
    md = transfer_table.tables(R, [("treb", "Trebuchet TBT-5S")], boards)
    assert "### Trebuchet TBT-5S" in md
    assert "**82.5 (1 % d, 8 r)**" in md          # diagonal, bold, two seeds averaged
    assert "| Woodland | **82.5" in md and "70.0 (10 % d, 12 r)" in md
    assert "| Own-board (diagonal) − best transfer | +7.5 (from Desert Mtn 2) | +7.5 (from Woodland) | — |" in md
    # summary: own mean (82.5+77.5)/2 = 80.0, off mean (70+30+75+25)/4 = 50.0
    assert "| Trebuchet TBT-5S | 80.0 | 50.0 | +30.0 | Woodland (60.8) |" in md


def test_transfer_table_cli(runs, capsys):
    rc = transfer_table.main(["--runs-dir", str(runs), "--boards", "woodland,desert,downtown"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "### Summary" in out and "### Trebuchet TBT-5S" in out
    assert transfer_table.main(["--runs-dir", str(runs / "nothing")]) == 1
