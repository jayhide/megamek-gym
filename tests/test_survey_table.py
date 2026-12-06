"""tools/analysis/survey_table.py: W − L beside the win %, the Princess-parked share of the
Desert Mountain 2 draws (user decision 2026-12-06), pooled seeds and seed-split cells."""
import gzip
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "analysis"))
import survey_table  # noqa: E402


def _eval(run_dir: Path, ts: str, *, seed: int, wins: int, losses: int, draws: int, length: float = 10.0):
    n = wins + losses + draws
    rec = {"schema_version": 1, "created_at": ts, "checkpoint": {"path": str(run_dir / "checkpoints/latest.pt")},
           "args": {"num_episodes": n, "deterministic": True, "seed": seed, "config": None},
           "deploy_zones": {"opp_excluded": {"north": [], "south": []}, "hash": "h"},     # no zone marker
           "summary": {"episodes": n, "wins": wins, "losses": losses, "draws": draws,
                       "win_rate": round(100 * wins / n, 1), "avg_length": length}}
    (run_dir / "evals").mkdir(exist_ok=True)
    (run_dir / "evals" / f"eval_{ts}.json").write_text(json.dumps(rec))


def _run(runs: Path, unit: str, board: str, seed: int, evals) -> Path:
    d = runs / f"cnn-mir-{unit}-{board}-sbX__{seed}__20261202_000000"
    d.mkdir(parents=True)
    (d / "run.json").write_text(json.dumps({"status": "completed", "metrics": {"sps": 100, "win_rate": 50.0},
                                            "progress": {"elapsed_seconds": 3600}}))
    for k, (w, l, dr) in enumerate(evals):
        _eval(d, f"2026120300000{k}", seed=k + 1, wins=w, losses=l, draws=dr)
    return d


def _rounds(n, *, sees, opp_moves, dmg=0):
    """A round series of n rounds: line of sight each round, Princess moving each round."""
    out, y = [], 10
    for r in range(1, n + 1):
        y = y + 1 if opp_moves else y
        out.append({"r": r, "sees": [sees, False], "dmg": [dmg, 0], "phys": [0, 0], "pos": [[2, 0], [4, y]]})
    return out


def _game(seed, outcome, rounds, **kw):
    return {"seed": seed, "outcome": outcome, "rounds": rounds, "round_series": _rounds(min(rounds, 40), **kw)}


def _record(rec_dir: Path, run_dir: Path, games, *, prefix="run1", cap=160, round_feature="train"):
    stem, seed = run_dir.name.split("__")[:2]
    rec = {"checkpoint": str(run_dir / "checkpoints" / "latest.pt"), "own_cap": 40, "cap": cap,
           "round_feature": round_feature, "games": games}
    rec_dir.mkdir(exist_ok=True)
    (rec_dir / f"{prefix}_{stem}_{seed}.json.gz").write_bytes(gzip.compress(json.dumps(rec).encode()))


@pytest.fixture
def runs(tmp_path):
    runs = tmp_path / "runs"
    a = _run(runs, "urbie", "desert", 9401, [(500, 200, 300), (520, 180, 300)])
    b = _run(runs, "urbie", "desert", 9402, [(540, 160, 300), (560, 140, 300)])
    _run(runs, "urbie", "woodland", 9401, [(800, 190, 10), (780, 210, 10)])
    _run(runs, "urbie", "woodland", 9402, [(790, 200, 10), (790, 200, 10)])
    _run(runs, "locust", "desert", 9401, [(500, 100, 400), (500, 100, 400)])
    _run(runs, "locust", "desert", 9402, [(700, 280, 20), (700, 280, 20)])
    rec = tmp_path / "rec"
    parked = _game(1, "DRAW", 160, sees=False, opp_moves=False)        # P at the cap
    evading = _game(2, "DRAW", 160, sees=False, opp_moves=True)        # E
    fight = _game(3, "WIN", 60, sees=True, opp_moves=True, dmg=5)      # S-fight, decided after 40
    early = _game(4, "DRAW", 12, sees=True, opp_moves=True, dmg=5)     # both destroyed before 40
    won = _game(5, "WIN", 10, sees=True, opp_moves=True, dmg=5)
    _record(rec, a, [parked, parked, evading, fight, early, won])
    # a smaller record of the same run (run0, cap 40) and a clamp re-run of its draws: not used
    _record(rec, a, [won], prefix="run0", cap=40)
    _record(rec, a, [parked] * 9, prefix="run2", round_feature="clamp")
    _record(rec, b, [parked, evading, won, won])
    # a record named like run b but of another run directory (checkpoint mismatch): ignored
    other = runs / "cnn-mir-urbie-desert-sbX__9402__20261101_000000"
    _record(rec, other, [parked] * 20, prefix="run9")
    return runs, rec


def test_window_class_rules():
    assert survey_table.window_class(_game(1, "DRAW", 40, sees=False, opp_moves=False)) == "P"
    assert survey_table.window_class(_game(1, "DRAW", 40, sees=False, opp_moves=True)) == "E"
    assert survey_table.window_class(_game(1, "DRAW", 40, sees=True, opp_moves=False, dmg=3)) == "S-fight"
    assert survey_table.window_class(_game(1, "DRAW", 40, sees=True, opp_moves=False)) == "S-idle"
    assert survey_table.window_class(_game(1, "DRAW", 20, sees=False, opp_moves=False)) is None


def test_parked_counts_reads_the_runs_own_full_record(runs):
    runs_dir, rec = runs
    names = [p.name for p in sorted(runs_dir.glob("cnn-mir-urbie-desert-*"))]
    pc = survey_table.parked_counts(str(rec), names)
    a, b = names
    # run a: 6 games; draws = 3 cap draws (still drawn at round 40: parked, parked, evading)
    # + the fight (decided at 60, a cap-40 draw) + the early double kill = 5; parked = 2
    assert pc[a]["games"] == 6 and pc[a]["draws"] == 5 and pc[a]["parked"] == 2
    assert pc[a]["source"].endswith(f"run1_{a.split('__')[0]}_9401.json.gz")
    assert pc[b] == {"games": 4, "draws": 2, "parked": 1, "source": pc[b]["source"]}


def test_cells_carry_wl_and_parked_share(runs):
    runs_dir, rec = runs
    R = survey_table.load(str(runs_dir), "cnn-mir", "sbX", 9401)
    names = [v["name"] for v in R.values()]
    parked = survey_table.parked_counts(str(rec), names)
    main, det = survey_table.tables(R, [("woodland", "Woodland"), ("desert", "Desert Mtn 2")], parked)
    urbie = next(line for line in main.splitlines() if line.startswith("| UrbanMech"))
    # win % column and markers unchanged in front; W−L = (1020 − 380) / 2000
    assert "| **51.0** (30 % d, 40 % parked, 10 r; W−L +32.0) |" in urbie
    assert "| **79.0** (1 % d, 10 r; W−L +59.0) |" in urbie        # no parked label off Desert
    locust = next(line for line in main.splitlines() if line.startswith("| Locust"))
    assert "parked not measured" in locust                          # no record for that run
    assert "| W−L |" in det.splitlines()[0]
    assert "1020 / 380 / 600, 40 % parked | +32.0 |" in det
    # without --parked: no label at all, W−L still there
    main0, _ = survey_table.tables(R, [("desert", "Desert Mtn 2")])
    assert "parked" not in main0 and "W−L +32.0" in main0


def test_pooled_seeds_and_seed_split(runs, capsys):
    runs_dir, rec = runs
    per_seed = [survey_table.load(str(runs_dir), "cnn-mir", "sbX", s) for s in (9401, 9402)]
    M = survey_table.merge_seeds(per_seed)
    parked = survey_table.parked_counts(str(rec), [v["name"] for R in per_seed for v in R.values()])
    main, det = survey_table.tables(M, [("woodland", "Woodland"), ("desert", "Desert Mtn 2")], parked, detail=False)
    assert det == ""
    urbie = next(line for line in main.splitlines() if line.startswith("| UrbanMech"))
    # pooled: wins 2120, losses 680 of 4000; draws 30 %; parked 3 of 7 draws
    assert "| **53.0** (30 % d, 43 % parked, 10 r; W−L +36.0) |" in urbie
    locust = next(line for line in main.splitlines() if line.startswith("| Locust"))
    assert "**50.0 / 70.0** (seed-split: per-seed tables)" in locust     # 20 points apart: no single value
    assert locust.rstrip().endswith("| 60.0 |")                          # the row mean counts the seeds' mean
    rc = survey_table.main(["--runs-dir", str(runs_dir), "--suffix", "sbX", "--seed", "9401,9402",
                            "--boards", "woodland,desert", "--parked", str(rec)])
    out = capsys.readouterr().out
    assert rc == 0 and "Seeds 9401 + 9402" in out and "Seed 9401:" in out and "Seed 9402:" in out
    assert survey_table.PARKED_NOTE in out and survey_table.ZONES_NOTE in out
    assert out.count("| Pairing | Run |") == 1 and out.count("cnn-mir-urbie-desert-sbX__") == 2
