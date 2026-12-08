"""``eval.py --predictor`` / ``--out`` and tools/analysis/pred_share.py
(docs/experiments/2026-12-07-pred-share.md).

The swap: a predicted-reply checkpoint played with its own predictor named by
``--predictor`` plays the unswapped games; another predictor changes the
record's ``predictor_override`` (path, sha256, the predictor it replaces) and
``args.predictor``; a checkpoint without the block is refused; ``--out`` writes
the record to the file named and not into the run's ``evals/``.  Tables of a
run's own evals (survey_table, transfer_table, experiments.py compare / md)
leave a swapped record out.  The tool: the null predictor's logits are equal
on the enemy's reachable set (its argmax the set's lowest flat index), arm
classes, the job list and the report's aggregation / retained share.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "analysis"))
import pred_share  # noqa: E402
import survey_table  # noqa: E402
import transfer_table  # noqa: E402

from megamek_gym import run_records  # noqa: E402
from megamek_gym.sim.env import MegaMekSimEnv  # noqa: E402
from megamek_gym.sim.pred_reply import ReplyPredictor, file_sha256  # noqa: E402
from tests.test_pred_reply import _cfg, _save_agent  # noqa: E402


@pytest.fixture(scope="module")
def ckpts(tmp_path_factory):
    """Two random-weight predictors (different seeds) and a predicted-reply
    policy on the first, inside a run directory."""
    d = tmp_path_factory.mktemp("share")
    p1, p2 = d / "pred1.pt", d / "pred2.pt"
    _save_agent(p1, _cfg(aux_enemy_coef=0.1), seed=1)
    _save_agent(p2, _cfg(aux_enemy_coef=0.1), seed=2)
    run = d / "runs" / "cnn-pol__1__20261207_000000"
    (run / "checkpoints").mkdir(parents=True)
    pol = run / "checkpoints" / "latest.pt"
    cfg = _cfg(pred=str(p1))
    cfg.max_game_rounds = 6
    cfg.predicted_reply_channels_sha256 = file_sha256(str(p1))
    _save_agent(pol, cfg, seed=3)
    plain = d / "plain.pt"
    plain_cfg = _cfg()
    plain_cfg.max_game_rounds = 6
    _save_agent(plain, plain_cfg, seed=4)
    return dict(p1=str(p1), p2=str(p2), pol=str(pol), run=run, plain=str(plain), dir=d)


def _eval(*args) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(ROOT / "eval.py"), *args, "--num-episodes", "3",
                           "--deterministic", "--seed", "5", "--cuda", "false", "--megamek-dir", "../megamek"],
                          cwd=ROOT, capture_output=True, text=True, timeout=600,
                          env={**os.environ, "PYTHONPATH": os.pathsep.join(
                              [str(ROOT)] + [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p])})


@pytest.fixture(scope="module")
def evals(ckpts):
    d = ckpts["dir"]
    out = {}
    for name, extra in (("plain", []), ("own", ["--predictor", ckpts["p1"]]),
                        ("other", ["--predictor", ckpts["p2"]])):
        proc = _eval("--checkpoint", ckpts["pol"], "--out", str(d / "rec" / f"{name}.json"), *extra)
        assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
        out[name] = json.loads((d / "rec" / f"{name}.json").read_text())
    return out


def test_own_predictor_named_plays_the_unswapped_games(evals, ckpts):
    assert evals["own"]["episodes"] == evals["plain"]["episodes"]
    assert evals["own"]["summary"] == evals["plain"]["summary"]
    po = evals["own"]["predictor_override"]
    assert po["same_as_own"] is True and po["sha256"] == file_sha256(ckpts["p1"])
    assert evals["plain"]["predictor_override"] is None and evals["plain"]["args"]["predictor"] is None


def test_other_predictor_is_recorded(evals, ckpts):
    po = evals["other"]["predictor_override"]
    assert po["path"] == os.path.abspath(ckpts["p2"]) and po["sha256"] == file_sha256(ckpts["p2"])
    assert po["replaces"] == {"path": ckpts["p1"], "sha256": file_sha256(ckpts["p1"])}
    assert po["same_as_own"] is False
    assert evals["other"]["args"]["predictor"] == ckpts["p2"]
    assert run_records.is_predictor_swap(evals["other"]) and run_records.is_predictor_swap(evals["own"])
    assert not run_records.is_predictor_swap(evals["plain"])


def test_out_does_not_write_into_the_run(evals, ckpts):
    assert not (ckpts["run"] / "evals").exists()


def test_swapped_env_uses_the_other_predictor(ckpts):
    """The env built from the overridden config loads the named file (sha256 checked)."""
    from megamek_gym.agent import load_config_from_checkpoint
    from megamek_gym.config import MegaMekConfig
    spec = __import__("importlib.util").util.spec_from_file_location("eval_script", ROOT / "eval.py")
    mod = __import__("importlib.util").util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cfg = MegaMekConfig.from_saved(load_config_from_checkpoint(ckpts["pol"]))
    mod.override_predictor(cfg, ckpts["p2"])
    env = MegaMekSimEnv(config=cfg)
    try:
        assert env._predictor.path == os.path.abspath(ckpts["p2"])
    finally:
        env.close()
    cfg.predicted_reply_channels_sha256 = "0" * 64   # a changed file is still refused
    with pytest.raises(ValueError, match="sha256"):
        MegaMekSimEnv(config=cfg)


def test_refused_without_the_block(ckpts):
    proc = _eval("--checkpoint", ckpts["plain"], "--predictor", ckpts["p2"], "--no-save")
    assert proc.returncode != 0 and "no predicted_reply_channels" in proc.stdout + proc.stderr


def _run_dir(runs: Path, name: str, evals: list[dict]) -> Path:
    d = runs / name
    (d / "evals").mkdir(parents=True)
    (d / "run.json").write_text(json.dumps({"status": "completed", "metrics": {}, "progress": {}}))
    for k, e in enumerate(evals):
        (d / "evals" / f"eval_2026120700000{k}.json").write_text(json.dumps(e))
    return d


def _rec(wins, seed, swapped=False, ablated=False, config=None):
    rec = {"args": {"seed": seed, "config": config, "deterministic": True,
                    "predictor": "/x.pt" if swapped else None},
           "predictor_override": {"path": "/x.pt"} if swapped else None,
           **({"pred_reply_ablation": {"decisions": "all", "kind": "flat", "planes": [0, 1, 2, 3]}}
              if ablated else {}),
           "deploy_zones": {"opp_excluded": {"north": [], "south": []}, "hash": "h"},
           "summary": {"episodes": 100, "wins": wins, "losses": 100 - wins, "draws": 0,
                       "win_rate": float(wins), "avg_length": 10.0, "avg_return": 0.0}}
    return rec


# an ablated eval as pred_ablate.py's arms make it (``--config`` naming the arm's config; an
# ablated eval whose config is named like a board-transfer one, ``<unit>_<board>.yaml``), and one
# without ``--config`` (an ablation config passed some other way): none is the checkpoint's own
_ABLATED = [dict(ablated=True, config="/r/configs/preta-desert__9401__all-flat.yaml"),
            dict(ablated=True, config="/r/configs/preta_desert.yaml"),
            dict(ablated=True)]


def test_is_altered_eval():
    assert not run_records.is_altered_eval(_rec(70, 1))
    assert run_records.is_altered_eval(_rec(70, 1, swapped=True))
    for kw in _ABLATED:
        r = _rec(70, 1, **kw)
        assert run_records.is_altered_eval(r) and run_records.is_pred_reply_ablation(r)
        assert not run_records.is_predictor_swap(r)
    assert run_records.altered_eval_label(_rec(70, 1)) == ""
    assert run_records.altered_eval_label(_rec(70, 1, ablated=True)) == "[ablated: all/flat/0,1,2,3] "


def test_tables_leave_swapped_evals_out(tmp_path):
    runs = tmp_path / "runs"
    _run_dir(runs, "cnn-mir-preta-desert-sbX__9401__20261207_000000",
             [_rec(70, 1), _rec(10, 2, swapped=True)] + [_rec(20 + k, 2, **kw) for k, kw in enumerate(_ABLATED)])
    R = survey_table.load(str(runs), "cnn-mir", "sbX", 9401)
    assert [e[1] for e in R[("preta", "desert")]["evs"]] == [70.0]
    T = transfer_table.load(str(runs), "cnn-mir", "sbX", 9401)
    assert set(T) == {("preta", "desert", "desert")}
    assert T[("preta", "desert", "desert")]["n"] == 1
    # control: the same ablated records without their pred_reply_ablation key are counted
    _run_dir(runs, "cnn-mir-preta-desert-sbY__9401__20261207_000000",
             [_rec(70, 1)] + [{k: v for k, v in _rec(20, 2, **kw).items() if k != "pred_reply_ablation"}
                              for kw in _ABLATED])
    T = transfer_table.load(str(runs), "cnn-mir", "sbY", 9401)
    assert T[("preta", "desert", "desert")]["n"] == 3
    assert len(survey_table.load(str(runs), "cnn-mir", "sbY", 9401)[("preta", "desert")]["evs"]) == 2


@pytest.mark.parametrize("altered", [dict(swapped=True)] + _ABLATED)
def test_experiments_latest_eval_skips_altered(tmp_path, capsys, altered):
    import experiments
    runs = tmp_path / "runs"
    d = _run_dir(runs, "cnn-x__1__20261207_000000", [_rec(70, 1), _rec(10, 2, **altered)])
    rec = {"run_name": d.name, "status": "completed", "metrics": {}, "progress": {}, "seed": 1}
    (d / "run.json").write_text(json.dumps(rec))
    assert experiments.main(["md", d.name, "--eval", "--runs-root", str(runs)]) == 0
    out = capsys.readouterr().out
    assert "70.0" in out and "10.0" not in out
    d2 = _run_dir(runs, "cnn-y__1__20261207_000000", [_rec(60, 1)])
    (d2 / "run.json").write_text(json.dumps(dict(rec, run_name=d2.name)))
    assert experiments.main(["compare", d.name, d2.name, "--runs-root", str(runs)]) == 0
    out = capsys.readouterr().out
    assert "70.0" in out and "60.0" in out and "10.0" not in out
    assert experiments.main(["show", d.name, "--runs-root", str(runs)]) == 0
    tag = "[predictor swapped]" if altered.get("swapped") else "[ablated: all/flat/0,1,2,3]"
    assert tag in capsys.readouterr().out


def test_pred_share_reach_wins_skips_ablated(tmp_path):
    runs = tmp_path / "runs"
    d = _run_dir(runs, "cnn-r__1__x", [_rec(70, 1)] + [_rec(10, 2, **kw) for kw in _ABLATED if not kw.get("config")])
    assert pred_share.reach_wins([str(d)]) == 70.0


def test_null_predictor_has_no_information(ckpts, tmp_path):
    out = pred_share.make_null_predictor(ckpts["p1"], str(tmp_path / "null.pt"))
    from megamek_gym.observation import board_channels_for_jump_mode
    pred = ReplyPredictor(out, 17, 16, expected_channels=board_channels_for_jump_mode("heuristic", False, True),
                          jump_mode="heuristic")
    env = MegaMekSimEnv(config=_cfg(pred=out))
    try:
        obs, info = env.reset(seed=3)
        cand = np.flatnonzero(info["action_mask"]["dest_mask"])[:6]
        logits = pred._logits(obs, cand)
        for row, c in zip(logits, cand):
            live = row > -1e7
            assert live.any() and torch.all(row[live] == row[live][0])
            assert int(row.argmax()) == int(torch.nonzero(live)[0])
    finally:
        env.close()


def test_arm_classes_and_jobs(tmp_path):
    assert pred_share.arm_class("preta-desert", "preta-desert") == "own"
    assert pred_share.arm_class("preta-desert", "hbk-desert") == "same-board"
    assert pred_share.arm_class("preta-desert", "preta-woodland") == "other-board"
    assert pred_share.arm_class("preta-desert", "null") == "null"
    js = pred_share.jobs({"preta-desert": ["/r/cnn-a__9401__x"]}, {"preta-desert": "/p.pt", "null": "/n.pt"},
                         [1, 2], False, tmp_path)
    assert len(js) == 4 and all("--predictor" in j["cmd"] and "--out" in j["cmd"] for j in js)
    assert all(j["cmd"][j["cmd"].index("--cuda") + 1] == "false" for j in js)
    assert {Path(j["record"]).name for j in js} == {
        f"preta-desert__9401__{a}__seed{s}.json" for a in ("preta-desert", "null") for s in (1, 2)}


def test_report_aggregates_and_shares(tmp_path, capsys):
    rec_dir = tmp_path / "out" / "records"
    rec_dir.mkdir(parents=True)
    for tag, arm, s, w, acc in (("9401", "a-desert", 1, 80, 0.6), ("9401", "a-desert", 2, 82, 0.62),
                                ("9401", "b-desert", 1, 70, 0.4), ("9401", "b-desert", 2, 72, 0.42)):
        (rec_dir / f"a-desert__{tag}__{arm}__seed{s}.json").write_text(json.dumps(
            {"summary": {"wins": w, "losses": 100 - w, "draws": 0, "episodes": 100, "avg_length": 9.0,
                         "pred_reply_acc": acc, "pred_reply_valid": 50}}))
    agg = pred_share.aggregate(pred_share.load_records(tmp_path / "out"))
    assert agg[("a-desert", "9401", "a-desert")]["win"] == pytest.approx(81.0)
    assert agg[("a-desert", "9401", "b-desert")]["acc"] == pytest.approx(0.41)
    reach = _run_dir(tmp_path / "runs", "reach__9401__x", [_rec(61, 1), _rec(61, 2)])
    assert pred_share.main(["report", str(tmp_path / "out"), "--reach", f"a-desert={reach}"]) == 0
    out = capsys.readouterr().out
    # (71 − 61) / (81 − 61) = 0.50
    assert "| a-desert | 61.00 | b-desert | same-board | 71.00 | 71.00 | +42.00 | 0.410 | 0.50 |" in out
