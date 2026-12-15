"""eval.py episode seeding (T-198): ``--seeding episode`` (default) resets every
episode with its own env seed, ``--seeding stream`` keeps the former single
seeded stream; the record names the scheme and the tables keep the two apart."""
from __future__ import annotations

import dataclasses
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from megamek_gym import run_records
from megamek_gym.agent import OUTCOME_MAP, SpatialHierarchicalAgent, load_spatial_agent, select_action_greedy
from megamek_gym.config import MegaMekConfig
from megamek_gym.sim.env import MegaMekSimEnv

ROOT = Path(__file__).resolve().parents[1]


def _eval_module():
    spec = importlib.util.spec_from_file_location("eval_script", ROOT / "eval.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_episode_env_seeds():
    ev = _eval_module()
    stride = ev.EPISODE_SEED_STRIDE
    assert [ev.episode_env_seed(1, k, "episode") for k in (1, 2, 3)] == [1, 2, 3]
    assert ev.episode_env_seed(2, 1, "episode") == stride + 1
    assert ev.episode_env_seed(3, 1000, "episode") == 2 * stride + 1000
    # two eval seeds never share a game within the stride
    s1 = {ev.episode_env_seed(1, k, "episode") for k in range(1, 1001)}
    s2 = {ev.episode_env_seed(2, k, "episode") for k in range(1, 1001)}
    assert not s1 & s2
    assert [ev.episode_env_seed(7, k, "stream") for k in (1, 2, 3)] == [7, None, None]
    with pytest.raises(ValueError):
        ev.episode_env_seed(1, 1, "bogus")


def test_eval_seeding_of_records():
    assert run_records.eval_seeding({}) == "stream"
    assert run_records.eval_seeding({"args": {"seed": 1}}) == "stream"
    assert run_records.eval_seeding({"seeding": "episode"}) == "episode"
    assert run_records.eval_seeding({"args": {"seeding": "episode"}}) == "episode"
    assert run_records.eval_seeding({"seeding": "stream"}) == "stream"


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory):
    cfg = MegaMekConfig(backend="sim", max_game_rounds=4)
    torch.manual_seed(0)
    agent = SpatialHierarchicalAgent(board_h=cfg.resolved_board_height, board_w=cfg.resolved_board_width)
    path = tmp_path_factory.mktemp("ckpt") / "latest.pt"
    torch.save({"model": agent.state_dict(), "config": dataclasses.asdict(cfg), "global_step": 0}, path)
    return path


def _run(ckpt, out, *args, n=3):
    proc = subprocess.run(
        [sys.executable, str(ROOT / "eval.py"), "--checkpoint", str(ckpt), "--num-episodes", str(n),
         "--deterministic", "--cuda", "false", "--out", str(out), *args],
        cwd=ROOT, capture_output=True, text=True, timeout=600,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(
            [str(ROOT)] + [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p])})
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    return json.loads(Path(out).read_text())


def _greedy_game(ckpt, env_seed):
    """One greedy game reset with *env_seed* on a fresh env (the analysis tools'
    game k at env seed k), as eval.py's episode record."""
    from megamek_gym.agent import load_config_from_checkpoint
    cfg = MegaMekConfig.from_saved(load_config_from_checkpoint(str(ckpt)))
    cfg.env_index = 0
    env = MegaMekSimEnv(config=cfg)
    try:
        agent, _, device = load_spatial_agent(str(ckpt), board_h=cfg.resolved_board_height,
                                              board_w=cfg.resolved_board_width, device=torch.device("cpu"))
        obs, info = env.reset(seed=env_seed)
        ret, length, done = 0.0, 0, False
        while not done:
            obs, r, term, trunc, info = env.step(select_action_greedy(agent, obs, info["action_mask"], device))
            ret += r
            length += 1
            done = term or trunc
        return {"return": round(float(ret), 4), "length": length,
                "result": OUTCOME_MAP.get(info.get("game_outcome", 0), "DRAW")}
    finally:
        env.close()


@pytest.fixture(scope="module")
def records(ckpt, tmp_path_factory):
    d = tmp_path_factory.mktemp("rec")
    return {"default": _run(ckpt, d / "default.json", "--seed", "1"),
            "stream": _run(ckpt, d / "stream.json", "--seed", "1", "--seeding", "stream"),
            "seed2": _run(ckpt, d / "seed2.json", "--seed", "2", n=1)}


def test_record_names_the_scheme(records):
    assert records["default"]["seeding"] == "episode"
    assert records["default"]["args"]["seeding"] == "episode"
    assert records["stream"]["seeding"] == "stream"
    assert records["default"]["device"] == "cpu"          # --cuda false
    assert run_records.eval_seeding(records["default"]) == "episode"
    assert run_records.eval_seeding(records["stream"]) == "stream"


def test_episode_k_is_the_env_seed_k_game(records, ckpt):
    """Every episode of a per-episode eval is the game a fresh env plays from its
    own seed: it does not depend on the episodes before it."""
    eps = records["default"]["episodes"]
    assert len(eps) == 3
    for k, ep in enumerate(eps, start=1):
        assert ep == _greedy_game(ckpt, k), k
    assert records["seed2"]["episodes"] == [_greedy_game(ckpt, 1_000_001)]


def test_stream_scheme_unchanged(records, ckpt):
    """The stream scheme is the former behaviour: first episode at env seed 1 (the
    same game as the per-episode first episode), later ones continue the stream:
    episode 2 is not the env-seed-2 game."""
    s, e = records["stream"]["episodes"], records["default"]["episodes"]
    assert s[0] == e[0]
    assert s[1:] != e[1:]


def test_seeding_episode_refuses_seed_below_one(ckpt, tmp_path):
    proc = subprocess.run([sys.executable, str(ROOT / "eval.py"), "--checkpoint", str(ckpt), "--seed", "0",
                           "--num-episodes", "1", "--no-save", "--cuda", "false"],
                          cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert proc.returncode != 0 and "--seed >= 1" in proc.stderr


def test_survey_table_marks_seeding():
    sys.path.insert(0, str(ROOT / "tools" / "analysis"))
    import survey_table

    def v(*schemes):
        return {"evs": [(1, 50.0, 1, 1, 0, 10.0, "old", s) for s in schemes]}
    assert survey_table.seeding_marker(v("stream", "stream")) == ""
    assert survey_table.seeding_marker(v("episode", "episode")) == "°"
    assert survey_table.seeding_marker(v("stream", "episode")) == "¶"
    assert survey_table.seeding_marker({"evs": [(1, 50.0, 1, 1, 0, 10.0, "old")]}) == ""
    assert "¶" in survey_table.ZONES_NOTE and "°" in survey_table.ZONES_NOTE


def test_survey_table_cell_shows_mixed_schemes(tmp_path):
    """A cell whose evals were played under both schemes carries '¶' in the main
    table; one all per-episode carries '°'; the old stream records none."""
    sys.path.insert(0, str(ROOT / "tools" / "analysis"))
    import survey_table

    def run(unit, schemes):
        d = tmp_path / f"cnn-mir-{unit}-woodland-sbX__9401__20261215_000000"
        (d / "evals").mkdir(parents=True)
        (d / "run.json").write_text(json.dumps({"status": "completed", "metrics": {"sps": 1, "win_rate": 50.0},
                                                "progress": {"elapsed_seconds": 3600}}))
        for k, scheme in enumerate(schemes):
            rec = {"args": {"seed": k + 1, "config": None, "deterministic": True},
                   "deploy_zones": {"opp_excluded": {}, "hash": "h"},
                   "summary": {"episodes": 10, "wins": 6, "losses": 3, "draws": 1, "win_rate": 60.0,
                               "avg_length": 10.0}}
            if scheme:
                rec["seeding"] = scheme
            (d / "evals" / f"eval_2026121500000{k}.json").write_text(json.dumps(rec))
    run("locust", [None, None])
    run("jenner", ["episode", "episode"])
    run("urbie", [None, "episode"])
    R = survey_table.load(str(tmp_path), "cnn-mir", "sbX", 9401)
    main, _ = survey_table.tables(R, [("woodland", "Woodland")])
    row = {line.split("|")[1].strip().split()[0]: line for line in main.splitlines()[2:]}
    assert "**60.0** (" in row["Locust"]
    assert "**60.0**° (" in row["Jenner"]
    assert "**60.0**¶ (" in row["UrbanMech"]


def test_experiments_seeding_note():
    sys.path.insert(0, str(ROOT))
    import experiments
    assert experiments.seeding_note(["stream", "stream"]) is None
    assert experiments.seeding_note(["episode"]) is None
    note = experiments.seeding_note(["stream", "episode"])
    assert note and "episode, stream" in note


def test_defaults_are_episode_seeding_on_cpu(monkeypatch):
    """Defaults since 2026-12-15 (T-198): per-episode seeds, the policy on the CPU
    (as on the box image and in the analysis tools) unless --cuda is given."""
    ev = _eval_module()
    monkeypatch.setattr(sys, "argv", ["eval.py", "--random"])
    args = ev.parse_args()
    assert args.seeding == "episode" and args.cuda is False
    monkeypatch.setattr(sys, "argv", ["eval.py", "--random", "--cuda", "--seeding", "stream"])
    args = ev.parse_args()
    assert args.seeding == "stream" and args.cuda is True
