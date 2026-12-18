"""eval.py episode seeding (T-198): ``--seeding episode-streams`` (default) gives
every episode its own env seed and derives independent streams from it
(``MegaMekSimEnv.seed_streams``), ``--seeding stream`` keeps the former single
seeded stream; the record names the scheme and the tables keep the schemes apart."""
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

from megamek_gym import resources, run_records
from megamek_gym.agent import OUTCOME_MAP, SpatialHierarchicalAgent, load_spatial_agent
from megamek_gym.config import MegaMekConfig
from megamek_gym.sim.env import MegaMekSimEnv

ROOT = Path(__file__).resolve().parents[1]
EP = run_records.EVAL_SEEDING_EPISODE_STREAMS


def _eval_module():
    spec = importlib.util.spec_from_file_location("eval_script", ROOT / "eval.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_episode_env_seeds():
    ev = _eval_module()
    stride = ev.EPISODE_SEED_STRIDE
    assert ev.EPISODE_STREAMS == EP == "episode-streams"
    assert [ev.episode_env_seed(1, k, EP) for k in (1, 2, 3)] == [1, 2, 3]
    assert ev.episode_env_seed(2, 1, EP) == stride + 1
    assert ev.episode_env_seed(3, 1000, EP) == 2 * stride + 1000
    # two eval seeds never share a game within the stride
    s1 = {ev.episode_env_seed(1, k, EP) for k in range(1, 1001)}
    s2 = {ev.episode_env_seed(2, k, EP) for k in range(1, 1001)}
    assert not s1 & s2
    assert [ev.episode_env_seed(7, k, "stream") for k in (1, 2, 3)] == [7, None, None]
    with pytest.raises(ValueError):
        ev.episode_env_seed(1, 1, "bogus")
    with pytest.raises(ValueError):   # the coupled 6f672b8 scheme is no longer played
        ev.episode_env_seed(1, 1, run_records.EVAL_SEEDING_COUPLED)


def test_eval_seeding_of_records():
    assert run_records.eval_seeding({}) == "stream"
    assert run_records.eval_seeding({"args": {"seed": 1}}) == "stream"
    assert run_records.eval_seeding({"seeding": EP}) == EP
    assert run_records.eval_seeding({"args": {"seeding": EP}}) == EP
    assert run_records.eval_seeding({"seeding": "stream"}) == "stream"
    assert run_records.eval_seeding({"seeding": "episode"}) == run_records.EVAL_SEEDING_COUPLED


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory):
    # the legacy divided-line observation: the pinned games are a random-weight policy's,
    # played on the observation the pins were taken on (obs_divided_java, 2026-12-17)
    cfg = MegaMekConfig(backend="sim", max_game_rounds=4, obs_divided_java=False)
    torch.manual_seed(0)
    agent = SpatialHierarchicalAgent(board_h=cfg.resolved_board_height, board_w=cfg.resolved_board_width)
    path = tmp_path_factory.mktemp("ckpt") / "latest.pt"
    torch.save({"model": agent.state_dict(), "config": dataclasses.asdict(cfg), "global_step": 0}, path)
    return path


def _run(ckpt, out, *args, n=3, deterministic=True):
    proc = subprocess.run(
        [sys.executable, str(ROOT / "eval.py"), "--checkpoint", str(ckpt), "--num-episodes", str(n),
         *(["--deterministic"] if deterministic else []), "--cuda", "false", "--out", str(out), *args],
        cwd=ROOT, capture_output=True, text=True, timeout=600,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(
            [str(ROOT)] + [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p])})
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    return json.loads(Path(out).read_text())


def _replay(ckpt, seed, k, deterministic):
    """Episode *k* of an eval with --seed *seed* played alone on a fresh env, as
    eval.py plays it (``reset_episode``, ``_select_twostage``, its torch threads):
    a per-episode game must not depend on the episodes before it."""
    from megamek_gym.agent import load_config_from_checkpoint
    ev = _eval_module()
    cfg = MegaMekConfig.from_saved(load_config_from_checkpoint(str(ckpt)))
    cfg.env_index = 0
    env = MegaMekSimEnv(config=cfg)
    threads = torch.get_num_threads()
    torch.set_num_threads(resources.eval_torch_threads())
    try:
        agent, _, device = load_spatial_agent(str(ckpt), board_h=cfg.resolved_board_height,
                                              board_w=cfg.resolved_board_width, device=torch.device("cpu"))
        obs, info = ev.reset_episode(env, seed, k, EP)
        ret, length, done = 0.0, 0, False
        while not done:
            action = ev._select_twostage(agent, obs, info["action_mask"], device, deterministic, False)
            obs, r, term, trunc, info = env.step(action)
            ret += r
            length += 1
            done = term or trunc
        return {"return": round(float(ret), 4), "length": length,
                "result": OUTCOME_MAP.get(info.get("game_outcome", 0), "DRAW")}
    finally:
        torch.set_num_threads(threads)
        env.close()


@pytest.fixture(scope="module")
def records(ckpt, tmp_path_factory):
    d = tmp_path_factory.mktemp("rec")
    return {"default": _run(ckpt, d / "default.json", "--seed", "1", n=20),
            "sampled": _run(ckpt, d / "sampled.json", "--seed", "1", n=20, deterministic=False),
            "stream": _run(ckpt, d / "stream.json", "--seed", "1", "--seeding", "stream", n=4),
            "stream_sampled": _run(ckpt, d / "stream_s.json", "--seed", "3", "--seeding", "stream", n=4,
                                   deterministic=False),
            "seed2": _run(ckpt, d / "seed2.json", "--seed", "2", n=1)}


def test_record_names_the_scheme(records):
    assert records["default"]["seeding"] == EP
    assert records["default"]["args"]["seeding"] == EP
    assert records["stream"]["seeding"] == "stream"
    assert records["default"]["device"] == "cpu"          # --cuda false
    assert run_records.eval_seeding(records["default"]) == EP
    assert run_records.eval_seeding(records["stream"]) == "stream"


def test_episode_k_does_not_depend_on_earlier_episodes(records, ckpt):
    """Episode k of a per-episode eval is the game a fresh env plays from its own
    seed alone: the first and the 20th of a 20-episode run, greedy and sampled,
    and the first game of eval seed 2 (env seed 1,000,001)."""
    for key, det in (("default", True), ("sampled", False)):
        eps = records[key]["episodes"]
        assert len(eps) == 20
        for k in (1, 20):
            assert eps[k - 1] == _replay(ckpt, 1, k, det), (key, k)
    assert records["seed2"]["episodes"] == [_replay(ckpt, 2, 1, True)]
    assert records["default"]["episodes"] != records["sampled"]["episodes"]


# ``--seeding stream`` episodes of the fixture checkpoint as eval.py played them at
# b3ec470 (the parent of the per-episode change 6f672b8; the sim is unchanged from
# there to this pin's tree), --cuda false: --seed 1 --deterministic and --seed 3
# sampled, 4 episodes each. Re-record (the two evals on the fixture checkpoint)
# only when a sim / Princess change moves seeded games, as game_hash.py's pins.
# Re-recorded with the ammunition-explosion damage port (2026-12-15): the fourth
# greedy game and the first sampled one have an explosion, so they (and the
# sampled games after it, one stream) are new trajectories. Re-recorded with
# Princess's closing incentive (T-214, 2026-12-16): her moves changed in every game.
# Re-recorded with the 2026-12-16 upstream-port integration (Princess's ported rules,
# her first-of-list tie rule, the divided-line fire rule): eval.py's stream seeding is
# unchanged, every game is a new trajectory.
# Re-recorded with Java's deployment facings and deployment initiative roll (T-880,
# 2026-12-17): other dice and start facings, every game is a new trajectory.
STREAM_PIN = {
    "stream": [{"return": -1.684, "length": 4, "result": "DRAW"},
               {"return": -0.5212, "length": 4, "result": "DRAW"},
               {"return": 0.1538, "length": 4, "result": "DRAW"},
               {"return": 0.025, "length": 4, "result": "DRAW"}],
    "stream_sampled": [{"return": -0.65, "length": 4, "result": "DRAW"},
                       {"return": -0.5436, "length": 4, "result": "DRAW"},
                       {"return": -1.3429, "length": 4, "result": "DRAW"},
                       {"return": -0.8, "length": 4, "result": "DRAW"}],
}


def test_stream_scheme_unchanged(records):
    """The stream scheme is the former behaviour, pinned on b3ec470's games."""
    assert records["stream"]["episodes"] == STREAM_PIN["stream"]
    assert records["stream_sampled"]["episodes"] == STREAM_PIN["stream_sampled"]
    assert records["stream"]["episodes"] != records["default"]["episodes"][:4]


def test_start_hex_and_initiative_independent():
    """Under episode-streams the round-1 initiative winner is not associated with
    the RL unit's start hex (T-237: ``reset(seed=k)`` seeds the dice and the
    deployment stream alike, so both read the same Mersenne Twister words).
    Chi-square of the RL side's initiative wins over bins of four start-zone hexes
    (zone index // 4; 30 hexes: 8 bins, 7 df) over eval seed 1's first 400 games.
    Fixed seeds, so the value is fixed: 1.5 here; the coupled ``env.reset(seed=k)``
    scheme of 6f672b8 gives 53.5 on the same seeds (bin win rates 0.14 / 0.24 /
    0.51 / 0.68 / 0.54 / 0.60 / 0.41 / 0.34 against 0.43-0.53 here), 228.5 at
    1,500. The bound is the 99.9th percentile of chi-square(7)."""
    ev = _eval_module()
    env = MegaMekSimEnv(config=MegaMekConfig(backend="sim", randomize_start=True, max_game_rounds=4))
    try:
        idx = {h: i for i, h in enumerate(env._zone_a)}
        bins = [[0, 0] for _ in range((len(idx) + 3) // 4)]
        for k in range(1, 401):
            ev.reset_episode(env, 1, k, EP)
            g = env._game
            b = bins[idx[g.deploy_hexes[0]] // 4]
            b[0] += 1
            b[1] += int(not g.rl_moves_first)        # RL won initiative: moves second
    finally:
        env.close()
    p = sum(b[1] for b in bins) / sum(b[0] for b in bins)
    chi2 = sum((b[1] - b[0] * p) ** 2 / (b[0] * p * (1 - p)) for b in bins if b[0])
    assert len(bins) == 8
    assert chi2 < 24.3, (chi2, bins)


def test_refusals(monkeypatch):
    """episode-streams needs --seed >= 1 and at most one stride of episodes per
    seed; the coupled 6f672b8 scheme is not offered."""
    ev = _eval_module()
    for argv in (["--seed", "0"], ["--num-episodes", str(ev.EPISODE_SEED_STRIDE + 1)],
                 ["--seeding", "episode"]):
        monkeypatch.setattr(sys, "argv", ["eval.py", "--random", *argv])
        with pytest.raises(SystemExit):
            ev.parse_args()
    monkeypatch.setattr(sys, "argv", ["eval.py", "--random", "--num-episodes", str(ev.EPISODE_SEED_STRIDE)])
    assert ev.parse_args().num_episodes == ev.EPISODE_SEED_STRIDE
    monkeypatch.setattr(sys, "argv", ["eval.py", "--random", "--seed", "0", "--seeding", "stream"])
    assert ev.parse_args().seed == 0


def test_reset_episode_reseeds_every_env_stream():
    """``reset_episode`` reaches every RNG the env owns (dice, Princess's tie
    seed, deployment, pred-correct): two envs that played different histories
    are in the same state after it."""
    ev = _eval_module()
    cfg = MegaMekConfig(backend="sim", randomize_start=True, swap_start_sides=True, max_game_rounds=4)
    a, b = MegaMekSimEnv(config=cfg), MegaMekSimEnv(config=cfg)
    try:
        for k in range(1, 6):
            b.reset(seed=1000 + k)
        b._pred_correct_rng.random()
        ev.reset_episode(a, 1, 7, EP)
        ev.reset_episode(b, 1, 7, EP)
        assert a._game.rng.getstate() == b._game.rng.getstate()
        assert a._deploy_rng.getstate() == b._deploy_rng.getstate()
        assert a._pred_correct_rng.getstate() == b._pred_correct_rng.getstate()
        assert a._game.deploy_hexes == b._game.deploy_hexes
    finally:
        a.close()
        b.close()


def test_pred_ablate_matches_the_seeding_scheme(tmp_path):
    """``pred_ablate.py same --run-evals`` compares a record only with stored
    evals of the same seed, size and seeding scheme."""
    sys.path.insert(0, str(ROOT / "tools" / "analysis"))
    import pred_ablate
    (tmp_path / "evals").mkdir()
    base = {"args": {"seed": 1, "num_episodes": 5, "deterministic": True, "config": None}}
    for name, extra in (("a", {}), ("b", {"seeding": "stream"}), ("c", {"seeding": EP}),
                        ("d", {"seeding": "episode"})):
        (tmp_path / "evals" / f"eval_{name}.json").write_text(json.dumps({**base, **extra}))

    def names(fs):
        return [f.stem for f in fs]
    assert names(pred_ablate._run_eval_ref(tmp_path, 1, 5, "stream")) == ["eval_a", "eval_b"]
    assert names(pred_ablate._run_eval_ref(tmp_path, 1, 5, EP)) == ["eval_c"]
    assert names(pred_ablate._run_eval_ref(tmp_path, 1, 5, "episode")) == ["eval_d"]
    assert pred_ablate._run_eval_ref(tmp_path, 2, 5, EP) == []


def test_transfer_table_marks_seeding(tmp_path):
    sys.path.insert(0, str(ROOT / "tools" / "analysis"))
    import transfer_table

    def run(unit, schemes):
        d = tmp_path / f"cnn-mir-{unit}-woodland-reach__9401__20261215_000000"
        (d / "evals").mkdir(parents=True)
        (d / "run.json").write_text(json.dumps({"status": "completed"}))
        for k, scheme in enumerate(schemes):
            rec = {"args": {"seed": k + 1, "config": None},
                   "summary": {"win_rate": 60.0, "wins": 6, "losses": 3, "draws": 1, "avg_length": 10.0}}
            if scheme:
                rec["seeding"] = scheme
            (d / "evals" / f"eval_{k}.json").write_text(json.dumps(rec))
    run("locust", [None])
    run("jenner", [EP, EP])
    run("urbie", [None, EP])
    R = transfer_table.load(str(tmp_path), "cnn-mir", "reach", 9401)
    assert R[("locust", "woodland", "woodland")]["mark"] == ""
    assert R[("jenner", "woodland", "woodland")]["mark"] == "°"
    assert R[("urbie", "woodland", "woodland")]["mark"] == "¶"
    out = transfer_table.tables(R, [("jenner", "Jenner")], [("woodland", "Woodland")])
    assert "**60.0° (" in out
    assert transfer_table.SEEDING_NOTE.startswith("Seeding:")


def test_survey_table_marks_seeding():
    sys.path.insert(0, str(ROOT / "tools" / "analysis"))
    import survey_table

    def v(*schemes):
        return {"evs": [(1, 50.0, 1, 1, 0, 10.0, "old", s) for s in schemes]}
    assert survey_table.seeding_marker(v("stream", "stream")) == ""
    assert survey_table.seeding_marker(v(EP, EP)) == "°"
    assert survey_table.seeding_marker(v("stream", EP)) == "¶"
    assert survey_table.seeding_marker(v("episode", "episode")) == "¶"   # the coupled 6f672b8 scheme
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
    run("jenner", [EP, EP])
    run("urbie", [None, EP])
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
    assert experiments.seeding_note([EP]) is None
    note = experiments.seeding_note(["stream", EP])
    assert note and "episode-streams, stream" in note
    assert experiments.SEEDING_LABEL[EP] == "/ep"
    assert experiments.SEEDING_LABEL[run_records.EVAL_SEEDING_COUPLED] == "/ep-coupled"


def test_defaults_are_episode_streams_on_cpu(monkeypatch):
    """Defaults since 2026-12-15 (T-198): per-episode seeds with independent
    streams, the policy on the CPU (as on the box image and in the analysis
    tools) unless --cuda is given."""
    ev = _eval_module()
    monkeypatch.setattr(sys, "argv", ["eval.py", "--random"])
    args = ev.parse_args()
    assert args.seeding == EP and args.cuda is False
    monkeypatch.setattr(sys, "argv", ["eval.py", "--random", "--cuda", "--seeding", "stream"])
    args = ev.parse_args()
    assert args.seeding == "stream" and args.cuda is True
