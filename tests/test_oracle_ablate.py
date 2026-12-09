"""``princess_reply_ablate`` (eval-only diagnostic; docs/experiments/2026-12-09-oracle-ablate.md):
the ``predicted_reply_ablate`` ablation applied to the ``princess_reply_channels`` (oracle) block,
and ``tools/analysis/pred_ablate.py --block oracle``.

Covers: config (default off, ``LEGACY_DEFAULTS``, validation, YAML round trip); the env's oracle
block on played states (random-action trajectories in lockstep with an unablated oracle env, and
greedy games of a random-weight oracle policy in the ablated env) against an independent
recomputation -- every channel outside the oracle block unchanged, the decision class from the
game's facts (the RL unit moves first and the enemy can move) = the oracle's own
``Reply.predicted``, the other class's block unchanged, the ablated planes exactly the flat
(mean over the destinations of the unablated block) / zero / stay values (stay: distance and LOS to
the enemy's current hex from the board's tables, the exchange planes recomputed on ghosts built
here), the remaining planes unchanged; the stay block = the ``known_reply_channels`` ``stay`` fill
on pending decisions and the unablated oracle block = the known-reply block on known decisions
(lockstep, with and without ``obs_los_rule``): the arms' inputs are the known-reply training arms'
inputs; the switch off = bit-identical observations; seeded-error controls (wrong values, planes,
class); the trainer refuses the switch; ``eval.py``: an explicit ``none`` reproduces the own
config's games record for record, the record names the ablation, an ablated eval is refused into
the run's ``evals/``; ``run_records.is_altered_eval``; the tool's configs.
"""

from __future__ import annotations

import dataclasses
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from megamek_gym import run_records
from megamek_gym.agent import load_spatial_agent, select_action_greedy
from megamek_gym.config import LEGACY_DEFAULTS, MegaMekConfig
from megamek_gym.observation import (OBS_SIZE, REPLY_CHANNELS, board_channels_for_jump_mode,
                                     pred_reply_channel_base, reply_channel_base)
from megamek_gym.sim.env import MegaMekSimEnv
from megamek_gym.sim.reply import predict_replies
from tests.test_pred_ablate import _stay_planes
from tests.test_pred_reply import _save_agent

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "analysis"))
import pred_ablate  # noqa: E402

DESERT = "Map Set 3/16x17 Desert Mountain 2"
H, W = 17, 16
RB = reply_channel_base("heuristic")                       # the oracle block's first channel
N_ORACLE = board_channels_for_jump_mode("heuristic", True, True)


def _cfg(oracle=True, reach=True, **kw):
    kw.setdefault("rl_unit", "Preta C-PRT-O Invictus")
    kw.setdefault("opponent_unit", ["Hunchback HBK-4G"])
    kw.setdefault("hidden_size", 64)
    kw.setdefault("max_game_rounds", 12)
    cfg = MegaMekConfig(backend="sim", board=DESERT, randomize_start=True,
                        enemy_reach_channels=reach, princess_reply_channels=oracle, **kw)
    cfg.megamek_dir = "../megamek"
    return cfg


def _abl(which, kind="flat", planes=(0, 1, 2, 3), **kw):
    return _cfg(princess_reply_ablate=which, princess_reply_ablate_kind=kind,
                princess_reply_ablate_planes=list(planes), **kw)


def _planes(obs, n_ch=N_ORACLE):
    return obs[OBS_SIZE:].reshape(n_ch, H, W)


def _dests(game):
    return {(m["dest_x"], m["dest_y"]) for m in game._cached_rl_moves}


def _class(game) -> str:
    """The decision's class from the game's facts (not the block's flag)."""
    return "predicted" if game.rl_moves_first and not game.opp_unit.immobile else "known"


# ---------------------------------------------------------------- config

class TestConfig:
    def test_default_off_and_legacy(self):
        cfg = MegaMekConfig()
        assert (cfg.princess_reply_ablate, cfg.princess_reply_ablate_kind,
                cfg.princess_reply_ablate_planes) == ("none", "flat", None)
        assert LEGACY_DEFAULTS["princess_reply_ablate"] == "none"
        saved = dataclasses.asdict(MegaMekConfig())
        del saved["princess_reply_ablate"]
        assert MegaMekConfig.from_saved(saved).princess_reply_ablate == "none"

    def test_roundtrip(self, tmp_path):
        _abl("known", planes=(2, 3)).save(tmp_path / "c.yaml")
        back = MegaMekConfig.load(tmp_path / "c.yaml")
        assert (back.princess_reply_ablate, back.princess_reply_ablate_kind,
                back.princess_reply_ablate_planes) == ("known", "flat", [2, 3])

    @pytest.mark.parametrize("kw, match", [
        (dict(princess_reply_ablate="first"), "princess_reply_ablate must be"),
        (dict(princess_reply_ablate="all", princess_reply_ablate_kind="mean"), "kind must be"),
        (dict(princess_reply_ablate="all", princess_reply_ghost=True), "princess_reply_ghost"),
        (dict(princess_reply_ablate="all", princess_reply_ablate_kind="stay"), "predicted decisions only"),
        (dict(princess_reply_ablate="known", princess_reply_ablate_kind="stay"), "predicted decisions only"),
        (dict(princess_reply_ablate="all", princess_reply_ablate_planes=[4]), "planes"),
        (dict(princess_reply_ablate="all", princess_reply_ablate_planes=[]), "planes"),
        (dict(princess_reply_ablate="all", princess_reply_ablate_planes=[1, 1]), "planes"),
        (dict(princess_reply_ablate="all", princess_reply_ablate_planes=[True]), "planes"),
    ])
    def test_validation(self, kw, match):
        with pytest.raises(ValueError, match=match):
            _cfg(**kw)

    def test_needs_the_block(self):
        with pytest.raises(ValueError, match="requires princess_reply_channels"):
            _cfg(oracle=False, princess_reply_ablate="all")


# ---------------------------------------------------------------- played states

def check_block(env, obs, which, kind, planes, base_obs) -> str:
    """Assert the env's oracle block on this observation is the ablation of the
    unablated env's block (``base_obs``, lockstep); everything else unchanged.
    Returns the decision's class."""
    game = env._game
    cls = _class(game)
    feats = predict_replies(game, game._cached_rl_moves)
    assert set(feats) == _dests(game)
    assert {r.predicted for r in feats.values()} == {cls == "predicted"}
    a, b = _planes(obs), _planes(base_obs)
    np.testing.assert_array_equal(obs[:OBS_SIZE], base_obs[:OBS_SIZE])
    np.testing.assert_array_equal(a[:RB], b[:RB])
    np.testing.assert_array_equal(a[RB + REPLY_CHANNELS:], b[RB + REPLY_CHANNELS:])
    block, want = a[RB:RB + REPLY_CHANNELS], b[RB:RB + REPLY_CHANNELS].copy()
    applies = (which == "all" or which == cls) and not (kind == "stay" and cls != "predicted")
    if applies:
        keys = sorted(feats)
        ys = np.array([k[1] for k in keys]); xs = np.array([k[0] for k in keys])
        stay = _stay_planes(game) if kind == "stay" else None
        for p in planes:
            if kind == "flat":
                want[p, ys, xs] = np.float32(np.mean([np.float64(feats[k].channels()[p]) for k in keys]))
            elif kind == "zero":
                want[p, ys, xs] = 0.0
            else:
                for (x, y) in keys:
                    want[p, y, x] = np.float32(stay[(x, y)][p])
    if applies and kind == "stay":
        np.testing.assert_allclose(block, want, rtol=1e-6, atol=1e-7)
    else:
        np.testing.assert_array_equal(block, want)
    return cls


ARMS = [("all", "flat", (0, 1, 2, 3)), ("known", "flat", (0, 1, 2, 3)), ("predicted", "flat", (0, 1, 2, 3)),
        ("predicted", "flat", (2, 3)), ("predicted", "zero", (0, 1, 2, 3)), ("all", "zero", (1,)),
        ("predicted", "stay", (0, 1, 2, 3)), ("predicted", "stay", (3,))]


def _lockstep(envs, seeds, rng_seed, visit):
    """Random legal actions, the same in every env; ``visit(observations)`` per decision."""
    rng = np.random.default_rng(rng_seed)
    for s in seeds:
        obs = [e.reset(seed=s)[0] for e in envs]
        done = False
        while not done:
            visit(obs)
            m = envs[0].action_masks()
            a = np.array([rng.choice(np.flatnonzero(m["dest_mask"])), 0])
            outs = [e.step(a) for e in envs]
            assert len({(o[2], o[3], o[1]) for o in outs}) == 1     # same game
            obs = [o[0] for o in outs]
            done = outs[0][2] or outs[0][3]


class TestPlayed:
    @pytest.mark.parametrize("which, kind, planes", ARMS)
    def test_random_lockstep(self, which, kind, planes):
        base, abl = MegaMekSimEnv(config=_cfg()), MegaMekSimEnv(config=_abl(which, kind, planes))
        seen = {"predicted": 0, "known": 0}
        changed = [0]

        def visit(o):
            seen[check_block(abl, o[1], which, kind, planes, o[0])] += 1
            changed[0] += int(not np.array_equal(o[0], o[1]))
        _lockstep([base, abl], (60, 61, 62), 7, visit)
        assert seen["predicted"] >= 5 and seen["known"] >= 5
        assert changed[0] > 0
        base.close(); abl.close()

    @pytest.mark.parametrize("which, kind, planes", [ARMS[0], ARMS[6]])
    def test_greedy_policy_states(self, tmp_path, which, kind, planes):
        """States a (random-weight) oracle policy plays itself into in the ablated env;
        the reference is a plain env's (switch off) observation of the same game state."""
        _save_agent(tmp_path / "pol.pt", _cfg(), seed=11)
        agent, _, _ = load_spatial_agent(str(tmp_path / "pol.pt"), board_h=H, board_w=W,
                                         device=torch.device("cpu"))
        env, plain = MegaMekSimEnv(config=_abl(which, kind, planes)), MegaMekSimEnv(config=_cfg())
        n = 0
        for s in (3, 4):
            obs, _ = env.reset(seed=s)
            done = False
            while not done:
                plain._rl_owner = env._rl_owner
                raw = env._last_raw_obs
                base_obs = plain._spatial_obs(env._game, raw, raw.get("legal_moves", []))[0]
                check_block(env, obs, which, kind, planes, base_obs)
                n += 1
                a = select_action_greedy(agent, obs, env.action_masks(), torch.device("cpu"))
                obs, _, te, tr, _ = env.step(a)
                done = te or tr
        assert n >= 6
        env.close(); plain.close()

    def test_off_is_bit_identical(self):
        """'none' with any kind / planes = the env without the keys."""
        e1, e2 = MegaMekSimEnv(config=_cfg()), MegaMekSimEnv(config=_abl("none", "zero", (1,)))

        def visit(o):
            np.testing.assert_array_equal(o[0], o[1])
        _lockstep([e1, e2], (8, 9), 3, visit)
        e1.close(); e2.close()


class TestSameAsKnownReply:
    """The arms' inputs are the known-reply training arms' (docs/experiments/2026-12-08-known-reply.md):
    on known decisions the oracle block = the known-reply block; on pending ones the
    ``stay``-ablated oracle block = the ``known_reply_fill: stay`` block (and ``zero`` = ``zero``)."""

    @pytest.mark.parametrize("rule", [False, True])
    def test_lockstep(self, rule):
        stay = MegaMekSimEnv(config=_abl("predicted", "stay", obs_los_rule=rule))
        zero = MegaMekSimEnv(config=_abl("predicted", "zero", obs_los_rule=rule))
        kstay = MegaMekSimEnv(config=_cfg(oracle=False, known_reply_channels=True, known_reply_fill="stay",
                                          obs_los_rule=rule))
        kzero = MegaMekSimEnv(config=_cfg(oracle=False, known_reply_channels=True, obs_los_rule=rule))
        n_k = board_channels_for_jump_mode("heuristic", False, True, True)
        kb = pred_reply_channel_base("heuristic", False, True)
        seen = {"predicted": 0, "known": 0}

        def visit(o):
            seen[_class(stay._game)] += 1
            for oracle_obs, known_obs in ((o[0], o[2]), (o[1], o[3])):
                np.testing.assert_array_equal(_planes(oracle_obs)[RB:RB + REPLY_CHANNELS],
                                              _planes(known_obs, n_k)[kb:kb + REPLY_CHANNELS])
        _lockstep([stay, zero, kstay, kzero], (40, 41, 42), 13, visit)
        assert seen["predicted"] >= 5 and seen["known"] >= 5
        for e in (stay, zero, kstay, kzero):
            e.close()


@pytest.mark.parametrize("env_arm, check_arm", [
    (("all", "zero", (0, 1, 2, 3)), ("all", "flat", (0, 1, 2, 3))),     # wrong values
    (("all", "flat", (0, 1, 2)), ("all", "flat", (0, 1, 2, 3))),        # a plane left out
    (("all", "flat", (0, 1, 2, 3)), ("all", "flat", (0, 1, 2))),        # a plane too many
    (("known", "flat", (0, 1, 2, 3)), ("predicted", "flat", (0, 1, 2, 3))),  # the wrong class
    (("predicted", "stay", (0, 1, 2, 3)), ("predicted", "zero", (0, 1, 2, 3))),
])
def test_seeded_error_control(env_arm, check_arm):
    """The checker notices an ablation that is not the one it is told (some decision of a game)."""
    base, abl = MegaMekSimEnv(config=_cfg()), MegaMekSimEnv(config=_abl(*env_arm))
    caught = [0]

    def visit(o):
        try:
            check_block(abl, o[1], *check_arm, o[0])
        except AssertionError:
            caught[0] += 1
    _lockstep([base, abl], (60,), 7, visit)
    assert caught[0] > 0
    base.close(); abl.close()


# ---------------------------------------------------------------- records / trainer / eval / tool

def test_altered_eval_record():
    rec = {"princess_reply_ablation": {"decisions": "predicted", "kind": "stay", "planes": [0, 1, 2, 3]}}
    assert run_records.is_princess_reply_ablation(rec) and run_records.is_altered_eval(rec)
    assert "oracle block ablated: predicted/stay/0,1,2,3" in run_records.altered_eval_label(rec)
    assert not run_records.is_altered_eval({"args": {}})


def test_trainer_refuses(tmp_path):
    _abl("all").save(tmp_path / "c.yaml")
    proc = subprocess.run([sys.executable, str(ROOT / "train_ppo.py"), "--config", "c.yaml"],
                          cwd=tmp_path, capture_output=True, text=True, timeout=300,
                          env={**os.environ, "PYTHONPATH": str(ROOT)})
    assert proc.returncode != 0
    assert "princess_reply_ablate is an eval-only diagnostic" in proc.stderr
    assert not (tmp_path / "runs").exists() or not any((tmp_path / "runs").iterdir())


def _eval(*args):
    return subprocess.run([sys.executable, str(ROOT / "eval.py"), *args, "--num-episodes", "2",
                           "--deterministic", "--seed", "5", "--cuda", "false", "--megamek-dir", "../megamek"],
                          cwd=ROOT, capture_output=True, text=True, timeout=900,
                          env={**os.environ, "PYTHONPATH": str(ROOT)})


@pytest.fixture(scope="module")
def pol(tmp_path_factory):
    d = tmp_path_factory.mktemp("oabl")
    run = d / "runs" / "cnn-oracle__1__20261209_000000"
    (run / "checkpoints").mkdir(parents=True)
    cfg = _cfg(max_game_rounds=5)
    _save_agent(run / "checkpoints" / "latest.pt", cfg, seed=3)
    return dict(run=run, ckpt=str(run / "checkpoints" / "latest.pt"), dir=d)


def _no_evals(run):
    return not (run / "evals").exists() or not list((run / "evals").glob("*"))


def test_eval_noop_reproduces_and_record_names_ablation(pol):
    d = pol["dir"]
    recs = {}
    for arm in ("own", "noop-none", "pred-stay"):
        extra = []
        if arm != "own":
            extra = ["--config", pred_ablate.arm_config(pol["ckpt"], arm, str(d / "cfg" / f"{arm}.yaml"),
                                                        "oracle")]
        proc = _eval("--checkpoint", pol["ckpt"], "--out", str(d / "rec" / f"{arm}.json"), *extra)
        assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
        recs[arm] = json.loads((d / "rec" / f"{arm}.json").read_text())
    assert recs["noop-none"]["episodes"] == recs["own"]["episodes"]
    for arm in ("own", "noop-none"):
        assert "princess_reply_ablation" not in recs[arm] and "pred_reply_ablation" not in recs[arm]
    assert recs["pred-stay"]["princess_reply_ablation"] == {"decisions": "predicted", "kind": "stay",
                                                            "planes": [0, 1, 2, 3]}
    assert "pred_reply_ablation" not in recs["pred-stay"]
    assert _no_evals(pol["run"])


def test_eval_refuses_ablation_into_the_runs_evals(pol, tmp_path):
    cfg = pred_ablate.arm_config(pol["ckpt"], "all-flat", str(tmp_path / "all-flat.yaml"), "oracle")
    proc = _eval("--checkpoint", pol["ckpt"], "--config", cfg)
    assert proc.returncode != 0 and "princess_reply_ablate is an eval-only diagnostic" in proc.stdout + proc.stderr
    assert _no_evals(pol["run"])


def test_tool_configs(pol, tmp_path):
    own = yaml.safe_load(Path(pred_ablate.arm_config(pol["ckpt"], "noop-none", str(tmp_path / "n.yaml"),
                                                     "oracle")).read_text())
    for arm, spec in pred_ablate.ARMS.items():
        if spec is None or (spec[1] == "stay" and spec[0] != "predicted"):
            continue
        y = yaml.safe_load(Path(pred_ablate.arm_config(pol["ckpt"], arm, str(tmp_path / f"{arm}.yaml"),
                                                       "oracle")).read_text())
        assert (y["princess_reply_ablate"], y["princess_reply_ablate_kind"],
                y["princess_reply_ablate_planes"]) == spec
        assert y["predicted_reply_ablate"] == "none"
        for k in own:
            if not k.startswith("princess_reply_ablate"):
                assert y[k] == own[k], k
    jobs = pred_ablate.jobs({"c": [str(pol["run"])]}, ["own", "pred-stay"], [1], tmp_path / "o", "oracle")
    assert [j["arm"] for j in jobs] == ["own", "pred-stay"]
    assert all(j["run"] == str(pol["run"]) and "oracle-ablate" in " ".join(j["cmd"]) for j in jobs)
