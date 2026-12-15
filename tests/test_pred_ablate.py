"""``predicted_reply_ablate`` (eval-only diagnostic; docs/experiments/2026-12-07-pred-ablate.md)
and tools/analysis/pred_ablate.py.

Covers: config (default off, ``LEGACY_DEFAULTS``, validation, YAML round trip);
``ablate_pred_replies`` on constructed blocks (flat = the plane's mean over the
destinations, zero, the decision-class gate, planes left alone, the input not
modified); the env's block on played states — random-action trajectories in
lockstep with an unablated env, and greedy games of a random-weight pred policy
in the ablated env — against an independent recomputation: the prefix
(everything the predictor reads) unchanged, the other class's block unchanged,
the ablated planes exactly the flat / zero / stay values (stay: distance and LOS
to the enemy's current hex from the board's tables, the exchange planes zero
without LOS and equal to ``reply.expected_damage`` on ghosts built here), the
remaining planes unchanged; the switch off = bit-identical observations; the
trainer refuses the switch; ``eval.py``: an explicit ``none`` reproduces the own
config's games record for record, the record names the ablation; the tool's
configs and report.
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

from megamek_gym.agent import load_spatial_agent
from megamek_gym.config import LEGACY_DEFAULTS, MegaMekConfig
from megamek_gym.observation import OBS_SIZE, PRED_REPLY_CHANNELS, pred_reply_channel_base
from megamek_gym.sim.env import MegaMekSimEnv
from megamek_gym.sim.pred_reply import PredPlanes, ablate_pred_replies, compute_pred_replies
from megamek_gym.sim.reply import Reply, _ghost, expected_damage, representative_moves
from megamek_gym.sim.pred_reply import file_sha256
from megamek_gym.sim.princess import _hex_direction
from tests.test_pred_reply import N_PRED, _cfg, _save_agent

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "analysis"))
import pred_ablate  # noqa: E402
from megamek_gym.agent import select_action_greedy  # noqa: E402

BASE = pred_reply_channel_base("heuristic", False, True)


@pytest.fixture(scope="module")
def predictor_ckpt(tmp_path_factory):
    path = tmp_path_factory.mktemp("abl") / "pred.pt"
    _save_agent(path, _cfg(aux_enemy_coef=0.1))
    return str(path)


# ---------------------------------------------------------------- config

class TestConfig:
    def test_default_off_and_legacy(self, tmp_path):
        cfg = MegaMekConfig()
        assert cfg.predicted_reply_ablate == "none"
        assert cfg.predicted_reply_ablate_kind == "flat"
        assert cfg.predicted_reply_ablate_planes is None
        assert LEGACY_DEFAULTS["predicted_reply_ablate"] == "none"
        saved = dataclasses.asdict(MegaMekConfig())
        del saved["predicted_reply_ablate"]
        assert MegaMekConfig.from_saved(saved).predicted_reply_ablate == "none"

    def test_roundtrip(self, tmp_path):
        cfg = _cfg(pred="x.pt", predicted_reply_ablate="known", predicted_reply_ablate_planes=[2, 3])
        cfg.save(tmp_path / "c.yaml")
        back = MegaMekConfig.load(tmp_path / "c.yaml")
        assert (back.predicted_reply_ablate, back.predicted_reply_ablate_kind,
                back.predicted_reply_ablate_planes) == ("known", "flat", [2, 3])

    @pytest.mark.parametrize("kw, match", [
        (dict(predicted_reply_ablate="first"), "predicted_reply_ablate must be"),
        (dict(predicted_reply_ablate="all", predicted_reply_ablate_kind="mean"), "kind must be"),
        (dict(predicted_reply_ablate="all", predicted_reply_mode="expect"), "argmax"),
        (dict(predicted_reply_ablate="all", predicted_reply_oracle_hex=True), "cannot be combined"),
        (dict(predicted_reply_ablate="all", predicted_reply_correct_prob=0.5), "cannot be combined"),
        (dict(predicted_reply_ablate="all", predicted_reply_ablate_kind="stay"), "predicted decisions only"),
        (dict(predicted_reply_ablate="known", predicted_reply_ablate_kind="stay"), "predicted decisions only"),
        (dict(predicted_reply_ablate="all", predicted_reply_ablate_planes=[4]), "planes"),
        (dict(predicted_reply_ablate="all", predicted_reply_ablate_planes=[]), "planes"),
        (dict(predicted_reply_ablate="all", predicted_reply_ablate_planes=[1, 1]), "planes"),
        (dict(predicted_reply_ablate="all", predicted_reply_ablate_planes=[True]), "planes"),
    ])
    def test_validation(self, kw, match):
        with pytest.raises(ValueError, match=match):
            _cfg(pred="x.pt", **kw)

    def test_needs_the_block(self):
        with pytest.raises(ValueError, match="requires predicted_reply_channels"):
            _cfg(predicted_reply_ablate="all")


# ---------------------------------------------------------------- constructed blocks

def _block(predicted: bool):
    return {(1, 2): Reply(5, 5, 0, 4, True, 6.0, 2.0, predicted),
            (3, 4): Reply(5, 5, 0, 8, False, 0.0, 0.0, predicted),
            (6, 1): Reply(5, 5, 0, 2, True, 10.0, 4.0, predicted)}


class TestConstructed:
    def test_flat_is_the_mean_over_destinations(self):
        feats = _block(True)
        before = {k: v.channels() for k, v in feats.items()}
        out, did = ablate_pred_replies(feats, "all", "flat", (0, 2))
        assert did
        assert {k: v.channels() for k, v in feats.items()} == before   # input untouched
        mean0 = np.mean([4, 8, 2]) / 20.0
        mean2 = np.mean([6.0, 0.0, 10.0]) / 20.0
        for k, v in out.items():
            c = v.channels()
            assert isinstance(v, PredPlanes) and v.predicted
            assert c[0] == pytest.approx(mean0) and c[2] == pytest.approx(mean2)
            assert c[1] == before[k][1] and c[3] == before[k][3]

    def test_zero(self):
        out, did = ablate_pred_replies(_block(False), "known", "zero", (0, 1, 2, 3))
        assert did and all(v.channels() == (0.0, 0.0, 0.0, 0.0) for v in out.values())
        assert all(not v.predicted for v in out.values())

    @pytest.mark.parametrize("which, predicted, applies", [
        ("none", True, False), ("none", False, False),
        ("predicted", True, True), ("predicted", False, False),
        ("known", True, False), ("known", False, True),
        ("all", True, True), ("all", False, True)])
    def test_class_gate(self, which, predicted, applies):
        feats = _block(predicted)
        out, did = ablate_pred_replies(feats, which, "zero", (0, 1, 2, 3))
        assert did == applies
        assert (out is feats) == (not applies)

    def test_stay_skips_known_and_empty(self):
        feats = _block(False)
        out, did = ablate_pred_replies(feats, "predicted", "stay", (0, 1, 2, 3))
        assert out is feats and not did
        assert ablate_pred_replies({}, "all", "flat", (0,)) == ({}, False)

    def test_bad_plane(self):
        with pytest.raises(ValueError, match="outside"):
            ablate_pred_replies(_block(True), "all", "flat", (4,))


# ---------------------------------------------------------------- played states

def _dests(game):
    return {(m["dest_x"], m["dest_y"]) for m in game._cached_rl_moves}


def _stays_prone(rl, mv) -> bool:
    """Restated posture of the RL unit after its representative move, for the
    states these tests play (the stay, a destroyed gyro; a get-up that cannot
    succeed does not occur in them -- the rule itself is tests/test_obs_los_rule.py's)."""
    jump = mv.get("is_jump") or mv.get("jumping")
    return bool(rl.prone and not jump and (mv.get("mp_used", 0) == 0 or rl.gyro_hits >= 2))


def _stay_planes(game) -> dict:
    """Independent stay block: the enemy at its current hex (facing, no move).
    Under ``obs_los_rule`` the line is ``firing.unit_los`` with the RL unit in
    its move's posture and the enemy as it lies; else the standing table."""
    from megamek_gym.sim.firing import unit_los
    rl, opp, board, los = game.rl_unit, game.opp_unit, game.board, game.los_table
    rule = bool(game.obs_los_rule)
    out = {}
    for (hx, hy), mv in representative_moves(game._cached_rl_moves, board, opp.x, opp.y).items():
        d = board.hex_distance(hx, hy, opp.x, opp.y)
        rl_g = _ghost(rl, hx, hy, mv["facing"], mv)
        opp_g = _ghost(opp, opp.x, opp.y, opp.facing, None)
        if rule:
            rl_g.prone = _stays_prone(rl, mv)
            has = bool(unit_los(rl_g, opp_g, board, los)[0])
        else:
            has = los.has_los(hx, hy, opp.x, opp.y)
        e_rl = expected_damage(opp_g, rl_g, board, los) if has else 0.0
        e_op = expected_damage(rl_g, opp_g, board, los) if has else 0.0
        out[(hx, hy)] = (d / 20.0, 1.0 if has else 0.0, e_rl / 20.0, e_op / 20.0)
    return out


def check_block(env, obs, which, kind, planes, base_obs=None) -> str:
    """Assert the env's block on this observation is the ablation of the
    unablated block; returns the decision's class ("predicted" / "known")."""
    game = env._game
    H, W = env.board_height, env.board_width
    block = obs[OBS_SIZE:].reshape(N_PRED, H, W)[BASE:BASE + PRED_REPLY_CHANNELS]
    feats, pred_hex = compute_pred_replies(game, game._cached_rl_moves, env._predictor, obs)
    if base_obs is not None:   # lockstep: the prefix is the unablated env's
        np.testing.assert_array_equal(obs[:OBS_SIZE + BASE * H * W], base_obs[:OBS_SIZE + BASE * H * W])
    cls = "predicted" if next(iter(feats.values())).predicted else "known"
    assert (cls == "predicted") == bool(pred_hex) == (game.rl_moves_first and not game.opp_unit.immobile)
    assert set(feats) == _dests(game)
    want = np.zeros((PRED_REPLY_CHANNELS, H, W), dtype=np.float32)
    for (x, y), r in feats.items():
        want[:, y, x] = r.channels()
    if base_obs is not None:
        bb = base_obs[OBS_SIZE:].reshape(N_PRED, H, W)[BASE:BASE + PRED_REPLY_CHANNELS]
        np.testing.assert_array_equal(bb, want)
    applies = which == "all" or which == cls
    if applies:
        keys = list(feats)
        ys = np.array([k[1] for k in keys]); xs = np.array([k[0] for k in keys])
        stay = _stay_planes(game) if kind == "stay" else None
        for p in planes:
            if kind == "flat":
                vals = np.array([feats[k].channels()[p] for k in keys], dtype=np.float64)
                want[p, ys, xs] = np.float32(vals.mean())
            elif kind == "zero":
                want[p, ys, xs] = 0.0
            else:
                for (x, y) in keys:
                    want[p, y, x] = np.float32(stay[(x, y)][p])
    if kind == "stay" and applies:
        np.testing.assert_allclose(block, want, rtol=1e-6, atol=1e-7)
    else:
        np.testing.assert_array_equal(block, want)
    return cls


ARMS = [("all", "flat", (0, 1, 2, 3)), ("known", "flat", (2, 3)), ("predicted", "flat", (0, 1)),
        ("all", "zero", (0, 1, 2, 3)), ("predicted", "stay", (0, 1, 2, 3)), ("predicted", "stay", (2,))]


class TestPlayed:
    @pytest.mark.parametrize("which, kind, planes", ARMS)
    def test_random_lockstep(self, predictor_ckpt, which, kind, planes):
        base = MegaMekSimEnv(config=_cfg(pred=predictor_ckpt))
        abl = MegaMekSimEnv(config=_cfg(pred=predictor_ckpt, predicted_reply_ablate=which,
                                        predicted_reply_ablate_kind=kind,
                                        predicted_reply_ablate_planes=list(planes)))
        rng = np.random.default_rng(7)
        seen = {"predicted": 0, "known": 0}
        changed = 0
        for s in range(60, 66):
            o1, _ = base.reset(seed=s)
            o2, _ = abl.reset(seed=s)
            done = False
            while not done:
                seen[check_block(abl, o2, which, kind, planes, base_obs=o1)] += 1
                changed += int(not np.array_equal(o1, o2))
                m = base.action_masks()
                a = np.array([rng.choice(np.flatnonzero(m["dest_mask"])), 0])
                o1, _, t1, r1, i1 = base.step(a)
                o2, _, t2, r2, i2 = abl.step(a)
                assert (t1, r1, i1["pred_reply_hit"], i1["pred_reply_valid"]) == \
                    (t2, r2, i2["pred_reply_hit"], i2["pred_reply_valid"])
                done = t1 or r1
        assert seen["predicted"] >= 10 and seen["known"] >= 10
        assert changed > 0
        base.close(); abl.close()

    @pytest.mark.parametrize("which, kind, planes", [ARMS[0], ARMS[4]])
    def test_greedy_policy_states(self, predictor_ckpt, tmp_path, which, kind, planes):
        """States a (random-weight) pred policy plays itself into in the ablated env."""
        cfg = _cfg(pred=predictor_ckpt, predicted_reply_ablate=which, predicted_reply_ablate_kind=kind,
                   predicted_reply_ablate_planes=list(planes))
        pol_cfg = _cfg(pred=predictor_ckpt)
        _save_agent(tmp_path / "pol.pt", pol_cfg, seed=11)
        agent, _, _ = load_spatial_agent(str(tmp_path / "pol.pt"), board_h=17, board_w=16,
                                         device=torch.device("cpu"))
        env = MegaMekSimEnv(config=cfg)
        n = 0
        for s in (3, 4, 5):
            obs, _ = env.reset(seed=s)
            done = False
            while not done:
                check_block(env, obs, which, kind, planes)
                n += 1
                a = select_action_greedy(agent, obs, env.action_masks(), torch.device("cpu"))
                obs, _, te, tr, _ = env.step(a)
                done = te or tr
        assert n >= 10
        env.close()

    def test_off_is_bit_identical(self, predictor_ckpt):
        """'none' with any kind / planes = the env without the keys."""
        e1 = MegaMekSimEnv(config=_cfg(pred=predictor_ckpt))
        e2 = MegaMekSimEnv(config=_cfg(pred=predictor_ckpt, predicted_reply_ablate="none",
                                       predicted_reply_ablate_kind="zero", predicted_reply_ablate_planes=[1]))
        rng = np.random.default_rng(3)
        for s in (8, 9):
            o1, _ = e1.reset(seed=s); o2, _ = e2.reset(seed=s)
            done = False
            while not done:
                np.testing.assert_array_equal(o1, o2)
                m = e1.action_masks()
                a = np.array([rng.choice(np.flatnonzero(m["dest_mask"])), 0])
                o1, r1, t1, u1, _ = e1.step(a); o2, r2, t2, u2, _ = e2.step(a)
                assert (r1, t1, u1) == (r2, t2, u2)
                done = t1 or u1
        e1.close(); e2.close()


class TestStayRule:
    """``stay`` under ``obs_los_rule``: the line at the units' heights as they lie."""

    def test_random_lockstep_rule(self, predictor_ckpt):
        base = MegaMekSimEnv(config=_cfg(pred=predictor_ckpt, obs_los_rule=True))
        abl = MegaMekSimEnv(config=_cfg(pred=predictor_ckpt, obs_los_rule=True, predicted_reply_ablate="predicted",
                                        predicted_reply_ablate_kind="stay"))
        assert abl._game.obs_los_rule
        rng = np.random.default_rng(17)
        seen = {"predicted": 0, "known": 0}
        for s in range(70, 75):
            o1, _ = base.reset(seed=s)
            o2, _ = abl.reset(seed=s)
            done = False
            while not done:
                seen[check_block(abl, o2, "predicted", "stay", (0, 1, 2, 3), base_obs=o1)] += 1
                m = base.action_masks()
                a = np.array([rng.choice(np.flatnonzero(m["dest_mask"])), 0])
                o1, _, t1, r1, _ = base.step(a)
                o2, _, t2, r2, _ = abl.step(a)
                assert (t1, r1) == (t2, r2)
                done = t1 or r1
        assert seen["predicted"] >= 10 and seen["known"] >= 10
        base.close(); abl.close()

    def test_prone_enemy_reads_the_rule(self, predictor_ckpt):
        """A predicted decision with the enemy made prone: the stay block's LOS plane is the
        rule's line to it as it lies, and differs from the standing table somewhere (the
        test reaches the rule's branch)."""
        from megamek_gym.sim.firing import unit_los
        env = MegaMekSimEnv(config=_cfg(pred=predictor_ckpt, obs_los_rule=True, predicted_reply_ablate="predicted",
                                        predicted_reply_ablate_kind="stay"))
        H, W = env.board_height, env.board_width
        rng = np.random.default_rng(5)
        for s in range(1, 40):
            env.reset(seed=s)
            for _ in range(4):
                game = env._game
                if game.rl_moves_first and not game.opp_unit.immobile and not game.opp_unit.prone:
                    game.opp_unit.prone = True
                    raw = game._build_observation()
                    env._last_raw_obs = raw
                    obs = env._flatten(raw)
                    assert check_block(env, obs, "predicted", "stay", (0, 1, 2, 3)) == "predicted"
                    block = obs[OBS_SIZE:].reshape(N_PRED, H, W)[BASE:BASE + PRED_REPLY_CHANNELS]
                    e = game.opp_unit
                    differs = 0
                    for (hx, hy), mv in representative_moves(game._cached_rl_moves, game.board, e.x, e.y).items():
                        rl_g = _ghost(game.rl_unit, hx, hy, mv["facing"], mv)
                        rl_g.prone = _stays_prone(game.rl_unit, mv)
                        line = bool(unit_los(rl_g, e, game.board, game.los_table)[0])
                        assert block[1, hy, hx] == float(line)
                        differs += line != game.los_table.has_los(hx, hy, e.x, e.y)
                    if differs:
                        env.close()
                        return
                    game.opp_unit.prone = False
                m = env.action_masks()
                _, _, te, tr, _ = env.step(np.array([rng.choice(np.flatnonzero(m["dest_mask"])), 0]))
                if te or tr:
                    break
        env.close()
        raise AssertionError("no predicted decision where a prone enemy changes a stay line")


def _known_vs_reach(env, obs) -> list[tuple]:
    """On a known decision: the (hex, plane 0 / 1, reach 1 / 3) entries where the
    predicted-reply block's distance / LOS planes differ from the reach block's
    min range / LOS fraction (the enemy set is one hex there); [] if equal."""
    from megamek_gym.observation import reach_channel_base
    H, W = env.board_height, env.board_width
    planes = obs[OBS_SIZE:].reshape(N_PRED, H, W)
    block = planes[BASE:BASE + PRED_REPLY_CHANNELS]
    rb = reach_channel_base("heuristic", False)
    reach = planes[rb:rb + 5]
    out = []
    for (x, y) in _dests(env._game):
        a = (block[0, y, x], block[1, y, x])
        b = (reach[1, y, x], reach[2, y, x], reach[3, y, x])
        assert b[0] == b[1]                       # min = max range over a one-hex set
        if a != (b[0], b[2]):
            out.append(((x, y), a, (b[0], b[2])))
    return out


class TestKnownPlanesAreReach:
    """The entry's statement: on known decisions planes 0 / 1 equal the reach block's
    channels 1 / 3 (min range, LOS fraction over the one-hex enemy set). Exact with the
    standing table; under ``obs_los_rule`` it holds except at a prone RL unit's own hex,
    where the two blocks read different representative moves (the reply block's: facing
    toward the enemy first, possibly the stay, prone; the reach block's: the encoder's
    lowest-MP group, possibly a get-up in place, standing)."""

    @pytest.mark.parametrize("rule", [False, True])
    def test_played(self, predictor_ckpt, rule):
        env = MegaMekSimEnv(config=_cfg(pred=predictor_ckpt, obs_los_rule=rule))
        rng = np.random.default_rng(23)
        known = 0
        # seeds 30-37 since the ammunition-explosion damage port (2026-12-15): game
        # 32 has an explosion, so it and the games after it (one policy generator)
        # are new trajectories; 30-35 kept 19 known decisions (21 before), 30-37
        # keep the floor of 20 with margin (27)
        for s in range(30, 38):
            obs, _ = env.reset(seed=s)
            done = False
            while not done:
                g = env._game
                if not (g.rl_moves_first and not g.opp_unit.immobile):
                    known += 1
                    diffs = _known_vs_reach(env, obs)
                    if not rule:
                        assert diffs == []
                    else:
                        for (hx, hy), _a, _b in diffs:
                            assert g.rl_unit.prone and (hx, hy) == (g.rl_unit.x, g.rl_unit.y)
                m = env.action_masks()
                obs, _, te, tr, _ = env.step(np.array([rng.choice(np.flatnonzero(m["dest_mask"])), 0]))
                done = te or tr
        assert known >= 20
        env.close()

    def test_rule_prone_own_hex_differs(self, predictor_ckpt):
        """Constructed: the RL unit made prone on known decisions. Off: still equal everywhere.
        On: differs only at its own hex, and on at least one state."""
        found = 0
        for rule in (False, True):
            env = MegaMekSimEnv(config=_cfg(pred=predictor_ckpt, obs_los_rule=rule))
            rng = np.random.default_rng(29)
            for s in range(1, 40):
                env.reset(seed=s)
                for _ in range(6):
                    g = env._game
                    if not (g.rl_moves_first and not g.opp_unit.immobile) and not g.rl_unit.prone:
                        # prone, facing the enemy: the reply block's representative at its
                        # own hex is then the stay (prone)
                        kept_facing = g.rl_unit.facing
                        g.rl_unit.facing = _hex_direction(g.rl_unit.x, g.rl_unit.y, g.opp_unit.x,
                                                          g.opp_unit.y, g.board)
                        g.rl_unit.prone = True
                        raw = g._build_observation()
                        env._last_raw_obs = raw
                        obs = env._flatten(raw)
                        diffs = _known_vs_reach(env, obs)
                        if not rule:
                            assert diffs == []
                        else:
                            assert all(h == (g.rl_unit.x, g.rl_unit.y) for h, _a, _b in diffs)
                            found += len(diffs)
                        g.rl_unit.prone = False
                        g.rl_unit.facing = kept_facing
                        raw = g._build_observation()
                        env._last_raw_obs = raw
                        env._flatten(raw)
                    m = env.action_masks()
                    _, _, te, tr, _ = env.step(np.array([rng.choice(np.flatnonzero(m["dest_mask"])), 0]))
                    if te or tr:
                        break
            env.close()
        assert found > 0


# ---------------------------------------------------------------- trainer / eval / tool

def test_trainer_refuses(tmp_path, predictor_ckpt):
    cfg = _cfg(pred=predictor_ckpt, predicted_reply_ablate="all")
    cfg.save(tmp_path / "c.yaml")
    proc = subprocess.run([sys.executable, str(ROOT / "train_ppo.py"), "--config", "c.yaml"],
                          cwd=tmp_path, capture_output=True, text=True, timeout=300,
                          env={**os.environ, "PYTHONPATH": str(ROOT)})
    assert proc.returncode != 0
    assert "eval-only diagnostic" in proc.stderr
    assert not (tmp_path / "runs").exists() or not any((tmp_path / "runs").iterdir())


def _eval(*args):
    return subprocess.run([sys.executable, str(ROOT / "eval.py"), *args, "--num-episodes", "3",
                           "--deterministic", "--seed", "5", "--cuda", "false", "--megamek-dir", "../megamek"],
                          cwd=ROOT, capture_output=True, text=True, timeout=600,
                          env={**os.environ, "PYTHONPATH": str(ROOT)})


@pytest.fixture(scope="module")
def pol(tmp_path_factory, predictor_ckpt):
    d = tmp_path_factory.mktemp("ablpol")
    run = d / "runs" / "cnn-pol__1__20261207_000000"
    (run / "checkpoints").mkdir(parents=True)
    cfg = _cfg(pred=predictor_ckpt)
    cfg.max_game_rounds = 6
    cfg.predicted_reply_channels_sha256 = file_sha256(predictor_ckpt)
    _save_agent(run / "checkpoints" / "latest.pt", cfg, seed=3)
    return dict(run=run, ckpt=str(run / "checkpoints" / "latest.pt"), dir=d)


def test_eval_noop_reproduces_and_record_names_ablation(pol):
    d = pol["dir"]
    recs = {}
    for arm in ("own", "noop-none", "all-zero"):
        extra = []
        if arm != "own":
            extra = ["--config", pred_ablate.arm_config(pol["ckpt"], arm, str(d / "cfg" / f"{arm}.yaml"))]
        proc = _eval("--checkpoint", pol["ckpt"], "--out", str(d / "rec" / f"{arm}.json"), *extra)
        assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
        recs[arm] = json.loads((d / "rec" / f"{arm}.json").read_text())
    assert recs["noop-none"]["episodes"] == recs["own"]["episodes"]
    assert "pred_reply_ablation" not in recs["own"] and "pred_reply_ablation" not in recs["noop-none"]
    assert recs["all-zero"]["pred_reply_ablation"] == {"decisions": "all", "kind": "zero", "planes": [0, 1, 2, 3]}
    assert not list((pol["run"] / "evals").glob("*")) if (pol["run"] / "evals").exists() else True


def test_eval_refuses_ablation_into_the_runs_evals(pol, tmp_path):
    """An ablated eval is not the checkpoint's own result: eval.py refuses to store it in
    the run's evals/ (no --out / --no-save); --no-save runs it."""
    cfg = pred_ablate.arm_config(pol["ckpt"], "all-flat", str(tmp_path / "all-flat.yaml"))
    proc = _eval("--checkpoint", pol["ckpt"], "--config", cfg)
    assert proc.returncode != 0 and "pass --out" in proc.stdout + proc.stderr
    assert not (pol["run"] / "evals").exists() or not list((pol["run"] / "evals").glob("*"))
    proc = _eval("--checkpoint", pol["ckpt"], "--config", cfg, "--no-save")
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    assert not (pol["run"] / "evals").exists() or not list((pol["run"] / "evals").glob("*"))


def test_tool_configs_and_report(pol, tmp_path):
    for arm, spec in pred_ablate.ARMS.items():
        if spec is None:
            continue
        path = pred_ablate.arm_config(pol["ckpt"], arm, str(tmp_path / f"{arm}.yaml"))
        y = yaml.safe_load(Path(path).read_text())
        assert (y["predicted_reply_ablate"], y["predicted_reply_ablate_kind"],
                y["predicted_reply_ablate_planes"]) == (spec[0], spec[1], spec[2])
        # everything else is the checkpoint's own config
        own = yaml.safe_load(Path(pred_ablate.arm_config(pol["ckpt"], "noop-none", str(tmp_path / "n.yaml"))).read_text())
        for k in own:
            if not k.startswith("predicted_reply_ablate"):
                assert y[k] == own[k], k
    out = tmp_path / "o"
    (out / "records").mkdir(parents=True)

    def rec(w, l, d, valid):
        eps = [{"return": 0.0, "length": 5, "result": r} for r in ["WIN"] * w + ["LOSS"] * l + ["DRAW"] * d]
        return {"summary": {"wins": w, "losses": l, "draws": d, "episodes": w + l + d, "avg_length": 5.0,
                            "pred_reply_acc": 0.5, "pred_reply_valid": valid}, "episodes": eps}
    for tag in ("9401", "9402"):
        for s in (1, 2):
            (out / "records" / f"c-b__{tag}__own__seed{s}.json").write_text(json.dumps(rec(8, 2, 0, 20)))
            (out / "records" / f"c-b__{tag}__all-flat__seed{s}.json").write_text(json.dumps(rec(6, 4, 0, 20)))
    res = tmp_path / "r.json"
    assert pred_ablate.main(["report", str(out), "--json", str(res)]) == 0
    r = json.loads(res.read_text())
    assert r["c-b|own"]["mean"] == 80.0 and r["c-b|all-flat"]["mean"] == 60.0
    assert r["c-b|all-flat"]["D"] == pytest.approx(20.0)


@pytest.mark.parametrize("env_kind, env_planes, check_kind, check_planes", [
    ("zero", (0, 1, 2, 3), "flat", (0, 1, 2, 3)),     # wrong values
    ("flat", (0, 1, 2), "flat", (0, 1, 2, 3)),        # a plane left out
    ("flat", (0, 1, 2, 3), "flat", (0, 1, 2)),        # a plane too many
])
def test_seeded_error_control(predictor_ckpt, env_kind, env_planes, check_kind, check_planes):
    """The checker notices an ablation that is not the one it is told."""
    env = MegaMekSimEnv(config=_cfg(pred=predictor_ckpt, predicted_reply_ablate="all",
                                    predicted_reply_ablate_kind=env_kind,
                                    predicted_reply_ablate_planes=list(env_planes)))
    obs, _ = env.reset(seed=60)
    with pytest.raises(AssertionError):
        check_block(env, obs, "all", check_kind, check_planes)
    env.close()


def test_seeded_error_control_class(predictor_ckpt):
    """... and an ablation applied to the wrong decision class."""
    env = MegaMekSimEnv(config=_cfg(pred=predictor_ckpt, predicted_reply_ablate="known"))
    rng = np.random.default_rng(7)
    obs, _ = env.reset(seed=60)
    caught = 0
    for _ in range(12):
        try:
            check_block(env, obs, "predicted", "flat", (0, 1, 2, 3))
        except AssertionError:
            caught += 1
        m = env.action_masks()
        obs, _, te, tr, _ = env.step(np.array([rng.choice(np.flatnonzero(m["dest_mask"])), 0]))
        if te or tr:
            break
    assert caught > 0
    env.close()
