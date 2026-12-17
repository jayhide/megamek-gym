"""Predicted-reply channels (``predicted_reply_channels``).

Covers: config validation, channel layout / agent sizing, the predictor's
checkpoint checks, the env's block against the oracle's geometry (the
observation prefix is the reach-on observation; the block is nonzero
exactly on reachable hexes; distance / LOS match the predicted hex, which
lies in the reach mask and never on the candidate; with a perfect
predictor the distance / LOS planes equal the oracle's; on moves-second
rounds the block is the oracle's moves-second block), the online accuracy
info fields, the oracle's ``encode_game`` path, the batched head against
the per-row head, the valid-only auxiliary path, the trainer's info helper
and checkpoint loading with the extra channels.  ``predicted_reply_mode``
(``TestModes``): the "expect" block is the weighted mixture of the argmax
path's per-hex planes over the predictor's top-k (and the argmax block at
top-k 1); the "conf" block is the argmax block plus the top-1 probability
(1.0 on moves-second rounds); both keep the argmax hex as the diagnostic
and encode / load with their own widths.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest
import torch

from megamek_gym.agent import SpatialHierarchicalAgent, aux_enemy_loss, load_spatial_agent, spatial_agent_kwargs
from megamek_gym.config import MegaMekConfig
from megamek_gym.observation import (BOARD_CHANNELS, OBS_SIZE, PRED_REPLY_CHANNELS, PRED_REPLY_CONF_CHANNELS,
                                     REACH_CHANNELS, REPLY_CHANNELS, board_channels_for_jump_mode,
                                     pred_reply_block_channels, pred_reply_channel_base, reach_channel_base)
from megamek_gym.sim.env import MegaMekSimEnv
from megamek_gym.sim.pred_reply import (MIN_WEIGHT, PredPlanes, ReplyPredictor, cheapest_moves_by_hex,
                                        compute_pred_replies, enemy_legal_moves)
from megamek_gym.sim.reach import compute_reach
from megamek_gym.sim.reply import predict_replies
from train_ppo import pred_hits_from_info

WOODLAND = "Map Set 6/16x17 BattleForce 2"
N_PRED = BOARD_CHANNELS + REACH_CHANNELS + PRED_REPLY_CHANNELS


def _cfg(pred="", reach=True, **kw):
    kw.setdefault("rl_unit", "Preta C-PRT-O Invictus")
    kw.setdefault("opponent_unit", ["Hunchback HBK-4G"])
    kw.setdefault("hidden_size", 64)
    cfg = MegaMekConfig(backend="sim", board=WOODLAND, randomize_start=True,
                        max_game_rounds=30, enemy_reach_channels=reach,
                        predicted_reply_channels=pred, **kw)
    cfg.megamek_dir = "../megamek"
    return cfg


def _save_agent(path, cfg, seed=0):
    torch.manual_seed(seed)
    agent = SpatialHierarchicalAgent(board_h=17, board_w=16, **spatial_agent_kwargs(dataclasses.asdict(cfg)))
    torch.save({"model": agent.state_dict(), "config": dataclasses.asdict(cfg), "global_step": 0}, path)
    return agent


@pytest.fixture(scope="module")
def predictor_ckpt(tmp_path_factory):
    """A (random-weight) checkpoint with the layout a real predictor has:
    reach on, auxiliary head, no predicted-reply block."""
    path = tmp_path_factory.mktemp("pred") / "latest.pt"
    _save_agent(path, _cfg(aux_enemy_coef=0.1))
    return str(path)


@pytest.fixture(scope="module")
def env(predictor_ckpt):
    e = MegaMekSimEnv(config=_cfg(pred=predictor_ckpt))
    yield e
    e.close()


@pytest.fixture(scope="module")
def reach_env():
    e = MegaMekSimEnv(config=_cfg())
    yield e
    e.close()


def _random_step(env, rng):
    m = env.action_masks()
    idx = rng.choice(np.flatnonzero(m["dest_mask"]))
    return env.step(np.array([idx, 0])), idx


class TestConfig:
    def test_default_off_and_roundtrip(self, tmp_path):
        assert MegaMekConfig().predicted_reply_channels == ""
        on = _cfg(pred="runs/x/checkpoints/latest.pt")
        on.save(tmp_path / "c.yaml")
        assert MegaMekConfig.load(tmp_path / "c.yaml").predicted_reply_channels == "runs/x/checkpoints/latest.pt"

    def test_validation(self):
        with pytest.raises(ValueError, match="predicted_reply_channels"):
            MegaMekConfig(backend="java", enemy_reach_channels=False,
                          predicted_reply_channels="x.pt")
        with pytest.raises(ValueError, match="enemy_reach_channels"):
            _cfg(pred="x.pt", reach=False)
        with pytest.raises(ValueError, match="princess_reply_channels"):
            _cfg(pred="x.pt", princess_reply_channels=True)
        with pytest.raises(ValueError, match="one opponent"):
            MegaMekConfig(backend="sim", num_opponents=2, enemy_reach_channels=False,
                          opponent_unit=["Locust LCT-1V", "Locust LCT-1V"], predicted_reply_channels="x.pt")

    def test_mode_and_top_k(self, tmp_path):
        assert MegaMekConfig().predicted_reply_mode == "argmax"
        assert MegaMekConfig().predicted_reply_top_k == 5
        for mode in ("argmax", "expect", "conf"):
            c = _cfg(pred="x.pt", predicted_reply_mode=mode, predicted_reply_top_k=3)
            c.save(tmp_path / f"{mode}.yaml")
            back = MegaMekConfig.load(tmp_path / f"{mode}.yaml")
            assert back.predicted_reply_mode == mode and back.predicted_reply_top_k == 3
        with pytest.raises(ValueError, match="predicted_reply_mode"):
            _cfg(pred="x.pt", predicted_reply_mode="softmax")
        with pytest.raises(ValueError, match="predicted_reply_top_k"):
            _cfg(pred="x.pt", predicted_reply_mode="expect", predicted_reply_top_k=0)


class TestLayout:
    def test_channel_counts(self):
        assert board_channels_for_jump_mode("heuristic", False, True, True) == N_PRED
        assert board_channels_for_jump_mode("action", True, True, True) == \
            BOARD_CHANNELS + 3 + REPLY_CHANNELS + REACH_CHANNELS + PRED_REPLY_CHANNELS
        assert pred_reply_channel_base("heuristic", False, True) == BOARD_CHANNELS + REACH_CHANNELS
        assert pred_reply_channel_base("heuristic", False, False) == BOARD_CHANNELS
        assert pred_reply_channel_base("action", True, True) == BOARD_CHANNELS + 3 + REPLY_CHANNELS + REACH_CHANNELS

    def test_agent_kwargs(self):
        kw = spatial_agent_kwargs(dataclasses.asdict(_cfg(pred="x.pt")))
        assert kw["cnn_channels"] == N_PRED
        assert kw["enemy_mask_channel"] == reach_channel_base("heuristic")  # reach block unchanged
        assert spatial_agent_kwargs({})["cnn_channels"] == BOARD_CHANNELS

    def test_conf_layout(self):
        assert pred_reply_block_channels() == PRED_REPLY_CHANNELS
        assert pred_reply_block_channels(True) == PRED_REPLY_CHANNELS + PRED_REPLY_CONF_CHANNELS == 5
        assert board_channels_for_jump_mode("heuristic", False, True, True, True) == N_PRED + 1
        assert board_channels_for_jump_mode("heuristic", False, True, False, True) == BOARD_CHANNELS + REACH_CHANNELS
        for mode, n in (("argmax", N_PRED), ("expect", N_PRED), ("conf", N_PRED + 1)):
            kw = spatial_agent_kwargs(dataclasses.asdict(_cfg(pred="x.pt", predicted_reply_mode=mode)))
            assert kw["cnn_channels"] == n and kw["enemy_mask_channel"] == reach_channel_base("heuristic")
        # the mode is irrelevant without the predictor
        assert spatial_agent_kwargs({"predicted_reply_mode": "conf"})["cnn_channels"] == BOARD_CHANNELS


class TestPredictorChecks:
    def test_missing_file(self):
        with pytest.raises(FileNotFoundError):
            ReplyPredictor("/nonexistent/latest.pt", 17, 16, BOARD_CHANNELS + REACH_CHANNELS, "heuristic")

    def test_rejects_checkpoint_without_head_or_reach(self, tmp_path):
        no_head = tmp_path / "nohead.pt"
        _save_agent(no_head, _cfg())
        with pytest.raises(ValueError, match="auxiliary"):
            ReplyPredictor(str(no_head), 17, 16, BOARD_CHANNELS + REACH_CHANNELS, "heuristic")
        no_reach = tmp_path / "noreach.pt"
        _save_agent(no_reach, _cfg(reach=False, aux_enemy_coef=0.1))
        with pytest.raises(ValueError, match="enemy_reach_channels"):
            ReplyPredictor(str(no_reach), 17, 16, BOARD_CHANNELS, "heuristic")

    def test_rejects_layout_mismatch(self, predictor_ckpt):
        with pytest.raises(ValueError, match="board channels"):
            ReplyPredictor(predictor_ckpt, 17, 16, BOARD_CHANNELS, "heuristic")
        with pytest.raises(ValueError, match="jump_mode"):
            ReplyPredictor(predictor_ckpt, 17, 16, BOARD_CHANNELS + REACH_CHANNELS, "action")

    def test_env_rejects_bad_path(self):
        with pytest.raises(FileNotFoundError):
            MegaMekSimEnv(config=_cfg(pred="/nonexistent/latest.pt"))

    def test_sha256_checked_at_load(self, predictor_ckpt):
        """predicted_reply_channels_sha256 (train_queue.py writes it into a
        chained entry's config copy): the right hash loads, a wrong one fails
        loudly in the predictor and through the env."""
        import hashlib
        from pathlib import Path
        sha = hashlib.sha256(Path(predictor_ckpt).read_bytes()).hexdigest()
        rp = ReplyPredictor(predictor_ckpt, 17, 16, BOARD_CHANNELS + REACH_CHANNELS, "heuristic",
                            expected_sha256=sha)
        assert rp.path == predictor_ckpt
        ReplyPredictor(predictor_ckpt, 17, 16, BOARD_CHANNELS + REACH_CHANNELS, "heuristic",
                       expected_sha256=sha.upper())
        with pytest.raises(ValueError, match="has sha256 " + sha):
            ReplyPredictor(predictor_ckpt, 17, 16, BOARD_CHANNELS + REACH_CHANNELS, "heuristic",
                           expected_sha256="0" * 64)
        with pytest.raises(ValueError, match="predicted_reply_channels_sha256"):
            MegaMekSimEnv(config=_cfg(pred=predictor_ckpt,
                                      predicted_reply_channels_sha256="0" * 64))
        e = MegaMekSimEnv(config=_cfg(pred=predictor_ckpt, predicted_reply_channels_sha256=sha))
        assert e._predictor is not None
        e.close()

    def test_relative_path_resolution_order(self, tmp_path, monkeypatch):
        """A stored ``runs/…`` path: the working directory first (the trainer's
        case), then the checkout, then the main checkout of a git worktree;
        an absolute path as given; nothing found = unchanged, base None."""
        import shutil
        import subprocess
        from megamek_gym.sim.pred_reply import resolve_predictor_path
        if shutil.which("git") is None:
            pytest.skip("git not installed")
        rel = "runs/queue__x/checkpoints/03_pred.pt"
        main = tmp_path / "main"
        main.mkdir()
        git = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]
        subprocess.run(git + ["init", "-q", str(main)], check=True)
        (main / "f").write_text("x")
        subprocess.run(git + ["-C", str(main), "add", "f"], check=True)
        subprocess.run(git + ["-C", str(main), "commit", "-q", "-m", "c"], check=True)
        wt = tmp_path / "wt"
        subprocess.run(git + ["-C", str(main), "worktree", "add", "-q", "--detach", str(wt)], check=True)
        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir()
        monkeypatch.chdir(elsewhere)

        assert resolve_predictor_path(rel, checkout=wt) == (rel, None)
        (main / rel).parent.mkdir(parents=True)
        (main / rel).write_bytes(b"main")
        found, base = resolve_predictor_path(rel, checkout=wt)
        assert base == "main checkout" and Path(found).read_bytes() == b"main"
        (wt / rel).parent.mkdir(parents=True)
        (wt / rel).write_bytes(b"wt")
        assert resolve_predictor_path(rel, checkout=wt) == (str(wt / rel), "checkout")
        (elsewhere / rel).parent.mkdir(parents=True)
        (elsewhere / rel).write_bytes(b"cwd")
        assert resolve_predictor_path(rel, checkout=wt) == (rel, "cwd")
        assert resolve_predictor_path(str(main / rel), checkout=wt) == (str(main / rel), "absolute")
        # not a git checkout: no main-checkout base, no error
        plain = tmp_path / "plain"
        plain.mkdir()
        assert resolve_predictor_path("runs/none.pt", checkout=plain) == ("runs/none.pt", None)

    def test_relative_path_loads_from_elsewhere_with_sha256(self, predictor_ckpt, tmp_path, monkeypatch):
        """The predictor stored relative to a checkout loads from another
        working directory, and the sha256 check applies to the file found."""
        import hashlib
        import shutil
        from megamek_gym.sim import pred_reply
        root = tmp_path / "checkout"
        rel = "runs/queue__x/checkpoints/03_pred.pt"
        (root / rel).parent.mkdir(parents=True)
        shutil.copy(predictor_ckpt, root / rel)
        orig = pred_reply.resolve_predictor_path
        monkeypatch.setattr(pred_reply, "resolve_predictor_path", lambda p: orig(p, checkout=root))
        env_cfg = _cfg(pred=rel)
        env_cfg.megamek_dir = str(Path(env_cfg.megamek_dir).resolve())   # before the chdir
        monkeypatch.chdir(tmp_path)
        sha = hashlib.sha256((root / rel).read_bytes()).hexdigest()
        rp = ReplyPredictor(rel, 17, 16, BOARD_CHANNELS + REACH_CHANNELS, "heuristic", expected_sha256=sha)
        assert rp.path == str(root / rel)
        with pytest.raises(ValueError, match="has sha256 " + sha):
            ReplyPredictor(rel, 17, 16, BOARD_CHANNELS + REACH_CHANNELS, "heuristic",
                           expected_sha256="0" * 64)
        e = MegaMekSimEnv(config=dataclasses.replace(env_cfg, predicted_reply_channels_sha256=sha))
        assert e._predictor is not None and e._predictor.path == str(root / rel)
        e.close()
        # control: without the checkout base the stored path is not found
        monkeypatch.setattr(pred_reply, "resolve_predictor_path", lambda p: orig(p, checkout=tmp_path / "none"))
        with pytest.raises(FileNotFoundError, match="tried the working directory"):
            ReplyPredictor(rel, 17, 16, BOARD_CHANNELS + REACH_CHANNELS, "heuristic")

    def test_sha256_needs_the_checkpoint(self):
        assert MegaMekConfig().predicted_reply_channels_sha256 == ""
        with pytest.raises(ValueError, match="requires predicted_reply_channels"):
            _cfg(predicted_reply_channels_sha256="ab" * 32)


class TestEnvBlock:
    def test_obs_size_and_prefix_is_reach_observation(self, env, reach_env):
        """The predicted-reply block is last: everything before it is exactly
        the reach-on observation of the same game — the predictor's input."""
        H, W = env.board_height, env.board_width
        rng = np.random.default_rng(0)
        for s in (3, 4):
            obs, _ = env.reset(seed=s)
            obs2, _ = reach_env.reset(seed=s)
            assert obs.shape[0] == OBS_SIZE + N_PRED * H * W == env.observation_space.shape[0]
            np.testing.assert_array_equal(obs[:obs2.shape[0]], obs2)
            for _ in range(4):
                m = env.action_masks()
                idx = rng.choice(np.flatnonzero(m["dest_mask"]))
                obs, _, te, tr, _ = env.step(np.array([idx, 0]))
                obs2, _, te2, tr2, _ = reach_env.step(np.array([idx, 0]))
                np.testing.assert_array_equal(obs[:obs2.shape[0]], obs2)
                assert (te, tr) == (te2, tr2)
                if te or tr:
                    break

    def test_block_geometry(self, env):
        """Nonzero exactly on reachable hexes; the predicted hex is in the reach
        mask and not the candidate; distance / LOS planes match that hex."""
        H, W = env.board_height, env.board_width
        base = pred_reply_channel_base("heuristic", False, True)
        rng = np.random.default_rng(1)
        n_first = 0
        for s in range(20, 26):
            obs, _ = env.reset(seed=s)
            done = False
            while not done:
                game = env._game
                board = obs[OBS_SIZE:].reshape(N_PRED, H, W)
                reach_mask = board[13] > 0
                enemy_mask = board[reach_channel_base("heuristic")] > 0
                for c in range(PRED_REPLY_CHANNELS):
                    assert np.all(board[base + c][~reach_mask] == 0.0)
                assert np.all(board[base][reach_mask] > 0.0)  # distance ≥ 1 everywhere reachable
                if game.rl_moves_first and env._pred_hex_by_dest:
                    n_first += 1
                    assert set(env._pred_hex_by_dest) == {(x, y) for y in range(H) for x in range(W) if reach_mask[y, x]}
                    for (hx, hy), e in env._pred_hex_by_dest.items():
                        ey, ex = divmod(e, W)
                        assert enemy_mask[ey, ex] and (ex, ey) != (hx, hy)
                        assert board[base, hy, hx] == pytest.approx(game.board.hex_distance(hx, hy, ex, ey) / 20.0)
                        assert board[base + 1, hy, hx] == (1.0 if game.los_table.has_los(hx, hy, ex, ey) else 0.0)
                        if board[base + 1, hy, hx] == 0.0:
                            assert board[base + 2, hy, hx] == 0.0 and board[base + 3, hy, hx] == 0.0
                (obs, _, te, tr, _), _ = _random_step(env, rng)
                done = te or tr
        assert n_first >= 10

    def test_moves_second_block_is_oracle_block(self, env):
        """When the enemy's hex is known the block is the oracle's moves-second block."""
        H, W = env.board_height, env.board_width
        base = pred_reply_channel_base("heuristic", False, True)
        rng = np.random.default_rng(2)
        n = 0
        for s in range(30, 36):
            obs, _ = env.reset(seed=s)
            done = False
            while not done:
                game = env._game
                if not game.rl_moves_first:
                    assert env._pred_hex_by_dest == {}
                    rep = predict_replies(game, game._cached_rl_moves)
                    board = obs[OBS_SIZE:].reshape(N_PRED, H, W)
                    for (x, y), r in rep.items():
                        assert not r.predicted
                        np.testing.assert_allclose(board[base:base + 4, y, x], r.channels(), rtol=1e-6)
                    n += 1
                (obs, _, te, tr, _), _ = _random_step(env, rng)
                done = te or tr
        assert n >= 10

    def test_perfect_predictor_matches_oracle_geometry(self, env, monkeypatch):
        """Feeding the oracle's reply hex through the predicted-reply path gives
        the oracle's distance and LOS planes (facing / movement guesses only
        touch the damage planes)."""
        W = env.board_width
        for s in range(41, 60):
            obs, _ = env.reset(seed=s)
            game = env._game
            if game.rl_moves_first and env._pred_hex_by_dest:
                break
        assert game.rl_moves_first
        legal = game._cached_rl_moves
        rep = predict_replies(game, legal)
        oracle_flat = {k: r.y * W + r.x for k, r in rep.items()}

        def perfect(obs_prefix, cand_idx):
            return np.array([oracle_flat[divmod(int(c), W)[::-1]] for c in cand_idx])

        monkeypatch.setattr(env._predictor, "predict", perfect)
        feats, pred_hex = compute_pred_replies(game, legal, env._predictor, obs)
        assert pred_hex == oracle_flat
        for k, r in rep.items():
            f = feats[k]
            assert f.predicted and (f.x, f.y) == (r.x, r.y)
            assert f.dist == r.dist and f.los == r.los

    def test_info_fields(self, env):
        """pred_reply_valid is aux_valid; pred_reply_hit says whether the
        prediction for the chosen destination was the enemy's actual hex.
        Except in a round the enemy is immobile when the RL unit decides (shut
        down, or since the pilot-damage merge an unconscious pilot): it cannot
        move, so the predicted-reply block predicts nothing (its hex is known,
        as in a moves-second round) while the auxiliary head still has its
        target (with the MoveToContact port, 2026-11-28, seed 286 of the window
        286-295 has such a round, none in seeds 0-285; on the merged sim-fix
        batch before it seed 152 of the window 146-155 had one: the skid rule alone had it in seed
        146, the unmoved-enemy estimate alone in seeds 172-181 (none in
        112-171); seed 112 after the herding merge, 2026-11-27, seed 56
        before. The board is BattleForce 2, whose paved road now rolls, and
        Princess's moves changed with the unmoved-enemy estimate, so every
        seeded game here is a new trajectory). With the hull-breach port
        (2026-11-29: breach rolls, Java's damage for a fall on entering water,
        the piloting rolls at the end of the movement phase: BattleForce 2
        games are new trajectories again) the window was 96-105; none of the
        62 windows 286-905 had such a round. With the fall of a failed
        stand-up after a fall entering water (2026-12-15, T-006: BattleForce 2
        games with one are new trajectories) the window is 266-275, the first
        of the windows 96-275 with such a round. With the merged Java's fire
        control (2026-12-16-port-fire-control: new trajectories) each game
        draws its random moves from its own generator (``default_rng(seed)``),
        so a window is found seed by seed: seed 32 (window 23-32) is the
        second of seeds 0-399 with such a round (19, 32, 108, ...). Since
        T-880 (Java's deployment facings and initiative roll: other dice) seed
        82 (window 73-82) is the first of seeds 0-199 with such a round (82,
        125)."""
        W = env.board_width
        n_valid = n_hit = n_immobile = 0
        for s in range(73, 83):
            rng = np.random.default_rng(s)
            obs, info = env.reset(seed=s)
            assert info["pred_reply_valid"] == 0 and info["pred_reply_hit"] == 0
            done = False
            while not done:
                pred_map = dict(env._pred_hex_by_dest)
                enemy_immobile = env._game.opp_unit.immobile
                (obs, _, te, tr, info), idx = _random_step(env, rng)
                done = te or tr
                if enemy_immobile:
                    assert not pred_map and info["pred_reply_valid"] == 0
                    n_immobile += info["aux_valid"]
                    continue
                assert info["pred_reply_valid"] == info["aux_valid"]
                if info["pred_reply_valid"]:
                    n_valid += 1
                    expect = pred_map[divmod(int(idx), W)[::-1]] == info["aux_target"]
                    assert info["pred_reply_hit"] == int(expect)
                    n_hit += info["pred_reply_hit"]
                else:
                    assert info["pred_reply_hit"] == 0
        assert n_valid >= 20
        assert n_immobile >= 1          # the exception was exercised (seed 82)

    def test_encode_game_matches_env_obs(self, env):
        obs, _ = env.reset(seed=5)
        enc = env.encode_game(env._game, env._last_raw_obs)
        np.testing.assert_array_equal(enc.obs, obs)

    def test_reach_block_unchanged_by_shared_enumeration(self, env):
        obs, _ = env.reset(seed=6)
        game = env._game
        a = compute_reach(game, game._cached_rl_moves)
        b = compute_reach(game, game._cached_rl_moves, enemy_moves=enemy_legal_moves(game))
        np.testing.assert_array_equal(a, b)

    def test_cheapest_moves_by_hex(self):
        moves = [dict(dest_x=1, dest_y=1, mp_used=3, is_jump=True),
                 dict(dest_x=1, dest_y=1, mp_used=5),
                 dict(dest_x=1, dest_y=1, mp_used=4),
                 dict(dest_x=2, dest_y=1, mp_used=1)]
        best = cheapest_moves_by_hex(moves)
        assert best[(1, 1)]["mp_used"] == 4 and not best[(1, 1)].get("is_jump")
        assert best[(2, 1)]["mp_used"] == 1


class TestAgent:
    def test_batched_head_equals_per_row(self, reach_env):
        cfg = _cfg(aux_enemy_coef=0.1)
        torch.manual_seed(1)
        agent = SpatialHierarchicalAgent(board_h=17, board_w=16, **spatial_agent_kwargs(dataclasses.asdict(cfg)))
        obs, _ = reach_env.reset(seed=7)
        obs_t = torch.as_tensor(obs[None], dtype=torch.float32)
        dests = torch.as_tensor(np.flatnonzero(reach_env.action_masks()["dest_mask"])[:12])
        with torch.no_grad():
            many = agent.predict_enemy_hex(obs_t, dests)
            rows = torch.cat([agent.aux_enemy_logits(obs_t, d[None]) for d in dests])
        torch.testing.assert_close(many, rows)
        mask = agent.enemy_mask(obs_t)[0]
        assert torch.all(many[:, ~mask] <= -1e7)
        with pytest.raises(ValueError, match="single"):
            agent.predict_enemy_hex(obs_t.repeat(2, 1), dests)

    def test_valid_only_aux_path(self, reach_env):
        cfg = _cfg(aux_enemy_coef=0.1)
        torch.manual_seed(2)
        agent = SpatialHierarchicalAgent(board_h=17, board_w=16, **spatial_agent_kwargs(dataclasses.asdict(cfg)))
        obs_list, dm, fm = [], [], []
        for s in range(4):
            o, _ = reach_env.reset(seed=100 + s)
            m = reach_env.action_masks()
            obs_list.append(o); dm.append(m["dest_mask"]); fm.append(m["facing_mask"])
        obs_t = torch.as_tensor(np.stack(obs_list), dtype=torch.float32)
        dm_t = torch.as_tensor(np.stack(dm)); fm_t = torch.as_tensor(np.stack(fm))
        valid = torch.tensor([True, False, True, False])
        torch.manual_seed(0)
        a, lp, ent, v, full = agent.get_action_and_value(obs_t, dm_t, fm_t, return_aux=True)
        _, lp2, _, _, part = agent.get_action_and_value(obs_t, dm_t, fm_t, action=a, return_aux=True,
                                                        aux_valid=valid)
        torch.testing.assert_close(lp, lp2)
        torch.testing.assert_close(part[valid], full[valid])
        assert torch.all(part[~valid] == 0)
        target = full.argmax(1)
        l1, acc1, n1 = aux_enemy_loss(full, target, valid)
        l2, acc2, n2 = aux_enemy_loss(part, target, valid)
        torch.testing.assert_close(l1, l2); assert n1 == n2 == 2 and acc1 == acc2
        l2.backward()
        assert agent.aux_head.out.weight.grad is not None
        l0, _, n0 = aux_enemy_loss(*agent.get_action_and_value(
            obs_t, dm_t, fm_t, action=a, return_aux=True, aux_valid=torch.zeros(4, dtype=torch.bool))[4:],
            target, torch.zeros(4, dtype=torch.bool))
        assert float(l0) == 0.0 and n0 == 0

    def test_agent_builds_from_checkpoint_config(self, env, tmp_path):
        cfg = _cfg(pred=env._pred_reply_path)
        path = tmp_path / "policy.pt"
        _save_agent(path, cfg)
        loaded, ckpt, _ = load_spatial_agent(path, board_h=17, board_w=16, device=torch.device("cpu"))
        assert loaded.cnn_channels == N_PRED and loaded.aux_head is None
        obs, _ = env.reset(seed=8)
        m = env.action_masks()
        with torch.no_grad():
            act = loaded.greedy_action(torch.as_tensor(obs[None], dtype=torch.float32),
                                       torch.as_tensor(m["dest_mask"][None]),
                                       torch.as_tensor(m["facing_mask"][None]))
        assert act.shape == (1, 2) and m["dest_mask"][int(act[0, 0])]
        # the policy's config carries the predictor path for eval.py
        assert MegaMekConfig(**ckpt["config"]).predicted_reply_channels == env._pred_reply_path


class TestTrainerHelper:
    def test_pred_hits_from_info_with_final_info_overlay(self):
        info = {"pred_reply_hit": np.array([1, 0, 0]), "pred_reply_valid": np.array([1, 1, 0]),
                "final_info": {"pred_reply_hit": np.array([0, 1, 0]), "pred_reply_valid": np.array([0, 1, 0]),
                               "_pred_reply_hit": np.array([False, True, False])},
                "_final_info": np.array([False, True, False])}
        hit, valid = pred_hits_from_info(info, 3)
        np.testing.assert_array_equal(hit, [1, 1, 0])
        np.testing.assert_array_equal(valid, [True, True, False])
        hit, valid = pred_hits_from_info({}, 2)
        assert not valid.any() and not hit.any()


@pytest.fixture(scope="module")
def expect_env(predictor_ckpt):
    e = MegaMekSimEnv(config=_cfg(pred=predictor_ckpt, predicted_reply_mode="expect", predicted_reply_top_k=4))
    yield e
    e.close()


@pytest.fixture(scope="module")
def conf_env(predictor_ckpt):
    e = MegaMekSimEnv(config=_cfg(pred=predictor_ckpt, predicted_reply_mode="conf"))
    yield e
    e.close()


def _lockstep(envs, seed, rng, max_steps=40):
    """Yield (obs per env, game) along one random trajectory played identically
    in every env (same seed, same actions; the sim is deterministic given both)."""
    obs = {k: e.reset(seed=seed)[0] for k, e in envs.items()}
    ref = next(iter(envs.values()))
    for _ in range(max_steps):
        yield obs, ref._game
        m = ref.action_masks()
        a = np.array([rng.choice(np.flatnonzero(m["dest_mask"])), 0])
        done = False
        for k, e in envs.items():
            obs[k], _, te, tr, _ = e.step(a)
            done = done or te or tr
        if done:
            return


class TestModes:
    def test_obs_sizes(self, env, expect_env, conf_env):
        H, W = env.board_height, env.board_width
        assert expect_env.observation_space.shape[0] == env.observation_space.shape[0] == OBS_SIZE + N_PRED * H * W
        assert conf_env.observation_space.shape[0] == OBS_SIZE + (N_PRED + 1) * H * W

    def test_conf_block_is_argmax_block_plus_top1_probability(self, env, conf_env):
        H, W = env.board_height, env.board_width
        base = pred_reply_channel_base("heuristic", False, True)
        rng = np.random.default_rng(11)
        n_first = n_second = 0
        for s in (70, 71, 72, 73, 74):
            for obs, game in _lockstep({"a": env, "c": conf_env}, s, rng):
                A = obs["a"][OBS_SIZE:].reshape(N_PRED, H, W)
                C = obs["c"][OBS_SIZE:].reshape(N_PRED + 1, H, W)
                np.testing.assert_array_equal(C[:base + 4], A)
                reach = A[13] > 0
                conf = C[base + 4]
                assert np.all(conf[~reach] == 0.0)
                if game.rl_moves_first and env._pred_hex_by_dest:
                    n_first += 1
                    assert conf_env._pred_hex_by_dest == env._pred_hex_by_dest
                    keys = list(env._pred_hex_by_dest)
                    cand = np.array([y * W + x for x, y in keys])
                    hexes, probs = env._predictor.predict_dist(obs["a"], cand, 1)
                    for (x, y), h, p in zip(keys, hexes[:, 0], probs[:, 0]):
                        assert int(h) == env._pred_hex_by_dest[(x, y)]
                        assert conf[y, x] == pytest.approx(float(p), rel=1e-5)
                        assert 0.0 < conf[y, x] <= 1.0
                elif reach.any():
                    n_second += 1
                    assert conf_env._pred_hex_by_dest == {}
                    assert np.all(conf[reach] == 1.0)
        assert n_first >= 10 and n_second >= 5

    def test_expect_block_is_weighted_mixture_of_per_hex_planes(self, env, expect_env, monkeypatch):
        """The "expect" planes equal the mixture, over the predictor's top-k
        hexes (weights < MIN_WEIGHT dropped, renormalised), of the planes the
        argmax path computes for each of those hexes."""
        H, W = env.board_height, env.board_width
        base = pred_reply_channel_base("heuristic", False, True)
        rng = np.random.default_rng(12)
        n_first = n_second = n_multi = 0
        for s in (80, 81, 82):
            for obs, game in _lockstep({"a": env, "e": expect_env}, s, rng):
                A = obs["a"][OBS_SIZE:].reshape(N_PRED, H, W)
                E = obs["e"][OBS_SIZE:].reshape(N_PRED, H, W)
                np.testing.assert_array_equal(E[:base], A[:base])  # prefix unchanged
                reach = A[13] > 0
                assert np.all(E[base:][:, ~reach] == 0.0)
                if not (game.rl_moves_first and env._pred_hex_by_dest):
                    if reach.any():
                        n_second += 1
                        np.testing.assert_array_equal(E, A)  # known hex: the same block
                    continue
                n_first += 1
                assert expect_env._pred_hex_by_dest == env._pred_hex_by_dest
                legal = game._cached_rl_moves
                keys = list(env._pred_hex_by_dest)
                cand = np.array([y * W + x for x, y in keys])
                hexes, probs = env._predictor.predict_dist(obs["a"], cand, expect_env._pred_top_k)
                assert hexes.shape == probs.shape == (len(keys), expect_env._pred_top_k)
                assert np.all(np.diff(probs, axis=1) <= 1e-7) and np.all(probs.sum(1) <= 1 + 1e-5)
                per_col = []
                for j in range(hexes.shape[1]):
                    col = {k: int(h) for k, h in zip(keys, hexes[:, j])}
                    monkeypatch.setattr(env._predictor, "predict",
                                        lambda o, c, col=col: np.array([col[divmod(int(i), W)[::-1]] for i in c]))
                    feats, _ = compute_pred_replies(game, legal, env._predictor, obs["a"], mode="argmax")
                    per_col.append(feats)
                monkeypatch.undo()
                for r, (x, y) in enumerate(keys):
                    planes, weights = [], []
                    for j in range(hexes.shape[1]):
                        if planes and probs[r, j] < MIN_WEIGHT:
                            break
                        planes.append(per_col[j][(x, y)].channels())
                        weights.append(probs[r, j])
                    n_multi += len(planes) > 1
                    w = np.asarray(weights) / sum(weights)
                    expected = np.asarray(planes).T @ w
                    np.testing.assert_allclose(E[base:base + 4, y, x], expected, rtol=1e-5, atol=1e-7)
        assert n_first >= 10 and n_second >= 5 and n_multi >= 20

    def test_expect_top_k_one_is_argmax(self, env):
        obs, _ = env.reset(seed=90)
        for s in range(91, 110):
            if env._game.rl_moves_first and env._pred_hex_by_dest:
                break
            obs, _ = env.reset(seed=s)
        game = env._game
        legal = game._cached_rl_moves
        a, pa = compute_pred_replies(game, legal, env._predictor, obs, mode="argmax")
        e, pe = compute_pred_replies(game, legal, env._predictor, obs, mode="expect", top_k=1)
        c, pc = compute_pred_replies(game, legal, env._predictor, obs, mode="conf")
        assert pa == pe == pc and set(a) == set(e) == set(c)
        for k in a:
            assert isinstance(e[k], PredPlanes) and e[k].predicted
            np.testing.assert_allclose(e[k].channels(), a[k].channels(), rtol=1e-6)
            assert c[k].channels()[:4] == a[k].channels() and 0 < c[k].channels()[4] <= 1
        with pytest.raises(ValueError, match="predicted_reply_mode"):
            compute_pred_replies(game, legal, env._predictor, obs, mode="softmax")

    def test_encode_game_matches_env_obs(self, expect_env, conf_env):
        for e, seed in ((expect_env, 13), (conf_env, 14)):
            obs, _ = e.reset(seed=seed)
            enc = e.encode_game(e._game, e._last_raw_obs)
            np.testing.assert_array_equal(enc.obs, obs)

    def test_conf_agent_builds_from_checkpoint_config(self, conf_env, tmp_path):
        cfg = _cfg(pred=conf_env._pred_reply_path, predicted_reply_mode="conf")
        path = tmp_path / "policy.pt"
        _save_agent(path, cfg)
        loaded, ckpt, _ = load_spatial_agent(path, board_h=17, board_w=16, device=torch.device("cpu"))
        assert loaded.cnn_channels == N_PRED + 1
        obs, _ = conf_env.reset(seed=15)
        m = conf_env.action_masks()
        with torch.no_grad():
            act = loaded.greedy_action(torch.as_tensor(obs[None], dtype=torch.float32),
                                       torch.as_tensor(m["dest_mask"][None]),
                                       torch.as_tensor(m["facing_mask"][None]))
        assert act.shape == (1, 2) and m["dest_mask"][int(act[0, 0])]
        assert MegaMekConfig(**ckpt["config"]).predicted_reply_mode == "conf"


class TestOracleHex:
    """``predicted_reply_oracle_hex``: the block a perfect predictor would
    produce (Princess's reply hex, ghosted facing / movement)."""

    def test_config(self):
        assert MegaMekConfig().predicted_reply_oracle_hex is False
        with pytest.raises(ValueError, match="predicted_reply_oracle_hex"):
            _cfg(predicted_reply_oracle_hex=True)
        with pytest.raises(ValueError, match="predicted_reply_oracle_hex"):
            _cfg(pred="x.pt", predicted_reply_mode="conf", predicted_reply_oracle_hex=True)

    def test_block_is_perfect_predictor_block(self, env, predictor_ckpt, monkeypatch):
        """Same layout as the predicted-reply env; the block equals what
        compute_pred_replies writes when the predictor names Princess's hex,
        and the accuracy diagnostic reads 1.0."""
        e = MegaMekSimEnv(config=_cfg(pred=predictor_ckpt, predicted_reply_oracle_hex=True))
        H, W = e.board_height, e.board_width
        base = pred_reply_channel_base("heuristic", False, True)
        assert e.observation_space.shape == env.observation_space.shape
        rng = np.random.default_rng(4)
        n_first = n_valid = n_hit = n_fell = n_clean = n_clean_hit = 0
        for s in range(41, 101):
            obs, _ = e.reset(seed=s)
            done = False
            while not done:
                game = e._game
                legal = game._cached_rl_moves
                rep = predict_replies(game, legal)
                if game.rl_moves_first and any(r.predicted for r in rep.values()):
                    oracle_flat = {k: r.y * W + r.x for k, r in rep.items()}
                    monkeypatch.setattr(
                        e._predictor, "predict",
                        lambda obs_prefix, cand_idx, o=oracle_flat: np.array(
                            [o[divmod(int(c), W)[::-1]] for c in cand_idx]))
                    feats, pred_hex = compute_pred_replies(game, legal, e._predictor, obs)
                    assert pred_hex == oracle_flat == e._pred_hex_by_dest
                    board = obs[OBS_SIZE:].reshape(N_PRED, H, W)
                    for (x, y), f in feats.items():
                        np.testing.assert_allclose(board[base:base + 4, y, x], f.channels(), rtol=1e-6)
                    n_first += 1
                (obs, _, te, tr, info), _ = _random_step(e, rng)
                done = te or tr
                n_valid += info["pred_reply_valid"]
                n_hit += info["pred_reply_hit"]
                if info["pred_reply_valid"]:
                    log = e._game.round_log[-1]
                    moved = [log["rl_movement"], *log["opp_movements"]]
                    if any(m and m.get("fell") for m in moved):
                        n_fell += 1
                    else:
                        n_clean += 1
                        n_clean_hit += info["pred_reply_hit"]
        e.close()
        # decisions checked (the RL unit moves first, a reply predicted), on
        # seeds 41-100: 335 on the merged sim-fix batch (2026-11-28; 285 with
        # the skid rule alone: Princess's moves changed with the unmoved-enemy
        # estimate, so the seeded games are new trajectories)
        # 287 with the MoveToContact port (2026-11-28: her moves change again);
        # 289 on batch-final (2026-11-29: MoveToContact merged with the RL
        # legal-list fixes, new trajectories again; 335 on either of the two
        # without MoveToContact)
        # 282 with the hull-breach port (2026-11-29: BattleForce 2 games with a
        # fall in water or a flooded location are new trajectories)
        # 284 with the roll for running with a damaged hip or gyro
        # (2026-11-30: games in which such a unit runs are new trajectories)
        # 286 with the RL list's water-run / deck-to-water rules alone (2026-12-01: the
        # random agent's list on BattleForce 2 changes, new trajectories)
        # 288 on batch-1201 (2026-12-01: the next sim batch merged, new trajectories)
        # 278 with a single punch drawing both arms' to-hit rolls (2026-12-08,
        # branch melee-parity: every die after a single punch moves, so games
        # with one are new trajectories; 288 again with the one-roll declaration
        # patched back in, 278 with the engine-heat move alone reverted)
        # 300 with the fall of a failed stand-up after a fall entering water
        # (2026-12-15: BattleForce 2 games with one are new trajectories)
        # 293 with Princess reading Java's -3 for armor a hit overflowed
        # (2026-12-15, T-227: her facing bias and aimed shots change, so games
        # in which her side armor was overflowed are new trajectories)
        # 286 with the ammunition-explosion damage port (2026-12-15: seed 64 has an
        # explosion, so it and the games after it, one policy generator, are new
        # trajectories; seeds 41-63 are unchanged)
        # 308 with the merged Java's jump-into-water and cover rules (T-210,
        # T-211, 2026-12-16: jumps into water and fire at units in depth-1
        # water change, new trajectories)
        # 318 with Princess's closing incentive (T-214, 2026-12-16: her moves
        # change in every game, new trajectories)
        # 423 with the 2026-12-16 upstream-port integration (Princess's
        # rank terms, fire control and building / water rules ported to the
        # new Java, the divided-line fire rule: new trajectories)
        # 342 since T-880 (2026-12-17, Java's deployment facings and
        # initiative roll: other dice and start facings, new trajectories)
        assert n_first == 342, n_first
        # Rounds in which a unit fell on its way are left out of the bound: the
        # reply is computed for the hex the RL unit was to reach and for
        # Princess's chosen move, and a fall stops a unit short of its move
        # (the RL unit is not where the reply assumed, or Princess not where
        # she meant to be), so such a round is a miss by construction, not a
        # predictor error. Before 2026-11-28 falls were rare on this board
        # (BattleForce 2); since the skid rule a run that turns on its paved
        # road rolls, and a fall round is ~7-8 % of valid rounds. The bound on
        # all valid rounds would read 320 / 335 = 0.955 on the merged batch
        # (254 / 283 = 0.898 with the skid rule alone). Pinned: seeds 41-100
        # (60 games, wide enough that the bound is not a miss or two from
        # failing; seeds 41-46 alone hold 32 rounds without a fall, 32 hits;
        # 305 of 312 here (skid rule alone: 245 of 260)).
        # with the MoveToContact port (2026-11-28, new trajectories): 285 valid, 25 with a fall;
        # batch-final (2026-11-29): 286 valid, 25 with a fall, 257 of the 261 without one hit
        # hull-breach port (2026-11-29, new trajectories on this board): 277 valid, 18 with a fall
        # the roll for running with damage (2026-11-30): 280 valid, 20 with a fall, 252 of the 260 without one hit
        # RL list's water-run / deck-to-water rules alone (2026-12-01, new trajectories): 282 valid, 17 with a fall
        # batch-1201 (2026-12-01: run-damage roll, line of sight, physical fixes, skid into
        # a unit, RL-list legality, Downtown zones merged): 285 valid, 19 with a fall, 258 of the 266 without one hit
        # single punches drawing both arms' to-hit rolls (2026-12-08, branch
        # melee-parity, new trajectories after any single punch): 276 valid, 30 with a fall
        # a failed stand-up after a fall entering water falls (2026-12-15, new
        # trajectories after one): 297 valid, 32 with a fall
        # Princess reading the overflowed armor's -3 (2026-12-15, new
        # trajectories): 290 valid, 32 with a fall, 252 of the 258 without one hit
        # the ammunition-explosion damage port (2026-12-15, new trajectories from
        # seed 64, the first game with an explosion): 285 valid, 27 with a fall,
        # 250 of the 258 without one hit
        # the merged Java's jump-into-water and cover rules (T-210, T-211,
        # 2026-12-16, new trajectories): 307 valid, 17 with a fall
        # Princess's closing incentive (T-214, 2026-12-16, new trajectories):
        # 316 valid, 27 with a fall
        # the 2026-12-16 upstream-port integration (new trajectories): 421
        # valid, 19 with a fall, 392 of the 402 without one hit
        # T-012 (2026-12-17, the round played out after a movement-phase
        # kill): 423 valid, 21 with a fall; the two more are rounds in which
        # the RL unit (moving first) died in a fall, which ended the game
        # before Princess moved; she moves now, so the round has a reply to
        # check and a fall (no game changed before its last round)
        # since T-880 (2026-12-17, Java's deployment facings and initiative
        # roll: other dice, new trajectories): 342 valid, 29 with a fall, 304
        # of the 313 without one hit
        assert (n_valid, n_fell) == (342, 29) and n_clean + n_fell == n_valid
        # The misses left: the reply computed for a hex's representative move,
        # not the move the env played to it (9 of 285 valid rounds on master
        # 6807ddc, seeds 41-100; 7 of 312 rounds without a fall on the merged
        # batch, 15 of 260 with the skid rule alone)
        assert n_clean_hit / n_clean > 0.9


class TestCorrectProb:
    """``predicted_reply_correct_prob``: per decision, the oracle-hex block
    with probability p (a dose of predictor accuracy)."""

    def test_config(self):
        assert MegaMekConfig().predicted_reply_correct_prob == 0.0
        with pytest.raises(ValueError, match="predicted_reply_correct_prob"):
            _cfg(predicted_reply_correct_prob=0.5)
        with pytest.raises(ValueError, match="predicted_reply_correct_prob"):
            _cfg(pred="x.pt", predicted_reply_correct_prob=1.5)
        with pytest.raises(ValueError, match="predicted_reply_correct_prob"):
            _cfg(pred="x.pt", predicted_reply_mode="expect", predicted_reply_correct_prob=0.5)

    def _play(self, cfg, seeds=range(41, 48)):
        """Same random action stream per config; (obs list, hits, valid).
        Seeds 41-47 since the herding merge (2026-11-27): Princess's moves
        changed and 41-46 hold 17 valid decisions, under the floor of 20."""
        e = MegaMekSimEnv(config=cfg)
        rng = np.random.default_rng(4)
        out, hit, valid = [], 0, 0
        for s in seeds:
            obs, _ = e.reset(seed=s)
            done = False
            while not done:
                out.append(obs.copy())
                (obs, _, te, tr, info), _ = _random_step(e, rng)
                done = te or tr
                hit += info["pred_reply_hit"]
                valid += info["pred_reply_valid"]
        e.close()
        return out, hit, valid

    def test_endpoints_and_dose(self, predictor_ckpt):
        """p = 1 is the oracle-hex env observation for observation; p = 0.5
        lands between the (random-weight) predictor and the perfect one, is
        reproducible, and leaves the game's dice stream alone."""
        oracle, o_hit, o_valid = self._play(_cfg(pred=predictor_ckpt, predicted_reply_oracle_hex=True))
        one, hit1, valid1 = self._play(_cfg(pred=predictor_ckpt, predicted_reply_correct_prob=1.0))
        assert len(one) == len(oracle) and (hit1, valid1) == (o_hit, o_valid)
        for a, b in zip(one, oracle):
            np.testing.assert_array_equal(a, b)
        base, hit0, valid0 = self._play(_cfg(pred=predictor_ckpt))
        half, hit5, valid5 = self._play(_cfg(pred=predictor_ckpt, predicted_reply_correct_prob=0.5))
        half2, hit5b, _ = self._play(_cfg(pred=predictor_ckpt, predicted_reply_correct_prob=0.5))
        # Random actions do not read the block, so every config plays the same games.
        assert valid0 == valid5 == o_valid and valid0 >= 20
        assert hit5 == hit5b
        for a, b in zip(half, half2):
            np.testing.assert_array_equal(a, b)
        acc0, acc5, acc1 = hit0 / valid0, hit5 / valid5, o_hit / o_valid
        assert acc0 < 0.5 < acc1
        assert acc0 + 0.2 * (acc1 - acc0) < acc5 < acc0 + 0.8 * (acc1 - acc0)
        # The base features (game state) are identical across doses.
        for a, b in zip(base, half):
            np.testing.assert_array_equal(a[:OBS_SIZE], b[:OBS_SIZE])
