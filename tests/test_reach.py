"""Enemy reachable-set channels (``enemy_reach_channels``).

Covers: config validation, channel layout / observation sizing, the reach
mask against the enemy's actual destinations in the live game (the enemy
always ends its move inside the predicted set on RL-moves-first rounds), the
per-destination statistics against a brute-force recomputation, the
moves-second degenerate case, side-effect freedom, the oracle's
``encode_game`` path, combination with the reply channels, and checkpoint
loading with the extra channels.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
import torch

from megamek_gym.config import MegaMekConfig
from megamek_gym.observation import (BOARD_CHANNELS, OBS_SIZE, REACH_CHANNELS, REPLY_CHANNELS,
                                     board_channels_for_jump_mode, reach_channel_base)
from megamek_gym.sim.env import MegaMekSimEnv
from megamek_gym.sim.movement import enumerate_moves
from megamek_gym.sim.reach import compute_reach, enemy_reachable_hexes

DESERT = "Map Set 3/16x17 Desert Mountain 2"
WOODLAND = "Map Set 6/16x17 BattleForce 2"


def _cfg(board=WOODLAND, on=True, **kw):
    kw.setdefault("rl_unit", "Preta C-PRT-O Invictus")
    kw.setdefault("opponent_unit", ["Hunchback HBK-4G"])
    cfg = MegaMekConfig(backend="sim", board=board, use_cnn=True, randomize_start=True,
                        max_game_rounds=30, enemy_reach_channels=on, **kw)
    cfg.megamek_dir = "../megamek"
    return cfg


@pytest.fixture(scope="module")
def env():
    e = MegaMekSimEnv(config=_cfg())
    yield e
    e.close()


class TestConfig:
    def test_default_off_and_roundtrip(self, tmp_path):
        assert MegaMekConfig().enemy_reach_channels is False
        on = _cfg()
        on.save(tmp_path / "c.yaml")
        assert MegaMekConfig.load(tmp_path / "c.yaml").enemy_reach_channels is True

    def test_requires_sim_cnn_1v1(self):
        with pytest.raises(ValueError, match="enemy_reach_channels"):
            MegaMekConfig(backend="java", use_cnn=True, enemy_reach_channels=True)
        with pytest.raises(ValueError, match="enemy_reach_channels"):
            MegaMekConfig(backend="sim", use_cnn=False, action_space_type="hierarchical",
                          enemy_reach_channels=True)
        with pytest.raises(ValueError, match="one opponent"):
            MegaMekConfig(backend="sim", num_opponents=2,
                          opponent_unit=["Locust LCT-1V", "Locust LCT-1V"],
                          enemy_reach_channels=True)


class TestChannelLayout:
    def test_channel_counts(self):
        assert board_channels_for_jump_mode("heuristic", False, True) == BOARD_CHANNELS + REACH_CHANNELS
        assert board_channels_for_jump_mode("heuristic", True, True) == \
            BOARD_CHANNELS + REPLY_CHANNELS + REACH_CHANNELS
        assert board_channels_for_jump_mode("action", True, True) == \
            BOARD_CHANNELS + 3 + REPLY_CHANNELS + REACH_CHANNELS
        assert reach_channel_base("heuristic") == BOARD_CHANNELS
        assert reach_channel_base("heuristic", True) == BOARD_CHANNELS + REPLY_CHANNELS
        assert reach_channel_base("action", True) == BOARD_CHANNELS + 3 + REPLY_CHANNELS

    def test_obs_size_and_values(self, env):
        H, W = env.board_height, env.board_width
        nch = BOARD_CHANNELS + REACH_CHANNELS
        obs, info = env.reset(seed=11)
        assert obs.shape[0] == OBS_SIZE + nch * H * W
        assert env.observation_space.shape[0] == obs.shape[0]
        board = obs[OBS_SIZE:].reshape(nch, H, W)
        base = reach_channel_base("heuristic")
        game = env._game
        block = compute_reach(game, game._cached_rl_moves).reshape(REACH_CHANNELS, H, W)
        np.testing.assert_array_equal(board[base:base + REACH_CHANNELS], block)
        # per-destination channels live exactly on the RL reachable mask
        reach = board[13] > 0
        for c in range(1, REACH_CHANNELS):
            assert np.all(board[base + c][~reach] == 0.0)
        assert np.all(board[base + 1][reach] > 0.0)      # min range ≥ 1 hex
        assert np.all(board[base + 2][reach] >= board[base + 1][reach])
        assert np.all((board[base + 3] >= 0) & (board[base + 3] <= 1))
        # enemy mask is a superset of the enemy's current hex when she has moved
        enemy = enemy_reachable_hexes(game)
        assert {(x, y) for y in range(H) for x in range(W) if board[base, y, x] > 0} == enemy

    def test_off_config_has_no_reach_block(self):
        e = MegaMekSimEnv(config=_cfg(on=False))
        obs, _ = e.reset(seed=1)
        assert obs.shape[0] == OBS_SIZE + BOARD_CHANNELS * e.board_height * e.board_width
        e.close()

    def test_combined_with_reply_channels(self):
        e = MegaMekSimEnv(config=_cfg(princess_reply_channels=True))
        H, W = e.board_height, e.board_width
        nch = BOARD_CHANNELS + REPLY_CHANNELS + REACH_CHANNELS
        obs, _ = e.reset(seed=2)
        assert obs.shape[0] == OBS_SIZE + nch * H * W
        board = obs[OBS_SIZE:].reshape(nch, H, W)
        block = compute_reach(e._game, e._game._cached_rl_moves).reshape(REACH_CHANNELS, H, W)
        base = reach_channel_base("heuristic", True)
        np.testing.assert_array_equal(board[base:base + REACH_CHANNELS], block)
        enc = e.encode_game(e._game, e._last_raw_obs)
        np.testing.assert_array_equal(enc.obs, obs)
        e.close()


def _brute_force(game, legal_moves):
    """Reference computation with plain loops over the game's own lookups."""
    board, los = game.board, game.los_table
    enemy = enemy_reachable_hexes(game)
    out = {}
    for (hx, hy) in {(m["dest_x"], m["dest_y"]) for m in legal_moves}:
        pts = [(x, y) for x, y in enemy if (x, y) != (hx, hy)] or sorted(enemy)
        ds = [board.hex_distance(hx, hy, x, y) for x, y in pts]
        ls = [los.has_los(hx, hy, x, y) for x, y in pts]
        d_los = [d for d, l in zip(ds, ls) if l]
        out[(hx, hy)] = (min(ds) / 20.0, max(ds) / 20.0, sum(ls) / len(pts),
                         (min(d_los) / 20.0) if d_los else 0.0)
    return enemy, out


class TestValues:
    @pytest.mark.parametrize("seed", [3, 4, 5, 6])
    def test_matches_brute_force(self, env, seed):
        env.reset(seed=seed)
        game = env._game
        W = env.board_width
        legal = game._cached_rl_moves
        block = compute_reach(game, legal)
        enemy, ref = _brute_force(game, legal)
        for (x, y) in enemy:
            assert block[0, y * W + x] == 1.0
        assert int(block[0].sum()) == len(enemy)
        for (hx, hy), vals in ref.items():
            got = tuple(block[c, hy * W + hx] for c in range(1, REACH_CHANNELS))
            assert got == pytest.approx(vals, abs=1e-6), (hx, hy)

    def test_moves_first_mask_is_enemy_legal_destinations(self, env):
        for s in range(20, 60):
            env.reset(seed=s)
            game = env._game
            if not game.rl_moves_first:
                continue
            opp = game.opp_unit
            moves = enumerate_moves(opp, game.board, None, allow_sprint=game.allow_sprint)
            assert enemy_reachable_hexes(game) == {(m["dest_x"], m["dest_y"]) for m in moves}
            assert (opp.x, opp.y) in enemy_reachable_hexes(game)   # standing still is legal
            return
        pytest.skip("no moves-first reset in seed range")

    def test_moves_second_is_current_enemy_hex(self, env):
        for s in range(20, 60):
            env.reset(seed=s)
            game = env._game
            if game.rl_moves_first:
                continue
            opp = game.opp_unit
            assert enemy_reachable_hexes(game) == {(opp.x, opp.y)}
            block = compute_reach(game, game._cached_rl_moves)
            W = env.board_width
            for m in game._cached_rl_moves:
                hx, hy = m["dest_x"], m["dest_y"]
                d = game.board.hex_distance(hx, hy, opp.x, opp.y) / 20.0
                l = 1.0 if game.los_table.has_los(hx, hy, opp.x, opp.y) else 0.0
                assert block[1, hy * W + hx] == pytest.approx(d)
                assert block[2, hy * W + hx] == pytest.approx(d)
                assert block[3, hy * W + hx] == l
                assert block[4, hy * W + hx] == pytest.approx(d if l else 0.0)
            return
        pytest.skip("no moves-second reset in seed range")

    def test_is_side_effect_free(self, env):
        env.reset(seed=5)
        game = env._game
        before = (game.rl_unit.to_obs_dict(), game.opp_unit.to_obs_dict(), game.rng.getstate())
        compute_reach(game, game._cached_rl_moves)
        after = (game.rl_unit.to_obs_dict(), game.opp_unit.to_obs_dict(), game.rng.getstate())
        assert before == after


class TestLiveGame:
    @pytest.mark.parametrize("board", [WOODLAND, DESERT])
    def test_enemy_ends_inside_predicted_set(self, board):
        """On RL-moves-first rounds the enemy's post-movement hex is always in
        the reach mask computed before the RL move (the set is a rules fact,
        independent of how the opponent chooses)."""
        e = MegaMekSimEnv(config=_cfg(board))
        W = e.board_width
        rng = np.random.default_rng(0)
        n = inside = 0
        for s in range(100, 106):
            e.reset(seed=s)
            done = False
            while not done:
                game = e._game
                first = game.rl_moves_first
                enemy = enemy_reachable_hexes(game)
                mask = e.action_masks()["dest_mask"]
                idx = rng.choice(np.flatnonzero(mask))
                _, _, term, trunc, _ = e.step(np.array([idx, 0]))
                done = term or trunc
                if first and e._game.round_log:
                    snaps = e._game.round_log[-1].get("phase_snapshots", {})
                    if "post_movement" not in snaps:
                        continue
                    o = snaps["post_movement"][1]
                    if o.get("prone"):
                        continue  # a fall mid-path can stop her short of a legal destination
                    n += 1
                    inside += (o["x"], o["y"]) in enemy
        e.close()
        assert n >= 15
        assert inside == n, f"enemy ended outside the predicted set on {n - inside}/{n} rounds"


class TestIntegration:
    def test_encode_game_matches_env_obs(self, env):
        obs, info = env.reset(seed=3)
        enc = env.encode_game(env._game, env._last_raw_obs)
        np.testing.assert_array_equal(enc.obs, obs)

    def test_agent_builds_from_checkpoint_config(self, env, tmp_path):
        from megamek_gym.agent import SpatialHierarchicalAgent, load_spatial_agent
        cfg = _cfg(hidden_size=64)
        n_ch = board_channels_for_jump_mode(cfg.jump_mode, cfg.princess_reply_channels,
                                            cfg.enemy_reach_channels)
        assert n_ch == BOARD_CHANNELS + REACH_CHANNELS
        agent = SpatialHierarchicalAgent(board_h=env.board_height, board_w=env.board_width,
                                         cnn_channels=n_ch, hidden_size=64)
        path = tmp_path / "latest.pt"
        torch.save({"model": agent.state_dict(), "config": dataclasses.asdict(cfg), "global_step": 0}, path)
        loaded, _, _ = load_spatial_agent(path, board_h=env.board_height, board_w=env.board_width,
                                          device=torch.device("cpu"))
        assert loaded.cnn_channels == n_ch
        obs, info = env.reset(seed=4)
        with torch.no_grad():
            value = loaded.get_value(torch.as_tensor(obs[None], dtype=torch.float32))
        assert value.shape[0] == 1
