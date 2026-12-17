"""Princess-reply per-destination channels (``princess_reply_channels``).

Covers: config validation, observation sizing / channel layout, the reply
prediction against the opponent's actual move in the live game, the
moves-second degenerate case, the oracle's ``encode_game`` path, and
checkpoint loading with the extra channels.
"""

from __future__ import annotations

import dataclasses
import random

import numpy as np
import pytest
import torch

from megamek_gym.config import MegaMekConfig
from megamek_gym.observation import (BOARD_CHANNELS, OBS_SIZE, REPLY_CHANNELS,
                                     board_channels_for_jump_mode, reply_channel_base)
from megamek_gym.sim.env import MegaMekSimEnv
from megamek_gym.sim.reply import predict_replies, representative_moves

DESERT = "Map Set 3/16x17 Desert Mountain 2"
BATTLEFORCE = "Map Set 6/16x17 BattleForce 2"


def _cfg(board=DESERT, on=True, **kw):
    cfg = MegaMekConfig(backend="sim", board=board, randomize_start=True,
                        max_game_rounds=30, princess_reply_channels=on, **kw)
    cfg.megamek_dir = "../megamek"
    return cfg


@pytest.fixture(scope="module")
def env():
    e = MegaMekSimEnv(config=_cfg())
    yield e
    e.close()


class TestConfig:
    def test_default_off_and_roundtrip(self, tmp_path):
        cfg = MegaMekConfig()
        assert cfg.princess_reply_channels is False
        on = _cfg()
        on.save(tmp_path / "c.yaml")
        assert MegaMekConfig.load(tmp_path / "c.yaml").princess_reply_channels is True

    def test_requires_sim_cnn_1v1(self):
        with pytest.raises(ValueError, match="princess_reply_channels"):
            MegaMekConfig(backend="java", princess_reply_channels=True)
        with pytest.raises(ValueError, match="one opponent"):
            MegaMekConfig(backend="sim", num_opponents=2,
                          opponent_unit=["Locust LCT-1V", "Locust LCT-1V"],
                          princess_reply_channels=True)


class TestChannelLayout:
    def test_channel_counts(self):
        assert board_channels_for_jump_mode("heuristic") == BOARD_CHANNELS
        assert board_channels_for_jump_mode("heuristic", True) == BOARD_CHANNELS + REPLY_CHANNELS
        assert board_channels_for_jump_mode("action", True) == BOARD_CHANNELS + 3 + REPLY_CHANNELS
        assert reply_channel_base("heuristic") == BOARD_CHANNELS
        assert reply_channel_base("action") == BOARD_CHANNELS + 3

    def test_obs_size_and_values(self, env):
        H, W = env.board_height, env.board_width
        nch = BOARD_CHANNELS + REPLY_CHANNELS
        obs, info = env.reset(seed=11)
        assert obs.shape[0] == OBS_SIZE + nch * H * W
        assert env.observation_space.shape[0] == obs.shape[0]
        board = obs[OBS_SIZE:].reshape(nch, H, W)
        base = reply_channel_base("heuristic")
        game = env._game
        rep = predict_replies(game, game._cached_rl_moves)
        reach = board[13]  # reachable mask channel
        assert set(rep) == {(x, y) for y in range(H) for x in range(W) if reach[y, x] > 0}
        for (x, y), r in rep.items():
            assert board[base, y, x] == pytest.approx(r.dist / 20.0)
            assert board[base + 1, y, x] == (1.0 if r.los else 0.0)
            assert board[base + 2, y, x] == pytest.approx(r.exp_to_rl / 20.0)
            assert board[base + 3, y, x] == pytest.approx(r.exp_to_opp / 20.0)
            if not r.los:
                assert r.exp_to_rl == 0.0 and r.exp_to_opp == 0.0
        # zero outside reachable hexes
        mask = reach > 0
        for c in range(REPLY_CHANNELS):
            assert np.all(board[base + c][~mask] == 0.0)

    def test_off_config_has_no_reply_block(self):
        e = MegaMekSimEnv(config=_cfg(on=False))
        obs, _ = e.reset(seed=1)
        assert obs.shape[0] == OBS_SIZE + BOARD_CHANNELS * e.board_height * e.board_width
        e.close()


def _play_and_compare(board, seeds, rng_seed=0, stats=None, **cfg_kw):
    """Act on a random reachable hex with the representative facing; return
    (hex agreements, facing agreements, comparisons) between the predicted
    reply and the opponent's actual post-movement state on RL-moves-first
    rounds, plus the count of moves-second rounds whose reply is the current
    enemy hex and is where the enemy fires from in that round (it had moved
    before the observation), plus every hex miss as (seed, round, predicted
    hex, actual hex)."""
    e = MegaMekSimEnv(config=_cfg(board, **cfg_kw))
    W = e.board_width
    rng = np.random.default_rng(rng_seed)
    hex_ok = face_ok = n = second_ok = second_n = 0
    misses = []
    for s in seeds:
        obs, info = e.reset(seed=s)
        done = False
        while not done:
            game = e._game
            legal = game._cached_rl_moves
            opp = game.opp_unit
            reps = representative_moves(legal, game.board, opp.x, opp.y)
            rep = predict_replies(game, legal)
            hexes = sorted(reps)
            hx, hy = hexes[rng.integers(len(hexes))]
            m = reps[(hx, hy)]
            if not rep:
                # Since T-012 a round with a movement-phase kill is played out:
                # the RL unit, moving second, moves after its enemy died in its
                # own move, and a destroyed enemy has no reply to compare
                # (first reached with T-880's trajectories, Desert Mountain 2
                # seed 121 round 19 of the sprinting stream)
                assert opp.destroyed
                obs, _, term, trunc, info = e.step(np.array([hy * W + hx, m["facing"]]))
                done = term or trunc
                continue
            pred = rep[(hx, hy)]
            first = game.rl_moves_first
            played = game.round
            seen = (opp.x, opp.y, opp.facing)
            obs, _, term, trunc, info = e.step(np.array([hy * W + hx, m["facing"]]))
            done = term or trunc
            entry = next((r for r in e._game.round_log[-2:] if r["round"] == played), {})
            snaps = entry.get("phase_snapshots", {})
            if not first:
                second_n += 1
                ok = (pred.x, pred.y, pred.facing) == seen and not pred.predicted
                if "post_movement" in snaps:
                    o = snaps["post_movement"][1]
                    ok = ok and (o["x"], o["y"], o["facing"]) == seen
                second_ok += ok
            if first and pred.predicted and entry:
                if "post_movement" not in snaps:
                    continue
                rl_s, o = snaps["post_movement"][0], snaps["post_movement"][1]
                om = (entry.get("opp_movements") or [None])[0] or {}
                rm = entry.get("rl_movement") or {}
                if ((rl_s["x"], rl_s["y"]) != (hx, hy) or rm.get("fell")
                        or o.get("prone") or om.get("fell")):
                    # RL fell / was redirected (a failed attempt to stand falls
                    # in place: its hex is the chosen one, its facing and
                    # movement are not), or Princess fell on her reply (a
                    # failed attempt to stand that left her short of the hex too)
                    continue
                n += 1
                if stats is not None and o.get("movement_type") == "sprint":
                    stats["sprint"] = stats.get("sprint", 0) + 1
                hex_ok += (o["x"], o["y"]) == (pred.x, pred.y)
                if (o["x"], o["y"]) != (pred.x, pred.y):
                    misses.append((s, played, (pred.x, pred.y), (o["x"], o["y"])))
                face_ok += (o["x"], o["y"], o["facing"]) == (pred.x, pred.y, pred.facing)
    e.close()
    return hex_ok, face_ok, n, second_ok, second_n, misses


class TestPrediction:
    @pytest.mark.parametrize("board", [DESERT, BATTLEFORCE])
    def test_reply_matches_live_princess(self, board):
        """The predicted reply is the hex and the facing the sim's own Princess
        actually moves to, in every compared round (Desert Mountain 2 and
        BattleForce 2). This compares the oracle with the sim's Princess, not
        with Java's: it is a consistency check of ``reply.py`` against the
        game, no Java pin (Java's lists: test_princess_candidates.py). The
        oracle ranks the live game's candidate paths (``princess_paths.RoundPaths``: found again around the
        RL destination when that is inside her reach). Rounds in which the RL
        unit or Princess fell are not compared (``_play_and_compare``)."""
        hex_ok, face_ok, n, second_ok, second_n, misses = _play_and_compare(
            board, seeds=range(120, 126))
        assert n >= 15, "too few RL-moves-first rounds to compare"
        assert misses == [] and hex_ok == n, f"reply hex mismatched: {misses}"
        assert face_ok == n
        assert second_n > 0 and second_ok == second_n

    def test_reply_matches_live_princess_sprinting(self):
        """The same with the TacOps sprinting option on (``allow_sprint``):
        ``predict_replies`` passes the option to her lists
        (``RoundPaths`` / ``ranked_list``), so the predicted reply is her
        move, sprints included (3 of 37 compared rounds in which she
        sprinted, Desert Mountain 2 seeds 120-127; 6 of 35 before her facing
        bias read the overflowed armor's -3, 2026-12-15, T-227: new
        trajectories; 5 of 39 on seeds 120-125 before her closing incentive,
        T-214, 2026-12-16, which left 1 of 31 there: two seeds added; 1 of
        42 since the 2026-12-16 upstream-port integration, new trajectories:
        she sprints rarely now, 1 of 120 compared rounds on seeds 120-144;
        seeds 137 and 145 added, 3 of 54, found by appending seeds to the
        stream: the hex draw runs on across seeds; since T-880, Java's
        deployment facings and initiative roll, other dice and new
        trajectories: 2 of 55 there, seeds 131 and 137 appended instead, 3 of
        60, found the same way).
        Against the sim's Princess, as above."""
        stats: dict = {}
        hex_ok, face_ok, n, second_ok, second_n, misses = _play_and_compare(
            DESERT, seeds=[*range(120, 128), 131, 137], stats=stats, allow_sprint=True)
        assert (n, stats.get("sprint", 0)) == (60, 3)
        assert misses == [] and hex_ok == face_ok == n
        assert second_n > 0 and second_ok == second_n

    @pytest.mark.parametrize("board, seeds", [
        (DESERT, [25, 44, 46, 53]),
        (BATTLEFORCE, [22, 27, 37, 53]),
    ])
    def test_former_hex_misses_are_gone(self, board, seeds):
        """Until 2026-11-26 the oracle enumerated her moves once with no hex
        blocked and dropped the ones through the RL destination, so a hex she
        reaches only through it was lost though the real pathfinder goes
        round: about 1.5 % of compared rounds missed her hex (these seeds among
        0-59, pinned here as known misses), and her facing differed in a few
        percent more. With her own candidate paths found per destination both
        are exact: 237 of 237 (Desert Mountain 2) and 241 of 241 (BattleForce
        2) compared rounds on seeds 0-59 (hex and facing; measured 2026-11-26
        after the ultra-rough fix, not run here; a round in which the RL unit
        fell trying to stand is not compared -- the filter missed it before,
        and one such BattleForce 2 round, seed 37 round 12, read as a miss).
        Against the sim's Princess, as above, not Java's. Seed 37 joined the
        BattleForce 2 set 2026-11-30: with blown-off limbs keeping their heat
        sinks the three games give one compared round fewer (7, under the
        floor of 8): no game is shorter (seed 53 ends in round 5 on both
        trees), but one of its rounds no longer qualifies for comparison under
        the sink rule. 10 compared rounds with seed 37, all exact, before and
        after."""
        hex_ok, face_ok, n, _second_ok, _second_n, misses = _play_and_compare(board, seeds=seeds)
        assert n >= 8
        assert misses == [] and hex_ok == n and face_ok == n

    def test_moves_second_uses_current_enemy_hex(self, env):
        """When the enemy has already moved, every destination's reply is her current hex."""
        for s in range(20, 40):
            env.reset(seed=s)
            game = env._game
            if game.rl_moves_first:
                continue
            opp = game.opp_unit
            rep = predict_replies(game, game._cached_rl_moves)
            assert rep and all((r.x, r.y, r.facing) == (opp.x, opp.y, opp.facing) and not r.predicted
                               for r in rep.values())
            for (x, y), r in rep.items():
                assert r.dist == game.board.hex_distance(x, y, opp.x, opp.y)
                assert r.los == game.los_table.has_los(x, y, opp.x, opp.y)
            return
        pytest.skip("no moves-second reset in seed range")

    def test_prediction_is_side_effect_free(self, env):
        env.reset(seed=5)
        game = env._game
        before = (game.rl_unit.to_obs_dict(), game.opp_unit.to_obs_dict(), game.rng.getstate())
        predict_replies(game, game._cached_rl_moves)
        after = (game.rl_unit.to_obs_dict(), game.opp_unit.to_obs_dict(), game.rng.getstate())
        assert before == after


class TestIntegration:
    def test_encode_game_matches_env_obs(self, env):
        """The oracle's encode_game path produces the same reply block as env.reset/step."""
        obs, info = env.reset(seed=3)
        enc = env.encode_game(env._game, env._last_raw_obs)
        np.testing.assert_array_equal(enc.obs, obs)

    def test_agent_builds_from_checkpoint_config(self, env, tmp_path):
        from megamek_gym.agent import SpatialHierarchicalAgent, load_spatial_agent
        cfg = _cfg(hidden_size=64)
        n_ch = board_channels_for_jump_mode(cfg.jump_mode, cfg.princess_reply_channels)
        agent = SpatialHierarchicalAgent(board_h=env.board_height, board_w=env.board_width,
                                         cnn_channels=n_ch, hidden_size=64)
        path = tmp_path / "latest.pt"
        torch.save({"model": agent.state_dict(), "config": dataclasses.asdict(cfg), "global_step": 0}, path)
        loaded, _, _ = load_spatial_agent(path, board_h=env.board_height, board_w=env.board_width,
                                          device=torch.device("cpu"))
        assert loaded.cnn_channels == n_ch
        obs, info = env.reset(seed=4)
        with torch.no_grad():
            out = loaded.get_value(torch.as_tensor(obs[None], dtype=torch.float32)) \
                if hasattr(loaded, "get_value") else None
        assert out is None or out.shape[0] == 1


class TestGhostVariant:
    """``princess_reply_ghost``: Princess's reply hex, the predicted-reply
    block's facing / movement guess at it."""

    def test_config(self):
        assert MegaMekConfig().princess_reply_ghost is False
        assert _cfg(princess_reply_ghost=True).princess_reply_ghost is True
        with pytest.raises(ValueError, match="princess_reply_ghost"):
            _cfg(on=False, princess_reply_ghost=True)

    def test_same_hex_ghosted_facing(self, env):
        from megamek_gym.sim.movement import enumerate_moves
        from megamek_gym.sim.princess import _hex_direction
        from megamek_gym.sim.reply import _ghost, cheapest_moves_by_hex, reply_from_ghosts
        rng = np.random.default_rng(5)
        n = n_face_diff = n_plane_diff = 0
        for s in range(70, 76):
            obs, _ = env.reset(seed=s)
            done = False
            while not done:
                game = env._game
                legal = game._cached_rl_moves
                rep = predict_replies(game, legal)
                gho = predict_replies(game, legal, ghost=True)
                assert set(rep) == set(gho)
                opp, rl, board = game.opp_unit, game.rl_unit, game.board
                reps = representative_moves(legal, board, opp.x, opp.y)
                by_hex = None
                for k, r in rep.items():
                    g = gho[k]
                    assert (g.x, g.y, g.dist, g.los, g.predicted) == (r.x, r.y, r.dist, r.los, r.predicted)
                    if not r.predicted:
                        assert g == r  # enemy hex known: nothing is guessed
                        continue
                    if by_hex is None:
                        by_hex = cheapest_moves_by_hex(
                            enumerate_moves(opp, board, None, allow_sprint=game.allow_sprint))
                    toward = _hex_direction(g.x, g.y, k[0], k[1], board)
                    assert g.facing == toward
                    want = reply_from_ghosts(
                        board, game.los_table, _ghost(rl, k[0], k[1], reps[k]["facing"], reps[k]),
                        _ghost(opp, g.x, g.y, toward, by_hex[(g.x, g.y)]), True)
                    assert g == want
                    n += 1
                    n_face_diff += g.facing != r.facing
                    n_plane_diff += g.channels() != r.channels()
                m = env.action_masks()
                idx = rng.choice(np.flatnonzero(m["dest_mask"]))
                obs, _, te, tr, _ = env.step(np.array([idx, 0]))
                done = te or tr
        assert n >= 200
        assert n_face_diff > 0 and n_plane_diff > 0  # the variant is not the oracle

    def test_env_block_uses_ghost(self):
        e = MegaMekSimEnv(config=_cfg(princess_reply_ghost=True))
        H, W = e.board_height, e.board_width
        base = reply_channel_base("heuristic")
        for s in range(11, 20):
            obs, _ = e.reset(seed=s)
            if e._game.rl_moves_first:
                break
        game = e._game
        assert game.rl_moves_first
        board = obs[OBS_SIZE:].reshape(BOARD_CHANNELS + REPLY_CHANNELS, H, W)
        for (x, y), r in predict_replies(game, game._cached_rl_moves, ghost=True).items():
            np.testing.assert_allclose(board[base:base + 4, y, x], r.channels(), rtol=1e-6)
        e.close()


# ---------------------------------------------------------------------------
# The exchange's damage per hit (T-780) and the ghost of a get-up (T-781)
# ---------------------------------------------------------------------------

def _facing_off(attacker: str, missiles_only: int | None = None):
    """A ``Game`` with two pristine *attacker* meks three hexes apart, in the open, both
    unmoved: every weapon fires at to-hit 4 (gunnery 4, short range). ``missiles_only``:
    keep only the cluster weapons, the first ``missiles_only`` of them."""
    from megamek_gym.sim.game import Game
    g = Game(rl_unit_name=attacker, opponent_unit_names=attacker, rl_start=(8, 8),
             opp_starts=((8, 11),))
    g.reset(seed=2)
    a = g.rl_unit
    if missiles_only is not None:
        kept = 0
        for i, w in enumerate(a.template.weapons):
            keep = w.is_cluster and kept < missiles_only
            kept += keep
            a.weapon_destroyed[i] = not keep
    return g, a, g.opp_unit


class TestClusterExpectedDamage:
    """``reply.expected_damage`` prices a cluster rack at its expected hits on the cluster
    table x damage per missile (T-780), not at one missile."""

    def test_srm6_hand_value(self):
        from megamek_gym.sim import firing
        from megamek_gym.sim.reply import expected_damage
        g, a, t = _facing_off("Trebuchet TBT-5S", missiles_only=1)
        (wi,) = firing.select_weapons_under_heat(a, t, g.board, g.los_table)
        assert a.template.weapons[wi].name == "SRM 6"
        assert firing.compute_to_hit(a, t, a.template.weapons[wi], g.board, g.los_table) == 4
        # P(2d6 >= 4) = 33/36; SRM 6 row 2,2,3,3,4,4,4,5,5,6,6 -> 144/36 = 4 missiles of 2
        # damage: 33/36 x 8 = 7.333
        assert expected_damage(a, t, g.board, g.los_table) == (33 / 36) * (144 / 36.0 * 2)
        assert round(expected_damage(a, t, g.board, g.los_table), 3) == 7.333

    def test_two_srm6_hand_value(self):
        from megamek_gym.sim.reply import expected_damage
        g, a, t = _facing_off("Trebuchet TBT-5S", missiles_only=2)
        assert round(expected_damage(a, t, g.board, g.los_table), 3) == 14.667

    def test_srm4_hand_value(self):
        from megamek_gym.sim import firing
        from megamek_gym.sim.reply import expected_damage
        g, a, t = _facing_off("Jenner JR7-D", missiles_only=1)
        (wi,) = firing.select_weapons_under_heat(a, t, g.board, g.los_table)
        assert a.template.weapons[wi].name == "SRM 4"
        assert firing.compute_to_hit(a, t, a.template.weapons[wi], g.board, g.los_table) == 4
        # SRM 4 row 1,2,2,2,2,3,3,3,3,4,4 -> 95/36 = 2.639 missiles of 2: 33/36 x 95/18 = 4.838
        assert expected_damage(a, t, g.board, g.los_table) == (33 / 36) * (95 / 36.0 * 2)
        assert round(expected_damage(a, t, g.board, g.los_table), 3) == 4.838

    def test_lasers_unchanged(self):
        from megamek_gym.sim.reply import expected_damage
        g, a, t = _facing_off("Trebuchet TBT-5S")
        for i, w in enumerate(a.template.weapons):
            a.weapon_destroyed[i] = w.is_cluster
        # three Medium Lasers at to-hit 4: 3 x 33/36 x 5
        assert round(expected_damage(a, t, g.board, g.los_table), 3) == 13.75


class _SixDice(random.Random):
    """Every die a 6: every roll that can pass passes."""

    def randint(self, a, b):
        return b

    def random(self):
        return 0.999999

    def choice(self, seq):
        return seq[0]


class TestGhostGetUp:
    """``reply._ghost`` of a prone unit's move equals the unit after the game plays it
    (every die a 6): the stand-up attempt's +1 heat (MovePathHandler.java:3133) and a run
    MP 1 mek's get-up as a run (MoveStep.java:2717-2721) (T-781)."""

    @pytest.mark.parametrize("unit,leg_off", [("Trebuchet TBT-5S", False),
                                              ("UrbanMech UM-R60", True)])
    def test_ghost_equals_played(self, unit, leg_off):
        from megamek_gym.sim import heat
        from megamek_gym.sim.game import Game
        from megamek_gym.sim.reply import _ghost
        from megamek_gym.sim.unit import Location
        g = Game(rl_unit_name=unit, opponent_unit_names="Trebuchet TBT-5S", rl_start=(8, 8),
                 opp_starts=((8, 13),))
        g.reset(seed=2)
        rl = g.rl_unit
        rl.prone = True
        if leg_off:
            rl.loc_destroyed[Location.LL] = True
            assert (rl.walk_mp, rl.run_mp) == (1, 1)
        g._build_observation()
        moves = g._cached_rl_moves
        assert any(m["mp_used"] > 0 for m in moves)
        for i, m in enumerate(moves):
            gh = _ghost(rl, m["dest_x"], m["dest_y"], m["facing"], m)
            c = g.clone(seed=1)
            c.rng = _SixDice()
            c._move_rl(moves, i)
            u = c.rl_unit
            assert (gh.movement_type, gh.mp_used, heat.movement_heat(gh)) == (
                u.movement_type, u.mp_used, heat.movement_heat(u)), m
        assert rl.standup_attempts == 0      # the live unit is untouched
