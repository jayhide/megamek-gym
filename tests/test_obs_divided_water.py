"""``obs_divided_java`` (T-023: the observation's divided-line side) and the water
leg-cover plane ``water_cover_channel`` (T-683) in the sim env
(docs/experiments/2026-12-17-obs-divided-line-and-water-cover.md). Java's facts
behind both: ``tests/test_obs_cover_java.py``.

Covers: config (defaults, ``LEGACY_DEFAULTS``, sim only); every observation
reader of the line on a pair Java sees through and the table does not
(Woodland (8,7) / (14,7)): per-move LOS, ``has_los_current`` (the CoverReward
gate), the agent-target mask, the reach / known-reply LOS planes, with and
without ``obs_los_rule``; ``obs_divided_java`` off = the table; Princess and the
rules never read it (same games); the plane's layout (last of all, the prefix
is the observation without it, the agent sized), its values against an
independent recomputation from the TW rule on BattleForce 2 / Downtown games
and on constructed states (prone, a bridge deck, depth 2), and seeded-error
controls.
"""
from __future__ import annotations

import dataclasses
import random
import warnings

import numpy as np
import pytest

from megamek_gym.config import LEGACY_DEFAULTS, MegaMekConfig
from megamek_gym.observation import (BOARD_CHANNELS, DEST_MOVE_CHANNELS, UNIT_STATE_CHANNELS,
                                     WATER_COVER_CHANNELS, board_channels_for_jump_mode,
                                     compute_obs_size_spatial, water_cover_channel_base)
from megamek_gym.sim import obs_los
from megamek_gym.sim.los import JavaSideLos

WOODLAND = "Map Set 6/16x17 Woodland"
BF2 = "Map Set 6/16x17 BattleForce 2"
DOWNTOWN = "Map Set 6/16x17 City (Downtown)"
HW = 16 * 17


def _cfg(board=WOODLAND, unit="Locust LCT-1V", **kw) -> MegaMekConfig:
    base = dict(backend="sim", board=board, rl_unit=unit, opponent_unit=unit, max_game_rounds=30,
                randomize_start=True, megamek_dir="../megamek")
    base.update(kw)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return MegaMekConfig(**base)


def _env(cfg):
    from megamek_gym.sim.env import MegaMekSimEnv
    return MegaMekSimEnv(config=cfg)


class TestConfig:
    def test_defaults_and_legacy(self):
        cfg = MegaMekConfig()
        assert cfg.obs_divided_java is True and cfg.water_cover_channel is False
        assert LEGACY_DEFAULTS["obs_divided_java"] is False and LEGACY_DEFAULTS["water_cover_channel"] is False
        saved = dataclasses.asdict(cfg)
        del saved["obs_divided_java"], saved["water_cover_channel"]
        old = MegaMekConfig.from_saved(saved)        # a checkpoint saved before the keys
        assert old.obs_divided_java is False and old.water_cover_channel is False

    def test_water_cover_is_sim_only(self):
        with pytest.raises(ValueError, match="water_cover_channel is sim only"):
            MegaMekConfig(backend="java", water_cover_channel=True)


# ------------------------------------------------------------ divided line in the env

# Woodland (8,7) / (14,7): Java's line of sight both ways, the table's none (T-079's pair)
RL_HEX, EN_HEX = (8, 7), (14, 7)


def _pinned(rule=False, java=True, **kw):
    env = _env(_cfg(WOODLAND, rl_fixed_coords=list(RL_HEX), opponent_fixed_coords=list(EN_HEX),
                    randomize_start=False, obs_los_rule=rule, obs_divided_java=java, **kw))
    obs, info = env.reset(seed=1)
    return env, env._game, obs, info


@pytest.mark.parametrize("rule", [False, True])
def test_every_reader_takes_javas_side(rule):
    for java in (False, True):
        env, g, _, _ = _pinned(rule, java, enemy_reach_channels=True, firing_mode="agent_target",
                               known_reply_channels=True, known_reply_fill="stay")
        if (g.rl_unit.x, g.rl_unit.y) != RL_HEX or (g.opp_unit.x, g.opp_unit.y) != EN_HEX:
            pytest.skip("a unit moved before the RL decision")       # moves-second round 1
        stay = [m for m in g._cached_rl_moves if (m["dest_x"], m["dest_y"]) == RL_HEX]
        assert stay and all(m["has_los_per_enemy"][0] is java for m in stay)
        assert g._los_from_rl() == (java, [java])
        assert (g.obs_los_table is g.los_table) is (not java)
        mask = env._spatial_masks_for(env._hex_move_lookup, g)
        target = [k for k in mask if "target" in k]
        assert target and bool(mask[target[0]][RL_HEX[1] * 16 + RL_HEX[0], 1]) is (java or g.rl_moves_first)
        env.close()


def test_princess_and_rules_read_the_table():
    """The view exists only for the observation: the game's own table is untouched and
    seeded games are the same game with the key on and off (actions, round logs, outcome)."""
    for seed in (1, 4):
        runs = []
        for java in (False, True):
            env = _env(_cfg(WOODLAND, unit="Trebuchet TBT-5S", obs_divided_java=java))
            env.reset(seed=seed)
            rng = random.Random(seed)
            acts = []
            for _ in range(30):
                key = rng.choice(sorted(env._hex_move_lookup))
                acts.append(key)
                _, _, t, tr, info = env.step(np.array([key[1] * 16 + key[0], key[2]]))
                if t or tr:
                    break
            assert isinstance(env._game.obs_los_table, JavaSideLos) is java
            runs.append((acts, repr(env._game.round_log), info["game_outcome"]))
            env.close()
        assert runs[0] == runs[1]


# ------------------------------------------------------------ water leg cover plane

class TestLayout:
    def test_counts_and_base(self):
        assert WATER_COVER_CHANNELS == 1
        assert board_channels_for_jump_mode(water_cover=True) == BOARD_CHANNELS + 1
        n = board_channels_for_jump_mode("heuristic", False, True, True, False, True,
                                         unit_state=True, dest_move=True)
        assert board_channels_for_jump_mode("heuristic", False, True, True, False, True, unit_state=True,
                                            dest_move=True, water_cover=True) == n + 1
        assert water_cover_channel_base("heuristic", False, True, True, False, True, True, True) == n
        assert water_cover_channel_base() == BOARD_CHANNELS
        assert n == water_cover_channel_base("heuristic", False, True, True, False, True, True, False) \
            + DEST_MOVE_CHANNELS
        assert compute_obs_size_spatial(16, 17, water_cover=True) == compute_obs_size_spatial(16, 17) + HW
        assert UNIT_STATE_CHANNELS == 15

    def test_agent_sized(self):
        from megamek_gym.agent import spatial_agent_kwargs
        base = dataclasses.asdict(_cfg(BF2))
        n0 = spatial_agent_kwargs(base)["cnn_channels"]
        assert spatial_agent_kwargs(dict(base, water_cover_channel=True))["cnn_channels"] == n0 + 1
        assert spatial_agent_kwargs(dict(base, water_cover_channel=True, dest_move_channels=True,
                                         unit_state_channels=True))["cnn_channels"] == n0 + 19

    def test_policy_inputs_and_inspector_name_it(self):
        from tests.sim_validation.policy_inputs import input_segments
        cfg = _cfg(BF2, enemy_reach_channels=True, dest_move_channels=True, water_cover_channel=True)
        segs = input_segments(cfg, 16, 17)
        assert segs[-1][0] == "water_cover" and segs[-2][0] == "dest_move.fall_risk"
        import importlib.util
        from pathlib import Path
        p = Path(__file__).resolve().parents[1] / "tools" / "viewer" / "training_inspector.py"
        spec = importlib.util.spec_from_file_location("training_inspector", p)
        ti = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ti)
        assert ti.channel_specs(cfg)[-1]["name"] == "water leg cover"


def _rollout(cfg, seed, n=25):
    env = _env(cfg)
    obs, _ = env.reset(seed=seed)
    out, rs = [obs], []
    rng = random.Random(seed)
    for _ in range(n):
        key = rng.choice(sorted(env._hex_move_lookup))
        obs, r, t, tr, _ = env.step(np.array([key[1] * 16 + key[0], key[2]]))
        out.append(obs)
        rs.append(r)
        if t or tr:
            break
    env.close()
    return out, rs


def test_plane_is_last_and_changes_nothing_else():
    """Same seeded game, same actions: the observation with the plane starts with the
    observation without it, and the rewards are the same."""
    off = _cfg(BF2, enemy_reach_channels=True, unit_state_channels=True, dest_move_channels=True,
               contact_counter_channel=True)
    on = dataclasses.replace(off, water_cover_channel=True)
    for seed in (2, 5):
        a, ra = _rollout(off, seed)
        b, rb = _rollout(on, seed)
        assert ra == rb and len(a) == len(b)
        n = a[0].shape[0]
        assert all(x.shape[0] + HW == y.shape[0] and np.array_equal(x, y[:n]) for x, y in zip(a, b))


def _rule_plane(game, legal_moves, lookup) -> set:
    """The TW rule written out (Java PartialCover.isInPartialWater, PartialCover.java:83-93):
    per destination, some move the (hex, facing) lookup executes leaves the unit standing
    (not prone) on the bottom of water of depth exactly 1 (elevation -1: its top at the
    surface; a bridge deck above the water is elevation >= 0). The end state (posture,
    elevation) is ``obs_los.rl_ghost``'s, which test_obs_los_rule.py checks against the
    played moves."""
    b = game.board
    out = set()
    for idx in lookup.values():
        m = legal_moves[idx]
        x, y = m["dest_x"], m["dest_y"]
        g = obs_los.rl_ghost(game, game.rl_unit, m)
        if b.water_depth(x, y) == 1 and not g.prone and g.elevation == -1:
            out.add((x, y))
    return out


def _plane(env, obs) -> set:
    from megamek_gym.observation import OBS_SIZE
    base = water_cover_channel_base(env._jump_mode, env._princess_reply, env._enemy_reach,
                                    env._reply_block, env._reply_block_conf, env._contact_counter,
                                    env._unit_state, env._dest_move)
    plane = obs[OBS_SIZE + base * HW: OBS_SIZE + (base + 1) * HW]
    assert set(np.unique(plane)) <= {0.0, 1.0}
    return {(int(i) % 16, int(i) // 16) for i in np.flatnonzero(plane)}


def _check_played(board, unit, seeds) -> dict:
    cov = {"decisions": 0, "lit": 0, "rl in water": 0, "rl prone in water": 0}
    for seed in seeds:
        env = _env(_cfg(board, unit, water_cover_channel=True, max_game_rounds=20))
        obs, _ = env.reset(seed=seed)
        rng = random.Random(seed)
        for _ in range(25):
            g = env._game
            got = _plane(env, obs)
            want = _rule_plane(g, g._cached_rl_moves, env._hex_move_lookup)
            assert got == want, (seed, g.round, sorted(got ^ want))
            cov["decisions"] += 1
            cov["lit"] += len(got)
            wet = g.board.water_depth(g.rl_unit.x, g.rl_unit.y) > 0
            cov["rl in water"] += wet
            cov["rl prone in water"] += wet and g.rl_unit.prone
            # drift toward the water: most moves end on a lit hex when there is one
            keys = sorted(env._hex_move_lookup)
            lit = [k for k in keys if (k[0], k[1]) in got]
            key = rng.choice(lit if lit and rng.random() < 0.7 else keys)
            obs, _, t, tr, _ = env.step(np.array([key[1] * 16 + key[0], key[2]]))
            if t or tr:
                break
        env.close()
    return cov


@pytest.mark.parametrize("board,unit,seeds", [(BF2, "Locust LCT-1V", range(1, 9)),
                                              (BF2, "UrbanMech UM-R60", range(1, 7)),
                                              (DOWNTOWN, "Jenner JR7-D", range(1, 7))])
def test_plane_matches_the_rule_in_play(board, unit, seeds):
    cov = _check_played(board, unit, seeds)
    assert cov["decisions"] > 20 and cov["lit"] > 0 and cov["rl in water"] > 0, cov


class TestConstructed:
    """The RL unit placed by hand on BattleForce 2 (depth-1 water at (1,9) / (1,10), the
    bridge deck over depth-1 water at (2,6)) and Downtown (depth 1 at (7,7), depth 2 at
    (7,8)): the decision's plane rebuilt for the placed state."""

    def _decision(self, board, hex_, prone=False, cannot_stand=False):
        from megamek_gym.sim.env import build_hex_move_lookup
        env = _env(_cfg(board, "Locust LCT-1V", water_cover_channel=True, randomize_start=False,
                        rl_fixed_coords=list(hex_), opponent_fixed_coords=[8, 0]))
        env.reset(seed=1)
        g = env._game
        rl = g.rl_unit
        assert (rl.x, rl.y) == tuple(hex_)
        rl.prone = prone
        if cannot_stand:            # a get-up no roll of 2d6 makes (a target above 12)
            g.stand_up_target = lambda unit: 13
        obs_dict = g._build_observation()
        legal = obs_dict["legal_moves"]
        lookup = build_hex_move_lookup(legal, rl.walk_mp, env._jump_mode)
        obs, _ = env._spatial_obs(g, obs_dict, legal, 0, lookup=lookup)
        return g, legal, lookup, _plane(env, obs)

    def test_standing_in_depth_one(self):
        g, legal, lookup, lit = self._decision(BF2, (1, 10))
        assert (1, 10) in lit
        assert (2, 6) not in lit                                # the bridge deck
        assert all(g.board.water_depth(*h) == 1 for h in lit)
        assert lit == _rule_plane(g, legal, lookup)

    def test_prone_in_water(self):
        """A prone mek has no leg cover; its own hex is lit only if some executed move there
        gets it up (a get-up with a chance)."""
        g, legal, lookup, lit = self._decision(BF2, (1, 10), prone=True)
        ups = [i for k, i in lookup.items() if k[:2] == (1, 10)
               and not obs_los.move_ends_prone(g, g.rl_unit, legal[i])]
        assert ups and (1, 10) in lit
        assert lit == _rule_plane(g, legal, lookup)

    def test_prone_and_cannot_stand(self):
        """Every move there leaves it prone: no hex is lit."""
        g, legal, lookup, lit = self._decision(BF2, (1, 10), prone=True, cannot_stand=True)
        assert lookup and all(obs_los.move_ends_prone(g, g.rl_unit, legal[i]) or
                              (legal[i]["dest_x"], legal[i]["dest_y"]) != (1, 10)
                              for i in lookup.values())
        assert (1, 10) not in lit
        assert lit == _rule_plane(g, legal, lookup)

    def test_depth_two_is_never_lit(self):
        g, legal, lookup, lit = self._decision(DOWNTOWN, (7, 7))
        assert g.board.water_depth(7, 8) == 2 and (7, 8) not in lit
        assert (7, 7) in lit


def test_seeded_errors_are_caught(monkeypatch):
    """The checks fail when the plane's rule is wrong: posture ignored (a prone mek lit),
    a deck counted as the bottom."""
    from megamek_gym.sim import firing
    t = TestConstructed()
    monkeypatch.setattr(firing, "water_partial_cover",
                        lambda u, b: b.water_depth(u.x, u.y) == 1 and u.elevation == -1)
    with pytest.raises(AssertionError):
        t.test_prone_and_cannot_stand()
    monkeypatch.setattr(firing, "water_partial_cover",
                        lambda u, b: b.water_depth(u.x, u.y) == 1 and not u.prone)
    with pytest.raises(AssertionError):
        t.test_standing_in_depth_one()
