"""``obs_divided_java`` (T-023: the observation's divided-line side) and the water
leg-cover plane ``water_cover_channel`` (T-683) in the sim env
(docs/experiments/2026-12-17-obs-divided-line-and-water-cover.md). Java's facts
behind both: ``tests/test_obs_cover_java.py``.

Covers: config (defaults, ``LEGACY_DEFAULTS``, sim only); every observation
reader of the line on a pair Java sees through and the table does not
(Woodland (8,7) / (14,7)), on and off, with and without ``obs_los_rule``:
per-move LOS and ``has_los_current`` (the CoverReward gate) on the opening
decision (RL moves first); on a constructed moves-second decision (the
enemy's hex known, so every reader commits to a line) the reach block's LOS
fraction / min range with LOS, the known-reply and Princess-reply LOS planes
and the agent-target mask; the rule path's off-surface line (``obs_los.los_block``:
a prone RL unit that cannot stand) through the reach plane;
``obs_divided_java`` off = the table; Princess and the rules never read it
(same games); the plane's layout (last of all, the prefix is the observation
without it, the agent sized, the contact plane in its own channel with the
water plane on), its values against an independent recomputation from the TW
rule on BattleForce 2 / Downtown games and on constructed states (prone, a
bridge deck, depth 2), and seeded-error controls.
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

# Woodland (8,7) / (14,7): Java's line of sight from (8,7) only (tests/data/fire_gate_flip_pair.json), the table's none (a flip pair)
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
        env.close()


def _moves_second(rule, java, prone=False, **kw):
    """The pinned Woodland position as a moves-second decision: the enemy has moved (it
    stays at (14,7)), so its hex is known to every reader. *prone*: the RL unit lies at
    (8,7) and no roll can get it up (every move leaves it there, prone: the rule path's
    off-surface line, ``obs_los.los_block``). Returns the env, the game, the observation
    vector and the masks of the rebuilt decision."""
    from megamek_gym.sim.env import build_hex_move_lookup
    env, g, _, _ = _pinned(rule, java, **kw)
    assert (g.rl_unit.x, g.rl_unit.y) == RL_HEX and (g.opp_unit.x, g.opp_unit.y) == EN_HEX
    g.rl_moves_first = False
    if prone:
        g.rl_unit.prone = True
        g.stand_up_target = lambda unit: 13
    obs_dict = g._build_observation()
    legal = obs_dict["legal_moves"]
    lookup = build_hex_move_lookup(legal, g.rl_unit.walk_mp, env._jump_mode)
    vec, _ = env._spatial_obs(g, obs_dict, legal, 0, lookup=lookup)
    return env, g, vec, env._spatial_masks_for(lookup, g), lookup


def _at(vec, ch, hx, hy):
    from megamek_gym.observation import OBS_SIZE
    return float(vec[OBS_SIZE + ch * HW + hy * 16 + hx])


@pytest.mark.parametrize("rule", [False, True])
@pytest.mark.parametrize("java", [False, True])
def test_moves_second_readers_take_javas_side(rule, java):
    """Enemy hex known: the reach block's LOS fraction and min range with LOS, the
    known-reply LOS plane and the agent-target mask at (8,7) say Java's line to (14,7)
    (``obs_divided_java``), the table's none (legacy); every destination's reach LOS
    fraction is the observation's table read to the enemy's hex."""
    from megamek_gym.observation import pred_reply_channel_base, reach_channel_base
    from megamek_gym.sim.reach import DIST_SCALE
    env, g, vec, mask, lookup = _moves_second(rule, java, enemy_reach_channels=True,
                                              known_reply_channels=True, firing_mode="agent_target")
    want = 1.0 if java else 0.0
    reach = reach_channel_base(env._jump_mode, False)
    known = pred_reply_channel_base(env._jump_mode, False, True)
    hx, hy = RL_HEX
    assert _at(vec, reach + 3, hx, hy) == want                         # LOS fraction
    assert _at(vec, reach + 4, hx, hy) == pytest.approx(want * 6 / DIST_SCALE)   # min range with LOS
    assert _at(vec, known + 1, hx, hy) == want                         # known-reply LOS
    assert bool(mask["target_mask"][hy * 16 + hx, 1]) is java          # agent_target mask
    view = JavaSideLos.of(g.los_table) if java else g.los_table
    for x, y in {(k[0], k[1]) for k in lookup}:
        if (x, y) != EN_HEX:
            assert _at(vec, reach + 3, x, y) == float(view.has_los(x, y, *EN_HEX)), (x, y)
    env.close()


@pytest.mark.parametrize("java", [False, True])
def test_moves_second_princess_reply_takes_javas_side(java):
    """The Princess-reply block's LOS plane (a diagnostic, ``reply.predict_replies``)
    at (8,7) with the enemy's hex known: Java's line under ``obs_divided_java``."""
    from megamek_gym.observation import reply_channel_base
    env, g, vec, _, _ = _moves_second(False, java, princess_reply_channels=True)
    assert _at(vec, reply_channel_base(env._jump_mode) + 1, *RL_HEX) == (1.0 if java else 0.0)
    env.close()


@pytest.mark.parametrize("java", [False, True])
def test_rule_path_off_surface_line_takes_javas_side(java):
    """``obs_los_rule``: the RL unit prone at (8,7) (its top a level lower, off the hex
    surface) reads its reach line through ``obs_los.los_block``'s per-pair branch. Prone
    at (8,7) to a standing mek at (14,7) is the one Woodland pair whose Java side
    (``fire_effects``, what fire reads: ``firing.unit_fire_los``) differs from the
    table's either-side line at those heights (``los_at``)."""
    from megamek_gym.observation import reach_channel_base
    from megamek_gym.sim import firing
    env, g, vec, _, _ = _moves_second(True, java, prone=True, enemy_reach_channels=True)
    me = obs_los.ghost(*RL_HEX, True, g.rl_unit.elevation)
    fire = bool(firing.unit_fire_los(me, g.opp_unit, g.board, g.los_table)[0])
    assert fire is True                                    # Java's line, as fire draws it
    assert _at(vec, reach_channel_base(env._jump_mode, False) + 3, *RL_HEX) == (1.0 if java else 0.0)
    env.close()


@pytest.mark.parametrize("java", [False, True])
@pytest.mark.parametrize("prone", [False, True])
def test_rl_fire_gate_takes_javas_side(java, prone):
    """The RL fire gate (``Game._rl_can_see``: Java's ``canSee``, FireControl.java:3288-3291)
    reads Java's line at the units' heights whatever the observation's key: standing at
    (8,7) it sees (14,7), where the table's either side has none; prone there too (the one
    off-surface Woodland pair of the flip, as fire draws it). Both fire gates: the closest
    enemy (heuristic) and the ``agent_target`` choice, which the mask now offers; standing,
    the Locust fires (prone, its plan has no shot: the gate only lets the plan be made)."""
    from megamek_gym.sim import firing
    env, g, _vec, mask, _ = _moves_second(False, java, prone=prone, firing_mode="agent_target")
    assert not g.los_table.has_los(*RL_HEX, *EN_HEX)
    assert bool(firing.unit_fire_los(g.rl_unit, g.opp_unit, g.board, g.los_table)[0])
    assert g._rl_can_see(g.opp_unit)
    assert g._find_closest_enemy_with_los() is g.opp_unit
    if java and not prone:
        assert bool(mask["target_mask"][RL_HEX[1] * 16 + RL_HEX[0], 1])
    for target in (None, 1) if not prone else ():     # heuristic, then the agent's enemy 1
        c = g.clone(seed=1)
        c._fire_target = target
        rl_result, _ = c._resolve_firing()
        assert rl_result.get("target") == g.opp_unit.entity_id and rl_result["heat_generated"] > 0, (
            target, rl_result)
    env.close()


def test_princess_and_rules_read_the_table():
    """The view exists only for the observation: the game's own table is untouched and
    seeded games are the same game with the key on and off (actions, round logs, outcome).
    (The rules and Princess draw Java's side themselves: ``firing.unit_fire_los``,
    ``princess.standing_table``.)"""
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


def test_contact_plane_keeps_its_channel_with_the_water_plane():
    """``contact_counter_channel`` with the water plane and no unit-state / destination-move
    block: the contact plane stays in its own channel (``contact_channel_base``), not the
    last one, and the water plane after it keeps its 0 / 1 values (BattleForce 2, the
    Locust standing in depth-1 water at (1,10): its hex lit)."""
    from megamek_gym.observation import OBS_SIZE, contact_channel_base
    from megamek_gym.sim.env import build_hex_move_lookup
    env = _env(_cfg(BF2, "Locust LCT-1V", water_cover_channel=True, contact_counter_channel=True,
                    randomize_start=False, rl_fixed_coords=[1, 10], opponent_fixed_coords=[8, 0]))
    env.reset(seed=1)
    g = env._game
    obs_dict = g._build_observation()
    legal = obs_dict["legal_moves"]
    lookup = build_hex_move_lookup(legal, g.rl_unit.walk_mp, env._jump_mode)
    vec, _ = env._spatial_obs(g, obs_dict, legal, 3, lookup=lookup)       # 3 rounds out of contact
    ch = contact_channel_base(env._jump_mode, env._princess_reply, env._enemy_reach,
                              env._reply_block, env._reply_block_conf)
    assert ch + 1 == water_cover_channel_base(env._jump_mode, env._princess_reply, env._enemy_reach,
                                              env._reply_block, env._reply_block_conf, True)
    assert np.all(vec[OBS_SIZE + ch * HW: OBS_SIZE + (ch + 1) * HW] == np.float32(0.3))
    lit = _plane(env, vec)
    assert (1, 10) in lit and lit == obs_los.water_cover_hexes(g, legal, lookup)
    env.close()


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
