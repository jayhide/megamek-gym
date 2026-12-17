"""The unit-state and destination-move blocks of D-010 / D-011 (``unit_state_channels``,
``dest_move_channels``; docs/experiments/2026-12-17-unit-state-block.md).

Covers: config (defaults off, ``LEGACY_DEFAULTS``, sim only, YAML round trip); the layout (the
blocks after the contact plane, in this order, the agent sized for them, every earlier block and
the contact plane where they were: the observation with a key on starts with the observation
without it); the fact functions on constructed records (Java's ``moved`` names read as the sim's
``movement_type``); seeded sim games where every plane equals an independent recomputation from
the game's units and the env's (hex, facing) lookup (a hand-written TW movement table, the
executed move per facing), moves-first and moves-second decisions, dry weapons, pilot hits, jumps
and an injected immobile enemy all met; seeded-error controls; the stored Java records (the fact
read from Java's own fields against the sim rebuild of the same record, ``tests/sim_validation``;
Java's legal list against the sim's on the move corpus); the T-083 round trip with the blocks on
(Java's observation format rebuilt and encoded: the same input as the live env); off = the same
observations; a short ``train_ppo.py`` run with both keys and ``eval.py`` on its checkpoint; the
encoding's speed cost.
"""
from __future__ import annotations

import dataclasses
import json
import os
import random
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pytest
import yaml

from megamek_gym.config import LEGACY_DEFAULTS, MegaMekConfig
from megamek_gym.observation import (
    BOARD_CHANNELS, CONTACT_CHANNELS, DEST_MOVE_CHANNELS, MAX_OPPONENTS, OBS_SIZE, REACH_CHANNELS,
    UNIT_MOVE_FACTS, UNIT_STATE_CHANNELS, UNIT_STATE_FACTS, board_channels_for_jump_mode,
    compute_obs_size_spatial, contact_channel_base, dest_move_channel_base, dest_move_values,
    planned_movement_type,
    unit_move_facts, unit_state_channel_base, unit_state_facts, unit_state_values,
)

ROOT = Path(__file__).resolve().parents[1]
WOODLAND = "Map Set 6/16x17 Woodland"
#: attacker movement modifier by movement type, written out (sprint: 4 = cannot fire)
ATTACKER_MOD = {"none": 0, "walk": 1, "run": 2, "jump": 3, "skid": 3, "sprint": 4}
DESERT = "Map Set 3/16x17 Desert Mountain 2"
HW = 16 * 17
KEYS = ("unit_state_channels", "dest_move_channels")


def _cfg(unit="UrbanMech UM-R60", board=WOODLAND, **kw) -> MegaMekConfig:
    base = dict(rl_unit=unit, opponent_unit=unit, board=board, randomize_start=True,
                max_game_rounds=40, enemy_reach_channels=True, known_reply_channels=True)
    base.update(kw)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return MegaMekConfig(**base)


# ---------------------------------------------------------------- config

class TestConfig:
    def test_defaults_and_legacy(self):
        cfg = MegaMekConfig()
        assert cfg.unit_state_channels is False and cfg.dest_move_channels is False
        for k in KEYS:
            assert LEGACY_DEFAULTS[k] is False
        saved = dataclasses.asdict(MegaMekConfig())
        for k in KEYS:
            saved.pop(k)
        loaded = MegaMekConfig.from_saved(saved)
        assert (loaded.unit_state_channels, loaded.dest_move_channels) == (False, False)

    @pytest.mark.parametrize("key", KEYS)
    def test_sim_only(self, key):
        with pytest.raises(ValueError, match="sim only"):
            MegaMekConfig(backend="java", **{key: True})

    def test_multi_opponent_allowed(self):
        MegaMekConfig(opponent_unit=["Locust LCT-1V", "Locust LCT-1V"], num_opponents=2,
                      unit_state_channels=True, dest_move_channels=True)

    def test_yaml_roundtrip(self, tmp_path):
        cfg = _cfg(unit_state_channels=True, dest_move_channels=True)
        cfg.save(str(tmp_path / "c.yaml"))
        back = MegaMekConfig.load(str(tmp_path / "c.yaml"))
        assert (back.unit_state_channels, back.dest_move_channels) == (True, True)


# ---------------------------------------------------------------- layout

class TestLayout:
    def test_counts_and_bases(self):
        assert UNIT_STATE_CHANNELS == (1 + MAX_OPPONENTS) * UNIT_STATE_FACTS + MAX_OPPONENTS * UNIT_MOVE_FACTS == 15
        assert DEST_MOVE_CHANNELS == 3
        n_k = board_channels_for_jump_mode("heuristic", False, True, True)        # reach + kzero
        assert n_k == BOARD_CHANNELS + REACH_CHANNELS + 4
        for contact in (False, True):
            n_c = n_k + (CONTACT_CHANNELS if contact else 0)
            assert board_channels_for_jump_mode("heuristic", False, True, True, False, contact,
                                                unit_state=True) == n_c + 15
            assert board_channels_for_jump_mode("heuristic", False, True, True, False, contact,
                                                dest_move=True) == n_c + 3
            assert board_channels_for_jump_mode("heuristic", False, True, True, False, contact,
                                                unit_state=True, dest_move=True) == n_c + 18
            assert unit_state_channel_base("heuristic", False, True, True, False, contact) == n_c
            assert dest_move_channel_base("heuristic", False, True, True, False, contact, True) == n_c + 15
            assert dest_move_channel_base("heuristic", False, True, True, False, contact, False) == n_c
        # the contact plane stays where it was
        assert contact_channel_base("heuristic", False, True, True) == n_k
        assert compute_obs_size_spatial(16, 17, enemy_reach=True, predicted_reply=True, unit_state=True,
                                        dest_move=True) == OBS_SIZE + (n_k + 18) * HW
        assert board_channels_for_jump_mode("action", unit_state=True) == BOARD_CHANNELS + 3 + 15

    def test_agent_sized(self):
        from megamek_gym.agent import SpatialHierarchicalAgent, spatial_agent_kwargs
        base = dataclasses.asdict(_cfg())
        n0 = spatial_agent_kwargs(base)["cnn_channels"]
        assert spatial_agent_kwargs(dict(base, unit_state_channels=True))["cnn_channels"] == n0 + 15
        assert spatial_agent_kwargs(dict(base, dest_move_channels=True))["cnn_channels"] == n0 + 3
        assert spatial_agent_kwargs(dict(base, unit_state_channels=True,
                                         dest_move_channels=True))["cnn_channels"] == n0 + 18
        assert spatial_agent_kwargs({})["cnn_channels"] == BOARD_CHANNELS   # pre-key checkpoint
        a = SpatialHierarchicalAgent(**spatial_agent_kwargs(dict(base, unit_state_channels=True,
                                                                 dest_move_channels=True)))
        env = _env(_cfg(unit_state_channels=True, dest_move_channels=True))
        obs, info = env.reset(seed=2)
        from megamek_gym.agent import select_action_greedy
        import torch
        select_action_greedy(a, obs, info["action_mask"], torch.device("cpu"))

    @pytest.mark.parametrize("contact", [False, True])
    def test_prefix_is_the_observation_without_the_keys(self, contact):
        """Same seeded game, same actions: the observation with the keys on starts with the
        observation without them (the contact plane included, written at its own channel), and
        the blocks come in the order unit state, destination move."""
        off = _cfg(board=DESERT, contact_counter_channel=contact)
        us = dataclasses.replace(off, unit_state_channels=True)
        dm = dataclasses.replace(off, dest_move_channels=True)
        both = dataclasses.replace(off, unit_state_channels=True, dest_move_channels=True)
        envs = [_env(c) for c in (off, us, dm, both)]
        obs = [e.reset(seed=2)[0] for e in envs]
        n = obs[0].shape[0]
        assert [o.shape[0] for o in obs] == [n, n + 15 * HW, n + 3 * HW, n + 18 * HW]
        rng = random.Random(3)
        seen_contact = False
        for _ in range(30):
            assert all(np.array_equal(obs[0], o[:n]) for o in obs[1:])
            assert np.array_equal(obs[3][n:n + 15 * HW], obs[1][n:])
            assert np.array_equal(obs[3][n + 15 * HW:], obs[2][n:])
            if contact:
                seen_contact |= bool(obs[0][n - HW:].any())
            key = rng.choice(sorted(envs[0]._hex_move_lookup))
            act = np.array([key[1] * 16 + key[0], key[2]])
            res = [e.step(act) for e in envs]
            obs = [r[0] for r in res]
            if res[0][2] or res[0][3]:
                break
        if contact:
            assert seen_contact, "no round out of contact: the test did not see the counter plane"


def _env(cfg):
    from megamek_gym.sim.env import MegaMekSimEnv
    return MegaMekSimEnv(config=cfg)


# ---------------------------------------------------------------- facts on records

def _w(name, dmg, **kw):
    return {"name": name, "damage": dmg, "location": 1, **kw}


class TestFacts:
    def test_dry_share_counts_usable_weapons_only(self):
        u = {"weapons": [_w("AC/10", 10, out_of_ammo=True), _w("Small Laser", 3),
                         _w("Medium Laser", 5, destroyed=True, out_of_ammo=False),
                         _w("SRM 4", 8, destroyed=True, out_of_ammo=True)],
             "crit_state": {"pilot_hits": 2}}
        dry, hits, imm = unit_state_facts(u)
        assert dry == pytest.approx(10 / 13) and hits == pytest.approx(2 / 6) and imm == 0.0

    def test_no_usable_weapon_reads_zero(self):
        assert unit_state_facts({"weapons": [_w("AC/10", 10, destroyed=True, out_of_ammo=True)]})[0] == 0.0

    @pytest.mark.parametrize("rec,imm", [({"shutdown": True}, 1.0), ({"crew_unconscious": True}, 1.0),
                                         ({"shutdown": False, "crew_unconscious": False}, 0.0)])
    def test_immobile(self, rec, imm):
        assert unit_state_facts({"weapons": [], **rec})[2] == imm

    def test_pilot_hits_capped(self):
        assert unit_state_facts({"weapons": [], "crit_state": {"pilot_hits": 9}})[1] == 1.0

    def test_absent_or_destroyed_is_zero(self):
        assert unit_state_facts(None) == (0.0, 0.0, 0.0)
        assert unit_state_facts({"destroyed": True, "shutdown": True, "weapons": [],
                                 "crit_state": {"pilot_hits": 3}}) == (0.0, 0.0, 0.0)
        assert unit_move_facts({"destroyed": True, "movement_type": "run", "delta_distance": 5}, True) == (0, 0, 0)

    @pytest.mark.parametrize("mt,java,hexes,tmm,amm", [
        ("walk", "MOVE_WALK", 4, 1, 1), ("run", "MOVE_RUN", 7, 3, 2), ("jump", "MOVE_JUMP", 5, 3, 3),
        ("none", "MOVE_NONE", 0, 0, 0), ("skid", "MOVE_SKID", 3, 3, 3), ("sprint", "MOVE_SPRINT", 10, 3, 4),
        ("run", "MOVE_RUN", 10, 4, 2), ("walk", "MOVE_WALK", 2, 0, 1),
    ])
    def test_move_facts(self, mt, java, hexes, tmm, amm):
        sim = {"movement_type": mt, "delta_distance": hexes, "mp_used": hexes}
        jav = {"moved": java, "delta_distance": hexes, "mp_used": hexes}
        want = (1.0, tmm / 6, amm / 4)
        assert unit_move_facts(sim, True) == pytest.approx(want)
        assert unit_move_facts(jav, True) == pytest.approx(want)
        assert unit_move_facts(sim, False) == (0.0, 0.0, 0.0)     # not moved before the RL unit

    def test_values_layout(self):
        rl = {"weapons": [], "crit_state": {"pilot_hits": 1}}
        e1 = {"weapons": [], "shutdown": True, "movement_type": "jump", "delta_distance": 3}
        v = unit_state_values(rl, [e1], rl_moves_first=False)
        assert len(v) == 15
        assert v[0:3] == pytest.approx([0, 1 / 6, 0])
        assert v[3:6] == pytest.approx([0, 0, 1])
        assert v[6:9] == [0, 0, 0]                           # enemy 2: absent
        assert v[9:12] == pytest.approx([1, 2 / 6, 3 / 4])   # enemy 1's move: 3 hexes (1) + jump
        assert v[12:15] == [0, 0, 0]
        assert unit_state_values(rl, [e1], rl_moves_first=True)[9:15] == [0] * 6


# ---------------------------------------------------------------- independent recomputation

def _tw_tmm(hexes: int, jump: bool) -> int:
    """Total Warfare's target movement modifier table, written out here."""
    for top, mod in ((2, 0), (4, 1), (6, 2), (9, 3), (17, 4), (24, 5)):
        if hexes <= top:
            return mod + jump
    return 6 + jump


def expected_unit_values(game) -> list[float]:
    """The unit-state planes recomputed from the game's ``Unit`` objects."""
    def state(u):
        if u is None or u.destroyed:
            return [0.0, 0.0, 0.0]
        from megamek_gym.reward import weapon_unusable
        d = u.to_obs_dict()
        usable = dry = 0.0
        for i, w in enumerate(u.template.weapons):
            if weapon_unusable(d["weapons"][i], d):
                continue
            dmg = w.damage * w.cluster_size if w.is_cluster else w.damage
            usable += dmg
            if not u.has_ammo_for(i):
                dry += dmg
        return [dry / usable if usable else 0.0, min(u.pilot_hits, 6) / 6,
                float(u.shutdown or u.unconscious)]

    def move(u):
        if u is None or u.destroyed or game.rl_moves_first:
            return [0.0, 0.0, 0.0]
        mt = u.movement_type
        tmm = 0 if (mt == "none" and u.moved_hexes == 0) else (
            _tw_tmm(u.moved_hexes, mt == "jump") + {"skid": 2, "sprint": -1}.get(mt, 0))
        return [1.0, tmm / 6, {"none": 0, "walk": 1, "run": 2, "jump": 3, "skid": 3, "sprint": 4}[mt] / 4]

    opps = sorted(game.opp_units, key=lambda o: o.entity_id)
    slots = [opps[i] if i < len(opps) else None for i in range(MAX_OPPONENTS)]
    out = state(game.rl_unit)
    for u in slots:
        out += state(u)
    for u in slots:
        out += move(u)
    return out


def expected_dest_values(legal: list, lookup: dict, unit: dict) -> dict:
    """Per hex, from the env's lookup: each facing's executed move, its TMM from the table,
    the facing with the largest (then fewest MP, then lowest facing). *unit*: the RL unit's
    record. Movement type written out from the rules: jump; no MP none; up to walk MP walk;
    sprint (TMM -1, cannot fire); run; a prone unit with 1 run MP that gets up (not a
    prone turn, not held down by a destroyed gyro) runs (Java MoveStep.compileIllegal)."""
    walk, run = unit["mp_walk"], unit["mp_run"]
    gyro_out = unit.get("crit_state", {}).get("gyro_hits", 0) >= 2
    per_hex: dict = {}
    for (x, y, f), i in lookup.items():
        m = legal[i]
        mp = m.get("mp_used", 0)
        jump = bool(m.get("is_jump"))
        if jump:
            mt = "jump"
        elif mp <= 0:
            mt = "none"
        elif mp <= walk:
            mt = "walk"
        else:
            mt = "sprint" if m.get("is_sprint") else "run"
        gets_up = unit.get("prone") and not m.get("prone") and not (gyro_out and not (run == 1 and mp == 1))
        if mt == "walk" and gets_up and run == 1:
            mt = "run"
        h = m.get("hexes_moved", 0)
        tmm = 0 if mt == "none" else _tw_tmm(h, jump) - (mt == "sprint")
        amm = {"none": 0, "walk": 1, "run": 2, "jump": 3, "sprint": 4}[mt]
        per_hex.setdefault((x, y), []).append(((-tmm, mp, f),
                                               (min(tmm, 6) / 6, amm / 4, 1 - m.get("success_probability", 1.0))))
    return {k: min(v)[1] for k, v in per_hex.items()}


def check_decision(env, obs, unit_fn=expected_unit_values, dest_fn=expected_dest_values) -> list[str]:
    """Differences between the observation's two blocks and the recomputation."""
    game = env._game
    cfg_contact = env._contact_counter
    us_base = unit_state_channel_base(env._jump_mode, env._princess_reply, env._enemy_reach,
                                      env._reply_block, env._reply_block_conf, cfg_contact)
    dm_base = dest_move_channel_base(env._jump_mode, env._princess_reply, env._enemy_reach,
                                     env._reply_block, env._reply_block_conf, cfg_contact, env._unit_state)
    bad = []
    if env._unit_state:
        want = unit_fn(game)
        for k, v in enumerate(want):
            plane = obs[OBS_SIZE + (us_base + k) * HW: OBS_SIZE + (us_base + k + 1) * HW]
            if not np.allclose(plane, v, atol=1e-6):
                bad.append(f"unit plane {k}: {plane[0]} != {v}")
    if env._dest_move:
        legal = env._last_raw_obs["legal_moves"]
        want = dest_fn(legal, env._hex_move_lookup, _rl_unit_dict(env))
        got = np.zeros((3, HW), dtype=np.float32)
        for (x, y), vals in want.items():
            got[:, y * 16 + x] = vals
        planes = obs[OBS_SIZE + dm_base * HW: OBS_SIZE + (dm_base + 3) * HW].reshape(3, HW)
        if not np.allclose(planes, got, atol=1e-6):
            bad.append(f"dest planes differ at {int((np.abs(planes - got) > 1e-6).sum())} values")
    return bad


def play_and_check(cfg, seeds, policy_seed=0, **fns):
    env = _env(cfg)
    rng = random.Random(policy_seed)
    n, bad = 0, []
    seen = {"moves_first": 0, "moves_second": 0, "rl_dry": 0, "opp_dry": 0, "opp_pilot": 0,
            "rl_pilot": 0, "opp_jumped": 0, "dest_jump": 0, "dest_tmm_varies": 0}
    for s in seeds:
        obs, info = env.reset(seed=s)
        done = False
        while not done:
            bad += [(s, env._game.round, b) for b in check_decision(env, obs, **fns)]
            g = env._game
            seen["moves_first" if g.rl_moves_first else "moves_second"] += 1
            for side, u in (("rl", g.rl_unit), ("opp", g.opp_units[0])):
                seen[f"{side}_dry"] += any(not u.has_ammo_for(i) for i in range(len(u.template.weapons)))
                seen[f"{side}_pilot"] += u.pilot_hits > 0
            seen["opp_jumped"] += (not g.rl_moves_first) and g.opp_units[0].movement_type == "jump"
            legal = env._last_raw_obs["legal_moves"]
            seen["dest_jump"] += any(legal[i].get("is_jump") for i in env._hex_move_lookup.values())
            n += 1
            key = rng.choice(sorted(env._hex_move_lookup))
            obs, _, te, tr, info = env.step(np.array([key[1] * 16 + key[0], key[2]]))
            done = te or tr
    return n, bad, seen


CASES = [("UrbanMech UM-R60", WOODLAND, range(1, 7)), ("Jenner JR7-D", WOODLAND, range(1, 5)),
         ("Hunchback HBK-4G", DESERT, range(1, 5))]


def _rl_unit_dict(env) -> dict:
    rid = env._game.rl_unit.entity_id
    return next(u for u in env._last_raw_obs["units"] if u.get("id") == rid)


def play_realized(cfg, seeds, max_steps=60):
    """Random play; before each step the planned (TMM, attacker modifier) of the CHOSEN
    (hex, facing)'s move (``observation.planned_move_facts``, what the destination planes
    are built from), after it the modifiers the RL unit actually has once its move is
    executed (``Game._move_rl`` wrapped: the unit's movement_type and moved_hexes right
    after its move, before the end-of-phase rolls). Moves that fell, skidded, were refused
    a step or ended in a failed stand-up are excluded: the plan cannot know them."""
    from megamek_gym.observation import planned_move_facts
    from megamek_gym.sim.firing import target_movement_modifier, target_movement_type_modifier
    env = _env(cfg)
    bad, seen = [], {"n": 0, "excluded": 0, "prone_stand": 0, "stand_run1": 0, "sprint": 0,
                     "jump": 0, "run": 0, "walk": 0}
    for seed in seeds:
        obs, info = env.reset(seed=seed)
        game = env._game
        real = {}
        orig = game._move_rl

        def wrapped(rl_moves, action, _orig=orig, _game=game, _real=real):
            info, act = _orig(rl_moves, action)
            u = _game.rl_unit
            _real.update(info=info or {}, mt=u.movement_type, hexes=u.moved_hexes)
            return info, act
        game._move_rl = wrapped
        rng = random.Random(seed)
        done, steps = False, 0
        while not done and steps < max_steps:
            steps += 1
            if not env._hex_move_lookup:
                break
            key = rng.choice(sorted(env._hex_move_lookup))
            m = env._last_raw_obs["legal_moves"][env._hex_move_lookup[key]]
            unit = _rl_unit_dict(env)
            planned = planned_move_facts(m, unit)
            was_prone = bool(unit.get("prone"))
            run1 = game.rl_unit.run_mp == 1
            real.clear()
            obs, _, te, tr, info = env.step(np.array([key[1] * env.board_width + key[0], key[2]]))
            done = te or tr
            if not real:
                continue
            mi = real["info"]
            if (mi.get("fell") or mi.get("skid") or "refused_step" in mi or mi.get("standup_falls")
                    or real["mt"] == "skid"):
                seen["excluded"] += 1
                continue
            mt, hexes = real["mt"], real["hexes"]
            tmm = 0 if mt == "none" and hexes <= 0 else (
                target_movement_modifier(hexes, mt == "jump") + target_movement_type_modifier(mt))
            got = (tmm, ATTACKER_MOD[mt])
            seen["n"] += 1
            seen[mt] = seen.get(mt, 0) + 1
            if was_prone and m.get("mp_used", 0) > 0 and not game.rl_unit.prone:
                seen["prone_stand"] += 1
                seen["stand_run1"] += run1
            if planned != got:
                bad.append((seed, key, mt, hexes, planned, got))
    return bad, seen


class TestRealized:
    """The planned modifiers of the chosen facing's move = the unit's after the move."""

    @pytest.mark.parametrize("unit,board,seeds,kw", [
        ("Jenner JR7-D", WOODLAND, range(1, 25), {}),
        ("UrbanMech UM-R60", WOODLAND, range(1, 11), {}),
        ("Hunchback HBK-4G", DESERT, range(1, 11), {"allow_sprint": True}),
        ("Locust LCT-1V", WOODLAND, range(1, 25), {"allow_sprint": True}),
    ])
    def test_planned_equals_realized(self, unit, board, seeds, kw):
        cfg = _cfg(unit, board, dest_move_channels=True, **kw)
        bad, seen = play_realized(cfg, seeds)
        assert not bad, f"{len(bad)} of {seen['n']}: {bad[:5]}"
        assert seen["n"] > 80 and seen["walk"] and seen["run"], seen
        if unit in ("Jenner JR7-D", "UrbanMech UM-R60"):
            assert seen["jump"], seen
        if kw.get("allow_sprint"):
            assert seen["sprint"], seen

    def test_prone_stand_up_with_one_run_mp(self):
        """Java MoveStep.compileIllegal: a prone mek with 1 run MP stands up as a run
        (game_movement._stand_movement_type). The reviewer's case: Jenner Woodland seed 1."""
        bad, seen = play_realized(_cfg("Jenner JR7-D", WOODLAND, dest_move_channels=True),
                                  range(1, 2), max_steps=200)
        assert not bad, bad[:5]
        assert seen["stand_run1"], seen


class TestPlayed:
    @pytest.mark.parametrize("unit,board,seeds", CASES)
    def test_planes_match_recomputation(self, unit, board, seeds):
        cfg = _cfg(unit, board, unit_state_channels=True, dest_move_channels=True)
        n, bad, seen = play_and_check(cfg, seeds)
        assert n > 0 and not bad, f"{len(bad)} differences in {n} decisions: {bad[:4]}"
        assert seen["moves_first"] and seen["moves_second"]
        if unit != "Hunchback HBK-4G":
            assert seen["opp_jumped"] and seen["dest_jump"], seen
        if unit == "UrbanMech UM-R60":
            assert seen["rl_dry"] and seen["opp_dry"] and seen["opp_pilot"], seen

    def test_with_contact_plane_and_jump_action(self):
        cfg = _cfg("Jenner JR7-D", WOODLAND, unit_state_channels=True, dest_move_channels=True,
                   contact_counter_channel=True)
        n, bad, _ = play_and_check(cfg, range(1, 3))
        assert n > 0 and not bad, bad[:4]

    def test_jump_action_mode_reads_ground_moves(self):
        cfg = _cfg("Jenner JR7-D", WOODLAND, dest_move_channels=True, jump_mode="action")
        env = _env(cfg)
        obs, _ = env.reset(seed=4)
        legal = env._last_raw_obs["legal_moves"]
        ground = {(k[0], k[1], k[2]): i for k, i in env._hex_move_lookup.items() if k[3] == 0}
        want = expected_dest_values(legal, ground, _rl_unit_dict(env))
        assert dest_move_values(legal, env._hex_move_lookup, _rl_unit_dict(env)) == pytest.approx(want)

    def test_immobile_enemy(self):
        """An enemy shut down / with its pilot unconscious (injected on a live decision)."""
        cfg = _cfg("Hunchback HBK-4G", DESERT, unit_state_channels=True)
        env = _env(cfg)
        env.reset(seed=3)
        game = env._game
        for attr in ("shutdown", "unconscious"):
            setattr(game.opp_units[0], attr, True)
            od = game._build_observation()
            enc = env.encode_game(game, od)
            base = unit_state_channel_base("heuristic", False, True, True, False, False)
            assert enc.obs[OBS_SIZE + (base + 5) * HW] == 1.0      # enemy 1 immobile
            assert enc.obs[OBS_SIZE + (base + 2) * HW] == 0.0      # RL not
            setattr(game.opp_units[0], attr, False)


class TestSeededErrorControls:
    """The recomputation notices a wrong rule (so a pass means something)."""

    def test_jump_bonus_dropped(self):
        def no_jump(legal, lookup, walk):
            out = expected_dest_values(legal, lookup, walk)
            for (x, y, f), i in lookup.items():
                if legal[i].get("is_jump"):
                    out[(x, y)] = (out[(x, y)][0] - 1 / 6,) + out[(x, y)][1:]
            return out
        cfg = _cfg("Jenner JR7-D", WOODLAND, dest_move_channels=True)
        _, bad, _ = play_and_check(cfg, range(1, 3), dest_fn=no_jump)
        assert bad

    def test_min_mp_facing_instead_of_max_tmm(self):
        def min_mp(legal, lookup, walk):
            per: dict = {}
            for (x, y, f), i in lookup.items():
                m = legal[i]
                per.setdefault((x, y), []).append((m["mp_used"], f, i))
            out = {}
            full = expected_dest_values(legal, lookup, walk)
            for xy, v in per.items():
                _, f, i = min(v)
                single = expected_dest_values(legal, {(xy[0], xy[1], f): i}, walk)
                out[xy] = single.get(xy, full[xy])
            return out
        cfg = _cfg("Locust LCT-1V", WOODLAND, dest_move_channels=True)
        _, bad, _ = play_and_check(cfg, range(1, 3), dest_fn=min_mp)
        assert bad

    def test_move_state_on_moves_first_rounds(self):
        def leak(game):
            v = expected_unit_values(game)
            o = game.opp_units[0]
            if game.rl_moves_first and not o.destroyed:
                v[9] = 1.0
            return v
        cfg = _cfg("Jenner JR7-D", WOODLAND, unit_state_channels=True)
        _, bad, _ = play_and_check(cfg, range(1, 3), unit_fn=leak)
        assert bad

    def test_slots_swapped(self):
        def swapped(game):
            v = expected_unit_values(game)
            return v[3:6] + v[0:3] + v[6:]
        cfg = _cfg("UrbanMech UM-R60", WOODLAND, unit_state_channels=True)
        _, bad, _ = play_and_check(cfg, range(1, 4), unit_fn=swapped)
        assert bad


# ---------------------------------------------------------------- stored Java records

def _java_dry_share(u: dict, template) -> float:
    """Dry damage share read from Java's record: weapon i is dry when every Java ammo bin of its
    type (the template's bin order, as Java lists them) is empty, destroyed or breached."""
    usable = dry = 0.0
    jammo = u.get("ammo", [])
    # Java lists the weapons in its own order: match each template weapon to an unused Java
    # record of the same name and location
    free = list(u["weapons"])
    for i, w in enumerate(template.weapons):
        jw = next(x for x in free if x["name"] == w.name and x["location"] == int(w.location))
        free.remove(jw)
        if jw.get("destroyed") or jw.get("breached"):
            continue
        bins = [k for k, ab in enumerate(template.ammo) if ab.weapon_name == w.name]
        dmg = w.damage * w.cluster_size if w.is_cluster else w.damage
        usable += dmg
        if bins and not any(k < len(jammo) and jammo[k].get("shots_remaining", 0) > 0
                            and not jammo[k].get("destroyed") and not jammo[k].get("breached")
                            for k in bins):
            dry += dmg
    return dry / usable if usable else 0.0


def _java_unit_records():
    """Java unit records of stored states with the fields: the move corpus (units only)."""
    from tests.sim_validation import corpus as C
    if not C.FIXTURE.exists():
        pytest.skip("java_corpus_states fixture missing")
    for st in C.load_fixture()["states"]:
        for u in st["units"]:
            if u.get("chassis") in (None, "Pilot"):
                continue
            yield u


class TestStoredJava:
    def test_unit_facts_from_java_fields(self):
        """Every unit record of the move corpus (Java's ObservationBuilder): the facts read from
        Java's own fields (pilot hits, shutdown / consciousness, the ammo bins by template order)
        equal the facts of the sim unit rebuilt from the record (T-083's rebuild)."""
        from tests.sim_validation.policy_inputs import unit_from_corpus, unit_name
        from tests.sim_validation.reconstruct import reconstruct_unit
        n = 0
        seen = {"pilot": 0, "immobile": 0, "dry": 0}
        for raw in _java_unit_records():
            u = unit_from_corpus(raw)
            if u.get("destroyed"):
                continue
            sim = reconstruct_unit(u, unit_name(u))
            got = unit_state_facts(sim.to_obs_dict())
            hits = (u.get("crit_state") or {}).get("pilot_hits", 0)
            immobile = bool(u.get("shutdown")) or bool(u.get("crew_unconscious"))
            # weapons of a destroyed location (internal -3) are out in the sim's rebuild
            gone = any(a["internal"] == -3 for a in u["armor"])
            if not gone:
                assert got[0] == pytest.approx(_java_dry_share(u, sim.template)), (raw.get("chassis"), u["ammo"])
            assert got[1] == pytest.approx(min(hits, 6) / 6)
            assert got[2] == float(immobile)
            seen["pilot"] += hits > 0
            seen["immobile"] += immobile
            seen["dry"] += got[0] > 0
            n += 1
        assert n > 1000 and all(seen.values()), (n, seen)

    def test_move_facts_from_java_fields(self):
        """Java records that carry ``moved`` (the Trebuchet / Jenner physical-phase games, the
        sprint states): the move facts read from Java's ``moved`` / ``delta_distance`` equal those
        of the sim rebuild (``movement_type``)."""
        import gzip
        from tests.sim_validation.policy_inputs import unit_name
        from tests.sim_validation.reconstruct import reconstruct_unit
        from megamek_gym.sim.unit import UNIT_TEMPLATES
        from tests.sim_validation.policy_inputs import _JAVA_MOVED_TO_PYTHON

        def walk(o, out, depth=0):
            if depth > 8:
                return
            if isinstance(o, dict):
                if isinstance(o.get("units"), list):
                    out += [u for u in o["units"] if isinstance(u, dict) and "moved" in u]
                for v in o.values():
                    walk(v, out, depth + 1)
            elif isinstance(o, list):
                for v in o:
                    walk(v, out, depth + 1)
        recs: list = []
        for f in ("physical_trebuchet_jenner_games.json.gz", "sprint_states.json.gz"):
            walk(json.load(gzip.open(ROOT / "tests" / "data" / f)), recs)
        n, kinds = 0, set()
        for u in recs:
            if u.get("destroyed") or unit_name(u) not in UNIT_TEMPLATES:
                continue
            sim = reconstruct_unit(u, unit_name(u))
            sim.moved_hexes = u.get("delta_distance", 0)
            sim.movement_type = _JAVA_MOVED_TO_PYTHON.get(u["moved"], "none")
            assert unit_move_facts(u, True) == pytest.approx(unit_move_facts(sim.to_obs_dict(), True))
            j = unit_move_facts(u, True)
            mt = u["moved"]
            want_tmm = 0 if mt == "MOVE_NONE" and not u.get("delta_distance") else (
                _tw_tmm(u.get("delta_distance", 0), mt == "MOVE_JUMP")
                + {"MOVE_SKID": 2, "MOVE_SPRINT": -1}.get(mt, 0))
            assert j[1] == pytest.approx(want_tmm / 6)
            kinds.add(mt)
            n += 1
        assert n > 300 and {"MOVE_WALK", "MOVE_RUN", "MOVE_JUMP", "MOVE_SPRINT"} <= kinds, (n, kinds)

    def test_dest_planes_from_java_list(self):
        """The move corpus's Java move states: the destination planes from Java's own legal list
        (hexes moved, jumping, movement type, success probability) and Java's (hex, facing)
        lookup equal the planes from the sim rebuild's list, on every state where the corpus's
        own comparator finds the two lists alike."""
        from tests.sim_validation import corpus as C
        from tests.sim_validation import policy_inputs as P
        try:
            boards = {b: C.board_for(b) for b in (WOODLAND, DESERT)}
        except (OSError, FileNotFoundError):
            pytest.skip("megamek board files missing")
        cfg = _cfg("Trebuchet TBT-5S", WOODLAND, dest_move_channels=True)
        env = _env(cfg)
        checked = differ = 0
        for st in C.load_fixture()["states"]:
            if st["k"] != "move" or st["board"] not in boards:
                continue
            o = {"units": st["units"], "moves": st["moves"], "active": st["active"]}
            if len({u["owner"] for u in o["units"]}) < 2:
                continue
            me = next(u for u in o["units"] if u["id"] == o["active"])
            if me.get("mp_used", 0) > 0:
                continue
            jobs = P.jobs_from_corpus(o)
            game, od = P.rebuilt_observation(jobs, boards[st["board"]], cfg)
            enc = P.encode(env, game, od)
            sim_me = next(u for u in od["units"] if u.get("id") == game.rl_unit.entity_id)
            sim_vals = dest_move_values(od["legal_moves"], enc.lookup, sim_me)
            jmoves = P.as_sim_moves(jobs["legal_moves"])
            jl = P.java_lookup(jobs, cfg.jump_mode)
            jme = next(u for u in jobs["units"] if u["id"] == jobs["active_entity_id"])
            java_vals = dest_move_values(jmoves, jl, jme)

            checked += 1
            if sim_vals != pytest.approx(java_vals):
                cm = C.compare_moves({**o, "active_entity_id": o["active"]}, boards[st["board"]])
                assert cm["sim_only"] or cm["java_only"] or cm["prob_diff"], (st["g"], st["i"])
                differ += 1
        print(f"dest planes: {checked} Java states, {differ} differ where the lists differ")
        assert checked > 100

    def test_planned_type_equals_java_movement_type(self):
        """Stored Java observations whose legal moves carry Java's own movement type
        (``MovePath.getLastStepMovementType``): ``planned_movement_type`` on Java's move and
        unit record equals it on every move, prone units' moves included (the building
        prone scenarios). Java's corpus states carry no per-move type; sprint is checked
        against the sim's execution in TestRealized."""
        import gzip
        from collections import Counter
        java_type = {"MOVE_NONE": "none", "MOVE_WALK": "walk", "MOVE_RUN": "run",
                     "MOVE_JUMP": "jump", "MOVE_SPRINT": "sprint"}

        def observations(o):
            if isinstance(o, dict):
                if isinstance(o.get("legal_moves"), list) and o.get("units") and "active_entity_id" in o:
                    yield o
                for v in o.values():
                    yield from observations(v)
            elif isinstance(o, list):
                for v in o:
                    yield from observations(v)
        types: Counter = Counter()
        prone = 0
        for name in ("building_fire_states", "building_same_attack_states", "round_end_games"):
            data = json.load(gzip.open(ROOT / "tests" / "data" / f"{name}.json.gz"))
            for o in observations(data):
                me = next((u for u in o["units"] if u.get("id") == o["active_entity_id"]), None)
                if me is None or "mp_walk" not in me:
                    continue
                for m in o["legal_moves"]:
                    jt = java_type.get(m.get("movement_type"))
                    if jt is None:
                        continue
                    m = dict(m, is_jump=bool(m.get("jumping")), is_sprint=jt == "sprint")
                    types[(planned_movement_type(m, me), jt)] += 1
                    prone += bool(me.get("prone"))
        wrong = {k: v for k, v in types.items() if k[0] != k[1]}
        assert not wrong, wrong
        assert {t for _, t in types} >= {"none", "walk", "run", "jump"} and prone > 1000, (types, prone)


# ---------------------------------------------------------------- T-083 round trip

@pytest.mark.parametrize("unit,board,seeds", [("UrbanMech UM-R60", WOODLAND, range(1, 4)),
                                              ("Jenner JR7-D", WOODLAND, range(3, 6))])
def test_round_trip_with_blocks(unit, board, seeds):
    """Java's observation format exported, rebuilt and encoded with both blocks on: the same
    network input as the live env, block values included (tests/test_policy_inputs.py)."""
    from tests.test_policy_inputs import round_trip
    cfg = _cfg(unit, board, unit_state_channels=True, dest_move_channels=True)
    n, bad, cov = round_trip(cfg, seeds)
    assert n > 0 and not bad, f"{len(bad)} of {n} decisions differ: {bad[:3]}"
    assert cov["moves_second"]


# ---------------------------------------------------------------- off = unchanged

def _rollout(cfg, seed, n=15):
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
    return out, rs


def test_off_values_change_nothing():
    base = _cfg("Jenner JR7-D", DESERT, contact_counter_channel=True)
    off = dataclasses.replace(base, unit_state_channels=False, dest_move_channels=False)
    for seed in (2, 3):
        a, ra = _rollout(base, seed)
        b, rb = _rollout(off, seed)
        assert ra == rb and len(a) == len(b)
        assert all(np.array_equal(x, y) for x, y in zip(a, b))


def test_blocks_change_neither_play_nor_reward():
    base = _cfg("UrbanMech UM-R60", WOODLAND)
    on = dataclasses.replace(base, unit_state_channels=True, dest_move_channels=True)
    for seed in (1, 5):
        a, ra = _rollout(base, seed)
        b, rb = _rollout(on, seed)
        assert ra == rb and len(a) == len(b)
        n = a[0].shape[0]
        assert all(np.array_equal(x, y[:n]) for x, y in zip(a, b))


# ---------------------------------------------------------------- speed

def test_speed_cost():
    """Encoding both blocks costs at most 15 % of an env step (seeded random games, the recipe's
    reach + known-reply blocks on; interleaved timing, best of three)."""
    base = _cfg("Locust LCT-1V", WOODLAND)
    on = dataclasses.replace(base, unit_state_channels=True, dest_move_channels=True)

    def timed(cfg):
        t = time.perf_counter()
        _rollout(cfg, 7, n=25)
        return time.perf_counter() - t
    timed(base)
    timed(on)
    ratios = []
    for _ in range(3):
        t0 = timed(base)
        t1 = timed(on)
        ratios.append(t1 / t0)
    assert min(ratios) < 1.15, ratios


# ---------------------------------------------------------------- trainer + eval

def test_train_and_eval(tmp_path):
    """A short real train_ppo.py run with both keys on: completes, saves the keys, and eval.py
    loads and plays its checkpoint."""
    cfg = {"backend": "sim", "megamek_dir": str(ROOT.parent / "megamek"),
           "rl_unit": "UrbanMech UM-R60", "opponent_unit": "UrbanMech UM-R60", "board": WOODLAND,
           "randomize_start": True, "enemy_reach_channels": True, "known_reply_channels": True,
           "unit_state_channels": True, "dest_move_channels": True, "reward_mode": "expected",
           "exp_name": "unit-state-test", "cuda": False, "seed": 3, "hidden_size": 64,
           "num_envs": 2, "num_steps": 16, "num_minibatches": 2, "update_epochs": 1,
           "max_game_rounds": 6, "total_timesteps": 2 * 16 * 2, "save_interval": 100}
    (tmp_path / "cfg.yaml").write_text(yaml.safe_dump(cfg))
    env = {**os.environ, "MEGAMEK_TORCH_THREADS": "1", "PYTHONPATH": str(ROOT)}
    proc = subprocess.run([sys.executable, str(ROOT / "train_ppo.py"), "--config", "cfg.yaml"],
                          cwd=tmp_path, env=env, capture_output=True, text=True, timeout=600)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    (run,) = list((tmp_path / "runs").glob("unit-state-test__*"))
    saved = yaml.safe_load((run / "config.yaml").read_text())
    assert saved["unit_state_channels"] is True and saved["dest_move_channels"] is True
    ckpt = run / "checkpoints" / "latest.pt"
    from megamek_gym.agent import load_spatial_agent
    import torch
    agent, _, _ = load_spatial_agent(ckpt, device=torch.device("cpu"))
    assert agent.cnn_channels == board_channels_for_jump_mode("heuristic", False, True, True,
                                                              unit_state=True, dest_move=True)
    proc = subprocess.run([sys.executable, str(ROOT / "eval.py"), "--checkpoint", str(ckpt),
                           "--num-episodes", "2", "--deterministic", "--cuda", "false", "--seed", "1",
                           "--megamek-dir", cfg["megamek_dir"]],
                          cwd=tmp_path, env=env, capture_output=True, text=True, timeout=600)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    (rec_path,) = list((run / "evals").glob("eval_*.json"))
    assert json.loads(rec_path.read_text())["summary"]["episodes"] == 2


# ---------------------------------------------------------------- the prepared queue

#: the recipe's no-contact charge per --no-contact choice, written out (D-030's nc / grace arms)
NO_CONTACT_KEYS = {"none": {}, "nc": {"no_contact_cost": 0.1},
                   "grace": {"no_contact_cost": 0.1, "no_contact_grace": 2, "contact_counter_channel": True}}


def _check_queue(text: str, read, no_contact: str) -> None:
    """One queue file (text) and its configs (``read(path) -> text``) for one --no-contact choice."""
    import re
    import tempfile
    assert re.search(r"--no-contact (\w+)", text).group(1) == no_contact
    recipe = {"ent_coef_end": 0.005, "total_timesteps": 1_000_000, "known_reply_channels": True,
              "known_reply_fill": "zero", **NO_CONTACT_KEYS[no_contact]}
    arm_keys = {"ctl": {}, "us": {"unit_state_channels": True}, "dm": {"dest_move_channels": True},
                "both": {"unit_state_channels": True, "dest_move_channels": True}}
    boards = {"jenner": "woodland", "treb": "desert", "hbk": "woodland", "urbie": "woodland"}
    tag = "" if no_contact == "none" else f"-{no_contact}"
    q = yaml.safe_load(text)
    seen = []
    for r in q["runs"]:
        path = Path(r["config"])
        assert path.parent.name == "unit_state_1217"
        s9402 = path.stem.endswith("_s9402")
        cell, arm = path.stem.replace("_s9402", "").split("_")
        board = boards[cell]
        base = yaml.safe_load((ROOT / "configs" / "open_board_retrain_1202" /
                               f"{cell}_{board}{'_s9402' if s9402 else ''}.yaml").read_text())
        body = read(r["config"])
        y = yaml.safe_load(body)
        delta = {k: v for k, v in y.items() if base.get(k, "<absent>") != v}
        assert delta.pop("exp_name") == f"cnn-mir-{cell}-{board}-{arm}-kzero{tag}-us1217"
        assert delta == {**recipe, **arm_keys[arm]}, (path, delta)
        assert not set(base) - set(y)
        with tempfile.NamedTemporaryFile("w", suffix=".yaml") as fh:
            fh.write(body)
            fh.flush()
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                cfg = MegaMekConfig.load(fh.name)
        assert cfg.max_game_rounds == 40 and cfg.enemy_reach_channels and cfg.cover_requires_los
        assert cfg.gamma == 0.9 and cfg.ent_coef == 0.05
        assert cfg.no_contact_cost == (0 if no_contact == "none" else 0.1)
        assert cfg.seed == (9402 if s9402 else 9401)
        assert r["name"] == f"us1217{tag}-{cell}-{arm}-s{(9402 if s9402 else 9401) - 9400}"
        assert r["evals"]["seeds"] == [1, 2] and "after" not in r
        seen.append((cell, arm, s9402))
    assert len(seen) == len(set(seen)) == 32
    assert [c for c, _, _ in seen] == [c for c in ("jenner", "treb", "hbk", "urbie") for _ in range(8)]


def test_queue_configs():
    """configs/queue_unit_state_1217.yaml: the files on disk are what
    tools/analysis/unit_state_configs.py writes for the --no-contact named in the queue header;
    for each of none / nc / grace the generated configs load without a warning and differ from
    their cell's sb1202 config only by exp_name, the 1M length, the entropy anneal, the
    known-reply block, the charge's keys and the arm's keys (written out here); 4 cells x 4 arms
    x 2 seeds once, longest cells first, evals chained on seeds 1, 2. The Trebuchet control's
    config is D-030's screen control (its runs are not reusable: the sim changed since)."""
    sys.path.insert(0, str(ROOT / "tools" / "analysis"))
    import unit_state_configs as usc
    proc = subprocess.run([sys.executable, str(ROOT / "tools" / "analysis" / "unit_state_configs.py"),
                           "--check"], capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    on_disk = (ROOT / usc.QUEUE).read_text()
    import re
    _check_queue(on_disk, lambda p: (ROOT / p).read_text(), re.search(r"--no-contact (\w+)", on_disk).group(1))
    for nc in ("none", "nc", "grace"):
        gen = usc.files(nc)
        _check_queue(gen[usc.QUEUE], gen.__getitem__, nc)
    gen = usc.files("none")
    ctl = yaml.safe_load(gen["configs/unit_state_1217/treb_ctl.yaml"])
    d030 = yaml.safe_load((ROOT / "configs" / "hiding_screen_1217" / "treb_ctl.yaml").read_text())
    ctl.pop("exp_name"), d030.pop("exp_name")
    assert ctl == d030
