"""``known_reply_channels`` (sim, 1v1): the predicted-reply block's planes without a predictor
(docs/experiments/2026-12-08-known-reply.md; ``sim/pred_reply.py`` ``compute_known_replies``).

Covers: config (default off, ``LEGACY_DEFAULTS``, validation, YAML round trip); layout (the
predicted-reply layout's position and width, 4 or 5 with ``known_reply_flag``; agent sizing); the
block on played states -- random-action games in lockstep with a reach-only env, every fill / flag,
``obs_los_rule`` off and on -- against an independent recomputation from the game's facts: the
decision class (known iff the enemy has no move left before the firing phase: the RL unit moves
second, or the enemy is immobile / has no legal move), on known decisions the planes at the
enemy's actual hex (distance; LOS from the standing table, or ``firing.unit_los`` at the units'
heights under the rule; ``reply.expected_damage`` on ghosts built here, zero without LOS), on
pending ones nothing or the planes with the enemy staying at its current hex, the flag plane;
the observation prefix and the game itself unchanged (same rewards, ends, every reach value);
the same block as the predicted-reply one where it is the same object (known decisions: the
pred block; pending: the ``predicted_reply_ablate`` ``zero`` / ``stay`` blocks); a prone enemy
under the rule (the branch reached); on known decisions of played games (three boards, two
pairings; the enemy made immobile on half the moves-first decisions) the planes at the enemy's
``post_movement`` snapshot of the round in the game's round log after ``step``, with a
neighbouring-hex / turned-facing seeded-error control; ``encode_game`` and ``Game.clone``; off = the reach env bit
for bit; seeded-error controls; checkpoint load; a short ``train_ppo.py`` run and ``eval.py`` on
its checkpoint.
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

from megamek_gym.agent import load_spatial_agent, spatial_agent_kwargs
from megamek_gym.config import LEGACY_DEFAULTS, MegaMekConfig
from megamek_gym.observation import (BOARD_CHANNELS, OBS_SIZE, PRED_REPLY_CHANNELS, REACH_CHANNELS,
                                     board_channels_for_jump_mode, pred_reply_channel_base)
from megamek_gym.sim.env import MegaMekSimEnv
from megamek_gym.sim.firing import unit_los
from megamek_gym.sim.pred_reply import compute_known_replies
from megamek_gym.sim.reply import _ghost, expected_damage, representative_moves
from tests.test_pred_reply import _cfg as _pred_cfg, _save_agent

ROOT = Path(__file__).resolve().parents[1]
DESERT = "Map Set 3/16x17 Desert Mountain 2"
WOODLAND = "Map Set 6/16x17 BattleForce 2"   # test_pred_reply's board (water, a bridge)
BASE = pred_reply_channel_base("heuristic", False, True)
ARMS = [("zero", False), ("zero", True), ("stay", False), ("stay", True)]


def _cfg(fill="zero", flag=False, on=True, board=WOODLAND, **kw):
    kw.setdefault("rl_unit", "Preta C-PRT-O Invictus")
    kw.setdefault("opponent_unit", ["Hunchback HBK-4G"])
    kw.setdefault("hidden_size", 64)
    cfg = MegaMekConfig(backend="sim", board=board, randomize_start=True, max_game_rounds=30,
                        enemy_reach_channels=True, known_reply_channels=on,
                        **({"known_reply_fill": fill, "known_reply_flag": flag} if on else {}), **kw)
    cfg.megamek_dir = "../megamek"
    return cfg


def _width(flag: bool) -> int:
    return PRED_REPLY_CHANNELS + (1 if flag else 0)


# ---------------------------------------------------------------- config / layout

class TestConfig:
    def test_default_off_and_legacy(self):
        cfg = MegaMekConfig()
        assert (cfg.known_reply_channels, cfg.known_reply_fill, cfg.known_reply_flag) == (False, "zero", False)
        assert LEGACY_DEFAULTS["known_reply_channels"] is False
        saved = dataclasses.asdict(MegaMekConfig())
        for k in ("known_reply_channels", "known_reply_fill", "known_reply_flag"):
            del saved[k]
        back = MegaMekConfig.from_saved(saved)
        assert (back.known_reply_channels, back.known_reply_fill, back.known_reply_flag) == (False, "zero", False)

    def test_roundtrip(self, tmp_path):
        _cfg("stay", True).save(tmp_path / "c.yaml")
        back = MegaMekConfig.load(tmp_path / "c.yaml")
        assert (back.known_reply_channels, back.known_reply_fill, back.known_reply_flag) == (True, "stay", True)

    @pytest.mark.parametrize("kw, match", [
        (dict(known_reply_fill="null"), "known_reply_fill must be"),
        (dict(enemy_reach_channels=False), "requires enemy_reach_channels"),
        (dict(predicted_reply_channels="x.pt"), "cannot be combined with predicted_reply_channels"),
        (dict(princess_reply_channels=True), "cannot be combined with princess_reply_channels"),
    ])
    def test_validation(self, kw, match):
        base = dict(backend="sim", board=WOODLAND, enemy_reach_channels=True, known_reply_channels=True)
        base.update(kw)
        with pytest.raises(ValueError, match=match):
            MegaMekConfig(**base)

    def test_sim_and_1v1_only(self):
        with pytest.raises(ValueError, match="known_reply_channels requires backend='sim'"):
            MegaMekConfig(backend="java", known_reply_channels=True)
        with pytest.raises(ValueError, match="one opponent"):
            MegaMekConfig(backend="sim", num_opponents=2, opponent_unit=["Locust LCT-1V", "Locust LCT-1V"],
                          known_reply_channels=True)

    @pytest.mark.parametrize("kw", [dict(known_reply_fill="stay"), dict(known_reply_flag=True)])
    def test_fill_and_flag_need_the_block(self, kw):
        with pytest.raises(ValueError, match="require known_reply_channels"):
            MegaMekConfig(backend="sim", enemy_reach_channels=True, **kw)


class TestLayout:
    @pytest.mark.parametrize("flag", [False, True])
    def test_sizes_and_agent(self, flag):
        n = BOARD_CHANNELS + REACH_CHANNELS + _width(flag)
        assert spatial_agent_kwargs(dataclasses.asdict(_cfg("zero", flag)))["cnn_channels"] == n
        # the predicted-reply layout's widths (argmax / conf)
        assert n == board_channels_for_jump_mode("heuristic", False, True, True, flag)
        env = MegaMekSimEnv(config=_cfg("zero", flag))
        assert env.observation_space.shape == (OBS_SIZE + n * 17 * 16,)
        env.close()

    def test_off_never_runs_it(self, monkeypatch):
        """Off: the block's code is not called and the observation is the reach layout."""
        import megamek_gym.sim.pred_reply as pr

        def boom(*a, **k):
            raise AssertionError("compute_known_replies called with the switch off")
        monkeypatch.setattr(pr, "compute_known_replies", boom)
        env = MegaMekSimEnv(config=_cfg(on=False))
        assert env.observation_space.shape == (OBS_SIZE + (BOARD_CHANNELS + REACH_CHANNELS) * 17 * 16,)
        rng = np.random.default_rng(4)
        env.reset(seed=2)
        for _ in range(6):
            _, _, te, tr, _ = env.step(_random_action(env, rng))
            if te or tr:
                break
        env.close()


# ---------------------------------------------------------------- independent recomputation

def _class(game) -> str:
    """The decision's class from the game's own facts: known iff the enemy has no move left
    before the firing phase."""
    from megamek_gym.sim.movement import enumerate_moves
    opp = game.opp_unit
    if not game.rl_moves_first or opp.immobile:
        return "known"
    return "pending" if enumerate_moves(opp, game.board, None, allow_sprint=game.allow_sprint) else "known"


def _posture(game, rl, mv) -> bool:
    """The RL unit's posture after its representative move, restated for the states these
    tests play (the stay, a destroyed gyro, a get-up no roll of 2d6 makes: its target
    above 12; no sprint here; tests/test_obs_los_rule.py owns the rule)."""
    jump = mv.get("is_jump") or mv.get("jumping")
    assert not mv.get("is_sprint")
    return bool(rl.prone and not jump and (mv.get("mp_used", 0) == 0 or rl.gyro_hits >= 2
                                           or game.stand_up_target(rl) > 12))


def expected_block(game, fill: str, flag: bool, cls: str | None = None) -> np.ndarray:
    """(width, H, W) block recomputed here: on known decisions the enemy where it is (its actual
    firing hex: moved, or not moving), on pending ones nothing or the enemy staying at its hex."""
    board, los = game.board, game.los_table
    H, W = board.height, board.width
    rl, opp = game.rl_unit, game.opp_unit
    out = np.zeros((_width(flag), H, W), dtype=np.float32)
    cls = cls or _class(game)
    if cls == "pending" and fill == "zero":
        return out
    rule = bool(game.obs_los_rule)
    # the enemy: as it stands when it has moved; a still ghost at its hex otherwise
    e = opp if not game.rl_moves_first else _ghost(opp, opp.x, opp.y, opp.facing, None)
    for (hx, hy), mv in representative_moves(game._cached_rl_moves, board, opp.x, opp.y).items():
        s = _ghost(rl, hx, hy, mv["facing"], mv)
        if rule:
            s.prone = _posture(game, rl, mv)
            has = bool(unit_los(s, e, board, los)[0])
        else:
            has = los.has_los(hx, hy, e.x, e.y)
        vals = [board.hex_distance(hx, hy, e.x, e.y) / 20.0, 1.0 if has else 0.0,
                (expected_damage(e, s, board, los) if has else 0.0) / 20.0,
                (expected_damage(s, e, board, los) if has else 0.0) / 20.0]
        if flag:
            vals.append(1.0 if cls == "known" else 0.0)
        out[:, hy, hx] = vals
    return out


def _block(env, obs, flag):
    H, W = env.board_height, env.board_width
    n = BOARD_CHANNELS + REACH_CHANNELS + _width(flag)
    return obs[OBS_SIZE:].reshape(n, H, W)[BASE:]


def check(env, obs, fill, flag, reach_obs=None) -> str:
    """Assert the env's block is the recomputed one (and, given the reach env's observation of
    the same state, that everything before it is that observation); returns the class."""
    game = env._game
    cls = _class(game)
    np.testing.assert_array_equal(_block(env, obs, flag), expected_block(game, fill, flag, cls))
    if reach_obs is not None:
        assert obs.shape[0] == reach_obs.shape[0] + _width(flag) * env.board_height * env.board_width
        np.testing.assert_array_equal(obs[:reach_obs.shape[0]], reach_obs)
    return cls


def _random_action(env, rng):
    m = env.action_masks()
    h = rng.choice(np.flatnonzero(m["dest_mask"]))
    return np.array([h, rng.choice(np.flatnonzero(m["facing_mask"][h]))])


class TestPlayed:
    @pytest.mark.parametrize("fill, flag", ARMS)
    @pytest.mark.parametrize("rule", [False, True])
    def test_random_lockstep(self, fill, flag, rule):
        reach = MegaMekSimEnv(config=_cfg(on=False, obs_los_rule=rule))
        env = MegaMekSimEnv(config=_cfg(fill, flag, obs_los_rule=rule))
        assert env._game.obs_los_rule == rule
        rng = np.random.default_rng(11)
        seen = {"known": 0, "pending": 0}
        nonzero = 0
        for s in range(40, 45):
            o1, _ = reach.reset(seed=s)
            o2, _ = env.reset(seed=s)
            done = False
            while not done:
                seen[check(env, o2, fill, flag, reach_obs=o1)] += 1
                nonzero += int(_block(env, o2, flag).any())
                a = _random_action(reach, rng)
                o1, r1, t1, u1, _ = reach.step(a)
                o2, r2, t2, u2, _ = env.step(a)
                assert (r1, t1, u1) == (r2, t2, u2)
                done = t1 or u1
        assert seen["known"] >= 10 and seen["pending"] >= 10
        assert nonzero >= seen["known"] - 2     # known decisions write the planes
        reach.close(); env.close()

    def test_desert_greedy_policy_states(self, tmp_path):
        """States a (random-weight) known-reply policy plays itself into, on Desert Mountain 2 (the
        arms' board), Preta mirror, flag on: every block recomputed."""
        from megamek_gym.agent import select_action_greedy
        cfg = _cfg("stay", True, board=DESERT, opponent_unit=["Preta C-PRT-O Invictus"])
        _save_agent(tmp_path / "pol.pt", cfg, seed=5)
        agent, _, _ = load_spatial_agent(str(tmp_path / "pol.pt"), board_h=17, board_w=16,
                                         device=torch.device("cpu"))
        env = MegaMekSimEnv(config=cfg)
        n = 0
        for s in (1, 2, 3):
            obs, _ = env.reset(seed=s)
            done = False
            while not done:
                check(env, obs, "stay", True)
                n += 1
                obs, _, te, tr, _ = env.step(select_action_greedy(agent, obs, env.action_masks(),
                                                                  torch.device("cpu")))
                done = te or tr
        assert n >= 10
        env.close()

    def test_immobile_enemy_is_known(self):
        """RL unit moving first against an enemy that cannot move (shut down): a known decision
        (the planes at its hex, flag 1), not a fill."""
        env = MegaMekSimEnv(config=_cfg("zero", True))
        for s in range(1, 40):
            env.reset(seed=s)
            game = env._game
            if not game.rl_moves_first:
                continue
            assert _class(game) == "pending"
            game.opp_unit.shutdown = True
            assert game.opp_unit.immobile
            raw = game._build_observation()
            env._last_raw_obs = raw
            obs = env._flatten(raw)
            assert check(env, obs, "zero", True) == "known"
            blk = _block(env, obs, True)
            assert blk[4].any() and blk[0].any()
            env.close()
            return
        raise AssertionError("no moves-first state found")


class TestSameAsPredBlock:
    """Where the block is the same object as the predicted-reply block it is the same numbers:
    known decisions = the pred block (no predictor consulted there); pending decisions = the
    ``predicted_reply_ablate`` ``zero`` / ``stay`` block (an ablation of the pred block)."""

    @pytest.fixture(scope="class")
    def predictor(self, tmp_path_factory):
        path = tmp_path_factory.mktemp("kr") / "pred.pt"
        _save_agent(path, _pred_cfg(aux_enemy_coef=0.1))
        return str(path)

    @pytest.mark.parametrize("fill, rule", [("zero", False), ("stay", False), ("stay", True)])
    def test_lockstep(self, predictor, fill, rule):
        pred = MegaMekSimEnv(config=_pred_cfg(pred=predictor, predicted_reply_ablate="predicted",
                                              predicted_reply_ablate_kind=fill, obs_los_rule=rule))
        env = MegaMekSimEnv(config=_cfg(fill, False, obs_los_rule=rule))
        rng = np.random.default_rng(3)
        n = 0
        for s in (50, 51, 52):
            o1, _ = pred.reset(seed=s)
            o2, _ = env.reset(seed=s)
            done = False
            while not done:
                np.testing.assert_array_equal(o1, o2)
                n += 1
                a = _random_action(pred, rng)
                o1, r1, t1, u1, _ = pred.step(a)
                o2, r2, t2, u2, _ = env.step(a)
                assert (r1, t1, u1) == (r2, t2, u2)
                done = t1 or u1
        assert n >= 20
        pred.close(); env.close()


class TestRule:
    def test_prone_enemy_reads_the_rule(self):
        """``obs_los_rule``: the enemy made prone on known (moved second) and pending (stay)
        decisions: the LOS plane is ``unit_los`` to it as it lies and differs from the standing
        table somewhere (the rule's branch is reached)."""
        env = MegaMekSimEnv(config=_cfg("stay", True, obs_los_rule=True))
        rng = np.random.default_rng(8)
        found = {"known": 0, "pending": 0}
        for s in range(1, 60):
            env.reset(seed=s)
            for _ in range(4):
                game = env._game
                if not game.opp_unit.prone:
                    game.opp_unit.prone = True
                    raw = game._build_observation()
                    env._last_raw_obs = raw
                    obs = env._flatten(raw)
                    cls = check(env, obs, "stay", True)
                    blk = _block(env, obs, True)
                    e = game.opp_unit
                    for (hx, hy) in {(m["dest_x"], m["dest_y"]) for m in game._cached_rl_moves}:
                        if blk[1, hy, hx] != float(game.los_table.has_los(hx, hy, e.x, e.y)):
                            found[cls] += 1
                    game.opp_unit.prone = False
                    raw = game._build_observation()
                    env._last_raw_obs = raw
                    env._flatten(raw)
                if all(found.values()):
                    env.close()
                    return
                _, _, te, tr, _ = env.step(_random_action(env, rng))
                if te or tr:
                    break
        env.close()
        raise AssertionError(f"rule branch not reached on both classes: {found}")


class TestEncodeAndClone:
    @pytest.mark.parametrize("fill, flag", [("zero", False), ("stay", True)])
    def test_encode_game_and_clone(self, fill, flag):
        env = MegaMekSimEnv(config=_cfg(fill, flag, obs_los_rule=True))
        rng = np.random.default_rng(6)
        obs, _ = env.reset(seed=9)
        for _ in range(8):
            raw = env._last_raw_obs
            np.testing.assert_array_equal(env.encode_game(env._game, raw).obs, obs)
            clone = env._game.clone(seed=123)
            assert clone.obs_los_rule
            np.testing.assert_array_equal(env.encode_game(clone, raw).obs, obs)
            obs, _, te, tr, _ = env.step(_random_action(env, rng))
            if te or tr:
                break
        env.close()


class TestFunction:
    def test_bad_fill(self):
        with pytest.raises(ValueError, match="known_reply_fill"):
            compute_known_replies(None, [], fill="null")

    def test_no_moves_or_enemy(self):
        env = MegaMekSimEnv(config=_cfg("stay", True))
        env.reset(seed=1)
        game = env._game
        assert compute_known_replies(game, [], "stay", True) == {}
        game.opp_unit.destroyed = True
        assert compute_known_replies(game, game._cached_rl_moves, "stay", True) == {}
        env.close()


# ---------------------------------------------------------------- against the round log

DOWNTOWN = "Map Set 6/16x17 City (Downtown)"
RECORD_CELLS = [(board, rl, opp) for board in (DESERT, WOODLAND, DOWNTOWN)
                for rl, opp in (("Preta C-PRT-O Invictus", "Hunchback HBK-4G"),
                                ("Jenner JR7-D", "UrbanMech UM-R60"))]


def _force_immobile(env, n: int) -> bool:
    """Every second moves-first decision: the enemy made immobile (shut down / unconscious pilot
    alternately) before the observation, so the immobile branch of the known class is played
    through the round (its move skipped, the round log written) and not only constructed."""
    game = env._game
    opp = game.opp_unit
    if not game.rl_moves_first or opp.immobile or opp.destroyed or n % 2:
        return False
    if (n // 2) % 2:
        opp.shutdown = True
    else:
        opp.unconscious = True
    raw = game._build_observation()
    env._last_raw_obs = raw
    return True


@pytest.fixture(scope="module")
def known_records():
    """Known decisions of played games (three boards x two pairings x seeds, random actions,
    ``stay`` fill, flag on), each with the state at the decision, the env's block, and the
    enemy's ``post_movement`` snapshot of that round from the game's round log after ``step``."""
    recs, skipped = [], 0
    for board, rl, opp in RECORD_CELLS:
        env = MegaMekSimEnv(config=_cfg("stay", True, board=board, rl_unit=rl, opponent_unit=[opp],
                                        max_bv_ratio=0))
        rng = np.random.default_rng(1)
        moves_first = 0
        for s in (1, 2, 3):
            obs, _ = env.reset(seed=s)
            done = False
            while not done:
                game = env._game
                forced = False
                if game.rl_moves_first:
                    forced = _force_immobile(env, moves_first)
                    moves_first += 1
                    if forced:
                        obs = env._flatten(env._last_raw_obs)
                kind = (None if game.rl_moves_first and not game.opp_unit.immobile
                        else "immobile" if game.rl_moves_first else "moved")
                state = game.clone(seed=1) if kind else None
                block = _block(env, obs, True).copy()
                rnd = game.round
                obs, _, te, tr, _ = env.step(_random_action(env, rng))
                done = te or tr
                if kind is None:
                    continue
                ent = next((e for e in reversed(env._game.round_log) if e["round"] == rnd), None)
                post = ((ent or {}).get("phase_snapshots") or {}).get("post_movement")
                if not post or len(post) < 2:
                    skipped += 1     # the game ended before the movement phase finished
                    continue
                recs.append((f"{board} | {rl} vs {opp} seed {s} round {rnd}",
                             state, block, kind, forced, post[1]))
        env.close()
    return recs, skipped


def _at_snapshot(state, snap, hex_: tuple[int, int] | None = None, dfacing: int = 0):
    """The decision's state with the enemy put where the round log says it stood after movement
    (``hex_`` / ``dfacing``: a seeded error, another hex / the facing turned)."""
    g = state.clone(seed=1)
    o = g.opp_unit
    x, y = hex_ or (snap["x"], snap["y"])
    o.deploy(x, y, (snap["facing"] + dfacing) % 6)
    if not g.rl_moves_first:    # moved: the block reads its movement as it stands
        o.movement_type, o.mp_used, o.moved_hexes = (snap["movement_type"], snap["mp_used"],
                                                     snap["delta_distance"])
    return g


class TestAgainstRoundLog:
    """On known decisions the block's planes are the planes at the enemy's ``post_movement``
    snapshot of that round -- what the game records after ``step`` -- rather than at the facts
    the block's code reads (``rl_moves_first``, immobility, ``enumerate_moves``)."""

    def test_planes_at_the_recorded_firing_hex(self, known_records):
        recs, skipped = known_records
        kinds = {"moved": 0, "immobile": 0}
        forced_immobile = 0
        boards = set()
        for name, state, block, kind, forced, snap in recs:
            o = state.opp_unit
            assert (snap["x"], snap["y"], snap["facing"]) == (o.x, o.y, o.facing), name
            if kind == "moved":
                assert (snap["movement_type"], snap["mp_used"]) == (o.movement_type, o.mp_used), name
            else:   # an immobile enemy does not move
                assert snap["mp_used"] == 0, name
            np.testing.assert_array_equal(
                block, expected_block(_at_snapshot(state, snap), "stay", True, "known"), err_msg=name)
            assert block[4].any(), name     # flag plane: known
            kinds[kind] += 1
            forced_immobile += forced
            boards.add(name.split(" | ")[0])
        print(f"known decisions: {kinds}, forced immobile {forced_immobile}, skipped {skipped}")
        assert kinds["moved"] >= 100 and kinds["immobile"] >= 30, kinds
        assert forced_immobile >= 30 and len(boards) == 3, (forced_immobile, boards)
        assert skipped <= len(recs) // 10

    def test_control_another_hex_or_facing_is_caught(self, known_records):
        """Seeded errors: the planes recomputed at each neighbour of the snapshot's hex. A single
        neighbour can be blind (every destination at the same distance from both hexes, e.g. a
        unit with one destination, or destinations in the cone beyond the shift), so: on every
        record some neighbour is caught, and most (record, neighbour) pairs are; the facing
        turned round is caught on some records with a nonzero damage plane (it moves the planes
        only where the enemy's firing arcs decide a weapon)."""
        recs, _ = known_records
        pairs = pairs_caught = with_damage = facing_caught = 0
        for name, state, block, kind, forced, snap in recs:
            caught = [not np.array_equal(block, expected_block(_at_snapshot(state, snap, hex_=nb),
                                                               "stay", True, "known"))
                      for nb in state.board.neighbors(snap["x"], snap["y"])]
            assert any(caught), name
            pairs += len(caught)
            pairs_caught += sum(caught)
            if block[2:4].any():
                with_damage += 1
                facing_caught += not np.array_equal(
                    block, expected_block(_at_snapshot(state, snap, dfacing=3), "stay", True, "known"))
        print(f"{len(recs)} records; neighbours caught {pairs_caught}/{pairs}; "
              f"facing caught {facing_caught}/{with_damage}")
        assert pairs_caught >= 0.8 * pairs, (pairs_caught, pairs)
        # the facing moves the damage planes through the enemy's firing arcs only: 36 of 140 here
        assert with_damage >= 50 and facing_caught >= 20, (facing_caught, with_damage)


# ---------------------------------------------------------------- seeded-error controls

class TestControls:
    def _states(self, fill, flag, n=25):
        env = MegaMekSimEnv(config=_cfg(fill, flag))
        rng = np.random.default_rng(13)
        out = []
        obs, _ = env.reset(seed=21)
        while len(out) < n:
            out.append((env._game.clone(seed=1), obs.copy(), _class(env._game)))
            obs, _, te, tr, _ = env.step(_random_action(env, rng))
            if te or tr:
                obs, _ = env.reset(seed=22 + len(out))
        return env, out

    def test_checker_notices_wrong_fill_flag_and_class(self):
        env, states = self._states("stay", True)
        classes = {c for _, _, c in states}
        assert classes == {"known", "pending"}
        caught = {"fill": 0, "flag": 0, "class": 0, "enemy": 0}
        for game, obs, cls in states:
            got = _block(env, obs, True)
            if cls == "pending":
                caught["fill"] += not np.array_equal(got, expected_block(game, "zero", True, cls))
            caught["flag"] += not np.array_equal(got[4], expected_block(game, "stay", True,
                                                                        "pending" if cls == "known" else "known")[4])
            other = "pending" if cls == "known" else "known"
            caught["class"] += not np.array_equal(got, expected_block(game, "stay", True, other))
            # the enemy one hex off (a block at the wrong enemy hex)
            g2 = game.clone(seed=1)
            g2.opp_unit.x = (g2.opp_unit.x + 1) % g2.board.width
            caught["enemy"] += not np.array_equal(got, expected_block(g2, "stay", True, cls))
        assert all(v > 0 for v in caught.values()), caught
        env.close()

    def test_lockstep_checker_notices_a_shifted_prefix(self):
        reach = MegaMekSimEnv(config=_cfg(on=False))
        env = MegaMekSimEnv(config=_cfg("zero", False))
        o1, _ = reach.reset(seed=40)
        o2, _ = env.reset(seed=40)
        check(env, o2, "zero", False, reach_obs=o1)
        bad = o1.copy()
        bad[OBS_SIZE + 3] += 1.0
        with pytest.raises(AssertionError):
            check(env, o2, "zero", False, reach_obs=bad)
        reach.close(); env.close()


# ---------------------------------------------------------------- checkpoint / trainer / eval

def test_checkpoint_round_trip(tmp_path):
    cfg = _cfg("stay", True)
    _save_agent(tmp_path / "a.pt", cfg, seed=1)
    agent, ckpt, _ = load_spatial_agent(str(tmp_path / "a.pt"), board_h=17, board_w=16, device=torch.device("cpu"))
    assert agent.cnn_channels == BOARD_CHANNELS + REACH_CHANNELS + 5
    back = MegaMekConfig.from_saved(ckpt["config"])
    assert (back.known_reply_channels, back.known_reply_fill, back.known_reply_flag) == (True, "stay", True)
    env = MegaMekSimEnv(config=back)
    obs, _ = env.reset(seed=1)
    from megamek_gym.agent import select_action_greedy
    a = select_action_greedy(agent, obs, env.action_masks(), torch.device("cpu"))
    assert env.action_masks()["dest_mask"][a[0]]
    env.close()


def test_train_and_eval(tmp_path):
    """A short real train_ppo.py run with the block, then eval.py on its checkpoint."""
    cfg = {"backend": "sim", "megamek_dir": str(ROOT.parent / "megamek"),
           "rl_unit": "Preta C-PRT-O Invictus", "opponent_unit": "Preta C-PRT-O Invictus",
           "board": DESERT, "randomize_start": True, "enemy_reach_channels": True,
           "known_reply_channels": True, "known_reply_fill": "stay", "known_reply_flag": True,
           "exp_name": "known-reply-test", "cuda": False, "seed": 3, "hidden_size": 64,
           "num_envs": 2, "num_steps": 24, "num_minibatches": 2, "update_epochs": 1,
           "max_game_rounds": 6, "total_timesteps": 2 * 24 * 2, "save_interval": 100}
    (tmp_path / "cfg.yaml").write_text(yaml.safe_dump(cfg))
    env = {**os.environ, "MEGAMEK_TORCH_THREADS": "1", "PYTHONPATH": str(ROOT)}
    proc = subprocess.run([sys.executable, str(ROOT / "train_ppo.py"), "--config", "cfg.yaml"],
                          cwd=tmp_path, env=env, capture_output=True, text=True, timeout=600)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    (run,) = list((tmp_path / "runs").glob("known-reply-test__*"))
    rec = json.loads((run / "run.json").read_text())
    assert rec["status"] == "completed"
    saved = yaml.safe_load((run / "config.yaml").read_text())
    assert (saved["known_reply_channels"], saved["known_reply_fill"], saved["known_reply_flag"]) == \
        (True, "stay", True)
    ckpt = run / "checkpoints" / "latest.pt"
    proc = subprocess.run([sys.executable, str(ROOT / "eval.py"), "--checkpoint", str(ckpt),
                           "--num-episodes", "2", "--deterministic", "--cuda", "false", "--seed", "1",
                           "--megamek-dir", cfg["megamek_dir"]],
                          cwd=tmp_path, env=env, capture_output=True, text=True, timeout=600)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    (rec_path,) = list((run / "evals").glob("eval_*.json"))
    e = json.loads(rec_path.read_text())
    assert e["summary"]["episodes"] == 2 and "pred_reply_ablation" not in e


# ---------------------------------------------------------------- the prepared queue

def test_queue_configs():
    """configs/queue_known_reply_1208.yaml: every entry's config loads, differs from the sb1202
    reach config of its cell and seed only by exp_name and the arm's keys, and the pred arm names
    the round-two predictor by path and sha256; every training entry chains evals on seeds 1, 2."""
    q = yaml.safe_load((ROOT / "configs" / "queue_known_reply_1208.yaml").read_text())
    runs = q["runs"]
    arm_keys = {"reach": {}, "kzero": {"known_reply_channels": True, "known_reply_fill": "zero"},
                "kstayflag": {"known_reply_channels": True, "known_reply_fill": "stay", "known_reply_flag": True},
                "pred": None}
    seen = set()
    for r in runs:
        path = ROOT / r["config"]
        cell, _, arm, s = path.stem.split("_")
        y = yaml.safe_load(path.read_text())
        base = yaml.safe_load((ROOT / "configs" / "open_board_retrain_1202" /
                               f"{cell}_desert{'' if s == 's1' else '_s9402'}.yaml").read_text())
        delta = {k: v for k, v in y.items() if base.get(k, "<absent>") != v}
        assert delta.pop("exp_name") == f"cnn-mir-{cell}-desert-{arm}-kr1208"
        if arm == "pred":
            assert set(delta) == {"predicted_reply_channels", "predicted_reply_channels_sha256"}
            assert f"og6-{cell}-desert-auxc05" in delta["predicted_reply_channels"]
        else:
            assert delta == arm_keys[arm], (path, delta)
        assert not set(base) - set(y)
        cfg = MegaMekConfig.load(path)
        assert cfg.total_timesteps == 3_000_000 and cfg.max_game_rounds == 40
        assert r["evals"]["seeds"] == [1, 2]
        seen.add((cell, arm, s))
    assert seen == {(c, a, s) for c in ("preta", "hbk") for a in arm_keys for s in ("s1", "s2")}


#: Breadth file: cell -> (exp_name prefix, base config per seed) (docs/experiments/2026-12-09-known-reply-breadth.md).
_BREADTH_CELLS = {
    "jenner_desert": ("cnn-mir-jenner-desert", ("open_board_retrain_1202/jenner_desert.yaml",
                                                "open_board_retrain_1202/jenner_desert_s9402.yaml")),
    "hbk_grass": ("cnn-mir-hbk-grass", ("open_board_retrain_1202/hbk_grass.yaml",
                                        "open_board_retrain_1202/hbk_grass_s9402.yaml")),
    "preta_hb": ("cnn-preta-hb", ("pred_reply_pr1201/reach_s1.yaml", "pred_reply_pr1201/reach_s2.yaml")),
    "hbk_woodland": ("cnn-mir-hbk-woodland", ("open_board_retrain_1202/hbk_woodland.yaml",
                                              "open_board_retrain_1202/hbk_woodland_s9402.yaml")),
    "urbie_desert": ("cnn-mir-urbie-desert", ("open_board_retrain_1202/urbie_desert.yaml",
                                              "open_board_retrain_1202/urbie_desert_s9402.yaml")),
}


def test_breadth_queue_configs(recwarn):
    """configs/queue_known_reply_breadth_1209.yaml: every entry's config loads and validates without a warning,
    differs from its cell's reach config (sb1202, or pr1201 for Preta vs Hunchback) only by exp_name and, for
    kzero, the two known-reply keys; as MegaMekConfig, reach-kb equals the base in every field but exp_name; every
    cell x arm x seed once, longest arms first (kzero of the three long cells lead), evals chained on seeds 1, 2."""
    import warnings
    q = yaml.safe_load((ROOT / "configs" / "queue_known_reply_breadth_1209.yaml").read_text())
    runs = q["runs"]
    arm_keys = {"reach": {}, "kzero": {"known_reply_channels": True, "known_reply_fill": "zero"}}
    seen = []
    for r in runs:
        path = ROOT / r["config"]
        assert path.parent.name == "known_reply_breadth_1209"
        cell, arm, s = path.stem.rsplit("_", 2)
        prefix, bases = _BREADTH_CELLS[cell]
        base_path = ROOT / "configs" / bases[0 if s == "s1" else 1]
        y = yaml.safe_load(path.read_text())
        base = yaml.safe_load(base_path.read_text())
        delta = {k: v for k, v in y.items() if base.get(k, "<absent>") != v}
        assert delta.pop("exp_name") == f"{prefix}-{arm}-kb1209"
        assert delta == arm_keys[arm], (path, delta)
        assert not set(base) - set(y)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            cfg = MegaMekConfig.load(path)   # validation runs in __post_init__
        ref = MegaMekConfig.load(base_path)
        for k, v in arm_keys[arm].items():
            setattr(ref, k, v)
        ref.exp_name = cfg.exp_name
        assert dataclasses.asdict(cfg) == dataclasses.asdict(ref), path
        assert cfg.total_timesteps == 3_000_000 and cfg.max_game_rounds == 40 and cfg.enemy_reach_channels
        assert not cfg.predicted_reply_channels and not cfg.princess_reply_channels
        assert r["evals"]["seeds"] == [1, 2] and "after" not in r
        seen.append((cell, arm, s))
    assert len(seen) == len(set(seen)) == 20
    assert set(seen) == {(c, a, s) for c in _BREADTH_CELLS for a in arm_keys for s in ("s1", "s2")}
    assert [c for c, a, _ in seen[:6]] == ["jenner_desert"] * 2 + ["hbk_grass"] * 2 + ["preta_hb"] * 2
    assert all(a == "kzero" for _, a, _ in seen[:6])


_NP_CELLS = ("locust_woodland", "preta_woodland", "treb_desert", "hbk_desert")


def test_new_princess_queue_configs():
    """configs/queue_known_reply_np_1216.yaml (D-028, 2026-12-16-known-reply-new-princess.md): every entry's config
    loads without a warning and differs from its cell's sb1202 config only by exp_name and, for kzero, the two
    known-reply keys (as MegaMekConfig too); every cell x arm x seed once, the two long cells' kzero first, evals
    chained on seeds 1, 2; no Downtown cell, no annealed entropy (the recipe as it stands)."""
    import warnings
    q = yaml.safe_load((ROOT / "configs" / "queue_known_reply_np_1216.yaml").read_text())
    arm_keys = {"reach": {}, "kzero": {"known_reply_channels": True, "known_reply_fill": "zero"}}
    seen = []
    for r in q["runs"]:
        path = ROOT / r["config"]
        assert path.parent.name == "known_reply_np_1216"
        cell, arm, s = path.stem.rsplit("_", 2)
        base_path = ROOT / "configs" / "open_board_retrain_1202" / f"{cell}{'' if s == 's1' else '_s9402'}.yaml"
        y = yaml.safe_load(path.read_text())
        base = yaml.safe_load(base_path.read_text())
        delta = {k: v for k, v in y.items() if base.get(k, "<absent>") != v}
        assert delta.pop("exp_name") == f"cnn-mir-{cell.replace('_', '-')}-{arm}-kn1216"
        assert delta == arm_keys[arm], (path, delta)
        assert not set(base) - set(y)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            cfg = MegaMekConfig.load(path)
        ref = MegaMekConfig.load(base_path)
        for k, v in arm_keys[arm].items():
            setattr(ref, k, v)
        ref.exp_name = cfg.exp_name
        assert dataclasses.asdict(cfg) == dataclasses.asdict(ref), path
        assert cfg.total_timesteps == 3_000_000 and cfg.max_game_rounds == 40 and cfg.enemy_reach_channels
        assert not cfg.predicted_reply_channels and not cfg.princess_reply_channels
        assert cfg.ent_coef_end is None and "Downtown" not in cfg.board
        assert cfg.seed == (9401 if s == "s1" else 9402)
        assert r["evals"]["seeds"] == [1, 2] and "after" not in r
        seen.append((cell, arm, s))
    assert len(seen) == len(set(seen)) == 16
    assert set(seen) == {(c, a, s) for c in _NP_CELLS for a in arm_keys for s in ("s1", "s2")}
    assert [(c, a) for c, a, _ in seen[:4]] == [("locust_woodland", "kzero")] * 2 + [("preta_woodland", "kzero")] * 2
