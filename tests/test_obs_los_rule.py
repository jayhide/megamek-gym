"""``obs_los_rule``: the observation's line of sight / cover at the firing rule's heights.

Off (default): nothing of ``sim/obs_los.py`` runs (the game-hash references pin the values).
On: every LOS / cover value of the observation -- per-move ``has_los_per_enemy`` and the two
partial-cover fields, the per-destination channels, ``has_los_current``, the reach block's
planes 3 / 4, the reply / predicted-reply blocks' LOS plane, the agent-target fire mask -- equals
``firing.unit_los`` for the units in the state the move leaves them in, recomputed here
independently, on constructed prone / water states and on random states; the observation's
shape does not change; the water a mek stands in is not folded into the cover field.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from megamek_gym.config import LEGACY_DEFAULTS, MegaMekConfig
from megamek_gym.observation import OBS_SIZE, _ENEMY1_CH_BASE, reply_channel_base
from megamek_gym.sim import firing, obs_los
from megamek_gym.sim.elevation import hex_elevation, unit_elevation
from megamek_gym.sim.env import MegaMekSimEnv

WOODLAND = "Map Set 6/16x17 Woodland"
DESERT = "Map Set 3/16x17 Desert Mountain 2"
BF2 = "Map Set 6/16x17 BattleForce 2"
DOWNTOWN = "Map Set 6/16x17 City (Downtown)"

_TOOL = Path(__file__).resolve().parents[1] / "tools" / "analysis" / "obs_los_gap.py"


def _tool():
    spec = importlib.util.spec_from_file_location("obs_los_gap_tool", _TOOL)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _cfg(board=WOODLAND, rule=True, **kw):
    kw.setdefault("rl_unit", "Hunchback HBK-4G")
    kw.setdefault("opponent_unit", ["Hunchback HBK-4G"])
    kw.setdefault("enemy_reach_channels", True)
    cfg = MegaMekConfig(backend="sim", board=board, randomize_start=True, max_game_rounds=30,
                        obs_los_rule=rule, **kw)
    cfg.megamek_dir = "../megamek"
    return cfg


def _ghost(x, y, prone, elevation):
    return SimpleNamespace(x=x, y=y, prone=prone, elevation=elevation, elevation_at=(x, y))


def _self_at(game, m):
    """Independent restatement of the posture rule: prone only when the unit lies prone and the
    move does not get it up (no MP -- the stay -- or a destroyed gyro); a jump gets it up."""
    rl, board = game.rl_unit, game.board
    x, y = m["dest_x"], m["dest_y"]
    jump = m.get("is_jump") or m.get("jumping")
    prone = rl.prone and not jump and (m["mp_used"] == 0 or rl.gyro_hits >= 2)
    elev = unit_elevation(rl, board) if (x, y) == (rl.x, rl.y) else hex_elevation(board, x, y)
    return _ghost(x, y, prone, elev)


def _rule(game, m, e):
    s = _self_at(game, m)
    b, t = game.board, game.los_table
    return (bool(firing.unit_los(s, e, b, t)[0]), bool(firing.unit_los(e, s, b, t)[2]),
            bool(firing.unit_los(s, e, b, t)[2]))


def _table(game, m, e):
    t = game.los_table
    dx, dy = m["dest_x"], m["dest_y"]
    return (t.has_los(dx, dy, e.x, e.y), t.has_partial_cover(e.x, e.y, dx, dy),
            t.has_partial_cover(dx, dy, e.x, e.y))


def _fields(m):
    return (m["has_los_per_enemy"][0], m["defensive_partial_cover_per_enemy"][0],
            m["offensive_partial_cover_per_enemy"][0])


def _rebuild(env):
    """Rebuild the live game's observation after a unit was changed in place."""
    obs = env._game._build_observation()
    env._last_raw_obs = obs
    return env._flatten(obs), obs


def _random_steps(env, rng, n):
    for _ in range(n):
        m = env.action_masks()
        h = rng.choice(np.flatnonzero(m["dest_mask"]))
        f = rng.choice(np.flatnonzero(m["facing_mask"][h]))
        _, _, term, trunc, _ = env.step(np.array([h, f]))
        if term or trunc:
            return False
    return True


class TestConfig:
    def test_default_off_legacy_off(self, tmp_path):
        assert MegaMekConfig().obs_los_rule is False
        assert LEGACY_DEFAULTS["obs_los_rule"] is False
        saved = dataclasses.asdict(MegaMekConfig())
        del saved["obs_los_rule"]
        assert MegaMekConfig.from_saved(saved).obs_los_rule is False
        cfg = _cfg()
        cfg.save(tmp_path / "c.yaml")
        assert MegaMekConfig.load(tmp_path / "c.yaml").obs_los_rule is True

    def test_requires_sim(self):
        with pytest.raises(ValueError, match="obs_los_rule"):
            MegaMekConfig(backend="java", obs_los_rule=True)

    def test_env_sets_game_and_clone_carries_it(self):
        env = MegaMekSimEnv(config=_cfg())
        env.reset(seed=1)
        assert env._game.obs_los_rule is True
        assert env._game.clone(3).obs_los_rule is True
        off = MegaMekSimEnv(config=_cfg(rule=False))
        assert off._game.obs_los_rule is False

    @pytest.mark.parametrize("extra", [{}, {"princess_reply_channels": True}])
    def test_shape_unchanged(self, extra):
        on, off = MegaMekSimEnv(config=_cfg(**extra)), MegaMekSimEnv(config=_cfg(rule=False, **extra))
        assert on.observation_space.shape == off.observation_space.shape
        assert on.reset(seed=4)[0].shape == off.reset(seed=4)[0].shape


class TestOffRunsNothing:
    def test_off_never_calls_the_rule(self, monkeypatch):
        def boom(*a, **k):
            raise AssertionError("obs_los ran with the switch off")
        for name in ("annotate_moves", "los_current", "los_block", "hex_representatives"):
            monkeypatch.setattr(obs_los, name, boom)
        env = MegaMekSimEnv(config=_cfg(rule=False, princess_reply_channels=True))
        env.reset(seed=2)
        rng = np.random.default_rng(0)
        _random_steps(env, rng, 6)
        game = env._game
        if not game.terminated:
            for m in game._cached_rl_moves:
                e = game.opp_unit
                assert _fields(m) == _table(game, m, e)


class TestMovePosture:
    def _unit(self, prone, gyro=0):
        return SimpleNamespace(prone=prone, gyro_hits=gyro)

    def test_rule(self):
        stay = {"mp_used": 0}
        getup = {"mp_used": 2}
        jump = {"mp_used": 0, "is_jump": True}
        assert obs_los.move_ends_prone(self._unit(True), stay)
        assert not obs_los.move_ends_prone(self._unit(True), getup)
        assert not obs_los.move_ends_prone(self._unit(True), jump)
        assert obs_los.move_ends_prone(self._unit(True, gyro=2), getup)
        assert not obs_los.move_ends_prone(self._unit(False), stay)
        assert obs_los.move_ends_prone(self._unit(True), None)
        assert not obs_los.move_ends_prone(self._unit(False), None)


def _find_state(board, who, seeds=range(1, 40), steps=(0, 1, 2, 3)):
    """A live state on *board* in which making *who* ("enemy" / "self") prone makes the
    table's line differ from the rule's on at least one legal move: (env, game)."""
    for seed in seeds:
        for n in steps:
            env = MegaMekSimEnv(config=_cfg(board=board))
            env.reset(seed=seed)
            if not _random_steps(env, np.random.default_rng(seed), n):
                continue
            game = env._game
            unit = game.opp_unit if who == "enemy" else game.rl_unit
            unit.prone = True
            _rebuild(env)
            e = game.opp_unit
            if any(_rule(game, m, e)[0] != _table(game, m, e)[0] for m in game._cached_rl_moves):
                return env, game
    raise AssertionError(f"no state with a {who}-prone difference found on {board}")


class TestConstructed:
    def test_prone_enemy(self):
        env, game = _find_state(WOODLAND, "enemy")
        e = game.opp_unit
        assert e.prone
        for m in game._cached_rl_moves:
            assert _fields(m) == _rule(game, m, e), m
            # a prone target has no partial cover
            assert m["offensive_partial_cover_per_enemy"][0] is False
        assert env._last_raw_obs["has_los_current_per_enemy"][0] == \
            firing.unit_los(game.rl_unit, e, game.board, game.los_table)[0]

    def test_prone_self(self):
        env, game = _find_state(DESERT, "self")
        rl, e = game.rl_unit, game.opp_unit
        moves = game._cached_rl_moves
        stay = [m for m in moves if m["mp_used"] == 0]
        up = [m for m in moves if m["mp_used"] > 0]
        assert len(stay) == 1 and up
        assert (stay[0]["dest_x"], stay[0]["dest_y"]) == (rl.x, rl.y)
        for m in moves:
            assert _fields(m) == _rule(game, m, e), m
        s = _ghost(rl.x, rl.y, True, unit_elevation(rl, game.board))
        assert stay[0]["has_los_per_enemy"][0] == firing.unit_los(s, e, game.board, game.los_table)[0]
        # standing again on every other move, also in its own hex
        for m in up:
            assert not _self_at(game, m).prone
        # nobody has cover against a prone RL unit at the stay
        assert stay[0]["defensive_partial_cover_per_enemy"][0] is False

    def test_destroyed_gyro_stays_prone(self):
        env, game = _find_state(DESERT, "self")
        game.rl_unit.gyro_hits = 2
        _rebuild(env)
        e = game.opp_unit
        for m in game._cached_rl_moves:
            assert _self_at(game, m).prone
            assert _fields(m) == _rule(game, m, e)

    def test_water_cover_left_out(self):
        """BattleForce 2: a standing mek in depth-1 water has its legs covered (Java's hit
        table), which the cover field does not carry: it stays the line's +1-to-hit cover."""
        env = MegaMekSimEnv(config=_cfg(board=BF2))
        env.reset(seed=5)
        game = env._game
        board = game.board
        water = [(x, y) for x in range(board.width) for y in range(board.height)
                 if board.water_depth(x, y) == 1]
        assert water
        e = game.opp_unit
        seen = 0
        for (x, y) in water:
            m = {"dest_x": x, "dest_y": y, "mp_used": 1}
            s = _self_at(game, m)
            if (x, y) == (e.x, e.y):
                continue
            water_cover = firing.water_partial_cover(s, board)
            line_cover = firing.unit_los(e, s, board, game.los_table)[2]
            if water_cover and not line_cover:
                seen += 1
        assert seen > 0
        # and on the moves the game offers: the field is the line's cover exactly
        for m in game._cached_rl_moves:
            assert _fields(m) == _rule(game, m, e)

    def test_water_enemy(self):
        """The enemy in water: lines drawn at its height in the water (on City (Downtown)'s
        depth-2 hex it is submerged: no line to a unit on land; BattleForce 2's depth-1 water
        changes no line, the entry's reading)."""
        env = MegaMekSimEnv(config=_cfg(board=DOWNTOWN))
        env.reset(seed=6)
        game = env._game
        board = game.board
        e = game.opp_unit
        rl = game.rl_unit
        spots = [(x, y) for x in range(board.width) for y in range(board.height)
                 if board.water_depth(x, y) >= 2 and (x, y) != (rl.x, rl.y)]
        assert spots
        found = False
        for (x, y) in spots:
            e.place(x, y, hex_elevation(board, x, y))
            # the RL unit on dry land within two hexes of it
            land = [(a, b) for a in range(board.width) for b in range(board.height)
                    if 1 <= board.hex_distance(a, b, x, y) <= 2 and not board.water_depth(a, b)
                    and not board.has_building(a, b)]
            assert land
            rl.place(*land[0], hex_elevation(board, *land[0]))
            _rebuild(env)
            for m in game._cached_rl_moves:
                assert _fields(m) == _rule(game, m, e)
                found |= _rule(game, m, e) != _table(game, m, e)
            if found:
                break
        assert found


class TestRandomStates:
    """Seeded games with random actions and random prone flags: every value of the
    observation against the rule (the tool's independent reading, ``rule_reading``)."""

    @pytest.mark.parametrize("board", [WOODLAND, DESERT, BF2, DOWNTOWN])
    def test_all_values(self, board):
        tool = _tool()
        env = MegaMekSimEnv(config=_cfg(board=board))
        rng = np.random.default_rng(7)
        compared = {f: 0 for f in tool.RULE_FEATURES}
        exercised = {f: 0 for f in tool.RULE_FEATURES}   # values where the table is not the rule
        for seed in range(3):
            env.reset(seed=100 + seed)
            for _ in range(8):
                game = env._game
                if game.terminated or game.truncated:
                    break
                rl, opp, board_ = game.rl_unit, game.opp_unit, game.board
                if rng.random() < 0.6:
                    # the enemy within four hexes of the RL unit, off buildings (lines that
                    # can differ; a random game keeps them far apart most of the time)
                    near = [(x, y) for x in range(board_.width) for y in range(board_.height)
                            if 1 <= board_.hex_distance(x, y, rl.x, rl.y) <= 4
                            and not board_.has_building(x, y)]
                    x, y = near[rng.integers(len(near))]
                    opp.place(x, y, hex_elevation(board_, x, y))
                rl.prone = bool(rng.random() < 0.4)
                opp.prone = bool(rng.random() < 0.4)
                vec, _ = _rebuild(env)
                d = tool.rule_reading(env, game, vec, True)
                if d is not None:
                    assert d["bad"] == {f: 0 for f in tool.RULE_FEATURES}, (board, seed, d)
                    for f in compared:
                        compared[f] += d["n"][f]
                        exercised[f] += d["tbl"][f]
                if not _random_steps(env, rng, 1):
                    break
        assert all(compared.values()), compared
        if board in (WOODLAND, DESERT):
            # the check met values the table gets wrong (on BattleForce 2 and Downtown random
            # states rarely do: depth-1 water changes no line there, buildings block both;
            # the constructed water / submerged tests above cover those)
            assert exercised["move_los"] and exercised["los_current"] and exercised["reach_frac"], exercised

    def test_reading_sees_the_table(self):
        """Control: with the switch off, the same reading counts the table's differences."""
        tool = _tool()
        env, game = _find_state(WOODLAND, "enemy")
        game.obs_los_rule = False
        vec, _ = _rebuild(env)
        d = tool.rule_reading(env, game, vec, True)
        assert d["bad"]["move_los"] > 0
        # with the switch off the observation is the table: the same values are counted
        assert d["bad"] == d["tbl"]


class TestReplyBlocks:
    def test_reply_moves_second_los_plane(self):
        """Princess-reply block, RL moving second: the enemy is where it is; the LOS plane is the
        rule's to it as it lies, from the RL unit in each representative move's state."""
        from megamek_gym.sim.reply import predict_replies, representative_moves
        for seed in range(1, 60):
            env = MegaMekSimEnv(config=_cfg(princess_reply_channels=True))
            env.reset(seed=seed)
            game = env._game
            if game.rl_moves_first:
                continue
            game.opp_unit.prone = True
            game.rl_unit.prone = True
            vec, _ = _rebuild(env)
            e = game.opp_unit
            reps = representative_moves(game._cached_rl_moves, game.board, e.x, e.y)
            feats = predict_replies(game, game._cached_rl_moves)
            W, hw = game.board.width, game.board.width * game.board.height
            base = OBS_SIZE + reply_channel_base("heuristic") * hw
            differs = 0
            for (hx, hy), rep in feats.items():
                s = _self_at(game, reps[(hx, hy)])
                rule = bool(firing.unit_los(s, e, game.board, game.los_table)[0])
                assert rep.los == rule
                assert vec[base + 1 * hw + hy * W + hx] == float(rule)
                differs += rule != game.los_table.has_los(hx, hy, e.x, e.y)
            if differs:
                return
        raise AssertionError("no moves-second state with a difference")

    def test_reply_from_ghosts_rule(self):
        from megamek_gym.sim.reply import _ghost as reply_ghost, reply_from_ghosts

        def _ghost_of(unit, m):
            return reply_ghost(unit, m["dest_x"], m["dest_y"], m["facing"], m)
        env, game = _find_state(WOODLAND, "enemy")
        e, rl, board, table = game.opp_unit, game.rl_unit, game.board, game.los_table
        n = 0
        for m in game._cached_rl_moves:
            s = _ghost_of(rl, m)
            s.prone = _self_at(game, m).prone
            a = reply_from_ghosts(board, table, s, e, False, rule_los=True)
            assert a.los == bool(firing.unit_los(s, e, board, table)[0])
            b = reply_from_ghosts(board, table, s, e, False)
            assert b.los == table.has_los(s.x, s.y, e.x, e.y)
            n += a.los != b.los
        assert n

    def test_pred_reply_blocks(self):
        """Predicted-reply block: the moves-second branch and the predicted branch (a stub
        predictor naming the enemy's own hex: its stay, prone) read the rule's line."""
        from megamek_gym.sim.pred_reply import compute_pred_replies
        from megamek_gym.sim.reply import representative_moves
        env, game = _find_state(WOODLAND, "enemy")
        e, board, table = game.opp_unit, game.board, game.los_table
        W = board.width
        moves = game._cached_rl_moves
        reps = representative_moves(moves, board, e.x, e.y)
        out, _ = compute_pred_replies(game, moves, None, None, enemy_moves=[])
        for k, rep in out.items():
            assert rep.los == bool(firing.unit_los(_self_at(game, reps[k]), e, board, table)[0])

        class Stub:
            def predict(self, prefix, cand_idx):
                return np.full(len(cand_idx), e.y * W + e.x)
        stay = [{"dest_x": e.x, "dest_y": e.y, "facing": e.facing, "mp_used": 0, "hexes_moved": 0}]
        out, _ = compute_pred_replies(game, moves, Stub(), None, enemy_moves=stay)
        n = 0
        for k, rep in out.items():
            rule = bool(firing.unit_los(_self_at(game, reps[k]), e, board, table)[0])
            assert rep.los == rule
            n += rule != table.has_los(k[0], k[1], e.x, e.y)
        assert n


class TestTargetMask:
    def test_agent_target_mask_reads_the_rule(self):
        from megamek_gym.sim.obs_los import hex_representatives
        env, game = _find_state(WOODLAND, "enemy")
        env.config.firing_mode = "agent_target"
        env._agent_firing = True
        env._n_fire_targets = 4
        mask = env.action_masks()["target_mask"]
        e = game.opp_unit
        reps = hex_representatives(game._cached_rl_moves, game.rl_unit.walk_mp)
        W = game.board.width
        for (x, y), m in reps.items():
            assert mask[y * W + x, 1] == _rule(game, m, e)[0]


def test_channels_match_representative():
    """The per-destination channels hold the representative move's values (the reach block
    and the fire mask read the same move)."""
    env, game = _find_state(DESERT, "self")
    vec, _ = _rebuild(env)
    W, hw = game.board.width, game.board.width * game.board.height
    reps = obs_los.hex_representatives(game._cached_rl_moves, game.rl_unit.walk_mp)
    e = game.opp_unit
    for (x, y), m in reps.items():
        los, dfn, off = _rule(game, m, e)
        for ch, v in ((2, los), (4, dfn), (5, off)):
            assert vec[OBS_SIZE + (_ENEMY1_CH_BASE + ch) * hw + y * W + x] == float(v)


def test_tool_rule_report():
    """``obs_los_gap.py report`` prints switch-on records in their own table."""
    tool = _tool()
    zero = {f: 0 for f in tool.RULE_FEATURES}
    rec = {"board": BF2, "obs_los_rule": True, "games": [
        {"decisions": [{"r": 1, "n": {**zero, "move_los": 7}, "bad": {**zero, "move_los": 1}}]}]}
    out = tool.rule_report([rec])
    assert "| Map Set 6/16x17 BattleForce 2 | 1 | 1 | 1 / 7 (0) |" in out
