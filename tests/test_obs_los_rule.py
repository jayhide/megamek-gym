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

import copy
import dataclasses
import random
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
    """Restatement of the posture rule for the states these tests build (the stay, a destroyed
    gyro; no get-up that cannot succeed, no Princess prone turn): it checks the plumbing, not the
    rule -- ``TestPlayedMoves`` / ``TestReplyGhostPlayed`` below take the posture from the game."""
    rl, board = game.rl_unit, game.board
    x, y = m["dest_x"], m["dest_y"]
    jump = m.get("is_jump") or m.get("jumping")
    prone = rl.prone and not jump and (m["mp_used"] == 0 or rl.gyro_hits >= 2)
    elev = unit_elevation(rl, board) if (x, y) == (rl.x, rl.y) else hex_elevation(board, x, y)
    return _ghost(x, y, prone, elev)


def _rule(game, m, e):
    s = _self_at(game, m)
    b, t = game.board, game.obs_los_table
    return (bool(firing.unit_los(s, e, b, t)[0]), bool(firing.partial_cover_plus(e, s, b, t)),
            bool(firing.partial_cover_plus(s, e, b, t)))


def _table(game, m, e):
    t = game.obs_los_table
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
    """The rule's cases on stubs (the played-move tests below check it against the game)."""

    def _unit(self, prone, gyro=0, run_mp=5):
        return SimpleNamespace(prone=prone, gyro_hits=gyro, run_mp=run_mp)

    def _game(self, target=7):
        return SimpleNamespace(stand_up_target=lambda unit: target)

    def test_rule(self):
        stay = {"mp_used": 0}
        getup = {"mp_used": 2}
        jump = {"mp_used": 3, "is_jump": True}
        her_prone_turn = {"mp_used": 1, "prone": True}
        g = self._game()
        assert obs_los.move_ends_prone(g, self._unit(True), stay)
        assert not obs_los.move_ends_prone(g, self._unit(True), getup)
        assert not obs_los.move_ends_prone(g, self._unit(True), jump)
        assert obs_los.move_ends_prone(g, self._unit(True), her_prone_turn)
        assert obs_los.move_ends_prone(g, self._unit(True, gyro=2), getup)
        # the get-up of a unit with run MP 1 and a destroyed gyro rolls like any other
        assert not obs_los.move_ends_prone(g, self._unit(True, gyro=2, run_mp=1), {"mp_used": 1})
        assert not obs_los.move_ends_prone(g, self._unit(False), stay)
        assert obs_los.move_ends_prone(g, self._unit(True), None)
        assert not obs_los.move_ends_prone(g, self._unit(False), None)

    def test_get_up_that_cannot_succeed(self):
        assert not obs_los.move_ends_prone(self._game(12), self._unit(True), {"mp_used": 2})
        for move in ({"mp_used": 2}, {"mp_used": 3, "is_jump": True}):
            assert obs_los.move_ends_prone(self._game(13), self._unit(True), move)
        assert not obs_los.move_ends_prone(self._game(13), self._unit(False), {"mp_used": 2})

    def test_target_is_the_executions(self):
        """``Game.stand_up_target`` is the target ``_stand_up`` rolls against."""
        from megamek_gym.sim.unit import Location
        env = MegaMekSimEnv(config=_cfg(board=DESERT))
        env.reset(seed=3)
        game = env._game
        rl = game.rl_unit
        rl.prone = True
        rl.loc_destroyed[Location.LL] = True
        rl.gyro_hits = 1
        target = game.stand_up_target(rl)
        assert target == 13
        c = game.clone(seed=1)
        c.rng = _SixDice()
        getup = {"dest_x": rl.x, "dest_y": rl.y, "facing": (rl.facing + 1) % 6, "mp_used": 2,
                 "hexes_moved": 0}
        info = c._stand_up(c.rl_unit, getup, None)
        assert info["psr_target"] == target and not info["stood_up"]
        assert c.rl_unit.prone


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
            firing.unit_los(game.rl_unit, e, game.board, game.obs_los_table)[0]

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
        assert stay[0]["has_los_per_enemy"][0] == firing.unit_los(s, e, game.board, game.obs_los_table)[0]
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

    def test_water_cover_is_the_plus_one(self):
        """BattleForce 2: a standing mek in depth-1 water gets Java's +1 "(water)" when
        the line gives none (upstream, T-210): the cover field, "+1 to hit", carries it."""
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
            line_cover = firing.unit_los(e, s, board, game.obs_los_table)[2]
            if water_cover and not line_cover:
                seen += 1
                assert firing.partial_cover_plus(e, s, board, game.obs_los_table)
        assert seen > 0
        # and on the moves the game offers: the field is Java's +1 exactly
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
        # 9 (was 7) since T-880 (Java's deployment facings and initiative roll: other dice): a
        # stream whose Woodland and Desert games still meet values the table gets wrong
        rng = np.random.default_rng(9)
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
                rule = bool(firing.unit_los(s, e, game.board, game.obs_los_table)[0])
                assert rep.los == rule
                assert vec[base + 1 * hw + hy * W + hx] == float(rule)
                differs += rule != game.obs_los_table.has_los(hx, hy, e.x, e.y)
            if differs:
                return
        raise AssertionError("no moves-second state with a difference")

    def test_reply_from_ghosts_rule(self):
        from megamek_gym.sim.reply import _ghost as reply_ghost, reply_from_ghosts

        def _ghost_of(unit, m):
            return reply_ghost(unit, m["dest_x"], m["dest_y"], m["facing"], m)
        env, game = _find_state(WOODLAND, "enemy")
        e, rl, board, table = game.opp_unit, game.rl_unit, game.board, game.obs_los_table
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
        e, board, table = game.opp_unit, game.board, game.obs_los_table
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
        e = game.opp_unit
        reps = hex_representatives(game._cached_rl_moves, game.rl_unit.walk_mp)
        W = game.board.width
        if game.rl_moves_first and not e.immobile:
            # before the enemy moves its slot is open everywhere
            # (env.spatial_target_mask); read the rule as after its move
            mask = env.action_masks()["target_mask"]
            assert all(mask[y * W + x, 1] for (x, y) in reps)
            game.rl_moves_first = False
        mask = env.action_masks()["target_mask"]
        n = 0
        for (x, y), m in reps.items():
            assert mask[y * W + x, 1] == _rule(game, m, e)[0]
            n += _rule(game, m, e)[0] != _table(game, m, e)[0]
        assert n   # the rule, not the table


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


# --- Played-move checks: independent of obs_los's posture rule ---------------------------------
#
# The tests above compare the observation with a restatement of the module's own posture rule
# (``_self_at``), so a state the rule gets wrong passes them.  The tests below take the truth from
# the game instead: every listed move is *played* on a clone with dice that always roll 6 (a roll
# that can pass passes: the move as planned), and the observation must equal ``firing.unit_los``
# on the state the game leaves the units in (review of ``obs-los-rule``, findings 1 and 2).


class _SixDice(random.Random):
    """Every die a 6."""

    def randint(self, a, b):
        return b

    def random(self):
        return 0.999999

    def choice(self, seq):
        return seq[0]


def _played(game, unit_of, moves, i, before=None):
    """A clone of *game* (with *before* applied to it first) after ``unit_of(clone)`` plays
    ``moves[i]`` on six-dice."""
    c = game.clone(seed=1)
    c.rng = _SixDice()
    if before is not None:
        before(c)
    u = unit_of(c)
    other = c.opp_unit if u is c.rl_unit else c.rl_unit
    c._execute_move(u, moves, i, enemy_xy=(other.x, other.y))
    return c


def _encoder_reps(moves, walk_mp):
    """Per hex the move the per-destination channels read, from the encoder's grouping
    (``observation._group_moves_by_destination``), not ``obs_los.hex_representatives``."""
    from megamek_gym.observation import _group_moves_by_destination
    groups, _ = _group_moves_by_destination(moves, walk_mp)
    best = {}
    for g in groups:
        k = (g["dest_x"], g["dest_y"])
        if k not in best or g["mp_used"] < best[k]["mp_used"]:
            best[k] = g
    by_index = {m["index"]: i for i, m in enumerate(moves)}
    return {k: by_index[next(iter(g["facing_options"].values()))] for k, g in best.items()}


def _check_played(env, stats):
    """Every value of the observation of *env*'s live game against the played moves."""
    from megamek_gym.observation import reach_channel_base
    from megamek_gym.sim import env as env_mod
    from megamek_gym.sim.reach import DIST_SCALE, enemy_reachable_hexes
    game = env._game
    vec, obs = _rebuild(env)
    board, table = game.board, game.obs_los_table
    rl, e = game.rl_unit, game.opp_unit
    moves = game._cached_rl_moves
    assert moves
    W, hw = board.width, board.width * board.height
    reps = _encoder_reps(moves, rl.walk_mp)
    truth = {}
    for i in set(range(len(moves))) | set(reps.values()):
        c = _played(game, lambda g: g.rl_unit, moves, i)
        u, eo = c.rl_unit, c.opp_unit
        m = moves[i]
        if u.destroyed or (u.x, u.y) != (m["dest_x"], m["dest_y"]):
            stats["not_landed"] += 1
            continue
        truth[i] = (bool(firing.unit_los(u, eo, board, table)[0]),
                    bool(firing.partial_cover_plus(eo, u, board, table)),
                    bool(firing.partial_cover_plus(u, eo, board, table)), u)
    for i, m in enumerate(moves):
        if i not in truth:
            continue
        stats["moves"] += 1
        if rl.prone and m["mp_used"] > 0:
            stats["getup_moves"] += 1
            stats["getup_moves_ending_prone"] += truth[i][3].prone
            if truth[i][3].prone:
                # exercised: a value that standing up would have changed
                up = copy.copy(truth[i][3])
                up.prone = False
                stats["prone_getup_value_matters"] += (
                    bool(firing.unit_los(up, e, board, table)[0]) != truth[i][0]
                    or bool(firing.partial_cover_plus(e, up, board, table)) != truth[i][1])
        assert _fields(m) == truth[i][:3], (m, truth[i][3].prone)
    assert bool(obs["has_los_current_per_enemy"][0]) == bool(firing.unit_los(rl, e, board, table)[0])
    mask = env_mod.spatial_target_mask(env._hex_move_lookup, game, W, hw, 5)
    reach_base = None
    if env._enemy_reach:
        cfg = env.config
        reach_base = OBS_SIZE + reach_channel_base(cfg.jump_mode, cfg.princess_reply_channels) * hw
        egh = []
        for x, y in sorted(enemy_reachable_hexes(game)):
            if (x, y) == (e.x, e.y):
                egh.append(e)
            else:
                g = copy.copy(e)
                g.prone = False
                g.place(x, y, hex_elevation(board, x, y))
                egh.append(g)
    for (x, y), i in reps.items():
        if i not in truth:
            continue
        los, dfn, off, u = truth[i]
        idx = y * W + x
        stats["hexes"] += 1
        for ch, v in ((2, los), (4, dfn), (5, off)):
            assert vec[OBS_SIZE + (_ENEMY1_CH_BASE + ch) * hw + idx] == float(v), ((x, y), ch, u.prone)
        # the fire-target slot: the line once the enemy has moved (or cannot);
        # open before it moves (env.spatial_target_mask)
        pending = game.rl_moves_first and not e.immobile
        assert bool(mask[idx, 1]) == (True if pending else los), ((x, y), u.prone)
        if reach_base is not None:
            ds = np.array([board.hex_distance(x, y, g.x, g.y) for g in egh])
            lo = np.array([bool(firing.unit_los(u, g, board, table)[0]) for g in egh])
            valid = ds != 0
            if not valid.any():
                valid[:] = True
            lv = lo & valid
            frac = np.float32(lv.sum() / valid.sum())
            dmin = np.float32((ds[lv].min() if lv.any() else 0) / DIST_SCALE)
            assert vec[reach_base + 3 * hw + idx] == frac, ((x, y), u.prone)
            assert vec[reach_base + 4 * hw + idx] == dmin, ((x, y), u.prone)


def _hexes(board, kind):
    W, H = board.width, board.height
    on_deck = [(x, y) for x in range(W) for y in range(H) if board._bridge_cf[x][y] > 0]
    if kind == "deck":
        return on_deck
    dry = [(x, y) for x in range(W) for y in range(H) if (x, y) not in on_deck
           and not board.has_building(x, y)]
    if kind == "ground":
        return [h for h in dry if not board.water_depth(*h)]
    depth = {"water1": 1, "water2": 2}[kind]
    return [h for h in dry if board.water_depth(*h) == depth]


def _damage(unit, kind):
    from megamek_gym.sim.unit import Location
    if kind == "leg_gyro":          # 5 + leg 5 + gyro 3 = 13: no get-up can succeed
        unit.loc_destroyed[Location.LL] = True
        unit.gyro_hits = 1
    elif kind == "gyro":
        unit.gyro_hits = 2
    elif kind == "legs":
        unit.loc_destroyed[Location.LL] = unit.loc_destroyed[Location.RL] = True
    elif kind == "hip":
        unit.hip_hits[0] = True
        unit.gyro_hits = 1
    elif kind == "leg":
        unit.loc_destroyed[Location.RL] = True


# (board, unit, hex kind, damage, prone): the RL unit placed there, the enemy 1-4 hexes away
_PLAYED_CASES = [
    (DESERT, "Hunchback HBK-4G", "ground", "none", True),
    (DESERT, "Hunchback HBK-4G", "ground", "none", False),
    (DESERT, "Hunchback HBK-4G", "ground", "leg_gyro", True),
    (WOODLAND, "Hunchback HBK-4G", "ground", "leg_gyro", True),
    (DESERT, "Trebuchet TBT-5S", "ground", "gyro", True),
    (DESERT, "Hunchback HBK-4G", "ground", "legs", True),
    (WOODLAND, "Hunchback HBK-4G", "ground", "hip", True),
    (WOODLAND, "Hunchback HBK-4G", "ground", "leg", True),
    (BF2, "Hunchback HBK-4G", "water1", "none", True),
    (BF2, "Hunchback HBK-4G", "water1", "leg_gyro", True),
    (BF2, "Jenner JR7-D", "water1", "none", False),
    (BF2, "Jenner JR7-D", "deck", "none", True),
    (BF2, "Hunchback HBK-4G", "deck", "leg_gyro", True),
    (DOWNTOWN, "Hunchback HBK-4G", "water2", "none", True),
    (DOWNTOWN, "UrbanMech UM-R60", "water2", "leg_gyro", True),
]


_SHORT = {WOODLAND: "woodland", DESERT: "desert", BF2: "bf2", DOWNTOWN: "downtown"}


class TestPlayedMoves:
    """(a) The observation's per-move LOS / cover, the channels' representative values,
    ``has_los_current``, the fire mask and the reach planes equal ``firing.unit_los`` on the
    state each listed move leaves the RL unit in when played (six-dice), on constructed states
    (prone with a destroyed leg + gyro hit, destroyed gyro, both legs, hip, in depth-1 /
    depth-2 water, on a BattleForce 2 deck, plain prone / standing) and on random states."""

    @pytest.mark.parametrize("board,unit,kind,damage,prone", _PLAYED_CASES,
                             ids=[f"{_SHORT[b]}-{u.split()[0]}-{k}-{d}-{'prone' if p else 'up'}"
                                  for b, u, k, d, p in _PLAYED_CASES])
    def test_constructed(self, board, unit, kind, damage, prone):
        from collections import Counter
        stats = Counter()
        env = MegaMekSimEnv(config=_cfg(board=board, rl_unit=unit, opponent_unit=[unit]))
        rng = np.random.default_rng(17)
        # finding 1's class on open ground: play states until one has a value the get-up's
        # failure changes (most lines do not depend on the posture)
        must_matter = damage == "leg_gyro" and kind == "ground"
        for trial in range(40 if must_matter else 3):
            env.reset(seed=40 + trial)
            game = env._game
            b, rl, e = game.board, game.rl_unit, game.opp_unit
            spots = _hexes(b, kind)
            assert spots, kind
            x, y = spots[rng.integers(len(spots))]
            rl.place(x, y, hex_elevation(b, x, y))
            near = [h for h in _hexes(b, "ground") + _hexes(b, "water1")
                    if 1 <= b.hex_distance(*h, x, y) <= 4]
            ex, ey = near[rng.integers(len(near))]
            e.place(ex, ey, hex_elevation(b, ex, ey))
            e.prone = bool(rng.random() < 0.5)
            rl.prone = prone
            _damage(rl, damage)
            _check_played(env, stats)
            if trial >= 2 and (not must_matter or stats["prone_getup_value_matters"]):
                break
        assert stats["moves"], stats
        if must_matter:
            # get-up moves listed that cannot succeed (in water or on a deck the list's
            # success-probability filter drops them), and a value their failure changes
            assert stats["getup_moves"] and \
                stats["getup_moves_ending_prone"] == stats["getup_moves"], stats
            assert stats["prone_getup_value_matters"], stats

    @pytest.mark.parametrize("board", [DESERT, WOODLAND])
    def test_sprint_get_up(self, board, monkeypatch):
        """``allow_sprint``: a prone unit's sprint begins with a get-up rolled at +2 (every
        roll of a sprint, ``Unit.base_piloting_target``): a Locust with a gyro hit and two
        actuator hits on each leg gets up from a walk / run on a 12 (it can succeed), from
        a sprint on a 14 (it cannot). For every listed move of the prone unit the posture
        rule (``obs_los.move_ends_prone``) says "stays down" exactly when the target the
        game rolls the move's get-up against (recorded from ``Game.stand_up_target`` while
        the clone plays it) is above 12; the in-place sprints are where it matters (their
        played state cannot be compared here: on six-dice the failed get-up's falls hit
        the head)."""
        from collections import Counter
        from megamek_gym.sim.game import Game
        stats = Counter()
        env = MegaMekSimEnv(config=_cfg(board=board, allow_sprint=True, rl_unit="Locust LCT-1V",
                                        opponent_unit=["Locust LCT-1V"]))
        rng = np.random.default_rng(29)
        seen = []
        orig = Game.stand_up_target

        def spy(self, unit):
            t = orig(self, unit)
            seen.append(t)
            return t
        for trial in range(4):
            env.reset(seed=70 + trial)
            game = env._game
            b, rl, e = game.board, game.rl_unit, game.opp_unit
            spots = _hexes(b, "ground")
            x, y = spots[rng.integers(len(spots))]
            rl.place(x, y, hex_elevation(b, x, y))
            near = [h for h in spots if 1 <= b.hex_distance(*h, x, y) <= 4]
            ex, ey = near[rng.integers(len(near))]
            e.place(ex, ey, hex_elevation(b, ex, ey))
            rl.prone = True
            rl.gyro_hits = 1
            rl.leg_actuator_hits[0] = rl.leg_actuator_hits[1] = 2
            assert game.stand_up_target(rl) == 12, game.stand_up_target(rl)
            _rebuild(env)
            moves = game._cached_rl_moves
            for i, m in enumerate(moves):
                if m["mp_used"] == 0 or m.get("is_jump"):
                    continue
                rule = obs_los.move_ends_prone(game, rl, m)
                seen.clear()
                monkeypatch.setattr(Game, "stand_up_target", spy)
                _played(game, lambda g: g.rl_unit, moves, i)
                monkeypatch.setattr(Game, "stand_up_target", orig)
                assert seen, m
                assert rule == (seen[0] > 12), (m, rule, seen[0])
                kind = "sprint" if m.get("is_sprint") else "walk_run"
                stats[kind] += 1
                stats[kind + "_down"] += rule
                own = (m["dest_x"], m["dest_y"]) == (rl.x, rl.y)
                stats[kind + "_in_place"] += own
                if own and rule:
                    # a line the posture changes at this hex
                    s = obs_los.rl_ghost(game, rl, m)
                    up = copy.copy(s)
                    up.prone = False
                    stats["value_matters"] += (
                        bool(firing.unit_los(s, e, b, game.obs_los_table)[0])
                        != bool(firing.unit_los(up, e, b, game.obs_los_table)[0]))
                    assert m["has_los_per_enemy"][0] == bool(
                        firing.unit_los(s, e, b, game.obs_los_table)[0])
        assert stats["sprint"] == stats["sprint_down"] > 0, stats
        assert stats["walk_run"] and stats["walk_run_down"] == 0, stats
        assert stats["sprint_in_place"], stats

    def test_tool_reading_plays_the_moves(self):
        """``obs_los_gap.py run --obs-los-rule``'s reading takes its truth from the played moves
        too: zero differences on finding 1's states (a get-up that cannot succeed), on states
        with a value the failed get-up changes."""
        from collections import Counter
        tool = _tool()
        stats = Counter()
        env = MegaMekSimEnv(config=_cfg(board=DESERT))
        rng = np.random.default_rng(17)
        for trial in range(40):
            env.reset(seed=40 + trial)
            game = env._game
            b, rl, e = game.board, game.rl_unit, game.opp_unit
            spots = _hexes(b, "ground")
            x, y = spots[rng.integers(len(spots))]
            rl.place(x, y, hex_elevation(b, x, y))
            near = [h for h in spots if 1 <= b.hex_distance(*h, x, y) <= 4]
            ex, ey = near[rng.integers(len(near))]
            e.place(ex, ey, hex_elevation(b, ex, ey))
            e.prone = bool(rng.random() < 0.5)
            rl.prone = True
            _damage(rl, "leg_gyro")
            vec, _ = _rebuild(env)
            d = tool.rule_reading(env, game, vec, True)
            assert d["bad"] == {f: 0 for f in tool.RULE_FEATURES}, d
            assert d["n"]["move_los"] and d["skipped"] >= 0
            _check_played(env, stats)
            if stats["prone_getup_value_matters"]:
                break
        assert stats["prone_getup_value_matters"], stats

    @pytest.mark.parametrize("board", [WOODLAND, DESERT, BF2, DOWNTOWN])
    def test_random(self, board):
        from collections import Counter
        stats = Counter()
        env = MegaMekSimEnv(config=_cfg(board=board))
        rng = np.random.default_rng(23)
        for seed in range(3):
            env.reset(seed=200 + seed)
            for _ in range(6):
                game = env._game
                if game.terminated or game.truncated or game.opp_unit.destroyed:
                    break
                rl, e, b = game.rl_unit, game.opp_unit, game.board
                if rng.random() < 0.6:
                    near = [(x, y) for x in range(b.width) for y in range(b.height)
                            if 1 <= b.hex_distance(x, y, rl.x, rl.y) <= 4
                            and not b.has_building(x, y)]
                    x, y = near[rng.integers(len(near))]
                    e.place(x, y, hex_elevation(b, x, y))
                rl.prone = bool(rng.random() < 0.5)
                e.prone = bool(rng.random() < 0.4)
                if rl.prone and rng.random() < 0.5:
                    _damage(rl, ("leg_gyro", "leg_gyro", "gyro", "hip")[rng.integers(4)])
                _check_played(env, stats)
                rl.gyro_hits = 0
                if not _random_steps(env, rng, 1):
                    break
        assert stats["moves"] and stats["getup_moves"] and stats["getup_moves_ending_prone"], stats
        if board == DESERT:
            # these seeds meet a value the failed get-up changes (finding 1's class)
            assert stats["prone_getup_value_matters"], stats


class TestReplyGhostPlayed:
    """(b) Princess prone, the RL unit moving first: for each of her candidate replies the
    reply block poses (``reply.posed``), the ghost's posture is the one the game leaves her in
    when it plays that move (six-dice, after the RL unit's move), and the block's LOS plane is
    the rule's line between the two units as the game leaves them."""

    @pytest.mark.parametrize("unit", ["Hunchback HBK-4G", "UrbanMech UM-R60"])
    def test_ghost_posture_is_the_played_move(self, unit, monkeypatch):
        from collections import Counter
        from megamek_gym.sim import reply as reply_mod
        from megamek_gym.sim.reply import predict_replies, representative_moves
        calls = []
        orig = reply_mod.posed

        def spy(g, u, move, *a, **k):
            out = orig(g, u, move, *a, **k)
            calls.append((u, move, out))
            return out
        monkeypatch.setattr(reply_mod, "posed", spy)
        stats = Counter()
        env = MegaMekSimEnv(config=_cfg(rl_unit=unit, opponent_unit=[unit],
                                        princess_reply_channels=True))
        rng = np.random.default_rng(5)
        for seed in range(40):
            env.reset(seed=seed)
            game = env._game
            if not game.rl_moves_first:
                continue
            rl, e, b = game.rl_unit, game.opp_unit, game.board
            near = [(x, y) for x in range(b.width) for y in range(b.height)
                    if 2 <= b.hex_distance(x, y, rl.x, rl.y) <= 6]
            x, y = near[rng.integers(len(near))]
            e.place(x, y, hex_elevation(b, x, y))
            e.prone = True
            if seed % 2:
                # a destroyed gyro: she cannot stand, her paths stay down. Able
                # to stand she stands: a stay ties with a stand and the stand
                # comes first in her list (T-335; none of these games kept her
                # down since)
                e.gyro_hits = 2
            vec, _ = _rebuild(env)
            moves = game._cached_rl_moves
            reps = representative_moves(moves, b, e.x, e.y)
            calls.clear()
            feats = predict_replies(game, moves)
            # posed is called per RL hex: the enemy ghost, then the RL ghost
            her = [(mv, g) for u, mv, g in calls if u is e]
            assert len(her) == len(reps)
            index = {id(m): i for i, m in enumerate(moves)}
            for ((hx, hy), rm), (mv, g) in zip(reps.items(), her):
                c = _played(game, lambda gg: gg.rl_unit, moves, index[id(rm)])
                cu = c.opp_unit
                c._execute_move(cu, [mv], 0, enemy_xy=(c.rl_unit.x, c.rl_unit.y))
                stats["ghosts"] += 1
                stats["her_prone_paths"] += bool(mv.get("prone"))
                assert (cu.x, cu.y) == (g.x, g.y)
                assert g.prone == cu.prone, (mv, g.prone, cu.prone)
                rep = feats[(hx, hy)]
                if (c.rl_unit.x, c.rl_unit.y) == (hx, hy):
                    assert rep.los == bool(firing.unit_los(c.rl_unit, cu, b, game.obs_los_table)[0])
                    stats["los_checked"] += 1
        assert stats["ghosts"] and stats["her_prone_paths"] and stats["los_checked"], stats


# (RL unit's spot, its posture, enemy's spot): Downtown's buildings (buildings port B2-B4) -- a
# unit inside a building (a floor below the roof: Java's line reads its own height, both inside
# one: the line through the building), on a roof, and the enemy inside the same building, inside
# another, on a roof or on the street
_BUILDING_CASES = [
    ("inside", False, "same"),
    ("inside", True, "same"),
    ("inside", False, "street"),
    ("inside", True, "street"),
    ("inside", False, "other"),
    ("inside", False, "roof"),
    ("roof", False, "inside"),
    ("roof", True, "street"),
    ("street", False, "inside"),
    ("street", True, "inside"),
]


def _building_spot(b, rng, kind, near=None, group=None, floor=None):
    """A hex and an elevation for *kind* on board *b*: ``inside`` a floor of a building below
    its roof (in building *group* when given), ``roof`` on a roof, ``street`` dry ground without
    a building; within 1-4 hexes of *near* when given; *floor*: that elevation inside, in a
    building tall enough to have it above the floor (0: a standing mek's top one level up is
    inside on the line's terms only below a roof at 2 or more)."""
    W, H = b.width, b.height
    hexes = [(x, y) for x in range(W) for y in range(H)
             if near is None or 1 <= b.hex_distance(x, y, *near) <= 4]
    if kind == "street":
        hexes = [h for h in hexes if not b.has_building(*h) and not b.water_depth(*h)
                 and b._bridge_cf[h[0]][h[1]] <= 0]
    else:
        hexes = [h for h in hexes if b.has_building(*h)
                 and (group is None or (b._bldg_group[h[0]][h[1]] == group) == (group >= 0))
                 and (floor is None or b._bldg_elev[h[0]][h[1]] >= floor + 2)]
    if not hexes:
        return None
    x, y = hexes[rng.integers(len(hexes))]
    if kind == "inside":
        return x, y, int(rng.integers(b._bldg_elev[x][y])) if floor is None else floor
    return x, y, hex_elevation(b, x, y)


class TestPlayedBuildings:
    """(a) on City (Downtown)'s buildings: the observation's per-move LOS / cover, the channels'
    representative values, ``has_los_current``, the fire mask and the reach planes equal
    ``firing.unit_los`` on the state each listed move leaves the RL unit in when played
    (six-dice), with the RL unit and / or the enemy inside a building (both inside one: Java's
    line through it) or on a roof."""

    @pytest.mark.parametrize("unit", ["Hunchback HBK-4G", "UrbanMech UM-R60"])
    @pytest.mark.parametrize("own,prone,enemy", _BUILDING_CASES,
                             ids=[f"{o}-{'prone' if p else 'up'}-{e}" for o, p, e in _BUILDING_CASES])
    def test_buildings(self, own, prone, enemy, unit):
        from collections import Counter
        from megamek_gym.sim.elevation import in_building
        stats = Counter()
        env = MegaMekSimEnv(config=_cfg(board=DOWNTOWN, rl_unit=unit, opponent_unit=[unit]))
        rng = np.random.default_rng(31)
        done = 0
        for trial in range(30):
            env.reset(seed=60 + trial)
            game = env._game
            b, rl, e = game.board, game.rl_unit, game.opp_unit
            s = _building_spot(b, rng, own)
            if s is None:
                continue
            rl.place(*s)
            rl.prone = prone
            grp = b._bldg_group[s[0]][s[1]]
            if enemy == "same":
                t = _building_spot(b, rng, "inside", near=s[:2], group=grp)
            elif enemy == "other":
                t = _building_spot(b, rng, "inside", near=s[:2], group=-2 - grp if grp >= 0 else None)
                if t is not None and b._bldg_group[t[0]][t[1]] == grp:
                    t = None
            else:
                t = _building_spot(b, rng, enemy, near=s[:2])
            if t is None or t[:2] == s[:2]:
                continue
            e.place(*t)
            e.prone = bool(rng.random() < 0.3)
            assert in_building(rl, b) == (own == "inside")
            assert in_building(e, b) == (enemy in ("same", "other", "inside"))
            _check_played(env, stats)
            stats["states"] += 1
            stats["both_inside"] += in_building(rl, b) and in_building(e, b)
            done += 1
            if done >= 3:
                break
        assert stats["states"] and stats["moves"] and stats["hexes"], stats

    @pytest.mark.parametrize("enemy", ["same", "street"])
    def test_tool_on_buildings(self, enemy):
        """``obs_los_gap.py``: ``rule_reading`` (switch on) finds no difference on these states,
        and the gap reading (switch off) counts as differing exactly the destination / reach
        values the switch changes (the RL unit standing inside a building: no posture rule in
        play; both inside one: Java's line through it)."""
        from megamek_gym.observation import reach_channel_base
        from megamek_gym.sim.elevation import in_building
        tool = _tool()
        env = MegaMekSimEnv(config=_cfg(board=DOWNTOWN))
        rng = np.random.default_rng(7)
        cfg = env.config
        hw = 16 * 17
        reach_base = OBS_SIZE + reach_channel_base(cfg.jump_mode, cfg.princess_reply_channels) * hw
        seen = 0
        changed = 0
        for trial in range(30):
            env.reset(seed=90 + trial)
            game = env._game
            b, rl, e = game.board, game.rl_unit, game.opp_unit
            # trials alternate a random floor and the ground floor of a tall building (both
            # units at the table's height: only the line through the building differs)
            floor = 0 if trial % 2 else None
            s = _building_spot(b, rng, "inside", floor=floor)
            rl.place(*s)
            rl.prone = False
            grp = b._bldg_group[s[0]][s[1]]
            t = (_building_spot(b, rng, "inside", near=s[:2], group=grp, floor=floor)
                 if enemy == "same" else _building_spot(b, rng, "street", near=s[:2]))
            if t is None or t[:2] == s[:2]:
                continue
            e.place(*t)
            e.prone = False
            assert in_building(e, b) == (enemy == "same")
            game.obs_los_rule = True
            vec_on, _ = _rebuild(env)
            d = tool.rule_reading(env, game, vec_on, True)
            assert d["bad"] == {f: 0 for f in tool.RULE_FEATURES}, d
            game.obs_los_rule = False
            vec_off, _ = _rebuild(env)
            m0 = game._cached_rl_moves[0]
            g = tool.decision_reading(game, (m0["dest_x"], m0["dest_y"]), reach_on=True)
            W = b.width
            dests = {(m["dest_x"], m["dest_y"]) for m in game._cached_rl_moves}
            idx = [y * W + x for x, y in dests]
            n_los = sum(vec_on[OBS_SIZE + (_ENEMY1_CH_BASE + 2) * hw + i]
                        != vec_off[OBS_SIZE + (_ENEMY1_CH_BASE + 2) * hw + i] for i in idx)
            n_frac = sum(vec_on[reach_base + 3 * hw + i] != vec_off[reach_base + 3 * hw + i] for i in idx)
            assert sum((g["diff"].get("los") or {}).values()) == n_los, (g, n_los)
            assert sum((g["reach_diff"].get("reach_frac") or {}).values()) == n_frac, (g, n_frac)
            for f, cs in list(g["diff"].items()) + list(g["reach_diff"].items()):
                assert set(cs) <= {"building"}, (f, cs)
            changed += n_los + n_frac
            seen += 1
            if seen >= 6 and changed:
                break
        assert seen and changed, (seen, changed)
