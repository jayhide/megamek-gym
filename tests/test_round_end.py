"""A unit destroyed in the movement phase does not end the game there (T-012).

Java checks victory only in the END phase (``TWPhaseEndManager`` END:
``resetEntityPhase(END)``, then ``gameManager.victory()``,
TWPhaseEndManager.java:341-367; the RL harness ends the episode on the
VICTORY phase, RLGameRunner.java:538-541). A unit destroyed or pushed off the
board in the movement phase leaves the game at the end of its move (the
server removes it from every client, MovePathHandler.java:2095-2099; a unit a
skid destroys or pushes off before its turn loses the turn,
TWGameManager.java:5329-5333, 9801-9810), and the round goes on: the units
still to move move, the movement phase's end-of-phase rolls, firing and
physical attacks (nothing left to attack for a 1v1 survivor), the heat phase
and the end phase. The game is a DRAW when the survivor is destroyed in that
rest of the round.

Java's side is pinned on the stored dual-bot corpus games
(``tests/data/round_end_games.json.gz``, built by
``tools/analysis/round_end_fixture.py`` from ``runs/java_corpus/6463b6e96d``):
when the first mover of a round is destroyed in its move, the survivor is
still asked for its move in that round, with the destroyed unit gone from its
observation, its legal moves the list without that unit, and the game ends at
the END phase of the same round. The sim's side: the same structure on
constructed endings (a unit marked destroyed by its own move, an opponent's
move, the movement phase's end), one ending by the rules (a fall), and the
env on a decision whose enemy is destroyed.
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from megamek_gym.config import MegaMekConfig
from megamek_gym.sim.env import MegaMekSimEnv
from megamek_gym.sim.game import Game
from megamek_gym.sim.movement import enumerate_moves
from megamek_gym.sim.unit import Location

DATA = Path(__file__).parent / "data" / "round_end_games.json.gz"
TBT = "Trebuchet TBT-5S"
HBK = "Hunchback HBK-4G"
RL_FIRST_SEED = 2       # the RL side loses round-1 initiative (test_get_up_roll.py)


def _game(unit=TBT, n_opp=1, rl_start=(8, 8), opp_starts=((8, 12),)):
    names = unit if n_opp == 1 else [unit] * n_opp
    return Game(rl_unit_name=unit, opponent_unit_names=names,
                rl_start=rl_start, opp_starts=opp_starts)


def _kill_on_move(game: Game, mover, victim=None) -> list:
    """After *mover*'s move (a predicate on the unit) mark *victim* (default:
    the mover) destroyed, as a fall or a breach would. Returns the list of
    units that moved, in order."""
    orig = game._execute_move
    moved: list = []

    def execute(unit, moves, action, enemy_xy=None):
        info = orig(unit, moves, action, enemy_xy)
        moved.append(unit)
        if mover(unit):
            (victim(game) if victim is not None else unit).destroyed = True
        return info
    game._execute_move = execute
    return moved


def _seed_where(rl_first: bool, unit=TBT) -> int:
    for seed in range(200):
        g = _game(unit)
        g.reset(seed=seed)
        if g.rl_moves_first == rl_first and g.round == 1:
            return seed
    raise AssertionError("no such seed")


class _LowRng:
    """Every die its lowest face, every choice its first item."""
    def randint(self, a, b):
        return a

    def choice(self, items):
        return items[0]

    def random(self):
        return 0.0


# ---------------------------------------------------------------------------
# Java's record (no JVM)
# ---------------------------------------------------------------------------

def _fixture() -> dict:
    with gzip.open(DATA, "rt") as f:
        return json.load(f)


KNOWN_LIST_DIFFERENCES = (
    "skid/bf2_locust_3.json.gz", "topup/bf2_jenner_jenner_s0_7.json.gz",
    "topup/bf2_locust_locust_s0_5.json.gz", "topup/bf2_locust_locust_s0_6.json.gz",
    "topup/bf2_preta_preta_s1_3.json.gz", "topup/bf2_preta_preta_s1_6.json.gz",
    "topup/bf2_treb_treb_s1_2.json.gz", "topup/desert_treb_urbie_s5_3.json.gz",
    "topup/grass_preta_preta_s0_4.json.gz", "topup/grass_treb_treb_s0_5.json.gz",
)


class TestJavaRecord:
    """The stored dual-bot games (megamek 6463b6e96d) whose first mover of a
    round was destroyed in its own move (a fall, a breach, pushed off)."""

    def test_survivor_is_asked_and_the_round_ends_at_its_end_phase(self):
        fx = _fixture()
        games = fx["games"]
        assert len(games) == fx["meta"]["games"] >= 60
        for g in games:
            dead, survivor, rnd = g["dead"], g["survivor"], g["round"]
            # the round's movement turns: the dead unit's (it moved first),
            # then the survivor's, every one of them after the death
            assert g["asked"][0] == dead, g["file"]
            after = g["asked"][g["asked"].index(survivor):]
            assert after and set(after) == {survivor}, g["file"]
            # the destroyed unit is gone from the survivor's observation
            for s in g["states"]:
                assert [u["id"] for u in s["obs"]["units"]] == [survivor], g["file"]
                assert s["obs"]["round"] == rnd and s["obs"]["moves"]["x"], g["file"]
            # and the game ends at the END phase of that round
            assert g["end"] == {"round": rnd, "phase": "VICTORY"}, g["file"]
            # a WIN for the survivor, or a DRAW when the rest of the round
            # destroyed it too
            survivor_gone = g["final"][str(survivor)]["destroyed"]
            assert g["outcome_for_survivor"] == ("DRAW" if survivor_gone else "WIN"), g["file"]
        # one such DRAW: Jenner mirror, BattleForce 2, round 16: the first
        # mover's pilot dies in two failed get-up falls; the survivor, asked
        # alone, runs on pavement, skids into the water and its center torso
        # breaches (the sim scored this a WIN for the survivor before T-012)
        draws = [g["file"] for g in games if g["outcome_for_survivor"] == "DRAW"]
        assert draws == ["topup/bf2_jenner_jenner_s0_7.json.gz"]

    def test_destroyed_enemy_does_not_change_the_legal_moves(self):
        """The survivor's legal-move list: Java's (the destroyed unit removed
        from its client) against the sim's with the destroyed unit on the
        board where it stood when the round began, flagged ``destroyed`` (as
        the sim keeps it), and the sim's with no enemy: the two sim lists are
        the same list, and the comparison with Java's is the same."""
        from tests.sim_validation import corpus as C
        fx = _fixture()
        n = 0
        differ = []
        for g in fx["games"]:
            board = C.board_for(g["board"])
            for s in g["states"]:
                dead = C.rebuild_unit(s["dead_before"])
                dead.destroyed = True

                def with_dead(me, b, enemies, dead=dead):
                    return enumerate_moves(me, b, [dead])
                a = C.compare_moves(s["obs"], board, with_dead)
                b = C.compare_moves(s["obs"], board)
                if "skip" in b:
                    assert a == b
                    continue
                assert a == b, g["file"]
                n += 1
                if a["sim_only"] or a["java_only"]:
                    differ.append(g["file"])
        # 80 states (5 more are continued turns, which the comparator skips);
        # 70 are Java's list exactly. The other ten differ by the corpus's
        # known classes, with or without the destroyed unit (variants Java's
        # pre-filter refuses as "cascade", another variant of the same end
        # state, a different path to one), none at the destroyed unit's hex
        assert n == 80
        assert sorted(differ) == sorted(KNOWN_LIST_DIFFERENCES)


# ---------------------------------------------------------------------------
# The sim: constructed endings
# ---------------------------------------------------------------------------

class TestRlFirstMoverDestroyed:
    def test_opponent_still_moves_and_the_round_is_played_out(self):
        game = _game()
        game.reset(seed=RL_FIRST_SEED)
        assert game.rl_moves_first
        moved = _kill_on_move(game, lambda u: u is game.rl_unit)
        obs = game.step(0)
        assert obs["terminated"] and obs["game_outcome"] == "LOSS"
        assert moved == [game.rl_unit, game.opp_unit]
        entry = game.round_log[-1]
        assert entry["round"] == 1 == obs["round"]
        assert entry["opp_movements"][0] is not None
        assert set(entry["phase_snapshots"]) == {"post_movement", "post_firing",
                                                 "post_physical", "post_heat"}
        # nothing fired: no firing report for the step
        assert "firing_report" not in obs and entry["rl_firing"] == {}

    def test_every_opponent_moves(self):
        """1 vs 2: both opponents still move after the RL unit is destroyed
        (the sim ended the phase after the first before T-012)."""
        game = _game(n_opp=2, opp_starts=((6, 13), (10, 13)))
        game.reset(seed=RL_FIRST_SEED)
        assert game.rl_moves_first
        moved = _kill_on_move(game, lambda u: u is game.rl_unit)
        obs = game.step(0)
        assert obs["terminated"] and obs["game_outcome"] == "LOSS"
        assert moved[0] is game.rl_unit
        assert sorted(u.entity_id for u in moved[1:]) == [o.entity_id for o in game.opp_units]
        assert all(m is not None for m in game.round_log[-1]["opp_movements"])

    def test_survivor_destroyed_later_in_the_round_is_a_draw(self):
        """The survivor's heat phase (an ammunition explosion at 19+ heat,
        every die its lowest face) destroys it too: a DRAW, where the sim
        scored a LOSS at the RL unit's move before T-012."""
        game = _game()
        game.reset(seed=RL_FIRST_SEED)
        game.opp_unit.heat = 40
        _kill_on_move(game, lambda u: u is game.rl_unit)
        game.rng = _LowRng()
        obs = game.step(0)
        assert obs["terminated"] and obs["game_outcome"] == "DRAW"
        assert game.opp_unit.destroyed
        assert any(e.get("type") == "ammo_explosion"
                   for e in game.round_log[-1]["heat_events"])


class TestRlSecondMoverDestroyed:
    def test_its_own_move_then_the_rest_of_the_round(self):
        seed = _seed_where(rl_first=False)
        game = _game()
        game.reset(seed=seed)
        assert not game.rl_moves_first
        _kill_on_move(game, lambda u: u is game.rl_unit)
        obs = game.step(0)
        assert obs["terminated"] and obs["game_outcome"] == "LOSS"
        assert "post_heat" in game.round_log[-1]["phase_snapshots"]


class TestOpponentDestroyedInItsOpeningMove:
    """The opponent moves first and is destroyed in its move: Java asks the
    RL bot for its move all the same (TestJavaRecord), so ``reset`` /
    ``step`` return a decision, not the end of the game."""

    def _game(self):
        seed = _seed_where(rl_first=False)
        game = _game()
        moved = _kill_on_move(game, lambda u: u is game.opp_unit)
        obs = game.reset(seed=seed)
        return game, obs, moved

    def test_the_rl_unit_is_asked(self):
        game, obs, moved = self._game()
        assert moved == [game.opp_unit] and game.opp_unit.destroyed
        assert not obs["terminated"] and obs["phase"] == "MOVEMENT"
        assert obs["legal_moves"] and obs["round"] == 1
        # the destroyed enemy stays in the observation, flagged
        assert obs["units"][1]["destroyed"] is True
        # and blocks nothing: the list of a board with no enemy
        bare = enumerate_moves(game.rl_unit, game.board, [])
        key = [(m["dest_x"], m["dest_y"], m["facing"], m["mp_used"]) for m in bare]
        assert [(m["dest_x"], m["dest_y"], m["facing"], m["mp_used"])
                for m in obs["legal_moves"]] == key
        assert not obs["has_los_current"]
        assert not any(m["has_los"] for m in obs["legal_moves"])

    def test_the_step_ends_the_game_at_the_end_of_the_round(self):
        game, obs, moved = self._game()
        out = game.step(0)
        assert out["terminated"] and out["game_outcome"] == "WIN" and out["round"] == 1
        assert moved == [game.opp_unit, game.rl_unit]
        entry = game.round_log[-1]
        assert entry["round"] == 1 and entry["rl_movement"] is not None
        assert "post_heat" in entry["phase_snapshots"]


class TestOpeningMoveDestroysTheRlUnit:
    def test_round_played_out_without_an_rl_turn(self):
        seed = _seed_where(rl_first=False)
        game = _game()
        moved = _kill_on_move(game, lambda u: u is game.opp_unit,
                              victim=lambda g: g.rl_unit)
        obs = game.reset(seed=seed)
        assert obs["terminated"] and obs["game_outcome"] == "LOSS" and obs["round"] == 1
        assert moved == [game.opp_unit]
        entry = game.round_log[-1]
        assert entry["rl_movement"] is None and "post_heat" in entry["phase_snapshots"]


class TestMovementEndDestroys:
    def test_end_of_phase_roll_kill_plays_the_round_out(self):
        game = _game()
        game.reset(seed=RL_FIRST_SEED)
        orig = game._resolve_movement_end

        def end(*a):
            orig(*a)
            game.opp_unit.destroyed = True
        game._resolve_movement_end = end
        obs = game.step(0)
        assert obs["terminated"] and obs["game_outcome"] == "WIN"
        entry = game.round_log[-1]
        assert set(entry["phase_snapshots"]) == {"post_movement", "post_firing",
                                                 "post_physical", "post_heat"}
        assert entry["rl_firing"] == {} and "firing_report" not in obs


class TestByTheRules:
    def test_a_fatal_fall_then_the_survivors_heat(self):
        """No constructed kill: the RL unit (moving first) is prone with a
        bare center torso and one point of structure; its get-up roll fails
        (every die its lowest face), the fall hits the center torso and
        destroys it. The opponent still moves, and at 40 heat its ammunition
        explodes in the heat phase: a DRAW (the sim scored a LOSS at the fall
        before T-012)."""
        game = _game(HBK)
        game.reset(seed=RL_FIRST_SEED)
        rl, opp = game.rl_unit, game.opp_unit
        rl.prone = True
        rl.armor[Location.CT][0] = 0
        rl.armor[Location.CT][1] = 0
        rl.armor[Location.CT][2] = 1
        obs = game._build_observation()
        get_up = next(i for i, m in enumerate(obs["legal_moves"])
                      if m["mp_used"] > 0 and not m.get("prone", False))
        opp.heat = 40
        game.rng = _LowRng()
        out = game.step(get_up)
        assert rl.destroyed
        entry = game.round_log[-1]
        assert entry["opp_movements"][0] is not None
        assert out["terminated"] and out["game_outcome"] == "DRAW" and opp.destroyed


# ---------------------------------------------------------------------------
# The env: a decision with the enemy destroyed
# ---------------------------------------------------------------------------

ENV_KW = [
    {},
    {"enemy_reach_channels": True},
    {"enemy_reach_channels": True, "known_reply_channels": True},
    {"princess_reply_channels": True},
    {"obs_los_rule": True},
    {"contact_counter_channel": True, "no_contact_cost": 0.01, "no_contact_grace": 2},
]


@pytest.mark.parametrize("kw", ENV_KW, ids=lambda kw: ",".join(kw) or "default")
def test_env_decision_with_the_enemy_destroyed(kw):
    """The env's observation, masks and step on the extra decision: the
    opponent is destroyed in its opening move, the agent still chooses a move
    (any legal one), and the next step ends the episode as a WIN."""
    cfg = MegaMekConfig(backend="sim", rl_unit=TBT, opponent_unit=[TBT],
                        board="Map Set 6/16x17 Woodland", randomize_start=True,
                        max_game_rounds=40, **kw)
    env = MegaMekSimEnv(config=cfg)
    game = env._game
    for seed in range(60):
        game.__dict__.pop("_execute_move", None)
        _kill_on_move(game, lambda u: u is game.opp_unit)
        flat, _ = env.reset(seed=seed)
        if game.opp_unit.destroyed:
            break
    else:
        raise AssertionError("no seed where the opponent moves first")
    assert not game.terminated and game.round == 1
    assert np.all(np.isfinite(flat))
    masks = env.action_masks()
    assert masks["dest_mask"].any()
    h = int(np.flatnonzero(masks["dest_mask"])[0])
    f = int(np.flatnonzero(masks["facing_mask"][h])[0])
    flat2, reward, term, trunc, info = env.step(np.array([h, f]))
    assert term and not trunc and info["game_outcome"] == 1
    assert np.all(np.isfinite(flat2)) and np.isfinite(reward)
