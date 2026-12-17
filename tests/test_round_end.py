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


def _unit_record(o: dict, eid: int) -> dict | None:
    return next((u for u in (o.get("units") or []) + (o.get("final_units") or [])
                 if u["id"] == eid), None)


def _java_move(m: dict) -> dict:
    """A Java legal move (with its path) as the sim's move record."""
    steps = m.get("path_steps") or []
    return {"dest_x": m["dest_x"], "dest_y": m["dest_y"], "facing": m["facing"],
            "mp_used": m["mp_used"], "hexes_moved": m["hexes_moved"],
            "success_probability": m.get("success_probability", 1.0),
            "is_jump": bool(m.get("jumping")),
            "path": tuple((st["x"], st["y"]) for st in steps),
            "backward_mask": sum(1 << n for n, st in enumerate(steps)
                                 if st["step_type"] == "BACKWARDS")}


class TestJavaDrawReplay:
    """Java's DRAW (``topup/bf2_jenner_jenner_s0_7``, round 16), played
    through the sim on Java's dice: the stored round (``draw_round``: its
    observations from the first movement turn to VICTORY) from the units as
    the round began.

    * Initiative on Java's two rolls (8 / 9): unit 1 moves first.
    * Unit 1, prone, its pilot unconscious, tries to get up three times, each
      a movement turn of its own in Java (a further turn after a fall,
      MovePathHandler.java:1084-1094); each is the move Java's records
      identify (``breach_replay.own_move``) handed to ``Game._execute_move``
      on Java's records in ``seq`` order (``breach_replay._java_dice``: the
      get-up roll, the fall's hit location and critical roll, the pilot's
      dice-less avoid roll, damage, consciousness) and compared with the unit
      in Java's next observation; the third fall's pilot hit is the sixth and
      kills the pilot. The sim plays a unit's further turns inside one call
      (``_stand_up``) and gives an unconscious pilot no get-up at all (its
      list is the stay alone, as Java without auto-wake, T-361 closed), so each turn is played as
      one call, the unit carried from turn to turn (``breach_replay._one_turn``).
    * Unit 2, asked alone, runs; its turn on pavement fails (target 6, roll
      4), it skids into depth-2 water and its centre torso and right arm,
      without rear / front armor, breach: the unit is destroyed. Its move is
      the only one of Java's 472 that replays Java's records.
    * The rest of the round (``Game._finish_round``: the movement phase's end,
      firing, physical, heat, END) rolls no die, and the game ends a DRAW in
      round 16, as Java's."""

    def _replay(self, survivor_move: int | None = None):
        import copy

        from tests.sim_validation import breach_replay as R
        from tests.sim_validation.corpus import board_for
        g = next(g for g in _fixture()["games"] if g["outcome_for_survivor"] == "DRAW")
        obs = g["draw_round"]
        assert [(o["phase"], o["active_entity_id"]) for o in obs] == [
            ("MOVEMENT", 1), ("MOVEMENT", 1), ("MOVEMENT", 1), ("MOVEMENT", 2), ("VICTORY", -1)]
        board = board_for(g["board"])
        errors: list[str] = []
        game = Game(rl_unit_name="Jenner JR7-D", opponent_unit_names="Jenner JR7-D", board=board)
        game.reset(seed=0)
        u1, u2 = (R.start_unit({"start": R.trim_unit(_unit_record(obs[0], e))}) for e in (1, 2))
        for u in (u1, u2):
            u.clear_turn_state()
        game.rl_unit, game.opp_units, game.round = u1, [u2], obs[0]["round"]
        assert u1.unconscious and u1.pilot_hits == 3 and u1.prone

        # initiative: Java's rolls, player 0 (unit 1) and player 1
        rolls = {r["player_id"]: r["roll"] for r in obs[0]["roll_log"]["initiative"]["rolls"]}
        dice = R._Dice(R._Stream([], errors, "initiative"))
        dice.push2d6(rolls[0])
        dice.push2d6(rolls[1])
        game.rng = dice
        game._roll_initiative()
        assert game.rl_moves_first is obs[0]["rl_moves_first"] is True and not dice.q

        def check(unit, java: dict, where: str):
            errors.extend(f"{where}: {e}" for e in R.compare_end(
                copy.deepcopy(unit), R.trim_unit(java), board, apply_marks=False))
            for k in ("x", "y", "facing", "prone", "destroyed"):
                if getattr(unit, k) != java[k]:
                    errors.append(f"{where}: {k}: sim {getattr(unit, k)}, Java {java[k]}")

        # unit 1: three get-up turns
        info1 = None
        for t in range(3):
            where = f"unit 1 turn {t + 1}"
            o, nxt = obs[t], obs[t + 1]
            recs = R.unit_records(nxt["roll_log"], 1)
            after = _unit_record(nxt, 1) or _unit_record(obs[-1], 1)
            mv, why = R.own_move(obs, t + 1, 1, recs, R.trim_unit(_unit_record(o, 1)),
                                 R.trim_unit(after))
            assert mv is not None and mv.get("any"), (where, why)
            stream = R._Stream(recs, errors, where)
            dice = R._Dice(stream)
            dice.unit = u1
            game.rng = dice
            with R._java_dice(stream, dice, {w["name"] for w in _unit_record(o, 1)["weapons"]}), \
                    R._one_turn(game, dice, errors, where):
                info1 = game._execute_move(u1, [dict(mv, path=tuple(map(tuple, mv["path"])))], 0)
            errors.extend(f"{where}: Java record not used: {k} {r}" for k, r in stream.q)
            errors.extend([f"{where}: Java's dice not used"] if dice.q else [])
            check(u1, after, where)
        assert u1.destroyed and u1.pilot_hits == 6

        # unit 2: the survivor's move, alone
        o = obs[3]
        assert [u["id"] for u in o["units"]] == [2]
        recs = R.unit_records(obs[4]["roll_log"], 2)
        java2 = _unit_record(obs[4], 2)
        names = {w["name"] for w in _unit_record(o, 2)["weapons"]}

        def move2(index: int, unit, errs: list[str]):
            stream = R._Stream(recs, errs, f"unit 2 move {index}")
            dice = R._Dice(stream)
            dice.unit = unit
            game.rng = dice
            targets: list = []
            orig = game._roll_psr

            def roll_psr(u, modifier=0):
                out = orig(u, modifier)
                targets.append(out)
                return out
            game._roll_psr = roll_psr
            try:
                with R._java_dice(stream, dice, names):
                    info = game._execute_move(unit, [_java_move(o["legal_moves"][index])], 0)
            finally:
                del game._roll_psr
            errs.extend(f"Java record not used: {k} {r}" for k, r in stream.q)
            errs.extend(["Java's dice not used"] if dice.q else [])
            java_psrs = [(r["passed"], r["target_number"], r["roll"]) for k, r in recs if k == "psrs"]
            if targets != java_psrs:
                errs.append(f"piloting rolls: sim {targets}, Java {java_psrs}")
            return info

        if survivor_move is None:
            # the move Java's records identify: the only one of the list
            # whose replay uses them exactly and leaves the unit as Java's
            fits = []
            for m in o["legal_moves"]:
                u, errs = copy.deepcopy(u2), []
                game.opp_units = [u]
                move2(m["index"], u, errs)
                errs += R.compare_end(copy.deepcopy(u), R.trim_unit(java2), board)
                if not errs and (u.x, u.y) == (java2["x"], java2["y"]):
                    fits.append(m["index"])
            game.opp_units = [u2]
            assert fits == [116], fits
            survivor_move = fits[0]
        errs: list[str] = []
        info2 = move2(survivor_move, u2, errs)
        errors.extend(f"unit 2: {e}" for e in errs)
        check(u2, java2, "unit 2")
        assert u2.destroyed and u2.loc_breached(Location.CT)

        # the rest of the round: no die
        game.rng = R._Dice(R._Stream([], errors, "rest of the round"))
        out = game._finish_round(info1, [info2])
        return errors, out, g

    def test_the_round_on_javas_dice(self):
        errors, out, g = self._replay()
        assert not errors, errors
        assert out["terminated"] and out["game_outcome"] == "DRAW"
        assert out["round"] == g["end"]["round"] == 16
        assert g["draw_round"][-1]["game_outcome"] == "DRAW"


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


# ---------------------------------------------------------------------------
# The policy's input at the survivor's turn, rebuilt from Java's message
# ---------------------------------------------------------------------------

def _dead_enemy_inputs(**kw):
    """Java's 85 survivor states through the checkpoint-parity rebuild: the
    rebuild from Java's message (``policy_inputs.with_destroyed_enemies``: the
    dead unit as the survivor's last observation showed it, at
    ``prev_round_enemy_*``'s hex, posture from its falls in the roll log; a
    unit never seen at its deployment, ``pristine_record``) against the sim's
    encoding of the same decision, the dead unit as it died (Java's terminal
    record of it, which the sim keeps in the enemy slot). Returns (states,
    states whose masks or lookup differ, segment -> states that differ in it,
    checked under *kw*'s observation blocks)."""
    import warnings
    from collections import Counter

    from tests.sim_validation import corpus as C
    from tests.sim_validation import policy_inputs as P
    envs: dict = {}
    n = masks = 0
    diff: Counter = Counter()
    for g in _fixture()["games"]:
        if g["board"] not in envs:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                cfg = MegaMekConfig(backend="sim", board=g["board"], max_game_rounds=40, **kw)
                envs[g["board"]] = (MegaMekSimEnv(config=cfg), cfg)
        env, cfg = envs[g["board"]]
        board = C.board_for(g["board"])
        segs = P.input_segments(cfg, env.board_width, env.board_height)
        for s in g["states"]:
            jobs = dict(P.jobs_from_corpus(s["obs"]), **s["prev"],
                        roll_log={"psrs": s["dead_rolls"].get("psrs", [])})
            if s["dead_last_seen"] is not None:
                seen = P.unit_from_corpus(s["dead_last_seen"])
            else:
                # dead before the survivor's first turn (round 1): the tool
                # knows its deployment hex and facing and its unit
                b = s["dead_before"]
                assert g["round"] == 1 and b["mp_used"] == 0, g["file"]
                seen = P.pristine_record(P.unit_name(b), b["id"], b["owner"], b["x"], b["y"],
                                         b["facing"], board)
            rebuilt = P.with_destroyed_enemies(jobs, {g["dead"]: seen})
            assert [u["id"] for u in rebuilt["units"]] == [g["survivor"], g["dead"]]
            assert rebuilt["units"][1]["destroyed"] is True
            sim = dict(jobs, units=jobs["units"]
                       + [dict(P.unit_from_corpus(s["dead_final"]), destroyed=True)])
            ga, oa = P.rebuilt_observation(rebuilt, board, cfg)
            gb, ob = P.rebuilt_observation(sim, board, cfg)
            ea, eb = P.encode(env, ga, oa), P.encode(env, gb, ob)
            n += 1
            masks += bool(P.compare_masks(ea.masks, eb.masks) or ea.lookup != eb.lookup)
            diff.update(P.compare_inputs(ea.obs, eb.obs, segs).keys())
    return n, masks, dict(diff)


#: Input segments that differ between the two (``_dead_enemy_inputs``, the
#: pilot's blocks: reach + known reply, zero fill) -> states, of 85. Each is fed
#: by an item of ``policy_inputs.DEAD_ENEMY_NOT_IN_JAVA_OBS``; the tactical
#: block and the best-range plane read the dead unit because the observation
#: falls back to the first enemy when none is alive. Engine / gyro hits: in 28
#: of the 32 / 30 states the terminal record of the destroyed unit counts every
#: engine and gyro slot (6 / 4), where the sim's dead unit keeps the hits it
#: took; the terminal record stands in for the sim's state there.
DEAD_ENEMY_DIFFERENCES = {
    "board.best_rl_range_quality": 45,
    "enemy1.armor0.armor": 7, "enemy1.armor0.internal": 1,
    "enemy1.armor1.armor": 34, "enemy1.armor1.gone": 12, "enemy1.armor1.internal": 29,
    "enemy1.armor1.rear": 18,
    "enemy1.armor2.armor": 9, "enemy1.armor2.gone": 9, "enemy1.armor2.internal": 18,
    "enemy1.armor2.rear": 10,
    "enemy1.armor3.armor": 17, "enemy1.armor3.gone": 3, "enemy1.armor3.internal": 9,
    "enemy1.armor3.rear": 3,
    "enemy1.armor4.armor": 16, "enemy1.armor4.gone": 5, "enemy1.armor4.internal": 8,
    "enemy1.armor5.armor": 16, "enemy1.armor5.gone": 2, "enemy1.armor5.internal": 4,
    "enemy1.armor6.armor": 9, "enemy1.armor6.internal": 5,
    "enemy1.armor7.armor": 15, "enemy1.armor7.gone": 2, "enemy1.armor7.internal": 4,
    "enemy1.cover": 2, "enemy1.elevation": 1,
    "enemy1.engine_hits": 32, "enemy1.gyro_hits": 30, "enemy1.sensor_hits": 2,
    "enemy1.facing0": 8, "enemy1.facing1": 9, "enemy1.facing2": 9, "enemy1.facing3": 6,
    "enemy1.facing4": 11, "enemy1.facing5": 11,
    "enemy1.heat": 16, "enemy1.prone": 3,
    "enemy1.mp_jump": 9, "enemy1.mp_run": 12, "enemy1.mp_walk": 12,
    "enemy1.weapon0.unusable": 7, "enemy1.weapon1.unusable": 3, "enemy1.weapon2.unusable": 4,
    "enemy1.weapon3.unusable": 2,
    "enemy1.x": 36, "enemy1.y": 37,
    "tac.enemy_range_quality": 34, "tac.hex_distance": 36, "tac.relative_elevation": 1,
    "tac.rl_range_quality": 30,
}


class TestDeadEnemyInput:
    """The survivor's turn of ``tools/validation/checkpoint_parity.py``'s Java
    arm: the checkpoint answers it from a rebuilt decision whose enemy slot
    holds the dead unit as far as Java's message tells it. What the message
    cannot tell (``DEAD_ENEMY_NOT_IN_JAVA_OBS``: the unit's hex, facing and
    damage after the survivor last saw it) is pinned here, segment by segment;
    every other value of the input, the masks and the move lookup are the
    sim's, bit for bit."""

    def test_only_what_java_does_not_send_differs(self):
        from fnmatch import fnmatch

        from tests.sim_validation.policy_inputs import DEAD_ENEMY_NOT_IN_JAVA_OBS
        n, masks, diff = _dead_enemy_inputs(enemy_reach_channels=True,
                                            known_reply_channels=True, known_reply_fill="zero")
        assert n == 85 and masks == 0
        pats = [p for _why, segs in DEAD_ENEMY_NOT_IN_JAVA_OBS.values() for p in segs]
        assert not [k for k in diff if not any(fnmatch(k, p) for p in pats)], diff
        assert diff == DEAD_ENEMY_DIFFERENCES

    @pytest.mark.parametrize("blocks", ["default", "kzero"])
    def test_with_the_dead_units_record_the_input_is_the_sims(self, blocks):
        """A live sim decision with the enemy destroyed in its opening move,
        exported in Java's format without the dead unit (as Java's client has
        removed it) and rebuilt with that unit's own record as the last one
        seen: the network input, masks and move lookup are the live env's, bit
        for bit (and the export with the unit, the sim arm's round trip, too)."""
        from tests.sim_validation import policy_inputs as P
        kw = ({} if blocks == "default" else
              dict(enemy_reach_channels=True, known_reply_channels=True, known_reply_fill="zero"))
        cfg = MegaMekConfig(backend="sim", rl_unit=TBT, opponent_unit=[TBT],
                            board="Map Set 6/16x17 Woodland", randomize_start=True,
                            max_game_rounds=40, **kw)
        env = MegaMekSimEnv(config=cfg)
        game = env._game
        for seed in range(60):
            game.__dict__.pop("_execute_move", None)
            _kill_on_move(game, lambda u: u is game.opp_unit)
            flat, info = env.reset(seed=seed)
            if game.opp_unit.destroyed:
                break
        else:
            raise AssertionError("no seed where the opponent moves first")
        segs = P.input_segments(cfg, env.board_width, env.board_height)
        jobs = P.export_java_obs(game, env._last_raw_obs)
        dead = next(u for u in jobs["units"] if u["destroyed"])
        java = dict(jobs, units=[u for u in jobs["units"] if not u["destroyed"]])
        for full in (jobs, P.with_destroyed_enemies(java, {dead["id"]: dead})):
            g2, od2 = P.rebuilt_observation(full, game._pristine_board, cfg)
            enc = P.encode(env, g2, od2)
            assert P.compare_inputs(flat, enc.obs, segs) == {}
            assert not P.compare_masks(info["action_mask"], enc.masks)
            assert enc.lookup == env._hex_move_lookup
