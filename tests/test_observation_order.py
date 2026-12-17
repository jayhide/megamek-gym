"""The sim asks for the RL move after the opponents', when they move first
(docs/experiments/2026-11-25-observation-order.md; Java pin:
tests/test_val_decision_state.py).  No JVM.

Covers: the decision-time observation of a round the RL unit moves second
(enemy state, legal moves, per-move LOS), the unchanged order of a round it
moves first, the round log and its phase snapshots, ``round_end`` and the
reward view built from it, a game the opponents' move ends before the RL
decision (in ``step`` and in ``reset``), ``Game.clone``, two opponents, and
the reach / reply blocks reading the enemy's hex as final.
"""

from __future__ import annotations

import random

import numpy as np
import pytest

from megamek_gym.config import MegaMekConfig
from megamek_gym.reward import build_composite_reward
from megamek_gym.sim.env import MegaMekSimEnv
from megamek_gym.sim.game import Game
from megamek_gym.sim.movement import enumerate_moves

TBT = "Trebuchet TBT-5S"
LCT = "Locust LCT-1V"
MOVE_KEYS = ("dest_x", "dest_y", "facing", "mp_used")


def _key(m):
    return tuple(m[k] for k in MOVE_KEYS) + (bool(m.get("is_jump")),)


def _play(game, seed, pick):
    """Play one game; yield (observation, round, moved first, log entry of
    that round or None, next observation) per decision."""
    obs = game.reset(seed=seed)
    while not (obs.get("terminated") or obs.get("truncated")):
        rnd, first = game.round, game.rl_moves_first
        nxt = game.step(pick(obs))
        entry = next((e for e in game.round_log[-2:] if e["round"] == rnd), None)
        yield obs, rnd, first, entry, nxt
        obs = nxt


def _random_picker(seed):
    rng = random.Random(seed)
    return lambda obs: rng.randrange(len(obs["legal_moves"]))


class TestDecisionState:
    @pytest.mark.parametrize("unit", [TBT, LCT, "Jenner JR7-D"])
    def test_second_mover_sees_the_enemys_finished_move(self, unit):
        """In a round the opponents move first, the observation is the state
        the RL unit moves in: the enemy stands where the round's
        post-movement snapshot has it, carries this round's MP used and hexes
        moved, and the legal moves and their per-move LOS are worked out
        around that hex."""
        game = Game(rl_unit_name=unit, opponent_unit_names=unit, max_rounds=25)
        n_second = n_moved = n_first = n_still = 0
        for seed in range(10):
            last_hex = None
            for obs, rnd, first, entry, _ in _play(game, seed, _random_picker(seed)):
                enemy = obs["units"][1]
                assert obs["rl_moves_first"] == first
                snaps = entry["phase_snapshots"]
                if first:
                    n_first += 1
                    assert enemy["mp_used"] == 0 and enemy["delta_distance"] == 0
                    assert "round_end" not in obs
                    if last_hex is not None:
                        assert (enemy["x"], enemy["y"]) == last_hex
                else:
                    n_second += 1
                    move = entry["opp_movements"][0]
                    if move is None:
                        # a shut-down opponent has no move (the movement phase
                        # skips it): it is where it was, with nothing moved
                        assert (enemy["x"], enemy["y"]) == last_hex
                        assert enemy["mp_used"] == 0 and enemy["delta_distance"] == 0
                        n_still += 1
                    else:
                        assert (enemy["x"], enemy["y"]) == tuple(move["to_pos"])
                        assert (enemy["facing"] == move["facing"]
                                and enemy["prone"] == move["prone"])
                        if last_hex is not None:
                            assert tuple(move["from_pos"]) == last_hex
                            n_moved += (enemy["x"], enemy["y"]) != last_hex
                    if "post_movement" in snaps:
                        after = snaps["post_movement"][1]
                        for f in ("x", "y", "facing", "prone", "mp_used", "delta_distance"):
                            assert enemy[f] == after[f], (seed, rnd, f)
                    # an enemy destroyed in its own move (a fall; the round is
                    # played out since T-012: Locust seed 3 round 18 since
                    # T-934's dice) is seen from no hex (Game._build_observation)
                    for m in obs["legal_moves"]:
                        assert (m["dest_x"], m["dest_y"]) != (enemy["x"], enemy["y"])
                        assert m["has_los"] == (not enemy["destroyed"] and game.los_table.has_los(
                            m["dest_x"], m["dest_y"], enemy["x"], enemy["y"]))
                if "post_movement" in snaps:
                    after = snaps["post_movement"][1]
                    last_hex = (after["x"], after["y"])
        assert n_first >= 20 and n_second >= 20 and n_moved >= 15

    def test_legal_moves_are_enumerated_after_the_enemys_move(self):
        game = Game(rl_unit_name=TBT, opponent_unit_names=TBT)
        n = 0
        for seed in range(6):
            obs = game.reset(seed=seed)
            for _ in range(6):
                if obs.get("terminated") or obs.get("truncated"):
                    break
                fresh = enumerate_moves(game.rl_unit, game.board, game.opp_units)
                assert [_key(m) for m in obs["legal_moves"]] == [_key(m) for m in fresh]
                n += not game.rl_moves_first
                obs = game.step(len(obs["legal_moves"]) // 2)
        assert n >= 8

    def test_the_chosen_move_is_made_as_chosen(self):
        """The destination the agent picked is where the RL unit ends (unless
        it falls): no stale destination the enemy has since entered."""
        game = Game(rl_unit_name=TBT, opponent_unit_names=TBT, max_rounds=25)
        n = 0
        for seed in range(12):
            rng = random.Random(seed)
            obs = game.reset(seed=seed)
            while not (obs.get("terminated") or obs.get("truncated")):
                rnd = game.round
                m = obs["legal_moves"][rng.randrange(len(obs["legal_moves"]))]
                obs = game.step(m["index"])
                info = next(e for e in game.round_log[-2:] if e["round"] == rnd)["rl_movement"]
                if not info["fell"]:
                    assert tuple(info["to_pos"]) == (m["dest_x"], m["dest_y"])
                    assert info["facing"] == m["facing"]
                    n += 1
        assert n >= 40

    def test_two_opponents_have_both_moved(self):
        game = Game(rl_unit_name="Hunchback HBK-4G", opponent_unit_names=[LCT, LCT],
                    opp_starts=[(1, 15), (5, 15)], max_rounds=12)
        n = 0
        for seed in range(6):
            for obs, rnd, first, entry, _ in _play(game, seed, lambda o: 0):
                if first:
                    assert all(u["mp_used"] == 0 for u in obs["units"][1:])
                    continue
                for u, move in zip(obs["units"][1:], entry["opp_movements"]):
                    if move is not None:
                        assert (u["x"], u["y"], u["facing"]) == (*move["to_pos"], move["facing"])
                n += sum(m is not None and m["to_pos"] != m["from_pos"]
                         for m in entry["opp_movements"]) == 2
        assert n >= 5

    def test_deploy_hexes_survive_the_first_move(self):
        game = Game(rl_unit_name=LCT, opponent_unit_names=LCT)
        moved = 0
        for seed in range(10):
            game.reset(seed=seed)
            assert game.deploy_hexes == [(14, 1), (1, 15)]
            assert (game.rl_unit.x, game.rl_unit.y) == (14, 1)
            if not game.rl_moves_first:
                moved += (game.opp_unit.x, game.opp_unit.y) != (1, 15)
        assert moved >= 2


class TestRoundLog:
    def test_one_entry_per_round_in_order(self):
        game = Game(rl_unit_name=TBT, opponent_unit_names=TBT, max_rounds=20)
        for seed in range(5):
            list(_play(game, seed, _random_picker(seed)))
            assert [e["round"] for e in game.round_log] == list(range(1, len(game.round_log) + 1))
            for e in game.round_log:
                if e["rl_movement"] is None:
                    continue
                # no opponent movement when the game ended in the RL unit's
                # move (it died of its own fall, getting up)
                opp = e["opp_movements"][0] if e["opp_movements"] else None
                first, second = ((e["rl_movement"], opp) if e["rl_moves_first"]
                                 else (opp, e["rl_movement"]))
                # the second mover never ends on the first mover's hex
                if first and second:
                    assert tuple(first["to_pos"]) != tuple(second["to_pos"])

    def test_a_forced_order_after_the_observation_still_plays(self):
        """Tests and tools that set ``rl_moves_first`` by hand: the opponents
        move exactly once in the round either way."""
        for forced in (True, False):
            game = Game(rl_unit_name=TBT, opponent_unit_names=TBT)
            for seed in range(4):
                game.reset(seed=seed)
                calls = []
                orig = game._move_all_opponents
                game._move_all_opponents = lambda rl_has_moved: calls.append(1) or orig(rl_has_moved)
                premoved = game._opp_moved
                game.rl_moves_first = forced
                game.step(0)
                # the next round's opening move, if the opponents won that roll's loss
                opening = int(game._opp_moved)
                assert len(calls) == (0 if premoved else 1) + opening
                del game._move_all_opponents


class TestTerminalBeforeTheDecision:
    """The opponents' opening move destroys the RL unit (constructed: a skid
    into it, pushed off the board): Java takes its turn away
    (TWGameManager.java:5329-5333, 9801-9810) and the round is played out
    without it, so the step that closed the previous round (or ``reset``)
    returns the terminal observation. An opponent destroyed in its own opening
    move is the other case: the RL unit is still asked (T-012,
    tests/test_round_end.py)."""

    @staticmethod
    def _killing_opening_move(game, from_round, los_before=None, victim="rl"):
        """The opponents' opening move from *from_round* on destroys *victim*
        ("rl": the RL unit; "opp": the opponent itself); the line of sight
        from the RL unit before that move goes to *los_before*."""
        orig = game._move_all_opponents

        def move(rl_has_moved):
            if not rl_has_moved and game.round >= from_round and los_before is not None:
                rl, opp = game.rl_unit, game.opp_unit
                los_before.append(game.los_table.has_los(rl.x, rl.y, opp.x, opp.y))
            infos = orig(rl_has_moved)
            if not rl_has_moved and game.round >= from_round:
                (game.rl_unit if victim == "rl" else game.opp_unit).destroyed = True
            return infos
        game._move_all_opponents = move

    def test_step_returns_the_terminal_observation(self):
        """The opponent's move destroys the RL unit before it is asked: the
        step that closed the previous round is the last one, and the round
        is played out to its END check without an RL move."""
        game = Game(rl_unit_name=TBT, opponent_unit_names=TBT)
        los_before: list = []
        self._killing_opening_move(game, 2, los_before)
        seed = next(s for s in range(50) if game.reset(seed=s) and game.rl_moves_first)
        obs = game.reset(seed=seed)
        los_before.clear()
        steps = 0
        while not obs.get("terminated"):
            assert steps < 40
            obs = game.step(0)
            steps += 1
        assert obs["game_outcome"] == "LOSS" and obs["legal_moves"] == []
        # the terminal round_end holds the line of sight only (the reward's;
        # test_terminal_reward.py), not units: the one the closed round ended
        # with, before the opponent's fatal move (its own field stays False)
        assert len(los_before) == 1
        assert obs["round_end"] == {"has_los_current": los_before[0],
                                    "has_los_current_per_enemy": [los_before[0]]}
        assert obs["has_los_current"] is False
        last = game.round_log[-1]
        assert last["round"] == game.round and last["rl_movement"] is None
        assert last["opp_movements"][0] is not None
        assert set(last["phase_snapshots"]) == {"post_movement", "post_firing",
                                                "post_physical", "post_heat"}
        assert not game._opp_moved and game._pending_opp_move_infos == []
        # a further step is a no-op terminal observation
        assert game.step(0)["terminated"] and len(game.round_log) == last["round"]

    def test_opponent_destroyed_in_its_opening_move_leaves_the_decision(self):
        game = Game(rl_unit_name=TBT, opponent_unit_names=TBT)
        self._killing_opening_move(game, 2, victim="opp")
        seed = next(s for s in range(50) if game.reset(seed=s) and game.rl_moves_first)
        obs = game.reset(seed=seed)
        steps = 0
        while not game.opp_unit.destroyed:
            assert steps < 40 and not obs.get("terminated")
            obs = game.step(0)
            steps += 1
        rnd = game.round
        assert not obs["terminated"] and obs["legal_moves"] and obs["units"][1]["destroyed"]
        obs = game.step(0)
        assert obs["terminated"] and obs["game_outcome"] == "WIN" and obs["round"] == rnd
        assert game.round_log[-1]["rl_movement"] is not None

    def test_env_pays_the_terminal_reward_on_that_step(self):
        cfg = MegaMekConfig(backend="sim", max_game_rounds=30)
        env = MegaMekSimEnv(config=cfg)
        self._killing_opening_move(env._game, 2, victim="opp")
        seed = next(s for s in range(50) if env.reset(seed=s) and env._game.rl_moves_first)
        env.reset(seed=seed)
        done, n = False, 0
        before: dict = {}
        while not done:
            mask = env.action_masks()["dest_mask"]
            _, reward, term, trunc, info = env.step(np.array([np.flatnonzero(mask)[0], 0]))
            done = term or trunc
            n += 1
            if not done:
                before = dict(info["reward_components"])
        assert term and info["game_outcome"] == 1 and info["reward_components"]["WinLossReward"] == 1.0
        # the step's reward holds the win: the components (running totals) grow
        # by this step's reward, the win's 1.0 included (whatever the last
        # volley cost: the merged fire control's Princess hits on that step)
        comps = info["reward_components"]
        assert reward == pytest.approx(sum(comps.values()) - sum(before.values()))
        assert comps["WinLossReward"] - before.get("WinLossReward", 0.0) == 1.0
        assert info["aux_valid"] in (0, 1)
        env.close()

    def test_reset_can_end_the_game(self):
        game = Game(rl_unit_name=TBT, opponent_unit_names=TBT)
        self._killing_opening_move(game, 1)
        seed = next(s for s in range(50)
                    if (game.reset(seed=s) or True) and not game.rl_moves_first)
        obs = game.reset(seed=seed)
        assert obs["terminated"] and obs["game_outcome"] == "LOSS"
        assert len(game.round_log) == 1 and game.round_log[0]["rl_movement"] is None
        assert "post_heat" in game.round_log[0]["phase_snapshots"]


class TestRewardView:
    def test_round_end_is_the_state_before_the_opponents_move(self):
        game = Game(rl_unit_name=TBT, opponent_unit_names=TBT, max_rounds=25)
        n = n_terminal = 0
        for seed in range(14):
            for obs, rnd, first, entry, nxt in _play(game, seed, _random_picker(seed)):
                if nxt.get("terminated") or nxt.get("truncated"):
                    # the line of sight the game ended with (a round closed by
                    # the opponents' fatal opening move: the closed round's)
                    last = game.round_log[-1]
                    units = (nxt["units"] if last["rl_movement"] is not None
                             else game.round_log[-2]["phase_snapshots"]["post_heat"])
                    rl, opps = units[0], units[1:]
                    per = [not o["destroyed"] and rl["x"] >= 0
                           and game.los_table.has_los(rl["x"], rl["y"], o["x"], o["y"])
                           for o in opps]
                    assert nxt["round_end"] == {"has_los_current": any(per),
                                                "has_los_current_per_enemy": per}
                    n_terminal += 1
                    continue
                end = nxt.get("round_end")
                if game.rl_moves_first:
                    assert end is None
                    continue
                n += 1
                closed = entry["phase_snapshots"]["post_heat"]
                for u, c in zip(end["units"], closed):
                    for f in ("x", "y", "facing", "prone", "heat", "armor", "destroyed"):
                        assert u[f] == c[f], (seed, rnd, f)
                    assert u["mp_used"] == 0 and u["delta_distance"] == 0
                rl, opp = end["units"]
                assert end["has_los_current"] == game.los_table.has_los(
                    rl["x"], rl["y"], opp["x"], opp["y"])
                assert end["has_los_current_per_enemy"] == [end["has_los_current"]]
                view = MegaMekSimEnv._reward_view(nxt)
                assert view["units"] is end["units"] and view["legal_moves"] is nxt["legal_moves"]
                assert view["prev_round_enemy_x"] == nxt["prev_round_enemy_x"]
        assert n >= 20 and n_terminal == 14

    def test_step_reward_does_not_depend_on_who_moves_first_next_round(self):
        """A step is paid for its own round: from one state, the same action
        gives the same reward whether or not the opponent then opens the next
        round with its move."""
        cfg = MegaMekConfig(backend="sim", max_game_rounds=30,
                            rl_unit=LCT, opponent_unit=[LCT])
        envs = [MegaMekSimEnv(config=cfg) for _ in range(2)]
        n = n_opened = 0
        for seed in range(16):
            rng = np.random.default_rng(seed)
            done = False
            for e in envs:
                e.reset(seed=seed)
            for _ in range(seed % 5):                    # a common prefix
                mask = np.flatnonzero(envs[0].action_masks()["dest_mask"])
                action = np.array([rng.choice(mask), 0])
                outs = [e.step(action) for e in envs]
                done = outs[0][2] or outs[0][3]
                if done:
                    break
            if done:
                continue
            for e, opens in zip(envs, (False, True)):   # the next roll, forced apart
                def roll(g=e._game, opens=opens):
                    g.rl_moves_first = not opens
                    g._last_initiative = {"rl_roll": 0, "opp_roll": 0}
                e._game._roll_initiative = roll
            mask = np.flatnonzero(envs[0].action_masks()["dest_mask"])
            action = np.array([rng.choice(mask), 0])
            (_, r_a, term_a, trunc_a, _), (_, r_b, term_b, trunc_b, _) = [e.step(action) for e in envs]
            for e in envs:
                del e._game._roll_initiative
            if term_a or trunc_a or term_b or trunc_b:
                continue
            assert r_a == r_b, (seed, r_a, r_b)
            n += 1
            n_opened += "round_end" in envs[1]._last_raw_obs and "round_end" not in envs[0]._last_raw_obs
        assert n >= 10 and n_opened == n
        for e in envs:
            e.close()

    def test_env_rewards_are_the_reward_function_on_round_end_states(self):
        """Every step's reward equals a fresh reward function fed the
        end-of-round views in sequence."""
        cfg = MegaMekConfig(backend="sim", max_game_rounds=30)
        env = MegaMekSimEnv(config=cfg)
        ref = build_composite_reward(cfg)
        rng = np.random.default_rng(0)
        for seed in range(4):
            env.reset(seed=seed)
            ref.reset()
            ref.set_rl_owner(env._rl_owner)
            prev = MegaMekSimEnv._reward_view(env._last_raw_obs)
            done = False
            while not done:
                mask = env.action_masks()["dest_mask"]
                _, reward, term, trunc, _ = env.step(np.array([rng.choice(np.flatnonzero(mask)), 0]))
                done = term or trunc
                view = MegaMekSimEnv._reward_view(env._last_raw_obs)
                assert reward == ref.compute(prev, view, term, board=env._game.board)
                prev = view
        env.close()


class TestClone:
    def test_clone_at_a_second_mover_observation_replays_the_live_game(self):
        game = Game(rl_unit_name=TBT, opponent_unit_names=TBT)
        n = 0
        for seed in range(12):
            obs = game.reset(seed=seed)
            for _ in range(3):
                if obs.get("terminated") or game.rl_moves_first:
                    obs = game.step(0)
                    continue
                clone = game.clone(seed=99)
                assert clone._opp_moved and clone._pending_opp_move_infos == game._pending_opp_move_infos
                assert clone._pending_opp_move_infos is not game._pending_opp_move_infos
                moves_before = [o.x for o in game.opp_units], game.rl_unit.x
                game.rng = random.Random(99)
                action = len(obs["legal_moves"]) // 3
                a, b = clone.step(action), game.step(action)
                assert a["units"] == b["units"] and a["rl_moves_first"] == b["rl_moves_first"]
                assert clone.round_log[-1]["opp_movements"] == game.round_log[-1]["opp_movements"]
                assert clone.round_log[-1]["opp_movements"][0] is not None
                assert moves_before is not None
                n += 1
                obs = b
        assert n >= 5


class TestBlocks:
    def test_reach_and_reply_read_the_enemys_hex_as_final_and_it_is(self):
        """Moves-second rounds: the reach mask is the enemy's hex, the reply
        is that hex, and the enemy fires from it."""
        from megamek_gym.observation import OBS_SIZE, reach_channel_base
        from megamek_gym.sim.reply import predict_replies
        cfg = MegaMekConfig(backend="sim", max_game_rounds=30,
                            enemy_reach_channels=True, rl_unit="Preta C-PRT-O Invictus",
                            opponent_unit=["Hunchback HBK-4G"])
        env = MegaMekSimEnv(config=cfg)
        W, H = env.board_width, env.board_height
        rng = np.random.default_rng(1)
        n = n_fired = 0
        for seed in range(5):
            obs, _ = env.reset(seed=seed)
            done = False
            while not done:
                game = env._game
                first, rnd = game.rl_moves_first, game.round
                opp = game.opp_unit
                seen = (opp.x, opp.y)
                mask = obs[OBS_SIZE:].reshape(-1, H, W)[reach_channel_base("heuristic")] > 0
                replies = predict_replies(game, game._cached_rl_moves) if not first else {}
                m = env.action_masks()["dest_mask"]
                obs, _, term, trunc, _ = env.step(np.array([rng.choice(np.flatnonzero(m)), 0]))
                done = term or trunc
                if first:
                    continue
                n += 1
                assert mask.sum() == 1 and mask[seen[1], seen[0]]
                assert replies and all((r.x, r.y) == seen and not r.predicted for r in replies.values())
                entry = next(e for e in game.round_log[-2:] if e["round"] == rnd)
                if "post_movement" in entry["phase_snapshots"]:   # else: ended while moving
                    after = entry["phase_snapshots"]["post_movement"][1]
                    assert (after["x"], after["y"]) == seen
                    n_fired += 1
        assert n >= 15 and n_fired >= 15
        env.close()
