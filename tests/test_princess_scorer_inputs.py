"""The rank-term replay builds her scorer's inputs as the live game does.

``tests/test_princess_rank_terms.py`` rebuilds each stored decision's units
(``_rebuilt``) and hands the scorer what ``scorer_inputs`` builds of them; the
live game hands it what ``Game._opponent_moves`` builds (``obs_with_elevation``
of both units, ``Game._princess_context``'s enemy state). Here seeded sim games
are played (Princess against random legal actions, mirror matches, open and
water boards), and at each of her decisions the inputs the game passes to the
scorer are compared, exactly, with what the replay path builds from the game's
own state dump (``Unit.to_obs_dict`` of both units, the record format the
replay reads), so every pin of the rank-term set covers the live path.
"""
from __future__ import annotations

import warnings
from collections import Counter

import pytest

from megamek_gym.config import MegaMekConfig
from megamek_gym.sim.env import MegaMekSimEnv
from megamek_gym.sim.game import Game
from tests import test_princess_rank_terms as rt
from megamek_gym.sim.unit import Location
from tests.sim_validation.reconstruct import _JAVA_MOVED_TO_PYTHON, ARMOR_DESTROYED, java_armor

_PYTHON_MOVED_TO_JAVA = {v: k for k, v in _JAVA_MOVED_TO_PYTHON.items()}
BOARDS = ("Map Set 6/16x17 BattleForce 2", "Map Set 3/16x17 Desert Mountain 2")
UNITS = ("Jenner JR7-D", "Hunchback HBK-4G", "Preta C-PRT-O Invictus")
SEEDS = range(6)
# Fields the replay rebuilds differently from the live unit, each with its
# to-do and the record state it is accepted on. T-511: ``reconstruct_unit``
# does not rebuild the heat-sink slots per location (``heat_sink_slots_remaining``:
# a sink's critical hit, a leg destroyed by damage), which
# ``compute_water_heat_bonus`` counts standing in depth-1 water: accepted on a
# unit with a sink lost or a leg destroyed.
KNOWN_GAPS = {"water_bonus_1": ("T-511", lambda rec: rec["crit_state"]["heat_sinks_destroyed"] > 0 or any(
    a["location"] in ("RL", "LL") and a["internal"] < 0 for a in rec["armor"]))}
# T-883: Java's observation carries no hand actuator (ObservationBuilder
# writeCritState: shoulder, upper and lower arm only), so the replay rebuilds a
# destroyed hand as working (``arm_state`` entry 4). Accepted where that is the
# only difference of an arm.
KNOWN_VALUE_GAPS = {"arms": ("T-883", lambda want, have: all(
    w[:4] == h[:4] and (w[4] == h[4] or (not w[4] and h[4])) for w, h in zip(want, have)))}
# decisions (unit views) on which a known gap shows in these games; since T-880
# (Java's deployment facings and initiative roll: other games) T-511 0 (3
# before), T-883 4 (new: the first games with a hand actuator lost); since
# T-934 (a prone mek's blocked arm weapons roll their dice: other games) T-511 4
KNOWN_GAP_COUNT = 4
KNOWN_HAND_GAP_COUNT = 4


def _record(u) -> dict:
    """The unit's state dump in the record format the replay reads (Java's
    observation): the sim's ``to_obs_dict`` (no ``elevation``: the replay
    seats the unit) with Java's armor sentinels (``reconstruct.java_armor``:
    ARMOR_DESTROYED for overflowed armor; a location's structure -2 when lost
    this phase, -3 before) and Java's ``moved`` (``tc._units`` reads the
    movement type from it)."""
    rec = u.to_obs_dict()
    for a in rec["armor"]:
        loc = Location[a["location"]]
        if u.loc_destroyed[loc]:
            a["internal"] = -2 if loc in u.locs_lost_this_phase else ARMOR_DESTROYED
            continue
        front, rear, _s = java_armor(u, loc)
        a["armor"] = front
        if "rear_armor" in a:
            a["rear_armor"] = rear
    rec["moved"] = _PYTHON_MOVED_TO_JAVA[u.movement_type]
    # Java's ammo bins (writeAmmo), arm actuators and destroyed heat sinks
    # (writeCritState's right_arm / left_arm, heat_sinks_destroyed), which
    # the sim's record leaves out
    rec["crit_state"]["heat_sinks_destroyed"] = u.heat_sinks_destroyed
    rec["ammo"] = [{"shots_remaining": n, "destroyed": hit}
                   for n, hit in zip(u.ammo_remaining, u.ammo_slot_hit)]
    for i, key in enumerate(("right_arm", "left_arm")):
        rec["crit_state"][key] = {"shoulder_hits": int(u.shoulder_destroyed[i]),
                                  "upper_arm_hits": int(u.upper_arm_destroyed[i]),
                                  "lower_arm_hits": int(u.lower_arm_destroyed[i])}
    return rec


def _decisions(unit: str, board: str):
    """Per Princess decision of seeded games: (the decision record the
    replay reads, the inputs the game passed: (enemy moved, her view, the
    enemy's view, its end states, their hexes))."""
    out = []
    orig = Game._opponent_moves

    def spy(self, opp, rl_has_moved=False):
        rl = self.rl_unit
        d = {"unit": unit, "board": board, "opp": _record(opp), "rl": _record(rl),
             "rl_moved": rl_has_moved, "rl_immobile": rl.immobile,
             "rl_was": getattr(self, "_rl_moved_from", None)}
        moves = orig(self, opp, rl_has_moved)
        rec = self._princess_choice
        if rec is not None:
            _choice, ctx, opp_obs, rl_obs = rec
            out.append((d, (ctx["enemy_has_moved"], opp_obs, rl_obs,
                            ctx["enemy_reachable_ends"], ctx["enemy_reachable_hexes"])))
        return moves

    with pytest.MonkeyPatch.context() as mp, warnings.catch_warnings():
        mp.setattr(Game, "_opponent_moves", spy)
        warnings.simplefilter("ignore")
        env = MegaMekSimEnv(MegaMekConfig(backend="sim", rl_unit=unit, opponent_unit=unit,
                                          board=board, max_game_rounds=20, randomize_start=True))
        for seed in SEEDS:
            env.action_space.seed(seed)
            env.reset(seed=seed)
            done = False
            while not done:
                _o, _r, term, trunc, _i = env.step(env.action_space.sample())
                done = term or trunc
        env.close()
    return out


def test_replay_builds_the_live_scorer_inputs():
    """At every Princess decision the replay's inputs (``rt._rebuilt`` on the
    game's own dump, then ``rt.scorer_inputs`` on the game's board) equal the
    ones the game passed to her scorer, field by field; over the games both
    of her cases (the enemy moved, and not), a unit off the ground level of
    its hex (in water: the elevation the replay seats), a prone enemy and a
    lost location are met."""
    n = Counter()
    for unit in UNITS:
        for board in BOARDS:
            for d, live in _decisions(unit, board):
                opp, rl, _c, _r = rt._rebuilt(d)
                g = rt._helpers()[0]._game(unit, board)
                got = rt.scorer_inputs(opp, rl, g.board, rt._subset(d) == "moved")
                for name, side, want, have in zip(("enemy moved", "her view", "enemy view", "end states",
                                                   "end hexes"), (None, "opp", "rl", None, None), live, got):
                    if isinstance(want, dict):
                        diff = {k for k in set(want) | set(have) if want.get(k) != have.get(k)}
                        known = {k for k in diff if k in KNOWN_GAPS and KNOWN_GAPS[k][1](d[side])}
                        known |= {k for k in diff if k in KNOWN_VALUE_GAPS
                                  and KNOWN_VALUE_GAPS[k][1](want[k], have[k])}
                        n.update(KNOWN_GAPS[k][0] if k in KNOWN_GAPS else KNOWN_VALUE_GAPS[k][0]
                                 for k in known)
                        assert not diff - known, (unit, board, d["opp"]["x"], d["opp"]["y"], name,
                                                  sorted(diff))
                    else:
                        assert want == have, (unit, board, name)
                n[rt._subset(d)] += 1
                n["elevated"] += live[1]["elevation"] != 0 or live[2]["elevation"] != 0
                n["enemy prone"] += live[2]["prone"]
                n["location lost"] += any(a["internal"] < 0 for a in d["rl"]["armor"] + d["opp"]["armor"])
    assert all(n[k] > 0 for k in ("moved", "unmoved", "elevated", "enemy prone", "location lost")), n
    assert n["T-511"] == KNOWN_GAP_COUNT, n
    assert n["T-883"] == KNOWN_HAND_GAP_COUNT, n
