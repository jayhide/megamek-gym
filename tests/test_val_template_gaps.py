"""Java traces behind the sim rule changes of 2026-11-25.

Each test states what Java did (exact) and that the sim's rule gives the same
number for the same inputs. docs/experiments/2026-11-25-unit-template-crossval.md
"""

import pytest

from megamek_gym.sim.board import Board
from megamek_gym.sim.firing import _apply_critical_choice
from megamek_gym.sim.heat import apply_heat, compute_water_heat_bonus, dissipate_heat
from megamek_gym.sim.unit import UNIT_TEMPLATES, Location, Unit

TBT = "Trebuchet TBT-5S"
LCT = "Locust LCT-1V"
HBK = "Hunchback HBK-4G"


def _java_unit(obs, owner):
    return next(u for u in obs["units"] if u["owner"] == owner)


def _first_obs_of_round(trace, rnd):
    return next(st.raw_obs for st in trace.steps
                if st.raw_obs.get("round") == rnd and st.raw_obs.get("units"))


def _getting_up_rolls(trace, entity_id, rounds):
    return [p for st in trace.steps if st.raw_obs.get("round") in rounds
            for p in (st.raw_obs.get("roll_log") or {}).get("psrs", [])
            if p["entity_id"] == entity_id and p["trigger"] == "getting up"]


def _sim_heat_after(name, heat, movement_type="none", standups=0, water_bonus=0):
    unit = Unit(UNIT_TEMPLATES[name], entity_id=0, owner=0)
    unit.heat = heat
    unit.movement_type = movement_type
    unit.standup_attempts = standups
    apply_heat(unit, 0)
    dissipate_heat(unit, water_bonus)
    return unit.heat


@pytest.mark.validation
class TestStandUpHeat:
    def test_each_get_up_attempt_builds_one_heat(self, standup_heat_trace):
        trace = standup_heat_trace
        end_of_round_1 = _first_obs_of_round(trace, 2)
        checked = 0
        for owner in (0, 1):
            unit = _java_unit(end_of_round_1, owner)
            attempts = _getting_up_rolls(trace, unit["id"], (1, 2))
            # Keep to the unit(s) that stood on their one attempt of round 1.
            if len(attempts) != 1 or not attempts[0]["passed"] or unit["prone"]:
                continue
            checked += 1
            assert unit["heat"] == 3, unit["heat"]       # 19 + 1 walk + 1 stand-up - 18
            assert _sim_heat_after(TBT, 19, "walk", standups=1) == unit["heat"]
        assert checked >= 1, "no unit stood up on a single attempt in round 1"


@pytest.mark.validation
class TestWaterCooling:
    def test_leg_sinks_in_depth_1_water_and_none_on_a_bridge(self, water_heat_trace,
                                                              megamek_dir):
        from pathlib import Path
        board = Board.from_file(Path(megamek_dir) / "megamek" / "data" / "boards"
                                / "Map Set 6" / "16x17 BattleForce 2.board")
        assert board.water_depth(2, 5) == 1 and not board.on_bridge_deck(2, 5)
        assert board.water_depth(2, 6) == 1 and board.on_bridge_deck(2, 6)

        obs = _first_obs_of_round(water_heat_trace, 2)
        treb, locust = _java_unit(obs, 0), _java_unit(obs, 1)
        assert (treb["x"], treb["y"], treb["elevation"]) == (2, 5, -1)
        assert (locust["x"], locust["y"], locust["elevation"]) == (2, 6, 0)

        # Trebuchet standing in depth 1: 28 - (18 + min(6, 4 leg sinks)) = 6
        assert treb["heat"] == 6
        sim_treb = Unit(UNIT_TEMPLATES[TBT], entity_id=0, owner=0)
        assert _sim_heat_after(
            TBT, 28, water_bonus=compute_water_heat_bonus(sim_treb, 1)) == treb["heat"]

        # Locust on the bridge deck over depth-1 water: 19 - 10, no water bonus
        assert locust["heat"] == 9
        assert _sim_heat_after(LCT, 19, water_bonus=0) == locust["heat"]

    def test_sim_heat_phase_ignores_water_under_a_bridge(self, megamek_dir):
        from megamek_gym.sim.game import Game
        from pathlib import Path
        board = Board.from_file(Path(megamek_dir) / "megamek" / "data" / "boards"
                                / "Map Set 6" / "16x17 BattleForce 2.board")
        game = Game(rl_unit_name=LCT, opponent_unit_names=LCT, board=board,
                    rl_start=(2, 6), opp_starts=(2, 5))
        game.reset()
        game.rl_unit.heat = 19
        game.opp_unit.heat = 19
        game._resolve_heat()
        assert game.rl_unit.heat == 9      # bridge deck (Java: 9)
        assert game.opp_unit.heat == 5     # depth-1 water, 4 leg sinks (Java: 5)


@pytest.mark.validation
class TestAmmoExplosionRemovesTheUnit:
    """An ammo explosion takes a mek out of the game (the pilot auto-ejects)."""

    def test_trace(self, ammo_explosion_trace):
        trace = ammo_explosion_trace
        victim_id = _java_unit(trace.steps[0].raw_obs, 1)["id"]

        # Round 1: a crit lands on an AC/20 ammo slot, nothing explodes (the dry
        # bin) and the game goes on.
        dry_hits = []
        for st in trace.steps:
            obs = st.raw_obs
            for c in (obs.get("roll_log") or {}).get("crits", []):
                if c["entity_id"] == victim_id and "AC/20 Ammo" in c["crits_applied"]:
                    dry_hits.append(obs)
        assert dry_hits, "no ammo-slot crit observed"
        after = _java_unit(dry_hits[0], 1)
        assert [a["shots_remaining"] for a in after["ammo"]] == [1, 0]
        assert [a["destroyed"] for a in after["ammo"]] == [False, True]
        assert not after["destroyed"]

        # The game ends with the attacker's side winning...
        last = trace.steps[-1].raw_obs
        assert last.get("phase") == "VICTORY" and last.get("game_outcome") == "WIN"
        # ...in a round that began with the victim out of reach of 13 points of
        # laser damage and of a 20-point explosion's damage: pristine center
        # torso, legs and head, a loaded bin as the only hittable slot of its
        # left torso.
        before = _java_unit(trace.steps[-2].raw_obs, 1)
        by_loc = {a["location"]: a for a in before["armor"]}
        assert not before["destroyed"]
        assert (by_loc["CT"]["armor"], by_loc["CT"]["internal"]) == (26, 16)
        assert (by_loc["HD"]["armor"], by_loc["HD"]["internal"]) == (9, 3)
        assert by_loc["LT"]["internal"] == 7
        assert by_loc["RL"]["internal"] == 12 and by_loc["LL"]["internal"] == 12
        assert before["crit_state"]["engine_hits"] == 0
        assert [a["shots_remaining"] for a in before["ammo"]] == [1, 0]

    def test_sim_rule(self):
        unit = Unit(UNIT_TEMPLATES[HBK], entity_id=0, owner=0)
        unit.ammo_remaining = [1, 0]
        _apply_critical_choice(unit, Location.LT, "ammo", 1)      # dry bin
        assert not unit.destroyed and unit.ammo_slot_hit == [False, True]
        _apply_critical_choice(unit, Location.LT, "ammo", 0)      # one round: 20 damage
        assert unit.destroyed
