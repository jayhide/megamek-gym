"""Java traces behind the sim rule changes of 2026-11-25.

Each test states what Java did (exact) and that the sim's rule gives the same
number for the same inputs. docs/experiments/2026-11-25-unit-template-crossval.md
"""

import pytest

from megamek_gym.sim.replay_rng import ReplayRng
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
        game.reset(seed=2)            # the RL side moves first: the opponent is still in (2,5)
        assert game.rl_moves_first and (game.opp_unit.x, game.opp_unit.y) == (2, 5)
        game.rl_unit.heat = 19
        game.opp_unit.heat = 19
        game._resolve_heat()
        assert game.rl_unit.heat == 9      # bridge deck (Java: 9)
        assert game.opp_unit.heat == 5     # depth-1 water, 4 leg sinks (Java: 5)


@pytest.mark.validation
class TestAmmoExplosionRemovesTheUnit:
    """An ammo explosion takes a mek out of the game (the pilot auto-ejects)."""

    @staticmethod
    def _final(trace):
        last = trace.steps[-1].raw_obs
        assert last.get("phase") == "VICTORY" and last.get("game_outcome") == "WIN"
        victim = next(u for u in last["final_units"] if u["owner"] == 1)
        winner = next(u for u in last["final_units"] if u["owner"] == 0)
        crits = [c for c in last["roll_log"]["crits"]
                 if c["entity_id"] == victim["id"] and "AC/20 Ammo" in c["crits_applied"]]
        return last, victim, winner, crits

    def test_dry_bin_crit_then_explosion(self, ammo_explosion_trace):
        trace = ammo_explosion_trace
        victim_id = _java_unit(trace.steps[0].raw_obs, 1)["id"]

        # First a crit lands on an AC/20 ammo slot, nothing explodes (the dry
        # bin) and the game goes on.
        dry_hits = [st.raw_obs for st in trace.steps[:-1]
                    for c in (st.raw_obs.get("roll_log") or {}).get("crits", [])
                    if c["entity_id"] == victim_id and "AC/20 Ammo" in c["crits_applied"]]
        assert dry_hits, "no ammo-slot crit observed"
        after = _java_unit(dry_hits[0], 1)
        assert [a["shots_remaining"] for a in after["ammo"]] == [1, 0]
        assert [a["destroyed"] for a in after["ammo"]] == [False, True]
        assert not after["destroyed"]

        # Last round: the left torso is shot away, then a crit on the loaded bin.
        # All 20 points go inward to a center torso of 16: destroyed outright.
        # The pilot ejected as well.
        _, victim, winner, crits = self._final(trace)
        assert len(crits) == 1
        assert victim["destroyed"] and victim["crew_ejected"]
        assert victim["removal_condition"] == 0x400            # REMOVE_DEVASTATED
        assert not winner["destroyed"] and winner["removal_condition"] == 0

    def test_ejection_alone_removes_the_unit(self, ammo_ejection_trace):
        """The explosion leaves the center torso standing (3 internal) and the
        head untouched; the unit is out of the game all the same: the pilot
        auto-ejected and the mek is removed as salvage."""
        last, victim, winner, crits = self._final(ammo_ejection_trace)
        assert len(crits) == 1 and crits[0]["location"] == "LT"
        by_loc = {a["location"]: a for a in victim["armor"]}
        # (armor 18 at seed 132; 16 at seed 2 until 2026-12-16, seed-repins entry)
        assert by_loc["CT"]["internal"] == 3 and by_loc["CT"]["armor"] == 18
        assert by_loc["HD"]["internal"] == 3
        assert by_loc["RL"]["internal"] == 12 and by_loc["LL"]["internal"] == 12
        assert victim["crit_state"]["engine_hits"] == 2        # three would destroy it
        assert victim["crew_ejected"] and not victim["crew_dead"]
        assert victim["destroyed"]
        assert victim["removal_condition"] == 0x200            # REMOVE_SALVAGEABLE
        assert [a["shots_remaining"] for a in victim["ammo"]] == [0, 0]
        assert not winner["destroyed"] and winner["removal_condition"] == 0

    def test_sim_rule(self):
        unit = Unit(UNIT_TEMPLATES[HBK], entity_id=0, owner=0)
        unit.ammo_remaining = [1, 0]
        _apply_critical_choice(unit, Location.LT, "ammo", 1, ReplayRng([]))   # dry bin: no dice
        assert not unit.destroyed and unit.ammo_slot_hit == [False, True]
        # one round: 20 damage; the pilot's dice (two consciousness rolls, the
        # ejection roll) given, not drawn from the global random; then the
        # explosion's critical rolls (2s: none): the left torso's 12 structure,
        # the 8 left over in the center torso (16), armor untouched
        # (TWDamageManager.java:3342, 924-943, 1152)
        rng = ReplayRng([6, 6, 6, 6, 6, 6, 1, 1, 1, 1])
        _apply_critical_choice(unit, Location.LT, "ammo", 0, rng)
        assert unit.destroyed and rng.index == 10
        assert unit.pilot_hits == 2 and unit.crew_ejected
        assert unit.loc_destroyed[Location.LT] and unit.armor[Location.CT][2] == 8
        assert unit.armor[Location.CT][0] == UNIT_TEMPLATES[HBK].armor[Location.CT][0]


@pytest.mark.validation
class TestFireControlHeatBudget:
    """Princess's heat budget counts this round's movement heat (T-212, ported
    2026-12-16): ``FireControl.calcHeatTolerance`` is capacity - (heat +
    heatBuildup + engine-crit heat) + 5 (FireControl.java:2508-2557, 2629-2632).
    Two cold Jenners (capacity 10, 15 heat of weapons): after a 3-hex jump the
    tolerance is 12, after a walk 14, and Java fires the four lasers (12) both
    times. The pre-merge Java fired all 15 heat in both cases (tolerance 15),
    and so did the sim until the port: measured on this fixture, both plans
    differed (the sim added the SRM 4)."""

    def test_cold_jenner_after_a_jump_and_after_a_walk(self, jenner_fire_after_move_trace):
        from megamek_gym.sim.board import BOARD
        from megamek_gym.sim.los import LosTable
        from tests.sim_validation.fire_plan import trace_unit_names, validate_fire_plan_trace

        trace = jenner_fire_after_move_trace.steps
        steps = [st.raw_obs for st in trace
                 if st.raw_obs.get("round") == 2 and st.raw_obs.get("firing_report")]
        seen = {}
        for obs in steps:
            report = obs["firing_report"]
            me = report["rl_entity"]
            seen[me["moved"]] = report["weapons_fired_heat"]
            java_me = _java_unit(obs, me["owner"])
            # heat after the round: weapons + movement - 10 sinks
            move_heat = {"MOVE_JUMP": 3, "MOVE_WALK": 1}[me["moved"]]
            assert java_me["heat"] == report["weapons_fired_heat"] + move_heat - 10
        assert seen == {"MOVE_JUMP": 12, "MOVE_WALK": 12}       # the four lasers

        # The sim's plan on Java's firing-time state is Java's plan.
        res = validate_fire_plan_trace(trace, trace_unit_names(trace), BOARD, LosTable(BOARD))
        assert not res.errors, res.errors
        assert sorted((r.unit, r.tolerance) for r in res.records) == [
            ("Jenner JR7-D", 12), ("Jenner JR7-D", 14)], [r.detail for r in res.records]
        bad = [f"{r.detail}: java {r.java} sim {r.sim}" for r in res.mismatches]
        assert not bad, bad


def _two_dice(total):
    """Two d6 faces summing to a 2d6 total from the roll log."""
    a = min(6, total - 1)
    return [a, total - a]


@pytest.mark.validation
class TestHeatAmmoRollWithoutBins:
    """``dry_hot_trace``: a prone Hunchback at heat 50 with both AC/20 bins
    empty. Java makes the heat phase's 19+ ammo-explosion roll anyway
    (HeatResolver.java:814-854: 2d6 before explodeAmmoFromHeat looks for a
    bin) and nothing explodes; the sim's ``check_overheat`` replays Java's
    dice for each such phase and consumes exactly the same rolls."""

    def test_roll_is_made_and_nothing_explodes(self, dry_hot_trace):
        from megamek_gym.sim.heat import check_overheat
        obs = [st.raw_obs for st in dry_hot_trace.steps if st.raw_obs.get("units")]
        hbk_id = _java_unit(obs[0], 0)["id"]
        records = [h for o in obs for h in (o.get("roll_log") or {}).get("heat_checks", [])
                   if h["entity_id"] == hbk_id]
        # Dual-bot injection lands on owner 0's own movement turn: observations
        # before it (owner 1 moving first) still show the full bins.
        first = next(i for i, o in enumerate(obs) if _java_unit(o, 0)["heat"] >= 40)
        assert not any((o.get("roll_log") or {}).get("heat_checks") for o in obs[:first + 1])
        for o in obs[first:]:
            assert all(a["shots_remaining"] == 0 for a in _java_unit(o, 0)["ammo"])
        shut = False
        replayed = 0
        for h in records:
            was_shut = shut
            shut = h["shutdown"] or (shut and not h["started_up"])
            if h["ammo_explosion_tn"] < 0:
                continue
            assert not h["ammo_exploded"] or h["ammo_explosion_roll"] < h["ammo_explosion_tn"], h
            unit = Unit(UNIT_TEMPLATES[HBK], entity_id=hbk_id, owner=0)
            unit.ammo_remaining = [0] * len(unit.ammo_remaining)
            unit.heat = h["heat"]
            unit.prone = True
            unit.shutdown = was_shut and not h["started_up"]
            dice = (_two_dice(h["shutdown_roll"]) if h["shutdown_roll"] >= 0 else [])
            dice += _two_dice(h["ammo_explosion_roll"])
            rng = ReplayRng(dice)
            effects = check_overheat(unit, rng, may_shut_down=not was_shut)
            assert rng.remaining == 0, (h, rng.consumed)
            assert effects["ammo_roll"] == (h["ammo_explosion_tn"], h["ammo_explosion_roll"]), h
            assert not effects["ammo_explosion"] and not unit.destroyed
            assert effects["shutdown"] == (h["shutdown"] and not was_shut), h
            replayed += 1
        assert replayed >= 2, records
