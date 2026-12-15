"""The "getting up" piloting roll against Java (docs/experiments/2026-11-25-get-up-roll.md).

Java's own dice (roll log) are replayed through the sim's move execution; every
fall and the final state must match exactly. Since the pilot-damage port
(docs/experiments/2026-11-26-pilot-damage.md) each fall is followed by the
pilot's roll to avoid damage (and, on a hit, a consciousness roll): those dice
come from the bridge's ``roll_log.crew_rolls`` (a bridge field the entry
specifies; ``crew_rolls_of`` fails while it is missing).
"""

import pytest

from megamek_gym.sim.game import Game
from megamek_gym.sim.movement import enumerate_moves
from megamek_gym.sim.replay_rng import ReplayRng
from megamek_gym.sim.unit import LOC_NAMES, Location
from tests.sim_validation.crew_rolls import crew_events_of, pilot_dice_after_fall
from tests.sim_validation.reconstruct import java_armor as java_armor_of

TBT = "Trebuchet TBT-5S"


def _split(total):
    """Two d6 values that sum to *total*."""
    a = min(6, total - 1)
    return [a, total - a]


def _unit(obs, entity_id):
    return next(u for u in obs["units"] if u["id"] == entity_id)


def _armor(java_unit):
    return {a["location"]: (a["armor"], a.get("rear_armor", 0), a["internal"])
            for a in java_unit["armor"]}


def _collect(trace, owner):
    """One entity's stand-up of round 1 as Java played it."""
    steps = [st.raw_obs for st in trace.steps if st.raw_obs.get("units")]
    entity_id = next(u["id"] for u in steps[0]["units"] if u["owner"] == owner)
    start = next(o for o in steps if o["active_entity_id"] == entity_id)
    before = _unit(start, entity_id)
    assert before["prone"] and before["mp_used"] == 0
    attempts, hits, turns = [], [], []
    i0 = steps.index(start)
    final = None
    seen = []
    for obs in steps[i0 + 1:]:
        seen.append(obs)
        log = obs.get("roll_log") or {}
        attempts += [p for p in log.get("psrs", [])
                     if p["entity_id"] == entity_id and p["trigger"] == "getting up"]
        hits += [h for h in log.get("hit_locations", []) if h["entity_id"] == entity_id]
        me = _unit(obs, entity_id)
        if obs["active_entity_id"] == entity_id and me["prone"] and obs["round"] == 1:
            turns.append(obs)                      # the extra turn after a failed attempt
        if not me["prone"]:
            final = (obs, me)
            break
    assert final is not None and attempts and attempts[-1]["passed"]
    crew = crew_events_of(seen, entity_id)
    return entity_id, start, before, attempts, hits, turns, final, crew


def _breach_records(trace, entity_id):
    """Java's hull-breach records of one entity (megamek ``rl-building-fields``:
    ``roll_log.breaches``, every breach roll and breach with its ``seq``), or
    None when the build's roll log has no such list."""
    logs = [st.raw_obs.get("roll_log") or {} for st in trace.steps]
    if not any("breaches" in log for log in logs):
        return None
    return sorted((b for log in logs for b in log.get("breaches", [])
                   if b["entity_id"] == entity_id), key=lambda b: b["seq"])


@pytest.mark.validation
class TestGetUpRoll:
    @pytest.mark.parametrize("fixture,unit_name,owner,expected_falls,fall_damage", [
        ("get_up_trace", TBT, 0, 2, 5),
        ("get_up_trace", TBT, 1, 0, 5),
        # depth-1 water: round(35 / 10) = 4, halved
        ("water_fall_trace", "Jenner JR7-D", 0, 2, 2),
    ])
    def test_sim_replays_java(self, get_up_trace, water_fall_trace, megamek_dir,
                              fixture, unit_name, owner, expected_falls, fall_damage):
        trace = {"get_up_trace": get_up_trace, "water_fall_trace": water_fall_trace}[fixture]
        entity_id, start, before, attempts, hits, turns, (final_obs, after), crew = _collect(
            trace, owner)
        falls = [a for a in attempts if not a["passed"]]
        assert len(falls) == expected_falls and len(hits) == len(falls)
        assert len(turns) == len(falls)            # one more movement turn per failure

        # --- what Java did, stated on its own terms ---
        assert all(a["target_number"] == 5 for a in attempts)
        facing = before["facing"]
        total = sum(sum(v) for v in _armor(before).values())
        side_of = ("front", "right", "right", "rear", "left", "left")
        for n, (fall, hit, turn) in enumerate(zip(falls, hits, turns), start=1):
            me = _unit(turn, entity_id)
            offset = (fall["fall_facing"] - facing) % 6
            assert hit["table"] == "normal" and hit["side"] == side_of[offset]
            assert me["facing"] == fall["fall_facing"] and me["prone"]
            assert me["mp_used"] == 2 * n          # 2 MP per attempt
            total -= fall_damage                   # one location
            assert sum(sum(v) for v in _armor(me).values()) == total
            # it may try again: the turn offers moves that stand
            assert any(not m["prone"] for m in turn["legal_moves"])
            facing = fall["fall_facing"]
        if final_obs["round"] == 1:
            assert after["mp_used"] == 2 * len(attempts)

        # --- the sim on the same dice ---
        board = None
        if fixture == "water_fall_trace":
            from pathlib import Path
            from megamek_gym.sim.board import Board
            board = Board.from_file(Path(megamek_dir) / "megamek" / "data" / "boards"
                                    / "Map Set 6" / "16x17 BattleForce 2.board")
            assert board.water_depth(before["x"], before["y"]) == 1
            assert before["elevation"] == -1
        game = Game(rl_unit_name=unit_name, opponent_unit_names=unit_name, board=board,
                    rl_start=(before["x"], before["y"]), opp_starts=(8, 8))
        game.reset()
        unit = game.rl_unit
        unit.facing = before["facing"]
        unit.prone = True
        moves = enumerate_moves(unit, game.board, game.opp_unit)
        chosen = next(i for i, m in enumerate(moves)
                      if (m["dest_x"], m["dest_y"]) == (unit.x, unit.y)
                      and m["mp_used"] > 0 and m["facing"] == after["facing"])
        # A fall into water makes every location wet: the group's location
        # rolls for a hull breach (2d6, 10+) after its hit-location roll and
        # before the pilot's roll (sim since 2026-11-29; Java's rolls are in
        # the roll log of megamek rl-building-fields). On land there is none.
        breaches = _breach_records(trace, entity_id)
        if fixture == "water_fall_trace":
            if breaches is None:
                pytest.skip("this megamek build's roll log has no breach rolls "
                            "(branch rl-building-fields): the fall's dice cannot be replayed")
            assert [(b["kind"], b["cause"], b["target"], b["exposure"]) for b in breaches] == \
                [("roll", "damage", 10, 2)] * len(falls)
            assert not any(b["breached"] for b in breaches)
        else:
            assert not breaches
        dice, facing = [], before["facing"]
        fall_iter = iter(hits)
        for k, a in enumerate(attempts):
            dice += _split(a["roll"])
            if not a["passed"]:
                hit = next(fall_iter)
                dice += [(a["fall_facing"] - facing) % 6] + _split(hit["roll"])
                nxt = attempts[k + 1]["seq"] if k + 1 < len(attempts) else None
                for b in breaches or []:
                    if a["seq"] < b["seq"] and (nxt is None or b["seq"] < nxt):
                        # ... right behind the hit location it is rolled for
                        assert b["seq"] == hit["seq"] + 1 and b["location"] == hit["location"]
                        dice += _split(b["roll"])
                dice += pilot_dice_after_fall(crew, a, nxt)
                facing = a["fall_facing"]
        rng = ReplayRng(dice)
        game.rng = rng
        info = game._execute_move(unit, moves, chosen, (8, 8))

        assert unit.standup_attempts == len(attempts)
        assert unit.mp_used == 2 * len(attempts)
        assert not unit.prone and unit.facing == after["facing"]
        assert (unit.x, unit.y) == (after["x"], after["y"])
        sim_falls = (info or {}).get("standup_falls", [])
        assert [f["fall_facing"] for f in sim_falls] == [f["fall_facing"] for f in falls]
        assert [f["fall_hit_loc"] for f in sim_falls] == [h["location"] for h in hits]
        assert [f["fall_side"] for f in sim_falls] == [h["side"] for h in hits]
        java_armor = _armor(after)
        for loc in Location:
            # Java's form of the sim's armor: the -3 of armor a fall's hit
            # overflowed (Unit.armor_overshot) is compared too
            assert java_armor_of(unit, loc) == java_armor[LOC_NAMES[loc]], LOC_NAMES[loc]
        assert rng.remaining == 0
        # the sim's breach rolls are Java's, location and dice
        assert [(e["kind"], e["loc"], e["roll"], e["success"]) for e in unit.breach_log] == \
            [("roll", b["location"], b["roll"], b["breached"]) for b in breaches or []]
        # every pilot roll Java made between the first attempt and the stand-up
        # belongs to one of the falls replayed above
        span = [c for c in crew if attempts[0]["seq"] < c["seq"] < attempts[-1]["seq"]]
        assert sum(c["kind"] == "fall_avoid" for c in span) == len(falls), span
        assert unit.pilot_hits == after["crit_state"]["pilot_hits"]
        # where the sim leaves the unit is a move Java offered on that turn
        if turns:
            offered = {(m["dest_x"], m["dest_y"], m["facing"])
                       for m in turns[-1]["legal_moves"] if not m["prone"]}
            assert (unit.x, unit.y, unit.facing) in offered

    def test_pilot_takes_a_hit_in_one_of_the_falls(self, get_up_trace):
        """Java's record; the sim replays it in test_sim_replays_java."""
        _, _, before, _, _, turns, (_, after), _ = _collect(get_up_trace, 0)
        assert before["crit_state"]["pilot_hits"] == 0
        assert after["crit_state"]["pilot_hits"] == 1
