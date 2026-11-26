"""Pilot damage and consciousness against Java (docs/experiments/2026-11-26-pilot-damage.md).

Needs two bridge additions the entry specifies ("Java cross-validation"), not
made yet: ``roll_log.crew_rolls`` / ``roll_log.crew_damage`` (RollLog) and the
``inject_state`` keys ``crew_hits`` / ``crew_unconscious`` applied to the
server's entity. Until then these tests fail with that message (never skip).

- ``TestCrewRollRecords``: every pilot roll Java makes in the existing traces
  that produce falls and head hits, checked against the sim's rules: the
  consciousness target of the hit it is for, the wake-up target of the
  pilot's hits, the fall roll's target from the failed piloting roll, pass iff
  roll >= target, and the crew's hits after each ``damageCrew``.
- ``TestUnconsciousRlUnit`` (``pilot_ko_rl_trace``): an RL Trebuchet whose
  pilot the server holds unconscious next to the real Princess (kicks only):
  it does not move (firing report ``immobile``, ``MOVE_NONE``) although the
  bridge offered it moves, every kick at it has the sim's to-hit number with
  the immobile -4, its piloting rolls fail without dice, its fall costs a pilot
  hit without a roll, and it rolls to wake up in the end phase.
- ``TestUnconsciousPrincess`` (``pilot_ko_princess_trace``): the real
  Princess's unit unconscious: she does not move, fire or kick while out, the
  RL unit's weapon to-hit numbers at her are the sim's (-4), and her wake-up
  roll's target is the sim's.
"""

import pytest

from megamek_gym.sim import crew
from megamek_gym.sim.firing import compute_to_hit
from megamek_gym.sim.los import LosTable
from megamek_gym.sim.melee import compute_kick_tn
from megamek_gym.sim.unit import IMPOSSIBLE
from tests.sim_validation.crew_rolls import crew_rolls_of
from tests.sim_validation.fire_plan import unit_name
from tests.sim_validation.reconstruct import reconstruct_unit, set_firing_state

_KICK_LEG = {"kick_right": 0, "kick_left": 1}


def _obs_list(trace):
    return [s.raw_obs for s in trace.steps if s.raw_obs.get("units") or s.raw_obs.get("roll_log")]


def _units_by_id(obs):
    return {u["id"]: u for u in obs.get("units", [])}


def _require_crew_injection(obs_list, entity_id, hits):
    """The fixture's injected pilot state reached the server (crew_damage
    totals start from it); fails clearly when the bridge ignores the keys."""
    first = next((o for o in obs_list if entity_id in _units_by_id(o)), None)
    assert first is not None
    got = _units_by_id(first)[entity_id]["crit_state"].get("pilot_hits")
    if got != hits:
        pytest.fail(f"inject_state crew_hits not applied (pilot_hits {got}, wanted {hits}): "
                    "bridge change 'serverCrewInjector' of the pilot-damage entry")


@pytest.mark.validation
class TestCrewRollRecords:
    @pytest.mark.parametrize("fixture", [
        "get_up_trace", "water_fall_trace", "melee_trace", "roll_log_trace",
        "legged_prone_trace", "legged_standing_trace",
    ])
    def test_every_pilot_roll_follows_the_sim_rule(self, fixture, request):
        trace = request.getfixturevalue(fixture)
        obs_list = _obs_list(trace)
        ids = sorted({u["id"] for o in obs_list for u in o.get("units", [])})
        checked = 0
        prev_hits = {}
        for o in obs_list:
            log = o.get("roll_log") or {}
            if "crew_rolls" not in log:
                pytest.fail("the bridge's roll_log has no crew_rolls (pilot-damage entry)")
            psr_fails = {}
            for p in log.get("psrs", []):
                if not p["passed"]:
                    psr_fails.setdefault(p["entity_id"], []).append(p)
            for eid in ids:
                recs = crew_rolls_of([o], eid)
                fails = list(psr_fails.get(eid, []))
                for r in recs:
                    if r["kind"] == "consciousness":
                        assert r["target"] == crew.consciousness_number(r["hit"]), r
                    elif r["kind"] == "wake_up":
                        assert r["target"] == crew.consciousness_number(prev_hits.get(eid, 0)), r
                    elif r["kind"] == "fall_avoid":
                        # the failed piloting roll it follows (falls in movement
                        # and the physical / end phases are all PSR records)
                        assert fails, (fixture, o.get("round"), r)
                        p = fails.pop(0)
                        if p["roll"] == -1 and p["target_number"] >= IMPOSSIBLE:
                            assert r["roll"] == -1 and not r["passed"], r
                        elif p["roll"] != -1:
                            # fall in place: height 0, the failed roll's own target
                            assert r["target"] == p["target_number"], (r, p)
                    elif r["kind"] == "eject":
                        pass                       # target terms: test_pilot_damage.py
                    if r["roll"] >= 0:
                        assert r["passed"] == (r["roll"] >= r["target"]), r
                    checked += 1
                for d in (log.get("crew_damage") or []):
                    if d["entity_id"] == eid:
                        assert d["total"] == prev_hits.get(eid, 0) + d["hits"], d
                        prev_hits[eid] = d["total"]
            for eid, u in _units_by_id(o).items():
                prev_hits[eid] = u.get("crit_state", {}).get("pilot_hits", prev_hits.get(eid, 0))
        assert checked >= 1, f"{fixture}: no pilot roll in the trace"


@pytest.mark.validation
class TestUnconsciousRlUnit:
    def test_stands_still_is_kicked_at_minus_four_and_wakes(self, pilot_ko_rl_trace):
        obs_list = _obs_list(pilot_ko_rl_trace)
        rl_id = obs_list[0]["active_entity_id"]
        _require_crew_injection(obs_list, rl_id, 2)
        board = None
        ko_rounds = kicks = wakes = 0
        for i, o in enumerate(obs_list):
            fr = o.get("firing_report") or {}
            st = fr.get("rl_entity")
            if not st or not st.get("immobile") or st.get("shutdown"):
                continue
            ko_rounds += 1
            # the bridge offered moves (client-side auto-wake), the server stood it still
            assert st["moved"] == "MOVE_NONE" and st["delta_distance"] == 0
            opp = fr.get("opp_entity")
            units = _units_by_id(o)
            me = reconstruct_unit(units[rl_id], unit_name(units[rl_id]))
            set_firing_state(me, st)
            me.unconscious = True
            en_id = opp["entity_id"]
            en = reconstruct_unit(units[en_id], unit_name(units[en_id]))
            set_firing_state(en, opp)
            if board is None:
                from tests.test_val_leg_loss import _board
                board = _board()
            for a in (o.get("roll_log") or {}).get("physical_attacks", []):
                if a["attacker_id"] == en_id and a["attack_type"] in _KICK_LEG:
                    assert a["to_hit_tn"] == compute_kick_tn(
                        en, me, _KICK_LEG[a["attack_type"]], board), a
                    kicks += 1
            for p in (o.get("roll_log") or {}).get("psrs", []):
                if p["entity_id"] == rl_id:
                    assert p["roll"] == -1 and not p["passed"], p   # IMPOSSIBLE, no dice
            for r in crew_rolls_of([o], rl_id):
                if r["kind"] == "fall_avoid":
                    assert r["roll"] == -1 and not r["passed"]      # the hit without a roll
                if r["kind"] == "wake_up":
                    wakes += 1
        assert ko_rounds >= 1 and kicks >= 1 and wakes >= 1


@pytest.mark.validation
class TestUnconsciousPrincess:
    def test_stays_put_holds_fire_and_is_hit_at_minus_four(self, pilot_ko_princess_trace):
        obs_list = _obs_list(pilot_ko_princess_trace)
        rl_id = obs_list[0]["active_entity_id"]
        opp_id = next(u["id"] for u in obs_list[0]["units"] if u["id"] != rl_id)
        _require_crew_injection(obs_list, opp_id, 1)
        board = None
        out_rounds = shots = 0
        for o in obs_list:
            fr = o.get("firing_report") or {}
            st = fr.get("opp_entity")
            if not st or not st.get("immobile") or st.get("shutdown"):
                continue
            out_rounds += 1
            assert st["moved"] == "MOVE_NONE"
            log = o.get("roll_log") or {}
            assert not [a for a in log.get("weapon_attacks", []) if a["attacker_id"] == opp_id]
            assert not [a for a in log.get("physical_attacks", []) if a["attacker_id"] == opp_id]
            units = _units_by_id(o)
            me = reconstruct_unit(units[rl_id], unit_name(units[rl_id]))
            set_firing_state(me, fr["rl_entity"])
            en = reconstruct_unit(units[opp_id], unit_name(units[opp_id]))
            set_firing_state(en, st)
            en.unconscious = True
            if board is None:
                from tests.test_val_leg_loss import _board
                board = _board()
                los = LosTable(board)
            for a in log.get("weapon_attacks", []):
                if a["attacker_id"] != rl_id or a["target_id"] != opp_id:
                    continue
                w = next(w for w in me.template.weapons if w.name == a["weapon_name"])
                assert a["to_hit_tn"] == compute_to_hit(me, en, w, board, los), a
                shots += 1
            for r in crew_rolls_of([o], opp_id):
                if r["kind"] == "wake_up":
                    assert r["target"] == crew.consciousness_number(
                        units[opp_id]["crit_state"]["pilot_hits"])
        assert out_rounds >= 1 and shots >= 1
