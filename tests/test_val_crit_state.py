"""Critical hits, ammo explosions and location loss on a damaged unit against Java
(docs/experiments/2026-11-25-get-up-roll.md)."""

import pytest

from tests.sim_validation.test_crit_state import validate_crit_state_trace

PRETA = "Preta C-PRT-O Invictus"
TBT = "Trebuchet TBT-5S"
JENNER = "Jenner JR7-D"
HBK = "Hunchback HBK-4G"


def _victim_states(trace):
    out = []
    for st in trace.steps:
        obs = st.raw_obs
        units = obs.get("units") or obs.get("final_units") or []
        u = next((u for u in units if u["owner"] == 1), None)
        if u is not None:
            out.append((obs, u))
    return out


def _lost(unit):
    return {a["location"] for a in unit["armor"] if a["internal"] <= 0}


@pytest.mark.validation
class TestCritStateStepByStep:
    """Java's crits replayed onto a sim unit: hittable slots of every surviving
    location, engine hits, destroyed sinks, heat capacity and jump MP equal
    Java's after every observation."""

    @pytest.mark.parametrize("fixture,unit,min_crits,min_lost,min_repeat", [
        ("preta_case_trace", PRETA, 3, 0, 0),
        ("trebuchet_torso_trace", TBT, 4, 3, 1),
        ("jenner_torso_trace", JENNER, 3, 3, 1),
        ("ammo_explosion_trace", HBK, 1, 1, 0),
        ("ammo_ejection_trace", HBK, 3, 0, 0),
        ("preta_cookoff_trace", PRETA, 0, 1, 0),
    ])
    def test_trace(self, preta_case_trace, trebuchet_torso_trace, jenner_torso_trace,
                   ammo_explosion_trace, ammo_ejection_trace, preta_cookoff_trace,
                   fixture, unit, min_crits, min_lost, min_repeat):
        # (named as arguments so the session collects them when this test runs alone)
        result = validate_crit_state_trace(locals()[fixture], 1, unit)
        assert not result.mismatches, (
            f"{len(result.mismatches)} mismatches. First: {result.mismatches[0]}")
        assert result.steps_compared >= 2
        assert result.crits_applied >= min_crits
        assert result.locations_lost >= min_lost
        # a crit landed on a slot of an item an earlier crit had destroyed
        assert result.repeat_hits >= min_repeat


    def test_blown_off_limb_keeps_its_sinks(self, trebuchet_blown_off_trace):
        """T-430: a limb blown off by a critical 12 keeps its heat sinks in the
        heat capacity (``Entity.destroyLocation(loc, true)`` marks its mounts
        missing, Entity.java:13931-13962; ``Mek.getHeatCapacity`` skips only
        destroyed / breached / switched-off sinks, Mek.java:2386, and
        ``damagedHeatSinks`` counts only destroyed ones, Mek.java:2334-2343)."""
        result = validate_crit_state_trace(trebuchet_blown_off_trace, 1, TBT)
        assert not result.mismatches, (
            f"{len(result.mismatches)} mismatches. First: {result.mismatches[0]}")
        # coverage: Java blew off a leg (two sinks each) and still counts its sinks
        blown = [(obs, u) for obs, u in _victim_states(trebuchet_blown_off_trace)
                 if any(c["entity_id"] == u["id"] and n in ("RL_blown_off", "LL_blown_off")
                        for c in (obs.get("roll_log") or {}).get("crits", [])
                        for n in c["crits_applied"])]
        assert blown
        obs, u = blown[0]
        cs = u["crit_state"]
        assert cs["heat_capacity"] == cs["heat_sinks_total"] - cs["heat_sinks_destroyed"]
        assert cs["heat_sinks_destroyed"] < 2 * len(_lost(u) & {"RT", "LT", "RL", "LL"})


@pytest.mark.validation
class TestCaseUnitDoesNotEject:
    def test_preta_reports_no_auto_eject(self, heat_sink_units):
        assert {n: (u["auto_eject"], u["has_case"]) for n, u in heat_sink_units.items()} == {
            PRETA: (False, True), TBT: (True, False), JENNER: (True, False),
            HBK: (True, False), "Locust LCT-1V": (True, False),
            "UrbanMech UM-R60": (True, False)}

    def test_ams_bin_crit_costs_the_torso_not_the_unit(self, preta_case_trace):
        states = _victim_states(preta_case_trace)
        hit = next(i for i, (obs, u) in enumerate(states)
                   for c in (obs.get("roll_log") or {}).get("crits", [])
                   if c["entity_id"] == u["id"]
                   and any("Ammo" in n for n in c["crits_applied"]))
        before, (obs, after) = states[hit - 1][1], states[hit]
        assert obs.get("phase") != "VICTORY" and not after["destroyed"]
        assert _lost(before) == set() and _lost(after) == {"LT", "LA"}
        ct = lambda u: next(a for a in u["armor"] if a["location"] == "CT")
        assert ct(after)["internal"] == ct(before)["internal"]      # vented by CASE
        assert before["crit_state"]["engine_hits"] == 0
        assert after["crit_state"]["engine_hits"] == 2              # the torso's engine slots
        assert after["ammo"][0]["shots_remaining"] == 0
        # ...and it is the third engine hit that ends the game, two rounds on
        last_obs, final = states[-1]
        assert last_obs.get("phase") == "VICTORY" and final["destroyed"]
        assert final["crit_state"]["engine_hits"] == 3

    def test_case_explosion_rolls_only_in_its_torso(self, preta_case_trace,
                                                    preta_cookoff_trace):
        """Java's own records of the Preta's AMS-bin explosions: after the
        explosion's pilot-damage record (TWGameManager.java:24348-24350) come
        its critical rolls, on the left torso only -- the structure it takes
        rolls (TWDamageManager.java:928 / 943, :1152), CASE holds the rest
        (:1098-1107) -- and then, for a critical hit, the record of the roll
        that hit the bin. The cook-off finds the torso standing: exactly one
        roll there. The sim's rule: ``tests/test_ammo_explosion.py``
        ``TestCase``."""
        seen = {}
        for name, trace in (("crit", preta_case_trace), ("heat", preta_cookoff_trace)):
            for obs, u in _victim_states(trace):
                log = obs.get("roll_log") or {}
                for e in log.get("crew_damage", []):
                    if e["entity_id"] != u["id"] or e.get("source") != "explosion":
                        continue
                    inside = []
                    for c in sorted((c for c in log.get("crits", [])
                                     if c["entity_id"] == u["id"] and c["seq"] > e["seq"]),
                                    key=lambda c: c["seq"]):
                        if any("Ammo" in n for n in c["crits_applied"]):
                            break           # the roll that hit the bin
                        inside.append(c["location"])
                    seen.setdefault(name, []).append(inside)
        assert set(seen) == {"crit", "heat"}, seen
        assert all(set(locs) <= {"LT"} for locs in seen["crit"]), seen
        assert seen["heat"] == [["LT"]], seen

    def test_cook_off_preta_survives_hunchback_does_not(self, preta_cookoff_trace,
                                                        hunchback_cookoff_trace):
        def exploded(trace):
            return [(obs, u) for obs, u in _victim_states(trace)
                    for h in (obs.get("roll_log") or {}).get("heat_checks", [])
                    if h["entity_id"] == u["id"] and h["ammo_exploded"]]

        (obs, preta), = exploded(preta_cookoff_trace)
        assert obs.get("phase") != "VICTORY" and not preta["destroyed"]
        assert _lost(preta) == {"LT", "LA"} and preta["crit_state"]["engine_hits"] == 2
        (obs, hbk), = exploded(hunchback_cookoff_trace)
        assert obs.get("phase") == "VICTORY" and hbk["destroyed"] and hbk["crew_ejected"]


@pytest.mark.validation
class TestLocationLoss:
    def test_trebuchet_sinks_go_with_the_location(self, trebuchet_torso_trace):
        for obs, u in _victim_states(trebuchet_torso_trace):
            if u["destroyed"]:
                continue
            crit = u["crit_state"]
            assert crit["heat_capacity"] == 18 - crit["heat_sinks_destroyed"]
        lost_two = [u for _, u in _victim_states(trebuchet_torso_trace)
                    if {"LT", "RT"} <= _lost(u) and not u["destroyed"]]
        assert lost_two and lost_two[0]["crit_state"]["heat_sinks_destroyed"] == 4

    def test_jenner_jump_jets_go_with_the_torso(self, jenner_torso_trace):
        states = [u for _, u in _victim_states(jenner_torso_trace) if not u["destroyed"]]
        assert states[0]["mp_jump"] == 5
        after = next(u for u in states if "RT" in _lost(u))
        assert after["mp_jump"] == 3
