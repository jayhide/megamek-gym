"""tests/sim_validation/coverage.py (no JVM): the requirement functions on
synthetic roll logs, and the bounded seed loop of the Princess fixtures."""

from types import SimpleNamespace

import pytest

from tests.sim_validation import coverage


def _trace(*logs, units=None, **extra):
    steps = [SimpleNamespace(raw_obs={"roll_log": log, "units": units or [], **extra})
             for log in logs]
    return SimpleNamespace(steps=steps, rl_owner_id=0)


def test_requirements_cover_every_seeded_princess_fixture():
    assert set(coverage.REQUIREMENTS) == {
        "java_trace", "one_v_two_trace", "princess_dry_bin_trace",
        "princess_dry_bin_fights_trace", "aimed_shot_trace", "princess_legged_trace",
        "melee_prone_hill_trace", "melee_prone_flat_trace", "melee_standing_hill_trace",
        "pilot_ko_rl_trace", "pilot_ko_princess_trace", "melee_trace", "roll_log_trace",
        "aim_cover_water_trace", "princess_spot_trace",
        # seeded since 8726a8f: an ammo explosion can end those duels early
        "urbie_arc_trace", "heated_patrol_trace"}


def test_princess_spot_is_met_on_a_java_build_without_fire_actions():
    """The tests skip on such a build; the fixture keeps the first seed."""
    assert coverage.princess_spot(_trace({"weapon_attacks": []})) == []


def test_aim_cover_counts_aimable_cover_hits_on_the_immobile_unit():
    def trace(weapon, table, immobile=True):
        log = {"weapon_attacks": [{"seq": 1, "target_id": 1, "weapon_name": weapon}],
               "hit_locations": [{"seq": 2, "entity_id": 1, "table": table}]}
        return _trace(log, units=[{"id": 1, "owner": 0}],
                      firing_report={"rl_entity": {"immobile": immobile}})
    missing = ["a partial-cover hit on the immobile unit"]
    assert coverage.aim_cover(trace("Medium Laser", "partial_cover")) == []
    assert coverage.aim_cover(trace("SRM 6", "partial_cover")) == missing
    assert coverage.aim_cover(trace("Medium Laser", "normal")) == missing
    assert coverage.aim_cover(trace("Medium Laser", "partial_cover", immobile=False)) == missing


def test_melee_game_names_what_is_missing():
    full = {"physical_attacks": [{"attack_type": "kick_left"}], "psrs": [{}],
            "hit_locations": [{"roll": 7}], "crits": [{}],
            "crew_rolls": [{"kind": "fall_avoid", "roll": 6}, {"kind": "consciousness", "roll": 4}]}
    assert coverage.melee_game(_trace(full)) == []
    no_roll = {**full, "crew_rolls": [{"kind": "fall_avoid", "roll": -1}]}
    assert coverage.melee_game(_trace(no_roll)) == [
        "a rolled fall-avoid roll", "a rolled consciousness roll"]


def test_aimed_shot_needs_a_minus_one_location():
    assert coverage.aimed_shot(_trace({"hit_locations": [{"roll": 8}]})) == ["an aimed shot"]
    assert coverage.aimed_shot(_trace({"hit_locations": [{"roll": -1}]})) == []


def test_seed_loop_stops_at_the_first_covered_seed():
    played = []

    def collect(seed):
        played.append(seed)
        return SimpleNamespace(ok=seed >= 3)
    trace = coverage.collect_until_covered("x", collect, range(1, 7),
                                           requirement=lambda t: [] if t.ok else ["thing"])
    assert played == [1, 2, 3] and trace.coverage_seed == 3
    assert trace.coverage_shortfalls == {1: ["thing"], 2: ["thing"]}


def test_seed_loop_fails_loudly_with_each_seed():
    with pytest.raises(RuntimeError, match=r"1: \['thing'\].*2: \['thing'\]"):
        coverage.collect_until_covered("x", lambda s: SimpleNamespace(), range(1, 3),
                                       requirement=lambda t: ["thing"])


def test_physical_fixture_requirement_names_what_is_missing():
    """tests/sim_validation/physical_exchange.py: three hits, a critical roll and
    what the fixture is for (a kick one level down lands on the punch table)."""
    from tests.sim_validation.physical_exchange import physical_requirement
    kick = lambda seq, hit=True: {"seq": seq, "attack_type": "kick_left", "hit": hit}  # noqa: E731
    log = {"physical_attacks": [kick(2), kick(4), kick(6)],
           "hit_locations": [{"seq": s, "table": "punch"} for s in (1, 3, 5)],
           "crits": [{}]}
    assert physical_requirement("physical_jenner_pit")(_trace(log)) == []
    kick_table = {**log, "hit_locations": [{"seq": s, "table": "kick"} for s in (1, 3, 5)]}
    assert physical_requirement("physical_jenner_pit")(_trace(kick_table)) == [
        "a kick on the punch table"]
    missed = {**log, "physical_attacks": [kick(2), kick(4, False)], "crits": []}
    assert physical_requirement("physical_jenner_flat")(_trace(missed)) == [
        "three physical hits", "a critical roll"]
    assert physical_requirement("physical_preta_hunchback")(_trace(log)) == ["a fall"]
