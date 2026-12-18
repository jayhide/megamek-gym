"""Pilot damage and consciousness against Java (docs/experiments/2026-11-26-pilot-damage.md).

Needs the bridge additions the entry specifies ("Java cross-validation"), made
on megamek branch ``pilot-bridge``: ``roll_log.crew_rolls`` /
``roll_log.crew_damage`` (RollLog), the ``inject_state`` keys ``crew_hits`` /
``crew_unconscious`` applied to the server's entity, and ``crew_unconscious``
per unit / in the firing report (the server's view). Without them these tests
fail with that message (never skip).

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
  RL unit's weapon to-hit numbers at her are the sim's (-4), it never aims
  (PrincessFireProxy), and her wake-up roll's target is the sim's.
"""

import pytest

from megamek_gym.sim import crew
from megamek_gym.sim.firing import compute_to_hit
from megamek_gym.sim.los import LosTable
from megamek_gym.sim.melee import compute_kick_tn
from megamek_gym.sim.game_psr import AUTOMATIC_PILOT_VALUE, assemble_pending_psrs
from megamek_gym.sim.unit import AUTOMATIC_FAIL, IMPOSSIBLE, Location
from tests.sim_validation.crew_rolls import crew_rolls_of
from tests.sim_validation.fire_plan import unit_name
from tests.sim_validation.reconstruct import physical_phase_attacks
from tests.sim_validation.reconstruct import reconstruct_unit, set_firing_state

_KICK_LEG = {"kick_right": 0, "kick_left": 1}


def _obs_list(trace):
    return [s.raw_obs for s in trace.steps if s.raw_obs.get("units") or s.raw_obs.get("roll_log")]


def _units_by_id(obs):
    return {u["id"]: u for u in obs.get("units", [])}


def _phase_units(obs):
    """The units to rebuild for the firing phase *obs* reports: its ``units``,
    or on the game's last observation its ``final_units`` (seed-repins entry: the new
    Java's dice end most KO games while a pilot is out). Either is the state
    after the phase; ``set_firing_state`` then gives the firing-time state,
    and the rebuilt units are alive (both fired or were fired at in it)."""
    return _units_by_id(obs) or {u["id"]: u for u in obs.get("final_units", [])}


def _alive(unit):
    unit.destroyed = False
    return unit


def _require_crew_injection(obs_list, entity_id, hits):
    """The fixture's injected pilot state reached the server (crew_damage
    totals start from it); fails clearly when the bridge ignores the keys."""
    first = next((o for o in obs_list if entity_id in _units_by_id(o)), None)
    assert first is not None
    got = _units_by_id(first)[entity_id]["crit_state"].get("pilot_hits")
    if got != hits:
        pytest.fail(f"inject_state crew_hits not applied (pilot_hits {got}, wanted {hits}): "
                    "bridge change 'serverCrewInjector' of the pilot-damage entry")


# Records seen on the fixtures' seeds (2026-11-26, megamek pilot-bridge): the
# dual-bot traces are reproducible, the floors are what they produce; the two
# Princess games (melee_trace, roll_log_trace) are not (her moves differ run to
# run), their floors held in each of four runs.
_RECORD_FLOORS = {
    # the fall onto the head: get_up_head_trace since 2026-12-16 (T-432; get_up_trace's
    # seed 3 had it, no seed of 1-200 on the new Java does)
    "get_up_trace": {("fall_avoid", True): 2, ("consciousness", True): 1},
    "get_up_head_trace": {("fall_avoid", True): 2, ("consciousness", True): 1, ("damage", "head"): 1},
    "water_fall_trace": {("fall_avoid", True): 2},
    "melee_trace": {("fall_avoid", True): 1, ("consciousness", True): 1},
    "roll_log_trace": {("consciousness", True): 1},
    "legged_prone_trace": {("fall_avoid", True): 2, ("consciousness", True): 1, ("damage", "fall"): 2},
    "legged_standing_trace": {("fall_avoid", True): 1},
}

_RECORD_FIXTURES = ("get_up_trace", "get_up_head_trace", "water_fall_trace", "melee_trace", "roll_log_trace",
                    "legged_prone_trace", "legged_standing_trace")


def _seq_events(log, eid):
    """The entity's piloting rolls, pilot rolls, pilot damage and heat checks of
    one observation, in the roll log's single sequence (``seq``)."""
    ev = [("psr", p) for p in log.get("psrs", []) if p["entity_id"] == eid]
    ev += [("crew", c) for c in log.get("crew_rolls", []) if c["entity_id"] == eid]
    ev += [("damage", d) for d in log.get("crew_damage", []) if d["entity_id"] == eid]
    ev += [("heat", h) for h in log.get("heat_checks", []) if h["entity_id"] == eid]
    return sorted(ev, key=lambda e: e[1]["seq"])


def _sim_avoid_for_java_roll(unit, psr):
    """The sim's avoid target (``game_psr.assemble_pending_psrs``) for the
    triggers of a Java ``resolvePilotingRolls`` roll (the bridge's PSR record
    ``modifiers``: the first ``base_modifier_count`` are the base roll, the rest
    the triggers', an automatic trigger as AUTOMATIC_FAIL + its pilot value).
    Also checks Java's own number: the roll with the automatic results removed
    (``removeAutos``) is the avoid target the sim computes from the same
    triggers on the sim's base."""
    mods = psr["modifiers"][psr["base_modifier_count"]:]
    batch, i = [], 0
    while i < len(mods):
        m = mods[i]
        if m["value"] == AUTOMATIC_FAIL:
            nxt = mods[i + 1]
            assert nxt["desc"] == m["desc"], psr
            assert AUTOMATIC_PILOT_VALUE[m["desc"]] == nxt["value"], psr
            batch.append((m["desc"], None))
            i += 2
        else:
            batch.append((m["desc"], m["value"]))
            i += 1
    return assemble_pending_psrs(unit, batch)[1]


def _phase_starts(log):
    """The ``seq`` of the first record of each attack phase in one
    observation's roll log: the firing phase's first weapon hit and the
    physical phase's first attack (a skid's ``skid_*`` record is a movement
    event, not one)."""
    starts = []
    weapons = [r["seq"] for r in log.get("weapon_attacks", [])]
    physical = [r["seq"] for r in log.get("physical_attacks", [])
                if not r.get("attack_type", "").startswith("skid")]
    for seqs in (weapons, physical):
        if seqs:
            starts.append(min(seqs))
    return starts


def _apply_legs_blown_off(unit, log, eid, before_seq):
    """The legs of *eid* blown off in this observation's log before
    *before_seq* (a ``<LEG>_blown_off`` critical record), on the unit rebuilt
    from the observation before it: lost, and when the loss and the roll at
    *before_seq* are in the same phase (no phase starts between them) lost
    *this phase* (``Unit.blown_off_this_phase``: its hip slot counts, +2, and
    the leg is not yet bad, Java ``TWRulesPSR.legDamageModifiers``,
    TWRulesPSR.java:104-130, ``isLocationBad`` false while the leg is doomed);
    a leg lost in an earlier phase of the round is bad (+5). melee_trace
    2026-12-18: Princess's kick blew the left leg off, Java's fall roll
    5 + 2 (Left Leg Hip Actuator destroyed) + 5 (leg destroyed) = 12."""
    starts = _phase_starts(log)
    for c in log.get("crits", []):
        if c["entity_id"] != eid or c["seq"] >= before_seq:
            continue
        for name in c["crits_applied"]:
            if name not in ("LL_blown_off", "RL_blown_off"):
                continue
            loc = Location.LL if name == "LL_blown_off" else Location.RL
            unit.loc_destroyed[loc] = True
            unit.blown_off_locs.add(loc)
            if not any(c["seq"] < s < before_seq for s in starts):
                unit.locs_lost_this_phase.add(loc)
                unit.blown_off_this_phase.add(loc)


def _doomed(log, obs, eid, before_seq):
    """Evidence in the observation that the entity's crew was doomed before
    *before_seq*: a cockpit critical on it, or its head destroyed."""
    if any(c["entity_id"] == eid and c["seq"] < before_seq
           and any("ockpit" in name for name in c["crits_applied"])
           for c in log.get("crits", [])):
        return True
    for u in list(obs.get("units", [])) + list(obs.get("final_units", [])):
        if u["id"] == eid and any(a["location"] == "HD" and a["internal"] <= 0
                                  for a in u.get("armor", [])):
            return True
    return False


def _fall_height(java_unit, board):
    """Java's height for a fall in place (``doEntityFall(entity, roll)``):
    elevation + the hex's depth (0 on the ground and on a water bottom)."""
    return max(0, java_unit.get("elevation", 0) + board.water_depth(java_unit["x"], java_unit["y"]))


@pytest.mark.validation
@pytest.mark.usefixtures(*_RECORD_FIXTURES)      # collected for the parametrized lookup below
class TestCrewRollRecords:
    @pytest.mark.parametrize("fixture", _RECORD_FIXTURES)
    def test_every_pilot_roll_follows_the_sim_rule(self, fixture, request, megamek_dir):
        """Every pilot record against the sim's rule, walking the roll log in
        Java's order (``seq``): a consciousness roll's hit is one the preceding
        damage added and its target ``consciousness_number(hit)``; a wake-up's
        hit is the pilot's hits at that point; a fall-avoid target is the sim's
        ``fall_avoid_target`` for the failed piloting roll it follows (+ the
        fall height beyond one level); an ejection target is the sim's
        ``ejection_target``; pass iff roll >= target; each applied damage
        record's total is the running hits + its hits."""
        from tests.conftest import load_board_for_trace
        trace = request.getfixturevalue(fixture)
        board = load_board_for_trace(trace, megamek_dir)
        obs_list = _obs_list(trace)
        if not any("crew_rolls" in (o.get("roll_log") or {}) for o in obs_list):
            pytest.fail("the bridge's roll_log has no crew_rolls (pilot-damage entry)")
        ids = sorted({u["id"] for o in obs_list for u in o.get("units", [])})
        hits = {}                                   # entity -> pilot hits, Java's running count
        prev_units = {}
        kinds = {}
        for o in obs_list:
            log = o.get("roll_log") or {}
            units_now = _units_by_id(o)
            for eid in ids:
                java_before = prev_units.get(eid) or units_now.get(eid)
                if java_before is None:
                    continue
                h = hits.setdefault(eid, java_before.get("crit_state", {}).get("pilot_hits", 0))
                out = bool(java_before.get("crew_unconscious", False))
                shut = bool(java_before.get("shutdown", False))
                last_fail = None
                added = set()
                for kind, r in _seq_events(log, eid):
                    if kind == "psr":
                        last_fail = None if r["passed"] else r
                    elif kind == "heat":
                        if r["shutdown"]:
                            shut = True
                        if r["started_up"]:
                            shut = False
                    elif kind == "damage":
                        if r["applied"]:
                            # a pilot killed is at 6 hits whatever the damage took him
                            # to (Crew.setDead; crew.damage_crew): melee_trace
                            # 2026-12-18, 4 hits + a failed ejection's 3 = 6
                            assert r["total"] == min(h + r["hits"], crew.DEATH), (
                                fixture, o.get("round"), r, h)
                            added = set(range(h + 1, r["total"] + 1))
                            h = r["total"]
                            if h >= crew.DEATH:
                                # a dead pilot is not unconscious (crew.damage_crew;
                                # Java's ejection roll after an explosion that kills
                                # him has no +3: legged_prone_trace seeds 6 and 7,
                                # 2026-12-16)
                                out = False
                        else:
                            # Not applied: the crew is dead, ejected (abandoned) or
                            # doomed. A doomed crew's hits are 6 without a damage
                            # record (Crew.setDoomed, Crew.java:749-758: a cockpit
                            # critical or a destroyed head earlier in the log).
                            if r["total"] != h:
                                assert r["total"] == crew.DEATH and _doomed(log, o, eid, r["seq"]), (
                                    fixture, o.get("round"), r, h)
                                h = r["total"]
                            added = set()
                        kinds[("damage", r["source"])] = kinds.get(("damage", r["source"]), 0) + 1
                    else:
                        kinds[(r["kind"], r["roll"] >= 0)] = kinds.get((r["kind"], r["roll"] >= 0), 0) + 1
                        if r["kind"] == "consciousness":
                            assert r["hit"] in added, (fixture, o.get("round"), r, added)
                            assert r["target"] == crew.consciousness_number(r["hit"]), r
                            if r["roll"] >= 0 and not r["passed"]:
                                out = True
                        elif r["kind"] == "wake_up":
                            assert r["hit"] == h, (fixture, o.get("round"), r, h)
                            assert r["target"] == crew.consciousness_number(h), r
                            if r["passed"]:
                                out = False
                        elif r["kind"] == "fall_avoid":
                            # the failed piloting roll it follows, in Java's order
                            assert last_fail is not None, (fixture, o.get("round"), r)
                            unit = reconstruct_unit(java_before, unit_name(java_before))
                            unit.unconscious = out
                            unit.shutdown = shut
                            # a leg blown off earlier in this round (not in java_before)
                            _apply_legs_blown_off(unit, log, eid, last_fail["seq"])
                            if "modifiers" in last_fail:
                                # an end-of-phase roll (resolvePilotingRolls): Java's
                                # assembled roll, its triggers fed to the sim's rule
                                want = _sim_avoid_for_java_roll(unit, last_fail)
                            else:
                                failed = (last_fail["target_number"] if last_fail["roll"] >= 0
                                          else None)
                                want = crew.fall_avoid_target(unit, failed)
                            height = _fall_height(java_before, board)
                            if want < crew.AUTOMATIC_FAIL and height > 1:
                                want += height - 1
                            assert r["target"] == want, str((
                                fixture, o.get("round"), eid, "fall_avoid", r, "after", last_fail,
                                "sim", want, "unit before", {k: java_before.get(k) for k in (
                                    "x", "y", "prone", "shutdown", "crew_unconscious", "elevation")},
                                "psrs", [p for p in log.get("psrs", []) if p["entity_id"] == eid],
                                "hit_locations", [x for x in log.get("hit_locations", [])
                                                  if x["entity_id"] == eid],
                                "crits", [x for x in log.get("crits", []) if x["entity_id"] == eid]))
                            if want >= IMPOSSIBLE:
                                assert r["roll"] == -1 and not r["passed"], r
                            last_fail = None
                        elif r["kind"] == "eject":
                            java_at = units_now.get(eid) or next(
                                (u for u in o.get("final_units", []) if u["id"] == eid), java_before)
                            unit = reconstruct_unit(java_at, unit_name(java_at))
                            unit.unconscious = out
                            assert r["target"] == crew.ejection_target(unit, board), (r, fixture)
                        if r["roll"] >= 0:
                            assert r["passed"] == (r["roll"] >= r["target"]), r
                hits[eid] = h
                if eid in units_now:
                    got = units_now[eid].get("crit_state", {}).get("pilot_hits", h)
                    assert got == h, (fixture, o.get("round"), eid, got, h)
            prev_units = {**prev_units, **units_now}
        print(fixture, sorted(kinds.items()))
        floor = _RECORD_FLOORS[fixture]
        assert all(kinds.get(k, 0) >= n for k, n in floor.items()), (fixture, floor, kinds)


@pytest.mark.validation
class TestUnconsciousRlUnit:
    def test_stands_still_is_kicked_at_minus_four_and_wakes(self, pilot_ko_rl_trace):
        obs_list = _obs_list(pilot_ko_rl_trace)
        rl_id = obs_list[0]["active_entity_id"]
        _require_crew_injection(obs_list, rl_id, 2)
        board = None
        ko_rounds = kicks = wakes = 0
        shot_diffs, aimed = [], []
        for i, o in enumerate(obs_list):
            fr = o.get("firing_report") or {}
            st = fr.get("rl_entity")
            if not st or not st.get("immobile") or st.get("shutdown"):
                continue
            ko_rounds += 1
            # the server stood it still (with the bridge's autoWakePilot on, T-361, the
            # client was offered moves all the same)
            assert st["moved"] == "MOVE_NONE" and st["delta_distance"] == 0
            opp = fr.get("opp_entity")
            units = _phase_units(o)
            me = _alive(reconstruct_unit(units[rl_id], unit_name(units[rl_id])))
            set_firing_state(me, st)
            me.unconscious = True
            en_id = opp["entity_id"]
            en = _alive(reconstruct_unit(units[en_id], unit_name(units[en_id])))
            set_firing_state(en, opp)
            if board is None:
                from tests.test_val_leg_loss import _board
                board = _board()
            log = o.get("roll_log") or {}
            # Princess's weapons at the immobile unit: the sim's to-hit number
            # (-4 immobile; aiming at the body adds nothing) and, for an aimed
            # shot that hit its location (roll -1, Princess.java:1054-1137),
            # the location the sim's Princess aims at (firing.aimed_shot_location).
            los = LosTable(board) if board is not None else None
            for a in log.get("weapon_attacks", []):
                if a["attacker_id"] != en_id or a["target_id"] != rl_id:
                    continue
                w = next(w for w in en.template.weapons if w.name == a["weapon_name"])
                sim_tn = compute_to_hit(en, me, w, board, los)
                if a["to_hit_tn"] != sim_tn:
                    shot_diffs.append((o.get("round"), a, "sim", sim_tn))
            from tests.sim_validation.test_roll_log import _aimed_shot_errors
            for x in log.get("hit_locations", []):
                if x["entity_id"] == rl_id and x["roll"] == -1:
                    aimed.append((o.get("round"), x, _aimed_shot_errors(o, x)))
            for a in physical_phase_attacks(log):
                if a["attacker_id"] == en_id and a["attack_type"] in _KICK_LEG:
                    # a fall earlier in the round (weapon damage) leaves it prone
                    # by the physical phase: the roll log's order (seq) says so
                    fell = [p for p in log.get("psrs", []) if p["entity_id"] == rl_id
                            and not p["passed"] and p["fall_facing"] >= 0 and p["seq"] < a["seq"]]
                    if fell:
                        me.prone, me.facing = True, fell[-1]["fall_facing"]
                    assert a["to_hit_tn"] == compute_kick_tn(
                        en, me, _KICK_LEG[a["attack_type"]], board), a
                    kicks += 1
            for p in (o.get("roll_log") or {}).get("psrs", []):
                if p["entity_id"] == rl_id:
                    assert p["roll"] == -1 and not p["passed"], p   # IMPOSSIBLE, no dice
            for r in crew_rolls_of([o], rl_id):
                if r["kind"] == "fall_avoid":
                    assert r["roll"] == -1 and not r["passed"]      # the hit without a roll
                if r["kind"] == "wake_up" and r["roll"] >= 0:   # -1: KO this round, no roll
                    wakes += 1
        assert ko_rounds >= 1 and kicks >= 1 and wakes >= 1
        assert not shot_diffs, shot_diffs
        assert not [a for a in aimed if a[2]], aimed
        assert len(aimed) >= 1, "no aimed shot hit its location (coverage.pilot_ko_rl)"
        print(f"aimed shots that hit their location: {len(aimed)}")


@pytest.mark.validation
class TestUnconsciousPrincess:
    def test_stays_put_holds_fire_and_is_hit_at_minus_four(self, pilot_ko_princess_trace):
        obs_list = _obs_list(pilot_ko_princess_trace)
        rl_id = obs_list[0]["active_entity_id"]
        opp_id = next(u["id"] for u in obs_list[0]["units"] if u["id"] != rl_id)
        _require_crew_injection(obs_list, opp_id, 3)
        board = None
        out_rounds = shots = wakes = 0
        for o in obs_list:
            fr = o.get("firing_report") or {}
            st = fr.get("opp_entity")
            if not st or not st.get("immobile") or st.get("shutdown"):
                continue
            out_rounds += 1
            assert st["moved"] == "MOVE_NONE"
            log = o.get("roll_log") or {}
            assert not [a for a in log.get("weapon_attacks", []) if a["attacker_id"] == opp_id]
            assert not [a for a in physical_phase_attacks(log) if a["attacker_id"] == opp_id]
            units = _phase_units(o)
            me = _alive(reconstruct_unit(units[rl_id], unit_name(units[rl_id])))
            set_firing_state(me, fr["rl_entity"])
            en = _alive(reconstruct_unit(units[opp_id], unit_name(units[opp_id])))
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
            # The RL unit fires through PrincessFireProxy, which skips the aiming
            # step (PrincessFireProxy.java:107-133): never an aimed shot (roll -1)
            assert not [x for x in log.get("hit_locations", [])
                        if x["entity_id"] == opp_id and x["roll"] == -1], log.get("hit_locations")
            for r in crew_rolls_of([o], opp_id):
                if r["kind"] == "wake_up":
                    assert r["target"] == crew.consciousness_number(r["hit"]), r
                    wakes += r["roll"] >= 0
        assert out_rounds >= 1 and shots >= 1 and wakes >= 1


@pytest.mark.validation
@pytest.mark.usefixtures("aimed_shot_trace", "pilot_ko_rl_trace", "aim_cover_water_trace",
                         "pilot_ko_princess_trace", "roll_log_trace")
class TestAimDecisions:
    """Princess's aimed shots, both directions, per weapon hit
    (``test_roll_log.validate_aim_decisions``: the bridge records on every
    hit-location record whether Java aimed and at what). The sim aims exactly
    where Java does: at an immobile target without partial cover, with a
    weapon that can aim; never at one with cover (Princess.
    checkForEnhancedTargeting, allowCoverEnhancedTargeting false); the RL unit
    never."""

    _FIXTURES = ("aimed_shot_trace", "pilot_ko_rl_trace", "aim_cover_water_trace",
                 "pilot_ko_princess_trace", "roll_log_trace")

    @pytest.fixture(scope="class")
    def results(self, request, megamek_dir):
        from tests.conftest import load_board_for_trace
        from tests.sim_validation.test_roll_log import validate_aim_decisions
        out = {}
        for name in self._FIXTURES:
            trace = request.getfixturevalue(name)
            out[name] = validate_aim_decisions(trace.steps, load_board_for_trace(trace, megamek_dir))
            print(name, out[name].hits, sorted(out[name].counts.items()))
        return out

    @pytest.mark.parametrize("name", _FIXTURES)
    def test_sim_aims_where_java_does(self, results, name):
        res = results[name]
        assert res.hits >= 1, name
        assert not res.errors, "\n".join(res.errors[:10])

    def test_coverage(self, results):
        # Java aims and the sim with it (aimed records, also the aim rolls off 6-8)
        assert results["aimed_shot_trace"].counts.get("java_aimed", 0) >= 1
        assert results["pilot_ko_rl_trace"].counts.get("java_aimed", 0) >= 1
        # an immobile target with cover, a weapon that could aim: neither aims
        assert results["aim_cover_water_trace"].counts.get("immobile_cover", 0) >= 1
        # the RL unit's hits at an immobile Princess: never aimed
        assert results["pilot_ko_princess_trace"].counts.get("rl_hit", 0) >= 1


@pytest.mark.validation
class TestWaterEntryTarget:
    """Java's water-entry piloting roll (``Entity.checkWaterMove``): the base
    roll + -1 (depth 1) / 0 (depth 2) / +1 (deeper). Every such record of
    ``water_entry_trace`` against the sim's ``Unit.base_piloting_target`` of
    the unit as the previous observation showed it, + ``water_psr_modifier``
    of the depth Java names in the trigger."""

    def test_every_water_roll(self, water_entry_trace):
        import re
        from megamek_gym.sim.movement import water_psr_modifier
        obs_list = _obs_list(water_entry_trace)
        prev, n = {}, 0
        for o in obs_list:
            for p in (o.get("roll_log") or {}).get("psrs", []):
                m = re.search(r"entering Depth (\d+) Water", p["trigger"])
                if not m or p["entity_id"] not in prev:
                    continue
                ju = prev[p["entity_id"]]
                unit = reconstruct_unit(ju, unit_name(ju))
                want = unit.base_piloting_target() + water_psr_modifier(int(m.group(1)))
                assert p["target_number"] == want, (o.get("round"), p, want)
                n += 1
            prev.update(_units_by_id(o))
        assert n >= 1


@pytest.mark.validation
class TestGameEndPhase:
    """Java ends the game only in the END phase (TWPhaseEndManager END ->
    ``gameManager.victory()``; RLGameRunner ends the episode on the VICTORY
    phase): after a kill in the firing phase the survivor's heat phase is
    played, and its rolls are in the terminal observation. The sim does the
    same since the second review round (``Game.step``; no-JVM:
    ``test_pilot_damage.py::TestGameEnd``)."""

    def test_heat_phase_after_a_firing_kill(self, hot_kill_trace):
        term = next(s.raw_obs for s in hot_kill_trace.steps if s.raw_obs.get("terminated"))
        log = term["roll_log"]
        final = {u["id"]: u for u in term["final_units"]}
        dead = [i for i, u in final.items() if u.get("destroyed")]
        alive = [i for i, u in final.items() if not u.get("destroyed")]
        assert len(dead) == 1 and len(alive) == 1, final
        kill_seq = max(a["seq"] for a in log["weapon_attacks"] if a["target_id"] == dead[0])
        heat = [h for h in log["heat_checks"] if h["entity_id"] == alive[0]]
        assert heat and all(h["seq"] > kill_seq for h in heat), (heat, kill_seq)
        h = heat[0]
        assert 14 <= h["heat"] < 30 and h["shutdown_tn"] == 4 + ((h["heat"] - 14) // 4) * 2, h
        assert h["shutdown"] == (h["shutdown_roll"] < h["shutdown_tn"])
        # the shutdown of a standing mek rolls the reactor-shutdown piloting roll
        # (HeatResolver.java:680-688), also after the game is decided
        if h["shutdown"]:
            assert any("reactor shutdown" in p["trigger"] for p in log["psrs"]
                       if p["entity_id"] == alive[0] and p["seq"] > kill_seq), log["psrs"]
        assert term.get("game_outcome") == "WIN" and term.get("round") == 1


# The roll log of melee_trace's round 4 (2026-12-18 validation run, entity 1):
# Princess's kick lands on the rear left leg, its critical roll of 12 blows the
# leg off, the automatic "leg destroyed" roll fails, the fall roll's target is
# Java's 5 + 2 (Left Leg Hip Actuator destroyed) + 5 (leg destroyed) + 0 = 12.
_BLOWN_OFF_KICK_LOG = {
    "physical_attacks": [{"attacker_id": 0, "target_id": 1, "attack_type": "kick_left",
                          "hit": True, "seq": 14}],
    "crits": [{"entity_id": 1, "location": "LL", "roll": 12, "num_crits": 0,
               "crits_applied": ["LL_blown_off"], "seq": 15}],
}
_BLOWN_OFF_KICK_PSR = {
    "entity_id": 1, "trigger": "leg destroyed", "target_number": AUTOMATIC_FAIL, "roll": -1,
    "passed": False, "seq": 16, "base_modifier_count": 2,
    "modifiers": [{"value": 5, "desc": "Base piloting skill"},
                  {"value": 2, "desc": "Left Leg Hip Actuator destroyed"},
                  {"value": AUTOMATIC_FAIL, "desc": "leg destroyed"},
                  {"value": 5, "desc": "leg destroyed"},
                  {"value": 0, "desc": "was kicked"}]}


def _intact_trebuchet():
    from megamek_gym.sim.unit import UNIT_TEMPLATES, Unit
    return Unit(UNIT_TEMPLATES["Trebuchet TBT-5S"], entity_id=1, owner=1)


def test_leg_blown_off_this_phase_reaches_the_fall_roll():
    """No JVM: the validator's rebuild of the unit before the round gets the
    leg its log blew off in the phase of the roll, so the sim's avoid target is
    Java's 12 (the hip's +2 of a leg lost this phase); without the rebuild 10,
    the failure of the 2026-12-18 validation run."""
    bare = _intact_trebuchet()
    assert _sim_avoid_for_java_roll(bare, _BLOWN_OFF_KICK_PSR) == 10
    unit = _intact_trebuchet()
    _apply_legs_blown_off(unit, _BLOWN_OFF_KICK_LOG, 1, _BLOWN_OFF_KICK_PSR["seq"])
    assert _sim_avoid_for_java_roll(unit, _BLOWN_OFF_KICK_PSR) == 12


def test_leg_blown_off_in_an_earlier_phase_is_bad():
    """No JVM: a leg blown off before a phase starts (here the physical
    phase's first attack) is a destroyed leg in that phase's roll: +5 in the
    base, no hip term (TWRulesPSR.java:104-130)."""
    log = {"weapon_attacks": [{"attacker_id": 0, "seq": 3}],
           "physical_attacks": [{"attack_type": "kick_left", "seq": 10}],
           "crits": [{"entity_id": 1, "crits_applied": ["LL_blown_off"], "seq": 5}]}
    unit = _intact_trebuchet()
    _apply_legs_blown_off(unit, log, 1, 12)
    assert unit.leg_bad(1) and Location.LL not in unit.blown_off_this_phase
    assert unit.base_piloting_target() == 5 + 5
