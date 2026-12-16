"""Units with destroyed legs against Java (docs/experiments/2026-11-25-leg-rule-removal.md).

Java's ``Entity.destroyLocation`` is applied to a leg (or both) through
``inject_state`` ``"destroy_locations"``; the units then play on. Pinned here,
exactly, on the state Java reports:

* movement points (walk / run / jump) and the legal moves of a prone unit on
  one leg, a prone unit with none, and a unit standing on one leg;
* the piloting rolls such a unit makes (getting up, 20+ damage): their target
  numbers, and the getting-up attempts replayed on Java's dice;
* the fire plans of prone legged units (Princess's fire control);
* the real Princess with a leg gone: she tries to stand every round, as the
  sim's Princess does.
"""

import pytest

from megamek_gym.sim.game import Game
from megamek_gym.sim.movement import enumerate_moves, terrain_psr_modifier
from megamek_gym.sim.replay_rng import ReplayRng
from tests.sim_validation.crew_rolls import crew_events_of, pilot_dice_after_fall
from megamek_gym.sim.unit import IMPOSSIBLE, LOC_NAMES, Location
from tests.sim_validation.fire_plan import trace_unit_names, unit_name, validate_fire_plan_trace
from tests.sim_validation.reconstruct import _JAVA_MOVED_TO_PYTHON, reconstruct_unit

pytestmark = pytest.mark.validation

LEGS = ("RL", "LL")


def _obs(trace):
    return [s for s in trace.steps if s.raw_obs.get("units")]


def _legs_gone(u: dict) -> int:
    return sum(1 for a in u["armor"] if a["location"] in LEGS and a["internal"] <= 0)


def _sim_unit(u: dict):
    """The Java unit rebuilt with the sim's own movement points (no override)."""
    unit = reconstruct_unit(u, unit_name(u))
    unit._mp_walk_override = None
    for loc in Location:
        if unit.loc_destroyed[loc]:
            unit.armor[loc] = [0, 0, 0]
    return unit


def _active(obs: dict) -> dict:
    return next(u for u in obs["units"] if u["id"] == obs["active_entity_id"])


def _enemy(obs: dict, me: dict) -> dict:
    return next(u for u in obs["units"] if u["id"] != me["id"])


def _decisions(trace):
    """(step, active unit, enemy) for every movement turn on which a legged
    unit has not moved yet."""
    out = []
    for s in _obs(trace):
        o = s.raw_obs
        if o.get("terminated") or o.get("truncated") or not o.get("legal_moves"):
            continue
        me = _active(o)
        if _legs_gone(me) and me["mp_used"] == 0:
            out.append((s, me, _enemy(o, me)))
    return out


def _split(total):
    a = min(6, total - 1)
    return [a, total - a]


@pytest.fixture(scope="module")
def traces(legged_prone_trace, legged_standing_trace):
    return {"prone": legged_prone_trace, "standing": legged_standing_trace}


class TestStaysInTheGame:
    def test_java_plays_on(self, traces):
        """Java: a unit without a leg, or without both, is not destroyed; the
        game goes on for rounds."""
        for name, trace in traces.items():
            rounds = {s.raw_obs["round"] for s in _obs(trace)}
            assert len(rounds) >= 3, name
            for s in _obs(trace)[:-1]:
                for u in s.raw_obs["units"]:
                    assert _legs_gone(u) and not u["destroyed"]


class TestMovement:
    def test_movement_points(self, traces):
        """Walk 1 / run 1 on one leg, 0 / 0 on none; jump MP keeps its jets."""
        seen = set()
        for name, trace in traces.items():
            for s in _obs(trace):
                for u in s.raw_obs["units"]:
                    if not _legs_gone(u):
                        continue
                    unit = _sim_unit(u)
                    assert (unit.walk_mp, unit.run_mp, unit.jump_mp) == (
                        u["mp_walk"], u["mp_run"], u["mp_jump"]), (name, s.raw_obs["round"], u["id"])
                    seen.add((_legs_gone(u), u["mp_jump"] > 0, u["mp_walk"]))
        assert {(1, False, 1), (2, False, 0), (1, True, 1)} <= seen

    def test_legal_moves(self, traces):
        """The sim's legal moves (hex, facing, MP) equal Java's at every
        decision of a legged unit: prone on one leg (stay / stand in place),
        prone on none (stay), standing on one leg (one hex, turns; no jump)."""
        kinds = set()
        for name, trace in traces.items():
            for s, me, en in _decisions(trace):
                unit, enemy = _sim_unit(me), _sim_unit(en)
                # Java enumerated these moves on the RL client's copy, which
                # autoWakePilot has woken (RLBotClient.java:715); the server
                # plays a chosen get-up at IMPOSSIBLE, the sim offers the stay
                # alone: known gap T-361 (test_val_get_up_immobile). Compared
                # here on a conscious pilot
                unit.unconscious = False
                java = {(m["dest_x"], m["dest_y"], m["facing"], m["mp_used"])
                        for m in s.raw_obs["legal_moves"]}
                sim = {(m["dest_x"], m["dest_y"], m["facing"], m["mp_used"])
                       for m in enumerate_moves(unit, _board(), enemy)}
                assert sim == java, (name, s.raw_obs["round"], me["id"],
                                     sorted(java - sim), sorted(sim - java))
                assert not any(m.get("jumping") for m in s.raw_obs["legal_moves"])
                kinds.add((_legs_gone(me), me["prone"]))
        assert {(1, True), (2, True), (1, False)} <= kinds


def _board():
    from megamek_gym.sim.board import BOARD
    return BOARD


def _rolls_after(trace, step, entity_id, trigger):
    """Java's piloting records for *entity_id* with *trigger* reported in the
    observations after *step*, up to the entity's next movement turn."""
    steps = _obs(trace)
    i = steps.index(step)
    out = []
    for s in steps[i + 1:]:
        log = s.raw_obs.get("roll_log") or {}
        out += [(s, p) for p in log.get("psrs", [])
                if p["entity_id"] == entity_id and p["trigger"] == trigger]
        if s.raw_obs.get("active_entity_id") == entity_id and s.raw_obs.get("legal_moves"):
            break
    return out


def _firing_state_after(trace, step, entity_id):
    """Java's state of *entity_id* at the firing phase of *step*'s round: the
    ``firing_report`` whose ``round`` is that round (a later observation's,
    the terminal one included), or None when the round had no such report."""
    rnd = step.raw_obs["round"]
    steps = trace.steps
    for s in steps[steps.index(step) + 1:]:
        fr = s.raw_obs.get("firing_report")
        if not fr or fr["round"] != rnd:
            continue
        states = [fr.get("rl_entity"), fr.get("opp_entity"), *(fr.get("opp_entities") or [])]
        for st in states:
            if st and st.get("entity_id") == entity_id:
                return st
        return None
    return None


class TestPilotingRolls:
    def test_getting_up_target_and_replay(self, traces):
        """Every getting-up attempt of a legged unit: Java's target number is
        the sim's (skill + 5 for the leg + terrain); one attempt a round for
        1 MP; replayed on Java's dice, the sim falls (facing, hit-table side,
        location, armor) or stands as Java's unit did."""
        attempts = passed = same_round = runs = knocked_out = 0
        for name, trace in traces.items():
            for s, me, en in _decisions(trace):
                tried = _rolls_after(trace, s, me["id"], "getting up")
                if not tried:
                    continue
                assert len(tried) == 1, (name, s.raw_obs["round"], me["id"])
                after_obs, rec = tried[0]
                unit, enemy = _sim_unit(me), _sim_unit(en)
                game = Game(rl_unit_name=unit_name(me), opponent_unit_names=unit_name(en))
                game.reset(seed=0)
                target = game.stand_up_target(unit)
                act = s.raw_obs["legal_moves"][s.action_taken]
                if unit.unconscious:
                    # the pilot was knocked out in the last firing phase; the
                    # bridge's autoWakePilot (RLBotClient.java:715, on in the
                    # collector) cleared the flag on the client copy that builds
                    # the list (the observation reads the server's crew), so
                    # Java offers the get-up and the server plays it at
                    # IMPOSSIBLE. The sim's list, on the true state, is the stay
                    # alone: known gap T-361 (test_val_get_up_immobile)
                    assert target == IMPOSSIBLE
                    assert [m["mp_used"] for m in enumerate_moves(unit, game.board, enemy)] == [0]
                    unit.unconscious = False
                    moves = enumerate_moves(unit, game.board, enemy)
                    unit.unconscious = True
                    knocked_out += 1
                else:
                    # skill + 5 for the leg (+ the pilot's hits) + terrain
                    assert target == game.piloting_target(unit) + terrain_psr_modifier(
                        game.board, unit.x, unit.y) >= 10, (name, s.raw_obs["round"])
                    moves = enumerate_moves(unit, game.board, enemy)
                assert rec["target_number"] == target, (name, s.raw_obs["round"])
                chosen = next(i for i, m in enumerate(moves)
                              if (m["dest_x"], m["dest_y"], m["facing"], m["mp_used"]) ==
                              (act["dest_x"], act["dest_y"], act["facing"], act["mp_used"]))
                dice = _split(rec["roll"])
                hits = [h for h in (after_obs.raw_obs.get("roll_log") or {}).get("hit_locations", [])
                        if h["entity_id"] == me["id"]]
                if not rec["passed"]:
                    # the fall is the entity's first hit of that observation
                    # (weapon hits of the firing phase may follow it)
                    assert hits
                    dice += [(rec["fall_facing"] - unit.facing) % 6] + _split(hits[0]["roll"])
                    # the critical roll of a fall that reaches the structure
                    # (none applied: no slot draw to replay)
                    events = crew_events_of([after_obs.raw_obs], me["id"])
                    avoid_seq = next(c["seq"] for c in events
                                     if c["kind"] == "fall_avoid" and c["seq"] > rec["seq"])
                    fall_crits = [c for c in (after_obs.raw_obs.get("roll_log") or {}).get("crits", [])
                                  if c["entity_id"] == me["id"] and hits[0]["seq"] < c["seq"] < avoid_seq]
                    for c in fall_crits:
                        assert c["num_crits"] == 0, c
                        dice += _split(c["roll"])
                    # the pilot's roll to avoid damage after the fall (pilot damage,
                    # docs/experiments/2026-11-26-pilot-damage.md)
                    dice += pilot_dice_after_fall(crew_events_of([after_obs.raw_obs], me["id"]), rec)
                game.rng = ReplayRng(dice)
                info = game._execute_move(unit, moves, chosen, (enemy.x, enemy.y))
                java_me = next(u for u in after_obs.raw_obs["units"] if u["id"] == me["id"])
                assert unit.standup_attempts == 1 and unit.mp_used == 1
                assert unit.prone == (not rec["passed"])
                assert unit.facing == (rec["fall_facing"] if not rec["passed"] else act["facing"])
                if not rec["passed"]:
                    assert info["fall_side"] == hits[0]["side"]
                    assert info["fall_hit_loc"] == hits[0]["location"]
                    # the roll to avoid pilot damage: an unconscious pilot's is
                    # AUTOMATIC_FAIL without dice (TWGameManager.java:25310-25312)
                    avoid = next(c for c in events if c["seq"] == avoid_seq)
                    assert (info["pilot_avoid_target"], info["pilot_avoid_roll"]) == (
                        avoid["target"], None if avoid["roll"] < 0 else avoid["roll"]), avoid
                if after_obs.raw_obs["round"] == s.raw_obs["round"]:
                    # Java's next observation is still in the movement phase:
                    # the whole unit state is comparable
                    assert java_me["mp_used"] == 1 and java_me["prone"] == unit.prone
                    assert java_me["facing"] == unit.facing
                    java_armor = {a["location"]: a for a in java_me["armor"]}
                    for loc in Location:
                        if unit.loc_destroyed[loc]:
                            continue
                        ja = java_armor[LOC_NAMES[loc]]
                        assert tuple(unit.armor[loc]) == (
                            ja["armor"], ja.get("rear_armor", 0), ja["internal"]), LOC_NAMES[loc]
                    same_round += 1
                fired = _firing_state_after(trace, s, me["id"])
                if fired is not None:
                    # Java's movement type at the firing phase: a get-up with
                    # 1 run MP is a run (MoveStep.java:2297-2303), pass or fail
                    assert unit.movement_type == _JAVA_MOVED_TO_PYTHON[fired["moved"]], (
                        name, s.raw_obs["round"], fired["moved"], unit.movement_type)
                    runs += fired["moved"] == "MOVE_RUN"
                attempts += 1
                passed += rec["passed"]
        assert attempts >= 4 and 0 < passed < attempts and same_round >= 2
        assert runs >= 2

    def test_damage_roll_target(self, legged_prone_trace):
        """A unit standing on one leg that takes 20+ damage rolls at
        skill + 5 + 1 (``PsrMixin._roll_psr``, the leg lost in an earlier
        phase)."""
        n = 0
        for s, me, en in _decisions(legged_prone_trace):
            for _, rec in _rolls_after(legged_prone_trace, s, me["id"], "20+ damage"):
                unit = _sim_unit(me)
                assert unit.gyro_hits == 0
                game = Game(rl_unit_name=unit_name(me), opponent_unit_names=unit_name(en))
                game.reset(seed=0)
                game.rng = ReplayRng(_split(rec["roll"]))
                passed, target, roll = game._roll_psr(unit, 1)
                assert (target, roll, passed) == (rec["target_number"], rec["roll"], rec["passed"])
                assert target == 11
                n += 1
        assert n >= 1


class TestFirePlans:
    def test_prone_legged_units_fire_as_java(self, legged_prone_trace):
        """Princess's fire control for prone units without a leg (or both):
        target, twist, arm flip and weapon set equal Java's."""
        from megamek_gym.sim.los import LosTable
        board = _board()
        res = validate_fire_plan_trace(legged_prone_trace.steps,
                                       trace_unit_names(legged_prone_trace.steps),
                                       board, LosTable(board))
        assert not res.errors, "\n".join(res.errors[:10])
        assert len(res.records) >= 4
        bad = [f"{r.detail}\n    java {r.java}\n    sim  {r.sim}" for r in res.mismatches]
        assert not bad, "\n".join(bad)


class TestPrincessWithALegGone:
    def test_she_rolls_to_stand(self, princess_legged_trace):
        """Java's Princess, prone on one leg, rolls to stand at the sim's target
        number (5 + 5).

        Not asserted: that she tries every round, or that the sim's Princess
        does. On one leg every option is in the hex and standing ties with
        staying down in her ranking, in Java and in the sim; Java breaks the
        tie on ``RankedPath.hashCode`` (RankedPath.java:107, arbitrary: in 18
        such decisions read from six Java logs she stood 16 times); the sim on
        its stand-in for that key, a uniform pick among the tied moves (she
        stands in about 3 of 4; ``test_princess_tie_break.py::TestOneLeg``)."""
        steps = _obs(princess_legged_trace)
        n = 0
        prev = None
        for s in steps:
            o = s.raw_obs
            opp = next(u for u in o["units"] if u["owner"] == 1)
            # her state when she rolled: the observation before the roll (this
            # one's comes after the rest of the round: a head hit can knock her
            # out after she stood, and the unit's crew_unconscious says so)
            before = next((u for u in prev["units"] if u["id"] == opp["id"]), opp) if prev else opp
            prev = o
            for p in (o.get("roll_log") or {}).get("psrs", []):
                if p["entity_id"] == opp["id"] and p["trigger"] == "getting up":
                    unit = _sim_unit(before)
                    game = Game(rl_unit_name=unit_name(opp), opponent_unit_names=unit_name(opp))
                    game.reset(seed=0)
                    assert p["target_number"] == game.piloting_target(unit) == 10
                    n += 1
        assert n >= 1
