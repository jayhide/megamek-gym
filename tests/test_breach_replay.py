"""Hull breach on Java's dice (no JVM): 1,523 episodes of 460 stored Java games
replayed through the sim's fall, exposure and damage code (1,375) and through
the sim's move execution (1,485: ``Game._execute_move``,
``_resolve_movement_end``; ``TestMoveReplay``), among them the 77 moves with
Java's roll for running with a damaged hip or gyro (``TestRunningWithDamage``).

``tests/data/breach_episodes.json.gz`` (``java_corpus.py breach-episodes``;
megamek ``rl-building-fields`` ``4df46c5cb8``, the raw observations of the sets
``ac10`` / ``topup`` / ``skid``) holds every unit-log of those games that
``breach_replay.extract_episodes`` takes: water entries, falls into water and
on land, get-up rolls, and the piloting rolls a flooded leg queues for the end
of the movement phase.  ``breach_replay.replay`` runs the sim's own functions
on Java's records in the order of the roll log's sequence numbers and compares
the unit with Java's next observation; see the module for what is checked.
Two-sided: 1,232 of the episodes have no breach record in Java, and the sim
must not breach anything in them either.

What the stored games cannot pin, and what covers it:

* a breach roll after **weapon or kick damage**: in all 460 games every breach
  record follows a piloting roll (a fall, a water entry, a skid's end); weapon
  fire reaches a wet location only in underwater combat, which the sim does
  not have (docs/sim-status.md), and the dual-bot games have no kicks.  The
  roll sits in the one damage function all sources share
  (``firing.apply_damage``); rule tests from source:
  ``tests/test_hull_breach.py::TestDamagePath``.
* a **head** or **center-torso** breach played on (the unit is destroyed; the
  six head / 32 center-torso breaches of the sets are in logs with weapon fire
  or a skid, or end the game), an ammunition explosion in a wet location, a
  critical hit on a slot of a breached location other than a heat sink:
  ``tests/test_hull_breach.py`` (from source).
* skids and falls after weapon fire in the same log: not replayed
  (``meta.skipped``); the breaches at a skid's end are the exposure check of
  ``MovementPhaseMixin._execute_move``, rule-tested.

Two replays.  ``breach_replay.replay`` (``TestReplay``, the 1,375 episodes
without a jump's landing-with-damage roll or a run's roll with a damaged hip
or gyro) calls the sim's fall and exposure
functions itself, record by record.  ``breach_replay.replay_move``
(``TestMoveReplay``) hands the unit's move, as Java's legal-move list and
later records identify it (``breach_replay.own_move``), to
``Game._execute_move`` and the rolls of the end of the movement phase to
``Game._resolve_movement_end``: the path a game takes, with the fall height,
the exposure of each step, a jump's dry locations and its landing rolls, the
movement type and the order of all rolls coming from the sim's own code.

Entry: docs/experiments/2026-11-29-hull-breach.md.
"""
from __future__ import annotations

import copy
import gzip
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path

import pytest

from megamek_gym.sim import breach as breach_rules
from megamek_gym.sim.game_psr import PsrMixin
from megamek_gym.sim.unit import Unit
from tests.sim_validation import breach_replay as BR
from tests.sim_validation import corpus as C

FIXTURE = Path(__file__).parent / "data" / "breach_episodes.json.gz"
N_CHUNKS = 8

pytestmark = pytest.mark.skipif(
    not FIXTURE.exists()
    or not (C.REPO.parent / "megamek").exists() and not (C.REPO / "megamek").exists(),
    reason="fixture or the megamek board files are missing")

# What the fixture holds, written by hand (a rebuilt fixture cannot move it)
RECORDS = {
    "psrs:fail": 394, "psrs:pass": 1280, "hit_locations": 394,
    "breaches:roll:damage": 128, "breaches:breach:damage": 41, "breaches:breach:exposure": 92,
    "crits": 100, "crew_rolls": 572, "crew_damage": 178, "end_of_movement": 14,
}
# How the height of the 99 water-entry falls is had (breach_replay.replay).
# Of the 42 "moving_fall" episodes 38 are a walk's first step off a bank and 4
# the landing of a one-hex jump (the move record says which): the height is 1
# either way, off the bank or from the surface to the floor.
HEIGHTS = {"none": 1276, "moving_fall": 42, "java damage": 57}
# The unit's move, as Java's records identify it (breach_replay.own_move), or
# why they do not
MOVES = {"jump": 682, "walk": 546, "get-up fall": 219, "first step": 38,
         "several paths to the unit's next state": 24,
         "water-entry fall: the hex left is not in the record": 14}
# Known differences of the sim's fall on a step of a walk that the move replay
# sets aside, by name (older than the breach port; docs/TODO.md T-047; former backlog row of 2026-11-30)
MOVE_RESIDUAL = {"MP at a fall on a step": 20, "movement type after a fall on a step": 1}


@lru_cache(maxsize=1)
def _fixture() -> dict:
    with gzip.open(FIXTURE, "rt") as f:
        return json.load(f)


def _episodes() -> list[dict]:
    """The episodes ``breach_replay.replay`` takes (the others hold a roll
    only the move replay knows: ``move_only``)."""
    return [ep for ep in _fixture()["episodes"] if not ep.get("move_only")]


def _with_move() -> list[dict]:
    return [ep for ep in _fixture()["episodes"] if "move" in ep]


def _move_kind(ep: dict) -> str:
    mv = ep.get("move")
    if mv is None:
        return ep["no_move"]
    return ("jump" if mv["is_jump"] else "get-up fall" if mv.get("any")
            else "first step" if mv.get("first_step") else "walk")


def _replay_moves(episodes) -> tuple[list[str], Counter]:
    errors: list[str] = []
    residual: list[str] = []
    for ep in episodes:
        errors += BR.replay_move(ep, C.board_for(ep["board"]), residual)
    return errors, Counter(residual)


def _replay_all(episodes=None) -> tuple[list[str], Counter]:
    errors: list[str] = []
    how: Counter = Counter()
    for ep in episodes if episodes is not None else _episodes():
        errs, h = BR.replay(ep, C.board_for(ep["board"]))
        errors += errs
        how[h] += 1
    return errors, how


def _with_breach(n: int = 40) -> list[dict]:
    """Episodes with a breach roll or a breach in Java's record."""
    return [ep for ep in _episodes()
            if any(k == "breaches" for k, _ in ep["recs"])][:n]


class TestFixture:
    def test_meta(self):
        fx = _fixture()
        meta = fx["meta"]
        assert meta["megamek"] == "4df46c5cb8" and meta["sets"] == ["ac10", "skid", "topup"]
        assert all(g["forced_withdrawal"] is False for g in meta["game_meta"].values())
        assert meta["episodes"] == len(fx["episodes"]) == 1523
        assert len(_episodes()) == 1375
        assert meta["records"] == RECORDS
        got: Counter = Counter()
        for ep in fx["episodes"]:
            for k, r in ep["recs"]:
                got[k if k not in ("breaches", "psrs") else
                    (f"{k}:{r['kind']}:{r['cause']}" if k == "breaches"
                     else f"psrs:{'pass' if r['passed'] else 'fail'}")] += 1
        assert dict(got) == RECORDS
        # two-sided: most episodes have no breach in Java
        assert sum(1 for ep in fx["episodes"]
                   if not any(k == "breaches" for k, _ in ep["recs"])) == 1374
        assert sum(1 for ep in _episodes()
                   if not any(k == "breaches" for k, _ in ep["recs"])) == 1232
        assert FIXTURE.stat().st_size <= 400_000

    def test_what_is_left_out_is_counted(self):
        skipped = _fixture()["meta"]["skipped"]
        assert skipped["weapon fire hit the unit in the same log"] == 676
        assert skipped["trigger: running & turning on pavement"] == 1781
        assert skipped["unit inside a building"] == 15
        # of the 81 logs with the roll for running with damage (and nothing the
        # episode rule excludes) 77 are episodes: one move is not in the record,
        # and in three the game ended (the units only in ``final_units``): the
        # other unit destroyed (topup/bf2_jenner_jenner_s0_0, obs 30), the
        # round cap (topup/bf2_treb_urbie_s5_3, obs 39), the unit itself
        # destroyed by its move (topup/bf2_treb_urbie_s5_4, obs 15: water
        # entry, a leg breach, the failed run roll, a fall that breaches every
        # torso). Not replayed to the end: the end state of a game-ending log
        # is not an observation the replay compares (a bucket of its own,
        # 2026-11-30; it was counted in "unit not in both observations")
        assert skipped["trigger: running with damaged hip actuato: several paths to the "
                       "unit's next state"] == 1
        assert skipped[BR.RUN_GAME_END] == 3
        assert skipped["unit not in both observations"] == 59
        assert set(skipped) == {
            "no piloting roll and no breach record", "weapon fire hit the unit in the same log",
            "trigger: running & turning on pavement",
            "trigger: running with damaged hip actuato: several paths to the unit's next state",
            BR.RUN_GAME_END,
            "trigger: landing with damaged leg actuato: water-entry fall: the hex left is not "
            "in the record", "unit not in both observations",
            "pilot roll: wake_up", "unit inside a building", "trigger: entering Rubble",
            "trigger: Rubble", "pilot damage: explosion", "trigger: reactor shutdown",
            "trigger: moving backwards over an elevati", "trigger: moving through Heavy Building #5",
            "trigger: was charged"}


class TestReplay:
    @pytest.mark.parametrize("chunk", range(N_CHUNKS))
    def test_episodes_exact(self, chunk):
        """Every roll in Java's order, every breach, the unit after it."""
        errors, _how = _replay_all(_episodes()[chunk::N_CHUNKS])
        assert not errors, f"{len(errors)} difference(s):\n  " + "\n  ".join(errors[:12])

    def test_fall_heights(self):
        """42 water-entry falls take their height from the board by the sim's
        rule (``PsrMixin.moving_fall``) and land in Java's hex; for 57 the hex
        left is not in the record and the height is read off Java's damage."""
        _errors, how = _replay_all()
        assert dict(how) == HEIGHTS

    def test_end_of_movement_rolls(self):
        """The 12 episodes in which a leg flooded on entering water queues
        piloting rolls: resolved at the end of the movement phase, with
        Java's target (base + 2 for the flooded hip + the queued values)."""
        eps = [ep for ep in _episodes()
               if any(k == "end_of_movement" for k, _ in ep["recs"])]
        assert len(eps) == 12
        targets = Counter()
        for ep in eps:
            k = next(n for n, (kd, _) in enumerate(ep["recs"]) if kd == "end_of_movement")
            targets[ep["recs"][k + 1][1]["target_number"]] += 1
            assert ep["recs"][k + 1][1]["trigger"] in BR._ACTUATOR
        errors, _ = _replay_all(eps)
        assert not errors, errors[:6]
        # 5 + 2 (the flooded hip) + 1 + 1 + 1 + 0; 11 with another leg's actuator out
        assert dict(targets) == {10: 10, 11: 2}


class TestControls:
    """A seeded error in the rule, or in the order of Java's records, must be
    reported."""

    def test_breach_target_nine(self, monkeypatch):
        rolls9 = [ep for ep in _episodes()
                  if any(k == "breaches" and r["kind"] == "roll" and r["roll"] == 9
                         for k, r in ep["recs"])]
        assert rolls9 and not _replay_all(rolls9)[0]
        monkeypatch.setattr(breach_rules, "BREACH_TARGET", 9)
        errors, _ = _replay_all(rolls9)
        assert any("breach roll" in e for e in errors)

    def test_no_roll_without_wet_locations(self, monkeypatch):
        """A fall into water that does not make the locations WET: Java's
        breach rolls are not made."""
        import megamek_gym.sim.game_psr as game_psr
        eps = _with_breach()
        assert not _replay_all(eps)[0]
        monkeypatch.setattr(game_psr, "set_all_wet", lambda unit: None)
        errors, _ = _replay_all(eps)
        assert any("where Java's next record is breaches" in e for e in errors)

    def test_no_exposure_check(self, monkeypatch):
        eps = [ep for ep in _episodes()
               if any(k == "breaches" and r["cause"] == "exposure" for k, r in ep["recs"])][:30]
        orig = breach_rules.breach_check
        monkeypatch.setattr(breach_rules, "breach_check",
                            lambda u, loc, rng=None, from_damage=False:
                            orig(u, loc, rng, from_damage) if from_damage else False)
        errors, _ = _replay_all(eps)
        assert any("Java record the sim did not produce: breaches" in e or "exposure" in e
                   for e in errors)

    def test_destroyed_location_keeps_its_status(self, monkeypatch):
        """T-204: ``compare_end`` compares the exposure of destroyed locations
        as well (it skipped them): Java's ``setLocationStatus`` sets a lost
        arm WET in the water and NORMAL out of it like any other location. The
        rule left out for destroyed locations, the replays fail."""
        orig = breach_rules._set_status

        def skip_destroyed(unit, loc, status):
            if not unit.loc_destroyed[loc]:
                orig(unit, loc, status)
        monkeypatch.setattr(breach_rules, "_set_status", skip_destroyed)
        errors, _ = _replay_all()
        assert sum("exposure: sim 0, Java 2" in e for e in errors) >= 5, errors[:10]

    def test_rear_armor_ignored(self, monkeypatch):
        """A torso with rear armor gone and front armor left is breached
        without a roll; a rule that looks at the front only rolls instead."""
        def bare_rear(ep):
            arm = {a["location"]: a for a in ep["start"]["armor"]}
            return any(k == "breaches" and r["kind"] == "breach" and r["location"] in ("CT", "RT", "LT")
                       and arm[r["location"]]["armor"] > 0 and arm[r["location"]].get("rear_armor", 1) <= 0
                       for k, r in ep["recs"])
        eps = [ep for ep in _episodes() if bare_rear(ep)]
        assert eps and not _replay_all(eps)[0]
        monkeypatch.setattr(breach_rules, "_armored", lambda unit, loc: unit.armor[loc][0] > 0)
        assert _replay_all(eps)[0]

    def test_arm_does_not_go_with_its_torso(self, monkeypatch):
        eps = [ep for ep in _episodes()
               if {"LT", "LA"} <= {r["location"] for k, r in ep["recs"]
                                   if k == "breaches" and r["kind"] == "breach"}][:20]
        assert eps
        monkeypatch.setattr(breach_rules, "_ARM_OF", {})
        assert _replay_all(eps)[0]

    def test_old_fall_height(self, monkeypatch):
        """The height the sim used until 2026-11-29 (the difference of the hex
        levels: 0 off a level bank) gives half of Java's damage."""
        eps = [ep for ep in _episodes() if BR.geometric(ep, C.board_for(ep["board"]))]
        assert len(eps) == 42
        monkeypatch.setattr(PsrMixin, "moving_fall", lambda self, prev, cur: (cur, 0))
        errors, _ = _replay_all(eps)
        assert any("armor" in e or "structure" in e for e in errors)

    def test_breach_roll_after_the_critical_roll(self):
        """Java's records with the breach roll moved behind the critical roll
        of the same hit: the sim rolls for the breach first and says so."""
        def swapped(ep):
            recs = ep["recs"]
            for n in range(len(recs) - 1):
                if (recs[n][0] == "breaches" and recs[n][1]["kind"] == "roll"
                        and not recs[n][1]["breached"] and recs[n + 1][0] == "crits"):
                    out = copy.deepcopy(ep)
                    out["recs"][n], out["recs"][n + 1] = out["recs"][n + 1], out["recs"][n]
                    return out
            return None
        eps = [s for s in map(swapped, _episodes()) if s is not None]
        assert eps
        errors, _ = _replay_all(eps[:5])
        assert any("rolls for a breach" in e for e in errors)

    def test_a_breach_java_does_not_have(self):
        """Java's ``breach`` record removed: the sim's breach has no record."""
        ep = next(ep for ep in _episodes()
                  if sum(1 for k, r in ep["recs"] if k == "breaches" and r["kind"] == "breach") == 1
                  and not any(k == "end_of_movement" for k, _ in ep["recs"]))
        bad = copy.deepcopy(ep)
        bad["recs"] = [[k, r] for k, r in bad["recs"] if not (k == "breaches" and r["kind"] == "breach")]
        errors, _ = _replay_all([bad])
        assert any("the sim breaches" in e for e in errors)


class TestMoveReplay:
    """The unit's move through ``Game._execute_move`` (and the end of the
    movement phase through ``Game._resolve_movement_end``) on Java's dice."""

    @pytest.fixture(autouse=True)
    def _pre_merge_java(self, monkeypatch):
        """The record is the pre-merge Java's (T-208): its jumps into water roll
        on the walking table ("entering Depth N Water", -1 / 0 / +1), the
        merged Java's on a flat 0 ("jumping into depth N water", T-211;
        ``tests/sim_validation/pre_merge.py``) -- replayed under the old rule
        until re-collected. A test's own patch stays."""
        from tests.sim_validation.pre_merge import pre_merge_rules
        pre_merge_rules(monkeypatch, cover=False)

    def test_the_merged_rule_differs_on_the_record(self, monkeypatch):
        """Under the merged Java's jump rule the record's jumps into depth-1
        water differ (the sim's target one higher)."""
        from tests.sim_validation.pre_merge import merged_rules
        merged_rules(monkeypatch)
        errors, _ = _replay_moves(_with_move())
        # the record's failed jump-into-depth-1 rolls: the sim's target one higher
        assert any("'entering Depth 1 Water': sim target" in e for e in errors), errors[:5]
        # depth 2 is the same under both rules
        assert not any("Depth 2 Water" in e for e in errors), errors[:5]

    def test_moves_in_the_record(self):
        assert dict(Counter(_move_kind(ep) for ep in _fixture()["episodes"])) == MOVES
        assert len(_with_move()) == 1485
        # every episode with a roll only the move replay knows has its move
        assert all("move" in ep for ep in _fixture()["episodes"] if ep.get("move_only"))

    @pytest.mark.parametrize("chunk", range(N_CHUNKS))
    def test_moves_exact(self, chunk):
        errors, _res = _replay_moves(_with_move()[chunk::N_CHUNKS])
        assert not errors, f"{len(errors)} difference(s):\n  " + "\n  ".join(errors[:12])

    def test_continued_turn_marks_are_the_sims(self, monkeypatch):
        """On the 171 move episodes whose next observation is the unit's own
        continued turn (``BR.continued_turn``: 135 failed get-ups, 36 falls on a
        first step) the comparison does not apply the damage for the sim
        (``compare_end(apply_marks=False)``): the sim's own ``Game._stand_up`` /
        ``_resolve_movement_psrs`` must have. Seeded error: the sim's marks
        left out -- the two episodes whose fall took a leg or a hip then read
        Java's MP wrong (before 2026-12-09 every episode's marks were applied
        by the comparison and no stored episode could tell), and since the jump
        MP waits for applyDamage too (branch hit-now-readers) the episode whose
        fall hit a jump jet (Java's jump MP 2 at the continued turn, the sim's
        3 without the marks)."""
        eps = [ep for ep in _with_move() if BR.continued_turn(ep)]
        assert Counter(_move_kind(ep) for ep in eps) == {"get-up fall": 135, "first step": 36}
        monkeypatch.setattr(Unit, "apply_damage_marks", lambda self: None)
        bad = [ep for ep in eps if BR.replay_move(ep, C.board_for(ep["board"]))]
        assert len(bad) == 3 and all(_move_kind(ep) == "get-up fall" for ep in bad)

    def test_residual_of_the_fall_on_a_step(self):
        """What the replay sets aside, counted: differences of the sim's fall
        on a step of a walk that are older than the breach port."""
        firsts = [ep for ep in _with_move() if ep["move"].get("first_step")]
        errors, residual = _replay_moves(firsts)
        assert not errors and dict(residual) == MOVE_RESIDUAL
        assert not _replay_moves([ep for ep in _with_move() if not ep["move"].get("first_step")])[1]

    def test_fall_height_of_a_step_into_water(self, monkeypatch):
        """The 38 falls on a walk's first step into water, 14 of them off a
        bank (``moving_fall``: height 1) and 24 from one water hex into the
        next (height 0): the damage per location is Java's with the height
        ``_resolve_movement_psrs`` hands to ``_apply_fall``, and for the 14
        it is not with the height the sim used before (the caller's
        elevations, 0)."""
        firsts = [ep for ep in _with_move() if ep["move"].get("first_step")]
        assert len(firsts) == 38 and not _replay_moves(firsts)[0]
        heights = Counter()
        for ep in firsts:
            st = ep["start"]
            game = BR._move_game(C.board_for(ep["board"]), f"{st['chassis']} {st['model']}")
            heights[game.moving_fall((st["x"], st["y"]), tuple(ep["move"]["path"][0]))[1]] += 1
        assert dict(heights) == {0: 24, 1: 14}
        orig = PsrMixin._apply_fall
        monkeypatch.setattr(PsrMixin, "_apply_fall",
                            lambda self, *a, to_floor=None, **kw: orig(self, *a, **kw))
        errors, _ = _replay_moves(firsts)
        assert any("armor: sim" in e or "structure: sim" in e for e in errors)
        assert len({e.split(" (move)")[0] for e in errors}) == 14

    def test_fall_height_of_a_jump_into_water(self, monkeypatch):
        """47 jumps fail the water-landing roll: Java rolls it with the unit
        at the surface (MovePathHandler.java:845-853), so the fall is from
        there to the floor, not a fall in place of height 0."""
        eps = [ep for ep in _with_move() if ep["move"]["is_jump"]
               and any(k == "psrs" and not r["passed"] and r["trigger"].startswith("entering")
                       for k, r in ep["recs"])]
        assert len(eps) == 47 and not _replay_moves(eps)[0]
        orig = PsrMixin._fall_facing_and_damage
        monkeypatch.setattr(PsrMixin, "_fall_facing_and_damage",
                            lambda self, unit, height, depth=0, to_floor=None:
                            orig(self, unit, height, depth))
        errors, _ = _replay_moves(eps)
        assert len({e.split(" (move)")[0] for e in errors}) == 47

    def test_height_in_the_pilots_avoid_roll(self, monkeypatch):
        """The pilot's roll to avoid damage is compared with Java's whole
        target, the height of the fall included (+height - 1,
        TWGameManager.java:24844-24846). No stored fall has a height above 1
        (the 47 water-landing falls are all in depth 1), so the control adds
        a level to the 47 falls' height at the pilot's roll only: each must be
        reported. Until 2026-11-30 the harness compared the target before the
        height modifier, and this control passed (the review's finding H1)."""
        eps = [ep for ep in _with_move() if ep["move"]["is_jump"]
               and any(k == "psrs" and not r["passed"] and r["trigger"].startswith("entering")
                       for k, r in ep["recs"])]
        assert len(eps) == 47 and not _replay_moves(eps)[0]
        orig = PsrMixin._pilot_fall_roll
        monkeypatch.setattr(PsrMixin, "_pilot_fall_roll",
                            lambda self, unit, avoid, height: orig(self, unit, avoid, height + 1))
        errors, _ = _replay_moves(eps)
        flagged = {e.split(" (move)")[0] for e in errors if "pilot's avoid target" in e}
        assert len(flagged) == 47

    def test_a_jump_dries_every_location(self, monkeypatch):
        """A Jenner jumps out of depth-1 water (both legs WET, armor left)
        onto land and fails its landing roll; the fall hits the right leg.
        Java rolls no breach: a jump's steps set every location NORMAL
        (MovePathHandler.java:3019-3021).  Without that the sim rolls."""
        from megamek_gym.sim import game_movement
        ep = next(ep for ep in _with_move() if ep["i"] == 6 and ep["eid"] == 1
                  and ep["g"] == "topup/bf2_jenner_jenner_s1_6.json.gz")
        legs = {a["location"]: (a["exposure"], a["armor"]) for a in ep["start"]["armor"]}
        assert legs["RL"] == (breach_rules.WET, 6) and legs["LL"] == (breach_rules.WET, 6)
        assert ep["move"]["is_jump"] and ep["end"]["elevation"] == 0
        assert [(k, r.get("trigger", r.get("location"))) for k, r in ep["recs"][:2]] == [
            ("psrs", BR.LANDING_TRIGGER), ("hit_locations", "RL")]
        assert not any(k == "breaches" for k, _ in ep["recs"])
        assert not _replay_moves([ep])[0]
        monkeypatch.setattr(game_movement, "set_all_normal", lambda unit: None)
        errors, _ = _replay_moves([ep])
        assert any("the sim rolls for a breach of RL" in e for e in errors)

    def test_end_of_movement_through_the_game(self, monkeypatch):
        """The 14 episodes with rolls of the end of the movement phase (12 of
        ``TestReplay`` and two after a jump with a damaged leg), the phase
        end being ``Game._resolve_movement_end`` itself."""
        from megamek_gym.sim.game_movement import MovementPhaseMixin
        eps = [ep for ep in _with_move() if any(k == "end_of_movement" for k, _ in ep["recs"])]
        assert len(eps) == 14 == sum(1 for ep in _fixture()["episodes"]
                                     if any(k == "end_of_movement" for k, _ in ep["recs"]))
        assert not _replay_moves(eps)[0]
        monkeypatch.setattr(MovementPhaseMixin, "_resolve_movement_end",
                            lambda self, rl_info, opp_infos: None)
        errors, _ = _replay_moves(eps)
        assert len({e.split(" (move)")[0] for e in errors
                    if "Java record the sim did not produce: psrs" in e}) == 14

    def test_movement_type_is_the_paths(self):
        """A leg flooded during the move changes the unit's MP, not the type
        of the move made (walk / run by the MP before it): Java's ``moved``
        in the firing report. Six stored walks into the pond at an MP the
        flooded leg no longer covers are walks (they were runs before the
        correction of 2026-11-30)."""
        eps = []
        for ep in _with_move():
            mv, java = ep["move"], ep["move"].get("java") or [None]
            flooded = any(k == "breaches" and r["kind"] == "breach" and r["location"] in ("RL", "LL")
                          for k, r in ep["recs"])
            if (java[0] == "MOVE_WALK" and flooded and not mv["is_jump"] and not mv.get("any")
                    and not mv.get("first_step") and mv["mp_used"] > ep["end"]["mp_walk"]):
                eps.append(ep)
        assert len(eps) == 6 and not _replay_moves(eps)[0]

    def test_movement_type_of_a_failed_get_up(self, monkeypatch):
        """The same for a failed get-up whose fall cost MP (a leg lost, a hip
        hit): Java's type is the GET_UP step's, by the MP before it
        (``moveType = stepMoveType``, MovePathHandler.java:2080). Two stored
        falls; with the MP after the fall the sim calls them runs."""
        from megamek_gym.sim import game_movement
        falls = [ep for ep in _with_move() if ep["move"].get("any")]
        assert len(falls) == 219 and _replay_moves(falls) == ([], Counter())
        orig = game_movement._stand_movement_type
        monkeypatch.setattr(game_movement, "_stand_movement_type",
                            lambda unit, mp_spent, mp=None: orig(unit, mp_spent))
        errors, _ = _replay_moves(falls)
        assert sum("movement type: sim run, Java MOVE_WALK" in e for e in errors) == 2


class TestRunningWithDamage:
    """Java's roll for running with a damaged hip or gyro
    (``Entity.checkRunningWithDamage``, MovePathHandler.java:516-520), in the
    77 stored moves that hold it, through ``Game._execute_move``: when it is
    made, its target, its place among the move's rolls, the fall of a failed
    one (in place, the move still a run)."""

    @staticmethod
    def _runs() -> list[dict]:
        return [ep for ep in _with_move()
                if any(k == "psrs" and r["trigger"] == BR.RUN_TRIGGER for k, r in ep["recs"])]

    def test_what_the_moves_hold(self):
        eps = self._runs()
        assert len(eps) == 77 and all(ep.get("move_only") for ep in eps)
        kinds: Counter = Counter()
        targets: Counter = Counter()
        for ep in eps:
            cs = ep["start"]["crit_state"]
            gyro = cs["gyro_hits"] > 0
            hip = bool(cs["right_leg"]["hip_hits"] or cs["left_leg"]["hip_hits"])
            rec = next(r for k, r in ep["recs"] if k == "psrs" and r["trigger"] == BR.RUN_TRIGGER)
            kinds[("gyro" if gyro else "") + ("+hip" if hip else "") or "flooded on the way",
                  "pass" if rec["passed"] else "fail"] += 1
            targets[rec["target_number"]] += 1
            assert ep["move"]["java"][0] == "MOVE_RUN" and not ep["move"]["is_jump"]
        assert dict(kinds) == {("gyro", "pass"): 24, ("gyro", "fail"): 17, ("+hip", "pass"): 19,
                               ("+hip", "fail"): 15, ("gyro+hip", "pass"): 1,
                               ("flooded on the way", "fail"): 1}
        assert dict(targets) == {7: 30, 8: 44, 9: 2, 10: 1}
        assert sum(1 for ep in eps if ep["start"]["prone"]) == 45       # get up, then the roll
        assert sum(1 for ep in eps if not ep["move"]["path"]) == 13     # standing up is the run

    def test_exact(self):
        errors, residual = _replay_moves(self._runs())
        assert not errors and not residual, errors[:8]

    def test_two_sided(self, monkeypatch):
        """The moves without Java's roll must not roll: 176 stored runs have
        none (the unit undamaged, or down at the end of its path); with the
        damage condition dropped the 96 that end standing roll."""
        from megamek_gym.sim import game_movement
        mine = {id(ep) for ep in self._runs()}
        others = [ep for ep in _with_move() if id(ep) not in mine
                  and (ep["move"].get("java") or [None])[0] == "MOVE_RUN"]
        assert len(others) == 176 and not _replay_moves(others)[0]
        monkeypatch.setattr(game_movement, "runs_with_damage", lambda unit: True)
        errors, _ = _replay_moves(others)
        standing = [ep for ep in others if not ep["end"]["prone"] and not ep["end"]["destroyed"]]
        assert len({e.split(" (move)")[0] for e in errors}) == len(standing) == 96

    def test_no_roll(self, monkeypatch):
        from megamek_gym.sim.game_movement import MovementPhaseMixin
        monkeypatch.setattr(MovementPhaseMixin, "_resolve_run_damage_psr", lambda self, unit: None)
        errors, _ = _replay_moves(self._runs())
        assert len({e.split(" (move)")[0] for e in errors
                    if "Java record the sim did not produce: psrs" in e}) == 77

    def test_roll_for_a_walk_too(self, monkeypatch):
        """Damaged units that walk: Java has no roll (16 stored moves of a
        unit with a gyro or hip hit that Java calls a walk and that end
        standing)."""
        from megamek_gym.sim.game_movement import MovementPhaseMixin

        def damaged(ep):
            cs = ep["start"]["crit_state"]
            return (cs["gyro_hits"] > 0 or cs["right_leg"]["hip_hits"] or cs["left_leg"]["hip_hits"])
        walks = [ep for ep in _with_move() if damaged(ep) and not ep["end"]["prone"]
                 and not ep["end"]["destroyed"]
                 and (ep["move"].get("java") or [None])[0] == "MOVE_WALK"]
        assert len(walks) == 16 and not _replay_moves(walks)[0]
        orig = MovementPhaseMixin._resolve_run_damage_psr

        def any_type(self, unit):
            kept, unit.movement_type = unit.movement_type, "run"
            try:
                return orig(self, unit)
            finally:
                unit.movement_type = kept
        monkeypatch.setattr(MovementPhaseMixin, "_resolve_run_damage_psr", any_type)
        errors, _ = _replay_moves(walks)
        assert len({e.split(" (move)")[0] for e in errors}) == 16

    def test_target(self, monkeypatch):
        from megamek_gym.sim import game_movement
        monkeypatch.setattr(game_movement, "terrain_psr_modifier", lambda board, x, y: 1)
        errors, _ = _replay_moves([ep for ep in self._runs() if not ep["start"]["prone"]])
        assert sum(BR.RUN_TRIGGER in e and "the sim rolls piloting at +1" in e for e in errors) == 32

    def test_order_after_the_get_up_roll(self):
        """Java's records with the run's roll before the get-up roll: the sim
        rolls for getting up first."""
        swapped = []
        for ep in self._runs():
            recs = ep["recs"]
            if (len(recs) > 1 and recs[0][0] == recs[1][0] == "psrs"
                    and recs[0][1]["trigger"] == "getting up"
                    and recs[1][1]["trigger"] == BR.RUN_TRIGGER
                    and recs[0][1]["target_number"] == recs[1][1]["target_number"]):
                bad = copy.deepcopy(ep)
                bad["recs"][0], bad["recs"][1] = bad["recs"][1], bad["recs"][0]
                swapped.append(bad)
        assert len(swapped) == 45
        errors, _ = _replay_moves(swapped)
        assert len({e.split(" (move)")[0] for e in errors}) == 45

    def test_dry_when_it_falls_ashore(self, monkeypatch):
        """A Preta lying in depth-1 water (everything WET) gets up, runs one
        hex onto land and fails the roll there: Java rolls no breach for the
        fall's hit (the step onto land set every location NORMAL). Without
        the exposure of the last step the sim rolls one."""
        from megamek_gym.sim import game_movement
        ep = next(ep for ep in self._runs() if ep["i"] == 20
                  and ep["g"] == "topup/bf2_preta_hbk_s2_4.json.gz")
        assert ep["start"]["prone"] and ep["start"]["elevation"] == -1 and ep["end"]["elevation"] == 0
        assert not any(k == "breaches" for k, _ in ep["recs"]) and not _replay_moves([ep])[0]
        orig, calls = game_movement.set_locations_exposure, []

        def skip_first(unit, depth, prone=None):
            calls.append(depth)
            if len(calls) > 1:
                orig(unit, depth, prone)
        monkeypatch.setattr(game_movement, "set_locations_exposure", skip_first)
        errors, _ = _replay_moves([ep])
        assert any("the sim rolls for a breach" in e for e in errors)
