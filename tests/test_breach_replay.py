"""Hull breach on Java's dice (no JVM): 1,446 episodes of 460 stored Java games
replayed through the sim's fall, exposure and damage code, 1,408 of them a
second time through the sim's move execution (``Game._execute_move``,
``_resolve_movement_end``: ``TestMoveReplay``).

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
without a jump's landing-with-damage roll) calls the sim's fall and exposure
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
    "psrs:fail": 361, "psrs:pass": 1190, "hit_locations": 361,
    "breaches:roll:damage": 126, "breaches:breach:damage": 41, "breaches:breach:exposure": 90,
    "crits": 91, "crew_rolls": 524, "crew_damage": 163, "end_of_movement": 14,
}
# How the height of the 99 water-entry falls is had (breach_replay.replay).
# Of the 42 "moving_fall" episodes 38 are a walk's first step off a bank and 4
# the landing of a one-hex jump (the move record says which): the height is 1
# either way, off the bank or from the surface to the floor.
HEIGHTS = {"none": 1276, "moving_fall": 42, "java damage": 57}
# The unit's move, as Java's records identify it (breach_replay.own_move), or
# why they do not
MOVES = {"jump": 682, "walk": 469, "get-up fall": 219, "first step": 38,
         "several paths to the unit's next state": 24,
         "water-entry fall: the hex left is not in the record": 14}
# Known differences that the move replay sets aside, by name (older than the
# breach port and not water rules: correcting them changes games on every
# board; BACKLOG rows of 2026-11-30)
MOVE_RESIDUAL = {"MP at a fall on a step": 20, "movement type after a fall on a step": 1,
                 "movement type after a failed get-up": 2}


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
        assert meta["episodes"] == len(fx["episodes"]) == 1446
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
                   if not any(k == "breaches" for k, _ in ep["recs"])) == 1299
        assert sum(1 for ep in _episodes()
                   if not any(k == "breaches" for k, _ in ep["recs"])) == 1232
        assert FIXTURE.stat().st_size <= 400_000

    def test_what_is_left_out_is_counted(self):
        skipped = _fixture()["meta"]["skipped"]
        assert skipped["weapon fire hit the unit in the same log"] == 676
        assert skipped["trigger: running & turning on pavement"] == 1781
        assert skipped["unit inside a building"] == 15
        assert skipped["trigger: running with damaged hip actuato"] == 81
        assert set(skipped) == {
            "no piloting roll and no breach record", "weapon fire hit the unit in the same log",
            "trigger: running & turning on pavement", "trigger: running with damaged hip actuato",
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

    def test_moves_in_the_record(self):
        assert dict(Counter(_move_kind(ep) for ep in _fixture()["episodes"])) == MOVES
        assert len(_with_move()) == 1408
        # every episode with a roll only the move replay knows has its move
        assert all("move" in ep for ep in _fixture()["episodes"] if ep.get("move_only"))

    @pytest.mark.parametrize("chunk", range(N_CHUNKS))
    def test_moves_exact(self, chunk):
        errors, _res = _replay_moves(_with_move()[chunk::N_CHUNKS])
        assert not errors, f"{len(errors)} difference(s):\n  " + "\n  ".join(errors[:12])

    def test_residual_of_the_fall_on_a_step(self):
        """What the replay sets aside, counted: differences of the sim's fall
        on a step of a walk that are older than the breach port."""
        firsts = [ep for ep in _with_move() if ep["move"].get("first_step")]
        falls = [ep for ep in _with_move() if ep["move"].get("any")]
        errors, residual = _replay_moves(firsts + falls)
        assert not errors and dict(residual) == MOVE_RESIDUAL
        assert set(_replay_moves(falls)[1]) == {"movement type after a failed get-up"}
        assert not _replay_moves([ep for ep in _with_move() if not ep["move"].get("first_step")
                                  and not ep["move"].get("any")])[1]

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
