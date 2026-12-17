"""Two-sided comparison of the sim with stored Java states (no JVM).

``tests/data/java_corpus_states.json.gz`` is a stratified slice of the Java
state corpus (``tools/validation/java_corpus.py``; megamek commit, sets and
per-game settings in its ``meta``): real Java observations — units damaged,
prone, in water, on roofs and bridge decks — with Java's RL legal-move list
and its firing reports.  Every comparator of ``tests/sim_validation/corpus.py``
runs on every state, in both directions and exactly:

* the RL legal-move list (``movement.enumerate_moves``): no Java move missing
  **and** no move Java does not offer, per (hex, facing), per mode, per
  (MP, hexes moved), then success probability and path on shared variants;
* walk / run / jump MP and the crippled flag;
* per weapon of every firing report: line of sight, fireability, to-hit
  number, partial cover; and the fire plan.

The sim does not equal Java on this slice.  Every difference is pinned twice:

* per state, exactly, in ``tests/data/java_corpus_expected.json`` (written by
  ``java_corpus.py pin``): a state whose differences change in either
  direction fails by name;
* per mechanism, in ``MECHANISMS`` below: every residual class must belong to
  one mechanism, whose total on the slice is written here by hand with its
  cause — **verified** against Java source (file:line) or marked
  **unverified**.  Re-recording the JSON cannot make a new class or a moved
  total pass.

A total that goes *down* because a sim rule was fixed is the intended way for
these numbers to change: re-record with ``java_corpus.py pin`` and lower the
total here in the same commit.  Entry: docs/experiments/2026-11-29-java-state-corpus.md.

``TestControls``: one seeded error per comparator and direction — the
comparator must report it.
"""
from __future__ import annotations

import copy
import hashlib
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path

import pytest

from megamek_gym.sim import firing, movement  # noqa: F401
from megamek_gym.sim.unit import Location, Unit
from tests.sim_validation import corpus as C

EXPECTED = Path(__file__).parent / "data" / "java_corpus_expected.json"
N_CHUNKS = 32

pytestmark = pytest.mark.skipif(
    not C.FIXTURE.exists() or not (C.REPO.parent / "megamek").exists() and not (C.REPO / "megamek").exists(),
    reason="fixture or the megamek board files are missing")


@lru_cache(maxsize=1)
def _fixture() -> dict:
    return C.load_fixture()


@lru_cache(maxsize=1)
def _expected() -> dict:
    return json.loads(EXPECTED.read_text())


state_id, summarize_state = C.state_id, C.summarize_state


def _chunks() -> list[list[int]]:
    """State indices in N_CHUNKS groups, states of one board together (a
    worker builds few line-of-sight tables)."""
    states = _fixture()["states"]
    order = sorted(range(len(states)), key=lambda i: (states[i]["board"], states[i]["k"] != "move", i))
    # weight: a move state costs about its number of moves, a fire state little
    weights = [50 + len(states[i]["moves"]["x"]) if states[i]["k"] == "move" else 15 for i in order]
    per = sum(weights) / N_CHUNKS
    chunks, cur, acc = [], [], 0.0
    for i, w in zip(order, weights):
        cur.append(i)
        acc += w
        if acc >= per and len(chunks) < N_CHUNKS - 1:
            chunks.append(cur)
            cur, acc = [], 0.0
    chunks.append(cur)
    return chunks


# ---------------------------------------------------------------------------
# Mechanisms (``corpus.MECHANISMS``): total on the slice and status of the cause
# ---------------------------------------------------------------------------
# status: "verified" = the cause is checked against Java source (file:line in
# the entry's residual table); "unverified" = a lead; "known" = an open
# docs/TODO.md / sim-status row from before this corpus.
# PINNED-BEGIN
# The slice of the megamek 6463b6e96d corpus (the merged Java, re-collected
# 2026-12-16, T-208 P3: docs/experiments/2026-12-16-recollect-p3-corpus-sets.md);
# the totals of the ce1c938d5f slice and their history: git and
# docs/experiments/2026-11-29-java-state-corpus.md.
PINNED: dict[str, tuple[str, int]] = {
    # --- RL legal-move list -------------------------------------------------
    # RLBotClient.java:549-552 wakes the client's copy of an unconscious pilot
    "M-pilot-out": ("verified", 9195),
    # the path a move carries on a deck / roof (Java filters the one path it keeps
    # per end state); mass and deck-to-water ported
    "M-deck": ("verified (mass and deck-to-water ported; path identity known)", 87),
    # (M-roof 124 and M-roof-jump-alt 60, a roof start: closed by Java's step
    # search for every start on a board with buildings, T-741; TestBuildingCauses)
    # verified on the 4df46c5cb8 corpus (T-016, tests/test_java_corpus_buildings.py);
    # these records carry Java's building state
    "M-inside": ("verified cause (T-016); the 10 of this slice unverified", 10),
    # a building hex collapsed to rubble in Java (the rubble roll, T-009)
    "M-rubble": ("known (TODO.md T-009)", 242),
    "M-variant": ("known (path identity, sim-status 'Skidding')", 900),
    "M-jump-path": ("partly verified (RLBotClient.java:1504-1512, MoveStep.java:3524-3533; which path Java keeps unverified)", 60),
    "M-bridge-entry": ("verified and ported; the rest is M-superset's cause on paths over the bridge", 79),
    # moves around buildings from the street, by checked cause
    # (corpus.building_causes, TestBuildingCauses;
    # docs/experiments/2026-12-16-t720-building-moves.md): the rubble roll
    # (Entity.java:9563-9592; T-009) -- a sim error, not fixed. The floor
    # rule (377) and the weak buildings (60) are closed by Java's step search
    # for every start (T-741, docs/experiments/2026-12-16-t741-step-search.md)
    "M-building-rubble": ("verified (T-009, sim error, not fixed)", 9),
    "M-enemy-hex": ("unverified", 12),
    "M-superset": ("verified", 726),
    "M-java-only": ("unverified", 13),
    "M-prob": ("known (path identity, sim-status 'Skidding')", 1004),
    "M-path": ("known (path identity)", 10125),
    # --- fire ---------------------------------------------------------------
    "F-breach": ("verified cause (hull breach, ported)", 2),
    "F-underwater": ("known (not ported, Compute.java:1426-1466)", 18),
    "F-prone-water-arc": ("known (TODO.md T-093, water-cover review)", 7),
    "F-divided": ("unverified (divided lines; the fire path takes Java's side since 2026-12-16)", 12),
    "F-plan-follows": ("follows from the fireability / input / line-of-sight difference of the same state", 13),
    "F-other": ("unverified", 12),
    # --- unit ---------------------------------------------------------------
    # a location lost this phase is doomed in Java (isLocationBad false until
    # applyDamage): MP and Mek.isCrippled count it after the phase
    "U-doomed": ("verified (Entity.java:4792-4796)", 3),
    "U-other": ("unverified", 2),
}
# PINNED-END


class TestSlice:
    def test_fixture_meta(self):
        fx = _fixture()
        meta = fx["meta"]
        assert meta["megamek"] == "6463b6e96d"
        # every game of the slice: forced withdrawal off (the harness default)
        assert all(g["forced_withdrawal"] is False for g in meta["game_meta"].values())
        assert meta["n"] == dict(Counter(s["k"] for s in fx["states"]))
        ids = [state_id(s) for s in fx["states"]]
        assert len(ids) == len(set(ids))
        assert sorted(ids) == sorted(_expected()["states"])
        assert C.FIXTURE.stat().st_size <= 3_000_000

    @pytest.mark.parametrize("chunk", range(N_CHUNKS))
    def test_states_exact(self, chunk):
        """Every state of the slice: compared / skipped counts and residual
        classes exactly as recorded — nothing missing, nothing extra."""
        states = _fixture()["states"]
        exp = _expected()["states"]
        bad = []
        for i in _chunks()[chunk]:
            st = states[i]
            got = summarize_state(st)
            if got != exp[state_id(st)]:
                bad.append(f"{state_id(st)} [{st['board']}]:\n      now      {got}\n      recorded {exp[state_id(st)]}")
        assert not bad, f"{len(bad)} state(s) differ from the record:\n  " + "\n  ".join(bad[:8])

    def test_every_class_has_a_mechanism(self):
        """No residual class without a named mechanism, and each mechanism's
        total on the slice is the one written in this file by hand."""
        totals = Counter()
        unknown = Counter()
        for sid, rec in _expected()["states"].items():
            for key, n in rec.get("residual", {}).items():
                m = C.mechanism_of(key)
                if m is None:
                    unknown[key] += n
                else:
                    totals[m] += n
        assert not unknown, f"residual classes without a mechanism: {dict(unknown)}"
        assert set(PINNED) <= {m[0] for m in C.MECHANISMS}
        pinned = {name: total for name, (_status, total) in PINNED.items()}
        assert dict(totals) == pinned, \
            {k: (totals.get(k, 0), pinned.get(k, 0)) for k in set(totals) | set(pinned)
             if totals.get(k, 0) != pinned.get(k, 0)}

    def test_counts(self):
        """Compared and skipped, by reason (a comparator that skips says so)."""
        exp = _expected()
        skips = Counter(rec["skip"] for rec in exp["states"].values() if "skip" in rec)
        assert dict(skips) == exp["skips"]
        assert exp["totals"] == C.expected_totals(exp["states"])


# ---------------------------------------------------------------------------
# Controls: a seeded error per comparator and direction must be reported
# ---------------------------------------------------------------------------

def _states(kind: str, pred=lambda st: True, limit: int = 12) -> list[dict]:
    out = [st for st in _fixture()["states"] if st["k"] == kind and pred(st)]
    return out[:limit]


def _move_counts(states, enumerate_fn=None) -> Counter:
    c = Counter()
    for st in states:
        o = {"units": st["units"], "active_entity_id": st["active"], "moves": st["moves"], "pre": st.get("pre")}
        res = C.compare_moves(o, C.board_for(st["board"]), enumerate_fn=enumerate_fn)
        if "skip" in res:
            continue
        for k in ("sim_only", "java_only", "sim_only_xyf", "java_only_xyf", "prob_diff"):
            c[k] += len(res[k])
    return c


def _fire_counts(states, **kw) -> Counter:
    c = Counter()
    for st in states:
        board = C.board_for(st["board"])
        res = C.compare_fire(st["units"], st["fr"], board, C.los_for(st["board"]), st["su"], **kw)
        if "skip" in res:
            continue
        for k in ("sim_only", "java_only", "to_hit", "cover"):
            c[k] += len(res[k])
        for _w, side, _d in res["los"]:
            c["los: " + side] += 1
    return c


def _plain_standing(st: dict) -> bool:
    u = next(u for u in st["units"] if u["id"] == st["active"])
    cs = u["crit_state"]
    return (not u["prone"] and not u.get("crew_unconscious") and not u.get("shutdown")
            and u["mp_used"] == 0 and u["mp_run"] >= 5 and not cs["gyro_hits"])


class TestControls:
    def test_moves_sim_only_run_mp_plus_one(self, monkeypatch):
        """Run MP one too many: the sim offers moves Java does not,
        (hex, facing) included, and loses none."""
        states = _states("move", lambda st: _plain_standing(st) and "Woodland" in st["board"], 6)
        assert len(states) >= 3
        base = _move_counts(states)
        real = Unit.run_mp.fget
        monkeypatch.setattr(Unit, "run_mp", property(lambda self: real(self) + 1))
        seeded = _move_counts(states)
        assert seeded["sim_only"] > base["sim_only"]
        assert seeded["sim_only_xyf"] > base["sim_only_xyf"]
        assert seeded["java_only_xyf"] == base["java_only_xyf"]

    def test_moves_java_only_run_mp_cut(self, monkeypatch):
        """Run MP one short: Java moves go missing, (hex, facing) included."""
        states = _states("move", lambda st: _plain_standing(st) and "Woodland" in st["board"], 6)
        assert len(states) >= 3
        base = _move_counts(states)
        real = Unit.run_mp.fget
        monkeypatch.setattr(Unit, "run_mp", property(lambda self: max(0, real(self) - 1)))
        seeded = _move_counts(states)
        assert seeded["java_only"] > base["java_only"]
        assert seeded["java_only_xyf"] > base["java_only_xyf"]
        assert seeded["sim_only_xyf"] == base["sim_only_xyf"]

    def test_moves_success_probability(self):
        """Another piloting skill in the path probability: values differ on
        shared variants, the variant sets do not."""
        states = _states("move", lambda st: _plain_standing(st) and "Downtown" in st["board"], 4)
        base = _move_counts(states)

        def worse_pilot(unit, board, enemies):
            moves = movement.enumerate_moves(unit, board, enemies)
            for m in moves:
                if m["success_probability"] < 1.0:
                    m["success_probability"] *= 0.99
            return moves
        seeded = _move_counts(states, enumerate_fn=worse_pilot)
        assert seeded["prob_diff"] > base["prob_diff"]
        assert (seeded["sim_only"], seeded["java_only"]) == (base["sim_only"], base["java_only"])

    @staticmethod
    def _water_target(st: dict) -> bool:
        t = st["fr"]["opp_entity"]
        board = C.board_for(st["board"])
        return (board.water_depth(t["x"], t["y"]) == 1 and not t.get("prone")
                and not board.has_bridge(t["x"], t["y"])
                and any(w.get("can_fire") and not w.get("impossible") for w in st["fr"]["rl_weapons"]))

    def test_fire_to_hit_water_plus_one(self):
        """The defect of 2026-11-28 re-added (+1 for a target standing in
        depth-1 water): the to-hit comparison reports it."""
        states = _states("fire", self._water_target, 40)
        assert len(states) >= 5
        base = _fire_counts(states)

        def old_rule(me, en, w, board, los_table, **kw):
            tn = firing.compute_to_hit(me, en, w, board, los_table, **kw)
            return None if tn is None else tn + 1
        seeded = _fire_counts(states, to_hit_fn=old_rule)
        assert seeded["to_hit"] > base["to_hit"]

    def test_fire_sim_only(self):
        """The sim fires where it should not (range ignored): sim-only weapons."""
        states = _states("fire", lambda st: True, 150)
        base = _fire_counts(states)

        def no_range(me, en, w, board, los_table, **kw):
            tn = firing.compute_to_hit(me, en, w, board, los_table, **kw)
            return 12 if tn is None else tn
        seeded = _fire_counts(states, to_hit_fn=no_range)
        assert seeded["sim_only"] > base["sim_only"]
        assert seeded["java_only"] == base["java_only"]

    def test_fire_java_only(self):
        """The sim rules a weapon out that Java fires: Java-only weapons."""
        states = _states("fire", lambda st: True, 150)
        base = _fire_counts(states)
        seeded = _fire_counts(states, to_hit_fn=lambda *a, **k: None)
        assert seeded["java_only"] > base["java_only"]
        assert seeded["sim_only"] <= base["sim_only"]

    def test_fire_los_both_ways(self):
        states = _states("fire", lambda st: True, 150)
        base = _fire_counts(states)
        always = _fire_counts(states, los_fn=lambda *a: (True, 0, False))
        never = _fire_counts(states, los_fn=lambda *a: (False, 0, False))
        assert always["los: sim has a line"] > base["los: sim has a line"]
        assert never["los: sim has no line"] > base["los: sim has no line"]

    def test_fire_cover(self):
        states = _states("fire", lambda st: True, 150)
        base = _fire_counts(states)
        seeded = _fire_counts(states, los_fn=lambda me, en, board, lt: (
            firing.unit_fire_los(me, en, board, lt)[0], firing.unit_fire_los(me, en, board, lt)[1], True))
        assert seeded["cover"] > base["cover"]

    def test_units_mp_and_crippled(self, monkeypatch):
        """Heat left out of the walk MP, and a unit never crippled."""
        states = [st for st in _fixture()["states"]
                  if any(u.get("heat", 0) >= 5 or u.get("crippled") for u in st["units"])][:60]
        assert states

        def diffs():
            c = Counter()
            for st in states:
                for _id, field, *_rest in C.compare_units({"units": st["units"]})["diff"]:
                    c[field] += 1
            return c
        base = diffs()
        real = Unit.walk_mp.fget

        def no_heat(self):
            heat, self.heat = self.heat, 0
            try:
                return real(self)
            finally:
                self.heat = heat
        monkeypatch.setattr(Unit, "walk_mp", property(no_heat))
        monkeypatch.setattr(Unit, "is_crippled", lambda self, pilot_hits=None: False)
        seeded = diffs()
        assert seeded["mp_walk"] > base["mp_walk"]
        assert seeded["crippled"] > base["crippled"]

    def test_units_doomed_leg(self, monkeypatch):
        """A leg Java records doomed (internal -2: lost this phase,
        ``reconstruct_unit`` marks it ``locs_lost_this_phase``) leaves the MP
        as it was until ``Entity.applyDamage`` (BipedMek.getWalkMP reads
        ``isLocationBad``). Seeded error: the leg's MP loss applied at once
        brings the walk / run differences back (U-doomed, 6 before the mark).
        The 6463b6e96d slice holds one such state (three or more before)."""
        states = [st for st in _fixture()["states"]
                  if any(a.get("internal") == -2 and a.get("location") in ("RL", "LL")
                         for u in st["units"] for a in u.get("armor", []))]
        assert len(states) >= 1

        def diffs():
            c = Counter()
            for st in states:
                for _id, field, _s, _j, tag, _wet in C.compare_units({"units": st["units"]})["diff"]:
                    c[(field, tag.strip())] += 1
            return c
        assert diffs() == Counter()
        monkeypatch.setattr(Unit, "leg_bad", lambda self, i: self.loc_destroyed[(Location.RL, Location.LL)[i]])
        seeded = diffs()
        assert seeded[("mp_walk", "doomed")] >= 1 and seeded[("mp_run", "doomed")] >= 1, seeded

    def test_fire_plan(self, monkeypatch):
        """A sim plan that never fires differs from every Java plan that does."""
        states = [st for st in _states("fire", lambda st: True, 400)
                  if (st["fr"].get("fire_plan") or {}).get("weapons")][:40]
        assert states

        def n_diff():
            return sum(bool(C.compare_plan(st["units"], st["fr"], C.board_for(st["board"]),
                                           C.los_for(st["board"]), st["su"]).get("plan")) for st in states)
        base = n_diff()
        monkeypatch.setattr(C, "sim_plan", lambda me, en, board, lt: ((None, 0, False, ()), ()))
        assert n_diff() == len(states) > base

    def test_fire_plan_stand_up_heat(self, monkeypatch):
        """T-703: a unit that got up (or failed to) this round carries 1 heat
        per attempt in Java's ``heatBuildup`` (MovePathHandler.java:3133),
        which ``FireControl.calcHeatTolerance`` reads. The rebuilt unit takes
        the attempts Java's roll log shows (``corpus.standup_attempts``, the
        state's ``su``), and the report's value is compared as an input. On
        ``topup/bf2_jenner_hbk_s3_1`` obs 23 (a Jenner, 2 = walk 1 + one
        stand-up) the plan matches Java's; without the attempts it does not."""
        from megamek_gym.sim import heat
        st = next(s for s in _fixture()["states"]
                  if C.state_id(s) == "fire:topup/bf2_jenner_hbk_s3_1.json.gz:23:0")
        fr, board, los = st["fr"], C.board_for(st["board"]), C.los_for(st["board"])
        assert st["su"] == [1, 0]
        me, _en = C.fire_units(st["units"], fr, st["su"])
        assert fr["rl_entity"]["heat_buildup"] == 2
        assert heat.movement_heat(me) == 2 and me.standup_attempts == 1
        res = C.compare_plan(st["units"], fr, board, los, st["su"])
        assert res["plan"] is None and res["inputs"] == []
        res = C.compare_plan(st["units"], fr, board, los, [0, 0])
        assert res["plan"] is not None and res["inputs"] == [("heat_buildup", 1, 2)]

    def test_stand_up_attempts_from_the_roll_log(self):
        """The attempts are Java's get-up rolls of the unit in the round, not
        the report's heat less the sim's movement heat: on
        ``topup/downtown_preta_preta_s1_1`` (round 10) the target Preta's two
        get-up rolls on a rubble hex are logged under the terrain modifier
        ("Rubble", ``roll.getLastPlainDesc()``) and count, as the report's
        heat_buildup 4 = run 2 + 2 attempts says (one of six such states
        on the slice). The rule on a made-up log: a "Rubble" roll counts
        only for a unit prone at the observation before it."""
        st = next(s for s in _fixture()["states"]
                  if C.state_id(s) == "fire:topup/downtown_preta_preta_s1_1.json.gz:21:0")
        assert st["su"] == [0, 2] and st["fr"]["opp_entity"]["heat_buildup"] == 4
        _me, en = C.fire_units(st["units"], st["fr"], st["su"])
        from megamek_gym.sim import heat
        assert en.standup_attempts == 2 and heat.movement_heat(en) == 4
        game = {"obs": [
            {"round": 8, "units": [{"id": 2, "prone": True}]},
            {"round": 8, "psrs": [{"entity_id": 2, "trigger": "Rubble"},
                                  {"entity_id": 2, "trigger": "getting up"},
                                  {"entity_id": 1, "trigger": "getting up"},
                                  {"entity_id": 2, "trigger": "entering Rubble"}],
             "units": [{"id": 2, "prone": False}]},
            # a "Rubble" roll of a standing unit (a skid on rubble) is no get-up
            {"round": 8, "psrs": [{"entity_id": 2, "trigger": "Rubble"}]},
            {"round": 9, "psrs": [{"entity_id": 2, "trigger": "getting up"}]},
            {"round": 9, "psrs": [{"entity_id": 2, "trigger": "getting up"}]},
        ]}
        assert [C.standup_attempts(game, r, 2) for r in (8, 9)] == [3, 1]

    def test_heat_buildup_is_compared(self, monkeypatch):
        """Seeded error: the sim's run heat 1 too low. ``heat_buildup`` is a
        real comparison: every fire state whose attacker ran reports it (the
        attempts come from the roll log, so they cannot absorb the shortfall,
        as the former ``heat_buildup - movement heat`` attempts did)."""
        from megamek_gym.sim import heat
        states = [st for st in _fixture()["states"] if st["k"] == "fire"
                  and C.java_plan(st["fr"]) is not None and "heat_buildup" in st["fr"]["rl_entity"]]

        def inputs():
            c = Counter()
            for st in states:
                res = C.compare_plan(st["units"], st["fr"], C.board_for(st["board"]),
                                     C.los_for(st["board"]), st["su"])
                if "skip" in res:
                    continue
                for key, _s, _j in res["inputs"]:
                    if key == "heat_buildup":
                        c[st["fr"]["rl_entity"].get("moved")] += 1
            return c
        assert inputs() == Counter()
        orig = heat.movement_heat
        monkeypatch.setattr(heat, "movement_heat",
                            lambda u: orig(u) - (u.movement_type in ("run", "skid")))
        seeded = inputs()
        assert set(seeded) == {"MOVE_RUN", "MOVE_SKID"} and seeded["MOVE_RUN"] >= 100, seeded

    def test_fire_plan_ammo_at_the_volley(self, monkeypatch):
        """T-703: on ``topup/woodland_jenner_jenner_s1_4`` obs 38 the target's
        right torso, doomed in the observation before, is destroyed at the
        volley with the SRM bin in it: the report's ``ammo_shots`` is [0], the
        SRM 4 is crippled (Mounted.java:1544-1547), the target's potential
        damage is 0 and FireControl.calcTargetPotentialDamageMultiplier is 1
        (FireControl.java:1846-1848): Princess fires nothing. The rebuilt
        units take the report's bins (``corpus.fire_units``); with the
        observation's 22 rounds the sim fires."""
        st = next(s for s in _fixture()["states"]
                  if C.state_id(s) == "fire:topup/woodland_jenner_jenner_s1_4.json.gz:38:0")
        fr, board, los = st["fr"], C.board_for(st["board"]), C.los_for(st["board"])
        assert fr["opp_entity"]["ammo_shots"] == [0]
        _me, en = C.fire_units(st["units"], fr, st["su"])
        assert en.ammo_remaining == [0] and all(en.weapon_inoperable(i)
                                                for i in range(len(en.template.weapons)))
        assert C.compare_plan(st["units"], fr, board, los, st["su"])["plan"] is None
        orig = C.fire_units

        def obs_bins(pre, fr_, su, elev=None):
            u = orig(pre, fr_, su, elev)
            pe = next(p for p in pre if p.get("owner") == fr_["opp_entity"]["owner"]
                      and p.get("crit_state") is not None)
            u[1].ammo_remaining[:] = [a["shots_remaining"] for a in pe["ammo"]]
            return u
        monkeypatch.setattr(C, "fire_units", obs_bins)
        assert C.compare_plan(st["units"], fr, board, los, st["su"])["plan"] is not None

    def test_ammo_shots_of_another_length_is_an_error(self):
        """The report's bins replace the observation's only bin for bin; a
        list of another length is an error, as in the live validator
        (``fire_plan.validate_fire_plan_trace``), never the observation's bins."""
        st = next(s for s in _fixture()["states"]
                  if C.state_id(s) == "fire:topup/woodland_jenner_jenner_s1_4.json.gz:38:0")
        fr = copy.deepcopy(st["fr"])
        fr["opp_entity"]["ammo_shots"] = [0, 0]
        with pytest.raises(ValueError, match="2 Java bins, 1 sim bins"):
            C.fire_units(st["units"], fr, st["su"])


#: rule -> the states each pre-merge rule moves on the slice: by kind, and
#: which ones (sha256 of the sorted state ids, one per line)
OLD_RULE_STATES = {
    "water": ({"fire": 24}, "80a01a5781c7fe2a6f7c38fc360a71c5af68364c46ce0e36ca1c918365acf816"),
    "jump_water": ({"move": 79}, "caa7583079cb7ac30089c9d3d3ea7bd34b319dcb70a42d5145692aeb15406326"),
    # 48 since the rebuilt units carry the stand-up heat and the volley's bins
    # (T-703): the 15 states that closes are states where the old fire control
    # differs too; one jump (downtown_jenner_jenner_s1_0 obs 6) it no longer moves
    "fire_control": ({"fire": 48}, "5067b2336044493520cb9db043e15baa2fd2e32d95f135eef6fdb682e7f06739"),
}


def _old_rule(monkeypatch, rule: str) -> None:
    """The pre-merge Java's rule *rule* (T-208), as a seeded error: ``water``
    no +1 for the depth-1 water a mek stands in (T-210); ``jump_water`` a jump
    into water on the walking table (T-211); ``fire_control`` the pre-merge
    fire control (T-212, T-339, T-340; ``fire_plan.PRE_MERGE_FIRE_CONTROL``)."""
    from megamek_gym.sim import firing, game_movement, movement, princess_paths
    if rule == "water":
        monkeypatch.setattr(firing, "water_cover_plus", lambda *a, **k: False)
    elif rule == "jump_water":
        for mod in (movement, game_movement, princess_paths):
            monkeypatch.setattr(mod, "jump_water_psr_modifier", movement.water_psr_modifier)
    else:
        from tests.sim_validation.fire_plan import PRE_MERGE_FIRE_CONTROL, pre_merge_fire_control
        pre_merge_fire_control(monkeypatch, *PRE_MERGE_FIRE_CONTROL)


@pytest.mark.parametrize("rule, want", OLD_RULE_STATES.items())
def test_the_old_rule_differs_on_the_record(monkeypatch, rule, want):
    """Seeded-error control: each pre-merge rule the slice was once replayed
    under (``pre_merge``'s switches, removed with the re-collection on the
    merged Java, T-208 P3) moves states of the record; exact counts and the
    states themselves."""
    counts, digest = want
    _old_rule(monkeypatch, rule)
    exp = _expected()["states"]
    ids = sorted(state_id(st) for st in _fixture()["states"]
                 if summarize_state(st) != exp[state_id(st)])
    assert dict(Counter(i.split(":")[0] for i in ids)) == counts, ids
    assert hashlib.sha256("\n".join(ids).encode()).hexdigest() == digest, ids


# ---------------------------------------------------------------------------
# The checked causes of the moves around buildings (M-building-*,
# M-roof-jump-alt; corpus.building_causes). Since T-741 the RL list on a
# board with buildings is Java's step search for every start
# (``inside.rl_moves`` / ``jump_moves``): the floor-rule, weak-building and
# roof-jump moves are gone. The default search it replaced from a street or
# roof start (``movement._building_step_search`` off) is the seeded error
# that brings each of them back; each test switches the rule the tag names
# and finds exactly the tagged moves, nothing else.
# ---------------------------------------------------------------------------

def _diffs(st: dict) -> tuple[set, dict]:
    """({(side, variant)} sim-only / Java-only, {(side, variant): cause tag})."""
    o = {"units": st["units"], "active_entity_id": st["active"], "moves": st["moves"],
         "pre": st.get("pre"), "bld": st.get("bld")}
    res = C.compare_moves(o, C.board_for(st["board"]))
    if "skip" in res:
        return set(), {}
    return ({("S", v) for v, _l, _p in res["sim_only"]} | {("J", v) for v, _p in res["java_only"]},
            res["cause"])


def _tagged_states() -> list[dict]:
    return [st for st in _fixture()["states"] if st["k"] == "move" and _diffs(st)[1]]


def _old_search(monkeypatch) -> None:
    """Seeded error: the default search from a street or roof start on a
    board with buildings (the RL list before T-741)."""
    monkeypatch.setattr(movement, "_building_step_search", False)


@lru_cache(maxsize=1)
def _old_tags() -> dict:
    """{state id: {(side, variant): tag}} under the old search (``_old_search``)."""
    mp = pytest.MonkeyPatch()
    try:
        _old_search(mp)
        return {C.state_id(st): t for st in _fixture()["states"] if st["k"] == "move"
                for t in (_diffs(st)[1],) if t}
    finally:
        mp.undo()


def _states_by_id() -> dict:
    return {C.state_id(st): st for st in _fixture()["states"]}


class TestBuildingCauses:
    def test_tags(self):
        """Java's step search for every start: of the checked causes only
        the rubble roll (T-009) is left."""
        tags = Counter()
        for st in _tagged_states():
            tags.update(_diffs(st)[1].values())
        assert dict(tags) == {C.CAUSE_RUBBLE: 9}

    def test_old_search_brings_them_back(self):
        """Seeded error: the default search from a street or roof start
        brings back exactly the floor-rule, weak-building and roof-jump moves
        of the T-720 diagnosis (21 states, 497 moves); with Java's step
        search those 21 states are exact (no sim-only or Java-only move)."""
        tags = Counter(t for d in _old_tags().values() for t in d.values())
        assert dict(tags) == {C.CAUSE_FLOOR: 377, C.CAUSE_WEAK: 60, C.CAUSE_RUBBLE: 9,
                              C.CAUSE_ROOF_JUMP: 60}
        by_id = _states_by_id()
        held = [sid for sid, d in _old_tags().items() if set(d.values()) - {C.CAUSE_RUBBLE}]
        assert len(held) == 21
        assert sum(len(_old_tags()[sid]) for sid in held) == 497
        left = {sid: _diffs(by_id[sid])[0] for sid in held}
        assert all(not d for d in left.values()), {k: len(v) for k, v in left.items() if v}

    def test_floor_rule_switch(self, monkeypatch):
        """Seeded error: Java's search without the floor rule (inside's
        switches) offers the floor-tagged moves again (376 of 377: the last
        needs the weak-building rule too); under the old search the check
        tags none without it."""
        from megamek_gym.sim import inside
        by_id = _states_by_id()
        floor = {(sid, k) for sid, d in _old_tags().items() for k, t in d.items()
                 if t == C.CAUSE_FLOOR}
        states = sorted({sid for sid, _k in floor})
        monkeypatch.setattr(inside, "_floor_rule", False)
        monkeypatch.setattr(inside, "_turn_floor_check", False)
        back = {(sid, k) for sid in states for k in _diffs(by_id[sid])[0]}
        assert len(floor) == 377 and len(floor & back) == 376, len(floor & back)
        _old_search(monkeypatch)
        assert not any(C.CAUSE_FLOOR in _diffs(by_id[sid])[1].values() for sid in states)

    def test_weak_buildings_searched(self, monkeypatch):
        """Under the old search, without its weak-building refusal
        (``unit_tonnage`` 0 in the searches, T-234's change): 31 of the 60
        weak-building moves close; the other 29 need the floor rule as well
        (Java's search keeps the weak path at their node only under it)."""
        by_id = _states_by_id()
        weak = {(sid, k) for sid, d in _old_tags().items() for k, t in d.items()
                if t == C.CAUSE_WEAK}
        states = sorted({sid for sid, _k in weak})

        def no_tonnage(f):
            def g(*a, **k):
                k["unit_tonnage"] = 0
                return f(*a, **k)
            return g
        _old_search(monkeypatch)
        for name in ("_search_outputs", "_facing_bfs_deque"):
            monkeypatch.setattr(movement, name, no_tonnage(getattr(movement, name)))
        left = {(sid, k) for sid in states for k in _diffs(by_id[sid])[0]}
        assert len(weak) == 60 and len(weak - left) == 31

    def test_rubble_roll(self, monkeypatch):
        """Java's rubble roll (base piloting, +0 for rubble below level 6) on
        every hex step into rubble of a standing unit's ground path: the 9
        rubble-tagged moves fall under the fall tolerance, and RUBBLE_UNTAGGED
        other moves of the same states change, nothing new."""
        orig = movement._rl_collapse_filter

        def with_rubble(moves, unit, board, others):
            out = orig(moves, unit, board, others)
            if unit.prone:
                return out
            p = movement._psr_success_prob(unit.base_piloting_target())
            for m in out:
                if not m.get("is_jump"):
                    m["success_probability"] *= p ** sum(
                        board._terr[x][y] == int(C.Terrain.RUBBLE) for x, y in m.get("path", ()))
            return out
        states = [st for st in _fixture()["states"] if st["k"] == "move" and (st.get("bld") or {}).get("r")]
        before = {C.state_id(st): _diffs(st) for st in states}
        monkeypatch.setattr(movement, "_rl_collapse_filter", with_rubble)
        gone, new = Counter(), 0
        for st in states:
            d0, tags = before[C.state_id(st)]
            d1 = _diffs(st)[0]
            gone.update(tags.get(k, "untagged") for k in d0 - d1)
            new += len(d1 - d0)
        assert dict(gone) == {C.CAUSE_RUBBLE: 9, "untagged": RUBBLE_UNTAGGED} and new == 0, (gone, new)

    def test_roof_jump_start_altitude(self, monkeypatch):
        """Under the old search, a jump off a roof started at the entity's
        own elevation (Java), not the building group's highest roof: exactly
        the 60 tagged jumps close on the whole slice, nothing new -- the rule
        ``inside.jump_search`` has (T-740)."""
        from megamek_gym.sim.elevation import unit_elevation
        _old_search(monkeypatch)
        orig = movement._enumerate_jump_moves

        def own_start(unit, board, *a, **k):
            if k.get("start_alt") is None and board.has_building(unit.x, unit.y):
                k["start_alt"] = board._elev[unit.x][unit.y] + unit_elevation(unit, board)
            return orig(unit, board, *a, **k)
        states = [st for st in _fixture()["states"] if st["k"] == "move"
                  and "Downtown" in st["board"]]
        before = {C.state_id(st): _diffs(st) for st in states}
        monkeypatch.setattr(movement, "_enumerate_jump_moves", own_start)
        gone, new = Counter(), 0
        for st in states:
            d0, tags = before[C.state_id(st)]
            d1 = _diffs(st)[0]
            gone.update(tags.get(k, "untagged") for k in d0 - d1)
            new += len(d1 - d0)
        assert dict(gone) == {C.CAUSE_ROOF_JUMP: 60} and new == 0, (gone, new)


#: moves of the rubble states that the rubble roll changes besides the 9
#: tagged ones (4 under the old search, T-720)
RUBBLE_UNTAGGED = 4
