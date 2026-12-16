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


@pytest.fixture(autouse=True)
def _pre_merge_java(monkeypatch):
    """The corpus is the pre-merge Java's (T-208): replayed under that Java's
    water / building cover and jump-into-water rules
    (``tests/sim_validation/pre_merge.py``; T-210, T-211) until it is
    re-collected. A test's own patch of the same function stays."""
    from tests.sim_validation.pre_merge import pre_merge_rules
    pre_merge_rules(monkeypatch)


def test_the_merged_rules_differ_on_the_record(monkeypatch):
    """Under the merged Java's rules the pre-merge records differ in the fire
    states with a mek in depth-1 water (the +1 "(water)") and the move states
    with a jump into water (the flat 0), nowhere else; exact counts."""
    from tests.sim_validation.pre_merge import merged_rules, pre_merge_rules
    merged_rules(monkeypatch)
    pre_merge_rules(monkeypatch, cover=False, jump_water=False)   # fire control: below
    exp = _expected()["states"]
    got = Counter(state_id(st).split(":")[0] for st in _fixture()["states"]
                  if summarize_state(st) != exp[state_id(st)])
    assert got == {"fire": 32, "move": 65}, got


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
PINNED: dict[str, tuple[str, int]] = {
    # --- RL legal-move list -------------------------------------------------
    # RLBotClient.java:549-552 wakes the client's copy of an unconscious pilot
    "M-pilot-out": ("verified", 10053),
    # M-gyro2 (143 on the slice until 2026-11-29) is gone: computePaths starts a prone unit
    # with GET_UP (RLBotClient.java:1614-1616), illegal with a destroyed gyro
    # (MoveStep.java:2256-2262) but for a unit with run MP 1 (:2299-2304); the sim lists
    # the same (tests/test_legal_list_fixes.py::TestGyroProne). No allowance left.
    # willBuildingCollapse (RLBotClient.java:1705-1737) adds the mass of every unit in
    # the hex, the mover included (BotClient.java:753-770); a bridge is a building
    # (Board.java:429-435) -- ported 2026-11-29 (movement._rl_will_building_collapse;
    # tests/test_legal_list_fixes.py::TestStructureMass). M-deck 5204 and M-roof 1567 before.
    # Left on the deck: steps off it into the water ahead of a unit facing off the bridge's
    # exits, which Java's search does not return within walk MP (unverified), and the path
    # a move carries (Java filters the one path it keeps per end state: a turn first in the
    # start hex drops the end state on one side and not the other, both ways).
    # 91 until 2026-12-01: the steps off the deck into the water ahead are Java's
    # deck-to-water rule (Entity.calcElevation, Entity.java:2459-2476, leaves the unit
    # at elevation 0 in the water; isElevationValid, MoveStep.java:3726; dropped in the
    # search, MovePathLegalityFilter.java:79-80) -- ported (movement._deck_water_steps;
    # tests/test_rl_list_legality.py). Left: the path a move carries.
    "M-deck": ("verified (mass and deck-to-water ported; path identity known)", 7),
    # Left on a roof: the path a move carries, as on the deck
    "M-roof": ("known (path identity under the ported collapse filter)", 55),    # 153 before the level-aware stacking check (B2 review L2: no step onto an occupied roof)
    # split from M-roof 2026-11-29: jumps off a roof Java rules out (altitude, cascade) or
    # does not enumerate; needs the unit's elevation and Java's one jump path per landing hex
    "M-roof-jump": ("unverified", 84),
    # 3589 before the prone unit's jump (2026-11-29): a prone unit inside a building is
    # on the roof to the sim, which now lists its jumps from there (+104 on the slice)
    # ... and 3693 before the collapse filter's mass term, which applies to a unit inside too
    # 2405 before buildings step B2 (2026-12-01): the reconstruction seats Java's
    # elevation and a unit inside gets the moves that stay in its hex
    # (movement.inside_moves): the sim-only roof moves of 8 decisions are gone;
    # what is left is Java's moves out of the building (B3)
    # 2138 before buildings step B3 (2026-12-01): the moves out of a building are
    # Java's (megamek_gym.sim.inside); 6 of the 13 states inside are now exact. The 662
    # left are in 7 states whose list depends on building state this corpus does not
    # keep (ce1c938d5f: no basement types, no CF; the comparator reads the board file):
    # 2 fit Java's list exactly with a one-deep basement under the unit, 1
    # (skid/dt_locust_1:15) is exact in tests/data/building_states.json.gz, which
    # carries Java's building state; with it all 286 compared decisions inside and all
    # 2,660 inside probes are exact (tests/test_buildings_inside.py)
    # 633 since buildings step B4 (2026-12-01): its 662 were 611 move + 51 fire entries;
    # line of sight from each unit's own elevation (inside, in a basement) took the
    # fire part to 22 (-41 toward Java, +12 new): the 12 are 4 states whose record lacks
    # what the comparator needs -- a unit "standing inside" on a hex Java shows as rubble
    # in its 4df46c5cb8 re-collection (this slice keeps no building state: the sim adds
    # the short-building cover / same-building +1 Java has not) and one volley elevation
    # the record does not carry (the unit moved before the next observation: the sim
    # reads the roof, Java had it inside); every such state of the 4df46c5cb8 corpus,
    # which carries both, is exact (docs/experiments/2026-12-01-buildings-b4.md)
    # Verified since T-016 (2026-12-15) on the 4df46c5cb8 corpus, whose records carry
    # Java's building state and which the comparator reads (corpus.board_with_buildings):
    # M-inside 64,975 -> 0 there, 2,946 of its 2,947 inside move states variant-exact
    # (tests/test_java_corpus_buildings.py). This slice's records carry none: the 633 stay.
    "M-inside": ("verified (this slice keeps no building state: basements, CF, rubble; some volley elevations)", 633),
    # F-roof (27 on the slice until 2026-12-01) is gone: buildings step B4 draws a mek on
    # a roof on the roof (firing.unit_top: level + elevation + height, Java's
    # LosEffects.calculateLOS, LosEffects.java:642-653). No allowance left.
    # 3051 before the collapse filter's mass term (Java counts a unit under the bridge too)
    # ... 1244 before the deck-to-water rule (2026-12-01): the sim's unit on the bridge
    # hex is on the deck, so its steps into the water beside it are now refused; Java's
    # unit is under the bridge, and Java's list has no step into the water there either:
    # the cause is the Java-order search's tie order plus the own-mass collapse filter
    # (+12: Java-only (hex, facing) 8 fewer, 8 more Java-only and 10 more sim-only
    # variants at shared end states, 2 sim-only (hex, facing)) -- the declared boundary;
    # and B2 (-10): the reconstruction seats Java's elevation under the bridge; the line
    # of sight of 2 BattleForce 2 fire states then agrees with Java (no game puts a unit
    # there: BattleForce 2 game hashes unchanged). 1256 on batch-1201, 1234 on buildings-b4
    "M-under-bridge": ("partly verified (how play gets there unverified)", 1246),
    # RLBotClient.java:1504-1512: GET_UP + START_JUMP -- ported 2026-11-29 (6414 before;
    # tests/test_legal_list_fixes.py::TestProneJump). Left: one state, the six facings of
    # the hex of an enemy lying in depth-1 water (the M-enemy-hex rule in a prone state)
    "M-prone-jump": ("unverified (jump onto the enemy's hex, as M-enemy-hex)", 6),
    # 1106 before the bridge rule; 1107 before the water-run / deck-to-water rules (2026-12-01)
    "M-variant": ("known (path identity, sim-status 'Skidding')", 1033),
    # 510 before the prone unit's jump: +66 in three prone states whose rebuilt unit has more
    # jump MP than Java's (the unit comparator's mp_jump difference: F-breach / U-other)
    "M-jump-path": ("partly verified (RLBotClient.java:1504-1512, MoveStep.java:3524-3533; which path Java keeps unverified)", 576),
    # The rule: "can't run into water unless ... first step, using a bridge" (MoveStep.java:
    # 3455-3475) -- a step onto the bridge hex is a pavement step only from the road at one of
    # its exits (Compute.canMoveOnPavement, Compute.java:6204-6243), so from any other side a
    # run may not make it. Ported 2026-11-29 (movement._runs_onto_bridge_off_pavement;
    # tests/test_legal_list_fixes.py::TestBridgeEntry); 93 before. Left under this class
    # label ("via/to bridge"): end states Java's one path per node loses to a run-prohibited
    # path through the water beside the bridge (the M-superset cause), steps off the deck
    # ... 79 before the water-run / deck-to-water rules (2026-12-01)
    "M-bridge-entry": ("verified and ported; the rest is M-superset's cause on paths over the bridge", 65),
    "M-building": ("unverified", 470),          # 482 before the collapse filter's mass term
    "M-enemy-hex": ("unverified", 18),
    # LongestPathFinder.java:160-232 relaxes on MP and hexes only; run prohibition is
    # inherited along the path (MoveStep.java:677-706, 900) and makes it illegal past walk MP
    # 663 before the prone start's success probability (below): +2, a damaged prone unit's
    # run into depth-2 water that the sim's 0.3 filter dropped and Java's run prohibition drops
    # ... 668 with the bridge rule (+3: other paths of states it changed)
    # ... 608 since the water-run rule (2026-12-01): the default search gave its
    # first-step amnesty to a first hex step after turns (Java: the path's first step
    # only, MoveStep.java:824-840 / 2329-2338) -- the RL list's runs into water are
    # gone (movement._runs_into_water; tests/test_rl_list_legality.py)
    "M-superset": ("verified", 608),
    # 24 before it: -2, moves through water Java keeps for a damaged prone unit
    "M-java-only": ("unverified", 22),
    # M-prone-water-roll (660 on the slice until 2026-11-29) is gone: Mek.canFall() is false
    # while prone (Mek.java:1365-1367), so checkWaterMove (Entity.java:8598-8617) adds no roll
    # to a prone unit's path; the sim's number is Java's
    # (tests/test_legal_list_fixes.py::TestProneWaterRoll). No allowance left.
    # M-prob / M-path: 2497 / 10291 before it: 4 variants the sim carries on another path
    # than Java now have Java's probability (M-prob -> M-path); M-variant 1107 before it
    # 2493 before the bridge rule, 2491 / 10205 before the water-run / deck-to-water rules
    # (2026-12-01: the Java-order search no longer queues the deck-to-water steps Java's
    # legality filter never queues; more of the sim's paths are Java's)
    "M-prob": ("known (path identity, sim-status 'Skidding')", 2256),
    # 10295 before the collapse filter's mass term; 10205 before the level-aware stacking
    # check (B2 review L2) and the water-run / deck-to-water rules; 9807 on batch-1201,
    # 10229 on buildings-b4 (10195 before B3: +34, variants of the 7 M-inside states above,
    # now shared, on another path under the board file's building state)
    "M-path": ("known (path identity)", 9831),
    # --- fire -----------------------------------------------------------------
    # Hull breach, verified as the cause on the records that carry Java's breach state
    # (megamek rl-building-fields: docs/experiments/2026-11-29-bridge-fields-and-breach.md) and
    # ported 2026-11-29 (tests/test_java_corpus_breach.py: 1,125 -> 6 on that slice). This
    # slice's records (ce1c938d5f) have no breach state, so the rebuilt units cannot carry it
    # and the 160 stay: an allowance for the record, not for the sim.
    "F-breach": ("verified cause (hull breach, ported); this slice's records carry no breach state", 160),
    "F-underwater": ("known (not ported, Compute.java:1426-1466)", 20),
    "F-prone-water-arc": ("known (TODO.md T-093, water-cover review)", 9),
    # 25 until the fire line took the side Java takes (unit_fire_los; docs/experiments/
    # 2026-12-16-jumped-target-tohit.md): left, a Downtown line Java draws and the sim does not
    "F-divided": ("known (TODO.md T-023, divided lines)", 2),
    # 73 before B2: the plans of the 2 under-bridge fire states above
    # 71 before B4: 23 plans of the roof / inside states above follow Java's now
    # 48 before the divided-line fire rule (one plan followed a divided-line to-hit)
    "F-plan-follows": ("follows from the fireability / input / line-of-sight difference of the same state", 47),
    "F-plan": ("unverified", 1),
    "F-other": ("unverified", 18),
    # --- unit -------------------------------------------------------------------
    # U-doomed (6 until 2026-12-09) is gone: Java's internal -2 (ARMOR_DOOMED, a leg
    # lost this phase) is rebuilt as the sim's ``locs_lost_this_phase``
    # (reconstruct_unit), and BipedMek.getWalkMP counts the leg only once
    # isLocationBad (after Entity.applyDamage), as the sim's ``leg_bad``
    # (TestControls.test_units_doomed_leg). No allowance left.
    "U-other": ("unverified", 3),
}
# PINNED-END


class TestSlice:
    def test_fixture_meta(self):
        fx = _fixture()
        meta = fx["meta"]
        assert meta["megamek"] == "ce1c938d5f"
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
        res = C.compare_fire(st["units"], st["fr"], board, C.los_for(st["board"]), **kw)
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
        brings the walk / run differences back (U-doomed, 6 before the mark)."""
        states = [st for st in _fixture()["states"]
                  if any(a.get("internal") == -2 and a.get("location") in ("RL", "LL")
                         for u in st["units"] for a in u.get("armor", []))]
        assert len(states) >= 3

        def diffs():
            c = Counter()
            for st in states:
                for _id, field, _s, _j, tag, _wet in C.compare_units({"units": st["units"]})["diff"]:
                    c[(field, tag.strip())] += 1
            return c
        assert diffs() == Counter()
        monkeypatch.setattr(Unit, "leg_bad", lambda self, i: self.loc_destroyed[(Location.RL, Location.LL)[i]])
        seeded = diffs()
        assert seeded[("mp_walk", "doomed")] >= 3 and seeded[("mp_run", "doomed")] >= 3, seeded

    def test_fire_plan(self, monkeypatch):
        """A sim plan that never fires differs from every Java plan that does."""
        states = [st for st in _states("fire", lambda st: True, 400)
                  if (st["fr"].get("fire_plan") or {}).get("weapons")][:40]
        assert states

        def n_diff():
            return sum(bool(C.compare_plan(st["units"], st["fr"], C.board_for(st["board"]),
                                           C.los_for(st["board"])).get("plan")) for st in states)
        base = n_diff()
        monkeypatch.setattr(C, "sim_plan", lambda me, en, board, lt: ((None, 0, False, ()), ()))
        assert n_diff() == len(states) > base


def test_the_merged_fire_control_differs_on_the_record(monkeypatch):
    """The merged Java's fire control alone (T-212 heat tolerance, T-339 plan
    valuation and ammunition, T-340 spot; 2026-12-16-port-fire-control), the
    pre-merge cover and jump rules kept: the fire states whose plan moves;
    exact count."""
    from tests.sim_validation.pre_merge import merged_rules, pre_merge_rules
    merged_rules(monkeypatch)
    pre_merge_rules(monkeypatch, fire_control=False)
    exp = _expected()["states"]
    ids = sorted(state_id(st) for st in _fixture()["states"]
                 if summarize_state(st) != exp[state_id(st)])
    # 42 / 0d4e85bd... before the divided-line fire rule re-pinned 11 fire states
    assert Counter(i.split(":")[0] for i in ids) == {"fire": 43}, ids
    # which states, not only how many: sha256 of the sorted ids, one per line
    assert hashlib.sha256("\n".join(ids).encode()).hexdigest() == "0f1abf23073f4795c29eff8932857c8b0f7e3d30062568f98917051db329232e", ids
