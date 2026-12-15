"""The RL legal-move list against Java's with Java's building state (T-016, no JVM).

``tests/test_java_corpus.py``'s slice (megamek ``ce1c938d5f``) keeps no
building state: its comparator reads the board file, and its ``M-inside``
residue was put down to that without a check (buildings step B3). The
re-collection on megamek ``rl-building-fields`` ``4df46c5cb8``
(``runs/java_corpus/4df46c5cb8``) records Java's building state with each
observation (``bld``: CF, phase CF, basement, basement collapse per differing
hex, the rubble hexes), and ``corpus.compare_moves`` reads it since T-016
(``corpus.board_with_buildings``).

On the whole of that corpus (466 games, 16,492 move states compared) the
building state takes ``M-inside`` from 64,975 entries in 735 states to none:
2,946 of the 2,947 move states with the unit inside a building or basement
are variant-exact both ways (the other is ``M-pilot-out``). 715 of the 773 move
states whose comparison it changes are the inside probes
(``tests/test_buildings_inside.py`` pins them with Java's building state);
the other 58, from played games (sets ``topup`` / ``skid``), are this file's
fixture: ``tests/data/java_corpus_building_states.json.gz``
(``java_corpus.py slice-buildings``: every move state of those sets whose
residual classes change when the comparator reads the record's building
state). Both comparisons are pinned: with it (the truth) and without it (the
control: what the board file alone gives).
"""
from __future__ import annotations

from collections import Counter
from functools import lru_cache

import pytest

from tests.sim_validation import corpus as C

pytestmark = pytest.mark.skipif(
    not C.BUILDING_FIXTURE.exists()
    or not (C.REPO.parent / "megamek").exists() and not (C.REPO / "megamek").exists(),
    reason="fixture or the megamek board files are missing")


@lru_cache(maxsize=1)
def _fixture() -> dict:
    return C.load_fixture(C.BUILDING_FIXTURE)


def _mechanisms(with_buildings: bool):
    """(mechanism totals, residual mechanisms per state id, counts)."""
    total, per_state, n = Counter(), {}, Counter()
    for st in _fixture()["states"]:
        if not with_buildings:
            st = {k: v for k, v in st.items() if k != "bld"}
        rec = C.state_record(st)
        res = rec["res"]
        n["compared"] += "skip" not in res
        n["variant-exact both ways"] += not (res["sim_only"] or res["java_only"])
        inside = any(t in ("in-building", "in-basement") for t in rec["tags"])
        n["unit inside"] += inside
        n["unit inside, variant-exact"] += inside and not (res["sim_only"] or res["java_only"])
        m = Counter()
        for k, v in C.classes(rec, C.board_for(st["board"])).items():
            m[C.mechanism_of(C.class_key("move", k))] += v
        total.update(m)
        if m:
            per_state[C.state_id(st)] = dict(sorted(m.items()))
    return dict(total), per_state, dict(n)


# With Java's building state. M-prob / M-path / M-variant: the known
# path-identity classes, here on paths through a hex that is rubble in Java:
# Java rolls on entering rubble, the sim does not (TODO.md T-009; every
# success-probability difference of the fixture is on such a path,
# test_probability_differences_are_rubble_rolls). M-rubble: units standing on
# rubble -- the same roll. Before the searches entered buildings too weak for
# the unit (2026-12-15, TestWeakBuildings): M-prob 752, M-path 184, M-variant
# 11, M-building 1 (a sim-only variant), and the two Preta states on rubble
# had 26 M-rubble each, 2 of them sim-only variants Java refuses as a
# building collapse; variant-exact 48 of 58.
WITH = {"M-prob": 714, "M-path": 150, "M-rubble": 76, "M-variant": 8}
WITH_STATES = {
    "move:topup/downtown_locust_locust_s0_1.json.gz:28": {"M-path": 14, "M-prob": 68},
    "move:topup/downtown_locust_locust_s0_1.json.gz:29": {"M-prob": 79, "M-variant": 1},
    "move:topup/downtown_locust_locust_s0_1.json.gz:30": {"M-path": 1, "M-prob": 44, "M-variant": 2},
    "move:topup/downtown_locust_locust_s0_1.json.gz:31": {"M-path": 34, "M-prob": 57},
    "move:topup/downtown_locust_locust_s0_1.json.gz:32": {"M-path": 1, "M-prob": 82, "M-variant": 2},
    "move:topup/downtown_locust_locust_s0_1.json.gz:34": {"M-path": 18, "M-prob": 64},
    "move:topup/downtown_locust_locust_s0_1.json.gz:35": {"M-path": 25, "M-prob": 84},
    "move:topup/downtown_preta_hbk_s2_3.json.gz:31": {"M-variant": 2},
    "move:topup/downtown_preta_hbk_s2_3.json.gz:33": {"M-path": 5, "M-prob": 22},
    "move:topup/downtown_preta_hbk_s2_3.json.gz:34": {"M-path": 5, "M-rubble": 29},
    "move:topup/downtown_preta_hbk_s2_3.json.gz:37": {"M-path": 5, "M-rubble": 29},
    "move:topup/downtown_preta_preta_s1_3.json.gz:25": {"M-rubble": 5},
    "move:topup/downtown_preta_preta_s1_3.json.gz:26": {"M-path": 6, "M-prob": 6},
    "move:topup/downtown_preta_preta_s1_3.json.gz:29": {"M-path": 11, "M-prob": 16},
    "move:topup/downtown_preta_preta_s1_3.json.gz:31": {"M-prob": 18},
    "move:topup/downtown_preta_preta_s1_3.json.gz:36": {"M-path": 2, "M-prob": 5},
    "move:topup/downtown_preta_preta_s1_3.json.gz:39": {"M-path": 3, "M-prob": 6, "M-variant": 1},
    "move:topup/downtown_treb_treb_s0_2.json.gz:28": {"M-prob": 18},
    "move:topup/downtown_treb_treb_s0_2.json.gz:30": {"M-prob": 28},
    "move:topup/downtown_treb_treb_s0_2.json.gz:31": {"M-path": 1, "M-prob": 36},
    "move:topup/downtown_treb_treb_s0_2.json.gz:36": {"M-prob": 1},
    "move:topup/downtown_treb_treb_s0_2.json.gz:38": {"M-path": 7, "M-prob": 11},
    "move:topup/downtown_treb_treb_s1_3.json.gz:18": {"M-rubble": 2},
    "move:topup/downtown_treb_treb_s1_3.json.gz:19": {"M-prob": 37},
    "move:topup/downtown_treb_treb_s1_3.json.gz:21": {"M-path": 1, "M-rubble": 8},
    "move:topup/downtown_treb_treb_s1_3.json.gz:22": {"M-prob": 10},
    "move:topup/downtown_treb_treb_s1_3.json.gz:23": {"M-prob": 2},
    "move:topup/downtown_treb_treb_s1_3.json.gz:24": {"M-path": 3, "M-prob": 11},
    "move:topup/downtown_treb_treb_s1_7.json.gz:17": {"M-path": 3, "M-rubble": 3},
    "move:topup/downtown_treb_treb_s1_7.json.gz:18": {"M-path": 2, "M-prob": 6},
    "move:topup/downtown_treb_treb_s1_7.json.gz:19": {"M-path": 3, "M-prob": 3},
}
WITH_COUNTS = {"compared": 58, "variant-exact both ways": 53, "unit inside": 27,
               "unit inside, variant-exact": 27}
# The control: the same states on the board file (the comparator before
# T-016). Six units on rubble then read as inside a building.
# (M-path 245, M-prob 211, M-variant 208 before 2026-12-15)
WITHOUT = {"M-inside": 3290, "M-building": 565, "M-path": 207, "M-prob": 154, "M-variant": 179}
# test_probability_differences_are_rubble_rolls: shared variants (same path)
# whose success probability differs (596 before 2026-12-15)
PROB_DIFFS = 576
WITHOUT_COUNTS = {"compared": 58, "variant-exact both ways": 3, "unit inside": 33,
                  "unit inside, variant-exact": 3}


class TestBuildingState:
    def test_fixture(self):
        fx = _fixture()
        assert fx["meta"]["megamek"] == "4df46c5cb8"
        assert fx["meta"]["sets"] == ["skid", "topup"]
        assert fx["meta"]["n"] == {"move states with building state": 7112, "kept": 58}
        assert len(fx["states"]) == 58 and all(st["bld"] for st in fx["states"])

    def test_with_javas_building_state(self):
        total, per_state, n = _mechanisms(True)
        assert total == WITH
        assert per_state == WITH_STATES
        assert n == WITH_COUNTS

    def test_without_it(self):
        total, _per_state, n = _mechanisms(False)
        assert total == WITHOUT
        assert n == WITHOUT_COUNTS

    def test_probability_differences_are_rubble_rolls(self):
        """Every shared variant whose success probability differs has the sim
        higher and a path through a hex that is rubble in Java's record
        (Java's ``checkRubbleMove``; the sim has no rubble roll, T-009)."""
        n = Counter()
        for st in _fixture()["states"]:
            res = C.state_record(st)["res"]
            rubble = {(x, y) for x, y, _level in st["bld"]["r"]}
            start = tuple(res["start"][:2])
            for _v, sim, java in res["prob_diff"]:
                hexes = {h for g in sim for h in g[1]} | {start}
                assert hexes & rubble, (C.state_id(st), _v)
                assert min(g[0] for g in sim) > min(g[0] for g in java), (C.state_id(st), _v)
                n["differences"] += 1
        assert n["differences"] == PROB_DIFFS



# ---------------------------------------------------------------------------
# Paths through buildings too weak for the unit (2026-12-15)
# ---------------------------------------------------------------------------
# Java's RL list (RLBotClient.enumerateLegalMoves) takes one path per end state
# and tier from LongestPathFinder, whose only filters are the MP length and
# MovePathLegalityFilter (LongestPathFinder.java:87-93; MoveStep.isMovementPossible
# has no weight rule): a path into a building / bridge hex whose CF is below the
# unit's weight + 10 is searched like any other and can hold its node. The
# collapse filter (willBuildingCollapse, RLBotClient.java:1743, 1934-1967) comes
# after the choice (addWalkAndRunPaths), so the end state goes with it. Until
# 2026-12-15 the sim's searches refused such a step (``unit_tonnage``), so the
# node kept a path around the building and the sim offered a variant Java
# refuses: the Preta on rubble at (1, 14) of topup/downtown_preta_hbk_s2_3,
# observations 34 and 37, two variants to (0, 16) via (1, 15) where Java's
# path to the same (MP, hexes) is through the weak building (0, 15).

_PRETA_ON_RUBBLE = ("move:topup/downtown_preta_hbk_s2_3.json.gz:34",
                    "move:topup/downtown_preta_hbk_s2_3.json.gz:37")
_REFUSED = [(0, 16, 2, False, 8, 2), (0, 16, 3, False, 7, 2)]
# Sim-only variants Java's pre-filter list refuses as building_collapse, per
# state. Left: the same tie between a path through a weak building and one
# around it, the other way (TODO.md T-245).
COLLAPSE_SIM_ONLY = {
    "move:topup/downtown_locust_locust_s0_1.json.gz:30": [(1, 15, 2, False, 12, 4)],
    "move:topup/downtown_preta_preta_s1_3.json.gz:39": [(12, 15, 4, False, 8, 2)],
}
# The control: with the weight rule back in the searches
COLLAPSE_SIM_ONLY_SEEDED = {
    "move:topup/downtown_preta_hbk_s2_3.json.gz:34": _REFUSED,
    "move:topup/downtown_preta_hbk_s2_3.json.gz:37": _REFUSED,
    "move:topup/downtown_preta_preta_s1_3.json.gz:39": [(12, 15, 4, False, 8, 2)],
    "move:topup/downtown_locust_locust_s0_1.json.gz:30": [(1, 15, 2, False, 12, 4)],
    "move:topup/downtown_treb_treb_s0_2.json.gz:31": [(0, 16, 3, False, 8, 2)],
}


def _weight_rule_searches(monkeypatch):
    """The searches as before 2026-12-15: no step into a building or bridge
    whose CF is below the unit's weight + 10 (``unit_tonnage``)."""
    from megamek_gym.sim import movement
    tons = {}
    real_outputs, real_search = movement._search_outputs, movement._facing_bfs_deque

    def outputs(*a, **kw):
        kw.setdefault("unit_tonnage", tons["t"])
        return real_outputs(*a, **kw)

    def search(*a, **kw):
        kw.setdefault("unit_tonnage", tons["t"])
        return real_search(*a, **kw)
    monkeypatch.setattr(movement, "_search_outputs", outputs)
    monkeypatch.setattr(movement, "_facing_bfs_deque", search)

    def enumerate_fn(me, board, enemies):
        tons["t"] = me.template.tonnage + 10
        return movement.enumerate_moves(me, board, enemies)
    return enumerate_fn


def _collapse_sim_only(enumerate_fn=None) -> dict:
    out = {}
    for st in _fixture()["states"]:
        o = {"units": st["units"], "active_entity_id": st["active"], "moves": st["moves"],
             "pre": st.get("pre"), "bld": st.get("bld")}
        res = C.compare_moves(o, C.board_for(st["board"]), enumerate_fn)
        refused = [v for v, lab, _path in res["sim_only"] if lab == "variant building_collapse"]
        if refused:
            out[C.state_id(st)] = refused
    return out


class TestWeakBuildings:
    def test_java_refuses_the_two_variants(self):
        """Java enumerated both and refused them as a collapse (its pre-filter
        verdict); neither start, (1, 15) nor (0, 16) is a building hex there."""
        for st in _fixture()["states"]:
            if C.state_id(st) not in _PRETA_ON_RUBBLE:
                continue
            by_var, _ = C._verdicts(st["pre"])
            assert [by_var[v] for v in _REFUSED] == ["building_collapse"] * 2
            board = C.board_with_buildings(st, C.board_for(st["board"]))
            assert [board.has_building(*h) for h in ((1, 14), (1, 15), (0, 16), (0, 15))] \
                == [False, False, False, True]
            assert board._bldg_cf[0][15] < 40 + 10       # the Preta's weight + 10

    def test_sim_only_collapse_variants_are_the_two_tie_order_ones(self):
        """The sim-only variants Java refuses as building_collapse: none of
        the Preta-on-rubble pair, exactly the two of ``COLLAPSE_SIM_ONLY``
        (tie order, TODO.md T-245)."""
        got = _collapse_sim_only()
        assert not set(got) & set(_PRETA_ON_RUBBLE)
        assert got == COLLAPSE_SIM_ONLY

    def test_weight_rule_in_the_search_is_reported(self, monkeypatch):
        """Control: the searches' weight rule (before 2026-12-15) brings the
        refused variants back."""
        got = _collapse_sim_only(_weight_rule_searches(monkeypatch))
        assert got == COLLAPSE_SIM_ONLY_SEEDED
