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
# rubble -- the same roll, and 2 sim-only variants Java refuses as a building
# collapse (TODO.md T-234). M-building: one sim-only variant.
WITH = {"M-prob": 752, "M-path": 184, "M-rubble": 76, "M-variant": 11, "M-building": 1}
WITH_STATES = {
    "move:topup/downtown_locust_locust_s0_1.json.gz:28": {"M-path": 11, "M-prob": 71, "M-variant": 1},
    "move:topup/downtown_locust_locust_s0_1.json.gz:29": {"M-prob": 79, "M-variant": 2},
    "move:topup/downtown_locust_locust_s0_1.json.gz:30": {"M-path": 1, "M-prob": 44, "M-variant": 2},
    "move:topup/downtown_locust_locust_s0_1.json.gz:31": {"M-building": 1, "M-path": 38, "M-prob": 57},
    "move:topup/downtown_locust_locust_s0_1.json.gz:32": {"M-path": 4, "M-prob": 82, "M-variant": 3},
    "move:topup/downtown_locust_locust_s0_1.json.gz:34": {"M-path": 26, "M-prob": 59},
    "move:topup/downtown_locust_locust_s0_1.json.gz:35": {"M-path": 23, "M-prob": 86},
    "move:topup/downtown_preta_hbk_s2_3.json.gz:31": {"M-variant": 1},
    "move:topup/downtown_preta_hbk_s2_3.json.gz:33": {"M-path": 3, "M-prob": 22},
    "move:topup/downtown_preta_hbk_s2_3.json.gz:34": {"M-path": 5, "M-rubble": 26},   # T-234
    "move:topup/downtown_preta_hbk_s2_3.json.gz:37": {"M-path": 5, "M-rubble": 26},   # T-234
    "move:topup/downtown_preta_preta_s1_3.json.gz:25": {"M-path": 2, "M-rubble": 7},
    "move:topup/downtown_preta_preta_s1_3.json.gz:26": {"M-path": 3, "M-prob": 8},
    "move:topup/downtown_preta_preta_s1_3.json.gz:29": {"M-path": 7, "M-prob": 23},
    "move:topup/downtown_preta_preta_s1_3.json.gz:31": {"M-path": 10, "M-prob": 22},
    "move:topup/downtown_preta_preta_s1_3.json.gz:36": {"M-path": 4, "M-prob": 5},
    "move:topup/downtown_preta_preta_s1_3.json.gz:39": {"M-path": 6, "M-prob": 11, "M-variant": 1},
    "move:topup/downtown_treb_treb_s0_2.json.gz:28": {"M-prob": 18},
    "move:topup/downtown_treb_treb_s0_2.json.gz:30": {"M-prob": 28},
    "move:topup/downtown_treb_treb_s0_2.json.gz:31": {"M-prob": 36, "M-variant": 1},
    "move:topup/downtown_treb_treb_s0_2.json.gz:36": {"M-path": 7, "M-prob": 7},
    "move:topup/downtown_treb_treb_s0_2.json.gz:38": {"M-path": 8, "M-prob": 9},
    "move:topup/downtown_treb_treb_s1_3.json.gz:18": {"M-rubble": 3},
    "move:topup/downtown_treb_treb_s1_3.json.gz:19": {"M-path": 1, "M-prob": 45},
    "move:topup/downtown_treb_treb_s1_3.json.gz:21": {"M-path": 2, "M-rubble": 13},
    "move:topup/downtown_treb_treb_s1_3.json.gz:22": {"M-prob": 10},
    "move:topup/downtown_treb_treb_s1_3.json.gz:23": {"M-prob": 2},
    "move:topup/downtown_treb_treb_s1_3.json.gz:24": {"M-path": 8, "M-prob": 14},
    "move:topup/downtown_treb_treb_s1_7.json.gz:17": {"M-path": 3, "M-rubble": 1},
    "move:topup/downtown_treb_treb_s1_7.json.gz:18": {"M-path": 2, "M-prob": 6},
    "move:topup/downtown_treb_treb_s1_7.json.gz:19": {"M-path": 5, "M-prob": 8},
}
WITH_COUNTS = {"compared": 58, "variant-exact both ways": 48, "unit inside": 27,
               "unit inside, variant-exact": 27}
# The control: the same states on the board file (the comparator before
# T-016). Six units on rubble then read as inside a building.
WITHOUT = {"M-inside": 3290, "M-building": 565, "M-path": 245, "M-prob": 211, "M-variant": 208}
# test_probability_differences_are_rubble_rolls: shared variants (same path)
# whose success probability differs
PROB_DIFFS = 596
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

