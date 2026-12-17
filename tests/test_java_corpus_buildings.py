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
the other 58, from played games (sets ``topup`` / ``skid``), were this file's
fixture until its re-collection on the merged Java (megamek ``6463b6e96d``,
T-208 P3: 42 states of 17,528 with building state): ``tests/data/java_corpus_building_states.json.gz``
(``java_corpus.py slice-buildings``: every move state of those sets whose
residual classes change when the comparator reads the record's building
state). Both comparisons are pinned: with it (the truth) and without it (the
control: what the board file alone gives).
"""
from __future__ import annotations

import re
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
            if not with_buildings:
                # the control: a cause checked on the board file (where Java
                # has rubble) is no cause (corpus.building_causes)
                k = k[:2] + (re.sub(r" \[[^\]]*\]$", "", k[2]),)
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
# rubble -- the same roll, and sim-only variants Java refuses as a building
# collapse (TODO.md T-234). M-building-rubble: sim-only variants through a hex
# that is rubble in Java, which Java's rubble roll takes under the fall
# tolerance (8 in topup/downtown_treb_treb_s0_0 obs 24, 1 in
# downtown_preta_preta_s1_1 obs 22; T-009). M-superset: 1, unverified.
WITH = {"M-prob": 409, "M-rubble": 265, "M-path": 64, "M-variant": 16, "M-building-rubble": 9,
        "M-superset": 1}
WITH_STATES = {
"move:topup/downtown_hbk_hbk_s0_3.json.gz:16": {"M-prob": 15},
    "move:topup/downtown_hbk_hbk_s0_3.json.gz:18": {"M-prob": 13},
    "move:topup/downtown_hbk_hbk_s0_3.json.gz:19": {"M-prob": 4},
    "move:topup/downtown_hbk_hbk_s0_3.json.gz:20": {"M-rubble": 1},
    "move:topup/downtown_hbk_hbk_s0_3.json.gz:25": {"M-path": 2, "M-rubble": 1},
    "move:topup/downtown_hbk_hbk_s0_3.json.gz:27": {"M-prob": 8},
    "move:topup/downtown_hbk_hbk_s0_3.json.gz:29": {"M-path": 3, "M-rubble": 1},
    "move:topup/downtown_hbk_hbk_s0_3.json.gz:30": {"M-path": 2, "M-rubble": 1},
    "move:topup/downtown_preta_hbk_s2_0.json.gz:12": {"M-rubble": 1},
    "move:topup/downtown_preta_hbk_s2_0.json.gz:6": {"M-path": 3, "M-rubble": 2},
    "move:topup/downtown_preta_hbk_s2_0.json.gz:8": {"M-prob": 1},
    "move:topup/downtown_preta_preta_s0_3.json.gz:21": {"M-path": 1, "M-prob": 34},
    "move:topup/downtown_preta_preta_s0_3.json.gz:23": {"M-prob": 42, "M-variant": 3},
    "move:topup/downtown_preta_preta_s0_3.json.gz:25": {"M-path": 1, "M-prob": 53},
    "move:topup/downtown_preta_preta_s0_3.json.gz:31": {"M-path": 8, "M-prob": 16},
    "move:topup/downtown_preta_preta_s0_3.json.gz:34": {"M-path": 10, "M-prob": 30},
    "move:topup/downtown_preta_preta_s0_3.json.gz:35": {"M-rubble": 82},
    "move:topup/downtown_preta_preta_s0_3.json.gz:36": {"M-variant": 1},
    "move:topup/downtown_preta_preta_s0_3.json.gz:37": {"M-path": 2, "M-rubble": 141},
    "move:topup/downtown_preta_preta_s0_3.json.gz:38": {"M-prob": 26},
    "move:topup/downtown_preta_preta_s1_1.json.gz:19": {"M-rubble": 4},
    "move:topup/downtown_preta_preta_s1_1.json.gz:21": {"M-path": 10, "M-prob": 41, "M-variant": 2},
    "move:topup/downtown_preta_preta_s1_1.json.gz:22": {"M-building-rubble": 1, "M-path": 1, "M-prob": 11},
    "move:topup/downtown_preta_preta_s1_1.json.gz:23": {"M-prob": 14},
    "move:topup/downtown_preta_preta_s1_4.json.gz:5": {"M-path": 5, "M-rubble": 1},
    "move:topup/downtown_treb_treb_s0_0.json.gz:24": {"M-building-rubble": 8, "M-path": 1, "M-prob": 10, "M-superset": 1, "M-variant": 6},
    "move:topup/downtown_treb_treb_s0_0.json.gz:25": {"M-prob": 51, "M-variant": 2},
    "move:topup/downtown_treb_treb_s0_2.json.gz:26": {"M-prob": 18},
    "move:topup/downtown_treb_treb_s0_2.json.gz:28": {"M-prob": 22, "M-variant": 2},
    "move:topup/downtown_treb_treb_s0_2.json.gz:29": {"M-path": 5, "M-rubble": 6},
    "move:topup/downtown_treb_treb_s0_2.json.gz:31": {"M-path": 5, "M-rubble": 14},
    "move:topup/downtown_treb_treb_s0_2.json.gz:34": {"M-path": 5, "M-rubble": 10},
}
WITH_COUNTS = {"compared": 42, "variant-exact both ways": 33, "unit inside": 7,
               "unit inside, variant-exact": 7}
# The control: the same states on the board file (the comparator before
# T-016): units on rubble then read as inside a building.
WITHOUT = {"M-inside": 2407, "M-building": 345, "M-path": 52, "M-prob": 42, "M-variant": 127,
           "M-superset": 1}
# test_probability_differences_are_rubble_rolls: shared variants (same path)
# whose success probability differs
PROB_DIFFS = 602
WITHOUT_COUNTS = {"compared": 42, "variant-exact both ways": 0, "unit inside": 22,
                  "unit inside, variant-exact": 0}


class TestBuildingState:
    def test_fixture(self):
        fx = _fixture()
        assert fx["meta"]["megamek"] == "6463b6e96d"
        assert fx["meta"]["sets"] == ["skid", "topup"]
        assert fx["meta"]["n"] == {"move states with building state": 17528, "kept": 42}
        assert len(fx["states"]) == 42 and all(st["bld"] for st in fx["states"])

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

