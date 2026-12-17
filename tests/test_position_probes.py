"""The RL list against Java's on the JVM position probes, without a JVM (T-252).

``tests/data/position_probe_states.json.gz`` (``tools/validation/position_probe_states.py``;
megamek commit and date in its ``megamek`` / ``collected`` fields) holds Java's
legal-move list of every position probe of ``test_val_downtown.py`` /
``test_val_bf2.py`` / ``test_val_skid.py`` (a pristine unit on every hex, on a
building's roof there, facing 3) as distinct rows (hex, facing, MP, hexes moved,
jump, success probability). A change to the list that adds a Java-only end state
fails here before it reaches a JVM run (T-234's branch passed every no-JVM test
and failed the probes).

* City (Downtown), where the RL list is Java's step search (T-741): exact per
  probe, the same rows both ways.
* BattleForce 2 (the default search): no Java-only end state (hex, facing) on
  any probe, as the JVM tests check; the row-level residual of the default
  search (paths and variants among equal end states, sim-only end states:
  ``tests/test_java_corpus.py`` ``PINNED``, T-035 / T-054) is pinned as
  measured, so that any change to it shows.

The seeded error: ``movement._building_step_search`` off brings back the default
search from a street or roof start on Downtown, which the probes reject.
"""

from __future__ import annotations

import pytest

from megamek_gym.sim import movement
from megamek_gym.sim.movement import enumerate_moves
from tests.sim_validation.corpus import board_for
from tests.sim_validation.reconstruct import extract_unit_state, reconstruct_unit
from tools.validation.position_probe_states import FIXTURE, load, observation, variants

DATA = load(FIXTURE)

#: BattleForce 2, the default search's residual against Java's rows, measured
#: 2026-12-17: (probes that differ, Java-only rows, sim-only rows, sim-only
#: end states). No Java-only end state on any probe.
BF2_RESIDUAL = {
    "bf2_jenner": (103, 1231, 2672, 20),
    "bf2_locust": (80, 9, 1820, 911),
    "bf2_trebuchet": (76, 283, 509, 173),
}


def _lists(coll: dict):
    """Per probe: (probe (x, y, facing), Java's rows, the sim's rows)."""
    board = board_for(coll["board"])
    for row in coll["probes"]:
        obs = observation(coll, row)
        me = reconstruct_unit(extract_unit_state(obs, coll["rl_owner"]), coll["unit"])
        enemy = next((reconstruct_unit(u, coll["opponent"]) for u in obs["units"]
                      if u["owner"] != coll["rl_owner"] and u.get("crit_state") is not None),
                     None)
        yield (tuple(row["probe"]), {tuple(m) for m in row["moves"]},
               variants(enumerate_moves(me, board, enemy=enemy)))


def compare(coll: dict) -> dict:
    """``{probe: (Java-only rows, sim-only rows)}`` over the probes whose
    lists differ."""
    return {p: (java - sim, sim - java) for p, java, sim in _lists(coll) if java != sim}


@pytest.mark.parametrize("name", ["downtown_trebuchet", "downtown_jenner"])
def test_downtown_list_is_javas(name):
    coll = DATA["collections"][name]
    diff = compare(coll)
    first = sorted(diff.items())[:3]
    assert not diff, f"{len(diff)} of {len(coll['probes'])} probes differ: {first}"


@pytest.mark.parametrize("name", sorted(BF2_RESIDUAL))
def test_bf2_no_java_only_end_state(name):
    coll = DATA["collections"][name]
    java_only_ends = {}
    n_probes = n_java = n_sim = n_sim_ends = 0
    for probe, java, sim in _lists(coll):
        je, se = {r[:3] for r in java}, {r[:3] for r in sim}
        if je - se:
            java_only_ends[probe] = sorted(je - se)
        n_probes += java != sim
        n_java += len(java - sim)
        n_sim += len(sim - java)
        n_sim_ends += len(se - je)
    assert not java_only_ends, sorted(java_only_ends.items())[:3]
    assert (n_probes, n_java, n_sim, n_sim_ends) == BF2_RESIDUAL[name]


def test_provenance():
    assert DATA["megamek"] == "6463b6e96d" and DATA["collected"] == "2026-12-17"
    assert sorted(DATA["collections"]) == sorted(
        ["downtown_trebuchet", "downtown_jenner", *BF2_RESIDUAL])
    for coll in DATA["collections"].values():
        assert len(coll["probes"]) == 271


def test_the_default_search_from_a_street_or_roof_start_fails(monkeypatch):
    """Seeded error: the default search for street and roof starts on Downtown.
    Measured 2026-12-17: (probes that differ, Java-only rows, sim-only rows)."""
    monkeypatch.setattr(movement, "_building_step_search", False)
    got = {}
    for name in ("downtown_trebuchet", "downtown_jenner"):
        diff = compare(DATA["collections"][name])
        got[name] = (len(diff), sum(len(j) for j, _s in diff.values()),
                     sum(len(s) for _j, s in diff.values()))
    assert got == {"downtown_trebuchet": (134, 635, 721), "downtown_jenner": (172, 3431, 5644)}
