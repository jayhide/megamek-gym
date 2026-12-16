"""Princess with the TacOps sprinting option on, against Java's own records.

Fixtures (megamek branch ``rl-princess-sprint-dump``: ``main`` + the
``rl.debug.paths`` long-range dump of ``rl-mtc-dump``; no JVM here):

* ``tests/data/princess_sprint_states.json.gz`` — every real-Princess move
  decision of 192 games played with ``tacopsSprint`` on
  (``tools/validation/princess_path_states.py --tacops-sprint``), in cells:
  six mirrors x four boards x (RL unit parked | RL unit engaging, itself
  sprinting), a prone Princess unit on one leg (three units), a Locust
  without its laser closing on a parked RL unit, and her Hunchback / Locust /
  Jenner with a gyro hit (``crit_state_on_server``; Woodland and
  BattleForce 2: the running-with-damage roll of her runs and sprints);
* ``tests/data/princess_sprint_kicks.json.gz`` — Java's kick guesses
  (``rl.debug.physk``) on every sprint path of those games that ends next to
  a moved enemy.

What Java does with the option on (docs/experiments/2026-12-07-princess-sprint.md):
a step past run MP within sprint MP compiles as ``MOVE_SPRINT`` instead of
illegal (MoveStep.java:2165-2186), so her long-range list keeps its clipped
path and decorations up to sprint MP (Princess.java ``clipToPossible``,
PathDecorator.java:132-137), a prone unit's turns past run MP are sprints
among her unit paths, and her ranker scores a sprint path like any other
(BasicPathRanker.java:480-486: own damage as if she could fire) but for the
kick guesses (no own kick; the enemy's kick -1, FireControl.java:384-387).

Per cell every comparison of tests/test_princess_longrange.py with the
movement type added: search, list, decorations by type, behaviour and ranked
set, rank and expected damage bit for bit, her pick first. Exact on Woodland
and Desert Mountain 2 (named exceptions, each the same with the option's flag
off; two decisions rebuilt with her pilot awake, ``STALE_CREW``), counted by
status on BattleForce 2 and City (Downtown), whose unit-path gaps are known.
"""
from __future__ import annotations

import gzip
import json
import warnings
from collections import Counter
from functools import lru_cache
from pathlib import Path

import pytest

import tests.test_princess_longrange as T
import tests.test_princess_physical as TP
from megamek_gym.sim.princess_physical import princess_view
from megamek_gym.sim import princess
from megamek_gym.sim import princess_longrange as lr
from megamek_gym.sim import princess_paths as pp
from megamek_gym.sim import princess_physical as ph
from tools.validation import princess_path_states as ps

FIXTURE = Path(__file__).parent / "data" / "princess_sprint_states.json.gz"
KICKS = Path(__file__).parent / "data" / "princess_sprint_kicks.json.gz"

EXACT_CELLS = ["c1_wood_park", "c1_wood_eng", "c1_des_park", "c1_des_eng", "gyro_wood",
               "prone_hb", "prone_jn", "prone_tb",
               "kick_w14", "kick_w15", "kick_d14", "kick_d15"]
COUNTED_CELLS = ["c1_bf_park", "c1_bf_eng", "c1_dt_park", "c1_dt_eng", "gyro_bf"]
CELLS = EXACT_CELLS + COUNTED_CELLS

# Decisions of the exact cells that are not reproduced, by cause. Each is the
# same with the option's flag off in the sim
# (``TestControls.test_exceptions_are_not_sprint_behaviour``).
EXCEPTIONS = {
    # her unit paths are neither the list found around the RL unit's old hex
    # nor one found around its new hex (the RL unit had just sprinted two
    # hexes past her); cause open, docs/TODO.md T-064; former backlog row
    ("c1_wood_eng", "Locust", 10, 6): "unit paths",
    # her Jenner (both legs, left arm lost, standing at (5, 6) facing 4; the
    # RL Jenner next to her is the one on one leg, prone): the sim's list
    # holds 12 jump paths Java's does not, onto (3, 9) and (3, 10) (level 5,
    # every facing); nothing else differs. Cause open, docs/TODO.md T-065; former backlog row
    ("c1_des_eng", "Jenner", 11, 6): "unit paths",
    ("c1_des_eng", "Jenner", 11, 7): "unit paths",
    # her unit prone with a destroyed gyro (2 hits) on a destination hex of
    # the long-range search: Java's ground long-range path is the get-up step
    # alone (``<CLIMB_MODE_ON>U``, MOVE_WALK), the sim finds none (a unit that
    # cannot stand has no path, princess_longrange._Search.start); cause
    # open, docs/TODO.md T-067; former backlog row
    ("gyro_wood", "Jenner", 41, 3): "search",
    ("gyro_wood", "Locust", 42, 6): "search",
    # her unit with one gyro hit: the sim ranks paths to end states Java
    # drops whole -- at each, Java's long-range list holds a walk path and a
    # run / sprint path (the running-with-damage roll: 0.42 / 0.17, under her
    # fall tolerance 0.75). The success probability is cached by end state
    # (princess_paths.validate_paths): which path's value enters first
    # decides them, and the order of Java's decorations (a HashSet) is not
    # reproduced. Not sprint-specific (a run path does it too); docs/TODO.md T-068; former backlog row
    ("gyro_wood", "Jenner", 42, 3): "set: long-range list",
    ("gyro_wood", "Locust", 40, 2): "set: long-range list",
    ("gyro_wood", "Locust", 41, 2): "set: long-range list",
    ("gyro_wood", "Locust", 42, 2): "set: long-range list",
}

# Decisions of the exact cells whose ranks are never compared: one of Java's
# top-ranked paths ends on the hex the RL unit has just moved onto (Java
# ranks it and drops it later; the sim's list holds no path onto an occupied
# hex) -- the known "path onto the RL unit's hex" class of
# tests/test_princess_candidates.py. Their decision (ranked set, behaviour)
# is compared and exact.
RANK_NOT_COMPARED = {
    ("c1_wood_eng", "Hunchback", 11, 3): "rank: path missing",
    ("c1_wood_eng", "Locust", 12, 1): "rank: path missing",
    ("c1_des_eng", "Preta", 12, 4): "rank: path missing",
}

# Decisions whose stored observation postdates her decision in her pilot's
# state: she moved before the RL unit's observation of the round (a failed
# get-up, a fall, a pilot hit, the pilot knocked out), so the observation has
# ``crew_unconscious`` true. Java's list proves she was awake when she
# decided: an immobile unit has no legal step (MoveStep.java:3146), and her
# list holds legal paths that spend MP. ``_recs`` rebuilds her as awake.
# The compared ones (``_recs`` rebuilds every such decision; the others are
# skipped as partial):
STALE_CREW = {("prone_hb", "Hunchback", 24, 4), ("prone_jn", "Jenner", 24, 2),
              ("gyro_wood", "Hunchback", 42, 2), ("gyro_wood", "Jenner", 41, 3),
              ("gyro_wood", "Locust", 40, 3), ("gyro_wood", "Locust", 41, 4),
              ("gyro_wood", "Locust", 42, 3),
              ("gyro_bf", "Hunchback", 41, 4), ("gyro_bf", "Hunchback", 42, 3),
              ("gyro_bf", "Jenner", 40, 3), ("gyro_bf", "Locust", 42, 5)}


def _awake_at_decision(d: dict) -> bool:
    """Java's list for the decision holds a legal path that spends MP (an
    immobile unit -- shut down, or an unconscious pilot -- has none,
    MoveStep.java:3146)."""
    return any(v >> 28 & 1 and ps.unpack_path(v)["mp"] > 0 for v in d["paths"])


@lru_cache(maxsize=1)
def _fixture():
    return ps.load_fixture(FIXTURE)


def _recs(cell: str, sprint: bool | None = None, rebuild_crew: bool = True) -> list[dict]:
    """The cell's decisions as tests/test_princess_longrange.py's records;
    *sprint*: the option's flag the sim is run with (default: the game's);
    *rebuild_crew*: her pilot awake where the observation's flag postdates
    her decision (``STALE_CREW``; False: the observation as stored, a
    control)."""
    out = []
    for d in _fixture()[1]:
        if d["cell"] != cell:
            continue
        if sprint is not None:
            d = dict(d, sprint=sprint)
        stale_crew = (rebuild_crew and bool(d["opp"].get("crew_unconscious"))
                      and _awake_at_decision(d))
        if stale_crew:
            # the observation's pilot state is after her move (STALE_CREW)
            d = dict(d, opp=dict(d["opp"], crew_unconscious=False))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            b = T._board_for(d)
            opp, rl = T._units(d)
        rec = {"d": d, "id": (cell, d["unit"].split()[0], d["seed"], d["round"]),
               "b": b, "opp": opp, "rl": rl, "stale_crew": stale_crew}
        if d["round"] == 1 and not cell.startswith("c1_"):
            # the injected state reaches her unit after her first search
            rec["skip"] = "state injected after her search"
        else:
            rec["skip"] = T._skip(d, b, opp, rl)
        rec["note"] = None if rec["skip"] else T._note(d, b, opp, rl)
        out.append(rec)
    return out


def _is_sprint(v: int) -> bool:
    return ps.unpack_path(v)["type"] == "MOVE_SPRINT"


def _typed_lists(rec: dict) -> tuple[bool, int]:
    """(her clipped paths and decorations equal Java's with the movement
    type, Java's sprint decorations) of a decision with a long-range list."""
    d, b, opp, rl = rec["d"], rec["b"], rec["opp"], rec["rl"]
    li = d["lr"]["list"]
    _c, _dests, enemy, _dmg = T._search_inputs(rec)
    res = lr.long_range_list(opp, b, T._long_paths(rec), [], (rl.x, rl.y), None, enemy,
                             sprint=T._sprint(rec))
    obs = princess_view(opp)
    same = len(res.groups) == len(li["groups"])
    n = 0
    for (_lp, pruned, deco, _sim), jg in zip(res.groups, li["groups"]):
        java = Counter(T._unpacked_typed(v) for v in jg["deco"])
        n += sum(c for k, c in java.items() if k[-1] == "MOVE_SPRINT")
        jp = jg["pruned"]
        same = (same and java == Counter(T._skey_typed(m, opp, obs) for m in deco)
                and ("OTHER" if not jp[8] else jp[5]) == T._skey_typed(pruned, opp, obs)[-1])
    return same, n


def analyse(recs: list[dict]) -> tuple[Counter, dict, dict]:
    """Counts of every comparison over the records, the decisions that
    differ (id -> what) and the decisions whose ranks are not compared
    (id -> why)."""
    n, bad, unranked = Counter(), {}, {}
    for rec in recs:
        d, b, opp, rl = rec["d"], rec["b"], rec["opp"], rec["rl"]
        if rec["skip"]:
            n["skip: " + rec["skip"]] += 1
            continue
        if rec["note"] == "no walk MP":
            n["no walk MP"] += 1
            continue
        n["compared"] += 1
        n["stale crew rebuilt"] += rec["stale_crew"]
        got = T._compare_search(rec)
        if got.pop("empty"):
            n["no destination"] += 1
        elif not all(got.values()):
            n["search differs"] += 1
            bad.setdefault(rec["id"], "search")
        li = d["lr"]["list"]
        if li is not None and li["result"] == "long":
            n["long lists"] += 1
            typed, sprints = _typed_lists(rec)
            n["java sprint decorations"] += sprints
            if not (all(T._compare_list(rec).values()) and typed):
                n["list differs"] += 1
                bad.setdefault(rec["id"], "list")
        res = T._compare_decision(rec)
        n["decision " + res] += 1
        if res != "ok":
            bad.setdefault(rec["id"], res)
        n["java picks a sprint"] += _is_sprint(d["java"]["best"])
        choice, same, obs = T._decide(rec, anchor=True)
        if not (same and choice.behavior == d["java"]["behavior"]):
            continue
        sim: dict[int, set] = {}
        for m, k in zip(choice.paths, choice.keys):
            sim.setdefault(ps.sim_path_key(m, opp, obs), set()).add((k[0], k[2]))
        java: dict[int, set] = {}
        for v, rank, dmg in d["top"]:
            java.setdefault(v, set()).add((rank, dmg))
        if not all(v in sim for v in java):
            n["rank: path missing"] += 1
            unranked[rec["id"]] = "rank: path missing"
        elif d.get("armor_logged") is not None and d["armor_logged"] != sum(
                max(0, a["armor"]) + max(0, a.get("rear_armor", 0)) for a in d["opp"]["armor"]):
            n["rank: stale units"] += 1
            unranked[rec["id"]] = "rank: stale units"
        elif any(java[v] - sim[v] for v in java):
            n["rank differs"] += 1
            bad.setdefault(rec["id"], "rank")
        else:
            n["rank exact"] += 1
            stored = [(v, dm) for v, _r, dm in d["top"] if _is_sprint(v)]
            n["sprint paths ranked exact"] += len(stored)
            n["sprint paths ranked exact, own damage"] += sum(1 for _v, dm in stored if dm > 0)
            n["sprint paths ranked exact, next to a moved enemy"] += sum(
                1 for v, _dm in stored if d["rl_moved"]
                and b.hex_distance(v & 31, v >> 5 & 31, rl.x, rl.y) <= 1)
            best = max(choice.keys)
            first = {ps.sim_path_key(m, opp, obs)
                     for m, k in zip(choice.paths, choice.keys) if k == best}
            if d["java"]["best"] in first:
                n["her pick first"] += 1
            else:
                n["her pick not first"] += 1
                bad.setdefault(rec["id"], "pick")
    return n, bad, unranked


@lru_cache(maxsize=None)
def _cell(cell: str) -> tuple[Counter, dict, dict]:
    return analyse(_recs(cell))


# Per cell, every count of ``analyse`` (zero counts left out).
# c1_dt_park / c1_dt_eng since her search takes Java's building steps (T-454):
# park ok 37 -> 62, ranked-set differs 10 -> 0, rank exact 41 -> 59, rank
# differs 2 -> 0; eng ok 20 -> 29, ranked-set differs 5 -> 1, rank exact
# 18 -> 26, rank differs 5 -> 4, but 'decision set: long-range list' 0 -> 1
# (Preta seed 11 round 3, newly compared: TODO.md T-572)
EXPECTED: dict[str, dict] = {'c1_wood_park': {'compared': 103,
                  'decision ok': 103,
                  'her pick first': 103,
                  'java picks a sprint': 17,
                  'java sprint decorations': 6388,
                  'long lists': 19,
                  'no destination': 7,
                  'no walk MP': 1,
                  'rank exact': 103,
                  'skip: partial': 4,
                  'sprint paths ranked exact': 173,
                  'sprint paths ranked exact, next to a moved enemy': 2,
                  'sprint paths ranked exact, own damage': 9},
 'c1_wood_eng': {'compared': 116,
                 'decision ok': 115,
                 'decision unit paths': 1,
                 'her pick first': 113,
                 'java picks a sprint': 16,
                 'java sprint decorations': 6462,
                 'long lists': 22,
                 'no destination': 5,
                 'rank exact': 113,
                 'rank: path missing': 2,
                 'skip: partial': 2,
                 'sprint paths ranked exact': 145,
                 'sprint paths ranked exact, own damage': 2},
 'c1_des_park': {'compared': 123,
                 'decision ok': 123,
                 'her pick first': 123,
                 'java picks a sprint': 2,
                 'java sprint decorations': 20,
                 'long lists': 17,
                 'no destination': 9,
                 'rank exact': 123,
                 'sprint paths ranked exact': 22},
 'c1_des_eng': {'compared': 117,
                'decision ok': 115,
                'decision unit paths': 2,
                'her pick first': 114,
                'java picks a sprint': 14,
                'java sprint decorations': 3528,
                'long lists': 26,
                'no destination': 5,
                'no walk MP': 1,
                'rank exact': 114,
                'rank: path missing': 1,
                'sprint paths ranked exact': 117,
                'sprint paths ranked exact, own damage': 2},
 'prone_hb': {'compared': 15,
              'decision ok': 15,
              'her pick first': 10,
              'java picks a sprint': 1,
              'java sprint decorations': 6,
              'long lists': 6,
              'no walk MP': 1,
              'rank exact': 10,
              'rank: stale units': 5,
              'skip: state injected after her search': 6,
              'sprint paths ranked exact': 22,
              'sprint paths ranked exact, own damage': 18,
              'stale crew rebuilt': 1},
 'prone_jn': {'compared': 14,
              'decision ok': 14,
              'her pick first': 7,
              'java picks a sprint': 6,
              'java sprint decorations': 19,
              'long lists': 8,
              'no walk MP': 1,
              'rank exact': 7,
              'rank: stale units': 7,
              'skip: state injected after her search': 6,
              'sprint paths ranked exact': 14,
              'sprint paths ranked exact, next to a moved enemy': 2,
              'sprint paths ranked exact, own damage': 12,
              'stale crew rebuilt': 1},
 'prone_tb': {'compared': 13,
              'decision ok': 13,
              'her pick first': 11,
              'java picks a sprint': 1,
              'java sprint decorations': 1,
              'long lists': 1,
              'no walk MP': 1,
              'rank exact': 11,
              'rank: stale units': 2,
              'skip: state injected after her search': 6,
              'sprint paths ranked exact': 20,
              'sprint paths ranked exact, own damage': 14},
 'kick_w14': {'compared': 23,
              'decision ok': 23,
              'her pick first': 23,
              'rank exact': 23,
              'skip: state injected after her search': 6},
 'kick_w15': {'compared': 24,
              'decision ok': 24,
              'her pick first': 24,
              'java picks a sprint': 13,
              'java sprint decorations': 7102,
              'long lists': 13,
              'rank exact': 24,
              'skip: state injected after her search': 6,
              'sprint paths ranked exact': 117},
 'kick_d14': {'compared': 24,
              'decision ok': 24,
              'her pick first': 24,
              'no destination': 1,
              'rank exact': 24,
              'skip: state injected after her search': 6},
 'kick_d15': {'compared': 24,
              'decision ok': 24,
              'her pick first': 24,
              'java picks a sprint': 11,
              'java sprint decorations': 4740,
              'long lists': 11,
              'rank exact': 24,
              'skip: state injected after her search': 6,
              'sprint paths ranked exact': 99},
 'gyro_wood': {'compared': 27,
               'decision ok': 21,
               'decision set: long-range list': 4,
               'decision unit paths': 2,
               'her pick first': 16,
               'java picks a sprint': 10,
               'java sprint decorations': 5019,
               'list differs': 2,
               'long lists': 11,
               'rank exact': 16,
               'rank: stale units': 9,
               'search differs': 2,
               'skip: partial': 14,
               'skip: state injected after her search': 9,
               'stale crew rebuilt': 5},
 'gyro_bf': {'compared': 40,
             'decision ok': 38,
             'decision set: long-range list': 1,
             'decision unit paths': 1,
             'her pick first': 29,
             'her pick not first': 1,
             'java picks a sprint': 4,
             'java sprint decorations': 1214,
             'long lists': 5,
             'no destination': 6,
             'rank exact': 30,
             'rank: stale units': 9,
             'skip: partial': 7,
             'skip: state injected after her search': 9,
             'sprint paths ranked exact': 20,
             'stale crew rebuilt': 4},
 'c1_bf_park': {'compared': 107,
                'decision ok': 102,
                'decision set: long-range list': 3,
                'decision unit paths': 2,
                'her pick first': 105,
                'java picks a sprint': 17,
                'java sprint decorations': 6767,
                'long lists': 17,
                'no destination': 5,
                'rank exact': 105,
                # 'search differs': 1 before the leg-breach water rule (2026-12-16)
                'skip: enumerator thread': 2,
                'skip: partial': 1,
                'sprint paths ranked exact': 106,
                'sprint paths ranked exact, own damage': 8},
 'c1_bf_eng': {'compared': 108,
               'decision ok': 84,   # 83 before the probability cache of validatePaths (2026-12-15)
               'decision set: long-range list': 1,
               'decision unit paths': 23,
               'her pick first': 83,
               'java picks a sprint': 7,
               'java sprint decorations': 644,
               'long lists': 12,
               'no destination': 7,
               'rank exact': 83,
               'rank: path missing': 1,
               'rank: stale units': 1,
               'skip: enumerator thread': 1,
               'skip: partial': 1,
               'sprint paths ranked exact': 14},
 'c1_dt_park': {'compared': 111,
                'decision ok': 62,
                'decision unit paths': 49,
                'her pick first': 59,
                'java picks a sprint': 1,
                'java sprint decorations': 43,
                'list differs': 1,
                'long lists': 4,
                'no destination': 4,
                'no walk MP': 1,
                'rank exact': 59,
                'rank: stale units': 3,
                'skip: enumerator thread': 1,
                'skip: partial': 6,
                'sprint paths ranked exact': 2,
                'sprint paths ranked exact, own damage': 2},
 'c1_dt_eng': {'compared': 92,
               'decision behavior': 3,
               'decision ok': 29,
               'decision set: long-range list': 1,
               'decision set: unit paths ranked': 1,
               'decision unit paths': 58,
               'her pick first': 26,
               'java picks a sprint': 1,
               'java sprint decorations': 300,
               'list differs': 1,
               'long lists': 21,
               'no destination': 2,
               'rank differs': 4,
               'rank exact': 26,
               'rank: stale units': 1,
               'sprint paths ranked exact': 2}}


def _rank_differs() -> dict:
    """Per exact cell, the decisions whose rank differs from Java's (none
    under the pre-merge rules: ``EXPECTED``)."""
    out = {}
    for c in EXACT_CELLS:
        k = analyse(_recs(c))[0].get("rank differs", 0)
        if k:
            out[c] = k
    return out


# Under each merged rule alone (the old-record controls): the exact cells'
# decisions whose rank differs (the rank term the switch owns)
RANK_DIFFERS_MERGED = {
    "closing": {"c1_wood_park": 92, "c1_wood_eng": 97, "c1_des_park": 112, "c1_des_eng": 99,
                "gyro_wood": 12, "prone_hb": 10, "prone_tb": 1, "kick_w14": 20, "kick_w15": 24,
                "kick_d14": 24, "kick_d15": 24},
    "unmoved": {"c1_wood_park": 36, "c1_wood_eng": 49, "c1_des_park": 60, "c1_des_eng": 29,
                "gyro_wood": 2, "prone_tb": 2, "kick_w14": 5, "kick_d14": 8},
    "physical": {"c1_wood_park": 34, "c1_wood_eng": 26, "c1_des_park": 11, "c1_des_eng": 19,
                 "gyro_wood": 4, "prone_jn": 1, "kick_w14": 11, "kick_w15": 11, "kick_d14": 10,
                 "kick_d15": 10},
    "hold": {"c1_wood_park": 8, "c1_wood_eng": 10, "c1_des_park": 2, "c1_des_eng": 9, "prone_jn": 2},
}


@pytest.fixture
def _pre_merge_java_TestAgainstJava(monkeypatch):
    """Pre-merge Java records (T-208): replayed under that Java's jump-into-water rule
    (T-211; ``tests/sim_validation/pre_merge.py``, T-350) until re-collected."""
    from tests.sim_validation.pre_merge import pre_merge_rules
    pre_merge_rules(monkeypatch, cover=False, unmoved=True)
    from tests.sim_validation.pre_merge import pre_merge_longrange
    pre_merge_longrange(monkeypatch)  # the pre-merge long-range search (2026-12-16-port-longrange-destinations)
    from tests.sim_validation.pre_merge import pre_merge_sprint_penalty
    pre_merge_sprint_penalty(monkeypatch)  # own damage, no exposure penalty (2026-12-16-port-small-terrain-terms)


@pytest.mark.usefixtures("_pre_merge_java_TestAgainstJava")
class TestAgainstJava:
    def test_fixture(self):
        meta, decs = _fixture()
        assert meta["megamek_git"] == "bc731f3993" and len(decs) == 1186
        assert all(d["sprint"] for d in decs)
        assert sorted({d["cell"] for d in decs}) == sorted(CELLS)

    @pytest.mark.parametrize("cell", CELLS)
    def test_cell(self, cell):
        """Every count of the cell; on the exact cells no decision differs
        but the named exceptions."""
        n, bad, unranked = _cell(cell)
        assert {k: v for k, v in n.items() if v} == EXPECTED[cell]
        if cell in EXACT_CELLS:
            assert bad == {k: v for k, v in EXCEPTIONS.items() if k[0] == cell}
            # the only decisions whose ranks are not compared for another
            # reason than a stale unit state
            assert {k: v for k, v in unranked.items() if v == "rank: path missing"} == {
                k: v for k, v in RANK_NOT_COMPARED.items() if k[0] == cell}

    def test_the_merged_closing_rule_differs(self, monkeypatch):
        """Under the merged Java's closing incentive and square-up (T-214)
        the pre-merge records no longer replay as pinned: the ``closing``
        switch is load-bearing."""
        from tests.sim_validation.pre_merge import merged_closing
        merged_closing(monkeypatch)
        assert _rank_differs() == RANK_DIFFERS_MERGED["closing"]

    def test_the_merged_unmoved_rule_differs(self, monkeypatch):
        """Under the merged Java's unmoved-enemy discounts (T-332)
        the pre-merge records no longer replay as pinned: the ``unmoved``
        switch is load-bearing."""
        from tests.sim_validation.pre_merge import merged_unmoved
        merged_unmoved(monkeypatch)
        assert _rank_differs() == RANK_DIFFERS_MERGED["unmoved"]

    def test_the_merged_physical_rule_differs(self, monkeypatch):
        """Under the merged Java's physical path terms (T-213: best of kick /
        punches / club, the priced threat, no gate) the pre-merge records no
        longer replay as pinned: the ``physical`` switch is load-bearing."""
        from tests.sim_validation.pre_merge import merged_physical
        merged_physical(monkeypatch)
        assert _rank_differs() == RANK_DIFFERS_MERGED["physical"]

    def test_the_merged_hold_rule_differs(self, monkeypatch):
        """Under the merged Java's position-hold credit (T-331: a zero-hex
        path in contact earns its exchange) the pre-merge records no longer
        replay as pinned: the ``hold`` switch is load-bearing."""
        from tests.sim_validation.pre_merge import merged_hold
        merged_hold(monkeypatch)
        assert _rank_differs() == RANK_DIFFERS_MERGED["hold"]

    def test_the_merged_sprint_rule_differs(self, monkeypatch):
        """Under the merged Java's sprint scoring (no own damage, the -250
        exposure penalty) the pre-merge records no longer replay as pinned:
        the ``sprint_penalty`` switch is load-bearing."""
        from tests.sim_validation.pre_merge import merged_sprint_penalty
        merged_sprint_penalty(monkeypatch)
        changed = [c for c in EXACT_CELLS
                   if {k: v for k, v in analyse(_recs(c))[0].items() if v} != EXPECTED[c]]
        assert changed

    def test_the_merged_water_rule_differs(self, monkeypatch):
        """Under the merged Java's water estimates (T-334 / T-351: the
        water-entry forgiveness, upstream's water hazard) the pre-merge
        records no longer replay as pinned: the ``water`` switch is
        load-bearing."""
        from tests.sim_validation.pre_merge import merged_water
        merged_water(monkeypatch)
        # the water boards' cells (the exact cells are Woodland's)
        changed = [c for c in CELLS
                   if {k: v for k, v in analyse(_recs(c))[0].items() if v} != EXPECTED[c]]
        assert changed

    def test_she_sprints(self):
        """What the exact cells pin, in total: sprint decorations, sprint
        paths ranked bit for bit (with own damage: scored as if she could
        fire), decisions in which Java's pick is a sprint."""
        tot = Counter()
        for cell in EXACT_CELLS:
            tot.update(_cell(cell)[0])
        assert tot["java sprint decorations"] == TOTALS["java sprint decorations"]
        assert tot["sprint paths ranked exact"] == TOTALS["sprint paths ranked exact"]
        assert (tot["sprint paths ranked exact, own damage"]
                == TOTALS["sprint paths ranked exact, own damage"])
        assert tot["java picks a sprint"] == TOTALS["java picks a sprint"]
        assert tot["her pick not first"] == 0 and tot["rank differs"] == 0
        # searches and lists differ only on the two destroyed-gyro decisions
        # of EXCEPTIONS ("search")
        searched = sorted(k for k, v in EXCEPTIONS.items() if v == "search")
        assert tot["search differs"] == tot["list differs"] == len(searched) == 2


TOTALS: dict[str, int] = {'java sprint decorations': 33285,
 'sprint paths ranked exact': 729,
 'sprint paths ranked exact, own damage': 57,
 'java picks a sprint': 91}


class TestControls:
    """Seeded errors: each comparison notices the rule it pins."""

    def test_without_the_option_the_lists_differ(self):
        """The sim run with the option off on Java's games with it on: every
        long-range list with a sprint decoration differs, and so do the
        decisions she ranks them in."""
        on = _cell("c1_wood_park")[0]
        off, bad, _u = analyse(_recs("c1_wood_park", sprint=False))
        assert on["list differs"] == 0 and off["list differs"] == CONTROL["lists"]
        assert off["decision ok"] < on["decision ok"]
        assert Counter(bad.values())["list"] == CONTROL["lists"]

    def test_without_the_option_a_prone_unit_has_no_sprint_turn(self):
        on = _cell("prone_tb")[0]
        off = analyse(_recs("prone_tb", sprint=False))[0]
        assert off["decision unit paths"] > on.get("decision unit paths", 0)

    @pytest.mark.usefixtures("_pre_merge_java_TestAgainstJava")
    def test_the_old_zero_rule_changes_her_ranks(self, monkeypatch):
        """Until 2026-12-07 the sim scored a sprint path's own damage as 0.
        With that rule back, the ranks of her sprint paths with own damage
        are not Java's. Under the old Java's rules, as ``TestAgainstJava``:
        the merged rule (T-333) scores no own damage on a sprint itself, so
        the control has nothing to change there."""
        real = princess.score_move_parts

        def zeroed(move, *a, **kw):
            rank, dmg = real(move, *a, **kw)[:2]
            if move.get("is_sprint") and dmg > 0:
                return (rank - 1.0, 0.0) + tuple(real(move, *a, **kw)[2:])
            return real(move, *a, **kw)

        # not ``_cell``: its cache may hold the cell under the merged rules
        # (another control computed it first), where a sprint has no own damage
        n = analyse(_recs("prone_tb"))[0]
        assert n["sprint paths ranked exact, own damage"] > 0
        monkeypatch.setattr(princess, "score_move_parts", zeroed)
        off, bad, _u = analyse(_recs("prone_tb"))
        assert off["rank differs"] > 0 and "rank" in bad.values()


    def test_exceptions_are_not_sprint_behaviour(self):
        """Every named exception (``EXCEPTIONS``) and every decision whose
        ranks are not compared (``RANK_NOT_COMPARED``) is the same with the
        option's flag off in the sim: not sprint behaviour. A decision of
        the probability-cache class ("set: long-range list") holds sprint
        decorations in Java's list, so with the flag off its list differs
        too; there every path the sim ranks and Java does not (sprints left
        out) is one with the flag off as well."""
        named = {**EXCEPTIONS, **RANK_NOT_COMPARED}
        for cell in sorted({k[0] for k in named}):
            ids = {k for k in named if k[0] == cell}
            # the compared decisions (an id also names the partial ones after it)
            on_recs = [r for r in _recs(cell) if r["id"] in ids and not r["skip"]]
            off_recs = [r for r in _recs(cell, sprint=False) if r["id"] in ids and not r["skip"]]
            assert [r["id"] for r in on_recs] == [r["id"] for r in off_recs]
            assert sorted(r["id"] for r in on_recs) == sorted(ids)
            on = analyse(on_recs)
            got = {**on[1], **{k: v for k, v in on[2].items() if v == "rank: path missing"}}
            assert got == {k: named[k] for k in ids}, cell
            for rec, off_rec in zip(on_recs, off_recs):
                if named[rec["id"]] == "set: long-range list":
                    extra_on, extra_off = _sim_only(rec), _sim_only(off_rec)
                    assert extra_on and extra_on <= extra_off, rec["id"]
                else:
                    off = analyse([off_rec])
                    assert off[1] == {k: v for k, v in on[1].items() if k == rec["id"]}
                    assert off[2] == {k: v for k, v in on[2].items() if k == rec["id"]}

    def test_stale_crew(self):
        """The decisions rebuilt with her pilot awake are exactly
        ``STALE_CREW``; each holds sprint turns lying down in Java's list and
        is reproduced; with the observation's flag as stored (the control)
        her unit paths are not Java's."""
        rebuilt = {r["id"] for cell in CELLS for r in _recs(cell)
                   if r["stale_crew"] and not r["skip"]}
        assert rebuilt == STALE_CREW
        for cell, unit, seed, rnd in sorted(STALE_CREW):
            rid = (cell, unit, seed, rnd)
            rec = next(r for r in _recs(cell) if r["id"] == rid)
            if cell.startswith("prone_"):
                # Java's list holds sprint turns lying down
                assert any(v >> 28 & 1 and _is_sprint(v) and ps.unpack_path(v)["prone"]
                           for v in rec["d"]["paths"])
            assert T._compare_decision(rec) == ("unit paths" if rid in EXCEPTIONS else "ok")
            stored = next(r for r in _recs(cell, rebuild_crew=False) if r["id"] == rid)
            assert not stored["stale_crew"] and T._compare_decision(stored) == "unit paths"


def _sim_only(rec: dict) -> set[tuple]:
    """(end state, MP, hexes, movement type) of the paths the sim ranks and
    Java does not, sprints left out."""
    d, opp, rl = rec["d"], rec["opp"], rec["rl"]
    choice, _same, obs = T._decide(rec)
    java = T._java_ranked(d, rl)
    out = set()
    for m in choice.paths:
        k = ps.sim_path_key(m, opp, obs)
        u = ps.unpack_path(k)
        if k not in java and u["type"] != "MOVE_SPRINT":
            out.add((u["x"], u["y"], u["facing"], u["mp"], u["hexes"], u["type"]))
    return out


CONTROL: dict[str, int] = {"lists": 19}


# ---------------------------------------------------------------------------
# Kick guesses on sprint paths
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def _kicks():
    """The stored sprint paths next to the enemy, from the pre-merge Java:
    its kick-only terms (``pre_merge``'s ``physical`` rule, T-213, T-350;
    the set is re-collected with the sprint set, T-208), so the
    context is that rule's (``old_physical_context``)."""
    from tests.sim_validation import pre_merge as pm
    data = json.loads(gzip.decompress(KICKS.read_bytes()))
    fields = data["meta"]["path_fields"]
    out = []
    for d in data["decisions"]:
        st = d["state"]
        board = TP._board(d["board"])
        me, en = TP.obs_pair(st)
        ctx = pm.old_physical_context(me, en, board, True)
        for p in d["paths"]:
            r = dict(zip(fields, p))
            m = dict(TP._move(r), is_sprint=True)
            if r["prone"]:
                m["prone"] = True
            out.append((d, r, m, me, ctx, board))
    return out


class TestSprintKicks:
    def test_coverage(self):
        rows = _kicks()
        assert len(rows) == 13
        standing = [r for _d, r, *_ in rows if not r["prone"]]
        # standing sprint paths the enemy could kick: -1, "target sprinted"
        assert sum(1 for r in standing if TP._tn(r["their_tn"]) is not None) == 8
        # sprint turns of a prone unit next to the enemy
        assert len(rows) - len(standing) == 4

    def test_own_kick_impossible_after_a_sprint(self):
        from tests.sim_validation import pre_merge as pm
        for d, r, m, me, ctx, board in _kicks():
            assert TP._tn(r["my_tn"]) is None and r["my"] == 0.0
            assert pm.old_my_kick_tn(m, me, ctx, board) is None
            assert pm.old_my_kick_damage(m, me, ctx, board) == 0.0
            # the merged rule: every attack automatic failure after a sprint
            assert ph.my_kick_tn(m, me, ctx._ctx, board) is None
            assert ph.my_physical_damage(m, me, ctx._ctx, board) == 0.0

    def test_enemy_kick_at_a_sprint_path(self):
        """Java's to-hit number and value of the enemy's kick, exact
        (``TH_TAR_SPRINT``, FireControl.java:433-436), under the pre-merge
        Java's kick-only rule."""
        from tests.sim_validation import pre_merge as pm
        for d, r, m, me, ctx, board in _kicks():
            assert pm.old_their_kick_tn(m, me, ctx, board) == TP._tn(r["their_tn"]), (d["cell"], r)
            assert pm.old_their_kick_damage(m, me, ctx, board) == r["their"], (d["cell"], r)

    def test_the_merged_physical_rule_differs(self):
        """The merged Java's threat (T-213) is not the stored kick value on
        these paths: the ``physical`` rule is load-bearing."""
        # 12 of the 13 stored kick paths
        assert sum(ph.their_physical_threat(m, me, ctx._ctx, board) != r["their"]
                   for d, r, m, me, ctx, board in _kicks()) == 12

    def test_control_the_same_path_as_a_run_is_one_harder(self):
        n = 0
        for d, r, m, me, ctx, board in _kicks():
            if r["prone"] or TP._tn(r["their_tn"]) is None:
                continue
            run = dict(m, is_sprint=False)
            assert ph.their_kick_tn(run, me, ctx._ctx, board) == r["their_tn"] + 1
            n += 1
        assert n == 8


# ---------------------------------------------------------------------------
# Rules without the fixture
# ---------------------------------------------------------------------------

def _game(allow_sprint: bool, unit="Hunchback HBK-4G", board="Map Set 6/16x17 Woodland"):
    from megamek_gym.config import MegaMekConfig
    from megamek_gym.sim.env import MegaMekSimEnv
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        env = MegaMekSimEnv(MegaMekConfig(backend="sim", rl_unit=unit, opponent_unit=unit,
                                          board=board, allow_sprint=allow_sprint,
                                          max_game_rounds=12))
    return env


class TestRules:
    def test_legal_mp(self):
        env = _game(False)
        env.reset(seed=1)
        u = env._game.opp_units[0]
        assert u.sprint_mp > u.run_mp
        assert lr.legal_mp(u, False) == u.run_mp and lr.legal_mp(u, True) == u.sprint_mp

    def test_prone_turns(self):
        """A prone unit's turns lying down: past run MP only with the option,
        and then sprints (a mek on one leg: walk 1, run 1, sprint 2)."""
        env = _game(False)
        env.reset(seed=1)
        u = env._game.opp_units[0]

        class OneLeg:
            x, y, facing, run_mp, sprint_mp = u.x, u.y, u.facing, 1, 2
        off = pp._prone_paths(OneLeg)
        on = pp._prone_paths(OneLeg, True)
        assert sorted(m["mp_used"] for m in off) == [0, 1, 1]
        assert sorted(m["mp_used"] for m in on) == [0, 1, 1, 2, 2]
        assert [bool(m.get("is_sprint")) for m in on] == [m["mp_used"] == 2 for m in on]
        assert not any(m.get("is_sprint") for m in off)

    def test_search_reaches_sprint_mp_only_with_the_option(self):
        env = _game(False)
        env.reset(seed=1)
        g = env._game
        u, b = g.opp_units[0], g.board
        ctx_off, ctx_on = lr._ListContext(u, b), lr._ListContext(u, b, True)
        assert ctx_off.top == u.run_mp and ctx_on.top == u.sprint_mp

    @pytest.mark.parametrize("allow", [False, True])
    def test_game_passes_the_option(self, allow, monkeypatch):
        """``Game.allow_sprint`` reaches her path lists (and only it)."""
        seen = []
        real = pp.RoundPaths.__init__

        def init(self, *a, **kw):
            seen.append(kw.get("sprint", False))
            real(self, *a, **kw)

        monkeypatch.setattr(pp.RoundPaths, "__init__", init)
        env = _game(allow)
        env.action_space.seed(3)
        env.reset(seed=3)
        for _ in range(3):
            env.step(env.action_space.sample())
        assert seen and set(seen) == {allow}

    def test_her_sprint_is_played_as_a_sprint(self, monkeypatch):
        """Seeded games with the option on: a sprint she picks is played as a
        sprint, and in a round she sprinted she fires no weapon. The merged
        Java's Princess almost never picks one (1 of the sprint rank-term
        set's 649 decisions: her sprints are long-range decorations, and a
        sprint into weapon range pays -250 with no own damage), so the test
        pays her sprint paths a bonus instead (the exposure penalty's
        hook): wherever a sprint is on her list she picks it. A game that
        ends in the movement phase logs its round without phase snapshots
        (no firing phase): not counted."""
        monkeypatch.setattr(princess, "sprint_exposure_penalty",
                            lambda m, *a: -1000.0 if m.get("is_sprint") else 0.0)
        sprints = 0
        for seed in range(4):
            env = _game(True)
            env.action_space.seed(seed)
            env.reset(seed=seed)
            done = False
            while not done:
                _o, _r, term, trunc, _i = env.step(env.action_space.sample())
                done = term or trunc
                entry = env._game.round_log[-1]
                post = (entry.get("phase_snapshots") or {}).get("post_movement")
                if post is None:
                    continue
                her = next(u for u in post if u["owner"] == 1)
                if her["movement_type"] == "sprint":
                    sprints += 1
                    assert all(f["heat_generated"] == 0 and f["total_damage"] == 0
                               for f in entry["opp_firings"])
        assert sprints >= 4

    def test_she_does_not_sprint_without_the_option(self):
        for seed in range(2):
            env = _game(False)
            env.action_space.seed(seed)
            env.reset(seed=seed)
            done = False
            while not done:
                _o, _r, term, trunc, _i = env.step(env.action_space.sample())
                done = term or trunc
                entry = env._game.round_log[-1]
                # a game that ended in the movement phase has no snapshot after it
                assert all(u["movement_type"] != "sprint"
                           for u in entry["phase_snapshots"].get("post_movement", []))


# ---------------------------------------------------------------------------
# Rules of the sprint paths' success probability and of the option's wiring
# (seeded mutations of the review of 2026-12-07 each fail one of these)
# ---------------------------------------------------------------------------

BF2 = "Map Set 6/16x17 BattleForce 2"


def _one_leg(u) -> None:
    """Her unit with its right leg destroyed: walk 1, run 1, sprint 2."""
    from megamek_gym.sim.unit import Location
    u.loc_destroyed[Location.RL] = True
    u.armor[Location.RL] = [0, 0, 0]
    u.apply_damage_marks()
    assert (u.walk_mp, u.run_mp, u.sprint_mp) == (1, 1, 2)


def _long_list(env, start, facing, enemy, sprint=True):
    """Her long-range list (``long_range_list``) from *start* toward an
    enemy parked on *enemy*, as the game builds it."""
    from megamek_gym.sim.elevation import place
    g = env._game
    b, opp, rl = g.board, g.opp_units[0], g.rl_unit
    place(rl, b, *enemy)
    place(opp, b, *start)
    opp.facing = facing
    dmg = princess._sum_weapon_damage(princess_view(opp), 1)
    lps = pp.RoundPaths(opp, b, enemy, sprint=sprint).long_paths(enemy, dmg, False, None)
    res = lr.long_range_list(opp, b, lps, [], enemy, None, enemy, sprint=sprint)
    return [m for _lp, pruned, deco, _sim in res.groups for m in [pruned] + deco
            if not m.get("illegal")]


class TestSprintProbability:
    def test_amnesty_step_into_water_is_a_run(self):
        """A step into water prohibits running (MoveStep.java:670-705), and the
        sprint branch needs ``isRunAllowed()`` as the run branch does
        (MoveStep.java:2137, :2165): a first step into water past walk MP is
        legal only by the first-step amnesty (:2329-2338), which makes it
        ``MOVE_RUN``. Her Hunchback on one leg (walk 1, run 1, sprint 2),
        standing in BattleForce 2's river: every forward first step into
        water at 2 MP is legal, no sprint, its water roll without the +2
        (the same probability as with the option off). Control: a dry 2-MP
        step from a dry hex is a sprint. (Java pin not available: an injected
        leg loss knocks her down, and no unit of the six has such a step
        intact on the four boards.)"""
        env = _game(True, board=BF2)
        env.reset(seed=1)
        g = env._game
        b, opp = g.board, g.opp_units[0]
        from megamek_gym.sim.elevation import place
        _one_leg(opp)
        g.rl_unit.x, g.rl_unit.y = 15, 0
        wet = lambda x, y: b._depth[x][y] > 0 and not b.on_bridge_deck(x, y)  # noqa: E731
        n_wet = n_dry = 0
        for x in range(b.width):
            for y in range(b.height):
                for f in range(6):
                    nx, ny = b.neighbor_table[x][y][f]
                    if nx < 0 or b.mp_cost_table[x][y][f] != 2 or wet(x, y) != wet(nx, ny):
                        continue
                    place(opp, b, x, y)
                    opp.facing = f
                    on, off = lr._ListContext(opp, b, True), lr._ListContext(opp, b, False)
                    for steps, step_mp, wets in lr._decoration_search(opp, b, None, "", (), 2):
                        if steps != "F":
                            continue
                        legal = lr._ground_step_legal(opp, steps, step_mp, wets, on)
                        assert legal == (True,)
                        m = lr.steps_move(opp, b, steps, step_mp, True, {}, on)
                        m_off = lr.steps_move(opp, b, steps, step_mp, True, {}, off)
                        if wet(nx, ny):
                            n_wet += 1
                            assert not m.get("is_sprint"), (x, y, f)
                            assert m["success_probability"] == m_off["success_probability"] < 1.0
                        else:
                            n_dry += 1
                            assert m.get("is_sprint"), (x, y, f)
        assert n_wet > 0 and n_dry > 0

    def test_no_sprint_path_enters_water(self):
        """Hence no sprint path of her long-range list enters water (a list
        through BattleForce 2's river)."""
        env = _game(True, unit="Locust LCT-1V", board=BF2)
        env.reset(seed=1)
        b = env._game.board
        sprints = runs_wet = 0
        for start in [(2, 15), (3, 16), (1, 13)]:
            for m in _long_list(env, start, 0, (8, 1)):
                wet = any(b._depth[x][y] > 0 and not b.on_bridge_deck(x, y) for x, y in m["path"])
                sprints += bool(m.get("is_sprint"))
                assert not (wet and m.get("is_sprint")), m["steps"]
                runs_wet += wet and m["mp_used"] > env._game.opp_units[0].walk_mp
        assert sprints > 0

    def test_skid_rolls_of_a_sprint_at_plus_two(self):
        """A long-range sprint over BattleForce 2's pavement: its skid rolls
        are the same path's as a run with every roll at +2
        (``Entity.addConditionBonuses``), lower than as a run."""
        env = _game(True, board=BF2)
        env.reset(seed=1)
        g = env._game
        opp = g.opp_units[0]
        ms = [m for m in _long_list(env, (10, 13), 0, (8, 1)) if m.get("is_sprint")
              and m["success_probability"] < 1.0]
        assert ms
        for m in ms:
            run = lr._ListContext(opp, g.board, False)
            plus2 = lr._ListContext(opp, g.board, False)
            plus2.piloting += 2
            as_run = lr.steps_move(opp, g.board, m["steps"], m["step_mp"], True, {}, run)
            as_plus2 = lr.steps_move(opp, g.board, m["steps"], m["step_mp"], True, {}, plus2)
            assert not as_run.get("is_sprint")
            assert m["success_probability"] == as_plus2["success_probability"]
            assert m["success_probability"] < as_run["success_probability"]

    def test_run_damage_roll_of_a_sprint(self):
        """Her unit with a gyro hit: a long-range sprint's success
        probability carries the running-with-damage roll at +2
        (``checkRunningWithDamage(MOVE_SPRINT)``), a run's at its base, a
        walk none (Woodland: no water / pavement roll on these paths)."""
        from megamek_gym.sim.movement import run_damage_probability
        env = _game(True)
        env.reset(seed=1)
        g = env._game
        opp = g.opp_units[0]
        opp.gyro_hits = 1
        ms = _long_list(env, (8, 15), 0, (8, 1))
        p_run = run_damage_probability(opp, g.board)
        p_sprint = run_damage_probability(opp, g.board, sprint=True)
        assert p_sprint < p_run < 1.0
        kinds = Counter()
        for m in ms:
            base = lr.steps_move(opp, g.board, m["steps"], m["step_mp"], True, {},
                                 lr._ListContext(opp, g.board, True))["success_probability"]
            assert base == 1.0
            if m.get("is_sprint"):
                kinds["sprint"] += 1
                assert m["success_probability"] == p_sprint
            elif m["mp_used"] > opp.walk_mp:
                kinds["run"] += 1
                assert m["success_probability"] == p_run
            else:
                kinds["walk"] += 1
                assert m["success_probability"] == 1.0
        assert kinds["sprint"] and kinds["walk"]

    def test_prone_decorations_hold_sprint_turns(self):
        """``decorate`` on a prone unit's path cut to nothing (the prone
        branch: ``NextStepsAdjacencyMap``'s turns lying down): with the option
        on, her one-legged unit's 2-hexside turns are among the decorations,
        as sprints; off, they are not. (Not reached from the game today: a
        prone unit's long-range path keeps its get-up step; the rule is
        ``_prone_paths``'.)"""
        env = _game(True)
        env.reset(seed=1)
        g = env._game
        opp = g.opp_units[0]
        _one_leg(opp)
        opp.prone = True
        dmg = princess._sum_weapon_damage(princess_view(opp), 1)
        lp = pp.RoundPaths(opp, g.board, (8, 1), sprint=True).long_paths((8, 1), dmg, False, None)[0]
        on = lr.decorate(opp, g.board, lp, 0, (8, 1), lr._ListContext(opp, g.board, True))
        off = lr.decorate(opp, g.board, lp, 0, (8, 1), lr._ListContext(opp, g.board, False))
        turns_on = sorted(m["mp_used"] for m in on if m.get("prone"))
        assert 2 in turns_on and all(m.get("is_sprint") == (m["mp_used"] == 2) or
                                     (m["mp_used"] < 2 and not m.get("is_sprint"))
                                     for m in on if m.get("prone"))
        assert not any(m.get("is_sprint") for m in off) and 2 not in [m["mp_used"] for m in off]


class TestSprintWiring:
    def _prone_rl(self, allow):
        env = _game(allow, board=BF2)
        env.reset(seed=1)
        g = env._game
        u = g.rl_unit
        # both arms and a leg gone (MoveStep.java:2251-2259: it cannot stand,
        # so its end states are its turns lying down, the 2-hexside ones
        # sprints; after a get-up every facing is free anyway)
        from megamek_gym.sim.unit import Location
        for loc in (Location.LA, Location.RA):
            u.loc_destroyed[loc] = True
            u.armor[loc] = [0, 0, 0]
        _one_leg(u)
        u.prone = True
        assert pp._cannot_stand(u)
        return g

    def test_end_states_hold_sprint_turns(self):
        """``candidate_end_states(..., sprint)`` is the end-state set of
        ``candidate_paths(..., sprint)`` for a prone unit on one leg that
        cannot stand: with the option its 2-hexside turns lying down are in
        it."""
        g = self._prone_rl(True)
        rl, opp, b = g.rl_unit, g.opp_units[0], g.board
        ends = {}
        for sprint in (False, True):
            want = {(m["dest_x"], m["dest_y"], m["facing"])
                    for m in pp.candidate_paths(rl, b, [opp], sprint=sprint)}
            ends[sprint] = pp.candidate_end_states(rl, b, [opp], sprint=sprint)
            assert ends[sprint] == want
        assert ends[False] < ends[True]

    @pytest.mark.parametrize("allow", [False, True])
    def test_game_reads_the_rl_units_sprint_turns(self, allow):
        """``Game._princess_context``: the RL unit's potential end positions
        are read with the option as the game has it."""
        g = self._prone_rl(allow)
        rl, opp = g.rl_unit, g.opp_units[0]
        ctx = g._princess_context(opp, rl_has_moved=False)
        want = pp.candidate_end_states(rl, g.board, [opp], sprint=allow)
        assert ctx["enemy_reachable_ends"] == want
        assert want != pp.candidate_end_states(rl, g.board, [opp], sprint=not allow)
