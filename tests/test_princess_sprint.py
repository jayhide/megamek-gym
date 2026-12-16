"""Princess with the TacOps sprinting option on, against Java's own records.

Fixture (megamek ``main`` 6463b6e96d, the merged upstream; no JVM here):
``tests/data/princess_sprint_states.json.gz`` -- every real-Princess move
decision of 192 games played with ``tacopsSprint`` on
(``tools/validation/princess_path_states.py --tacops-sprint``, each decision
with her combat posture from ``[rl-rank-posture]``), in cells: six mirrors x
four boards x (RL unit parked | RL unit engaging, itself sprinting), a prone
Princess unit on one leg (three units), a Locust without its laser closing
on a parked RL unit, and her Hunchback / Locust / Jenner with a gyro hit
(``crit_state_on_server``; Woodland and BattleForce 2: the running-with-damage
roll of her runs and sprints). Collection and coverage:
docs/experiments/2026-12-16-recollect-p2-hazard-sprint.md. (The old fork's
kick-guess fixture, ``princess_sprint_kicks``, is gone with the kick-only
estimate upstream removed; tests/test_princess_rank_terms.py's sprint set
covers the physical estimates on sprint paths.)

What Java does with the option on (docs/experiments/2026-12-07-princess-sprint.md):
a step past run MP within sprint MP compiles as ``MOVE_SPRINT`` instead of
illegal (MoveStep.java), so her long-range list keeps its clipped path and
decorations up to sprint MP (``clipToPossible``, PathDecorator), a prone
unit's turns past run MP are sprints among her unit paths, and her ranker
scores a sprint path with no own damage and the sprint exposure penalty
(``princess.sprint_forfeits_attacks`` / ``sprint_exposure_penalty``).

Per cell, the decision as the merged Java makes it (``_posture``: long-range
paths built at first use, her logged posture): unit paths, behaviour and
ranked set, rank and expected damage bit for bit, her pick first, sprint
decorations and picks counted. Exact on Woodland, Desert Mountain 2 and the
prone / kick / Woodland gyro cells (named exceptions, each the same with the
option's flag off), counted by status on BattleForce 2 and City (Downtown),
whose unit-path gaps are pinned (T-624, T-572).
"""
from __future__ import annotations

import warnings
import contextlib
import functools
from collections import Counter
from functools import lru_cache
from pathlib import Path

import pytest

import tests.test_princess_longrange as T
from megamek_gym.sim.princess_physical import princess_view
from megamek_gym.sim import princess
from megamek_gym.sim import princess_longrange as lr
from megamek_gym.sim import princess_paths as pp
from tools.validation import princess_path_states as ps

FIXTURE = Path(__file__).parent / "data" / "princess_sprint_states.json.gz"

EXACT_CELLS = ["c1_wood_park", "c1_wood_eng", "c1_des_park", "c1_des_eng", "gyro_wood",
               "prone_hb", "prone_jn", "prone_tb",
               "kick_w14", "kick_w15", "kick_d14", "kick_d15"]
COUNTED_CELLS = ["c1_bf_park", "c1_bf_eng", "c1_dt_park", "c1_dt_eng", "gyro_bf"]
CELLS = EXACT_CELLS + COUNTED_CELLS

# Decisions of the exact cells that are not reproduced, by cause. Each is the
# same with the option's flag off in the sim
# (``TestControls.test_exceptions_are_not_sprint_behaviour``).
EXCEPTIONS = {
    # her Jenner (Desert Mountain 2): the sim's list holds 6 jump paths onto
    # level-5 hexes ((3, 9), (4, 8)) Java's does not; nothing else differs.
    # Cause open, docs/TODO.md T-065
    ("c1_des_eng", "Jenner", 11, 3): "unit paths",
    ("c1_des_eng", "Jenner", 11, 4): "unit paths",
    # her Locust with one gyro hit: the sim ranks paths to end states Java
    # drops whole -- at each, Java's long-range list holds a walk path and a
    # run / sprint path (the running-with-damage roll). The success
    # probability is cached by end state (princess_paths.validate_paths):
    # which path's value enters first decides them, and the order of Java's
    # decorations (a HashSet) is not reproduced. Not sprint-specific (a run
    # path does it too); docs/TODO.md T-068
    ("gyro_wood", "Locust", 40, 3): "set: long-range list",
    ("gyro_wood", "Locust", 41, 2): "set: long-range list",
    ("gyro_wood", "Locust", 42, 2): "set: long-range list",
}

# Decisions of the exact cells whose ranks are never compared because one of
# Java's top-ranked paths is not in the sim's list (the "path onto the RL
# unit's hex" class of tests/test_princess_candidates.py): none in the merged
# Java's games.
RANK_NOT_COMPARED: dict = {}

# Decisions whose stored observation postdates her decision in her pilot's
# state: she moved before the RL unit's observation of the round (a failed
# get-up, a fall, a pilot hit, the pilot knocked out), so the observation has
# ``crew_unconscious`` true. Java's list proves she was awake when she
# decided: an immobile unit has no legal step (MoveStep.java:3146), and her
# list holds legal paths that spend MP. ``_recs`` rebuilds her as awake.
# The compared ones (``_recs`` rebuilds every such decision; the others are
# skipped as partial):
# None in the merged Java's games (the decorations of the prone cells' and
# gyro cells' decisions were all made awake); the rebuild stays for the
# fixture's next collection.
STALE_CREW: set = set()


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
            rec["skip"] = _skip(d, b, opp, rl)
        rec["note"] = "no walk MP" if not rec["skip"] and opp.walk_mp == 0 else None
        out.append(rec)
    return out


def _skip(d: dict, b, opp, rl) -> str | None:
    """Why a decision is not compared: her unit has moved this round
    (``partial``), or her elevation or MP are not the observation's. The
    merged Java searches her long-range paths at their first use
    (``princess_longrange.first_use_paths``), so a decision has a logged
    search (``lr.calc``) only where she used them; the search itself and
    her long-range list are compared by tests/test_princess_longrange.py and
    the rank-term sets, not here (2026-12-16-recollect-p2-hazard-sprint)."""
    if d["opp"]["mp_used"] > 0:
        return "partial"
    if (opp.walk_mp, opp.run_mp, opp.jump_mp) != (d["java"]["wmp"], d["java"]["rmp"], d["java"]["jmp"]):
        return "MP not Java's"
    if d["opp"]["elevation"] != lr.unit_elevation(b, opp.x, opp.y):
        return "her elevation"
    return None


def _java_sprint_decorations(d: dict) -> int:
    """Java's ``MOVE_SPRINT`` decorations in her long-range list of the
    decision (0 without one)."""
    li = (d.get("lr") or {}).get("list")
    if li is None or li["result"] != "long":
        return 0
    return sum(1 for g in li["groups"] for v in g["deco"] if _is_sprint(v))


def _is_sprint(v: int) -> bool:
    return ps.unpack_path(v)["type"] == "MOVE_SPRINT"


@contextlib.contextmanager
def _posture(rec: dict):
    """The decision as the merged Java made it: her long-range paths built at
    their first use, around the enemy's hex now (``RoundPaths.search_hex``,
    ``princess_longrange.first_use_paths``), under ``MoveToContact`` to the
    destinations Java logged (her enemy heat map's hot spots or the far edge;
    the heat map is not stored), and her paths scored under the combat
    posture Java resolved for the decision (``[rl-rank-posture]``, stored as
    ``posture``; its resolution is pinned by tests/test_princess_rank_terms.py
    / test_princess_posture.py). ``T._decide`` is
    tests/test_princess_longrange.py's, written for the pre-merge search."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(T, "_decide", _decide)
        if rec["d"].get("posture") == "DEFEND":
            mp.setattr(princess, "_order_keys", functools.partial(_ORDER_KEYS, defend=True))
        yield


_ORDER_KEYS = princess._order_keys


def _decide(rec: dict, anchor: bool = False):
    """``Game._opponent_moves`` on a stored decision: (the sim's ``Choice``,
    do the sim's unit paths equal Java's legal ones, her observation)."""
    d, b, opp, rl = rec["d"], rec["b"], rec["opp"], rec["rl"]
    rl_xy = (rl.x, rl.y)
    was = tuple(d["rl_was"]) if d["rl_moved"] else None
    paths = pp.RoundPaths(opp, b, was if was is not None else rl_xy, sprint=T._sprint(rec))
    cands = paths.after_enemy_move(rl_xy)
    opp_obs, rl_obs = princess_view(opp), princess_view(rl)
    legal = {v for v in d["paths"] if v >> 28 & 1 and (v & 31, v >> 5 & 31) != rl_xy}
    same_units = {ps.sim_path_key(m, opp, opp_obs) for m in cands} == legal
    as_moved = d["rl_moved"] or d["rl_immobile"]
    ends, reach = None, set()
    if not as_moved:
        ends = {(m["dest_x"], m["dest_y"], m["facing"])
                for m in pp.candidate_paths(rl, b, [opp], sprint=T._sprint(rec))}
        reach = {(x, y) for x, y, _f in ends}
    los = T._los(d, b)
    hexes = b.to_obs_hexes()
    dmg = princess._sum_weapon_damage(opp_obs, 1)
    fc = tuple(d["anchor"]) if anchor and d.get("anchor") else None
    calc = d["lr"]["calc"]
    dests = [tuple(h) for h in calc["dests"]] if calc else []

    def keys_fn(moves):
        return princess._order_keys(moves, opp_obs, rl_obs, b, hexes, los, as_moved, fc,
                                    reach, ends)

    def contact_paths():
        at = paths.search_hex(rl_xy)
        return paths._found(("contact", at, dmg, tuple(dests)), at, None,
                            lambda: dests, dmg)

    choice = lr.ranked_list(opp, b, cands, rl_xy,
                            lambda: paths.long_paths(rl_xy, dmg, rl.is_crippled()),
                            keys_fn, dmg, calc_enemy_xy=paths.search_hex(rl_xy),
                            others={rl_xy: rl.template.tonnage}, sprint=T._sprint(rec),
                            contact_paths=contact_paths)
    return choice, same_units, opp_obs


def analyse(recs: list[dict]) -> tuple[Counter, dict, dict]:
    """Counts of every comparison over the records, the decisions that
    differ (id -> what) and the decisions whose ranks are not compared
    (id -> why)."""
    n, bad, unranked = Counter(), {}, {}
    for rec in recs:
        with _posture(rec):
            _analyse_one(rec, n, bad, unranked)
    return n, bad, unranked


def _analyse_one(rec: dict, n: Counter, bad: dict, unranked: dict) -> None:
    """``analyse`` of one record, into its counters."""
    d, b, opp, rl = rec["d"], rec["b"], rec["opp"], rec["rl"]
    if rec["skip"]:
        n["skip: " + rec["skip"]] += 1
        return
    if rec["note"] == "no walk MP":
        n["no walk MP"] += 1
        return
    n["compared"] += 1
    n["stale crew rebuilt"] += rec["stale_crew"]
    li = (d.get("lr") or {}).get("list")
    if li is not None and li["result"] == "long":
        n["long lists"] += 1
        n["java sprint decorations"] += _java_sprint_decorations(d)
    res = T._compare_decision(rec)
    n["decision " + res] += 1
    if res != "ok":
        bad.setdefault(rec["id"], res)
    n["java picks a sprint"] += _is_sprint(d["java"]["best"])
    choice, same, obs = T._decide(rec, anchor=True)
    if not (same and choice.behavior == d["java"]["behavior"]):
        return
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


@lru_cache(maxsize=None)
def _cell(cell: str) -> tuple[Counter, dict, dict]:
    return analyse(_recs(cell))


# Per cell, every count of ``analyse`` (zero counts left out). The counted
# cells' differences: her unit paths on BattleForce 2 and Downtown (sim-only
# walk paths, Java-only jump paths; docs/TODO.md T-624), and on c1_dt_eng /
# c1_bf_eng / gyro_bf a long-range list, behaviour or rank (T-572).
EXPECTED: dict[str, dict] = {'c1_bf_eng': {'compared': 112,
               'decision ok': 90,
               'decision set: long-range list': 2,
               'decision unit paths': 20,
               'her pick first': 90,
               'java sprint decorations': 697,
               'long lists': 17,
               'rank differs': 1,
               'rank exact': 90,
               'rank: path missing': 1,
               'skip: her elevation': 1,
               'skip: partial': 1,
               'sprint paths ranked exact': 14},
 'c1_bf_park': {'compared': 116,
                'decision ok': 110,
                'decision set: unit paths ranked': 1,
                'decision unit paths': 5,
                'her pick first': 110,
                'java sprint decorations': 172,
                'long lists': 9,
                'rank exact': 110,
                'rank: path missing': 1,
                'sprint paths ranked exact': 6},
 'c1_des_eng': {'compared': 109,
                'decision ok': 107,
                'decision unit paths': 2,
                'her pick first': 107,
                'java sprint decorations': 1919,
                'long lists': 27,
                'rank exact': 107,
                'sprint paths ranked exact': 24},
 'c1_des_park': {'compared': 117,
                 'decision ok': 117,
                 'her pick first': 117,
                 'java sprint decorations': 25,
                 'long lists': 19,
                 'rank exact': 117},
 'c1_dt_eng': {'compared': 97,
               'decision behavior': 3,
               'decision ok': 38,
               'decision set: long-range list': 3,
               'decision unit paths': 53,
               'her pick first': 40,
               'her pick not first': 1,
               'java sprint decorations': 825,
               'long lists': 18,
               'rank exact': 41,
               'skip: partial': 1},
 'c1_dt_park': {'compared': 116,
                'decision ok': 51,
                'decision unit paths': 65,
                'her pick first': 51,
                'java sprint decorations': 149,
                'long lists': 9,
                'no walk MP': 1,
                'rank exact': 51,
                'skip: her elevation': 3,
                'sprint paths ranked exact': 4},
 'c1_wood_eng': {'compared': 115,
                 'decision ok': 115,
                 'her pick first': 115,
                 'java picks a sprint': 4,
                 'java sprint decorations': 1654,
                 'long lists': 17,
                 'rank exact': 115,
                 'skip: partial': 1,
                 'sprint paths ranked exact': 29},
 'c1_wood_park': {'compared': 119,
                  'decision ok': 119,
                  'her pick first': 119,
                  'java sprint decorations': 1666,
                  'long lists': 12,
                  'rank exact': 119,
                  'skip: partial': 2,
                  'sprint paths ranked exact': 26},
 'gyro_bf': {'compared': 38,
             'decision ok': 31,
             'decision set: long-range list': 2,
             'decision unit paths': 5,
             'her pick first': 29,
             'java sprint decorations': 1400,
             'long lists': 16,
             'no walk MP': 1,
             'rank differs': 1,
             'rank exact': 29,
             'rank: path missing': 2,
             'rank: stale units': 1,
             'skip: partial': 1,
             'skip: state injected after her search': 9,
             'sprint paths ranked exact': 2},
 'gyro_wood': {'compared': 45,
               'decision ok': 42,
               'decision set: long-range list': 3,
               'her pick first': 43,
               'her pick not first': 1,
               'java sprint decorations': 2169,
               'long lists': 13,
               'rank exact': 44,
               'rank: stale units': 1,
               'skip: partial': 3,
               'skip: state injected after her search': 9,
               'sprint paths ranked exact': 15},
 'kick_d14': {'compared': 24,
              'decision ok': 24,
              'her pick first': 24,
              'java sprint decorations': 2,
              'long lists': 2,
              'rank exact': 24,
              'skip: state injected after her search': 6},
 'kick_d15': {'compared': 24,
              'decision ok': 24,
              'her pick first': 24,
              'java sprint decorations': 15,
              'long lists': 13,
              'rank exact': 24,
              'skip: state injected after her search': 6,
              'sprint paths ranked exact': 28},
 'kick_w14': {'compared': 23,
              'decision ok': 23,
              'her pick first': 23,
              'rank exact': 23,
              'skip: state injected after her search': 6},
 'kick_w15': {'compared': 24,
              'decision ok': 24,
              'her pick first': 24,
              'java picks a sprint': 1,
              'java sprint decorations': 22,
              'long lists': 16,
              'rank exact': 24,
              'skip: state injected after her search': 6,
              'sprint paths ranked exact': 28},
 'prone_hb': {'compared': 11,
              'decision ok': 11,
              'her pick first': 7,
              'java sprint decorations': 4,
              'long lists': 4,
              'no walk MP': 7,
              'rank exact': 7,
              'rank: stale units': 4,
              'skip: state injected after her search': 6,
              'sprint paths ranked exact': 14},
 'prone_jn': {'compared': 15,
              'decision ok': 15,
              'her pick first': 13,
              'java sprint decorations': 7,
              'long lists': 5,
              'no walk MP': 3,
              'rank exact': 13,
              'rank: stale units': 2,
              'skip: state injected after her search': 6,
              'sprint paths ranked exact': 17},
 'prone_tb': {'compared': 10,
              'decision ok': 10,
              'her pick first': 7,
              'java sprint decorations': 4,
              'long lists': 2,
              'rank exact': 7,
              'rank: stale units': 3,
              'skip: state injected after her search': 6,
              'sprint paths ranked exact': 14}}


class TestAgainstJava:
    def test_fixture(self):
        meta, decs = _fixture()
        assert meta["megamek_git"] == "6463b6e96d" and len(decs) == 1200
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
        assert tot["rank differs"] == 0
        # her pick is first but on one decision of EXCEPTIONS' long-range
        # class (gyro_wood Locust seed 40 round 3, T-068)
        assert tot["her pick not first"] == TOTALS["her pick not first"] == 1


# Own damage on a sprint path is 0 since upstream's sprint scoring
# (``princess.sprint_forfeits_attacks``): the count stays as a pin.
TOTALS: dict[str, int] = {'java sprint decorations': 7487,
 'sprint paths ranked exact': 195,
 'sprint paths ranked exact, own damage': 0,
 'java picks a sprint': 5,
 'her pick not first': 1}


class TestControls:
    """Seeded errors: each comparison notices the rule it pins."""

    def test_without_the_option_the_lists_differ(self):
        """The sim run with the option off on Java's games with it on: every
        long-range list with a sprint decoration differs, and so do the
        decisions she ranks them in."""
        on = _cell("c1_wood_park")[0]
        off, bad, _u = analyse(_recs("c1_wood_park", sprint=False))
        assert on["decision ok"] == on["compared"]
        assert off["decision ok"] == on["decision ok"] - CONTROL["lists"]
        assert Counter(bad.values()) == {"set: long-range list": CONTROL["lists"]}

    def test_without_the_option_a_prone_unit_has_no_sprint_turn(self):
        on = _cell("prone_tb")[0]
        off = analyse(_recs("prone_tb", sprint=False))[0]
        assert off["decision unit paths"] > on.get("decision unit paths", 0)

    def test_the_pre_port_sprint_scoring_changes_her_ranks(self, monkeypatch):
        """Upstream scores no own damage on a sprint path and charges the
        sprint exposure penalty (``princess.sprint_forfeits_attacks`` /
        ``princess.sprint_exposure_penalty``, BasicPathRanker.java:874-883,
        :1010-1056). With the scoring before that port (own damage counted,
        no penalty: the seeded error) the ranks of her sprint paths are not
        Java's."""
        monkeypatch.setattr(princess, "sprint_forfeits_attacks", lambda move: False)
        monkeypatch.setattr(princess, "sprint_exposure_penalty", lambda *a, **k: 0.0)
        off = Counter()
        for cell in CONTROL_CELLS:
            off.update(analyse(_recs(cell))[0])
        assert off["rank differs"] == CONTROL["pre-port sprint scoring: rank differs"]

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
        ``STALE_CREW`` (none in the merged Java's games; the same rebuild,
        tests/test_princess_hazard.py's ``_awake``, is used on the hazard
        set)."""
        rebuilt = {r["id"] for cell in CELLS for r in _recs(cell)
                   if r["stale_crew"] and not r["skip"]}
        assert rebuilt == STALE_CREW


def _sim_only(rec: dict) -> set[tuple]:
    """(end state, MP, hexes, movement type) of the paths the sim ranks and
    Java does not, sprints left out."""
    d, opp, rl = rec["d"], rec["opp"], rec["rl"]
    with _posture(rec):
        choice, _same, obs = T._decide(rec)
    java = T._java_ranked(d, rl)
    out = set()
    for m in choice.paths:
        k = ps.sim_path_key(m, opp, obs)
        u = ps.unpack_path(k)
        if k not in java and u["type"] != "MOVE_SPRINT":
            out.add((u["x"], u["y"], u["facing"], u["mp"], u["hexes"], u["type"]))
    return out


# the cells of the pre-port sprint scoring control (the exact cells with
# sprint paths her ranker scores)
CONTROL_CELLS = ["c1_wood_park", "c1_des_park", "kick_w15", "kick_d15"]
CONTROL: dict[str, int] = {"lists": 12, "pre-port sprint scoring: rank differs": 26}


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
