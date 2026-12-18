"""Princess's path score term by term against the new Java (upstream 1ead294a6b), no JVM.

The validation set for the rank-term ports of the upstream Princess audit
(``docs/experiments/2026-12-16-upstream-princess-audit.md``; ``docs/TODO.md``
T-214, T-330, T-331, T-332, T-213, T-334; T-333, T-336 closed). The fixtures
(``tests/data/princess_rank_terms_*.json.gz``, ``tools/validation/princess_rank_terms.py``,
megamek branch ``rl-rank-term-dump``) hold real-Princess move decisions with,
per kept ranked path, every term of Java's ``BasicPathRanker.rankPath`` utility
and the inputs of the new terms (field names: Java's score-map keys, ``rl*``
for the ones the dump adds), and per decision the combat posture with the
resolver's history. Java checked in the dump that the terms sum to the utility
bit for bit.

Each stored decision is replayed in the sim: her unit and the RL unit rebuilt,
her candidate paths found (``princess_paths.candidate_paths``), every kept Java
path looked up among them by its packed record, and scored by
``princess.score_move_parts(..., parts=...)``, which fills ``parts`` with the
sim's terms under Java's names. A field the sim does not compute yet takes the
value the sim implicitly uses today (``SIM_ABSENT``: 0 for a term it does not
have, None for an input it has no notion of).

``STATUS`` gives each (field, subset) an exact expectation; subsets: ``moved``
(the RL unit moved or is immobile: Java's ``evaluateMovedEnemy``) and
``unmoved`` (``evaluateUnmovedEnemy``):

* ``MATCHES``: the sim's value equals Java's on every kept path of every
  compared decision (``==``, no tolerance);
* ``PENDING("T-nnn", ...)``: mismatches on at least one decision; the test
  reports how many. It fails the moment the field matches everywhere, telling
  the porter to move it to ``MATCHES``.

Porter's workflow: port the term in the sim, add its value (and its inputs)
to ``parts`` in ``score_move_parts`` under the Java name, set the field's
``STATUS`` to ``MATCHES``, run this file, fix until green. Several terms only
go green together (they read each other's values); ``DEPENDS`` names them,
and ``docs/experiments/2026-12-16-princess-rank-term-set.md`` has the table.
``combatPosture`` and the posture per decision are the sim's posture, game
state across rounds (T-330): ``_sim_posture`` replays the sim's resolver
(``princess_posture.PostureResolver``) over each stored game, round by round,
on the positions Java's resolver read (``posture``: own / enemy positions
this round), and the scoring runs under its answer.
"""
from __future__ import annotations

import sys
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "validation"))

import princess_path_states as ps  # noqa: E402
import princess_rank_terms as prt  # noqa: E402

from megamek_gym.sim import princess  # noqa: E402
from megamek_gym.sim.princess_area import ConvexBoardArea  # noqa: E402
from megamek_gym.sim.princess_hazard import hazard_context, path_hazard  # noqa: E402
from megamek_gym.sim.princess_paths import candidate_end_states  # noqa: E402
from megamek_gym.sim.princess_physical import obs_with_elevation, physical_context, princess_view  # noqa: E402
from megamek_gym.sim.princess_posture import DEFEND, PostureResolver, centroid  # noqa: E402

DATA = Path(__file__).parent / "data"
FIXTURES = {"open": DATA / "princess_rank_terms_open.json.gz"}
# Fixtures that pin one port's fields only (``test_ported_term``): the other
# terms there are not compared. BattleForce 2 (water, a bridge): T-214's
# closing incentive, square-up facing and their inputs; T-332's fire
# estimates, discounts and hex labels (partial cover: depth-1 water, not on
# the open boards); T-213's physical terms; T-330's aggression term, posture
# and current distance (its posture replay: ``test_posture_replay``); T-331's
# hold credit, its quality and the water labels; T-334 / T-351's water terms
# (the path success probability with the water-entry forgiveness, the fall
# term, the water hazard). The damage totals and bravery are not pinned
# there: T-471's road rolls reach them (and reached T-410's bridge ends, Java's
# since her runs onto the bridge deck off its exits are illegal, T-601).
T214_FIELDS = ("closeRangeIncentive", "facingMod", "rlClosePremium", "rlCloseProximity", "rlMelee",
               "rlSquareUp")
T332_FIELDS = ("myAttackFiring", "rlEnemyFire", "rlMoveDiscount", "rlTerrainDiscount", "rlConcealment",
               "rlConcealmentEdge", "rlPartialCover")
# T-213's two physical terms (moved: her best attack, the enemy's threat;
# unmoved: the flank kick), water and the bridge included
T213_FIELDS = ("myAttackPhysical", "rlEnemyPhys")
T330_FIELDS = ("aggressionMod", "combatPosture", "rlCurDist")
T331_FIELDS = ("positionHoldMod", "positionQuality", "rlHeatSinkBoost", "rlHeatSinkHex")
T334_FIELDS = ("successProbability", "fallMod", "damageExpectedPath")
TERM_FIXTURES = {"bf2": (DATA / "princess_rank_terms_bf2.json.gz",
                         T214_FIELDS + T332_FIELDS + T213_FIELDS + T330_FIELDS + T331_FIELDS + T334_FIELDS)}


class Pending(tuple):
    """``PENDING("T-214", ...)``: the field mismatches today; the ids own it."""


def PENDING(*ids: str) -> Pending:  # noqa: N802 - reads as a status
    return Pending(ids)


class Known(tuple):
    """``KNOWN("T-471", {decision, ...})``: matches but on exactly these
    decisions, an accepted gap with its own to-do."""


def KNOWN(tid: str, decisions: set) -> Known:  # noqa: N802
    return Known((tid, frozenset(decisions)))


MATCHES = "MATCHES"

# The value a field takes on the sim side while the sim does not compute it:
# a term the sim's score does not have is 0 in it; an input the sim has no
# notion of is None.
SIM_ABSENT = {
    "closeRangeIncentive": 0.0, "movementMod": 0.0, "rlCrowding": 0.0, "rlSelfPres": 0.0,
    "sprintExposurePenalty": 0.0, "positionHoldMod": 0.0, "rlAerospace": 0.0, "rlOffBoard": 0.0,
}
# Not compared: a property of the path (its packed record holds the movement type)
NOT_COMPARED = ("isSprinting",)
SUBSETS = ("moved", "unmoved")

# Woodland (10,5)/(4,5) and (14,7)/(8,7): divided lines (bearing 270) Java sees through and
# the table's either side does not. Her moved-enemy line takes Java's side since 2026-12-17
# (``princess.standing_table``; former T-079): these decisions are exact, kept by name here
# as the records that exercise it (``test_divided_line_decisions``)
_DIVIDED_MINE = {("Woodland", "Locust", 5, 2, 0), ("Woodland", "Locust", 6, 2, 0)}
_DIVIDED_THEIRS = {("Woodland", "Trebuchet", 3, 5, 0)}


def _both(status) -> dict:
    return {"moved": status, "unmoved": status}


# field -> subset -> expectation. Fields: Java's score-map keys (the fixture's
# meta["fields"], BasicPathRanker.RL_TERM_FIELDS) plus "utility" (her rank).
STATUS_BY_FIELD: dict[str, dict[str, object]] = {
    # terms of the utility
    "successProbability": _both(MATCHES),
    "fallMod": _both(MATCHES),
    "damageExpectedPath": _both(MATCHES),          # the path's hazard: 0 off water (water: bf2, T-334)
    "myAttackFiring": _both(MATCHES),   # T-332 ported; divided lines Java's side
    "myAttackPhysical": _both(MATCHES),                 # T-213 ported (moved: best of kick / punches / club)
    "rlEnemyFire": _both(MATCHES),     # T-332 ported; divided lines Java's side
    "rlEnemyPhys": _both(MATCHES),     # T-213 ported (moved: the threat); unmoved: the flank kick (T-336 not seen)
    "damageExpectedTotal": _both(MATCHES),
    "braveryMod": _both(MATCHES),
    "closestEnemyDistance": _both(MATCHES),
    "aggressionMod": _both(MATCHES),               # T-330, ported (DEFEND in contact: 0)
    "closeRangeIncentive": _both(MATCHES),         # T-214, ported
    "mutualSupportMod": _both(MATCHES),            # on Java's logged anchor (herding: its own fixture)
    "movementMod": _both(MATCHES),
    "rlCrowding": _both(MATCHES),
    "facingMod": _both(MATCHES),                   # T-214's square-up included
    "rlSelfPres": _both(MATCHES),
    "sprintExposurePenalty": _both(MATCHES),       # no sprint in this set (the sprint set: tests/test_princess_rank_terms_terrain.py)
    "positionHoldMod": _both(MATCHES),            # T-331, ported (a zero-hex path in contact)
    "rlAerospace": _both(MATCHES),
    "rlOffBoard": _both(MATCHES),
    # every term ported
    "utility": _both(MATCHES),
    # inputs of the new terms (T-214's, T-330's, T-331's, T-332's, all ported)
    "rlClosePremium": _both(MATCHES),
    "rlCloseProximity": _both(MATCHES),
    "rlMelee": _both(MATCHES),
    "rlSquareUp": _both(MATCHES),
    "combatPosture": _both(MATCHES),               # T-330: the sim's replayed posture
    "rlCurDist": _both(MATCHES),                   # the DEFEND gate reads her current distance
    "positionQuality": _both(MATCHES),            # T-331: P x max damage x boost - damage taken
    "rlHeatSinkBoost": _both(MATCHES),            # 1 on every stored path (TODO.md T-470)
    "rlMoveDiscount": _both(MATCHES),              # T-332, ported (an input on every path)
    "rlTerrainDiscount": _both(MATCHES),
    "rlConcealment": _both(MATCHES),
    "rlConcealmentEdge": _both(MATCHES),
    "rlPartialCover": _both(MATCHES),
    "rlHeatSinkHex": _both(MATCHES),
}
STATUS = {(f, s): v for f, by in STATUS_BY_FIELD.items() for s, v in by.items()}

# Terms that read other pending terms' values, and what they wait for
# (none left: every audited term of the open boards is ported)
DEPENDS: dict[str, tuple] = {}

# What the replay compares of each fixture, and why the rest is left out
FILTER = {"open": {"compared": 849, "not Engaged": 88, "fell (stored state is after her move)": 13,
                   "her unit already moved": 17, "stale list": 6, "Java path not a sim candidate": 4},
          "bf2": {"compared": 221, "not Engaged": 34, "stale list": 1, "Java path not a sim candidate": 0}}
# Java's pick among the sim's best keys (rank, hexes moved, expected damage)
CHOICE = {"open": MATCHES}
# Java's posture per decision against the sim's (replayed over each game: _sim_posture)
POSTURE = {"open": MATCHES}
# The stored posture records by Java's posture (test_posture_record)
POSTURE_RECORDS = {"open": Counter({"ATTACK": 521, "DEFEND": 452})}
# Every stored decision by the posture the sim's replay gives it (test_posture_replay)
POSTURE_REPLAYED = {"open": Counter({"ATTACK": 521, "DEFEND": 452}), "bf2": Counter({"ATTACK": 143, "DEFEND": 113})}
# The unmoved RL unit's potential end positions: the sim's set against Java's
# (sim-only jump landings of the RL Jenner on Desert Mountain 2: TODO.md T-390, ENEMY_ENDS_OFF)
ENEMY_ENDS = {"open": Counter({"same": 402, "other": 2})}
ENEMY_ENDS_OFF = {"open": {("Desert", "Jenner", 1, 4, 0), ("Desert", "Jenner", 1, 7, 0)}}


@lru_cache(maxsize=None)
def _fixture(name: str):
    return prt.load_fixture(FIXTURES[name] if name in FIXTURES else TERM_FIXTURES[name][0])


def _helpers():
    import tests.test_princess_candidates as tc
    import tests.test_princess_herding as th
    import tests.test_princess_unmoved as tu
    return tc, th, tu


def _game_key(d: dict) -> tuple:
    return (d["board"], d["unit"], d["seed"])


@lru_cache(maxsize=None)
def _replayed_postures(name: str) -> dict:
    """Per decision (``_ident``) the sim's resolver after it: each stored
    game replayed in round order through one ``PostureResolver``, fed at
    every decision with the positions Java's resolver read that round (her
    units' hexes and the enemy's, as stored); a round without a decision is
    a round in which she ranked nothing (her unit shut down or its pilot
    unconscious), as in Java: no reading, the posture stands. The later
    decisions of a round read the round's cached answer."""
    return replay_postures(_fixture(name)[1], _ident, _game_key)


def replay_postures(decisions, ident, game_key) -> dict:
    """``_replayed_postures`` over *decisions*, keyed by *ident*, one game
    per *game_key* (the terrain module's sets add a start cell to both)."""
    games: dict = defaultdict(list)
    for d in decisions:
        games[game_key(d)].append(d)
    g = _helpers()[0]._game
    out = {}
    for ds in games.values():
        board = g(ds[0]["unit"], ds[0]["board"]).board
        res = PostureResolver()
        for d in sorted(ds, key=lambda d: (d["round"], d["k"])):
            p = d["posture"]
            res.resolve(d["round"], [tuple(c) for c in p["own"]], [tuple(c) for c in p["enemies"]], board)
            out[ident(d)] = res.copy()
    return out


def _sim_posture(d: dict, name: str = "open") -> str:
    """The sim's combat posture for the decision (``_replayed_postures``)."""
    return _replayed_postures(name)[_ident(d)].posture


def _subset(d: dict) -> str:
    return "moved" if (d["rl_moved"] or d["rl_immobile"]) else "unmoved"


_SHORT = {"Map Set 6/16x17 Woodland": "Woodland", "Map Set 3/16x17 Desert Mountain 2": "Desert",
          "Map Set 6/16x17 BattleForce 2": "BattleForce", "Map Set 6/16x17 City (Downtown)": "Downtown"}


def _ident(d: dict) -> tuple:
    return (_SHORT.get(d["board"], d["board"]), d["unit"].split()[0], d["seed"], d["round"], d["k"])


def _replay(d: dict):
    """``(reason, None)`` for a decision the sim cannot replay, else
    ``(None, (opp, rl, game, cands, ranked))``: the units as the live sim
    holds them (``test_princess_unmoved._sim_lists`` / ``_as_in_the_sim``:
    jump jets matched to Java's MP, Java's weapon readiness, the weapons of a
    destroyed location destroyed), her candidate paths and the ones she
    ranks. Her long-range list (not Engaged) is ``test_princess_longrange``'s."""
    tc, th, tu = _helpers()
    if d["opp"]["mp_used"] > 0:
        return "her unit already moved", None
    if d["stale"]:
        return "stale list", None
    if th._skip(d):
        return "fell (stored state is after her move)", None
    if d["java"]["behavior"] != "Engaged":
        return "not Engaged", None
    opp, rl, cands, ranked = _rebuilt(d)
    if tc._mp(opp) != tc._java_mp(d):
        return "MP not Java's", None
    return None, (opp, rl, tc._game(d["unit"], d["board"]), cands, ranked)


def _rebuilt(d: dict):
    """``(opp, rl, cands, ranked)`` of a stored decision (no filter): the
    units rebuilt from their records, seated at the elevation the live game
    holds them at (``reconstruct.seat_as_live``), as the live sim holds them
    (``_as_in_the_sim``, ``_arms_blown_off``), her candidates and her ranked
    list. ``tests/test_princess_scorer_inputs.py`` runs it on the sim's own
    state dumps."""
    _tc, _th, tu = _helpers()
    opp, rl, cands, ranked = tu._sim_lists(d, seat=True)
    tu._as_in_the_sim(d, opp, rl)
    _arms_blown_off(d, opp, rl)
    return opp, rl, cands, ranked


def _arms_blown_off(d: dict, opp, rl) -> None:
    """Arms lost with their side torso, blown off as in Java
    (``reconstruct.arms_lost_with_torso``; T-213's punch / club guess)."""
    from tests.sim_validation.reconstruct import arms_lost_with_torso
    arms_lost_with_torso(opp, d["opp"])
    arms_lost_with_torso(rl, d["rl"])


def _context(d, opp, rl, g):
    """``(enemy moved, her view, the enemy's view, its potential end
    positions, their hexes)``, as ``Game._princess_context`` gives them
    (``scorer_inputs``)."""
    return scorer_inputs(opp, rl, g.board, _subset(d) == "moved")


def scorer_inputs(opp, rl, board, moved: bool, sprint: bool = False) -> tuple:
    """What the live game hands her scorer (``Game._opponent_moves``): the
    views ``obs_with_elevation`` builds of both units, and, for an unmoved
    enemy, its end states (``candidate_end_states``, as
    ``Game._princess_context``, with the game's TacOps *sprint* option) and
    their hexes. Pinned to the live game's own inputs by
    ``tests/test_princess_scorer_inputs.py``."""
    ends = None if moved else candidate_end_states(rl, board, [opp], sprint=sprint)
    hexes = set() if moved else {(x, y) for x, y, _ in ends}
    return moved, obs_with_elevation(opp, board), obs_with_elevation(rl, board), ends, hexes


def _anchor(d: dict):
    return tuple(d["anchor"]) if d.get("anchor") else None


def _sim_parts(d, opp, rl, g, moves: list[dict], defend: bool) -> list[dict]:
    """The sim's terms of *moves*, scored as ``princess._order_keys`` scores
    them (one physical context, area, memo and hazard context per decision)
    on the herding anchor Java logged, under the posture *defend*."""
    moved, uo, eo, ends, hexes = _context(d, opp, rl, g)
    phys = physical_context(uo, eo, g.board, moved, ends)
    area = None if moved else ConvexBoardArea.of_potential_locations(hexes, g.board)
    cache = {"bias": princess._armor_bias(uo), "mine": {}, "theirs": {}}
    hctx = hazard_context(uo, g.board)
    out = []
    for m in moves:
        parts: dict = {}
        princess.score_move_parts(m, uo, eo, g.board, g.board_hexes, g.los_table, moved, _anchor(d),
                                  hexes, ends, phys, area, cache, path_hazard(m, hctx), parts=parts,
                                  defend=defend)
        out.append(parts)
    return out


@lru_cache(maxsize=None)
def _paired(name: str):
    """Per compared decision ``(d, subset, [(Java's values, the sim's, the
    path)])`` over its kept paths that are sim candidates; and the filter
    counts, her pick and the posture comparison."""
    meta, decs = _fixture(name)
    fields = [f for f in meta["fields"] if f not in NOT_COMPARED]
    out, drop, choice, posture = [], Counter(), Counter(), Counter()
    for d in decs:
        why, rep = _replay(d)
        if why:
            drop[why] += 1
            continue
        opp, rl, g, cands, ranked = rep
        obs = princess_view(opp)
        # the paths she ranks as the game scores them (``validate_paths``
        # refills the success-probability cache with the paths that reach its
        # check), then the other candidates (as the terrain module)
        by_key: dict[int, dict] = {}
        for m in list(ranked) + list(cands):
            by_key.setdefault(ps.sim_path_key(m, opp, obs), m)
        rows = [(j, r) for j, r in enumerate(d["ranked"]) if r[1] in by_key]
        drop["Java path not a sim candidate"] += len(d["ranked"]) - len(rows)
        if not rows:
            drop["no kept path a sim candidate"] += 1
            continue
        drop["compared"] += 1
        defend = _sim_posture(d, name) == DEFEND
        parts = _sim_parts(d, opp, rl, g, [by_key[r[1]] for _, r in rows], defend)
        paths = []
        for (j, r), p in zip(rows, parts):
            java = {f: d["terms"][f][j] for f in fields}
            java["utility"] = r[2]
            sim = {f: p.get(f, SIM_ABSENT.get(f)) for f in java}
            paths.append((java, sim, ps.unpack_path(r[1])))
        out.append((d, _subset(d), paths))
        # her pick: Java's chosen path among the sim's best under its keys
        # (rank, hexes moved, expected damage; the tie-break is T-335's)
        moved, uo, eo, ends, hexes = _context(d, opp, rl, g)
        keys = princess._order_keys(ranked, uo, eo, g.board, g.board_hexes, g.los_table, moved,
                                    _anchor(d), hexes, ends, defend=defend)
        best = max(keys)
        tops = {ps.sim_path_key(m, opp, obs) for m, k in zip(ranked, keys) if k == best}
        choice["same" if d["java"]["best"] in tops else "other"] += 1
        posture["same" if d["posture"]["posture"] == _sim_posture(d, name) else "other"] += 1
    return out, drop, choice, posture


@lru_cache(maxsize=None)
def _measure(name: str):
    """Per (field, subset): decisions / paths compared and mismatching, the
    mismatching decisions, the first mismatch."""
    res: dict = {}
    for d, sub, paths in _paired(name)[0]:
        for f in paths[0][0]:
            rec = res.setdefault((f, sub), {"decisions": 0, "paths": 0, "bad_decisions": 0,
                                            "bad_paths": 0, "bad": set(), "first": None})
            rec["decisions"] += 1
            bad = 0
            for java, sim, path in paths:
                rec["paths"] += 1
                if sim[f] != java[f]:
                    bad += 1
                    if rec["first"] is None:
                        rec["first"] = (_ident(d), path, java[f], sim[f])
            rec["bad_paths"] += bad
            if bad:
                rec["bad_decisions"] += 1
                rec["bad"].add(_ident(d))
    return res


def _check(rec: dict, status, what: str) -> None:
    assert rec["decisions"] > 0, f"{what}: nothing compared"
    if status == MATCHES:
        assert rec["bad_decisions"] == 0, (
            f"{what}: {rec['bad_decisions']} of {rec['decisions']} decisions mismatch "
            f"({rec['bad_paths']} paths); first (decision, path, Java, sim): {rec['first']}")
    elif isinstance(status, Known):
        tid, known = status
        assert rec["bad"] == known, (
            f"{what}: mismatches on {sorted(rec['bad'])}, accepted ({tid}) on {sorted(known)}; "
            f"first (decision, path, Java, sim): {rec['first']}")
    else:
        assert isinstance(status, Pending), (what, status)
        assert rec["bad_decisions"] > 0, (
            f"{what} now matches Java on all {rec['decisions']} decisions: move it to MATCHES")
        print(f"{what}: PENDING{tuple(status)}: {rec['bad_decisions']} of {rec['decisions']} decisions, "
              f"{rec['bad_paths']} of {rec['paths']} paths mismatch")


def _pending_or_matches(counts: Counter, status, what: str) -> None:
    n = sum(counts.values())
    if status == MATCHES:
        assert counts["other"] == 0, f"{what}: {counts['other']} of {n} decisions differ"
    else:
        assert counts["other"] > 0, f"{what} now agrees on all {n} decisions: move it to MATCHES"
        print(f"{what}: PENDING{tuple(status)}: {counts['other']} of {n} decisions differ")


@pytest.mark.parametrize("name,field,subset", [(n, f, s) for n in FIXTURES for (f, s) in STATUS])
def test_term(name, field, subset):
    """One term (or input) of her score on one subset, against Java: exact
    where ``MATCHES``, exact but on named decisions where ``KNOWN``, still
    off where ``PENDING``."""
    _check(_measure(name)[(field, subset)], STATUS[(field, subset)], f"{name}:{field}[{subset}]")


def test_divided_line_decisions(monkeypatch):
    """The stored Java decisions that exercise her line on a divided line
    (``princess.standing_table``: Java's side, ``LosEffects.losDivided``): the
    three named decisions are compared and exact on every kept path, and with
    the table's either side (the reading before 2026-12-17) each has a kept
    path whose utility is off Java's -- these records are what pins the port."""
    named = _DIVIDED_MINE | _DIVIDED_THEIRS
    found = {_ident(d): (d, paths) for d, _sub, paths in _paired("open")[0] if _ident(d) in named}
    assert set(found) == named
    for ident, (d, paths) in found.items():
        assert all(sim["utility"] == java["utility"] for java, sim, _p in paths), ident
    monkeypatch.setattr(princess, "standing_table", lambda t: getattr(t, "table", t))
    for ident, (d, paths) in found.items():
        _why, (opp, rl, g, cands, ranked) = _replay(d)
        obs = princess_view(opp)
        by_key: dict[int, dict] = {}
        for m in list(ranked) + list(cands):
            by_key.setdefault(ps.sim_path_key(m, opp, obs), m)
        rows = [r for r in d["ranked"] if r[1] in by_key]
        parts = _sim_parts(d, opp, rl, g, [by_key[r[1]] for r in rows], _sim_posture(d, "open") == DEFEND)
        assert any(p["utility"] != r[2] for r, p in zip(rows, parts)), ident


@pytest.mark.parametrize("name", list(FIXTURES))
class TestDecisions:
    def test_every_field_has_a_status(self, name):
        meta, _ = _fixture(name)
        fields = [f for f in meta["fields"] if f not in NOT_COMPARED] + ["utility"]
        assert {(f, s) for f in fields for s in SUBSETS} == set(STATUS)
        assert set(_measure(name)) == set(STATUS)

    def test_filter(self, name):
        """What the replay compares, and what it leaves out by reason."""
        assert dict(_paired(name)[1]) == FILTER[name]

    def test_choice(self, name):
        """Java's pick is among the sim's best paths (up to the tie-break,
        T-335): only once every term of her score is in."""
        _pending_or_matches(_paired(name)[2], CHOICE[name], f"{name}: her pick")

    def test_posture(self, name):
        """The combat posture per compared decision: the sim's resolver
        replayed over the game (``_sim_posture``) against Java's."""
        _pending_or_matches(_paired(name)[3], POSTURE[name], f"{name}: posture")

    def test_posture_record(self, name):
        """The stored posture inputs are what ``PostureResolver`` reads: the
        round's entry of its history is the mean distance from the stored
        centroid of her force to the stored enemy positions (her decisions
        resolve the round, 1 vs 1), the window keeps the last three rounds
        before it, and the posture is the resolver's last answer."""
        g = _helpers()[0]._game
        n = Counter()
        for d in _fixture(name)[1]:
            p = d["posture"]
            hist = dict(p["hist"])
            assert p["last"] == f"{d['round']}:{p['posture']}", _ident(d)
            assert all(d["round"] - 3 <= r <= d["round"] for r in hist), _ident(d)
            if p["centroid"] is None or not p["enemies"]:
                n["no reading"] += 1
                continue
            board = g(d["unit"], d["board"]).board
            cx, cy = p["centroid"]
            mean = sum(board.hex_distance(cx, cy, x, y) for x, y in p["enemies"]) / len(p["enemies"])
            assert hist[d["round"]] == mean, _ident(d)
            n[p["posture"]] += 1
        assert n == POSTURE_RECORDS[name]

    def test_enemy_potential_end_positions(self, name):
        """The unmoved enemy's potential end positions (Java's
        ``PathEnumerator.getUnitPotentialLocations``, read by the unmoved
        estimate's area and the flank kick) against the sim's
        (``princess_paths.candidate_paths`` of the RL unit, as
        ``Game._princess_context``): T-336's facing-5 change included."""
        n = Counter()
        for d, sub, _paths in _paired(name)[0]:
            if sub != "unmoved":
                continue
            assert d["enemy_ends"] is not None, _ident(d)
            _why, (opp, rl, g, _c, _r) = _replay(d)
            ends = _context(d, opp, rl, g)[3]
            if ends == d["enemy_ends"]:
                n["same"] += 1
            else:
                n["other"] += 1
                assert _ident(d) in ENEMY_ENDS_OFF[name], _ident(d)
                assert d["enemy_ends"] < ends, _ident(d)      # the sim's extra, nothing missing
        assert n == ENEMY_ENDS[name]


@pytest.mark.parametrize("name", list(FIXTURES))
class TestOnlyTheAuditedCauses:
    """Where a pending term mismatches today, the audit's cause is active on
    that path; everywhere else it is Java's. These hold before and after each
    port (a ported term mismatches nowhere), so they pin the rest of each
    term while its port is pending."""

    def _paths(self, name, subset=None):
        for d, sub, paths in _paired(name)[0]:
            if subset is None or sub == subset:
                for java, sim, path in paths:
                    yield d, java, sim, path

    def test_aggression_only_under_defend_in_contact(self, name):
        """T-330: aggression is 0 under DEFEND while her current distance to
        the enemy is at most 15 (``calculateAggressionMod``)."""
        for d, java, sim, path in self._paths(name):
            if sim["aggressionMod"] != java["aggressionMod"]:
                assert java["combatPosture"] == 1.0 and java["rlCurDist"] <= 15, (_ident(d), path)
                assert java["aggressionMod"] == 0.0, (_ident(d), path)

    def test_facing_only_when_squaring_up(self, name):
        """T-214: the facing term differs only where she squares up on the
        closest enemy (closing incentive > 0, melee > 0)."""
        for d, java, sim, path in self._paths(name):
            if sim["facingMod"] != java["facingMod"]:
                assert java["rlSquareUp"] == 1.0, (_ident(d), path)
            assert (java["rlSquareUp"] == 1.0) == (java["closeRangeIncentive"] > 0 and java["rlMelee"] > 0)

    def test_closing_incentive_is_premium_times_proximity(self, name):
        """T-214's inputs: Java's closing incentive is its premium times its
        proximity wherever both are positive, 0 elsewhere."""
        for d, java, sim, path in self._paths(name):
            p, q = java["rlClosePremium"], java["rlCloseProximity"]
            want = p * q if p is not None and p > 0 else 0.0
            assert java["closeRangeIncentive"] == want, (_ident(d), path)

    def test_unmoved_estimates_up_to_the_discounts(self, name):
        """T-332: on an unmoved enemy the sim's own fire estimate times Java's
        movement discount, and the enemy's times Java's terrain discount, are
        Java's bit for bit (the rest of ``evaluateUnmovedEnemy`` is in)."""
        for d, java, sim, path in self._paths(name, "unmoved"):
            for f, disc in (("myAttackFiring", "rlMoveDiscount"), ("rlEnemyFire", "rlTerrainDiscount")):
                if sim[f] != java[f]:
                    assert sim[f] * java[disc] == java[f], (_ident(d), path, f)

    def test_physical_terms_only_in_contact(self, name):
        """T-213: the physical terms of a moved enemy differ only on paths
        that end adjacent to it."""
        for d, java, sim, path in self._paths(name, "moved"):
            for f in ("myAttackPhysical", "rlEnemyPhys"):
                if sim[f] != java[f]:
                    assert java["closestEnemyDistance"] <= 1, (_ident(d), path, f)

    def test_hold_credit_only_standing_still(self, name):
        """T-331: Java credits holding only on paths that move no hex."""
        for d, java, sim, path in self._paths(name):
            if java["positionHoldMod"] != 0:
                assert path["hexes"] == 0, (_ident(d), path)


# The audited causes and the fields each owns (``docs/experiments/2026-12-16-princess-rank-term-set.md``
# "Separability"): a pending cause is active on a decision where one of its
# fields mismatches on a kept path; a ported cause, which mismatches nowhere,
# where Java's own value (on the decision's subset) shows it acting.
CAUSE_FIELDS: dict[str, tuple] = {}
CAUSE_SUBSET: dict[str, str] = {}
PORTED = {
    # the closing incentive acts (and square-up needs it > 0)
    "T-214": lambda java, sub: java["closeRangeIncentive"] != 0,
    # an unmoved-enemy discount below 1 on an estimate that is not 0
    "T-332": lambda java, sub: sub == "unmoved" and (
        (java["rlMoveDiscount"] != 1.0 and java["myAttackFiring"] != 0)
        or (java["rlTerrainDiscount"] != 1.0 and java["rlEnemyFire"] != 0)),
    # a physical term on a moved enemy: her best attack or its threat is not 0
    "T-213": lambda java, sub: sub == "moved" and (
        java["myAttackPhysical"] != 0 or java["rlEnemyPhys"] != 0),
    # DEFEND with her current distance in contact: the aggression term is 0
    "T-330": lambda java, sub: java["combatPosture"] == 1.0 and java["rlCurDist"] <= 15,
    # a hold credit (a zero-hex path in contact with a positive exchange)
    "T-331": lambda java, sub: java["positionHoldMod"] != 0,
}
# Active cause sets per compared decision (the entry's separability table)
CAUSE_SETS = {"open": Counter({
    ("T-214", "T-330", "T-332"): 186, ("T-214", "T-332"): 150, ("T-214",): 141, ("T-214", "T-330"): 99,
    ("T-213", "T-214"): 84, ("T-213", "T-214", "T-330"): 73, ("T-214", "T-331", "T-332"): 20,
    ("T-214", "T-330", "T-331", "T-332"): 14, (): 13, ("T-213", "T-214", "T-331"): 13,
    ("T-214", "T-331"): 12, ("T-332",): 9, ("T-213", "T-214", "T-330", "T-331"): 8,
    ("T-213", "T-330"): 5, ("T-330", "T-332"): 5, ("T-214", "T-330", "T-331"): 4, ("T-213", "T-331"): 4,
    ("T-330",): 4, ("T-331",): 2, ("T-213",): 2, ("T-330", "T-331"): 1})}
# Accepted gaps of single-port fixtures. (BattleForce 2 Locust seed 0 round
# 2, the unmoved RL unit's end positions at the bridge (2,6) and beside it
# that Java's lack, former T-410, is exact: the RL unit's runs onto the deck
# off its exits are illegal, T-601.)
# BattleForce 2 Preta seed 3 round 14 at the road hex (4,5): the sim scores a
# piloting roll on paths whose Java successProbability is 1.0 (TODO.md T-471).
# The other five decisions once pinned here (Preta seed 2 round 5, seed 3
# rounds 12, 13, 15, 16) were the replay's: its probability cache seeded from
# the raw candidates, not from the validated paths first as the game does
# (``_paired``); with the game's order they are exact
_BF2_ROAD_MOVED = {("BattleForce", "Preta", 3, 14, 0)}
TERM_KNOWN = {**{("bf2", f, "moved"): KNOWN("T-471", _BF2_ROAD_MOVED)
                 for f in ("successProbability", "fallMod")}}
# Decisions whose every active cause is ported: utility exact on every kept path
UTILITY_EXACT = {"open": 849}     # 846 before the divided-line port (+3)


def _causes(sub: str, paths, ident=None) -> tuple:
    out = set()
    # an accepted gap (``KNOWN``) of a field on this decision is a cause of
    # its own: its utility stays off while the to-do is open
    for (f, s), st in STATUS.items():
        if (isinstance(st, Known) and s == sub and ident in st[1]
                and any(sim[f] != java[f] for java, sim, _p in paths)):
            out.add(st[0])
    for java, sim, _path in paths:
        out.update(tid for tid, acts in PORTED.items() if acts(java, sub))
        for tid, fields in CAUSE_FIELDS.items():
            if CAUSE_SUBSET.get(tid, sub) == sub and any(sim[f] != java[f] for f in fields):
                out.add(tid)
    return tuple(sorted(out))


@pytest.mark.parametrize("name", list(FIXTURES))
def test_utility_by_cause_set(name):
    """Her utility, decision by decision: exact (``==`` on every kept path)
    where every active cause is ported, off wherever one is still pending. A
    porter adds the ported cause to ``PORTED`` (with the Java value that shows
    it acting), drops it from ``CAUSE_FIELDS`` and re-pins the counts."""
    sets, exact = Counter(), 0
    for d, sub, paths in _paired(name)[0]:
        c = _causes(sub, paths, _ident(d))
        sets[c] += 1
        same = all(sim["utility"] == java["utility"] for java, sim, _p in paths)
        if set(c) <= set(PORTED):
            first = next(((p, j["utility"], s["utility"]) for j, s, p in paths
                          if s["utility"] != j["utility"]), None)
            assert same, (_ident(d), c, first)
            exact += 1
        else:
            assert not same, (f"{_ident(d)} {c}: utility exact with a pending cause; "
                              "its audited field set is incomplete")
    assert sets == CAUSE_SETS[name]
    assert exact == UTILITY_EXACT[name]


@pytest.mark.parametrize("name,field,subset", [(n, f, s) for n, (_p, fields) in TERM_FIXTURES.items()
                                               for f in fields for s in SUBSETS])
def test_ported_term(name, field, subset):
    """A ported term on a fixture that pins only its port's fields: exact
    (``==``) on every kept path of every compared decision, but where
    ``TERM_KNOWN`` names an accepted gap."""
    _check(_measure(name)[(field, subset)], TERM_KNOWN.get((name, field, subset), MATCHES),
           f"{name}:{field}[{subset}]")


@pytest.mark.parametrize("name", list(FIXTURES) + list(TERM_FIXTURES))
def test_posture_replay(name):
    """T-330's game state on every stored decision, replayed or not: the
    sim's resolver replayed over each game (``_replayed_postures``) holds
    Java's closing-window history and last answer (round and posture) after
    each decision, and the sim's centroid of her units is Java's."""
    rep = _replayed_postures(name)
    n = Counter()
    for d in _fixture(name)[1]:
        p, res = d["posture"], rep[_ident(d)]
        if p["centroid"] is not None:
            assert centroid([tuple(c) for c in p["own"]]) == tuple(p["centroid"]), _ident(d)
        assert res.history == dict(p["hist"]), (_ident(d), res, p)
        assert f"{res.resolved_round}:{res.posture}" == p["last"], (_ident(d), res, p)
        assert res.posture == p["posture"], (_ident(d), res, p)
        n[res.posture] += 1
    assert n == POSTURE_REPLAYED[name]


@pytest.mark.parametrize("name", list(TERM_FIXTURES))
def test_ported_term_filter(name):
    """What the replay of a single-port fixture compares, and why the rest
    is left out."""
    assert dict(_paired(name)[1]) == FILTER[name]


def test_report(capsys):
    """The table of the entry: per field and subset, decisions and paths
    compared and mismatching (``pytest -s`` prints it)."""
    with capsys.disabled():
        for name in FIXTURES:
            res = _measure(name)
            print(f"\n{name}: {dict(_paired(name)[1])}")
            for (f, s), r in sorted(res.items()):
                st = STATUS[(f, s)]
                tag = st if isinstance(st, str) else ("KNOWN " + st[0]) if isinstance(st, Known) \
                    else "PENDING " + ",".join(st)
                print(f"  {f:22s} {s:8s} {r['bad_decisions']:4d}/{r['decisions']:<4d} decisions "
                      f"{r['bad_paths']:6d}/{r['paths']:<6d} paths  {tag}")
