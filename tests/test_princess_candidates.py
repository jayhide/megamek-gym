"""Princess's candidate paths (``sim/princess_paths.py``) against the real Princess.

Java's Princess ranks the paths of her own enumerator (``PathEnumerator``:
one path per pathfinder node, the longest; jumps; a prone unit's turns) that
pass ``PathRanker.validatePaths`` (weapon range, building collapse, fall
tolerance 0.75), not the RL bridge's legal-move list. The fixture
(``tests/data/princess_path_states.json.gz``, written by
``tools/validation/princess_path_states.py`` with the bridge's
``rl.debug.paths`` dump) holds, per real-Princess move decision, the units,
the list she handed to her ranker, which of its paths she ranked, and the
first 20 ranked paths with their rank.

``TestAgainstJava`` pins the sim's lists on it: set equality of (end hex,
facing, MP, hexes moved, movement type, jumping, prone) per decision, exact
on the two boards without water, bridges or buildings; the exceptions are
exact sets with their cause. The rest needs no fixture.
"""
from __future__ import annotations

import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "validation"))

import princess_path_states as ps  # noqa: E402

from megamek_gym.sim.princess_physical import princess_view
from megamek_gym.sim import princess  # noqa: E402
from megamek_gym.sim import princess_paths as pp  # noqa: E402
from megamek_gym.sim.game import Game  # noqa: E402
from megamek_gym.sim.movement import (  # noqa: E402
    _java_pq_pop, _java_pq_push, enumerate_moves,
)
from megamek_gym.sim.unit import UNIT_TEMPLATES, Location, Unit  # noqa: E402

FIXTURE = Path(__file__).parent / "data" / "princess_path_states.json.gz"
WOODLAND = "Map Set 6/16x17 Woodland"
DESERT = "Map Set 3/16x17 Desert Mountain 2"
BATTLEFORCE = "Map Set 6/16x17 BattleForce 2"
DOWNTOWN = "Map Set 6/16x17 City (Downtown)"
OPEN_BOARDS = (WOODLAND, DESERT)


@lru_cache(maxsize=None)
def _game(unit: str, board: str) -> Game:
    import warnings
    from megamek_gym.config import MegaMekConfig
    from megamek_gym.sim.env import MegaMekSimEnv
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        b = MegaMekSimEnv._load_board(MegaMekConfig(board=board, backend="sim",
                                                    megamek_dir="../megamek"))
    g = Game(rl_unit_name=unit, opponent_unit_names=unit, board=b)
    g.reset(seed=0)
    return g


@lru_cache(maxsize=1)
def _fixture():
    return ps.load_fixture(FIXTURE)


_SHORT = {WOODLAND: "Woodland", DESERT: "Desert", BATTLEFORCE: "BattleForce", DOWNTOWN: "Downtown"}


def _ident(d: dict) -> tuple:
    return (_SHORT[d["board"]], d["unit"].split()[0], d["seed"], d["round"], d["k"])


def _units(d: dict, seat=None):
    """The stored units rebuilt; *seat* a board: re-seated at the elevation
    the live game holds them at (``reconstruct.seat_as_live``)."""
    from tests.sim_validation.reconstruct import _JAVA_MOVED_TO_PYTHON, reconstruct_unit, seat_as_live
    opp = reconstruct_unit(d["opp"], d["unit"])
    rl = reconstruct_unit(d["rl"], d["unit"])
    if seat is not None:
        seat_as_live(opp, seat)
        seat_as_live(rl, seat)
    ps.impose_readiness(rl, d["rl"])          # Java's readiness, where recorded (T-206)
    rl.mp_used = d["rl"]["mp_used"]
    rl.moved_hexes = d["rl"]["delta_distance"]
    rl.movement_type = _JAVA_MOVED_TO_PYTHON.get(d["rl"]["moved"], "none")
    return opp, rl


def _sim_lists(d: dict, fresh: bool = False):
    """(her unit, the RL unit, the sim's candidate paths, the paths it ranks)
    for a stored decision, as ``Game._opponent_moves`` builds them. *fresh*:
    her paths found around the RL unit's hex as it is (no kept list)."""
    g = _game(d["unit"], d["board"])
    opp, rl = _units(d)
    was = tuple(d["rl_was"]) if d["rl_moved"] and not fresh else None
    cands = pp.candidate_paths(opp, g.board, [rl], enemy_was=was)
    # the sim's own maximum weapon range (test_max_weapon_range_is_javas)
    ranked = pp.validate_paths(cands, opp, g.board, (rl.x, rl.y),
                               others={(rl.x, rl.y): rl.template.tonnage}) or cands
    return opp, rl, cands, ranked


def _keys(moves, opp) -> set[int]:
    obs = princess_view(opp)
    return {ps.sim_path_key(m, opp, obs) for m in moves}


def _java_sets(d: dict, rl) -> tuple[set[int], set[int], set[int]]:
    """Java's legal paths, the ones she ranked, and the paths that end on the
    RL unit's hex (taken out of both: see ``RoundPaths.after_enemy_move``)."""
    on_enemy = {v for v in d["paths"] if (v & 31, v >> 5 & 31) == (rl.x, rl.y)}
    legal = {v for v in d["paths"] if v >> 28 & 1} - on_enemy
    ranked = {d["paths"][i] for i in d["valid"]} - on_enemy
    return legal, ranked, on_enemy


def _mp(opp) -> tuple[int, int, int]:
    return (opp.walk_mp, opp.run_mp, opp.jump_mp)


def _java_mp(d) -> tuple[int, int, int]:
    return (d["java"]["wmp"], d["java"]["rmp"], d["java"]["jmp"])


@lru_cache(maxsize=1)
def _classified():
    """Every fixture decision with what the sim makes of it."""
    meta, decs = _fixture()
    out = []
    for d in decs:
        rec = {"d": d, "id": _ident(d), "skip": None}
        if d["opp"]["mp_used"] > 0:
            rec["skip"] = "partial"
        elif d["stale"]:
            rec["skip"] = "stale"
        else:
            opp, rl, cands, ranked = _sim_lists(d)
            if _mp(opp) != _java_mp(d):
                rec["skip"] = "mp"
                rec["mp"] = (_mp(opp), _java_mp(d))
            else:
                legal, jranked, on_enemy = _java_sets(d, rl)
                rec.update(opp=opp, rl=rl, cands=cands, ranked=ranked, legal=legal,
                           jranked=jranked, on_enemy=on_enemy,
                           enum_equal=_keys(cands, opp) == legal,
                           ranked_equal=_keys(ranked, opp) == jranked)
        out.append(rec)
    return out


def _tie_case(rec: dict) -> bool | None:
    """On a decision whose ranked set is Java's: None unless the two rankers
    agree on which paths tie for the best rank (Java's whole tie is among the
    stored first paths); else whether Java's pick is first under the sim's
    remaining keys (hexes moved, expected damage)."""
    d, opp, rl, ranked = rec["d"], rec["opp"], rec["rl"], rec["ranked"]
    g = _game(d["unit"], d["board"])
    as_moved = d["rl_moved"] or d["rl_immobile"]
    reach, ends = set(), None
    if not as_moved:
        # the RL unit's potential end positions (Game._princess_context)
        rl_moves = pp.candidate_paths(rl, g.board, [opp])
        reach = {(m["dest_x"], m["dest_y"]) for m in rl_moves}
        ends = {(m["dest_x"], m["dest_y"], m["facing"]) for m in rl_moves}
    obs = princess_view(opp)
    keys = princess._order_keys(ranked, obs, princess_view(rl), g.board, g.board_hexes,
                                g.los_table, as_moved, None, reach, ends)
    packed = [ps.sim_path_key(m, opp, obs) for m in ranked]
    best = max(k[0] for k in keys)
    sim_tie = {v for v, k in zip(packed, keys) if k[0] == best}
    top = d["top"]
    java_tie = {t[0] for t in top if t[1] == top[0][1]}
    if not any(t[1] < top[0][1] for t in top) or sim_tie != java_tie:
        return None
    pick = keys[packed.index(d["java"]["best"])]
    return all(k[1:] <= pick[1:] for v, k in zip(packed, keys) if v in sim_tie)


def _pick_cases() -> tuple[dict, list]:
    """``test_java_pick_is_first_under_the_sim_keys``'s comparison: per board
    the decisions compared (ranked set Java's, both rankers' best-rank tie
    the same), and the ones whose Java pick is not first under the sim's
    remaining keys."""
    n, bad = Counter(), []
    for r in _classified():
        d = r["d"]
        if (r["skip"] or d["other"] or d["java"]["behavior"] == "MoveToContact"
                or not r["ranked_equal"]):
            continue
        res = _tie_case(r)
        if res is None:
            continue
        n[r["id"][0]] += 1
        if not res:
            bad.append(r["id"])
    return dict(n), bad


# _pick_cases: decisions compared per board (the pre-merge rules), and under
# each merged rule alone (decisions compared, picks not first): each switch's
# rank term changes which decisions' best-rank ties are Java's (the picks
# stay first under the remaining keys)
PICK_FIRST = {"Woodland": 219, "Desert": 157, "Downtown": 34, "BattleForce": 25}
PICK_MERGED = {
    "closing": ({"Woodland": 91, "Desert": 53, "Downtown": 21, "BattleForce": 12}, 0),
    "unmoved": ({"Woodland": 182, "Desert": 105, "Downtown": 23, "BattleForce": 22}, 0),
    "physical": ({"Woodland": 173, "Desert": 151, "Downtown": 31, "BattleForce": 19}, 0),
    "hold": ({"Woodland": 220, "Desert": 155, "Downtown": 35, "BattleForce": 24}, 0),
}


def _merged_pick_cases() -> tuple[dict, int]:
    n, bad = _pick_cases()
    return n, len(bad)


@pytest.fixture
def _pre_merge_closing(monkeypatch):
    """Pre-merge Java records (T-208): Princess ranked them without the
    closing incentive and its square-up facing (T-214) and the unmoved-enemy
    discounts (T-332;
    ``tests/sim_validation/pre_merge.py``, T-350) until re-collected; the
    merged rule's difference: ``test_the_merged_closing_rule_differs``."""
    from tests.sim_validation.pre_merge import pre_merge_rules
    pre_merge_rules(monkeypatch, cover=False, jump_water=False, unmoved=True)


@pytest.mark.usefixtures("_pre_merge_closing")
class TestAgainstJava:
    """The sim's lists on real-Princess decisions (Java games, megamek
    ``f7057d5b41``: 8 games per unit on Woodland, 6 on Desert Mountain 2 for
    three units, 3 each on BattleForce 2 and City (Downtown) for two)."""

    def test_the_merged_closing_rule_differs(self, monkeypatch):
        """Under the merged Java's closing incentive and square-up (T-214)
        the pre-merge records no longer replay as pinned: the ``closing``
        switch is load-bearing."""
        from tests.sim_validation.pre_merge import merged_closing
        merged_closing(monkeypatch)
        assert _merged_pick_cases() == PICK_MERGED["closing"]

    def test_the_merged_unmoved_rule_differs(self, monkeypatch):
        """Under the merged Java's unmoved-enemy discounts (T-332)
        the pre-merge records no longer replay as pinned: the ``unmoved``
        switch is load-bearing."""
        from tests.sim_validation.pre_merge import merged_unmoved
        merged_unmoved(monkeypatch)
        assert _merged_pick_cases() == PICK_MERGED["unmoved"]

    def test_the_merged_physical_rule_differs(self, monkeypatch):
        """Under the merged Java's physical path terms (T-213: best of kick /
        punches / club, the priced threat, no gate) the pre-merge records no
        longer replay as pinned: the ``physical`` switch is load-bearing."""
        from tests.sim_validation.pre_merge import merged_physical
        merged_physical(monkeypatch)
        assert _merged_pick_cases() == PICK_MERGED["physical"]

    def test_the_merged_hold_rule_differs(self, monkeypatch):
        """Under the merged Java's position-hold credit (T-331: a zero-hex
        path in contact earns its exchange) the pre-merge records no longer
        replay as pinned: the ``hold`` switch is load-bearing."""
        from tests.sim_validation.pre_merge import merged_hold
        merged_hold(monkeypatch)
        assert _merged_pick_cases() == PICK_MERGED["hold"]

    # Java's jump MP is below the sim's: a jump jet is hit, which the sim's
    # unit does not model (docs/sim-status.md). Not compared.
    JUMP_JETS_HIT = {
        ("Desert", "Jenner", 1, 5, 0), ("Desert", "Jenner", 1, 6, 0), ("Desert", "Jenner", 1, 7, 0),
        ("Desert", "Jenner", 1, 8, 0), ("Desert", "Jenner", 1, 9, 0),
        ("Woodland", "UrbanMech", 0, 8, 0), ("Woodland", "UrbanMech", 0, 9, 0),
    }

    # The sim holds jump paths Java does not, and nothing else differs: the
    # sim offers every facing of every hex in jump range (the RL list's jump
    # enumeration, a superset of Java's by design), Java the one path per hex
    # and facing its ShortestPathFinder keeps, and where the straight lines
    # are closed by height some hex / facing pairs are not reached. All on
    # Desert Mountain 2, the board with level-4 hexes. docs/TODO.md T-054, "Jump
    # destinations: Java's ShortestPathFinder representatives".
    SIM_ONLY_JUMPS = {
        ("Desert", "Jenner", 0, 5, 0), ("Desert", "Jenner", 1, 3, 0), ("Desert", "Jenner", 1, 4, 0),
        ("Desert", "Jenner", 2, 5, 0), ("Desert", "Jenner", 2, 18, 0),
    }

    def test_fixture(self):
        meta, decs = _fixture()
        assert meta["megamek_git"] == "f7057d5b41"
        assert Counter(_SHORT[d["board"]] for d in decs) == {
            "Woodland": 385, "Desert": 219, "Downtown": 80, "BattleForce": 43}
        assert {d["unit"].split()[0] for d in decs if d["board"] == WOODLAND} == {
            "Trebuchet", "Hunchback", "Preta", "Jenner", "Locust", "UrbanMech"}
        assert Counter(d["java"]["behavior"] for d in decs) == {
            "Engaged": 653, "MoveToContact": 52, "NoPathToDestination": 22}
        assert sum(bool(d["opp"]["prone"]) for d in decs) == 49

    def test_decisions_not_compared(self):
        """What is left out, and why: a second movement turn of the round (her
        MP are partly spent: the sim retries standing inside one move), a path
        list from an earlier state of hers (it does not replay from her hex:
        Java's path enumerator runs on its own thread and had not caught up),
        and units whose MP the sim does not reproduce (jump jets hit)."""
        skips = Counter(r["skip"] for r in _classified())
        assert skips == {None: 703, "partial": 11, "stale": 6, "mp": 7}
        mp = {r["id"]: r["mp"] for r in _classified() if r["skip"] == "mp"}
        assert set(mp) == self.JUMP_JETS_HIT
        assert all(s[:2] == j[:2] and s[2] > j[2] for s, j in mp.values())

    def test_max_weapon_range_is_javas(self):
        """``validRange`` reads her maximum weapon range: the sim's
        (``max_weapon_range``) is Java's (``Entity.getMaxWeaponRange``) in
        every compared decision, damaged units included."""
        recs = [r for r in _classified() if not r["skip"]]
        assert len(recs) == 703
        bad = [(r["id"], pp.max_weapon_range(r["opp"]), r["d"]["java"]["max_range"]) for r in recs
               if pp.max_weapon_range(r["opp"]) != r["d"]["java"]["max_range"]]
        assert not bad

    def test_candidate_paths_are_javas_on_open_boards(self):
        """Her enumerator's paths, exact: on Woodland and Desert Mountain 2 the
        sim's set equals Java's legal paths in every compared decision but the
        five with extra jump paths. Whatever she then does with them
        (``MoveToContact`` decisions included: the list is found before)."""
        n = Counter()
        diff = set()
        for r in _classified():
            if r["skip"] or r["d"]["board"] not in OPEN_BOARDS:
                continue
            n[r["id"][0]] += 1
            if not r["enum_equal"]:
                diff.add(r["id"])
                sim = _keys(r["cands"], r["opp"])
                assert not (r["legal"] - sim), r["id"]              # nothing of Java's is missing
                assert all(v >> 26 & 1 for v in sim - r["legal"]), r["id"]   # extra: jumps only
        assert n == {"Woodland": 376, "Desert": 208}
        assert diff == self.SIM_ONLY_JUMPS

    def test_ranked_paths_are_javas_on_open_boards(self):
        """``validatePaths`` on top: the paths she ranks, exact, wherever she
        ranked her enumerator's paths (not her long-range list)."""
        n = Counter()
        diff = set()
        for r in _classified():
            d = r["d"]
            if (r["skip"] or d["board"] not in OPEN_BOARDS or d["other"]
                    or d["java"]["behavior"] == "MoveToContact"):
                continue
            n[r["id"][0]] += 1
            if not r["ranked_equal"]:
                diff.add(r["id"])
        assert n == {"Woodland": 335, "Desert": 203}
        assert diff == self.SIM_ONLY_JUMPS

    def test_validation_removes_paths(self):
        """Negative control: without ``validate_paths`` the ranked set would be
        wrong in many of these decisions (her range rule and the 0.75 fall
        tolerance cut paths)."""
        cut = 0
        for r in _classified():
            if not r["skip"] and r["d"]["board"] == WOODLAND:
                cut += len(r["ranked"]) < len(r["cands"])
        assert cut == 117

    # Decisions whose Java list holds a path onto the RL unit's hex (all
    # three: kept lists, the hex reached at facing 5 only), and the one in
    # which Java's Princess chose it.
    ON_ENEMY_HEX = {("Woodland", "Hunchback", 6, 2, 0), ("Woodland", "Jenner", 2, 1, 0),
                    ("Woodland", "Trebuchet", 4, 4, 0)}
    ON_ENEMY_HEX_CHOSEN = {("Woodland", "Trebuchet", 4, 4, 0)}

    def test_path_onto_the_enemy_hex(self):
        """Java's list can hold a path that ends on the RL unit's hex: kept from
        before its move (``PathEnumerator.getEntitiesWithLocation`` reads
        facings 0-4, PathEnumerator.java:132, so an RL unit that ends where she
        reaches only at facing 5 does not get her paths found again), and
        ``validatePaths`` does not recheck stacking: she ranked it in all three
        decisions and chose it in one (Trebuchet, seed 4, round 4: run 8 MP
        onto (5,6)). The server then stops the move at its last legal step
        (``MovePathHandler.processMovement``: the end step is MOVE_ILLEGAL by
        the stacking violation, ``break`` at MovePathHandler.java:1512, before
        the position is updated). The sim leaves such paths out of her list
        (``RoundPaths.after_enemy_move``): not ported, docs/TODO.md T-056, "enemy-hex paths"."""
        on = {r["id"]: r for r in _classified() if r.get("on_enemy")}
        assert set(on) == self.ON_ENEMY_HEX
        ranked = {i for i, r in on.items()
                  if r["on_enemy"] & {r["d"]["paths"][k] for k in r["d"]["valid"]}}
        chosen = {i for i, r in on.items() if r["d"]["java"]["best"] in r["on_enemy"]}
        assert ranked == self.ON_ENEMY_HEX and chosen == self.ON_ENEMY_HEX_CHOSEN
        for i, r in on.items():
            assert all(v >> 10 & 7 == 5 for v in r["on_enemy"]), i        # facing 5 only
            assert r["d"]["rl_moved"] and not any(
                (m["dest_x"], m["dest_y"]) == (r["rl"].x, r["rl"].y) for m in r["cands"]), i

    # BattleForce 2: enumerations that differ, all at the bridge hex (2,6):
    # Java jumps onto it (every facing), the sim walks and runs over it
    # (PathEnumerator / adjustPathsForBridges not ported). In Jenner seed 2
    # round 7 Java also holds a walk path to (2,5) facing 0, the water hex
    # beside the bridge (5 MP, 1 hex), whose node the sim drops (its longest
    # path there runs into water beyond walk MP).
    BF2_ENUM = {("BattleForce", "Jenner", 0, 4, 0), ("BattleForce", "Jenner", 0, 5, 0),
                ("BattleForce", "Jenner", 0, 6, 0), ("BattleForce", "Jenner", 0, 7, 0),
                ("BattleForce", "Jenner", 1, 3, 0), ("BattleForce", "Jenner", 1, 4, 0),
                ("BattleForce", "Jenner", 2, 3, 0), ("BattleForce", "Jenner", 2, 7, 0),
                ("BattleForce", "Trebuchet", 2, 4, 0)}
    # BattleForce 2: ranked sets that differ: two of the bridge decisions
    # above. Until the skid rule (2026-11-28, movement.skid_checks) seven more
    # differed (Jenner seed 0 rounds 2 / 6 / 7, seed 1 round 2, seed 2 rounds
    # 2 / 6, Trebuchet seed 1 round 5): Java's success probability holds the
    # skid roll for running and turning on pavement (Entity.checkSkid, via
    # SharedUtility.getPSRList: SharedUtility.java:312), under her 0.75 for a
    # Jenner, and drops such run paths, with the walk paths that share their
    # cached end-state probability. With the roll in the sim's probability
    # those seven ranked sets are Java's.
    # The last two (Jenner seed 2 rounds 3 and 7) are Java's since the
    # deck-to-water rule (2026-12-01, movement._deck_water_steps: Java's
    # legality filter never queues a step off the deck into the water,
    # Entity.calcElevation + isElevationValid, MovePathLegalityFilter.java:79-80;
    # with those candidates out of the sim's queue too her ranked set is Java's).
    BF2_RANKED: set = set()
    # City (Downtown): Java's enumerator enters light buildings (CF 15) the
    # UrbanMech's weight would collapse, and validatePaths' collapse rule
    # drops them before ranking; the sim's search does not enter them. Java
    # holds paths the sim lacks, never the reverse. Since her search takes
    # Java's building steps (T-454, 2026-12-16) one decision fewer differs
    # (39 -> 38; (5, 10) 29 -> 28).
    DOWNTOWN_ENUM_HEXES = {(6, 11): 30, (5, 10): 28, (6, 13): 6, (6, 14): 4, (10, 16): 3,
                           (4, 8): 1, (4, 0): 1}

    def test_water_and_city_boards_are_not_exact(self):
        """BattleForce 2 (water, a bridge, the paved road) and City (Downtown):
        the same code, not Java's lists everywhere. Pinned by decision and
        cause (docs/sim-status.md "Princess's candidate paths"; docs/TODO.md)."""
        enum, ranked, n, n_ranked = {}, {}, Counter(), Counter()
        dt_hexes: Counter = Counter()
        for r in _classified():
            d = r["d"]
            if r["skip"] or d["board"] in OPEN_BOARDS:
                continue
            b = r["id"][0]
            n[b] += 1
            if not r["enum_equal"]:
                enum.setdefault(b, set()).add(r["id"])
                sim = _keys(r["cands"], r["opp"])
                if b == "Downtown":
                    assert not (sim - r["legal"]), r["id"]
                    dt_hexes.update({(v & 31, v >> 5 & 31) for v in r["legal"] - sim})
                else:
                    # Java's extra paths end on the bridge hex (or (2,5)); the
                    # sim's extra paths end on it or run over it
                    assert all((v & 31, v >> 5 & 31) in ((2, 6), (2, 5))
                               for v in r["legal"] - sim), r["id"]
                    by_key = {_keys([m], r["opp"]).pop(): m for m in r["cands"]}
                    assert all((v & 31, v >> 5 & 31) == (2, 6) or (2, 6) in by_key[v].get("path", ())
                               for v in sim - r["legal"]), r["id"]
            if not d["other"] and d["java"]["behavior"] != "MoveToContact":
                n_ranked[b] += 1
                if not r["ranked_equal"]:
                    ranked.setdefault(b, set()).add(r["id"])
        assert n == {"BattleForce": 39, "Downtown": 80}
        assert n_ranked == {"BattleForce": 35, "Downtown": 78}
        assert enum["BattleForce"] == self.BF2_ENUM                     # 30 / 39 equal
        assert len(enum["Downtown"]) == 38 and dt_hexes == self.DOWNTOWN_ENUM_HEXES
        assert ranked.get("BattleForce", set()) == self.BF2_RANKED      # 35 / 35 (33 until 2026-12-01)
        assert set(ranked) <= {"BattleForce"}                           # Downtown 78 / 78
        assert self.BF2_RANKED <= self.BF2_ENUM

    def test_move_to_contact_decisions_and_her_pick_among_unit_paths(self):
        """When no ranked path has expected damage Java's Princess re-ranks her
        long-range paths (``MoveToContact``: 7 % of these decisions, almost all
        of them with the RL unit yet to move). This fixture's lists are her
        unit paths; her long-range list is ported in ``princess_longrange``
        and pinned in ``tests/test_princess_longrange.py`` (2026-11-28; until
        then this test was named ``..._is_not_ported`` and the counts were the
        size of the gap). The counts: how many such decisions the fixture
        holds and how often Java's long-range pick is also a unit path."""
        mtc = [r for r in _classified() if r["d"]["java"]["behavior"] == "MoveToContact"]
        assert len(mtc) == 52
        assert sum(bool(r["d"]["other"]) for r in mtc) == 49       # she ranked another list
        assert sum(not r["d"]["rl_moved"] for r in mtc) == 46
        # Java's chosen (long-range) path among what the sim ranks instead: in
        # 41 of the 52 (end hex, facing, MP, hexes, movement type); the RL
        # legal-move list the sim ranked before 2026-11-26 held it in 47.
        in_ranked = in_legal = 0
        for r in mtc:
            d = r["d"]
            opp, rl, _cands, ranked = _sim_lists(d)
            g = _game(d["unit"], d["board"])
            in_ranked += d["java"]["best"] in _keys(ranked, opp)
            in_legal += d["java"]["best"] in _keys(enumerate_moves(opp, g.board, [rl]), opp)
        assert (in_ranked, in_legal) == (41, 47)

    def test_java_pick_is_first_under_the_sim_keys(self):
        """The choice, where the remaining score differences do not decide it:
        in every decision whose ranked set is Java's and in which the two
        rankers agree on the paths tied for the best rank, no tied path beats
        Java's pick on the sim's next keys (hexes moved, expected damage). The
        tie fixture's two keys-above cases and four fewer-hexes cases
        (``test_princess_tie_break.py``) were of this kind with the RL list."""
        n, bad = _pick_cases()
        assert bad == []
        # Re-pinned on the merged batch (skid rule + no jump from depth-2 water
        # + water cover + unmoved-enemy estimate, 2026-11-28): each branch
        # alone gave 172 / 91 / 20 / 20 (skid + deep water) and 219 / 157 /
        # 22 / 17 (unmoved-enemy estimate + facing term), 172 / 91 / 12 / 15
        # on master before them. The skid roll is in the path success
        # probability (the fall term of the rank); in UrbanMech seed 0 rounds
        # 16 and 36 the RL UrbanMech stands in the depth-2 (7, 8), and with its
        # jumps gone her estimate of where it can be is Java's; the
        # unmoved-enemy estimate and the facing term on Java's Coords.direction
        # make the rankers agree on the tie in more decisions (213 / 153 / 22 /
        # 17 on that branch before the facing term)
        # BattleForce 2 23 -> 25 with the deck-to-water rule (2026-12-01): the two
        # ranked sets above are Java's now
        assert n == PICK_FIRST


# ---------------------------------------------------------------------------
# The rules, without the fixture
# ---------------------------------------------------------------------------

def _unit(name="Trebuchet TBT-5S", x=8, y=10, facing=0, eid=2, owner=1) -> Unit:
    u = Unit(template=UNIT_TEMPLATES[name], entity_id=eid, owner=owner)
    u.x, u.y, u.facing = x, y, facing
    return u


def _board():
    return _game("Trebuchet TBT-5S", WOODLAND).board


class TestEnumeration:
    def test_one_path_per_node_and_pass(self):
        """``getLongestComputedPaths``: no two ground paths of a pass share end
        hex and facing, where the RL list holds a walk and a run path."""
        u, en = _unit(), _unit(x=8, y=2, facing=3, eid=1, owner=0)
        cands = pp.candidate_paths(u, _board(), [en])
        ground = [(m["bfs_pass"], m["dest_x"], m["dest_y"], m["facing"]) for m in cands]
        assert len(ground) == len(set(ground))
        legal = enumerate_moves(u, _board(), [en])
        both = Counter((m["bfs_pass"], m["dest_x"], m["dest_y"], m["facing"])
                       for m in legal if "bfs_pass" in m)
        assert max(both.values()) == 2 and len(legal) > len(cands)

    def test_the_longest_path_of_a_node(self):
        """Every candidate is also a legal move's end at at least the legal
        list's most hexes for that pass, end and facing: the last deque entry."""
        u, en = _unit(), _unit(x=8, y=2, facing=3, eid=1, owner=0)
        most = {}
        for m in enumerate_moves(u, _board(), [en]):
            k = (m.get("bfs_pass"), m["dest_x"], m["dest_y"], m["facing"])
            most[k] = max(most.get(k, 0), m["hexes_moved"])
        for m in pp.candidate_paths(u, _board(), [en]):
            k = (m["bfs_pass"], m["dest_x"], m["dest_y"], m["facing"])
            assert m["hexes_moved"] >= most.get(k, 0)

    def test_backward_pass_at_walk_mp(self):
        u = _unit()
        back = [m for m in pp.candidate_paths(u, _board(), None) if m["bfs_pass"] == "backward"]
        assert back and max(m["mp_used"] for m in back) <= u.walk_mp
        fwd = [m for m in pp.candidate_paths(u, _board(), None) if m["bfs_pass"] == "forward"]
        assert max(m["mp_used"] for m in fwd) == u.run_mp

    def test_standing_still_only_if_nothing_longer_returns(self):
        """The empty path is the start node's first deque entry: a candidate
        unless a path with more hexes comes back to her hex and facing. A
        Locust (run 12) on open ground has such a path, an UrbanMech (run 3)
        never has."""
        def stands(name, x, y):
            u = _unit(name, x=x, y=y)
            return any(m["mp_used"] == 0 for m in pp.candidate_paths(u, _board(), None))
        assert not stands("Locust LCT-1V", 8, 16)
        assert stands("Locust LCT-1V", 8, 10)           # no such path from this hex
        assert all(stands("UrbanMech UM-R60", x, 16) for x in range(0, 16, 3))

    def test_shutdown_and_destroyed(self):
        u = _unit()
        u.shutdown = True
        assert [m["mp_used"] for m in pp.candidate_paths(u, _board(), None)] == [0]
        u.destroyed = True
        assert pp.candidate_paths(u, _board(), None) == []

    def test_jumps_as_the_legal_list(self):
        u = _unit("Jenner JR7-D")
        jumps = {(m["dest_x"], m["dest_y"], m["facing"])
                 for m in pp.candidate_paths(u, _board(), None) if m.get("is_jump")}
        legal = {(m["dest_x"], m["dest_y"], m["facing"])
                 for m in enumerate_moves(u, _board(), None) if m.get("is_jump")}
        assert jumps == legal and jumps

    def test_java_priority_queue_order(self):
        """``java.util.PriorityQueue`` among equal entries: after A, B, C at
        one priority, poll gives A, then C (the last entry is moved to the
        root and stays there), then B — not insertion order."""
        q: list = []
        for name in "ABC":
            _java_pq_push(q, (1, 0, name))
        assert [_java_pq_pop(q)[2] for _ in range(3)] == ["A", "C", "B"]
        # and it is a priority queue: MP first, then more hexes (the second
        # field is minus the hexes moved)
        for e in ((3, -1, "x"), (1, -2, "y"), (1, -3, "z"), (2, 0, "w")):
            _java_pq_push(q, e)
        assert [_java_pq_pop(q)[2] for _ in range(4)] == ["z", "y", "w", "x"]


class TestProne:
    def test_stays_down_turns_and_stands(self):
        """``PronePathFinder``: the empty path and five turns lying down (1 MP
        a hexside: R, RR, RRR, LL, L), next to the paths that stand up."""
        u = _unit()
        u.prone = True
        cands = pp.candidate_paths(u, _board(), None)
        down = sorted((m["facing"], m["mp_used"]) for m in cands if m.get("prone"))
        assert down == [(0, 0), (1, 1), (2, 2), (3, 3), (4, 2), (5, 1)]
        up = [m for m in cands if not m.get("prone")]
        assert min(m["mp_used"] for m in up) == 2                    # the get-up step
        assert {m["facing"] for m in up if m["mp_used"] == 2 and m["hexes_moved"] == 0} == set(range(6))
        assert not any(m.get("is_jump") for m in pp.candidate_paths(_prone("Jenner JR7-D"), _board(), None))

    def test_one_leg(self):
        """Run MP 1: the get-up step costs 1, and a turn lying down is the
        other thing 1 MP buys."""
        u = _prone()
        u.loc_destroyed[Location.RL] = True
        assert (u.walk_mp, u.run_mp) == (1, 1)
        cands = pp.candidate_paths(u, _board(), None)
        assert sorted((m["facing"], m["mp_used"]) for m in cands if m.get("prone")) == [
            (0, 0), (1, 1), (5, 1)]
        assert {(m["facing"], m["mp_used"]) for m in cands if not m.get("prone")} == {
            (f, 1) for f in range(6)}

    def test_destroyed_gyro(self):
        u = _prone()
        u.gyro_hits = 2
        cands = pp.candidate_paths(u, _board(), None)
        assert sorted((m["facing"], m["mp_used"]) for m in cands) == [(0, 0), (1, 1), (5, 1)]
        assert all(m.get("prone") for m in cands)

    def test_a_prone_turn_is_played_lying_down(self):
        g = Game(rl_unit_name="Trebuchet TBT-5S", opponent_unit_names="Trebuchet TBT-5S")
        g.reset(seed=3)
        opp = g.opp_unit
        opp.prone = True
        moves = pp.candidate_paths(opp, g.board, [g.rl_unit])
        i = next(k for k, m in enumerate(moves) if m.get("prone") and m["mp_used"] == 2)
        x, y = opp.x, opp.y
        g._execute_move(opp, moves, i, enemy_xy=(g.rl_unit.x, g.rl_unit.y))
        assert opp.prone and (opp.x, opp.y) == (x, y)
        assert opp.facing == moves[i]["facing"] and opp.mp_used == 2
        assert opp.movement_type == "walk" and opp.standup_attempts == 0


def _prone(name="Trebuchet TBT-5S") -> Unit:
    u = _unit(name)
    u.prone = True
    return u


class TestValidation:
    def test_in_range_stays_in_range(self):
        """``validRange`` with the enemy inside her maximum weapon range: paths
        that end out of range go, whatever else they offer."""
        u, b = _unit(y=12), _board()
        en = (8, 2)                                    # 10 hexes away
        cands = pp.candidate_paths(u, b, None)
        assert pp.validate_paths(cands, u, b, en, max_range=30) == cands
        ranked = pp.validate_paths(cands, u, b, en, max_range=10)
        assert ranked and len(ranked) < len(cands)
        assert max(b.hex_distance(m["dest_x"], m["dest_y"], *en) for m in ranked) == 10

    def test_out_of_range_does_not_back_off(self):
        u, b = _unit(y=12), _board()
        en = (8, 2)
        cands = pp.candidate_paths(u, b, None)
        ranked = pp.validate_paths(cands, u, b, en, max_range=9)
        assert ranked and len(ranked) < len(cands)
        assert max(b.hex_distance(m["dest_x"], m["dest_y"], *en) for m in ranked) == 10
        assert pp.validate_paths(cands, u, b, None, max_range=9) == cands   # no enemy: no rule

    def test_max_weapon_range(self):
        u = _unit("UrbanMech UM-R60")
        assert pp.max_weapon_range(u) == 15                      # the AC/10
        ac = next(i for i, w in enumerate(u.template.weapons) if w.long_range == 15)
        u.loc_destroyed[u.template.weapons[ac].location] = True
        assert pp.max_weapon_range(u) == 3                       # the small laser
        u.weapon_destroyed = [True] * len(u.weapon_destroyed)
        assert pp.max_weapon_range(u) == 0                       # no floor for a biped mek
        p = _unit("Preta C-PRT-O Invictus")
        p.weapon_destroyed = [True] * len(p.weapon_destroyed)
        assert pp.max_weapon_range(p) == 1                       # its AMS is a weapon

    def test_fall_tolerance_with_a_gyro_hit(self):
        """Running on a damaged gyro rolls piloting at 8 (41.6 %: Java's
        Compute.oddsAbove table, which the path success probability multiplies;
        exact fractions until the pilot-damage merge), a jump lands on the same
        roll: under her 0.75, so she walks. The RL list (0.3) keeps both."""
        u, b = _unit("Jenner JR7-D"), _board()
        u.gyro_hits = 1
        assert pp.run_damage_probability(u, b) == 41.6 / 100          # Java: oddsAbove(8) / 100d
        ranked = pp.validate_paths(pp.candidate_paths(u, b, None), u, b, None)
        assert ranked and all(m["mp_used"] <= u.walk_mp and not m.get("is_jump") for m in ranked)
        legal = enumerate_moves(u, b, None)
        assert any(m["mp_used"] > u.walk_mp for m in legal) and any(m.get("is_jump") for m in legal)

    def test_a_hip_hit_counts_and_a_prone_unit_makes_no_such_roll(self):
        u, b = _unit(), _board()
        assert pp.run_damage_probability(u, b) == 1.0
        u.hip_hits[0] = True
        assert pp.run_damage_probability(u, b) == 58.3 / 100     # 5 + 2
        u.prone = True
        assert pp.run_damage_probability(u, b) == 1.0

    def test_success_probability_is_cached_by_end_state(self):
        """``getMovePathSuccessProbability`` caches by end hex, facing and
        prone / jumping / other: a walk path of the backward pass gets the
        probability of the forward pass's run path to the same end, and is
        dropped with it."""
        u, b = _unit(), _board()
        u.gyro_hits = 1
        cands = pp.candidate_paths(u, b, None)
        run_ends = {(m["dest_x"], m["dest_y"], m["facing"]) for m in cands
                    if m["bfs_pass"] == "forward" and m["mp_used"] > u.walk_mp}
        shadowed = [m for m in cands if m["bfs_pass"] == "backward"
                    and (m["dest_x"], m["dest_y"], m["facing"]) in run_ends]
        assert shadowed and all(m["mp_used"] <= u.walk_mp for m in shadowed)
        assert all(m["success_probability"] == 41.6 / 100 for m in shadowed)
        ranked = pp.validate_paths(cands, u, b, None)
        assert ranked and not any(m in ranked for m in shadowed)
        # the same paths with a sound gyro: all of them ranked
        u.gyro_hits = 0
        sound = pp.candidate_paths(u, b, None)
        assert pp.validate_paths(sound, u, b, None) == sound


class TestRoundPaths:
    """Her paths after the enemy's move: kept, or found again."""

    def test_kept_when_the_enemy_ends_out_of_reach(self):
        u, b = _unit(y=12), _board()
        rp = pp.RoundPaths(u, b, (8, 9))
        assert (8, 2) not in rp.ends
        kept = rp.after_enemy_move((8, 2))
        assert kept == rp.base
        # the hex the enemy left is still closed, as when the paths were found
        assert not any((8, 9) in m["path"] for m in kept)
        fresh = pp.candidate_paths(u, b, [_unit(x=8, y=2, eid=1, owner=0)])
        assert any((8, 9) in m["path"] for m in fresh)
        en = _unit(x=8, y=2, eid=1, owner=0)
        key = lambda ms: [(m["dest_x"], m["dest_y"], m["facing"], m["mp_used"], m["path"])
                          for m in ms]
        assert key(pp.candidate_paths(u, b, [en], enemy_was=(8, 9))) == key(kept)

    def test_found_again_when_the_enemy_ends_in_reach(self):
        u, b = _unit(y=12), _board()
        rp = pp.RoundPaths(u, b, (8, 2))
        assert (8, 10) in rp.ends
        again = rp.after_enemy_move((8, 10))
        en = _unit(x=8, y=10, eid=1, owner=0)
        key = lambda ms: sorted((m["dest_x"], m["dest_y"], m["facing"], m["mp_used"],
                                 m["hexes_moved"], m["bfs_pass"]) for m in ms)
        assert key(again) == key(pp.candidate_paths(u, b, [en]))
        assert not any((m["dest_x"], m["dest_y"]) == (8, 10) for m in again)
        assert rp.after_enemy_move((8, 10)) is again                 # one search per hex

    def test_no_move_no_change(self):
        u, b = _unit(y=12), _board()
        rp = pp.RoundPaths(u, b, (8, 2))
        assert rp.after_enemy_move((8, 2)) is rp.base


class TestGameWiring:
    def test_the_opponent_ranks_her_own_paths(self):
        g = Game(rl_unit_name="Trebuchet TBT-5S", opponent_unit_names="Trebuchet TBT-5S")
        g.reset(seed=1)
        opp, rl = g.opp_unit, g.rl_unit
        cands = pp.candidate_paths(opp, g.board, [rl])
        want = pp.validate_paths(cands, opp, g.board, (rl.x, rl.y)) or cands
        key = lambda ms: [(m["dest_x"], m["dest_y"], m["facing"], m["mp_used"]) for m in ms]
        assert key(g._opponent_moves(opp)) == key(want)
        legal = g._opponent_legal_moves(opp)
        assert key(legal) == key(enumerate_moves(opp, g.board, [rl]))
        assert key(legal) != key(want)

    def test_legal_move_source_is_clone_safe(self):
        """``opponent_move_source = "legal"`` (scripting tools): the RL-bridge
        list, and a clone builds it from its own units and board."""
        g = Game(rl_unit_name="Trebuchet TBT-5S", opponent_unit_names="Trebuchet TBT-5S")
        g.reset(seed=1)
        g.opponent_move_source = "legal"
        key = lambda ms: [(m["dest_x"], m["dest_y"], m["facing"], m["mp_used"]) for m in ms]
        assert key(g._opponent_moves(g.opp_unit)) == key(enumerate_moves(g.opp_unit, g.board, [g.rl_unit]))
        c = g.clone(seed=2)
        assert c.opponent_move_source == "legal" and "_opponent_moves" not in vars(c)
        c.opp_unit.x, c.opp_unit.y = c.opp_unit.x, max(0, c.opp_unit.y - 2)
        assert key(c._opponent_moves(c.opp_unit)) == key(enumerate_moves(c.opp_unit, c.board, [c.rl_unit]))
        assert key(c._opponent_moves(c.opp_unit)) != key(g._opponent_moves(g.opp_unit))

    def test_the_hex_the_rl_unit_left(self):
        """``_move_rl`` records it; her paths in a round the RL unit moved
        first are the ones ``candidate_paths`` gives for that hex."""
        g = Game(rl_unit_name="Trebuchet TBT-5S", opponent_unit_names="Trebuchet TBT-5S")
        obs = g.reset(seed=1)
        for _ in range(40):
            if g.rl_moves_first or obs.get("terminated"):
                break
            obs = g.step(0)
        assert g.rl_moves_first and not obs.get("terminated")
        rl = g.rl_unit
        seen = []
        orig = g._opponent_moves
        g._opponent_moves = lambda o, moved=False: seen.append(
            (moved, g._rl_moved_from, (rl.x, rl.y))) or orig(o, moved)
        start = (rl.x, rl.y)
        far = max(range(len(obs["legal_moves"])),
                  key=lambda i: obs["legal_moves"][i]["hexes_moved"])
        g.step(far)
        assert seen and seen[0][0] is True and seen[0][1] == start and seen[0][2] != start

    def test_whole_games_run(self):
        """Seeded games to the end on her own paths, repeatable."""
        def play(seed):
            g = Game(rl_unit_name="Jenner JR7-D", opponent_unit_names="Jenner JR7-D")
            obs = g.reset(seed=seed)
            trail = []
            while not (obs.get("terminated") or obs.get("truncated")):
                obs = g.step(len(obs["legal_moves"]) // 2)
                trail.append((g.opp_unit.x, g.opp_unit.y, g.opp_unit.facing))
            return g.game_outcome, trail
        assert play(4) == play(4)
        assert {play(s)[0] for s in range(4)} <= {"WIN", "LOSS", "DRAW"}
