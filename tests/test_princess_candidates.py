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


def _units(d: dict):
    """The stored units rebuilt (seated as stored: ``_sim_lists`` seats them
    as the live game holds them)."""
    from tests.sim_validation.reconstruct import _JAVA_MOVED_TO_PYTHON, reconstruct_unit
    opp = reconstruct_unit(d["opp"], d["unit"])
    rl = reconstruct_unit(d["rl"], d["unit"])
    ps.impose_readiness(rl, d["rl"])          # Java's readiness, where recorded (T-206)
    rl.mp_used = d["rl"]["mp_used"]
    rl.moved_hexes = d["rl"]["delta_distance"]
    rl.movement_type = _JAVA_MOVED_TO_PYTHON.get(d["rl"]["moved"], "none")
    return opp, rl


def _decision_board(d: dict):
    """The sim board as she saw it at the decision: the building CF of the
    round and the buildings that fell collapsed
    (``reconstruct.board_at_decision``; her enumeration and ``validate_paths``
    read no line of sight, so a fallen building is rebuilt here, where the
    rank-term replay leaves the decision out)."""
    from tests.sim_validation.reconstruct import board_at_decision
    return board_at_decision(d, _game(d["unit"], d["board"]).board, collapse_fallen=True)[0]


def _sim_lists(d: dict, fresh: bool = False, seat: bool = True, jets: bool = False):
    """(her unit, the RL unit, the sim's candidate paths, the paths it ranks)
    for a stored decision, as ``Game._opponent_moves`` builds them: the
    path-state replay every P1 module shares. The board at the decision
    (``_decision_board``); *seat*: the units seated as the rank-term replay
    seats them (``reconstruct.seat_at_decision``: as the live game holds
    them, her on her start hex's surface where the stored elevation is the
    after-move one, T-520). *jets*: jump jets matched to Java's jump MP
    (``test_princess_herding._match_jets``). *fresh*: her paths found around
    the RL unit's hex as it is (no kept list)."""
    from tests.sim_validation.reconstruct import seat_at_decision
    b = _decision_board(d)
    opp, rl = _units(d)
    if seat:
        seat_at_decision(d, opp, rl, b)
    if jets:
        from tests.test_princess_herding import _match_jets
        _match_jets(rl, d["rl"])
        _match_jets(opp, d["opp"])
    # she is deciding, so her crew is awake: the stored observation can be
    # older than her wake-up roll (``crew_unconscious`` on 2 prone Woodland
    # decisions; an unconscious unit's only path is the empty one)
    opp.unconscious = False
    was = tuple(d["rl_was"]) if d["rl_moved"] and not fresh else None
    cands = pp.candidate_paths(opp, b, [rl], enemy_was=was)
    # the sim's own maximum weapon range (test_max_weapon_range_is_javas)
    ranked = pp.validate_paths(cands, opp, b, (rl.x, rl.y),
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


# _pick_cases: decisions compared per board
PICK_FIRST = {"Woodland": 276, "Desert": 218, "Downtown": 112, "BattleForce": 85}


class TestAgainstJava:
    """The sim's lists on real-Princess decisions (Java games, megamek
    ``3954a1b63b``, upstream Princess: 8 games per unit on Woodland, 6 on
    Desert Mountain 2, 3 each on BattleForce 2 and City (Downtown), six
    mirrors each; ``princess_path_states.py --compact``)."""

    # Java's jump MP is below the sim's: a jump jet is hit, which the sim's
    # unit does not model (docs/sim-status.md). Not compared. Per game:
    JUMP_JETS_HIT = {("BattleForce", "Jenner", 0): 1, ("BattleForce", "Jenner", 1): 34,
                     ("BattleForce", "Jenner", 2): 2, ("Desert", "Jenner", 0): 3,
                     ("Desert", "Jenner", 3): 8, ("Woodland", "Jenner", 2): 1,
                     ("Woodland", "Jenner", 6): 8}

    # The sim holds jump paths Java does not, and nothing else differs: the
    # sim offers every facing of every hex in jump range (the RL list's jump
    # enumeration, a superset of Java's by design), Java the one path per hex
    # and facing its ShortestPathFinder keeps, and where the straight lines
    # are closed by height some hex / facing pairs are not reached. All on
    # Desert Mountain 2, the board with level-4 hexes. docs/TODO.md T-054, "Jump
    # destinations: Java's ShortestPathFinder representatives". The ranked
    # set differs in the first five (in the other two the extra jumps fail
    # validation).
    SIM_ONLY_JUMPS = {
        ("Desert", "Jenner", 1, 3, 0), ("Desert", "Jenner", 1, 4, 0), ("Desert", "Jenner", 1, 5, 0),
        ("Desert", "Jenner", 1, 7, 0), ("Desert", "Jenner", 4, 6, 0),
        ("Desert", "Jenner", 1, 8, 0), ("Desert", "Jenner", 1, 9, 0),
    }
    # The RL unit moved first and Java's list is the one found again around
    # its new hex (the sim's with ``fresh``), where the sim keeps the list
    # found before its move (``RoundPaths.after_enemy_move``: found again only
    # when the enemy ends in her reach). docs/TODO.md T-602.
    FOUND_AGAIN = {("Woodland", "Hunchback", 4, 3, 0), ("Woodland", "Locust", 3, 7, 0)}

    def test_fixture(self):
        meta, decs = _fixture()
        assert meta["megamek_git"] == "3954a1b63b"
        assert Counter(_SHORT[d["board"]] for d in decs) == {
            "Woodland": 476, "Desert": 497, "Downtown": 259, "BattleForce": 176}
        for board in (WOODLAND, DESERT, BATTLEFORCE, DOWNTOWN):
            assert {d["unit"].split()[0] for d in decs if d["board"] == board} == {
                "Trebuchet", "Hunchback", "Preta", "Jenner", "Locust", "UrbanMech"}
        assert Counter(d["java"]["behavior"] for d in decs) == {
            "Engaged": 1232, "MoveToContact": 150, "NoPathToDestination": 26}
        assert sum(bool(d["opp"]["prone"]) for d in decs) == 110

    def test_decisions_not_compared(self):
        """What is left out, and why: a second movement turn of the round (her
        MP are partly spent: the sim retries standing inside one move), a path
        list from an earlier state of hers (it does not replay from her hex:
        Java's path enumerator runs on its own thread and had not caught up),
        and units whose MP the sim does not reproduce (jump jets hit)."""
        skips = Counter(r["skip"] for r in _classified())
        assert skips == {None: 1319, "partial": 19, "stale": 13, "mp": 57}
        mp = {r["id"]: r["mp"] for r in _classified() if r["skip"] == "mp"}
        assert Counter(i[:3] for i in mp) == self.JUMP_JETS_HIT
        assert all(s[:2] == j[:2] and s[2] > j[2] for s, j in mp.values())

    def test_max_weapon_range_is_javas(self):
        """``validRange`` reads her maximum weapon range: the sim's
        (``max_weapon_range``) is Java's (``Entity.getMaxWeaponRange``) in
        every compared decision, damaged units included."""
        recs = [r for r in _classified() if not r["skip"]]
        assert len(recs) == 1319
        bad = [(r["id"], pp.max_weapon_range(r["opp"]), r["d"]["java"]["max_range"]) for r in recs
               if pp.max_weapon_range(r["opp"]) != r["d"]["java"]["max_range"]]
        assert not bad

    def test_candidate_paths_are_javas_on_open_boards(self):
        """Her enumerator's paths, exact: on Woodland and Desert Mountain 2 the
        sim's set equals Java's legal paths in every compared decision but the
        seven with extra jump paths (T-054) and the two whose list Java found
        again after the RL unit's move (T-602). Whatever she then does with
        them (``MoveToContact`` decisions included: the list is found before)."""
        n = Counter()
        diff = set()
        for r in _classified():
            if r["skip"] or r["d"]["board"] not in OPEN_BOARDS:
                continue
            n[r["id"][0]] += 1
            if not r["enum_equal"]:
                diff.add(r["id"])
                if r["id"] in self.FOUND_AGAIN:
                    # Java's list is the sim's found around the RL unit's new hex
                    opp, _rl, fresh, _ranked = _sim_lists(r["d"], fresh=True)
                    assert _keys(fresh, opp) == r["legal"], r["id"]
                    continue
                sim = _keys(r["cands"], r["opp"])
                assert not (r["legal"] - sim), r["id"]              # nothing of Java's is missing
                assert all(v >> 26 & 1 for v in sim - r["legal"]), r["id"]   # extra: jumps only
        assert n == {"Woodland": 459, "Desert": 471}
        assert diff == self.SIM_ONLY_JUMPS | self.FOUND_AGAIN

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
        assert n == {"Woodland": 421, "Desert": 436}
        assert diff == (self.SIM_ONLY_JUMPS - {("Desert", "Jenner", 1, 8, 0), ("Desert", "Jenner", 1, 9, 0)}
                        | self.FOUND_AGAIN)

    def test_validation_removes_paths(self):
        """Negative control: without ``validate_paths`` the ranked set would be
        wrong in many of these decisions (her range rule and the 0.75 fall
        tolerance cut paths)."""
        cut = 0
        for r in _classified():
            if not r["skip"] and r["d"]["board"] == WOODLAND:
                cut += len(r["ranked"]) < len(r["cands"])
        assert cut == 121

    # Decisions whose Java list holds a path onto the RL unit's hex: a kept
    # list, the hex reached at facing 5 only (round 2), and the RL Locust
    # inside the building at (6, 11) (rounds 3-7: her paths end on its roof).
    # The upstream Princess ranks none of them (on the old Java's fixture she
    # ranked all three such kept-list paths and chose one: Woodland Trebuchet
    # seed 4 round 4).
    ON_ENEMY_HEX = {("Downtown", "Locust", 2, r, 0) for r in range(2, 8)}

    def test_path_onto_the_enemy_hex(self):
        """Java's list can hold a path that ends on the RL unit's hex: kept from
        before its move (``PathEnumerator.getEntitiesWithLocation`` reads
        facings 0-4, PathEnumerator.java:132, so an RL unit that ends where she
        reaches only at facing 5 does not get her paths found again; the sim
        leaves such paths out of her list, ``RoundPaths.after_enemy_move``,
        docs/TODO.md T-056), or onto the roof of the building the RL unit
        stands in (the sim's list holds those too). The upstream Princess
        ranks none of them (``validatePaths``)."""
        on = {r["id"]: r for r in _classified() if r.get("on_enemy")}
        assert set(on) == self.ON_ENEMY_HEX
        ranked = {i for i, r in on.items()
                  if r["on_enemy"] & {r["d"]["paths"][k] for k in r["d"]["valid"]}}
        chosen = {i for i, r in on.items() if r["d"]["java"]["best"] in r["on_enemy"]}
        assert ranked == set() and chosen == set()
        for i, r in on.items():
            on_rl = any((m["dest_x"], m["dest_y"]) == (r["rl"].x, r["rl"].y) for m in r["cands"])
            if i[3] == 2:
                assert all(v >> 10 & 7 == 5 for v in r["on_enemy"]), i        # facing 5 only
                assert r["d"]["rl_moved"] and not on_rl, i
            else:
                assert (r["rl"].x, r["rl"].y) == (6, 11) and r["d"]["rl"]["in_building"] and on_rl, i

    # BattleForce 2: enumerations that differ, all at the bridge hex (2,6)
    # (PathEnumerator / adjustPathsForBridges not ported; docs/TODO.md
    # T-601): Java holds paths that end on it the sim lacks, the sim paths
    # that end on it or run over it Java lacks (Jenner seed 0 round 4 / 1, 4
    # / 2, 9 and Locust seed 2 round 5 also hexes beside it, each path
    # crossing (2,6)).
    BF2_ENUM = {("BattleForce", "Jenner", 0, 3, 0), ("BattleForce", "Jenner", 0, 4, 0),
                ("BattleForce", "Jenner", 1, 3, 0), ("BattleForce", "Jenner", 1, 4, 0),
                ("BattleForce", "Jenner", 1, 5, 0), ("BattleForce", "Jenner", 2, 3, 0),
                ("BattleForce", "Jenner", 2, 4, 0), ("BattleForce", "Jenner", 2, 5, 0),
                ("BattleForce", "Jenner", 2, 7, 0), ("BattleForce", "Jenner", 2, 8, 0),
                ("BattleForce", "Jenner", 2, 9, 0), ("BattleForce", "Jenner", 2, 12, 0),
                ("BattleForce", "Jenner", 2, 16, 0), ("BattleForce", "Locust", 2, 5, 0),
                ("BattleForce", "Preta", 0, 5, 0), ("BattleForce", "Preta", 0, 6, 0),
                ("BattleForce", "UrbanMech", 2, 12, 0)}
    # BattleForce 2: ranked sets that differ (T-601): UrbanMech seed 2 round
    # 12 (one of the bridge enumerations above: the sim's extra run onto
    # (2,6)) and the Locust standing on the bridge hex (2,6), seed 0 rounds
    # 5 and 6, its enumeration Java's: in round 5 the sim ranks walks and runs
    # west of the bridge (success probability 0.51-0.92) Java does not, in
    # round 6 Java ranks runs the sim does not.
    BF2_RANKED = {("BattleForce", "UrbanMech", 2, 12, 0), ("BattleForce", "Locust", 0, 5, 0),
                  ("BattleForce", "Locust", 0, 6, 0)}
    # City (Downtown): enumerations that differ both ways since the upstream
    # Princess (on the old Java's fixture Java held paths the sim lacked,
    # never the reverse: light buildings her enumerator entered): decisions by
    # direction, and by cause (a decision can have several; the replay is the
    # rank-term one, ``_sim_lists``):
    # Java's jumps onto roofs the sim's jump list lacks (37, none ranked;
    # docs/TODO.md T-641), Java's ground paths the sim lacks (13: 1-hex walks
    # into 2-level buildings, T-522), the sim's backward-pass paths onto low
    # roofs Java's list lacks (80, T-640) and the sim's forward-pass extras
    # (6: the RL Locust inside the building at (6, 11), T-521; Hunchback
    # seed 2 round 16, T-643).
    DOWNTOWN_ENUM = {"sim extra": 56, "java extra": 22, "both": 27}
    DOWNTOWN_CAUSES = {"java jump": 37, "java ground": 13, "sim backward": 80, "sim forward": 6}
    DOWNTOWN_SIM_FORWARD = {("Downtown", "Locust", 2, r, 0) for r in range(3, 8)} | {
        ("Downtown", "Hunchback", 2, 16, 0)}
    # Ranked sets that differ: all the Locust mirror's seeds 0 and 2, both
    # games with a building that fell (the replay collapses it: rubble entry
    # rolls absent, T-009), her paths from a roof that the sim's collapse rule
    # drops (T-642) and building entries the sim ranks and Java cuts (T-640,
    # T-643). The ones whose enumeration is Java's:
    DOWNTOWN_RANKED = ({("Downtown", "Locust", 0, r, 0) for r in (7, 8, 10, 11, 12)}
                       | {("Downtown", "Locust", 2, r, 0) for r in (9, 10, 12, 13, 15, 16, 17, 18, 19, 20,
                                                                    22, 23, 24, 25, 26, 27, 28, 29, 31)})
    DOWNTOWN_RANKED_ENUM_EXACT = {("Downtown", "Locust", 0, 12, 0)} | {
        ("Downtown", "Locust", 2, r, 0) for r in (9, 12, 15, 19, 22, 24, 26, 28)}

    def test_water_and_city_boards_are_not_exact(self):
        """BattleForce 2 (water, a bridge, the paved road) and City (Downtown):
        the same code, not Java's lists everywhere. Pinned by decision and
        cause (docs/sim-status.md "Princess's candidate paths"; docs/TODO.md)."""
        enum, ranked, n, n_ranked = {}, {}, Counter(), Counter()
        dt, dt_causes, sim_forward = Counter(), Counter(), set()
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
                    java_x, sim_x = r["legal"] - sim, sim - r["legal"]
                    dt["both" if java_x and sim_x else "java extra" if java_x else "sim extra"] += 1
                    by_key = {_keys([m], r["opp"]).pop(): m for m in r["cands"]}
                    causes = set()
                    if any(v >> 26 & 1 for v in java_x):
                        causes.add("java jump")
                    if any(not v >> 26 & 1 for v in java_x):
                        causes.add("java ground")
                    for v in sim_x:
                        causes.add("sim backward" if by_key[v]["bfs_pass"] == "backward" else "sim forward")
                    dt_causes.update(causes)
                    if "sim forward" in causes:
                        sim_forward.add(r["id"])
                else:
                    # Java's extra paths end on the bridge hex; the sim's
                    # extra paths end on it or run over it
                    assert all((v & 31, v >> 5 & 31) == (2, 6) for v in r["legal"] - sim), r["id"]
                    by_key = {_keys([m], r["opp"]).pop(): m for m in r["cands"]}
                    assert all((v & 31, v >> 5 & 31) == (2, 6) or (2, 6) in by_key[v].get("path", ())
                               for v in sim - r["legal"]), r["id"]
            if not d["other"] and d["java"]["behavior"] != "MoveToContact":
                n_ranked[b] += 1
                if not r["ranked_equal"]:
                    ranked.setdefault(b, set()).add(r["id"])
        assert n == {"BattleForce": 138, "Downtown": 251}
        assert n_ranked == {"BattleForce": 125, "Downtown": 197}
        assert enum["BattleForce"] == self.BF2_ENUM                     # 121 / 138 equal
        assert dt == self.DOWNTOWN_ENUM                                  # 146 / 251 equal
        assert dt_causes == self.DOWNTOWN_CAUSES
        assert sim_forward == self.DOWNTOWN_SIM_FORWARD
        assert ranked["BattleForce"] == self.BF2_RANKED                 # 122 / 125 equal
        assert ranked["Downtown"] == self.DOWNTOWN_RANKED               # 173 / 197 equal
        assert ranked["Downtown"] - enum["Downtown"] == self.DOWNTOWN_RANKED_ENUM_EXACT

    def test_move_to_contact_decisions_and_her_pick_among_unit_paths(self):
        """When no ranked path has expected damage Java's Princess re-ranks her
        long-range paths (``MoveToContact``: 11 % of these decisions, most
        of them with the RL unit yet to move). This fixture's lists are her
        unit paths; her long-range list is ported in ``princess_longrange``
        and pinned in ``tests/test_princess_longrange.py``. The counts: how
        many such decisions the fixture holds and how often Java's long-range
        pick is also a unit path."""
        mtc = [r for r in _classified() if r["d"]["java"]["behavior"] == "MoveToContact"]
        assert len(mtc) == 150
        assert sum(bool(r["d"]["other"]) for r in mtc) == 138       # she ranked another list
        assert sum(not r["d"]["rl_moved"] for r in mtc) == 86
        # Java's chosen (long-range) path among what the sim ranks instead, by
        # (end hex, facing, MP, hexes, movement type), and among the RL
        # legal-move list
        in_ranked = in_legal = 0
        for r in mtc:
            d = r["d"]
            opp, rl, _cands, ranked = _sim_lists(d)
            g = _game(d["unit"], d["board"])
            in_ranked += d["java"]["best"] in _keys(ranked, opp)
            in_legal += d["java"]["best"] in _keys(enumerate_moves(opp, g.board, [rl]), opp)
        assert (in_ranked, in_legal) == (137, 142)

    def test_java_pick_is_first_under_the_sim_keys(self):
        """The choice, where the remaining score differences do not decide it:
        in every decision whose ranked set is Java's and in which the two
        rankers agree on the paths tied for the best rank, no tied path beats
        Java's pick on the sim's next keys (hexes moved, expected damage).
        (The upstream Princess breaks a full tie by her list's order:
        ``test_princess_tie_break.py``.)"""
        n, bad = _pick_cases()
        assert bad == []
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
