"""Princess's order among equally ranked paths (Java ``RankedPath.compareTo``).

Java's ``PathRanker.rankPaths`` ranks the paths of her list one after the
other and keeps them in a reverse-ordered ``TreeSet``; she moves along
``first()`` (PathRanker.java:196-205, 286): the highest rank, then the most
hexes moved, then the most expected damage (RankedPath.java:98-125), then,
since upstream gave ``RankedPath`` a creation counter, the path ranked first
-- the earliest in her list. The sim's ``select_move`` keeps the first of
fully tied paths, so the rule is exact when her list
(``princess_paths.candidate_paths``) comes in Java's order.

``TestJavaTieOrder`` pins that on Java's own lists and ties
(``tests/data/princess_tie_order_states.json.gz``, built by
``tools/validation/princess_tie_states.py --order`` from
``princess_path_states.py`` collections on megamek ``39282d3e55``).
``TestJavaTieBreak`` pins the deterministic keys on real-Princess decisions
of the old Java (``tests/data/princess_tie_states.json.gz``, identity-hash
tie rule; the keys it checks do not depend on that rule).
"""
from __future__ import annotations

import gzip
import json
import sys
from functools import lru_cache
from pathlib import Path

import pytest

from megamek_gym.sim.princess_physical import princess_view
from megamek_gym.sim import princess
from megamek_gym.sim.game import Game
from megamek_gym.sim.princess import rank_moves, select_move
from megamek_gym.sim.princess_paths import candidate_paths, validate_paths

# ``princess_path_states`` lives in tools/validation (as in test_princess_candidates).
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "validation"))

FIXTURE = Path(__file__).parent / "data" / "princess_tie_states.json.gz"
ORDER_FIXTURE = Path(__file__).parent / "data" / "princess_tie_order_states.json.gz"


def _move(i, rank, hexes, dmg):
    return {"dest_x": i, "dest_y": 0, "facing": 0, "mp_used": hexes, "hexes_moved": hexes,
            "_rank": rank, "_dmg": dmg}


@pytest.fixture
def scored(monkeypatch):
    """score_move_parts read off the move dicts (rank, expected damage)."""
    monkeypatch.setattr(princess, "score_move_parts",
                        lambda m, *a, **k: (m["_rank"], m["_dmg"]))

    def pick(moves):
        return select_move(moves, {}, {}, None, [], None)

    def order(moves):
        return rank_moves(moves, {}, {}, None, [], None)
    return pick, order


class TestOrderKeys:
    def test_rank_first(self, scored):
        pick, _ = scored
        moves = [_move(0, 1.0, 9, 9.0), _move(1, 2.0, 0, 0.0)]
        assert pick(moves) == 1

    def test_hexes_moved_breaks_equal_rank(self, scored):
        """Standing still (move 0, no hexes) loses a tie to a move that moves."""
        pick, _ = scored
        moves = [_move(0, 5.0, 0, 9.0), _move(1, 5.0, 3, 0.0), _move(2, 5.0, 2, 9.0)]
        assert pick(moves) == 1

    def test_expected_damage_breaks_equal_hexes(self, scored):
        pick, _ = scored
        moves = [_move(0, 5.0, 3, 1.0), _move(1, 5.0, 3, 2.5), _move(2, 5.0, 3, 2.0)]
        assert pick(moves) == 1

    def test_exact_equality_only(self, scored):
        """Java compares the doubles with ``<``: no tolerance."""
        pick, _ = scored
        moves = [_move(0, 5.0, 0, 0.0), _move(1, 5.0 - 1e-12, 4, 0.0)]
        assert pick(moves) == 0

    def test_first_of_fully_tied(self, scored):
        """The creation counter: the earliest ranked of fully tied paths."""
        pick, order = scored
        moves = [_move(9, 5.0, 2, 9.0)] + [_move(i, 5.0, 3, 1.0) for i in range(4)]
        assert pick(moves) == 1
        assert order(moves) == [1, 2, 3, 4, 0]

    def test_rank_moves_follows_the_order(self, scored):
        pick, order = scored
        moves = [_move(0, 1.0, 0, 0.0), _move(1, 5.0, 2, 1.0), _move(2, 5.0, 3, 0.0),
                 _move(3, 5.0, 3, 1.0), _move(4, 6.0, 0, 0.0)]
        assert order(moves) == [4, 3, 2, 1, 0]
        assert order(moves)[0] == pick(moves)


class TestGameWiring:
    def test_full_tie_goes_to_the_first_path_of_her_list(self, monkeypatch):
        """Through the game (``_opponent_moves`` / ``_select_opponent_move``):
        with every path tied on all three keys she takes the first of the list
        she ranks, in every game and round -- no seed, no per-game key (the
        stand-in it replaces, ``princess_tie_seed``, picked uniformly)."""
        from megamek_gym.sim import game_movement

        def tied(moves, *a, **k):
            return [(0.0, 0, 1.0)] * len(moves)
        monkeypatch.setattr(game_movement, "_order_keys", tied)
        monkeypatch.setattr(princess, "_order_keys", tied)
        for seed in range(1, 6):
            g = Game()
            g.reset(seed=seed)
            opp = g.opp_units[0]
            moves = g._opponent_moves(opp, rl_has_moved=True)
            assert len(moves) > 1
            assert g._select_opponent_move(opp, moves, rl_has_moved=True) == 0

    def test_game_selection_is_select_move_with_context(self):
        g = Game()
        g.reset(seed=3)
        opp = g.opp_units[0]
        from megamek_gym.sim.movement import enumerate_moves
        moves = enumerate_moves(opp, g.board, [g.rl_unit])
        args = (moves, princess_view(opp), princess_view(g.rl_unit), g.board, g.board_hexes,
                g.los_table)
        kw = dict(enemy_has_moved=True, friends_coords=None, enemy_reachable_hexes=set())
        assert g._select_opponent_move(opp, moves, rl_has_moved=True) == select_move(*args, **kw)
        assert rank_moves(*args, **kw)[0] == select_move(*args, **kw)


# ---------------------------------------------------------------------------
# Java's list order and ties (megamek 39282d3e55: creation-order tie rule)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def _order_fixture() -> list[dict]:
    return json.loads(gzip.decompress(ORDER_FIXTURE.read_bytes()))["decisions"]


@lru_cache(maxsize=None)
def _order_game(unit: str, board: str) -> Game:
    from tests.test_princess_candidates import _game
    return _game(unit, board)


def _ident(d: dict) -> tuple:
    return (d["board"].split("/")[-1], d["unit"].split()[0], d["seed"], d["round"], d["k"])


@lru_cache(maxsize=1)
def _order_cases() -> list[dict]:
    """Each unit-list decision of the order fixture that the sim can rebuild
    (her list from a fresh start: no partial move, every stored path replays,
    the sim's MP Java's) with the sim's candidate list and the list it ranks."""
    import princess_path_states as ps
    from megamek_gym.sim import princess_paths as pp
    from tests.test_princess_candidates import _java_mp, _mp, _units
    from tools.validation.princess_tie_states import order_digest
    out = []
    for d in _order_fixture():
        if d["list"] != "unit" or d["opp"]["mp_used"] > 0 or d["stale"]:
            continue
        g = _order_game(d["unit"], d["board"])
        opp, rl = _units(d)
        if _mp(opp) != _java_mp(d):
            continue
        was = tuple(d["rl_was"]) if d["rl_moved"] else None
        cands = pp.candidate_paths(opp, g.board, [rl], enemy_was=was)
        ranked = pp.validate_paths(cands, opp, g.board, (rl.x, rl.y),
                                   others={(rl.x, rl.y): rl.template.tonnage}) or cands
        obs = princess_view(opp)
        packed = [ps.sim_path_key(m, opp, obs) for m in cands]
        out.append({"d": d, "id": _ident(d), "opp": opp, "obs": obs, "g": g,
                    "ranked": ranked, "ranked_packed": [ps.sim_path_key(m, opp, obs) for m in ranked],
                    "same_set": order_digest(sorted(packed)) == d["set_digest"],
                    "same_order": order_digest(packed) == d["in_digest"]})
    return out


def _jumps(d: dict) -> bool:
    return d["unit"].startswith(("Jenner", "UrbanMech"))


class TestJavaTieOrder:
    """Upstream's tie rule on Java's own lists: her ties go to the earliest
    path of the list she ranks, and the sim's list is Java's, in Java's order.

    Ties are compared on order only: the sim's rank terms are validated on
    their own sets (``test_princess_rank_terms*.py``; this set was measured
    before those ports), so the pick test gives the sim's list Java's own keys
    (rank, hexes moved, expected damage per path, from ``[rl-paths-ranked]``)
    and asks which path of Java's first full tie the sim takes."""

    # Decisions whose sim list holds Java's paths in another order.
    # Woodland: ground paths of a unit whose enemy had moved, two paths of one
    # HashMap bucket swapped (insertion order; T-380). Desert Mountain: jump
    # lists of the Jenner and the UrbanMech (T-381), as unit -> seed -> rounds
    # (all k = 0).
    KNOWN_ORDER = {
        ("16x17 Woodland", "Hunchback", 6, 2, 0),
        ("16x17 Woodland", "Trebuchet", 9, 6, 0),
    }
    KNOWN_ORDER_DESERT_JUMP = {
        "Jenner": {0: [5], 1: [7], 2: [16, 19, 20], 3: [8], 4: [3]},
        "UrbanMech": {0: [2, 4, 5, 6, 7, 8, 9, 10, 11, 12], 1: [2, 3, 4, 5, 6, 7],
                      2: [2, 7, 8, 9, 10, 11], 3: [2, 4, 5, 8], 4: [3, 5, 6, 7, 8, 15],
                      5: [2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 15]},
    }

    @classmethod
    def known_desert_jump_ids(cls) -> set:
        return {("16x17 Desert Mountain 2", unit, seed, rnd, 0)
                for unit, seeds in cls.KNOWN_ORDER_DESERT_JUMP.items()
                for seed, rounds in seeds.items() for rnd in rounds}
    # The one tie the sim gives another path: a Desert jump list (T-381).
    KNOWN_TIE = [("16x17 Desert Mountain 2", "UrbanMech", 5, 6, 0)]

    def test_fixture(self):
        decs = _order_fixture()
        assert len(decs) == 1298
        ties = [d for d in decs if len(d["top"]) > 1]
        assert len(ties) == 524
        assert sum(d["list"] == "unit" for d in ties) == 423

    def test_java_ties_follow_her_list(self):
        """In every decision whose ranked paths are all in the list handed
        in, each group of full ties comes in list order (Java's ``TreeSet``
        order is the creation order): upstream's rule, read on the bridge's
        dumps."""
        read = [d for d in _order_fixture() if d["tie_in_order"] is not None]
        assert len(read) == 1159
        assert all(d["tie_in_order"] for d in read)

    def test_sim_list_is_javas_in_javas_order(self):
        """Where the sim's candidate list holds Java's paths (1,014 of 1,064
        rebuilt unit-list decisions; the other 50 are candidate-set gaps of
        their own), it holds them in Java's order, the known cases apart."""
        cases = _order_cases()
        same_set = [c for c in cases if c["same_set"]]
        assert (len(cases), len(same_set)) == (1064, 1014)
        off = [c for c in same_set if not c["same_order"]]
        desert_jump = [c for c in off if "Desert" in c["id"][0] and _jumps(c["d"])]
        assert {c["id"] for c in off} - {c["id"] for c in desert_jump} == self.KNOWN_ORDER
        assert {c["id"] for c in desert_jump} == self.known_desert_jump_ids()
        assert len(desert_jump) == 50
        assert sum(c["same_order"] for c in same_set if "Woodland" in c["id"][0]) == 606

    def test_sim_takes_javas_path_in_every_tie(self):
        """Java's keys on the sim's ranked list, the sim's pick: Java's choice
        in every decision with a full tie at the top (357, 171 of them among
        distinct paths; the rest are ties of one path listed twice)."""
        n = distinct = 0
        wrong = []
        for c in _order_cases():
            d = c["d"]
            ranked_packed = c["ranked_packed"]
            if len(d["top"]) < 2 or not c["same_set"] or not set(d["top"]) <= set(ranked_packed):
                continue
            n += 1
            distinct += len(set(d["top"])) > 1
            top = set(d["top"])
            keys = [(1.0, 0, d["top_damage"]) if v in top else (0.0, 0, 0.0)
                    for v in ranked_packed]
            g = c["g"]
            pick = select_move(c["ranked"], c["obs"], {}, g.board, g.board_hexes, g.los_table,
                               keys=keys)
            if ranked_packed[pick] != d["best"]:
                wrong.append(c["id"])
        assert wrong == self.KNOWN_TIE
        assert (n, distinct) == (357, 171)


# ---------------------------------------------------------------------------
# Real Princess decisions of the old Java (identity-hash tie rule)
# ---------------------------------------------------------------------------

def load_fixture(path: Path = FIXTURE) -> tuple[dict, list[dict]]:
    data = json.loads(gzip.decompress(path.read_bytes()))
    return data["meta"], data["decisions"]


def _java_mode(moved: str) -> str:
    return {"MOVE_NONE": "stand", "MOVE_WALK": "walk", "MOVE_RUN": "run",
            "MOVE_JUMP": "jump"}.get(moved, moved)


def _sim_mode(m: dict, walk_mp: int) -> str:
    if m.get("is_jump"):
        return "jump"
    if m["mp_used"] == 0:
        return "stand"
    return "walk" if m["mp_used"] <= walk_mp else "run"


def sim_ranking(dec: dict, board: str):
    """The sim's Princess on a stored Java decision state, as the game calls her
    (``Game._select_opponent_move``: herding off in 1v1, the RL unit's reachable
    hexes when it has not moved). Returns (moves, order keys, index of the
    sim move that is Java's: same hex, facing, mode and hexes moved, or None)."""
    from tests.sim_validation.reconstruct import reconstruct_unit
    unit = dec["unit"]
    game = _game_for(unit, board)
    opp = reconstruct_unit(dec["opp"], unit)
    rl = reconstruct_unit(dec["rl"], unit)
    if "moved" in dec["rl"]:
        # fixtures written after 2026-11-25 carry the RL unit's move when it
        # moved first (tools/validation/princess_tie_states.py)
        from tests.sim_validation.reconstruct import _JAVA_MOVED_TO_PYTHON
        rl.mp_used = dec["rl"]["mp_used"]
        rl.moved_hexes = dec["rl"]["delta_distance"]
        rl.movement_type = _JAVA_MOVED_TO_PYTHON.get(dec["rl"]["moved"], "none")
    # her own candidate paths (princess_paths), as the game ranks them. The
    # fixture does not hold the hex the RL unit left, so in a round it moved
    # first her paths are found around its new hex (Java may have kept the
    # ones found around the old: test_princess_candidates.py has that state).
    cands = candidate_paths(opp, game.board, [rl])
    moves = validate_paths(cands, opp, game.board, (rl.x, rl.y)) or cands
    reach, ends = set(), None
    if not dec["rl_moves_first"]:
        # the RL unit's potential end positions, as Game._princess_context
        # (its paths as her enumerator finds them; since 2026-11-28)
        ends = {(m["dest_x"], m["dest_y"], m["facing"])
                for m in candidate_paths(rl, game.board, [opp])}
        reach = {(x, y) for x, y, _f in ends}
    keys = princess._order_keys(moves, princess_view(opp), princess_view(rl), game.board,
                                game.board_hexes, game.los_table, dec["rl_moves_first"],
                                None, reach, ends)
    j = dec["java"]
    mode = _java_mode(j["moved"])
    java_idx = [i for i, m in enumerate(moves)
                if (m["dest_x"], m["dest_y"], m["facing"]) == (j["x"], j["y"], j["facing"])
                and _sim_mode(m, opp.walk_mp) == mode
                and m["hexes_moved"] == j["delta_distance"]]
    return moves, keys, (java_idx[0] if java_idx else None)


_GAMES: dict[tuple[str, str], Game] = {}


def _game_for(unit: str, board: str) -> Game:
    if (unit, board) not in _GAMES:
        from megamek_gym.config import MegaMekConfig
        from megamek_gym.sim.env import MegaMekSimEnv
        b = MegaMekSimEnv._load_board(MegaMekConfig(board=board, backend="sim"))
        g = Game(rl_unit_name=unit, opponent_unit_names=unit, board=b)
        g.reset(seed=0)
        _GAMES[(unit, board)] = g
    return _GAMES[(unit, board)]


# Under each merged rule alone (the old-record controls): the decisions in
# which Java's move is among the sim's tied for the best rank (614 under the
# pre-merge rules, ``test_fixture_size``): the rank term the switch owns
JAVA_AT_BEST_MERGED = {"closing": 328, "unmoved": 489, "physical": 488, "hold": 592}


def _java_cases():
    """Per stored decision in which Java's move is among the sim's moves tied for
    the best rank: (decision, moves, keys, Java's index, competitors), the
    competitors being the other sim-tied moves whose hex and facing Java's log
    shows at its own best rank (``[rl-princess-top]``) — tied in both rankers."""
    meta, decs = load_fixture()
    out = []
    for d in decs:
        jr = d.get("java_rank")
        if d["java"]["prone"] or not jr or not jr["top"]:
            continue        # a fall during her move, or no log line matched
        moves, keys, ji = sim_ranking(d, meta["board"])
        if ji is None:
            continue
        best = max(k[0] for k in keys)
        if keys[ji][0] != best:
            continue        # scoring differs: Java's move is below the sim's best
        jbest = jr["top"][0]["rank"]
        jtied = {tuple(t["dest"]) for t in jr["top"] if t["rank"] == jbest}
        comp = [i for i, k in enumerate(keys) if k[0] == best and i != ji
                and (moves[i]["dest_x"], moves[i]["dest_y"], moves[i]["facing"]) in jtied]
        out.append((d, moves, keys, ji, comp, jr, jtied))
    return out


@pytest.fixture(scope="module")
def java_cases():
    # module scope: built before the class's function-scoped pre-merge
    # fixture, so under its own (the same rule, T-214)
    from tests.sim_validation.pre_merge import pre_merge_rules
    with pytest.MonkeyPatch.context() as m:
        pre_merge_rules(m, cover=False, jump_water=False, unmoved=True)
        return _java_cases()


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
class TestJavaTieBreak:
    """The deterministic tie keys against the real Princess's choices."""

    # Sim moves tied with Java's in both rankers that the sim's keys put above
    # Java's choice. (unit, seed, round) -> what is known of the cause.
    # Jenner seeds 14 / 58 round 4 were here until the hexes-moved port
    # (2026-11-25): the sim counted hexes across a forward / backward gear
    # change, Java restarts the count (MoveStep.java:484-488), so the sim's
    # edge oscillations "moved more" than Java's choice. They are gone.
    # Re-collected 2026-11-25 (megamek 2ffef85dbd, the RL unit's movement
    # stored): the old fixture's one exception (Jenner 73 / 9) is not in the
    # new games. Both cases below: Java's choice (a jump of 1 and 3 hexes)
    # moved fewer hexes than sim moves tied with it in both rankers.
    # Since 2026-11-26 the sim ranks Princess's own candidate paths
    # (princess_paths; this test too) and both cases are still here: she had
    # yet to see the RL unit move, stood one and three hexes from it, and
    # ranked her whole first five at -11.25 / -18.25 -- the picture of a
    # ``MoveToContact`` decision, in which Java re-ranks her long-range paths
    # (not ported). This fixture stores neither her behaviour type nor her
    # path list, so that stays a reading; the fixture that does
    # (test_princess_candidates.py: 284 decisions in which the rankers agree
    # on the tie and her list is the enumerator's) has no such case.
    # Causes unverified: this fixture stores no Princess behavior (MoveToContact
    # or Engaged), so MoveToContact (not ported) is a guess for all three. The
    # third (since the unmoved-enemy estimate, 2026-11-28): she moves first,
    # the RL unit adjacent and unmoved, every stored path of her first five at
    # -10.25 with no expected damage -- the MoveToContact trigger; Java returns
    # to her hex (4 hexes), the sim ranks two 5-hex paths above it. All three
    # remain with the facing term on Java's Coords.direction
    KNOWN_ABOVE = {
        ("Jenner JR7-D", 16, 3): "unverified; consistent with MoveToContact (not ported)",
        ("Jenner JR7-D", 38, 8): "unverified; consistent with MoveToContact (not ported)",
        ("Jenner JR7-D", 39, 2): "unverified; consistent with MoveToContact (not ported)",
    }

    # Java's move is a sim move (end, facing, mode, MP) but with fewer hexes
    # moved than every such sim move, e.g. Jenner 66 / 14: Java 3 hexes, the
    # sim's only 9-MP path to (6,2,4) re-enters (6,2) for 4. Unchanged by the
    # candidate port, and not checkable here: in 64 / 3 and 66 / 14 she moved
    # first with the RL unit adjacent (the MoveToContact picture again), in
    # 26 / 5 and 34 / 9 the RL unit had moved, and her paths may be the ones
    # Java found around the hex it left, which this fixture does not store.
    # With both stored (test_princess_candidates.py) every Java path's hexes
    # moved is the sim's, on 584 decisions of two boards.
    KNOWN_HEXES = {
        ("Jenner JR7-D", 26, 5), ("Jenner JR7-D", 64, 3), ("Jenner JR7-D", 66, 14),
        ("Hunchback HBK-4G", 34, 9),
    }

    # Standing decisions in which Java's move (end hex, facing, mode, MP) is
    # not among the sim's validated candidates. 11 of the 12 are decisions
    # in which she moved first (the RL unit yet to move), the picture of
    # MoveToContact (her long-range paths, not ported); this fixture stores
    # neither her path list nor her behaviour type, so the cause is not read
    # (test_princess_candidates.py has both). 698 of the 710 standing
    # decisions have Java's move.
    ABSENT = {
        ("Jenner JR7-D", 3, 4), ("Jenner JR7-D", 12, 2), ("Jenner JR7-D", 23, 5),
        ("Jenner JR7-D", 32, 7), ("Jenner JR7-D", 32, 9), ("Jenner JR7-D", 45, 2),
        ("Jenner JR7-D", 75, 12), ("Jenner JR7-D", 75, 14), ("Jenner JR7-D", 75, 25),
        ("Hunchback HBK-4G", 11, 3), ("Hunchback HBK-4G", 26, 7), ("Hunchback HBK-4G", 39, 4),
    }

    def test_the_merged_closing_rule_differs(self, monkeypatch):
        """Under the merged Java's closing incentive and square-up (T-214)
        the pre-merge records no longer replay as pinned: the ``closing``
        switch is load-bearing."""
        from tests.sim_validation.pre_merge import merged_closing
        merged_closing(monkeypatch)
        assert len(_java_cases()) == JAVA_AT_BEST_MERGED["closing"]

    def test_the_merged_unmoved_rule_differs(self, monkeypatch):
        """Under the merged Java's unmoved-enemy discounts (T-332)
        the pre-merge records no longer replay as pinned: the ``unmoved``
        switch is load-bearing."""
        from tests.sim_validation.pre_merge import merged_unmoved
        merged_unmoved(monkeypatch)
        assert len(_java_cases()) == JAVA_AT_BEST_MERGED["unmoved"]

    def test_the_merged_physical_rule_differs(self, monkeypatch):
        """Under the merged Java's physical path terms (T-213: best of kick /
        punches / club, the priced threat, no gate) the pre-merge records no
        longer replay as pinned: the ``physical`` switch is load-bearing."""
        from tests.sim_validation.pre_merge import merged_physical
        merged_physical(monkeypatch)
        assert len(_java_cases()) == JAVA_AT_BEST_MERGED["physical"]

    def test_the_merged_hold_rule_differs(self, monkeypatch):
        """Under the merged Java's position-hold credit (T-331: a zero-hex
        path in contact earns its exchange) the pre-merge records no longer
        replay as pinned: the ``hold`` switch is load-bearing."""
        from tests.sim_validation.pre_merge import merged_hold
        merged_hold(monkeypatch)
        assert len(_java_cases()) == JAVA_AT_BEST_MERGED["hold"]

    def test_fixture_size(self, java_cases):
        units = {c[0]["unit"] for c in java_cases}
        assert units == {"Jenner JR7-D", "Hunchback HBK-4G"}
        # 483 on the RL move list (before 2026-11-26), 500 on her own paths;
        # 608 with the unmoved-enemy estimate (2026-11-28), 613 with the facing
        # term on Java's Coords.direction (2026-11-28): Java's move is at the
        # sim's best rank in more decisions; 614 with the leg actuator hits
        # of the reconstructed units one by one (reconstruct_unit, 2026-12-07)
        assert len(java_cases) == 614

    def test_keys_do_not_put_a_jointly_tied_move_above_java(self, java_cases):
        above = set()
        for d, moves, keys, ji, comp, _, _ in java_cases:
            if any(keys[i][1:] > keys[ji][1:] for i in comp):
                above.add((d["unit"], d["seed"], d["round"]))
        assert above == set(self.KNOWN_ABOVE)

    def test_hexes_moved_is_javas_on_every_move_java_made(self):
        """The second key, pinned on Java: on every stored decision in which
        the sim has Java's move (end hex, facing, mode and MP), one of those
        sim moves has Java's hexes moved (``delta_distance`` =
        ``MovePath.getHexesMoved()``; a forward and a backward path to the same
        end may both be there, as in Java). Before the port 3 decisions failed:
        backward paths with a forward fallback step at the board edge (sim 2,
        Java 1). On the re-collected fixture four of Java's moves have fewer
        hexes than every sim move with their end, mode and MP (``KNOWN_HEXES``:
        paths of another list of hers); any other miss fails."""
        meta, decs = load_fixture()
        same = 0
        missing, absent = set(), set()
        for d in decs:
            j = d["java"]
            if j["prone"]:
                continue
            moves, _keys, _ji = sim_ranking(d, meta["board"])
            mode = _java_mode(j["moved"])
            made = [m for m in moves
                    if (m["dest_x"], m["dest_y"], m["facing"]) == (j["x"], j["y"], j["facing"])
                    and _sim_mode(m, d["opp"]["mp_walk"]) == mode
                    and m["mp_used"] == j["mp_used"]]
            if not made:
                absent.add((d["unit"], d["seed"], d["round"]))
                continue
            same += 1
            if j["delta_distance"] not in {m["hexes_moved"] for m in made}:
                fewer = all(j["delta_distance"] < m["hexes_moved"] for m in made)
                missing.add((d["unit"], d["seed"], d["round"]) if fewer else
                            (d["unit"], d["seed"], d["round"], j["delta_distance"],
                             tuple((m["hexes_moved"], m["path"]) for m in made)))
        assert missing == self.KNOWN_HEXES
        assert absent == self.ABSENT
        assert same == 698

    def test_fully_visible_ties(self, java_cases):
        """Decisions whose whole Java tie is in the log (a lower rank among the
        five lines) and covers every sim-tied end state: Java's choice is
        first under the sim's keys, every time."""
        n = 0
        for d, moves, keys, ji, comp, jr, jtied in java_cases:
            best = keys[ji][0]
            sim_tied = {(m["dest_x"], m["dest_y"], m["facing"])
                        for m, k in zip(moves, keys) if k[0] == best}
            if not any(t["rank"] < jr["top"][0]["rank"] for t in jr["top"]) or not sim_tied <= jtied:
                continue
            n += 1
            assert all(keys[i][1:] <= keys[ji][1:] for i in comp), (d["seed"], d["round"])
        assert n >= 60

    def test_keys_have_bite(self, java_cases):
        """Negative control: the first tied move in enumeration order (the sim's
        rule before the tie-break port) is not Java's in many of these
        decisions. (On the RL move list it was the stand-still move in some of
        them; her own candidates seldom hold that path.)"""
        wrong = 0
        for d, moves, keys, ji, comp, _, _ in java_cases:
            best = keys[ji][0]
            first = next(i for i, k in enumerate(keys) if k[0] == best)
            wrong += keys[first][1:] < keys[ji][1:]
        # 137 before the unmoved-enemy estimate, 154 before the facing term
        # 152 before the 614th case (2026-12-07)
        assert wrong == 153


class TestOneLeg:
    def test_prone_on_one_leg_stands(self):
        """Prone on one leg every option is in the hex: stay down, turn lying
        down, or stand at a facing. Her candidates (princess_paths): the six
        stands twice (the forward and the backward pass each end on them), the
        stay and the turns one hexside either way. Staying, the turn that keeps
        her within the facing tolerance and standing at a facing within it tie
        on rank, hexes moved (0) and expected damage, so the first in her list
        wins: a stand, in both lists (Java's old Princess, identity-hash ties,
        stood in 16 of 18 such decisions read,
        docs/experiments/2026-11-25-leg-rule-removal.md)."""
        from tests.test_leg_loss import _game, _lose
        from megamek_gym.sim.unit import Location
        g = _game()
        opp, rl = g.opp_unit, g.rl_unit
        opp.prone = True
        _lose(opp, Location.RL)
        # her unit paths (what the game ranked until the MoveToContact port,
        # 2026-11-28, and still ranks while a path has expected damage)
        from megamek_gym.sim import princess_paths as pp
        cands = pp.candidate_paths(opp, g.board, [rl])
        moves = pp.validate_paths(cands, opp, g.board, (rl.x, rl.y)) or cands
        assert len(moves) == 15 and sum(bool(m.get("prone")) for m in moves) == 3
        args = (moves, princess_view(opp), princess_view(rl), g.board, g.board_hexes,
                g.los_table, True, None, set())
        keys = princess._order_keys(*args)
        tied = [i for i, k in enumerate(keys) if k == max(keys)]
        assert len(tied) == 8 and sum(bool(moves[i].get("prone")) for i in tied) == 2
        assert tied[0] == 2 and not moves[select_move(*args)].get("prone")
        # In this state (the RL unit three hexes away and unmoved) none of them
        # has expected damage, so the game ranks her long-range list
        # (MoveToContact, princess_longrange): the get-up path, its
        # decorations (the stands again, once per search) and the 15 unit
        # paths, all "similar".
        moves = g._opponent_moves(opp)
        assert g._princess_choice[0].behavior == "MoveToContact"
        assert len(moves) == 27 and sum(bool(m.get("prone")) for m in moves) == 3
        args = (moves, princess_view(opp), princess_view(rl), g.board, g.board_hexes,
                g.los_table, True, None, set())
        keys = princess._order_keys(*args)
        tied = [i for i, k in enumerate(keys) if k == max(keys)]
        assert len(tied) == 14 and sum(bool(moves[i].get("prone")) for i in tied) == 2
        assert tied[0] == 0 and not moves[select_move(*args)].get("prone")


# ---------------------------------------------------------------------------
# Java's jump search: depth getJumpMP(), the jump itself getJumpMPWithTerrain
# ---------------------------------------------------------------------------

class TestJumpSearchDepth:
    """``princess_paths.java_jump_order``'s search runs to ``getJumpMP()``
    (``ShortestPathFinder.newInstanceOfOneToAll(jumpMP)``,
    PathEnumerator.java:345-353; STANDARD: every working jet, submerged or
    not, Mek.java:1796-1802 = ``Unit.jump_mp``), while a step is a jump, held
    to the altitude cap, only up to ``getJumpMPWithTerrain()`` (MoveStep.java:
    2310-2320, :4297-4304); past it the step is ``MOVE_ILLEGAL``
    (``compileIllegal`` starts there, :1808) and ``isMovementPossible`` holds it
    to the ground rule's elevation change (:4093-4135). Counts computed from
    that rule, not live (no Java collection has a jumper with a leg jet in
    water)."""

    def _jenner(self, x, y):
        from tests.test_water_jump import DOWNTOWN, JENNER, _board, _unit
        from megamek_gym.sim.unit import Location
        dt = _board(DOWNTOWN)
        u = _unit(JENNER, x, y)
        # one torso jet destroyed, one moved to a leg (no supported unit has
        # one): getJumpMP() 4, in depth 1 the torso jets only, 3
        u.jump_jets_remaining = {Location.LT: 1, Location.RT: 2, Location.RL: 1}
        return dt, u

    @staticmethod
    def _start_alt(dt, x, y):
        return dt._elev[x][y] + dt._bldg_roof[x][y] - dt._depth[x][y]

    def test_depth_one_water_searches_past_the_jump(self):
        from megamek_gym.sim import princess_paths as pp
        from megamek_gym.sim.movement import jump_mp_with_terrain
        dt, u = self._jenner(7, 7)
        assert dt.water_depth(7, 7) == 1
        assert (u.jump_mp, jump_mp_with_terrain(u, dt)) == (4, 3)
        cap = self._start_alt(dt, 7, 7) + 3
        javas = pp._jump_node_order(dt, 7, 7, u.facing, 4, cap, 3)
        jump_only = pp._jump_node_order(dt, 7, 7, u.facing, 3, cap, 3)
        # 240 nodes (map capacity 512) where a search to the jump's own 3 MP
        # holds 168 (capacity 256); 72 of them 4 hexes out (ground-rule steps)
        assert (len(javas), len(jump_only)) == (240, 168)
        assert sum(dt.hex_distance(7, 7, x, y) == 4 for x, y, _f in javas) == 72
        assert set(jump_only) < set(javas)
        moves = [m for m in pp.candidate_paths(u, dt, []) if m.get("is_jump")]
        assert len(moves) == 156
        assert max(dt.hex_distance(7, 7, m["dest_x"], m["dest_y"]) for m in moves) == 3
        got = [(m["dest_x"], m["dest_y"], m["facing"]) for m in moves]
        assert got == sorted(got, key=javas.__getitem__)
        # the capacity changes the order: the 3-MP search's would be another
        assert got != sorted(got, key=jump_only.__getitem__)

    def test_dry_start_unchanged(self):
        """Out of water both MP are the same: the search is the jump's."""
        from megamek_gym.sim import princess_paths as pp
        from megamek_gym.sim.movement import jump_mp_with_terrain
        dt, u = self._jenner(6, 8)
        assert u.jump_mp == jump_mp_with_terrain(u, dt) == 4
        cap = self._start_alt(dt, 6, 8) + 4
        assert pp._jump_node_order(dt, 6, 8, u.facing, 4, cap, 4) == \
            pp._jump_node_order(dt, 6, 8, u.facing, 4, cap)


class TestJumpOrderMemo:
    """``princess_paths._jump_node_order``'s memo: shared by the snapshots of a
    pristine board, on the board object itself once its terrain changed."""

    DOWNTOWN = "Map Set 6/16x17 City (Downtown)"
    # the building block west of the Jenner's jump start (1, 2)
    BLOCK = ((1, 3), (2, 3), (2, 4), (3, 3), (3, 4))

    def _game(self):
        g = _order_game("Jenner JR7-D", self.DOWNTOWN).clone(0)
        u = g.opp_unit
        u.x, u.y, u.facing = 1, 2, 2
        return g

    @staticmethod
    def _order(game):
        from megamek_gym.sim import princess_paths as pp
        from megamek_gym.sim.movement import _enumerate_jump_moves
        u = game.opp_unit
        return [(m["dest_x"], m["dest_y"], m["facing"])
                for m in pp.java_jump_order(_enumerate_jump_moves(u, game.board), u, game.board)]

    def test_memo_of_a_changed_board_dies_with_it(self):
        import gc
        import weakref
        g = self._game()
        for h in self.BLOCK:
            g.board.collapse_building(*h)
        assert g.board._terrain_generation == 5
        assert self._order(g)
        ref = weakref.ref(g.board)
        del g
        gc.collect()
        assert ref() is None

    def test_collapse_then_clone_recomputes(self):
        """After a collapse a clone (its own snapshot, the generation kept)
        orders the jumps for the changed terrain: what a memo-less search
        gives, not the pristine board's order."""
        g = self._game()
        pristine = self._order(g)
        for h in self.BLOCK:
            g.board.collapse_building(*h)
        c = g.clone(0)
        assert c.board is not g.board and c.board._terrain_generation == 5
        got = self._order(c)
        assert c.board.__dict__.pop("_jump_orders")[0] == 5    # on the board
        assert got == self._order(c)                    # recomputed from scratch
        assert (len(pristine), len(got)) == (120, 150)  # the block no longer caps the jump
        assert self._order(g) == got                    # the live board alike

    def test_pristine_snapshots_share(self):
        from megamek_gym.sim import princess_paths as pp
        g = self._game()
        self._order(g)
        c = g.clone(0)
        assert c.board._terrain_generation == 0
        n = len(pp._JUMP_ORDER_CACHE[id(g.board._hexes)][1])
        self._order(c)
        assert len(pp._JUMP_ORDER_CACHE[id(c.board._hexes)][1]) == n
        assert "_jump_orders" not in c.board.__dict__


# ---------------------------------------------------------------------------
# java.util.HashMap iteration order (movement._java_node_order)
# ---------------------------------------------------------------------------

def _hashmap_iteration(keys: list) -> tuple[list, bool]:
    """A ``java.util.HashMap`` (default constructor) of distinct *keys* put
    in order, as linked-list bins (``putVal``: append to the bin; the 9th key
    of a bin calls ``treeifyBin``, which resizes a table under 64 and
    treeifies otherwise; then ``++size > threshold`` resizes; ``resize``
    splits each bin keeping its order). Returns (iteration order, treeified)."""
    from megamek_gym.sim.movement import _java_hash_coords_facing

    def spread(k):
        h = _java_hash_coords_facing(*k) & 0xFFFFFFFF
        return h ^ (h >> 16)

    cap, thr = 16, 12
    table = [[] for _ in range(cap)]
    treeified = False

    def resize():
        nonlocal cap, thr, table
        cap, thr = cap * 2, thr * 2
        new = [[] for _ in range(cap)]
        for b in table:
            for k in b:
                new[spread(k) & (cap - 1)].append(k)
        table = new

    size = 0
    for k in keys:
        b = table[spread(k) & (cap - 1)]
        b.append(k)
        if len(b) >= 9:
            if cap < 64:
                resize()
            else:
                treeified = True
        size += 1
        if size > thr:
            resize()
    return [k for b in table for k in b], treeified


class TestJavaHashMapOrder:
    def test_early_resize_moves_the_capacity(self):
        """Nine keys of one bin in a table of 16 resize it to 32 although ten
        keys would fit 16: the order is the 32 table's."""
        from megamek_gym.sim import movement as mv
        keys = [(5, 9, 2)] + [(i, i, 0) for i in range(5)] + [(16 + i, i, 0) for i in range(4)]
        nodes = dict.fromkeys(keys)
        assert len({mv._java_hash_coords_facing(*k) & 15 for k in keys[1:]}) == 1
        assert mv._java_hashmap_capacity(
            [(h := mv._java_hash_coords_facing(*k) & 0xFFFFFFFF) ^ (h >> 16) for k in keys]) == 32
        javas, treeified = _hashmap_iteration(keys)
        assert not treeified
        assert mv._java_node_order(nodes) == javas
        # the size rule alone (a table of 16) would give another order
        assert sorted(range(10), key=lambda i: (
            mv._java_hash_coords_facing(*keys[i]) & 15, i)) != [keys.index(k) for k in javas]

    def test_matches_the_model_on_board_like_sets(self):
        """Insertion-ordered (x, y, facing) sets of every size up to a board's:
        the linked-list model's order, no treeified bin."""
        import random
        from megamek_gym.sim import movement as mv
        rng = random.Random(7)
        allk = [(x, y, f) for x in range(16) for y in range(17) for f in range(6)]
        for n in (1, 12, 13, 24, 25, 48, 49, 200, 1000, len(allk)):
            keys = rng.sample(allk, n)
            javas, treeified = _hashmap_iteration(keys)
            assert not treeified
            assert mv._java_node_order(dict.fromkeys(keys)) == javas

    def test_treeified_bin_runs_the_tree_simulation(self):
        """A 9th key in one bin of a table of 64 treeifies it: the order is the
        whole-table simulation's (``_java_hashmap_tree_order``; checked against
        the real ``HashMap`` in ``tests/test_hashmap_order.py``), no warning."""
        import warnings
        from megamek_gym.sim import movement as mv

        def bin64(k):
            h = mv._java_hash_coords_facing(*k) & 0xFFFFFFFF
            return (h ^ (h >> 16)) & 63
        grid = [(x, y, f) for x in range(16) for y in range(17) for f in range(6)]
        same = [k for k in grid if bin64(k) == 5][:9]      # one bin of the 64 table
        fill, seen = [], {5}                               # 25 keys: a table of 64
        for k in grid:
            if len(fill) < 25 and bin64(k) not in seen:
                fill.append(k)
                seen.add(bin64(k))
        keys = fill + same
        assert len(keys) == 34 and len({bin64(k) for k in same}) == 1
        assert _hashmap_iteration(keys)[1]
        spread = [(h := mv._java_hash_coords_facing(*k) & 0xFFFFFFFF) ^ (h >> 16) for k in keys]
        assert mv._java_hashmap_capacity(spread) is None
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            got = mv._java_node_order(dict.fromkeys(keys))
        assert got == [keys[i] for i in mv._java_hashmap_tree_order(spread)]
