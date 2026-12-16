"""Princess's order among equally ranked paths (Java ``RankedPath.compareTo``).

Java's ``PathRanker.rankPaths`` keeps the ranked paths in a reverse-ordered
``TreeSet`` and moves along ``first()`` (PathRanker.java:124, 286): the highest
rank, then the most hexes moved, then the most expected damage
(RankedPath.java:88-106), then the sign of an identity hash (:107) — the
sim's stand-in for that last key is ``princess.tie_break_key``, a uniform
pick among the moves still tied (a modelling choice, not Java's rule).

``TestJavaTieBreak`` pins the deterministic keys on real-Princess decisions
from Java games (``tests/data/princess_tie_states.json.gz``, written by
``tools/validation/princess_tie_states.py``).
"""
from __future__ import annotations

import gzip
import json
import random
from pathlib import Path

import pytest

from megamek_gym.sim.princess_physical import princess_view
from megamek_gym.sim import princess
from megamek_gym.sim.game import Game
from megamek_gym.sim.movement import enumerate_moves
from megamek_gym.sim.princess import TieBreak, rank_moves, select_move, tie_break_key
from megamek_gym.sim.princess_paths import candidate_paths, validate_paths

FIXTURE = Path(__file__).parent / "data" / "princess_tie_states.json.gz"


def _move(i, rank, hexes, dmg):
    return {"dest_x": i, "dest_y": 0, "facing": 0, "mp_used": hexes, "hexes_moved": hexes,
            "_rank": rank, "_dmg": dmg}


@pytest.fixture
def scored(monkeypatch):
    """score_move_parts read off the move dicts (rank, expected damage)."""
    monkeypatch.setattr(princess, "score_move_parts",
                        lambda m, *a, **k: (m["_rank"], m["_dmg"]))

    def pick(moves, tie_break=None):
        return select_move(moves, {}, {}, None, [], None, tie_break=tie_break)

    def order(moves, tie_break=None):
        return rank_moves(moves, {}, {}, None, [], None, tie_break=tie_break)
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
        assert pick(moves, TieBreak(1, 1, 0)) == 1

    def test_expected_damage_breaks_equal_hexes(self, scored):
        pick, _ = scored
        moves = [_move(0, 5.0, 3, 1.0), _move(1, 5.0, 3, 2.5), _move(2, 5.0, 3, 2.0)]
        assert pick(moves) == 1

    def test_exact_equality_only(self, scored):
        """Java compares the doubles with ``<``: no tolerance."""
        pick, _ = scored
        moves = [_move(0, 5.0, 0, 0.0), _move(1, 5.0 - 1e-12, 4, 0.0)]
        assert pick(moves) == 0

    def test_without_context_first_of_fully_tied(self, scored):
        pick, order = scored
        moves = [_move(i, 5.0, 3, 1.0) for i in range(4)]
        assert pick(moves) == 0
        assert order(moves) == [0, 1, 2, 3]

    def test_rank_moves_follows_the_order(self, scored):
        pick, order = scored
        moves = [_move(0, 1.0, 0, 0.0), _move(1, 5.0, 2, 1.0), _move(2, 5.0, 3, 0.0),
                 _move(3, 5.0, 3, 1.0), _move(4, 6.0, 0, 0.0)]
        assert order(moves) == [4, 3, 2, 1, 0]
        assert order(moves)[0] == pick(moves)

    def test_last_key_spreads_over_the_fully_tied(self, scored):
        """With a decision context every fully tied move gets picked in some
        decisions, and the deterministic keys still decide first."""
        pick, order = scored
        moves = [_move(i, 5.0, 3, 1.0) for i in range(4)] + [_move(9, 5.0, 2, 9.0)]
        picks = [pick(moves, TieBreak(7, r, 0)) for r in range(1, 200)]
        assert set(picks) == {0, 1, 2, 3}
        for r in (1, 2, 3):
            ctx = TieBreak(7, r, 0)
            assert order(moves, ctx)[0] == pick(moves, ctx)
            assert order(moves, ctx)[-1] == 4

    def test_last_key_is_a_function_of_move_and_context(self):
        m = _move(3, 0.0, 2, 0.0)
        ctx = TieBreak(11, 4, 0)
        assert tie_break_key(m, ctx) == tie_break_key(dict(m, path=((1, 1),)), ctx)
        assert tie_break_key(m, ctx) != tie_break_key(m, TieBreak(11, 5, 0))
        assert tie_break_key(m, ctx) != tie_break_key(m, TieBreak(12, 4, 0))
        assert tie_break_key(m, None) == 0


class TestGameWiring:
    def test_tie_seed_draws_no_dice(self):
        g = Game(rng=random.Random(5))
        g.reset(seed=5)
        fresh = random.Random(5)
        fresh_state = fresh.getstate()
        g2 = Game(rng=random.Random(0))
        g2.reset(seed=5)
        assert g.princess_tie_seed == g2.princess_tie_seed
        # the seed is read before the round opens; the RNG is the plain seeded stream
        g3 = Game()
        g3.rng = random.Random(5)
        from megamek_gym.sim.game import _tie_seed
        assert _tie_seed(g3.rng) == g.princess_tie_seed
        assert g3.rng.getstate() == fresh_state

    def test_seed_differs_between_games(self):
        a, b = Game(), Game()
        a.reset(seed=1)
        b.reset(seed=2)
        assert a.princess_tie_seed != b.princess_tie_seed

    def test_clone_keeps_the_seed(self):
        g = Game()
        g.reset(seed=3)
        assert g.clone(99).princess_tie_seed == g.princess_tie_seed

    def test_game_selection_is_select_move_with_context(self):
        g = Game(rng=random.Random(3))
        g.reset(seed=3)
        opp = g.opp_units[0]
        moves = enumerate_moves(opp, g.board, [g.rl_unit])
        args = (moves, princess_view(opp), princess_view(g.rl_unit), g.board, g.board_hexes,
                g.los_table)
        kw = dict(enemy_has_moved=True, friends_coords=None, enemy_reachable_hexes=set(),
                  tie_break=g.princess_tie_break(opp))
        assert g._select_opponent_move(opp, moves, rl_has_moved=True) == select_move(*args, **kw)
        assert rank_moves(*args, **kw)[0] == select_move(*args, **kw)


# ---------------------------------------------------------------------------
# Real Princess (Java) decisions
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
    def test_prone_on_one_leg_stands_in_most_decisions(self):
        """Prone on one leg every option is in the hex: stay down, turn lying
        down, or stand at a facing. Her candidates (princess_paths): the six
        stands twice (the forward and the backward pass each end on them), the
        stay and the turns one hexside either way. Staying, the turn that keeps
        her within the facing tolerance and standing at a facing within it tie
        on rank, hexes moved (0) and expected damage, so the last key decides:
        Java's Princess stood in 16 of 18 such decisions read
        (docs/experiments/2026-11-25-leg-rule-removal.md); the stand-in picks
        uniformly among the tied paths (six stands, two that stay down)."""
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
        stood = sum(not moves[select_move(*args, tie_break=TieBreak(s, 3, 0))].get("prone")
                    for s in range(200))
        assert stood == 148                     # of 200 decision contexts (3 / 4 expected)
        # In this state (the RL unit three hexes away and unmoved) none of them
        # has expected damage, so the game ranks her long-range list
        # (MoveToContact, princess_longrange): the get-up path, its
        # decorations (the stands again, once per search) and the 15 unit
        # paths, all "similar". More entries stand, so she stands more often.
        moves = g._opponent_moves(opp)
        assert g._princess_choice[0].behavior == "MoveToContact"
        assert len(moves) == 27 and sum(bool(m.get("prone")) for m in moves) == 3
        args = (moves, princess_view(opp), princess_view(rl), g.board, g.board_hexes,
                g.los_table, True, None, set())
        keys = princess._order_keys(*args)
        tied = [i for i, k in enumerate(keys) if k == max(keys)]
        assert len(tied) == 14 and sum(bool(moves[i].get("prone")) for i in tied) == 2
        stood = sum(not moves[select_move(*args, tie_break=TieBreak(s, 3, 0))].get("prone")
                    for s in range(200))
        assert stood == 169                     # 12 of the 14 tied entries stand
