"""The RL legal-move list against Java on the state classes fixed 2026-11-29 (no JVM).

``tests/data/legal_list_states.json.gz`` (``tools/validation/legal_list_states.py``)
holds every state of those classes in the Java state corpus (megamek
``ce1c938d5f``; docs/experiments/2026-11-29-java-state-corpus.md).  Each class
is compared in both directions and exactly; an exception is pinned by state
with its cause.  The whole lists of a stratified sample are compared by
``tests/test_java_corpus.py``.

* ``TestProneJump`` — mechanism 2: a prone unit with jump jets is offered
  GET_UP + jump (RLBotClient.java:1504-1512), and the move is executed as
  Java's ``MovePathHandler`` does.
* ``TestGyroProne`` — mechanism 11: a prone unit with a destroyed gyro is
  offered the stay (and, at run MP 1, the get-up), not a turn lying down.
* ``TestProneWaterRoll`` — mechanism 6: the success probability of a prone
  start's path has no water-entry roll (Java's number); the roll is made
  when the move is executed, as on Java's server.
* ``TestStructureMass`` — mechanism 3: Java's collapse filter counts the mass
  of the units on the roof / bridge deck, the mover's own at its start hex.
* ``TestBridgeEntry`` — mechanism 4: no run onto a bridge over water but as a
  pavement step (MoveStep.java:3455-3475).
"""
from __future__ import annotations

import gzip
import json
import random
from collections import Counter
from functools import lru_cache
from pathlib import Path

import pytest

from megamek_gym.sim import movement
from megamek_gym.sim.game import Game
from megamek_gym.sim.heat import apply_heat
from megamek_gym.sim.movement import enumerate_moves
from megamek_gym.sim.unit import UNIT_TEMPLATES, Unit
from tests.sim_validation import corpus as C

FIXTURE = Path(__file__).parent / "data" / "legal_list_states.json.gz"

pytestmark = pytest.mark.skipif(
    not FIXTURE.exists() or not (C.REPO.parent / "megamek").exists() and not (C.REPO / "megamek").exists(),
    reason="fixture or the megamek board files are missing")

JENNER = "Jenner JR7-D"


@lru_cache(maxsize=1)
def _fixture() -> dict:
    with gzip.open(FIXTURE, "rt") as f:
        return json.load(f)


def _units(st: dict):
    """(the acting unit, the enemies) of a fixture state, rebuilt as the
    corpus comparators rebuild them (Java's walk MP imposed)."""
    ju = next(u for u in st["units"] if u["id"] == st["active"])
    me = C.rebuild_unit(ju)
    enemies = [C.rebuild_unit(u) for u in st["units"]
               if u["id"] != st["active"] and u.get("crit_state") is not None
               and C.unit_name(u) in UNIT_TEMPLATES]
    return me, enemies


def _sim_moves(st: dict) -> list[dict]:
    me, enemies = _units(st)
    return enumerate_moves(me, C.board_for(st["board"]), enemies or None)


def _sid(st: dict) -> str:
    return f"{st['g']}:{st['i']}"


class _Dice:
    """Scripted d6 values, then a seeded stream (the dice of a fall, which
    the record does not hold); ``scripted_left`` tells whether the scripted
    part was consumed exactly."""

    def __init__(self, dice):
        self.dice = list(dice)
        self.rest = random.Random(0)
        self.extra = 0

    def randint(self, a, b):
        if self.dice:
            return self.dice.pop(0)
        self.extra += 1
        return self.rest.randint(a, b)

    def choice(self, items):
        return self.rest.choice(items)

    def random(self):
        return self.rest.random()


def _two(total: int) -> list[int]:
    a = min(6, total - 1)
    return [a, total - a]


def _game(st: dict):
    me, enemies = _units(st)
    board = C.board_for(st["board"])
    game = Game(rl_unit_name=C.unit_name(next(u for u in st["units"] if u["id"] == st["active"])),
                opponent_unit_names=JENNER, board=board)
    game.reset(seed=1)
    moves = enumerate_moves(me, game.board, enemies or None)
    return game, me, moves


# ---------------------------------------------------------------------------
# Mechanism 2: a prone unit with jump jets
# ---------------------------------------------------------------------------

#: Java-only jump moves left, by state.  One state: the six facings of the hex
#: of an enemy lying at the bottom of depth-1 water (Java's elevation -1), a
#: hex the sim's stacking rule keeps a jump off -- the corpus entry's mechanism
#: 17 (jump onto the enemy's hex), cause unverified, not this rule.
BRIDGE_JAVA_OFF_PAVEMENT = (2841, 425)     # paths; of them as the first step
# (12, 128) before the RL list's water-run and deck-to-water rules (2026-12-01,
# branch rl-list-legal): 10 of those end states had only an illegal run into
# water left in the sim's list
BRIDGE_RULED_OUT_LISTED = (0, 163)
# of 2,331: 10 on another path in the sim (path identity); 8 until 2026-12-01 --
# two Java variants of skid/bf2_locust_0.json.gz:20 the sim now carries through
# (3, 7) instead of Java's (2, 8): ties at a node of the Java-order search
# resolve otherwise once the deck-to-water steps are no longer queued
PRONE_WATER_COMPARED = 2803
PRONE_JUMPS_INTO_WATER = 1848
PRONE_JUMP_JAVA_ONLY: dict = {}


def _jump_rows(moves: list[dict]) -> list[list]:
    return sorted([m["dest_x"], m["dest_y"], m["facing"], m["mp_used"], m["hexes_moved"],
                   round(m["success_probability"], 12)] for m in moves if m.get("is_jump"))


def _jump_diff(states, enumerate_fn=_sim_moves):
    """{state: (sim-only rows, Java-only rows)} of the states whose jump
    moves (hex, facing, MP, hexes, success probability) are not Java's."""
    out = {}
    for st in states:
        sim = _jump_rows(enumerate_fn(st))
        java = sorted([*j[:5], round(j[5], 12)] for j in st["jumps"])
        if sim != java:
            out[_sid(st)] = ([r for r in sim if r not in java], [r for r in java if r not in sim])
    return out


class TestProneJump:
    def test_fixture(self):
        fx = _fixture()
        assert fx["meta"]["megamek"] == ["6463b6e96d"]
        states = fx["prone_jump"]
        assert len(states) == 674
        assert sum(bool(st["jumps"]) for st in states) == 97      # the rest: Java offers no jump
        assert sum(len(st["jumps"]) for st in states) == 14322
        assert {C.unit_name(next(u for u in st["units"] if u["id"] == st["active"])) for st in states} == {
            JENNER, "UrbanMech UM-R60"}
        assert len({st["board"] for st in states}) == 5
        # states with a roll in Java's number, and with a get-up step of 1 MP: none
        assert sum(any(j[5] < 1.0 for j in st["jumps"]) for st in states) == 60

    def test_jump_moves_are_javas(self):
        """Every prone state: the jump moves offered, their MP (get-up step
        included), hexes and success probability -- nothing missing, nothing
        extra, but for the pinned state."""
        diff = _jump_diff(_fixture()["prone_jump"])
        assert {sid: java_only for sid, (_sim_only, java_only) in diff.items()} == PRONE_JUMP_JAVA_ONLY
        assert all(not sim_only for sim_only, _java_only in diff.values())

    def test_no_jump_without_the_get_up_mp(self):
        """Control, sim-only: the get-up step's MP left out of the jump (the
        jump reaches its whole jump MP) -- states get moves Java does not offer."""
        from megamek_gym.sim import inside
        real, real_inside = movement._enumerate_jump_moves, inside.jump_moves

        def no_cost(st):
            # (on a board with buildings the jumps are ``inside.jump_moves``', T-741)
            def fn(unit, board, enemy_xy=None, stand_cost=0, occupant=None, **kw):
                return real(unit, board, enemy_xy=enemy_xy, stand_cost=0, occupant=occupant, **kw)

            def fn_inside(unit, board, enemy_xy=None, stand_cost=0, occupant=None, **kw):
                return real_inside(unit, board, enemy_xy=enemy_xy, stand_cost=0,
                                   occupant=occupant, **kw)
            movement._enumerate_jump_moves, inside.jump_moves = fn, fn_inside
            try:
                return _sim_moves(st)
            finally:
                movement._enumerate_jump_moves, inside.jump_moves = real, real_inside
        diff = _jump_diff([st for st in _fixture()["prone_jump"] if st["jumps"]], no_cost)
        assert sum(bool(sim_only) for sim_only, _ in diff.values()) == 97

    def test_jump_missing_under_the_old_rule(self):
        """Control, Java-only: no jump for a prone unit (the rule before
        2026-11-29) -- every state Java offers a jump in misses moves, and no
        state gains one."""
        from megamek_gym.sim import inside
        real, real_inside = movement._enumerate_jump_moves, inside.jump_moves

        def old_rule(st):
            # (on a board with buildings the jumps are ``inside.jump_moves``', T-741)
            def fn(unit, board, enemy_xy=None, stand_cost=0, occupant=None, **kw):
                return [] if unit.prone else real(unit, board, enemy_xy=enemy_xy,
                                                  occupant=occupant, **kw)

            def fn_inside(unit, board, enemy_xy=None, stand_cost=0, occupant=None, **kw):
                return [] if unit.prone else real_inside(unit, board, enemy_xy=enemy_xy,
                                                         occupant=occupant, **kw)
            movement._enumerate_jump_moves, inside.jump_moves = fn, fn_inside
            try:
                return _sim_moves(st)
            finally:
                movement._enumerate_jump_moves, inside.jump_moves = real, real_inside
        diff = _jump_diff([st for st in _fixture()["prone_jump"] if st["jumps"]], old_rule)
        assert sum(bool(java_only) for _, java_only in diff.values()) == 97
        assert all(not sim_only for sim_only, _ in diff.values())

    def test_get_up_step_must_be_legal(self):
        """GET_UP is typed by the walk / run MP before START_JUMP makes the
        path a jump; an illegal GET_UP makes every later step illegal
        (MoveStep.java:2649-2652): no run MP for it, no jump; a destroyed
        gyro, or both arms and a leg gone, likewise."""
        board = C.board_for("Map Set 6/16x17 Woodland")
        unit = Unit(UNIT_TEMPLATES[JENNER], 0, 0)
        unit.x, unit.y, unit.facing, unit.prone = 8, 8, 0, True
        assert any(m.get("is_jump") for m in enumerate_moves(unit, board))
        unit._mp_walk_override = 0
        assert unit.run_mp == 0 and unit.jump_mp == 5
        assert not any(m.get("is_jump") for m in enumerate_moves(unit, board))
        unit._mp_walk_override = None
        unit.gyro_hits = 2
        assert not any(m.get("is_jump") for m in enumerate_moves(unit, board))

    def test_one_mp_get_up(self):
        """GetUpStep.java:61: the step costs 1 MP for a unit with run MP 1 (a
        mek on one leg), so the jump reaches one hex further. Such a unit
        lands on a roll of 10 (+5 for the leg), under the 0.3 tolerance: the
        list offers none of them."""
        from megamek_gym.sim.unit import Location
        board = C.board_for("Map Set 6/16x17 Woodland")
        unit = Unit(UNIT_TEMPLATES[JENNER], 0, 0)
        unit.x, unit.y, unit.facing, unit.prone = 8, 8, 0, True
        unit.loc_destroyed[Location.LL] = True
        assert (unit.run_mp, unit.jump_mp) == (1, 5)
        jumps = movement._enumerate_jump_moves(unit, board, stand_cost=1)
        assert max(m["hexes_moved"] for m in jumps) == 4
        assert all(m["mp_used"] == m["hexes_moved"] + 1 for m in jumps)
        assert all(m["success_probability"] < 0.3 for m in jumps)
        assert not any(m.get("is_jump") for m in enumerate_moves(unit, board))

    # -- execution ---------------------------------------------------------

    def test_fixture_exec(self):
        ex = _fixture()["prone_jump_exec"]
        assert [e["kind"] for e in ex].count("jumped") == 4
        assert [e["kind"] for e in ex].count("failed to get up, no further turn") == 2

    def _run(self, st: dict, dice: list[int], dest=None):
        game, me, moves = _game(st)
        after = st["after"]
        if dest is None:
            dest = (after["x"], after["y"])
        cands = [i for i, m in enumerate(moves) if m.get("is_jump")
                 and (m["dest_x"], m["dest_y"]) == tuple(dest)
                 and (after["prone"] or m["facing"] == after["facing"] or st["kind"] != "jumped")]
        assert cands, _sid(st)
        game.rng = _Dice(dice)
        info = game._execute_move(me, moves, cands[0], None)
        return game, me, moves[cands[0]], info

    def test_jumps_as_java_made_them(self):
        """The four jumps from prone in Java's record: with Java's dice the
        unit ends where Java's did (hex, facing unless it fell, prone, MP used
        = hexes + get-up step, hexes moved), and every roll's target is Java's
        (one less on the dice fails it, the target passes it)."""
        for st in _fixture()["prone_jump_exec"]:
            if st["kind"] != "jumped":
                continue
            after, psrs = st["after"], st["psrs"]
            dice = [d for p in psrs for d in _two(p["roll"])]
            game, me, move, info = self._run(st, dice)
            got = {"x": me.x, "y": me.y, "prone": me.prone, "mp_used": me.mp_used,
                   "delta_distance": me.moved_hexes}
            assert got == {k: after[k] for k in got}, _sid(st)
            if not after["prone"]:
                assert me.facing == after["facing"]
                assert not game.rng.dice and game.rng.extra == 0, _sid(st)   # Java's rolls, no other
            assert me.movement_type == "jump" and me.standup_attempts == 1
            # each roll's target: the dice of the rolls before it as Java's
            # (and the rolls after it passed: a landing with a damaged leg, a
            # landing in water)
            for k, p in enumerate(psrs):
                before = [d for q in psrs[:k] for d in _two(max(q["roll"], q["target_number"]))]
                after_k = [d for q in psrs[k + 1:] for d in _two(max(q["roll"], q["target_number"]))]
                tn = p["target_number"]
                for total, passes in ((tn - 1, False), (tn, True)):
                    if not 2 <= total <= 12:
                        continue
                    _g, unit, _m, _i = self._run(st, before + _two(total) + (after_k if passes else []))
                    fell = unit.prone
                    assert fell == (not passes), (_sid(st), p["trigger"], total)
                    if k == 0 and not passes:
                        # down on the get-up roll: where it lay, the step's MP
                        assert (unit.x, unit.y, unit.mp_used, unit.moved_hexes) == (
                            next(u for u in st["units"] if u["id"] == st["active"])["x"],
                            next(u for u in st["units"] if u["id"] == st["active"])["y"], 2, 0)

    def test_failed_get_up_ends_the_move(self):
        """Java's two failed get-up rolls after which the unit got no further
        movement turn (MovePathHandler.java:1084-1089: none when the path's
        last step is a jump): one attempt, the unit stays down on its hex with
        the get-up step's MP used, a walk."""
        retried = []
        for st in _fixture()["prone_jump_exec"]:
            if st["kind"] == "jumped":
                continue
            ju = next(u for u in st["units"] if u["id"] == st["active"])
            _game_, _me, moves = _game(st)
            dest = next((m["dest_x"], m["dest_y"]) for m in moves if m.get("is_jump"))
            (p,) = st["psrs"]
            game, me, move, info = self._run(st, _two(p["roll"]), dest=dest)
            after = st["after"]
            assert (me.x, me.y) == (ju["x"], ju["y"]) == (after["x"], after["y"])
            assert me.prone and after["prone"]
            assert (me.mp_used, me.moved_hexes) == (after["mp_used"], after["delta_distance"]) == (2, 0)
            assert me.standup_attempts == 1 and me.movement_type == "walk"
            assert info["fell"] and not info["stood_up"]
            # the target is Java's: the same dice plus enough to reach it stand the unit up
            _g, unit, _m, _i = self._run(st, _two(p["target_number"]), dest=dest)
            assert not unit.prone and unit.movement_type == "jump"
            # a ground move of the same state tries again (the sim plays the
            # continued turn Java hands back) when the run MP after the fall's
            # damage (applied before that turn) still pays a get-up: two
            # attempts with the same dice (topup/bf2_jenner_jenner_s0_6:19);
            # on topup/grass_jenner_jenner_s0_0:10 the fall's seeded damage
            # leaves run MP 3 < 2 + 2: one
            game2, me2, moves2 = _game(st)
            ground = next(i for i, m in enumerate(moves2)
                          if not m.get("is_jump") and m["mp_used"] == 2 and m["facing"] == me2.facing)
            game2.rng = _Dice(_two(p["roll"]))
            game2._execute_move(me2, moves2, ground, None)
            retried.append((_sid(st), me2.standup_attempts, me2.run_mp))
        assert retried == [("topup/bf2_jenner_jenner_s0_6.json.gz:19", 2, 4),
                           ("topup/grass_jenner_jenner_s0_0.json.gz:10", 1, 3)]

    def test_heat_of_a_jump_from_prone(self):
        """Jump heat is that of the hexes jumped (Engine.getJumpHeat of
        Entity.delta_distance, TWGameManager.java:8373), not of the MP used,
        plus 1 for the get-up attempt (MovePathHandler.java:2064-2070); a
        failed get-up builds the walk's heat and the attempt's."""
        board = C.board_for("Map Set 6/16x17 Woodland")

        def play(dice, hexes):
            game = Game(rl_unit_name=JENNER, opponent_unit_names=JENNER, board=board)
            game.reset(seed=1)
            unit = game.rl_unit
            unit.x, unit.y, unit.facing, unit.prone, unit.heat = 8, 8, 0, True, 0
            moves = enumerate_moves(unit, game.board)
            i = next(k for k, m in enumerate(moves) if m.get("is_jump") and m["hexes_moved"] == hexes)
            game.rng = _Dice(dice)
            game._execute_move(unit, moves, i, None)
            before = unit.heat
            apply_heat(unit, 0)
            return unit, unit.heat - before, moves[i]

        for hexes in (1, 2, 3):
            unit, heat, move = play([3, 3], hexes)
            assert not unit.prone and unit.mp_used == move["mp_used"] == hexes + 2
            assert heat == max(3, hexes) + 1
        unit, heat, _move = play([1, 1], 3)
        assert unit.prone and unit.movement_type == "walk" and heat == 1 + 1

    def test_standing_jump_heat_unchanged(self):
        """A standing unit's jump: MP used = hexes jumped, the same heat as before."""
        board = C.board_for("Map Set 6/16x17 Woodland")
        game = Game(rl_unit_name=JENNER, opponent_unit_names=JENNER, board=board)
        game.reset(seed=1)
        unit = game.rl_unit
        unit.x, unit.y, unit.facing, unit.heat = 8, 8, 0, 0
        moves = enumerate_moves(unit, game.board)
        for hexes in (1, 4, 5):
            unit.x, unit.y, unit.heat = 8, 8, 0
            i = next(k for k, m in enumerate(moves) if m.get("is_jump") and m["hexes_moved"] == hexes)
            assert moves[i]["mp_used"] == hexes
            game.rng = _Dice([])
            game._execute_move(unit, moves, i, None)
            apply_heat(unit, 0)
            assert unit.heat == max(3, hexes) and game.rng.extra == 0


# ---------------------------------------------------------------------------
# Mechanism 11: destroyed gyro, prone
# ---------------------------------------------------------------------------

def _all_rows(moves: list[dict]) -> list[list]:
    return sorted({(m["dest_x"], m["dest_y"], m["facing"], int(bool(m.get("is_jump"))), m["mp_used"],
                    m["hexes_moved"], round(m["success_probability"], 12)) for m in moves})


def _list_diff(states, filter_fn=None):
    """{state: (sim-only, Java-only)} of the states whose whole list (hex,
    facing, jump, MP, hexes, success probability) is not Java's."""
    real = movement._apply_move_legality_filter
    out = {}
    for st in states:
        if filter_fn is not None:
            movement._apply_move_legality_filter = filter_fn
        try:
            sim = _all_rows(_sim_moves(st))
        finally:
            movement._apply_move_legality_filter = real
        java = sorted((*m[:6], round(m[6], 12)) for m in st["moves"])
        if sim != java:
            out[_sid(st)] = ([r for r in sim if r not in java], [r for r in java if r not in sim])
    return out


class TestGyroProne:
    def test_fixture(self):
        states = _fixture()["gyro_prone"]
        assert len(states) == 176
        # Java's list: the stay alone in 174, the stay and six get-ups at 1 MP in 2
        assert sorted(len(st["moves"]) for st in states) == [1] * 174 + [7] * 2
        assert len({C.unit_name(next(u for u in st["units"] if u["id"] == st["active"]))
                    for st in states}) == 6
        for st in states:
            ju = next(u for u in st["units"] if u["id"] == st["active"])
            assert [ju["x"], ju["y"], ju["facing"], 0, 0, 0, 1.0] in st["moves"]
            if len(st["moves"]) == 7:
                assert ju["mp_run"] == 1
                assert sorted(m[:6] for m in st["moves"] if m[4]) == [
                    [ju["x"], ju["y"], f, 0, 1, 0] for f in range(6)]

    def test_list_is_javas(self):
        """All 176 decisions: the sim's list is Java's, nothing missing,
        nothing extra."""
        assert _list_diff(_fixture()["gyro_prone"]) == {}

    def test_turn_lying_down_is_reported(self):
        """Control, sim-only: the rule before 2026-11-29 (one hexside lying
        down, MoveStep's own legality without the list's GET_UP start)."""
        def old(moves, unit):
            near = {unit.facing, (unit.facing + 1) % 6, (unit.facing + 5) % 6}
            return [m for m in moves if (m["dest_x"], m["dest_y"]) == (unit.x, unit.y)
                    and m["facing"] in near]
        diff = _list_diff(_fixture()["gyro_prone"], old)
        assert sum(bool(sim_only) for sim_only, _ in diff.values()) == 160
        # ... and it misses three of the six get-ups of the run-MP-1 states
        assert sorted(len(java_only) for _, java_only in diff.values() if java_only) == [3, 3]

    def test_get_up_at_one_mp_is_reported(self):
        """Control, Java-only: the stay alone for every destroyed gyro."""
        def stay(moves, unit):
            return [m for m in moves if m["mp_used"] == 0]
        diff = _list_diff(_fixture()["gyro_prone"], stay)
        assert sorted(diff) == ["ac10/bf2_ac10_137.json.gz:27", "ac10/bf2_ac10_78.json.gz:33"]
        assert all(not sim_only and len(java_only) == 6 for sim_only, java_only in diff.values())

    def test_both_arms_and_a_leg_gone_comes_first(self):
        """MoveStep.java:2288-2295 returns before the 1-MP rule (:2299-2304):
        a prone unit at run MP 1 with a destroyed gyro and no arms has the
        stay only (Java: the UrbanMech of ac10/bf2_ac10_42, obs 45, both arms
        and the left leg gone)."""
        states = [st for st in _fixture()["gyro_prone"]
                  if st["g"] == "ac10/bf2_ac10_42.json.gz" and st["i"] == 45]
        assert len(states) == 1
        for st in states:
            ju = next(u for u in st["units"] if u["id"] == st["active"])
            assert ju["mp_run"] == 1 and len(st["moves"]) == 1
            assert len(_sim_moves(st)) == 1

    def test_get_up_with_a_destroyed_gyro_as_java_rolled_it(self):
        """The get-up Java's record shows (an UrbanMech, run MP 1; two in the
        ce1c938d5f record): the roll is at Java's 13, the unit falls where it
        lies with 1 MP used (a run: MoveStep.java:2299-2304), one attempt."""
        states = [st for st in _fixture()["gyro_prone"] if "psrs" in st]
        assert len(states) == 1
        for st in states:
            (p,) = st["psrs"]
            assert (p["target_number"], p["passed"]) == (13, False)
            for total in (p["roll"], 12):               # Java's dice; the best roll there is
                game, me, moves = _game(st)
                i = next(k for k, m in enumerate(moves) if m["mp_used"] == 1)
                game.rng = _Dice(_two(total))
                info = game._execute_move(me, moves, i, None)
                assert info["fell"] and info["psr_target"] == 13 and not info["stood_up"]
                after = st["after"]
                assert (me.x, me.y, me.prone, me.moved_hexes) == (
                    after["x"], after["y"], after["prone"], after["delta_distance"])
                # Java's next observation is the next round's (ac10/bf2_ac10_78
                # obs 34: Entity.newRound reset the MP used to 0)
                assert (me.mp_used, after["mp_used"]) == (1, 0)
                assert me.standup_attempts == 1 and me.movement_type == "run"

    def test_stay_rolls_nothing(self):
        st = next(st for st in _fixture()["gyro_prone"] if len(st["moves"]) == 1)
        game, me, moves = _game(st)
        assert len(moves) == 1
        game.rng = _Dice([])
        game._execute_move(me, moves, 0, None)
        assert me.prone and me.standup_attempts == 0 and game.rng.extra == 0


# ---------------------------------------------------------------------------
# Mechanism 6: a prone start's success probability has no water-entry roll
# ---------------------------------------------------------------------------

def _wet(board, x, y) -> bool:
    return board._depth[x][y] > 0 and not board.on_bridge_deck(x, y)


def _wet_compare(states, enumerate_fn=_sim_moves):
    """(compared, differing): the Java ground moves through water of prone
    states that the sim lists with the same (hex, facing, MP, hexes) and the
    same path, and those of them whose success probability is not Java's
    ``(state, variant, sim, java)``."""
    compared, bad = 0, []
    for st in states:
        sim = {}
        for m in enumerate_fn(st):
            if not m.get("is_jump"):
                key = (m["dest_x"], m["dest_y"], m["facing"], m["mp_used"], m["hexes_moved"],
                       m.get("backward_mask", 0), tuple(c for h in m.get("path", ()) for c in h))
                sim[key] = round(m["success_probability"], 12)
        for row in st["wet_moves"]:
            key = (*row[:5], row[6], tuple(row[7:]))
            if key in sim:
                compared += 1
                if sim[key] != round(row[5], 12):
                    bad.append((_sid(st), key[:5], sim[key], row[5]))
    return compared, bad


class TestProneWaterRoll:
    def test_fixture(self):
        fx = _fixture()
        states = fx["prone_water"]
        assert len(states) == 102
        rows = [r for st in states for r in st["wet_moves"]]
        assert len(rows) == 2812
        # Java: not one of them carries a roll in its number (no skid check on them either)
        assert all(r[5] == 1.0 for r in rows)
        for st in states:
            board = C.board_for(st["board"])
            for r in st["wet_moves"]:
                assert any(_wet(board, r[k], r[k + 1]) for k in range(7, len(r), 2))

    def test_success_probability_is_javas(self):
        """Every Java move through water of a prone start that the sim lists
        on the same path: the same success probability (Java's 1.0)."""
        compared, bad = _wet_compare(_fixture()["prone_water"])
        assert bad == []
        assert compared == PRONE_WATER_COMPARED

    def test_water_roll_in_the_number_is_reported(self):
        """Control (the rule before 2026-11-29): the water-entry roll counted
        for a prone start as for a standing one -- the sim's number is lower
        on every compared move it keeps, and moves drop under the 0.3 filter."""
        real = movement._NO_WATER_ROLL

        def old_rule(st):
            me, enemies = _units(st)
            # the base the searches read for a prone start = the unit's own
            movement._NO_WATER_ROLL = me.base_piloting_target()
            try:
                return enumerate_moves(me, C.board_for(st["board"]), enemies or None)
            finally:
                movement._NO_WATER_ROLL = real
        compared, bad = _wet_compare(_fixture()["prone_water"], old_rule)
        assert compared <= PRONE_WATER_COMPARED
        assert len(bad) == compared > 2000
        assert all(sim < java for _sid_, _key, sim, java in bad)

    def test_standing_start_keeps_the_roll(self):
        """The same units standing: a path into water has the roll in its
        number (canFall() is true)."""
        n = 0
        for st in _fixture()["prone_water"][:20]:
            me, enemies = _units(st)
            me.prone = False
            board = C.board_for(st["board"])
            for m in enumerate_moves(me, board, enemies or None):
                if not m.get("is_jump") and any(_wet(board, *h) for h in m.get("path", ())):
                    assert m["success_probability"] < 1.0
                    n += 1
        # 253 until 2026-12-01: two steps off the BattleForce 2 deck into (2, 5) and
        # two runs into water after a turn (MoveStep.java:2329-2338: the amnesty is
        # the path's first step only) are gone
        assert n == 709

    def test_prone_jump_into_water_keeps_the_roll(self):
        """A jump's landing asks the two-argument checkWaterMove
        (SharedUtility.java:639), without canFall(): Java's number for a prone
        unit's jump into water has the roll (the corpus' jumps into water of
        prone units: every one below 1.0, and the sim's the same -- the equality
        is TestProneJump.test_jump_moves_are_javas)."""
        n = 0
        for st in _fixture()["prone_jump"]:
            board = C.board_for(st["board"])
            for j in st["jumps"]:
                if _wet(board, j[0], j[1]):
                    assert j[5] < 1.0
                    n += 1
        assert n == PRONE_JUMPS_INTO_WATER

    def test_the_roll_is_made_when_the_move_is_executed(self):
        """Java's seven water-entry rolls of units that had just got up: the
        sim rolls at Java's target for a move its list gives 1.0 (one less on
        the dice is a fall in the water hex, the target is none)."""
        ex = _fixture()["prone_water_exec"]
        assert len(ex) == 9
        for st in ex:
            get_up, water = st["psrs"][0], next(p for p in st["psrs"] if p["trigger"].startswith("entering"))
            assert water["trigger"] == "entering Depth 1 Water"
            game, me, moves = _game(st)
            board = game.board
            walk = me.walk_mp
            cands = [i for i, m in enumerate(moves)
                     if not m.get("is_jump") and m["mp_used"] <= walk
                     and sum(_wet(board, *h) for h in m.get("path", ())) == 1
                     and all(board._depth[h[0]][h[1]] <= 1 for h in m["path"])
                     and _wet(board, *m["path"][-1])]
            assert cands, _sid(st)
            assert all(moves[i]["success_probability"] == 1.0 for i in cands)
            tn = water["target_number"]
            for total, falls in ((tn - 1, True), (tn, False)):
                game, me, moves = _game(st)
                game.rng = _Dice(_two(max(get_up["target_number"], 2)) + _two(total))
                info = game._execute_move(me, moves, cands[0], None)
                assert bool(info.get("fell")) == falls, (_sid(st), total)
                if falls:
                    assert info["psr_reason"] == "water_entry" and info["psr_target"] == tn
                    assert (me.x, me.y) == tuple(moves[cands[0]]["path"][-1])
                else:
                    assert not me.prone and not game.rng.dice and game.rng.extra == 0


# ---------------------------------------------------------------------------
# Mechanism 3: the collapse filter counts the mass on the roof / deck
# ---------------------------------------------------------------------------

def _ground_diff(states, enumerate_fn=_sim_moves):
    """Per state ``(sim-only, Java-only)`` ground (hex, facing) counts."""
    out = {}
    for st in states:
        sim = {(m["dest_x"], m["dest_y"], m["facing"]) for m in enumerate_fn(st) if not m.get("is_jump")}
        java = {tuple(g) for g in st["ground"]}
        out[_sid(st)] = (len(sim - java), len(java - sim))
    return out


def _old_collapse_rule(st):
    """The RL list with the collapse filter of before 2026-11-29: buildings
    only, the mover's weight + 10, no step in the start hex."""
    real = movement._rl_will_building_collapse

    def old(move, unit, board, others):
        return movement._will_building_collapse(move, board, unit.template.tonnage + 10,
                                                start_x=unit.x, start_y=unit.y)
    movement._rl_will_building_collapse = old
    try:
        return _sim_moves(st)
    finally:
        movement._rl_will_building_collapse = real


#: What is left on the 433 deck / roof decisions, ground moves (hex, facing):
#: (states exact, sim-only, Java-only). Causes (docs/sim-status.md "Building
#: movement + collapse"): which path a move carries -- Java filters the one path
#: it keeps per end state, so a first step that is a turn in the start hex
#: drops the end state on one side and not the other, both ways. On the deck
#: (30, 630, 33) until 2026-12-01: the steps off the deck into the water ahead
#: were the deck-to-water rule (Entity.calcElevation + isElevationValid,
#: movement._deck_water_steps), now Java's.
#: On a roof (288, 329, 380) before the level-aware stacking check (buildings B2
#: review L2, movement.stacking_ok): a step onto a roof another unit stands on is
#: refused (Compute.isEnemyIn) where the roof rule let it through (a lower roof onto
#: a building topping level 2): Java-only -150 and sim-only +5, both in two
#: decisions of topup/downtown_locust_locust_s1_5 (the +5: variants Java drops for
#: building_collapse on the one path it keeps -- the path a move carries).
#: On a roof (471, 534, 443) before Java's step search for every start on a
#: board with buildings (T-741): every roof decision is exact since.
STRUCTURE_LEFT = {"on-deck": (85, 50, 20), "on-roof": (574, 0, 0)}       # of 99 / 574 states
#: test_list_filter_is_the_rule_per_move: moves judged, dropped, and lists no move of
#: which can be dropped (returned as they are)
#: (2603414, 961711, 305) before the deck-to-water steps and runs into water after a
#: turn were no longer enumerated (2026-12-01; (2598829, 960208, 305) on batch-1201) and
#: before the level-aware stacking check (B2 review L2; (2601896, 962097, 305) on
#: buildings-b4): the moves that reach the filter changed with both; (3023165, 718129,
#: 641) before T-741 (Java's step search searches the weak buildings the filter drops)
LIST_FILTER_COUNTS = (3509546, 1267551, 641)
#: on-deck 27787 until 2026-12-01 (deck-to-water); on-roof 16526 before B2 review L2,
#: 11808 before T-741
STRUCTURE_OLD_SIM_ONLY = {"on-deck": 14786, "on-roof": 10025}


class TestStructureMass:
    def test_fixture(self):
        states = _fixture()["structure"]
        assert len(states) == 673
        assert sum(st["where"] == "on-deck" for st in states) == 99
        prone_deck = [st for st in states if st["where"] == "on-deck"
                      and next(u for u in st["units"] if u["id"] == st["active"])["prone"]]
        # Java: a unit lying on BattleForce 2's deck (CF 40) has the stay only
        assert len(prone_deck) == 40 and all(len(st["ground"]) == 1 for st in prone_deck)

    @pytest.mark.parametrize("where", ["on-deck", "on-roof"])
    def test_ground_moves_against_java(self, where):
        """Both directions on every deck / roof decision; what is left is
        pinned in total and has a named cause."""
        states = [st for st in _fixture()["structure"] if st["where"] == where]
        diff = _ground_diff(states)
        got = (sum(d == (0, 0) for d in diff.values()), sum(d[0] for d in diff.values()),
               sum(d[1] for d in diff.values()))
        assert got == STRUCTURE_LEFT[where]

    def test_prone_on_the_deck_has_the_stay(self):
        states = [st for st in _fixture()["structure"] if st["where"] == "on-deck"
                  and next(u for u in st["units"] if u["id"] == st["active"])["prone"]]
        for st in states:
            moves = _sim_moves(st)
            assert len(moves) == 1 and moves[0]["mp_used"] == 0, _sid(st)
        # the rule before: the Locusts' had hundreds of moves (6 of the 8; the
        # UrbanMechs', on 1 or 2 run MP, a few)
        old = [len(_old_collapse_rule(st)) for st in states]
        assert sum(n > 100 for n in old) == 6 and all(n > 1 for n in old[:3])

    @pytest.mark.parametrize("where", ["on-deck", "on-roof"])
    def test_without_the_mass_is_reported(self, where):
        """Control, sim-only: the filter of before 2026-11-29."""
        states = [st for st in _fixture()["structure"] if st["where"] == where]
        diff = _ground_diff(states, _old_collapse_rule)
        assert sum(d[0] for d in diff.values()) == STRUCTURE_OLD_SIM_ONLY[where]
        assert sum(d[1] for d in diff.values()) == 0

    def test_start_hex_checked_for_every_move_is_reported(self):
        """Control, Java-only: the start hex checked for every move, also one
        that leaves it without a step in it (straight ahead / straight back)
        -- the moves Java keeps for a unit on a weak roof or deck go missing."""
        real = movement._rl_will_building_collapse

        def always(st):
            def fn(move, unit, board, others):
                turn = {"dest_x": unit.x, "dest_y": unit.y, "facing": (unit.facing + 1) % 6,
                        "mp_used": 1, "hexes_moved": 0, "path": ()}
                return real(move, unit, board, others) or (
                    move["mp_used"] > 0 and not move.get("is_jump") and real(turn, unit, board, others))
            movement._rl_will_building_collapse = fn
            try:
                return _sim_moves(st)
            finally:
                movement._rl_will_building_collapse = real
        states = [st for st in _fixture()["structure"] if len(st["ground"]) > 1][:80]
        assert len(states) == 80
        base = _ground_diff(states)
        seeded = _ground_diff(states, always)
        # (sim-only, Java-only) ground (hex, facing) on the 80 states: as the list is
        # ((125, 65) before T-741), and with the start hex checked for every move
        assert (sum(d[0] for d in base.values()), sum(d[1] for d in base.values())) == (0, 0)
        assert (sum(d[0] for d in seeded.values()), sum(d[1] for d in seeded.values())) == (0, 1240)

    def test_list_filter_is_the_rule_per_move(self):
        """``_rl_collapse_filter`` (the weak hexes worked out once per list)
        keeps exactly the moves ``_rl_will_building_collapse`` passes, on every
        deck / roof decision and on the bridge decisions, with the enemy where
        it stood, on the unit's own hex's neighbours and on each building /
        bridge hex of a sample; and it does drop moves (the fast path is
        exercised)."""
        rule = movement._RL_WILL_BUILDING_COLLAPSE
        fx = _fixture()
        n_states = n_moves = n_dropped = n_untouched = 0
        for st in fx["structure"] + fx["bridge"][::5]:
            board = C.board_for(st["board"])
            me, enemies = _units(st)
            real = movement._rl_collapse_filter
            movement._rl_collapse_filter = lambda moves, *a: moves
            try:
                moves = enumerate_moves(me, board, enemy=enemies)
            finally:
                movement._rl_collapse_filter = real
            structures = [(x, y) for x in range(board.width) for y in range(board.height)
                          if board._bldg_cf[x][y] or board._bridge_cf[x][y]]
            placements = [None, {}] + [{h: 35} for h in structures[::7]] + [
                {(me.x, me.y): 20}, {h: 100 for h in structures}]
            for others in placements:
                if others is None:
                    others = {}
                    for e in enemies:
                        others[(e.x, e.y)] = others.get((e.x, e.y), 0) + e.template.tonnage
                want = [m for m in moves if not rule(m, me, board, others)]
                got = movement._rl_collapse_filter(moves, me, board, others)
                assert got == want and all(a is b for a, b in zip(got, want)), (_sid(st), others)
                n_moves += len(moves)
                n_dropped += len(moves) - len(got)
                n_untouched += got is moves
            n_states += 1
        assert n_states == 673 + 216
        assert (n_moves, n_dropped, n_untouched) == LIST_FILTER_COUNTS

    def test_the_rule_step_by_step(self):
        """RLBotClient.willBuildingCollapse on a Locust (20 t) on the
        BattleForce 2 deck (2, 6), CF 40, exits 1 and 4: 20 + 10 + 20 > 40 for
        any step in the start hex; 20 + 10 for a hex it enters."""
        board = C.board_for("Map Set 6/16x17 BattleForce 2")
        unit = Unit(UNIT_TEMPLATES["Locust LCT-1V"], 0, 0)
        unit.x, unit.y, unit.facing = 2, 6, 1
        ahead = board.neighbor_table[2][6][1]
        check = movement._rl_will_building_collapse
        stay = {"dest_x": 2, "dest_y": 6, "facing": 1, "mp_used": 0, "hexes_moved": 0, "path": ()}
        straight = {"dest_x": ahead[0], "dest_y": ahead[1], "facing": 1, "mp_used": 1,
                    "hexes_moved": 1, "path": (ahead,)}
        turn = dict(stay, facing=2, mp_used=1)
        back = board.neighbor_table[2][6][4]
        backward = {"dest_x": back[0], "dest_y": back[1], "facing": 1, "mp_used": 1,
                    "hexes_moved": 1, "path": (back,), "backward_mask": 1}
        turned = dict(backward, backward_mask=0, facing=4, mp_used=4)     # three turns, then forward
        there_and_back = {"dest_x": 2, "dest_y": 6, "facing": 4, "mp_used": 5, "hexes_moved": 2,
                          "path": (ahead, (2, 6))}
        assert not check(stay, unit, board, {})
        assert not check(straight, unit, board, {})
        assert not check(backward, unit, board, {})
        assert check(turn, unit, board, {})                # a turn where it stands
        assert check(turned, unit, board, {})              # ... before leaving
        assert check(there_and_back, unit, board, {})      # the mover's mass again on return
        unit.prone = True
        assert check(dict(straight, mp_used=3), unit, board, {})     # GET_UP is a step in the hex
        assert not check(stay, unit, board, {})
        # entering the deck from the road: its own weight + 10 only; with a
        # unit on the deck that unit's weight too (BotClient.getMassOfAllInBuilding)
        unit.prone = False
        unit.x, unit.y, unit.facing = back[0], back[1], 1
        onto = {"dest_x": 2, "dest_y": 6, "facing": 1, "mp_used": 1, "hexes_moved": 1, "path": ((2, 6),)}
        assert not check(onto, unit, board, {})
        assert check(onto, unit, board, {(2, 6): 20})
        jump = dict(onto, is_jump=True)
        assert not check(jump, unit, board, {})
        assert check(jump, unit, board, {(2, 6): 20})
        # an UrbanMech (30 t) may enter (40 = CF) and not turn on it (70)
        urbie = Unit(UNIT_TEMPLATES["UrbanMech UM-R60"], 0, 0)
        urbie.x, urbie.y, urbie.facing = back[0], back[1], 1
        assert not check(onto, urbie, board, {})
        urbie.x, urbie.y = 2, 6
        assert check(turn, urbie, board, {})


# ---------------------------------------------------------------------------
# Mechanism 4: a run onto the bridge from a side without an exit
# ---------------------------------------------------------------------------

BF2 = "Map Set 6/16x17 BattleForce 2"
BRIDGE = (2, 6)                  # exits 1 and 4: the road hexes (3, 5) and (1, 6)


def _off_pavement_entries(board, start, path):
    """Indices of the hex steps of *path* that enter the bridge from a hex
    that is not at one of its exits."""
    out = []
    prev = start
    for k, h in enumerate(path):
        if h == BRIDGE:
            d = board.neighbor_table[prev[0]][prev[1]].index(h)
            if not movement._pavement_step_onto_bridge(board, prev[0], prev[1], h[0], h[1], d):
                out.append(k)
        prev = h
    return out


def _bridge_mask_diff(states, off=False):
    """(sim-only, Java-only) ground (hex, facing) totals over *states*; *off*:
    the rule switched off."""
    real = movement._runs_onto_bridge_off_pavement
    if off:
        movement._runs_onto_bridge_off_pavement = lambda *a, **k: False
    try:
        so = jo = 0
        for st in states:
            board = C.board_for(st["board"])
            java = int(st["mask"], 16)
            sim = 0
            for m in _sim_moves(st):
                if not m.get("is_jump"):
                    sim |= 1 << ((m["dest_x"] * board.height + m["dest_y"]) * 6 + m["facing"])
            so += bin(sim & ~java).count("1")
            jo += bin(java & ~sim).count("1")
        return so, jo
    finally:
        movement._runs_onto_bridge_off_pavement = real


#: Ground (hex, facing) differences on the 510 bridge decisions (sim-only,
#: Java-only), with the rule and without. What is left is not this rule: end
#: states Java's one path per node loses to a run-prohibited path through the
#: water beside the bridge (corpus mechanism 8, the RL list's declared
#: superset). (1994, 2) / (2309, 2) until 2026-12-01: the runs into water and
#: the steps off the deck into the water were illegal (movement._runs_into_water,
#: _deck_water_steps; tests/test_rl_list_legality.py).
BRIDGE_MASK = (2315, 1)
BRIDGE_MASK_RULE_OFF = (2788, 1)


class TestBridgeEntry:
    def test_fixture(self):
        states = _fixture()["bridge"]
        assert len(states) == 1080 and {st["board"] for st in states} == {BF2}
        assert sum(len(st["over"]) for st in states) == 27953
        assert sum(len(st["ruled_out"]) for st in states) == 163
        board = C.board_for(BF2)
        assert board._bridge_cf[2][6] == 40 and board._depth[2][6] == 1
        assert board._bridge_exits[2][6] == (1 << 1) | (1 << 4)
        nb = board.neighbor_table[2][6]
        assert board._paved[nb[1][0]][nb[1][1]] and board._paved[nb[4][0]][nb[4][1]]
        assert not any(board._paved[nb[d][0]][nb[d][1]] for d in (0, 2, 3, 5))

    def test_unchecked_bridge_is_refused(self):
        """The pavement stand-in (a paved hex leads to every neighbour: the
        sim keeps no road exits) is checked on the BattleForce 2 bridge only:
        another bridge over water with a paved hex at or beside it raises,
        on every supported board the bridges are the checked ones."""
        from megamek_gym.sim.board import SUPPORTED_BOARDS
        assert movement._CHECKED_WATER_BRIDGES == {(16, 17) + BRIDGE + ((1 << 1) | (1 << 4),)}
        for name in SUPPORTED_BOARDS:
            board = C.board_for(name)
            assert movement._water_bridges(board) == ({BRIDGE} if name == BF2 else set()), name
        board = C.board_for(BF2).snapshot()
        wet = [(x, y) for x in range(board.width) for y in range(board.height)
               if board._depth[x][y] > 0 and (x, y) != BRIDGE]
        # a second bridge with no paved hex beside it: nothing for the stand-in to get wrong
        lone = next(h for h in wet if not any(
            nx >= 0 and board._paved[nx][ny] for nx, ny in board.neighbor_table[h[0]][h[1]]))
        board._bridge_cf[lone[0]][lone[1]] = 40
        assert movement._water_bridges(board) == {BRIDGE, lone}
        board._bridge_cf[lone[0]][lone[1]] = 0
        # ... and one beside the road: refused, from the list too
        x, y = next(h for h in wet if any(
            nx >= 0 and board._paved[nx][ny] for nx, ny in board.neighbor_table[h[0]][h[1]]))
        board._bridge_cf[x][y] = 40
        with pytest.raises(NotImplementedError, match="road exits"):
            movement._water_bridges(board)
        st = _fixture()["bridge"][0]
        me, enemies = _units(st)
        with pytest.raises(NotImplementedError, match="road exits"):
            enumerate_moves(me, board, enemy=enemies)
        # the checked bridge with other exits is another bridge
        board._bridge_cf[x][y] = 0
        board._bridge_exits[BRIDGE[0]][BRIDGE[1]] = (1 << 0) | (1 << 3)
        with pytest.raises(NotImplementedError):
            movement._water_bridges(board)

    def test_javas_paths_over_the_bridge(self):
        """Java's 26,874 legal ground paths over the bridge hex: not one runs
        onto it off the pavement (the rule drops no Java path), and the ones
        that enter it from a side without an exit do so within walk MP or as
        the path's first step."""
        board = C.board_for(BF2)
        spans = {BRIDGE}
        n_off = n_first = 0
        for st in _fixture()["bridge"]:
            ju = next(u for u in st["units"] if u["id"] == st["active"])
            stand = (1 if ju["mp_run"] == 1 else 2) if ju["prone"] else 0
            walk = max(0, ju["mp_walk"] - stand)
            for row in st["over"]:
                _mp, _hm, bm, flat = row[0], row[1], row[2], row[3:]
                path = tuple(zip(flat[0::2], flat[1::2]))
                if bm:
                    continue             # backward pass: walk MP only, no run
                entries = _off_pavement_entries(board, (ju["x"], ju["y"]), path)
                if not entries:
                    continue
                n_off += 1
                assert not movement._runs_onto_bridge_off_pavement(
                    board, spans, ju["x"], ju["y"], ju["facing"], path, walk, bool(ju["prone"])), (
                    _sid(st), path)
                # the same path with one MP less to walk: where the entry is the last
                # thing within walk MP, it is a run now -- unless it is the first step
                first = entries[0] == 0 and not ju["prone"] and (
                    board.neighbor_table[ju["x"]][ju["y"]].index(path[0]) == ju["facing"])
                n_first += first
        assert (n_off, n_first) == BRIDGE_JAVA_OFF_PAVEMENT

    def test_ruled_out_end_states(self):
        """The 128 end states at the bridge hex Java enumerated and ruled out
        with ``isMovementPossible`` (its path ran onto the deck off the
        pavement): the sim lists them, with those MP and hexes, in
        BRIDGE_RULED_OUT_LISTED[0] cases with the rule (another path, by
        the road) and in [1] without it."""
        def listed(off):
            real = movement._runs_onto_bridge_off_pavement
            if off:
                movement._runs_onto_bridge_off_pavement = lambda *a, **k: False
            try:
                n = 0
                for st in _fixture()["bridge"]:
                    if not st["ruled_out"]:
                        continue
                    sim = {(m["dest_x"], m["dest_y"], m["facing"], m["mp_used"], m["hexes_moved"])
                           for m in _sim_moves(st) if not m.get("is_jump")}
                    n += sum(tuple(r) in sim for r in st["ruled_out"])
                return n
            finally:
                movement._runs_onto_bridge_off_pavement = real
        assert (listed(False), listed(True)) == BRIDGE_RULED_OUT_LISTED

    def test_mask_against_java(self):
        assert _bridge_mask_diff(_fixture()["bridge"]) == BRIDGE_MASK

    def test_rule_off_is_reported(self):
        """Control, sim-only: without the rule the sim offers (hex, facing)
        Java does not, and loses none."""
        got = _bridge_mask_diff(_fixture()["bridge"], off=True)
        assert got == BRIDGE_MASK_RULE_OFF
        assert got[0] > BRIDGE_MASK[0] and got[1] <= BRIDGE_MASK[1]

    def test_the_rule_step_by_step(self):
        """A Locust (walk 8) two hexes north of the bridge, at (1, 4) facing
        3: (1, 5) is beside the bridge, off its exits."""
        board = C.board_for(BF2)
        spans = {BRIDGE}
        check = movement._runs_onto_bridge_off_pavement
        path = ((1, 5), BRIDGE)
        d = board.neighbor_table[1][5].index(BRIDGE)
        assert not movement._pavement_step_onto_bridge(board, 1, 5, 2, 6, d)
        cost = board.mp_cost_table[1][4][3] + 1 + board.mp_cost_table[1][5][d]   # one turn at (1, 5)
        assert not check(board, spans, 1, 4, 3, path, cost, False)       # within walk MP
        assert check(board, spans, 1, 4, 3, path, cost - 1, False)       # a run at that step
        # the first step of the path may run in (MoveStep "!isFirstStep()")
        assert not check(board, spans, 1, 5, d, (BRIDGE,), 0, False)
        assert check(board, spans, 1, 5, (d + 1) % 6, (BRIDGE,), 0, False)   # a turn first
        assert check(board, spans, 1, 5, d, (BRIDGE,), 0, True)              # GET_UP first
        # from the road at an exit: a pavement step at any speed
        rx, ry = board.neighbor_table[2][6][4]
        dr = board.neighbor_table[rx][ry].index(BRIDGE)
        assert movement._pavement_step_onto_bridge(board, rx, ry, 2, 6, dr)
        assert not check(board, spans, rx, ry, (dr + 1) % 6, (BRIDGE,), 0, False)
        # once on the deck within walk MP the unit may run on
        on = ((1, 5), BRIDGE, board.neighbor_table[2][6][1])
        assert not check(board, spans, 1, 4, 3, on, cost, False)


# ---------------------------------------------------------------------------
# Board facts cached per terrain generation (movement._board_move_sets)
# ---------------------------------------------------------------------------

DOWNTOWN = "Map Set 6/16x17 City (Downtown)"


def _fresh_sets(board):
    hexes = [(x, y) for x in range(board.width) for y in range(board.height)]
    return (frozenset(h for h in hexes if board.has_pavement(*h)),
            tuple(h for h in hexes if board._bldg_cf[h[0]][h[1]] or board._bridge_cf[h[0]][h[1]]),
            frozenset(h for h in hexes if board._bridge_cf[h[0]][h[1]] > 0
                      and board._depth[h[0]][h[1]] > 0))


class TestBoardMoveSets:
    def test_sets_are_the_board_scans(self):
        from megamek_gym.sim.board import SUPPORTED_BOARDS
        for name in SUPPORTED_BOARDS:
            board = C.board_for(name).snapshot()
            got = movement._board_move_sets(board)
            assert got[1:] == _fresh_sets(board), name
            assert movement._board_move_sets(board) is got          # kept
        assert len(movement._board_move_sets(C.board_for(BF2))[1]) == 18
        assert movement._board_move_sets(C.board_for(BF2))[2:] == ((BRIDGE,), {BRIDGE})

    def test_a_collapse_rebuilds_them(self):
        board = C.board_for(BF2).snapshot()
        before = movement._board_move_sets(board)
        board.collapse_bridge(*BRIDGE)
        after = movement._board_move_sets(board)
        assert after is not before and after[1:] == _fresh_sets(board)
        assert BRIDGE in before[1] and BRIDGE not in after[1] and after[2:] == ((), frozenset())
        board = C.board_for(DOWNTOWN).snapshot()
        before = movement._board_move_sets(board)
        x, y = before[2][0]
        assert not board.damage_building(x, y, 1)                   # damaged, standing
        assert movement._board_move_sets(board) is before
        assert board.damage_building(x, y, 10 ** 6)                 # collapsed
        after = movement._board_move_sets(board)
        assert (x, y) in before[2] and (x, y) not in after[2] and after[1:] == _fresh_sets(board)

    def test_snapshot_and_clone_have_their_own(self):
        pristine = C.board_for(DOWNTOWN)
        kept = movement._board_move_sets(pristine)
        game = Game(rl_unit_name=JENNER, opponent_unit_names=JENNER, board=pristine)
        game.reset(seed=3)
        assert game.board is not pristine and "_move_sets" not in pristine.snapshot().__dict__
        assert movement._board_move_sets(game.board) is not kept        # its own, built by reset()
        x, y = kept[2][0]
        game.board.collapse_building(x, y)
        live = movement._board_move_sets(game.board)
        assert (x, y) not in live[2] and live[1:] == _fresh_sets(game.board)
        clone = game.clone(seed=1)
        assert "_move_sets" not in clone.board.__dict__
        assert clone.board._terrain_generation == game.board._terrain_generation
        x2, y2 = live[2][0]
        clone.board.collapse_building(x2, y2)
        cloned = movement._board_move_sets(clone.board)
        assert (x2, y2) not in cloned[2] and (x, y) not in cloned[2]
        assert cloned[1:] == _fresh_sets(clone.board)
        # the live game and the pristine board keep theirs
        assert movement._board_move_sets(game.board) is live and (x2, y2) in live[2]
        assert movement._board_move_sets(pristine) is kept and (x, y) in kept[2]
        # ... and the lists follow: no move of the clone's unit onto a roof that is gone
        for g in (game, clone):
            me, enemy = g.rl_unit, g.opp_units[0]
            moves = enumerate_moves(me, g.board, enemy=enemy)
            real = movement._board_move_sets
            movement._board_move_sets = lambda b: (b._terrain_generation,) + _fresh_sets(b)
            try:
                assert enumerate_moves(me, g.board, enemy=enemy) == moves
            finally:
                movement._board_move_sets = real



# ---------------------------------------------------------------------------
# _search_outputs against the plain reading of both searches
# ---------------------------------------------------------------------------

def _plain_search_outputs(board, sx, sy, sf, walk_mp, run_mp, piloting, prone_stand_cost=0,
                          run_floor=0.0, search_piloting=None, **kw):
    """``movement._search_outputs`` on a paved board as it was written before
    its speed-ups (commit ``ddd6828``): both searches' accepted paths read in
    full, the skid factor and the bridge rule worked out per record, the
    paths that pass *run_floor* collected from every record -- with the
    water-run rule on both searches' records and the default search's best
    run path for an end state whose best Java-order run path the rule rules
    out (*lost*, 2026-12-01, branch rl-list-legal)."""
    if search_piloting is None:
        search_piloting = piloting
    just_stood = bool(kw.get("has_just_stood"))
    first_cost = None
    fx, _fy = board.neighbor_table[sx][sy][sf]
    if fx >= 0 and not just_stood:
        first_cost = board.mp_cost_table[sx][sy][sf]
    safe_run: dict = {}
    hexes = [(x, y) for x in range(board.width) for y in range(board.height)]
    paved = {h for h in hexes if board.has_pavement(*h)}
    bridges = {h for h in hexes if board._bridge_cf[h[0]][h[1]] > 0 and board._depth[h[0]][h[1]] > 0}
    better = movement._IS_BETTER_OUTPUT

    lost = set()

    def outputs(accepted, java):
        best_walk, best_run, best_any = {}, {}, {}
        for jkey in movement._java_node_order(accepted):
            for cx, cy, cf, mp, hm, psr, path, bmask, run_blocked in accepted[jkey]:
                if mp > walk_mp:
                    ruled_out = run_blocked and not (
                        len(path) == 1 and cf == sf and bmask == 0 and mp == first_cost)
                    if (bridges and not bridges.isdisjoint(path) and not bmask
                            and movement._runs_onto_bridge_off_pavement(
                                board, bridges, sx, sy, sf, path, walk_mp, just_stood)):
                        continue
                    if (sx, sy) in paved or not paved.isdisjoint(path):
                        psr *= movement.skid_probability(board, sx, sy, sf, path, bmask,
                                                         piloting, just_stood)
                    if java:
                        a = best_any.get((cx, cy, cf))
                        if a is None or better(hm, psr, a[0], a[1]):
                            best_any[(cx, cy, cf)] = (hm, psr, ruled_out)
                    if ruled_out:
                        continue
                    best = best_run
                    if psr >= run_floor:
                        kept = safe_run.get((cx, cy, cf))
                        if kept is None or better(hm, psr, kept[1], kept[2]):
                            safe_run[(cx, cy, cf)] = (mp, hm, psr, path, bmask)
                else:
                    best = best_walk
                existing = best.get((cx, cy, cf))
                if existing is None or better(hm, psr, existing[1], existing[2]):
                    best[(cx, cy, cf)] = (mp, hm, psr, path, bmask)
        lost.update(k for k, a in best_any.items() if a[2])
        return best_walk, best_run

    accepted: dict = {}
    movement._facing_bfs_deque(board, sx, sy, sf, walk_mp, run_mp, search_piloting,
                               accepted_out=accepted, **kw)
    walk, run = outputs(accepted, False)
    accepted = {}
    movement._facing_bfs_deque(board, sx, sy, sf, walk_mp, run_mp, search_piloting,
                               java_search=True, accepted_out=accepted,
                               prone_stand_cost=prone_stand_cost if just_stood else 0, **kw)
    java_walk, java_run = outputs(accepted, True)
    walk.update(java_walk)
    n_low = n_default_kept = 0
    for key, data in java_run.items():
        kept = run.get(key)
        n_low += data[2] < run_floor
        if kept is not None and data[2] < run_floor <= kept[2]:
            n_default_kept += 1
            continue
        if kept is not None and key in lost and not better(data[1], data[2], kept[1], kept[2]):
            continue
        run[key] = data
    n_safe = 0
    for key, data in run.items():
        if data[2] < run_floor and key in safe_run:
            run[key] = safe_run[key]
            n_safe += 1
    return walk, run, (n_low, n_default_kept, n_safe)


#: TestSearchOutputs: calls compared; over them, end states whose Java-order run
#: path is under the floor, of those the ones that keep the default search's
#: path, end states given another path that passes the floor; run outputs in all
#: (770, 31697, 1623, 7571, 193340) until 2026-12-01: the water-run rule on
#: both searches (20 fewer run outputs) and the default search's path read for
#: the end states whose best Java-order run path it rules out
SEARCH_OUTPUT_COUNTS = (1360, 34819, 1814, 7407, 227585)


class TestSearchOutputs:
    def test_outputs_are_the_plain_reading(self):
        """The walk / run outputs of ``_search_outputs`` (one pavement / bridge
        test per path object, the default search read only where the
        Java-order search leaves an end state open) equal the plain reading of
        both searches, value for value and path for path: standing and prone
        starts of the bridge and deck / roof decisions, at the list's own fall
        tolerance and at floors that put many run paths under it (the
        ``safe_run`` stand-in at work)."""
        fx = _fixture()
        states = fx["bridge"][::6] + [st for st in fx["structure"]][::9] + fx["prone_water"][::5]
        n = Counter()
        for st in states:
            board = C.board_for(st["board"])
            if not board.has_any_pavement:
                continue
            me, enemies = _units(st)
            blocked = (enemies[0].x, enemies[0].y) if len(enemies) == 1 else None
            tonnage = me.template.tonnage + 10
            if me.prone:
                stand = 1 if me.run_mp == 1 else 2
                walk_mp, run_mp = me.walk_mp - stand, me.run_mp - stand
                kw = dict(free_turns=False, backward=False, blocked_hex=blocked,
                          has_just_stood=True, unit_tonnage=tonnage, prone_stand_cost=stand,
                          search_piloting=movement._NO_WATER_ROLL)
            else:
                walk_mp, run_mp = me.walk_mp, me.run_mp
                kw = dict(backward=False, blocked_hex=blocked, unit_tonnage=tonnage)
            if walk_mp <= 0 or run_mp <= walk_mp:
                continue
            for floor in (0.0, 0.3, 0.75, 0.95, 1.0):
                args = (board, me.x, me.y, me.facing, walk_mp, run_mp, me.base_piloting_target())
                want_w, want_r, (n_low, n_kept, n_safe) = _plain_search_outputs(
                    *args, run_floor=floor, **kw)
                got_w, got_r = movement._search_outputs(*args, run_floor=floor, **kw)
                assert got_w == want_w and got_r == want_r, (_sid(st), floor)
                assert all(got_r[k][3] == want_r[k][3] for k in want_r)
                n["calls"] += 1
                n["low"] += n_low
                n["kept"] += n_kept
                n["safe"] += n_safe
                n["run"] += len(want_r)
        got = (n["calls"], n["low"], n["kept"], n["safe"], n["run"])
        assert got == SEARCH_OUTPUT_COUNTS, got

    def test_replaced_output_choice_is_honoured(self, monkeypatch):
        """``_is_better_output`` replaced at run time (the game-hash gate's
        tie-break control) decides the outputs here too."""
        # the first standing unit with 4+ walk MP (a node's paths to choose from)
        st = next(st for st in _fixture()["bridge"]
                  if not _units(st)[0].prone and _units(st)[0].walk_mp >= 4)
        board = C.board_for(st["board"])
        me, _enemies = _units(st)
        args = (board, me.x, me.y, me.facing, me.walk_mp, me.run_mp, me.base_piloting_target())
        kw = dict(backward=False, blocked_hex=None, unit_tonnage=me.template.tonnage + 10)
        plain = movement._search_outputs(*args, **kw)
        # (a node's accepted paths differ in hexes moved, so a changed tie rule
        # alone rarely shows; the fewest hexes instead of the most always does)
        monkeypatch.setattr(movement, "_is_better_output",
                            lambda hm, psr, e_hm, e_psr: hm < e_hm)
        fewest = movement._search_outputs(*args, **kw)
        assert fewest != plain
        assert all(fewest[1][k][1] <= plain[1][k][1] for k in plain[1])
        assert sum(fewest[1][k][1] < plain[1][k][1] for k in plain[1]) > len(plain[1]) // 2
