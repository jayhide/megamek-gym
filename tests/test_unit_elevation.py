"""``Unit.elevation`` as explicit state (scope step B1, behaviour unchanged).

- ``TestAccessor``: ``elevation.hex_elevation`` per terrain kind, the stored
  value against a directly assigned position, the readers that follow the state
  and the line-of-sight convention that does not (the worklist of the later
  buildings steps).
- ``TestEveryPositionSetter``: every code path of the sim that sets a unit's
  position seats it (``Unit.elevation_at`` is its hex, ``Unit.elevation`` what
  the hex implies): deployment, reset, moves, jumps, skids (also off the
  board), falls (into water, off a level), the walk after a fall, bridge and
  building collapse under a unit, clone, whole seeded games on the boards with
  buildings / water / a bridge, a hull breach that destroys the unit mid-move.
- ``TestNoUnseatedPosition``: an AST scan of ``megamek_gym/sim``: every
  ``.x`` / ``.y`` write and ``.deploy()`` call is followed in its function by a
  seat (``place`` / ``place_unit`` / ``settle`` / ``elevation_at``); the
  exceptions are listed with their reason (``UNSEATED_OK``).
- ``TestChecker``: ``MEGAMEK_CHECK_ELEVATION`` (a subprocess: read at import).
- ``TestJavaBaseline``: the sim's elevation of a unit reconstructed from a Java
  state against Java's, by state class, on the stored Java corpus
  (``tests/data/java_elevation_states.json.gz``): exact counts, the baseline
  the buildings steps drive to 100 %.
"""

import os
import random
import subprocess
import sys
from pathlib import Path

import pytest

from megamek_gym.pytest_plugin import megamek_dir_for
from megamek_gym.sim import elevation as E
from megamek_gym.sim.board import Board, HexData, Terrain
from megamek_gym.sim.elevation import hex_elevation, unit_elevation
from megamek_gym.sim.game import Game
from megamek_gym.sim.los import los_height
from megamek_gym.sim.melee import _base_level, kick_elevation_ok
from megamek_gym.sim.movement import enumerate_moves
from megamek_gym.sim.replay_rng import ReplayRng
from megamek_gym.sim.reply import _ghost
from megamek_gym.sim.unit import UNIT_TEMPLATES, Location, Unit

REPO = Path(__file__).resolve().parents[1]
LOCUST, JENNER, TREB = "Locust LCT-1V", "Jenner JR7-D", "Trebuchet TBT-5S"

HILL, WATER1, WATER2, BRIDGE, ROOF, LOW_ROOF = (2, 2), (4, 4), (4, 5), (6, 4), (8, 2), (8, 6)


def _board(extra=None, width=12, height=10) -> Board:
    """Open ground with one of everything a unit can stand on / in."""
    hexes = {(x, y): HexData(0, Terrain.CLEAR) for x in range(width) for y in range(height)}
    hexes[HILL] = HexData(3, Terrain.CLEAR)
    hexes[(2, 3)] = HexData(1, Terrain.CLEAR)
    hexes[(2, 4)] = HexData(2, Terrain.CLEAR)
    hexes[WATER1] = HexData(0, Terrain.WATER, depth=1)
    hexes[WATER2] = HexData(0, Terrain.WATER, depth=2)
    hexes[BRIDGE] = HexData(0, Terrain.WATER, depth=1, bridge_cf=100, bridge_elev=1,
                            bridge_exits=0b111111)
    hexes[ROOF] = HexData(0, Terrain.BUILDING, bldg_cf=90, bldg_elev=2, bldg_type=3)
    hexes[LOW_ROOF] = HexData(0, Terrain.BUILDING, bldg_cf=15, bldg_elev=1, bldg_type=1)
    hexes.update(extra or {})
    return Board(width, height, hexes)


def _game(rl=LOCUST, opp=LOCUST, rl_start=(0, 0), opp_start=(11, 9), board=None, seed=1) -> Game:
    g = Game(rl_unit_name=rl, opponent_unit_names=opp, board=board or _board(),
             rl_start=rl_start, opp_starts=opp_start)
    g.reset(seed=seed)
    return g


def assert_seated(game: Game, *units) -> None:
    """Every unit's elevation was set for the hex it is in, to what the hex
    implies (the B1 invariant). The one exception is the sim's own checker's
    (``elevation._checked_unit_elevation``): a unit inside a building hex at a
    level inside it (``in_building_at``), where a skid that the building stops
    leaves it at the skid's elevation (TWGameManager.java:5131, :5404-5405,
    :5417-5418)."""
    for u in units or (game.rl_unit, *game.opp_units):
        assert u.elevation_at == (u.x, u.y), (u.entity_id, u.elevation_at, (u.x, u.y))
        if E.in_building_at(game.board, u.elevation, u.x, u.y):
            continue
        assert u.elevation == hex_elevation(game.board, u.x, u.y), (u.entity_id, u.x, u.y)


def _move_to(game: Game, unit: Unit, dest, jump=None, rolls=(), wrong_elevation=None):
    """Execute the unit's legal move to *dest* (any facing; *jump*: only a
    jump / only a ground move) on high dice. *wrong_elevation*: stored on the
    unit after the list is made, for the move to overwrite (on a board with
    buildings the list itself is Java's step search from the unit's own
    elevation, T-741: a nonsense start elevation makes nonsense paths)."""
    moves = enumerate_moves(unit, game.board)
    if wrong_elevation is not None:
        unit.elevation = wrong_elevation
    idx = next(i for i, m in enumerate(moves) if (m["dest_x"], m["dest_y"]) == dest
               and (jump is None or bool(m.get("is_jump")) == jump))
    game.rng = ReplayRng(list(rolls) or [6] * 40)
    return game._execute_move(unit, moves, idx, None)


EXPECTED = {(0, 0): 0, HILL: 0, WATER1: -1, WATER2: -2, BRIDGE: 1, ROOF: 2, LOW_ROOF: 1}


class TestAccessor:
    def test_hex_elevation_per_terrain(self):
        b = _board()
        assert {h: hex_elevation(b, *h) for h in EXPECTED} == EXPECTED

    def test_fresh_unit_and_direct_assignment_read_the_hex(self):
        b = _board()
        u = Unit(UNIT_TEMPLATES[LOCUST], 1, 0)
        assert u.elevation == 0 and u.elevation_at == ()
        for h, e in EXPECTED.items():
            u.x, u.y = h
            assert unit_elevation(u, b) == e
        u.deploy(*WATER2, 0)
        assert unit_elevation(u, b) == -2

    def test_place_is_state_until_the_unit_is_elsewhere(self):
        b = _board()
        u = Unit(UNIT_TEMPLATES[LOCUST], 1, 0)
        u.place(*ROOF, 0)                           # inside, ground floor
        assert (u.x, u.y, u.elevation, u.elevation_at) == (*ROOF, 0, ROOF)
        assert unit_elevation(u, b) == 0
        u.x, u.y = LOW_ROOF                         # moved without ``place``
        assert unit_elevation(u, b) == 1
        E.settle(u, b)
        assert (u.elevation, u.elevation_at) == (1, LOW_ROOF)
        E.place(u, b, *BRIDGE)
        assert (u.x, u.y, u.elevation, u.elevation_at) == (*BRIDGE, 1, BRIDGE)

    def test_switched_readers_follow_the_state(self):
        """Melee's levels read the unit's elevation, not its hex."""
        b = _board()
        a, t = Unit(UNIT_TEMPLATES[LOCUST], 1, 0), Unit(UNIT_TEMPLATES[LOCUST], 2, 1)
        a.x, a.y = 8, 3                             # street beside the building
        t.x, t.y = ROOF
        assert _base_level(t, b) == 2 and not kick_elevation_ok(a, t, b)
        t.place(*ROOF, 0)                           # same hex, ground floor
        assert _base_level(t, b) == 0 and kick_elevation_ok(a, t, b)

    def test_line_of_sight_reads_the_units_own_elevation(self):
        """Since scope step B4 line of sight and fire draw a unit where Java
        does (``firing.unit_top``: level + its elevation + height, 1 standing,
        0 prone) -- on the roof, inside on the ground floor, in a basement --
        the convention melee, movement and Princess use; until then a unit on a
        building hex was drawn on the hex surface + 1 whatever it did. The hex
        form (``los.los_height``: where a move puts a unit) is the unit's at
        the elevation a move gives it."""
        from megamek_gym.sim.firing import unit_top
        b = _board()
        u = Unit(UNIT_TEMPLATES[LOCUST], 1, 0)
        roof = b.building_elev(*ROOF)
        for elev in (roof, 0, -1):
            for prone in (False, True):
                u.place(*ROOF, elev)
                u.prone = prone
                assert unit_top(u, b) == (b.elevation(*ROOF) + elev + (0 if prone else 1),
                                          0 if prone else 1)
        u.place(*ROOF, roof)
        for prone in (False, True):
            u.prone = prone
            assert unit_top(u, b)[0] == los_height(b, *ROOF, prone)
        for h in ((0, 0), HILL, WATER1, WATER2, BRIDGE):
            for prone in (False, True):
                u.x, u.y, u.prone = h[0], h[1], prone
                assert unit_top(u, b)[0] == los_height(b, *h, prone)
        u.prone = False
        u.place(*WATER1, 0)                         # the state is read there
        assert unit_top(u, b)[0] == 1 and los_height(b, *WATER1, False) == 0

    def test_ghost_elsewhere_reads_its_hex_and_in_place_keeps_the_state(self):
        b = _board()
        u = Unit(UNIT_TEMPLATES[LOCUST], 1, 0)
        u.place(*ROOF, 0)
        assert unit_elevation(_ghost(u, *ROOF, 0, None), b) == 0
        assert unit_elevation(_ghost(u, *WATER2, 0, None), b) == -2
        assert unit_elevation(_ghost(u, *LOW_ROOF, 0, None), b) == 1
        assert (u.elevation, u.elevation_at) == (0, ROOF)

    def test_stand_in_without_the_state(self):
        from types import SimpleNamespace
        assert unit_elevation(SimpleNamespace(x=WATER1[0], y=WATER1[1]), _board()) == -1


class TestSeatInvariant:
    def test_inside_a_building_is_the_only_exception(self):
        """``assert_seated`` accepts a unit inside a building hex at a level
        inside it (a skid the building stopped), nothing else off the hex's
        elevation: above the roof, or off a non-building hex."""
        g = _game()
        u = g.rl_unit
        for elev in (0, 1):                         # ROOF: height 2, inside
            u.place(*ROOF, elev)
            assert_seated(g, u)
        for h, elev in ((ROOF, 3), (WATER2, 0), (HILL, 1)):
            u.place(*h, elev)
            with pytest.raises(AssertionError):
                assert_seated(g, u)


class TestEveryPositionSetter:
    @pytest.mark.parametrize("hex_", sorted(EXPECTED))
    def test_deployment_and_reset(self, hex_):
        g = _game(rl_start=hex_)
        assert (g.rl_unit.x, g.rl_unit.y) == hex_
        assert g.rl_unit.elevation == EXPECTED[hex_]
        assert_seated(g)
        # a second game from another hex: nothing of the first is left
        g.rl_unit.place(5, 5, 7)
        g.reset(seed=2, rl_start=(0, 0), opp_starts=hex_)
        assert_seated(g)
        assert g.opp_units[0].elevation == EXPECTED[hex_] and g.rl_unit.elevation == 0

    def test_env_reset_with_random_starts(self):
        from megamek_gym.config import MegaMekConfig
        from megamek_gym.sim.env import MegaMekSimEnv
        env = MegaMekSimEnv(MegaMekConfig(board="Map Set 6/16x17 Woodland", randomize_start=True,
                                          rl_unit=LOCUST, opponent_unit=LOCUST))
        for seed in range(3):
            env.reset(seed=seed)
            assert_seated(env._game)

    @pytest.mark.parametrize("start, dest", [
        ((4, 3), WATER1), ((4, 6), WATER2), ((6, 3), BRIDGE), ((8, 3), ROOF),
        ((8, 7), LOW_ROOF), ((2, 3), HILL), (WATER1, (4, 3)), (ROOF, (8, 3)),
        (BRIDGE, (6, 3)),
    ])
    def test_ground_move(self, start, dest):
        g = _game(rl=LOCUST, rl_start=start)
        u = g.rl_unit
        if dest == LOW_ROOF:
            g.board._bldg_cf[dest[0]][dest[1]] = 90      # strong enough to climb
            g.board._rebuild_cost_entries(*dest)
        _move_to(g, u, dest, jump=False, wrong_elevation=99)     # a wrong value to overwrite
        assert (u.x, u.y) == dest and not u.prone
        assert u.elevation == EXPECTED.get(dest, 0)
        assert_seated(g)

    @pytest.mark.parametrize("dest", [ROOF, WATER1, BRIDGE, (9, 3)])
    def test_jump(self, dest):
        g = _game(rl=JENNER, rl_start=(7, 3))
        u = g.rl_unit
        u.elevation = 99
        info = _move_to(g, u, dest, jump=True)
        assert (u.x, u.y) == dest and info is not None
        assert u.elevation == EXPECTED.get(dest, 0)
        assert_seated(g)

    def _skid_game(self, paved, extra=None):
        hexes = {h: HexData(0, Terrain.ROAD, paved=True) for h in paved}
        hexes.update(extra or {})
        b = _board(extra=hexes)
        g = _game(rl=LOCUST, rl_start=paved[0], board=b)
        return g, g.rl_unit, b

    def test_skid(self):
        """A failed skid roll: the fall in the hex left, then two hexes on;
        the unit is seated in every hex it passes (the last one counts)."""
        g, u, b = self._skid_game([(10, y) for y in range(10)])
        u.facing = 3
        side = next(t for t in (2, 4) if b.neighbor_table[10][3][t][0] >= 0)
        end = b.neighbor_table[10][3][side]
        move = {"dest_x": end[0], "dest_y": end[1], "facing": side, "mp_used": 9,
                "hexes_moved": 4, "success_probability": 0.9,
                "path": ((10, 1), (10, 2), (10, 3), end)}
        u.elevation = 99
        g.rng = ReplayRng([2, 2, 0, 3, 4, 6, 6, 3, 4])
        info = g._execute_move(u, [move], 0, (11, 9))
        assert info["skid"] and info["skid_stop"] == "distance" and (u.x, u.y) == (10, 5)
        assert u.elevation == 0
        assert_seated(g)

    def test_skid_into_water(self):
        g, u, b = self._skid_game([(10, y) for y in range(10)],
                                  extra={(10, 4): HexData(0, Terrain.WATER, depth=1)})
        u.facing = 3
        side = next(t for t in (2, 4) if b.neighbor_table[10][3][t][0] >= 0)
        end = b.neighbor_table[10][3][side]
        move = {"dest_x": end[0], "dest_y": end[1], "facing": side, "mp_used": 9,
                "hexes_moved": 4, "success_probability": 0.9,
                "path": ((10, 1), (10, 2), (10, 3), end)}
        g.rng = ReplayRng([2, 2, 0, 3, 4, 6, 6] + [3, 4] * 6)
        info = g._execute_move(u, [move], 0, (11, 9))
        assert info["skid_stop"] == "water" and (u.x, u.y) == (10, 4)
        assert u.elevation == -1
        assert_seated(g)

    def test_skid_off_the_board(self):
        """The unit leaves the board destroyed; where it was last seated is
        its hex."""
        g, u, b = self._skid_game([(1, 0), (0, 0)])
        d = next(d for d in range(6) if b.neighbor_table[1][0][d] == (0, 0))
        u.facing = d
        turn_to = next(t for t in range(6) if t != d and b.neighbor_table[0][0][t][0] >= 0)
        end = b.neighbor_table[0][0][turn_to]
        move = {"dest_x": end[0], "dest_y": end[1], "facing": turn_to, "mp_used": 12,
                "hexes_moved": 2, "success_probability": 0.9, "path": ((0, 0), end)}
        g.rng = ReplayRng([1, 1, 0, 3, 4, 6, 6] + [3, 4] * 4)
        info = g._execute_move(u, [move], 0, (11, 9))
        assert info["skid_stop"] == "off_board" and u.pushed_off_board and u.destroyed
        assert_seated(g, u)

    @pytest.mark.parametrize("start, into, e_from, e_to, elev", [
        ((4, 3), WATER1, 0, 0, -1),                 # into water
        ((4, 6), WATER2, 0, 0, -2),
        (HILL, (2, 1), 3, 0, 0),                    # off a level
        ((2, 1), (2, 1), 0, 0, 0),                  # in place
        (ROOF, ROOF, 2, 2, 2),                      # in place on a roof
    ])
    def test_fall(self, start, into, e_from, e_to, elev):
        g = _game(rl=LOCUST, rl_start=start)
        u = g.rl_unit
        u.elevation = 99
        g.rng = ReplayRng([0, 3, 4, 6, 6] + [3, 4] * 6)
        g._apply_fall(u, *into, e_from, e_to)
        assert u.prone and (u.x, u.y) == into and u.elevation == elev
        assert_seated(g)

    def test_failed_piloting_roll_and_the_walk_after_it(self):
        """A water-entry roll failed mid-move: the fall, the stand-up and the
        greedy walk on leave the unit seated wherever it ends."""
        moat = {(1, y): HexData(0, Terrain.WATER, depth=1) for y in range(10)}
        ended = set()
        for seed in range(12):
            g = _game(rl=LOCUST, rl_start=(0, 5), seed=seed, board=_board(extra=moat))
            u = g.rl_unit
            moves = enumerate_moves(u, g.board)
            cands = [i for i, m in enumerate(moves) if m["dest_x"] >= 2]
            assert cands
            # the water roll fails; then every roll passes (up and on) or
            # every later roll fails (it stays down)
            g.rng = ReplayRng([1, 1, 1, 3, 4, 6, 6] + [6 if seed % 2 else 1] * 60)
            info = g._execute_move(u, moves, cands[seed % len(cands)], None)
            assert info.get("fall_hex") is not None
            assert_seated(g)
            ended.add(u.x == 1)
        assert ended == {True, False}               # lay in the water / walked on

    def test_breach_death_mid_move(self):
        """A step into depth-2 water breaches a bare center torso and destroys
        the unit; the move stops there (``hull_breach``) and the unit is
        seated on the bottom of that hex."""
        g = _game(rl=LOCUST, rl_start=(4, 6))
        u = g.rl_unit
        u.armor[Location.CT] = [0 for _ in u.armor[Location.CT]]
        info = _move_to(g, u, WATER2, jump=False, wrong_elevation=99)
        assert info["hull_breach"] and u.destroyed and (u.x, u.y) == WATER2
        assert u.elevation == -2
        assert_seated(g, u)

    def test_bridge_collapse_under_the_mover(self):
        g = _game(rl=TREB, rl_start=(6, 3))
        u = g.rl_unit
        # The opponent wins seed 1's initiative and Princess walks onto the
        # deck in reset's first movement; two meks on one deck is a stacking
        # violation Java never builds (Compute.java:703-712, TODO.md T-540).
        # Scripted: she stands back on her start hex, off the bridge.
        opp = g.opp_units[0]
        E.place(opp, g.board, 11, 9)
        assert (opp.x, opp.y) == (11, 9) != BRIDGE
        g.board._bridge_cf[BRIDGE[0]][BRIDGE[1]] = 40    # a 50-ton mek
        u.facing = next(d for d in range(6) if g.board.neighbor_table[6][3][d] == BRIDGE)
        move = {"dest_x": BRIDGE[0], "dest_y": BRIDGE[1], "facing": u.facing, "mp_used": 1,
                "hexes_moved": 1, "success_probability": 1.0, "path": (BRIDGE,)}
        g.rng = ReplayRng([0, 3, 4, 6, 6] + [3, 4] * 8)
        info = g._execute_move(u, [move], 0, None)
        assert info["bridge_collapse"] and not g.board.has_bridge(*BRIDGE)
        assert (u.x, u.y) == BRIDGE and u.prone and u.elevation == -1
        assert_seated(g)

    def test_building_collapse_under_a_unit(self):
        """Absorbed damage takes the last CF: the hex is rubble and the unit is
        left standing on it (no fall, as before B1), at elevation 0."""
        g = _game(rl=LOCUST, rl_start=LOW_ROOF)
        u = g.rl_unit
        assert u.elevation == 1
        g.board._bldg_cf[LOW_ROOF[0]][LOW_ROOF[1]] = 1
        # the building's damage of a weapon hit (absorption, a miss, the cover;
        # firing.damage_building_at: at once in the firing phase, scope step B5)
        from megamek_gym.sim.firing import damage_building_at
        damage_building_at(g.board, *LOW_ROOF, 5, [u])
        assert not g.board.has_building(*LOW_ROOF)
        assert u.elevation == 0
        assert_seated(g)

    def test_collapse_under_another_unit(self):
        """``settle_hex`` (the skid's charge that brings a building down under
        a unit on its roof): only the units of that hex are re-seated."""
        g = _game(rl=LOCUST, rl_start=LOW_ROOF, opp_start=ROOF)
        rl, opp = g.rl_unit, g.opp_units[0]
        opp.place(*ROOF, 0)                         # a state the hex does not imply
        assert g.board.damage_building(*LOW_ROOF, 99)
        assert unit_elevation(rl, g.board) == 1     # not re-seated yet: the stored roof
        E.settle_hex([rl, opp, None], g.board, *LOW_ROOF)
        assert (rl.elevation, rl.elevation_at) == (0, LOW_ROOF)
        assert (opp.elevation, opp.elevation_at) == (0, ROOF)

    def test_clone_carries_the_state(self):
        g = _game(rl=LOCUST, rl_start=ROOF, opp_start=WATER2)
        g.rl_unit.place(*ROOF, 0)
        E.place(g.opp_units[0], g.board, *WATER2)
        c = g.clone(seed=5)
        assert (c.rl_unit.elevation, c.rl_unit.elevation_at) == (0, ROOF)
        assert unit_elevation(c.rl_unit, c.board) == 0
        assert (c.opp_units[0].elevation, c.opp_units[0].elevation_at) == (-2, WATER2)
        c.rl_unit.place(*LOW_ROOF, 1)
        E.place(c.opp_units[0], c.board, 0, 0)
        assert (g.rl_unit.elevation, g.rl_unit.elevation_at) == (0, ROOF)
        assert (g.opp_units[0].elevation, g.opp_units[0].elevation_at) == (-2, WATER2)

    @pytest.mark.parametrize("board_name, rl, opp", [
        ("Map Set 6/16x17 City (Downtown)", LOCUST, JENNER),
        ("Map Set 6/16x17 City (Downtown)", JENNER, LOCUST),
        ("Map Set 6/16x17 BattleForce 2", LOCUST, JENNER),
        ("Map Set 6/16x17 BattleForce 2", JENNER, TREB),
    ])
    def test_whole_games(self, request, board_name, rl, opp):
        """Seeded random-move games, half of the moves onto a roof, the deck
        or into water where there is one (the Locust skids, the Jenner jumps):
        after reset and after every step every unit on the board is seated."""
        try:
            megamek_dir = megamek_dir_for(request.config)
        except ValueError:
            megamek_dir = None
        if not megamek_dir:
            pytest.skip("needs the megamek tree (board files)")
        board = Board.from_file(Path(megamek_dir) / "megamek" / "data" / "boards" / f"{board_name}.board")
        seen = set()
        for seed in range(4):
            g = Game(rl_unit_name=rl, opponent_unit_names=opp, board=board,
                     rl_start=(7, 1), opp_starts=(8, 14), max_rounds=14)
            g.reset(seed=seed)
            rng = random.Random(seed)
            assert_seated(g)
            while not (g.terminated or g.truncated):
                c = g.clone(seed=seed)
                assert_seated(c)
                moves = g._cached_rl_moves
                off_ground = [i for i, m in enumerate(moves)
                              if hex_elevation(g.board, m["dest_x"], m["dest_y"]) != 0]
                pick = off_ground if off_ground and rng.random() < 0.5 else range(len(moves))
                g.step(pick[rng.randrange(len(pick))])
                assert_seated(g)
                seen.update(u.elevation for u in (g.rl_unit, *g.opp_units))
        assert len(seen) > 1                        # not only open ground


SEATS = {"place", "place_unit", "settle", "settle_hex"}

# (file, function) that set a position without seating it, each for a reason
UNSEATED_OK = {
    ("unit.py", "deploy"): "sets x / y / facing only; every caller (Game.reset) seats "
                           "the unit with place_unit right after (the .deploy() rule below)",
    ("unit.py", "place"): "the seat itself",
    ("movement.py", "reachable_closure"): "a throwaway probe built from the template, read "
                                          "only by enumerate_moves; unit_elevation reads its "
                                          "hex while it is stale, the value a seat would give",
    ("melee.py", "__init__"): "melee._At, a bare hex standing in as the attacker's position "
                              "for determine_hit_side (skid into a unit); not a unit",
}


def unseated_position_writes(source: str, filename: str) -> list[tuple[str, int, str]]:
    """Writes of a position (``<obj>.x =`` / ``<obj>.y =``, tuple targets
    included, and ``<obj>.deploy(...)`` calls) not followed, in the same
    function, by a seat: a call to ``place`` / ``place_unit`` / ``settle`` /
    ``settle_hex`` (bare or as an attribute) or an ``elevation_at``
    assignment, at or after the write's line. ``UNSEATED_OK`` functions are
    skipped."""
    import ast
    tree = ast.parse(source)
    found = []

    def targets(node):
        tg = (node.targets if isinstance(node, ast.Assign)
              else [node.target] if isinstance(node, (ast.AugAssign, ast.AnnAssign)) else [])
        for t in tg:
            yield from (t.elts if isinstance(t, (ast.Tuple, ast.List)) else [t])

    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if (filename, fn.name) in UNSEATED_OK:
            continue
        writes, seats = [], []
        for n in ast.walk(fn):
            for t in targets(n):
                if isinstance(t, ast.Attribute) and t.attr in ("x", "y"):
                    writes.append((n.lineno, ast.unparse(t)))
                if isinstance(t, ast.Attribute) and t.attr == "elevation_at":
                    seats.append(n.lineno)
            if isinstance(n, ast.Call):
                f = n.func
                name = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else None
                if name in SEATS:
                    seats.append(n.lineno)
                elif name == "deploy" and isinstance(f, ast.Attribute):
                    writes.append((n.lineno, ast.unparse(f) + "()"))
        for line, what in writes:
            if not any(s >= line for s in seats):
                found.append((fn.name, line, what))
    return found


class TestNoUnseatedPosition:
    """Every position write in ``megamek_gym/sim`` is followed by a seat
    (the class of the hull-breach ``unit.x, unit.y = hx, hy`` of d7cdfd5,
    which the merge with master brought in unseated)."""

    def test_sim_sources(self):
        sim = REPO / "megamek_gym" / "sim"
        bad = [(p.name, *w) for p in sorted(sim.rglob("*.py"))
               for w in unseated_position_writes(p.read_text(), p.name)]
        assert bad == []

    def test_exceptions_still_exist(self):
        """An exception whose function is gone or no longer writes a
        position is dropped from ``UNSEATED_OK``."""
        sim = REPO / "megamek_gym" / "sim"
        for (fname, func) in UNSEATED_OK:
            src = (sim / fname).read_text()
            assert f"def {func}(" in src, (fname, func)
            seatless = {k: v for k, v in UNSEATED_OK.items() if k != (fname, func)}
            import unittest.mock as mock
            with mock.patch.dict(UNSEATED_OK, seatless, clear=True):
                hits = [w for w in unseated_position_writes(src, fname) if w[0] == func]
            assert hits or func == "place", (fname, func)

    @pytest.mark.parametrize("body, flagged", [
        ("u.x, u.y = 1, 2\n    return u", True),
        ("u.x = 1\n    u.y = 2", True),
        ("u.deploy(1, 2, 0)", True),
        ("place(u, b, 1, 2)\n    u.x = 3", True),                 # the seat comes before
        ("u.x, u.y = 1, 2\n    place_unit(u, b, 1, 2)", False),
        ("u.x = 1\n    u.place(1, 2, 0)", False),
        ("u.deploy(1, 2, 0)\n    place_unit(u, b, 1, 2)", False),
        ("g.x, g.y = 1, 2\n    g.elevation_at = None", False),
        ("x, y = u.x, u.y", False),                               # a read
    ])
    def test_control(self, body, flagged):
        src = f"def f(u, b, g):\n    {body}\n"
        assert bool(unseated_position_writes(src, "control.py")) == flagged


class TestChecker:
    """``MEGAMEK_CHECK_ELEVATION``: the accessor raises on a unit whose position
    was set without ``place`` (``stale``) and on a stored value the hex does
    not imply (``hex``, the B1 invariant)."""

    SCRIPT = """
import sys
from megamek_gym.sim import elevation as E
from megamek_gym.sim.game import Game
from megamek_gym.sim.melee import _base_level
g = Game(rl_unit_name="Locust LCT-1V", opponent_unit_names="Locust LCT-1V")
g.reset(seed=3)
for _ in range(6):
    if g.terminated or g.truncated:
        break
    g.step(0)
u = g.rl_unit
_base_level(u, g.board)
mode = sys.argv[1]
if mode == "moved":
    u.x += 1
elif mode == "wrong":
    u.place(u.x, u.y, 5)
try:
    _base_level(u, g.board)
except E.StaleElevation as exc:
    print("RAISED", exc)
else:
    print("OK")
"""

    def _run(self, check: str, mode: str) -> str:
        env = dict(os.environ, MEGAMEK_CHECK_ELEVATION=check, MEGAMEK_PURE_PYTHON_PATHFIND="1",
                   PYTHONPATH=os.pathsep.join([str(REPO), os.environ.get("PYTHONPATH", "")]))
        if not check:
            env.pop("MEGAMEK_CHECK_ELEVATION")
        out = subprocess.run([sys.executable, "-W", "ignore", "-c", self.SCRIPT, mode], env=env,
                             capture_output=True, text=True, cwd=str(REPO), timeout=120)
        assert out.returncode == 0, out.stderr
        return out.stdout.strip()

    @pytest.mark.parametrize("check, mode, raised", [
        ("", "moved", False), ("", "wrong", False),
        ("stale", "played", False), ("stale", "moved", True), ("stale", "wrong", False),
        ("hex", "played", False), ("hex", "moved", True), ("hex", "wrong", True),
    ])
    def test_modes(self, check, mode, raised):
        assert self._run(check, mode).startswith("RAISED" if raised else "OK")

    def test_unknown_mode_is_refused(self):
        env = dict(os.environ, MEGAMEK_CHECK_ELEVATION="yes",
                   PYTHONPATH=os.pathsep.join([str(REPO), os.environ.get("PYTHONPATH", "")]))
        out = subprocess.run([sys.executable, "-c", "import megamek_gym.sim.elevation"], env=env,
                             capture_output=True, text=True, cwd=str(REPO), timeout=120)
        assert out.returncode != 0 and "MEGAMEK_CHECK_ELEVATION" in out.stderr


class TestJavaBaseline:
    """The measured baseline of B1 against Java (megamek ``6463b6e96d``, 875
    corpus games: ``ac10`` 160, ``topup`` 660, ``skid`` 36, ``probe`` 7,
    ``inside`` 4, ``water`` 8): [states, states in which the sim unit reconstructed from the
    Java state has Java's elevation] per source and state class. Exact where a
    move puts a unit (ground, water, deck, roof); never where only a skid, a
    fall, a collapse or a placement puts it (inside, basement, rubble, under
    the bridge; no state under a bridge in this collection) -- the sim seats
    every unit where its hex implies. The later
    buildings steps raise these counts; a change here is a behaviour change.

    The two roof states of the firing reports that differ: Java has the unit
    at elevation 0 and not in a building on a hex the record still shows as a
    standing building (the hex collapsed in that phase; the record's board
    state is the observation's; checked on the one of the 4df46c5cb8
    collection, not on these two)."""

    EXPECTED = {
        "unit": {"ground": [49444, 49444], "water1": [2325, 2325], "water2+": [63, 63],
                 "bridge-deck": [208, 208], "under-bridge": [0, 0], "roof": [625, 625],
                 "inside": [2799, 0], "basement": [610, 0], "rubble": [40, 0]},
        "fire": {"ground": [41612, 41612], "water1": [2219, 2219], "water2+": [60, 60],
                 "bridge-deck": [206, 206], "under-bridge": [0, 0], "roof": [91, 89],
                 "inside": [682, 0], "basement": [74, 0], "rubble": [38, 0]},
    }

    @pytest.fixture(scope="class")
    def result(self, request):
        from tests.sim_validation import elevation_states as ES
        try:
            megamek_dir_for(request.config)
        except ValueError:
            pytest.skip("needs the megamek tree (board files)")
        fx = ES.load_fixture()
        return fx, ES.table(fx["rows"])

    def test_fixture(self, result):
        fx, _ = result
        assert fx["megamek"] == ["6463b6e96d"] and fx["games"] == 875
        assert fx["sets"] == {"ac10": 160, "inside": 4, "probe": 7, "skid": 36, "topup": 660,
                              "water": 8}
        assert sum(r[-1] for r in fx["rows"]) == 101096 and len(fx["rows"]) == 3152

    def test_agreement_by_state_class(self, result):
        _, res = result
        assert res["table"] == self.EXPECTED

    def test_differences(self, result):
        """Every difference is Java below the sim's roof / deck: inside
        (Java 0), in a basement (-1 / -2), on rubble (0), under the bridge
        (-1, the sim: the deck at 0)."""
        _, res = result
        assert sum(res["diff"].values()) == 4245
        for (source, cls, java, sim), n in res["diff"].items():
            assert java < sim, (source, cls, java, sim)
            assert java == {"inside": 0, "rubble": 0, "roof": 0, "under-bridge": -1}.get(cls, java)
            assert cls != "basement" or java in (-1, -2)

    def test_reconstructed_unit_takes_javas_elevation(self, result):
        """``reconstruct_unit`` seats the unit at Java's own elevation
        (buildings step B2, worklist row 15; in B1 it assigned the position
        and the accessor read the hex). The table above stays B1's: where a
        move into the hex puts a unit (``elevation_states.sim_elevation``)."""
        from tests.sim_validation import corpus as C
        n = 0
        for st in C.load_fixture()["states"]:
            if st["k"] != "move":
                continue
            board = C.board_for(st["board"])
            for u in st["units"]:
                if "elevation" not in u:
                    continue
                unit = C.rebuild_unit(u)
                assert unit.elevation_at == (u["x"], u["y"])
                assert unit_elevation(unit, board) == u["elevation"]
                n += 1
            if n > 200:
                break
        assert n > 200
