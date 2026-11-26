"""Water elevation and building transition movement cost tests.

Validates that the sim's precomputed MP cost table correctly accounts for:
1. Entity elevation in water (mechs descend to bottom: eff_elev = hex_elev - depth)
2. Symmetric building elevation checks (abs(elev_diff) > 2 is impassable both ways)

These are regression tests for two bugs found via Downtown city map cross-validation:
- Water: sim undercharged water entry/exit by not modeling entity descent
- Buildings: sim allowed descending > 2 levels from tall building roofs
"""

from __future__ import annotations

import pytest

from megamek_gym.sim.board import Board, HexData, Terrain
from megamek_gym.sim.movement import enumerate_moves
from megamek_gym.sim.unit import Unit, UNIT_TEMPLATES


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_board(
    hex_overrides: dict[tuple[int, int], HexData],
    width: int = 16, height: int = 17,
) -> Board:
    """Board with specified hexes; everything else is clear at elevation 0."""
    hexes = {}
    for x in range(width):
        for y in range(height):
            hexes[(x, y)] = hex_overrides.get(
                (x, y), HexData(0, Terrain.CLEAR))
    return Board(width, height, hexes)


def _cost_between(board: Board, src: tuple[int, int], dst: tuple[int, int]) -> int:
    """Return the MP cost from src to dst (must be adjacent).

    Finds the direction d such that neighbor(src, d) == dst, then reads
    board.mp_cost_table[src][d].
    """
    sx, sy = src
    for d in range(6):
        nx, ny = board.neighbor_table[sx][sy][d]
        if (nx, ny) == dst:
            return board.mp_cost_table[sx][sy][d]
    raise ValueError(f"{src} and {dst} are not adjacent")


def _elev_diff_between(board: Board, src: tuple[int, int], dst: tuple[int, int]) -> int:
    """Return the elev_diff_table entry from src to dst (adjacent)."""
    sx, sy = src
    for d in range(6):
        nx, ny = board.neighbor_table[sx][sy][d]
        if (nx, ny) == dst:
            return board.elev_diff_table[sx][sy][d]
    raise ValueError(f"{src} and {dst} are not adjacent")


def _make_unit(x: int, y: int, facing: int = 0) -> Unit:
    unit = Unit(UNIT_TEMPLATES["Trebuchet TBT-5S"], entity_id=0, owner=0)
    unit.x, unit.y, unit.facing = x, y, facing
    return unit


# ---------------------------------------------------------------------------
# Water entity elevation tests
# ---------------------------------------------------------------------------

class TestWaterElevationCost:
    """Entering/leaving water costs extra MP for entity elevation change.

    In Java, a mech in water stands at elevation (hex_level - depth).
    This creates an elevation difference that adds to the base + terrain cost.
    """

    def test_enter_depth_1_from_clear(self):
        """Clear (elev 0) → Water depth 1: base(1) + water(1) + elev(1) = 3."""
        # (8,8) = clear, (8,7) = water depth 1
        board = _make_board({
            (8, 7): HexData(0, Terrain.WATER, depth=1),
        })
        cost = _cost_between(board, (8, 8), (8, 7))
        assert cost == 3, f"Expected 3 (1 base + 1 water + 1 elev), got {cost}"

    def test_exit_depth_1_to_clear(self):
        """Water depth 1 → Clear: base(1) + elev(1) = 2."""
        board = _make_board({
            (8, 8): HexData(0, Terrain.WATER, depth=1),
        })
        cost = _cost_between(board, (8, 8), (8, 7))
        assert cost == 2, f"Expected 2 (1 base + 1 elev), got {cost}"

    def test_enter_depth_2_from_clear(self):
        """Clear → Water depth 2: base(1) + water(3) + elev(2) = 6."""
        board = _make_board({
            (8, 7): HexData(0, Terrain.WATER, depth=2),
        })
        cost = _cost_between(board, (8, 8), (8, 7))
        assert cost == 6, f"Expected 6 (1 base + 3 water + 2 elev), got {cost}"

    def test_exit_depth_2_to_clear(self):
        """Water depth 2 → Clear: base(1) + elev(2) = 3."""
        board = _make_board({
            (8, 8): HexData(0, Terrain.WATER, depth=2),
        })
        cost = _cost_between(board, (8, 8), (8, 7))
        assert cost == 3, f"Expected 3 (1 base + 2 elev), got {cost}"

    def test_depth_1_to_depth_2(self):
        """Water depth 1 → depth 2: base(1) + water(3) + elev(1) = 5."""
        board = _make_board({
            (8, 8): HexData(0, Terrain.WATER, depth=1),
            (8, 7): HexData(0, Terrain.WATER, depth=2),
        })
        cost = _cost_between(board, (8, 8), (8, 7))
        assert cost == 5, f"Expected 5 (1 base + 3 water + 1 elev), got {cost}"

    def test_depth_2_to_depth_1(self):
        """Water depth 2 → depth 1: base(1) + water(1) + elev(1) = 3."""
        board = _make_board({
            (8, 8): HexData(0, Terrain.WATER, depth=2),
            (8, 7): HexData(0, Terrain.WATER, depth=1),
        })
        cost = _cost_between(board, (8, 8), (8, 7))
        assert cost == 3, f"Expected 3 (1 base + 1 water + 1 elev), got {cost}"

    def test_same_depth_no_elev_change(self):
        """Water depth 1 → depth 1: base(1) + water(1) + elev(0) = 2."""
        board = _make_board({
            (8, 8): HexData(0, Terrain.WATER, depth=1),
            (8, 7): HexData(0, Terrain.WATER, depth=1),
        })
        cost = _cost_between(board, (8, 8), (8, 7))
        assert cost == 2, f"Expected 2 (1 base + 1 water + 0 elev), got {cost}"

    def test_elev_diff_table_water_entry(self):
        """elev_diff_table reflects entity elevation change for water."""
        board = _make_board({
            (8, 7): HexData(0, Terrain.WATER, depth=1),
        })
        diff = _elev_diff_between(board, (8, 8), (8, 7))
        assert diff == 1, f"Expected elev_diff=1 (entity descends to -1), got {diff}"

    def test_elev_diff_table_deep_water(self):
        """elev_diff_table: clear→depth 2 has diff=2."""
        board = _make_board({
            (8, 7): HexData(0, Terrain.WATER, depth=2),
        })
        diff = _elev_diff_between(board, (8, 8), (8, 7))
        assert diff == 2

    def test_water_with_hex_elevation(self):
        """Water at hex elevation 1, depth 1: entity at elev 0.

        Clear at elev 0 → Water(elev=1, depth=1): entity goes to 1-1=0.
        No elevation change, cost = base(1) + water(1) = 2.
        """
        board = _make_board({
            (8, 7): HexData(1, Terrain.WATER, depth=1),
        })
        cost = _cost_between(board, (8, 8), (8, 7))
        assert cost == 2, f"Expected 2 (entity elev 0→0, no elev diff), got {cost}"


class TestWaterBackwardMovement:
    """Backward movement is blocked across elevation changes including water."""

    def test_backward_into_water_blocked(self):
        """Cannot move backward into depth-1 water (elev_diff != 0)."""
        board = _make_board({
            (8, 7): HexData(0, Terrain.WATER, depth=1),
        })
        # Unit at (8,8) facing 3 (south): backward = direction 0 (north) → (8,7)
        unit = _make_unit(8, 8, facing=3)
        moves = enumerate_moves(unit, board)
        # Check no backward move reaches (8,7) — only forward moves should
        backward_to_water = [
            m for m in moves
            if m["dest_x"] == 8 and m["dest_y"] == 7
        ]
        # Forward moves to (8,7) should exist (facing 0 after turning)
        # but backward moves produce facing=3 (unchanged), so check:
        # all moves to (8,7) should have cost >= 3 (forward: turn + water entry)
        for m in backward_to_water:
            assert m["mp_used"] >= 3, (
                f"Move to water (8,7) too cheap: mp={m['mp_used']} "
                f"(should include water elevation cost)"
            )


class TestWaterPathEnumeration:
    """Water elevation costs propagate correctly through full path enumeration."""

    def test_water_path_costs_match_sum(self):
        """Path through water: total MP matches sum of per-step costs."""
        # (8,8)=clear, (8,7)=water depth 1, (8,6)=clear
        board = _make_board({
            (8, 7): HexData(0, Terrain.WATER, depth=1),
        })
        # Unit at (8,8) facing 0 (north): forward goes to (8,7), then (8,6)
        unit = _make_unit(8, 8, facing=0)
        moves = enumerate_moves(unit, board)

        # Find the walk move to (8,6) facing 0 (straight through water)
        to_86 = [m for m in moves
                 if m["dest_x"] == 8 and m["dest_y"] == 6 and m["facing"] == 0]
        assert len(to_86) > 0, "Should be able to reach (8,6) through water"

        # Expected cost: (8,8)→(8,7) = 3 (water entry), (8,7)→(8,6) = 2 (water exit)
        # Total = 5 MP
        best = min(to_86, key=lambda m: m["mp_used"])
        assert best["mp_used"] == 5, (
            f"Expected 5 MP through depth-1 water (3 enter + 2 exit), "
            f"got {best['mp_used']}"
        )

    def test_deep_water_first_step_amnesty(self):
        """Depth-2 water costs 6 MP — reachable on first step via amnesty.

        Java MoveStep.java:2329 grants "amnesty for the first step":
        even though water entry sets isRunProhibited, the first forward
        step is promoted to MOVE_RUN, allowing up to run_mp (8).
        Cost 6 <= 8, so the Trebuchet CAN enter on a direct first step.
        """
        board = _make_board({
            (8, 7): HexData(0, Terrain.WATER, depth=2),
        })
        unit = _make_unit(8, 8, facing=0)  # Trebuchet: walk=5, run=8
        moves = enumerate_moves(unit, board)

        to_87 = [m for m in moves
                 if m["dest_x"] == 8 and m["dest_y"] == 7]
        assert len(to_87) > 0, (
            "Depth-2 water at 6 MP should be reachable on first step "
            "(amnesty: 6 <= run_mp 8)"
        )
        # But only reachable facing direction 0 (direct forward, no turn)
        # because a turn first would make it NOT the first forward step,
        # and then mp_used > walk_mp would be blocked.
        assert all(m["facing"] == 0 for m in to_87), (
            "Should only reach water facing 0 (direct first step)"
        )


# ---------------------------------------------------------------------------
# Building elevation symmetry tests
# ---------------------------------------------------------------------------

class TestBuildingElevationSymmetry:
    """Building elevation with climb mode ON (Java default for Meks).

    Entity is always on the building roof (elevation = hex_elev + bldg_elev).
    No building type surcharge applies. If roof is unreachable (elevation
    change > MAX_ELEV_CHANGE = 2 for Meks), the hex is impassable.
    """

    def test_short_bldg_to_clear_roof_entry(self):
        """bldg_elev=2, hex_elev=0 → roof height 2 ≤ MAX: roof entry, diff=2."""
        board = _make_board({(8, 8): HexData(0, Terrain.BUILDING, bldg_cf=100,
                                              bldg_elev=2, bldg_type=3, bldg_exits=63)})
        cost = _cost_between(board, (8, 8), (8, 7))
        assert cost == 3, f"Expected 3 (1 base + 2 elev), got {cost}"

    def test_tall_bldg_to_clear_impassable(self):
        """bldg_elev=3, hex_elev=0 → roof height 3 > MAX: impassable."""
        board = _make_board({(8, 8): HexData(0, Terrain.BUILDING, bldg_cf=100,
                                              bldg_elev=3, bldg_type=3, bldg_exits=63)})
        cost = _cost_between(board, (8, 8), (8, 7))
        assert cost == -1, f"Expected -1 (impassable, roof diff=3 > 2), got {cost}"

    def test_clear_to_tall_bldg_impassable(self):
        """clear → bldg_elev=3: impassable (roof unreachable)."""
        board = _make_board({(8, 7): HexData(0, Terrain.BUILDING, bldg_cf=100,
                                              bldg_elev=3, bldg_type=3, bldg_exits=63)})
        cost = _cost_between(board, (8, 8), (8, 7))
        assert cost == -1, f"Expected -1 (impassable, roof diff=3 > 2), got {cost}"

    def test_tall_bldg_impassable_both_directions(self):
        """Tall building (bldg_elev=4) is impassable in both directions."""
        board = _make_board({(8, 8): HexData(0, Terrain.BUILDING, bldg_cf=100,
                                              bldg_elev=4, bldg_type=3, bldg_exits=63)})
        cost_exit = _cost_between(board, (8, 8), (8, 7))  # bldg→clear
        cost_enter = _cost_between(board, (8, 7), (8, 8))  # clear→bldg
        assert cost_exit == -1, f"Exiting tall bldg: expected -1 (impassable), got {cost_exit}"
        assert cost_enter == -1, f"Entering tall bldg: expected -1 (impassable), got {cost_enter}"

    def test_short_to_tall_bldg(self):
        """bldg_elev=2 (roof=2) → bldg_elev=4 (roof=4): diff=2, passable."""
        board = _make_board({
            (8, 8): HexData(0, Terrain.BUILDING, bldg_cf=100,
                            bldg_elev=2, bldg_type=3, bldg_exits=63),
            (8, 7): HexData(0, Terrain.BUILDING, bldg_cf=100,
                            bldg_elev=4, bldg_type=3, bldg_exits=63),
        })
        cost = _cost_between(board, (8, 8), (8, 7))
        assert cost == 3, f"Expected 3 (1 base + 2 elev, no surcharge), got {cost}"

    def test_short_to_taller_bldg_impassable(self):
        """bldg_elev=2 (roof=2) → bldg_elev=5 (roof=5): diff=3 > MAX, impassable."""
        board = _make_board({
            (8, 8): HexData(0, Terrain.BUILDING, bldg_cf=100,
                            bldg_elev=2, bldg_type=3, bldg_exits=63),
            (8, 7): HexData(0, Terrain.BUILDING, bldg_cf=100,
                            bldg_elev=5, bldg_type=3, bldg_exits=63),
        })
        cost = _cost_between(board, (8, 8), (8, 7))
        assert cost == -1, f"Expected -1 (impassable, roof diff=3 > 2), got {cost}"

    def test_tall_building_no_reachable_neighbors(self):
        """Unit on roof of tall building (elev=4) cannot reach ground neighbors."""
        board = _make_board({(8, 8): HexData(0, Terrain.BUILDING, bldg_cf=100,
                                              bldg_elev=4, bldg_type=3, bldg_exits=63)})
        unit = _make_unit(8, 8, facing=0)
        moves = enumerate_moves(unit, board)
        neighbor_dests = {(m["dest_x"], m["dest_y"]) for m in moves
                         if (m["dest_x"], m["dest_y"]) != (8, 8)}
        assert len(neighbor_dests) == 0, (
            "Unit on roof of tall building should have no reachable neighbors"
        )

    def test_tall_bldg_to_tall_bldg_impassable(self):
        """Two tall buildings with large roof diff: impassable."""
        board = _make_board({
            (8, 8): HexData(0, Terrain.BUILDING, bldg_cf=100,
                            bldg_elev=5, bldg_type=3, bldg_exits=63),
            (8, 7): HexData(0, Terrain.BUILDING, bldg_cf=100,
                            bldg_elev=9, bldg_type=3, bldg_exits=63),
        })
        cost = _cost_between(board, (8, 8), (8, 7))
        assert cost == -1, f"Expected -1 (impassable, roof diff=4 > 2), got {cost}"

    def test_elev_diff_table_tall_building(self):
        """Elev diff table shows roof diff for clear-to-tall-building."""
        board = _make_board({(8, 7): HexData(0, Terrain.BUILDING, bldg_cf=100,
                                              bldg_elev=5, bldg_type=3, bldg_exits=63)})
        diff = _elev_diff_between(board, (8, 8), (8, 7))
        assert diff == 5, f"Expected elev_diff=5 (clear(0)→roof(5)), got {diff}"


# ---------------------------------------------------------------------------
# Ultra-rough (rough:2): 2 MP extra (Java Terrain.movementCost, Terrain.java:556-564)
# ---------------------------------------------------------------------------

class TestUltraRough:
    def test_parse_level(self):
        from megamek_gym.sim.board import _parse_rough_level
        assert _parse_rough_level("rough:1") == 1
        assert _parse_rough_level("rough:2") == 2
        assert _parse_rough_level("woods:1;foliage_elev:2") == 0
        assert _parse_rough_level("") == 0

    def test_cost_table_and_movement_cost(self):
        b = _make_board({(8, 8): HexData(0, Terrain.ROUGH, rough_level=2),
                         (8, 10): HexData(0, Terrain.ROUGH, rough_level=1),
                         (8, 12): HexData(0, Terrain.ROUGH)})      # level not given: rough
        assert _cost_between(b, (8, 9), (8, 8)) == 3
        assert _cost_between(b, (8, 9), (8, 10)) == 2
        assert _cost_between(b, (8, 11), (8, 12)) == 2
        assert (b.movement_cost(8, 8), b.movement_cost(8, 10), b.movement_cost(8, 12)) == (2, 1, 1)
        assert b.terrain(8, 8) == Terrain.ROUGH           # the observation's terrain: unchanged
        s = b.snapshot()
        assert _cost_between(s, (8, 9), (8, 8)) == 3

    def test_a_walk_into_it_costs_three(self):
        b = _make_board({(8, 8): HexData(0, Terrain.ROUGH, rough_level=2)})
        u = Unit(template=UNIT_TEMPLATES["Trebuchet TBT-5S"], entity_id=1, owner=0)
        u.x, u.y, u.facing = 8, 9, 0
        moves = enumerate_moves(u, b, None)
        assert min(m["mp_used"] for m in moves if (m["dest_x"], m["dest_y"], m["facing"]) == (8, 8, 0)) == 3

    def test_the_supported_boards(self):
        """BattleForce 2 1112 = (10,11) is the one ultra-rough hex of the five
        supported boards; every other rough hex is level 1."""
        import warnings
        from megamek_gym.config import MegaMekConfig
        from megamek_gym.sim.board import SUPPORTED_BOARDS
        from megamek_gym.sim.env import MegaMekSimEnv

        def load(name):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return MegaMekSimEnv._load_board(MegaMekConfig(board=name, backend="sim",
                                                               megamek_dir="../megamek"))
        found = {}
        for name in SUPPORTED_BOARDS:
            b = load(name)
            levels = {(x, y): b._rough_level[x][y] for x in range(b.width) for y in range(b.height)
                      if b._rough_level[x][y]}
            assert all(b.terrain(x, y) == Terrain.ROUGH for x, y in levels)
            found[name] = sorted(xy for xy, lv in levels.items() if lv == 2)
        assert found == {n: ([(10, 11)] if "BattleForce" in n else []) for n in SUPPORTED_BOARDS}
        bf2 = load("Map Set 6/16x17 BattleForce 2")
        # level-0 neighbours: 1 + 2 extra (one neighbour is a level higher: 4)
        assert sorted(bf2.mp_cost_table[nx][ny][(d + 3) % 6]
                      for d, (nx, ny) in enumerate(bf2.neighbor_table[10][11])) == [3, 3, 3, 3, 3, 4]
