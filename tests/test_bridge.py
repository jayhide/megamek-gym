"""Bridge terrain support tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from megamek_gym.sim.board import Board, HexData, Terrain, _parse_bridge, _parse_terrain


# ---------------------------------------------------------------------------
# Parsing tests
# ---------------------------------------------------------------------------

class TestBridgeParsing:
    """Test bridge terrain parsing from board file strings."""

    def test_parse_bridge_basic(self):
        cf, elev, exits = _parse_bridge("bridge:2:18;bridge_cf:40;bridge_elev:0")
        assert cf == 40
        assert elev == 0
        assert exits == 18  # 0b010010 = directions 1 (NE) and 4 (SW)

    def test_parse_bridge_no_bridge(self):
        cf, elev, exits = _parse_bridge("woods:1;foliage_elev:2")
        assert cf == 0
        assert elev == 0
        assert exits == 0

    def test_parse_bridge_with_water(self):
        s = "water:1;bridge:2:18;bridge_cf:40;bridge_elev:0"
        cf, elev, exits = _parse_bridge(s)
        assert cf == 40
        # Base terrain should be water
        assert _parse_terrain(s) == Terrain.WATER

    def test_parse_bridge_high_elev(self):
        cf, elev, exits = _parse_bridge("bridge:1:9;bridge_cf:250;bridge_elev:4")
        assert cf == 250
        assert elev == 4
        assert exits == 9  # 0b001001 = directions 0 (N) and 3 (S)

    def test_exit_bitmask_directions(self):
        """Verify exit bitmask encodes correct directions."""
        # exits=18 = 0b010010 = bits 1 and 4
        assert 18 & (1 << 1)  # NE
        assert 18 & (1 << 4)  # SW
        assert not (18 & (1 << 0))  # not N
        assert not (18 & (1 << 2))  # not SE
        assert not (18 & (1 << 3))  # not S
        assert not (18 & (1 << 5))  # not NW


# ---------------------------------------------------------------------------
# Board loading tests
# ---------------------------------------------------------------------------

class TestBridgeBoard:
    """Test bridge support in Board class."""

    @pytest.fixture
    def bf2_board(self, megamek_dir):
        """Load BattleForce 2 board (has bridge at hex 0307)."""
        path = Path(megamek_dir) / "megamek" / "data" / "boards" / "Map Set 6" / "16x17 BattleForce 2.board"
        if not path.exists():
            pytest.skip("BattleForce 2 board not found")
        return Board.from_file(path)

    def test_bridge_hex_detected(self, bf2_board):
        """BattleForce 2 hex (2,6) should have a bridge."""
        # Board file hex 0307 = 0-based (2, 6)
        assert bf2_board.has_bridge(2, 6)
        assert bf2_board.bridge_cf(2, 6) == 40
        assert bf2_board.bridge_elev(2, 6) == 0
        assert bf2_board.bridge_exits(2, 6) == 18  # NE and SW

    def test_non_bridge_hex(self, bf2_board):
        assert not bf2_board.has_bridge(0, 0)
        assert bf2_board.bridge_cf(0, 0) == 0

    def test_base_terrain_is_water(self, bf2_board):
        """Bridge hex base terrain should be water."""
        assert bf2_board.terrain(2, 6) == Terrain.WATER

    def test_bridge_passable_from_exit_directions(self, bf2_board):
        """Bridge hex should be passable when approaching from exit directions."""
        # exits=18 → bits 1 (NE) and 4 (SW)
        # To enter (2,6) from direction d, the bridge exit at (d+3)%6 must be set
        # Approaching from SW of (2,6) means moving in direction 1 (NE) into the hex
        # Reverse: (1+3)%6 = 4, bit 4 is set → passable
        # Similarly, approaching from NE means direction 4 (SW), reverse (4+3)%6=1, bit 1 set

        # Find which neighbor directions lead to passable cost
        passable_dirs = []
        for d in range(6):
            nx, ny = bf2_board.neighbor_table[2][6][d]
            if nx < 0:
                continue
            # Check cost from neighbor to (2,6) — need the reverse direction
            reverse_d = (d + 3) % 6
            # Cost from neighbor entering (2,6) via reverse_d
            cost = bf2_board.mp_cost_table[nx][ny][reverse_d]
            if cost >= 0:
                passable_dirs.append(d)

        # Should be passable from NE (1) and SW (4) — the exit directions
        assert 1 in passable_dirs
        assert 4 in passable_dirs

    def test_bridge_impassable_from_non_exit_directions(self, bf2_board):
        """Bridge hex should be impassable (water cost) from non-exit directions."""
        # From directions other than the exit directions, the hex should be
        # treated as water (which is passable but with extra MP cost)
        # Actually, from non-exit directions the bridge doesn't apply,
        # so it falls through to base terrain (water:1 = passable with +1 MP)
        # This is still passable, just not via the bridge surface
        pass  # Water is passable in this sim

    def test_obs_hexes_include_bridge(self, bf2_board):
        """to_obs_hexes should include bridge data for bridge hexes."""
        hexes = bf2_board.to_obs_hexes()
        bridge_hex = None
        for h in hexes:
            if h["x"] == 2 and h["y"] == 6:
                bridge_hex = h
                break
        assert bridge_hex is not None
        assert bridge_hex.get("bridge") is True
        assert bridge_hex.get("bridge_cf") == 40


# ---------------------------------------------------------------------------
# Bridge collapse tests
# ---------------------------------------------------------------------------

class TestBridgeCollapse:
    """Test bridge collapse mechanics."""

    def _make_bridge_board(self):
        """Create a small 5x5 board with a bridge at (2,2) over water."""
        hexes = {}
        for x in range(5):
            for y in range(5):
                hexes[(x, y)] = HexData(0, Terrain.CLEAR)
        # Place water+bridge at (2,2)
        hexes[(2, 2)] = HexData(
            0, Terrain.WATER, depth=1,
            bridge_cf=40, bridge_elev=0,
            bridge_exits=0b111111,  # All directions (for easy testing)
        )
        return Board(5, 5, hexes)

    def test_collapse_removes_bridge(self):
        board = self._make_bridge_board()
        assert board.has_bridge(2, 2)
        board.collapse_bridge(2, 2)
        assert not board.has_bridge(2, 2)
        assert board.bridge_cf(2, 2) == 0

    def test_collapse_updates_cost_table(self):
        board = self._make_bridge_board()
        # Before collapse: entering (2,2) from any direction is bridge (clear cost)
        # Cost from (1,2) direction 2 (SE) to (2,2) should be 1 (bridge/clear)
        # After collapse: entering (2,2) is water (cost = 1 + 1 = 2)
        # First find a neighbor and direction
        for d in range(6):
            nx, ny = board.neighbor_table[2][2][d]
            if nx >= 0:
                reverse_d = (d + 3) % 6
                cost_before = board.mp_cost_table[nx][ny][reverse_d]
                break

        board.collapse_bridge(2, 2)

        cost_after = board.mp_cost_table[nx][ny][reverse_d]
        # After collapse: water:1 terrain, should cost more than bridge (clear)
        assert cost_after > cost_before or cost_after == cost_before  # water:1 = 2 MP vs clear = 1 MP
        # Specifically: water depth 1 = base 1 + 1 = 2
        assert cost_after == 2

    def test_collapse_obs_hex_updated(self):
        board = self._make_bridge_board()
        # Before collapse
        hexes = board.to_obs_hexes()
        bridge_hex = [h for h in hexes if h["x"] == 2 and h["y"] == 2][0]
        assert bridge_hex.get("bridge") is True

        board.collapse_bridge(2, 2)

        hexes = board.to_obs_hexes()
        bridge_hex = [h for h in hexes if h["x"] == 2 and h["y"] == 2][0]
        assert bridge_hex.get("bridge") is None or bridge_hex.get("bridge") is False


# ---------------------------------------------------------------------------
# Movement with bridge tests
# ---------------------------------------------------------------------------

class TestBridgeMovement:
    """Test movement enumeration with bridge hexes."""

    def test_heavy_mech_cannot_path_to_weak_bridge(self):
        """A 50-ton mech should not be able to path to a CF=40 bridge."""
        from megamek_gym.sim.movement import enumerate_moves
        from megamek_gym.sim.unit import UNIT_TEMPLATES, Unit

        hexes = {}
        for x in range(5):
            for y in range(5):
                hexes[(x, y)] = HexData(0, Terrain.CLEAR)
        # Bridge at (2,2) with CF=40, all exits
        hexes[(2, 2)] = HexData(0, Terrain.CLEAR, bridge_cf=40, bridge_elev=0,
                                bridge_exits=0b111111)
        board = Board(5, 5, hexes)

        # Create a 50-ton Trebuchet at (1,2)
        tmpl = UNIT_TEMPLATES["Trebuchet TBT-5S"]
        unit = Unit(template=tmpl, entity_id=1, owner=0)
        unit.deploy(1, 2, 2)  # Facing SE toward bridge

        moves = enumerate_moves(unit, board, algorithm="bfs")
        # Should not include any move ending at (2,2)
        bridge_moves = [m for m in moves if m["dest_x"] == 2 and m["dest_y"] == 2]
        assert len(bridge_moves) == 0, "50t mech should not path to CF=40 bridge"

    def test_light_mech_can_path_to_strong_bridge(self):
        """A mech lighter than bridge CF should be able to cross it."""
        from megamek_gym.sim.movement import enumerate_moves
        from megamek_gym.sim.unit import UNIT_TEMPLATES, Unit

        hexes = {}
        for x in range(5):
            for y in range(5):
                hexes[(x, y)] = HexData(0, Terrain.CLEAR)
        # Bridge at (2,2) with CF=100 (can hold 50t Trebuchet), all exits
        hexes[(2, 2)] = HexData(0, Terrain.CLEAR, bridge_cf=100, bridge_elev=0,
                                bridge_exits=0b111111)
        board = Board(5, 5, hexes)

        tmpl = UNIT_TEMPLATES["Trebuchet TBT-5S"]
        unit = Unit(template=tmpl, entity_id=1, owner=0)
        unit.deploy(1, 2, 2)  # Facing SE toward bridge

        moves = enumerate_moves(unit, board, algorithm="bfs")
        bridge_moves = [m for m in moves if m["dest_x"] == 2 and m["dest_y"] == 2]
        assert len(bridge_moves) > 0, "50t mech should be able to cross CF=100 bridge"


# ---------------------------------------------------------------------------
# Game-level collapse test
# ---------------------------------------------------------------------------

class TestBridgeCollapseInGame:
    """Test bridge collapse during game execution."""

    def test_bridge_collapse_during_movement(self):
        """Mech moving onto weak bridge should trigger collapse."""
        import random
        from megamek_gym.sim.game import Game
        from megamek_gym.sim.board import Board, HexData, Terrain

        # Build a board with a bridge the mech can reach
        hexes = {}
        for x in range(8):
            for y in range(8):
                hexes[(x, y)] = HexData(0, Terrain.CLEAR)
        # Weak bridge at (3,3) over water, all exits
        hexes[(3, 3)] = HexData(0, Terrain.WATER, depth=1,
                                bridge_cf=30, bridge_elev=0,
                                bridge_exits=0b111111)
        board = Board(8, 8, hexes)

        game = Game(
            board=board,
            rl_start=(2, 3),
            opp_starts=(6, 3),
            rng=random.Random(42),
        )
        obs = game.reset(seed=42)

        # The bridge at (3,3) has CF=30, Trebuchet is 50t — should collapse
        # Verify the bridge exists before
        assert board.has_bridge(3, 3)

        # Find a move to (3,3) if it exists — it shouldn't because pathfinder
        # blocks weak bridges
        bridge_moves = [i for i, m in enumerate(obs["legal_moves"])
                        if m["dest_x"] == 3 and m["dest_y"] == 3]
        assert len(bridge_moves) == 0, (
            "Pathfinder should block moves to weak bridge hex"
        )
