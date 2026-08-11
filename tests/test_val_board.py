"""Board and terrain cross-validation tests.

Validates all supported boards automatically. Deselected by default; run with:

    poetry run pytest -m validation --megamek-dir ../megamek

The terrain-type test runs as a unit test (no JVM needed).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from megamek_gym.sim.board import SUPPORTED_BOARDS, SUPPORTED_TERRAINS, Board, Terrain

# Map supported boards to the trace fixture that provides a Java observation.
# Boards without a trace are skipped for Java cross-validation but still
# checked by the terrain-type test.
BOARD_TRACES = {
    "Map Set 6/16x17 Woodland": "java_trace",
    "Map Set 3/16x17 Desert Mountain 2": "mountain_walk_patrol_trace",
    "Map Set 6/16x17 BattleForce 2": "bf2_walk_trace",
    "Map Set 6/16x17 City (Downtown)": "downtown_trebuchet_probes",
}

# Every trace must reference a supported board.
assert set(BOARD_TRACES) <= set(SUPPORTED_BOARDS), (
    f"BOARD_TRACES references unsupported boards: "
    f"{set(BOARD_TRACES) - set(SUPPORTED_BOARDS)}"
)


@pytest.mark.validation
class TestBoard:
    """Validate board terrain/elevation against Java for boards with traces."""

    @pytest.mark.parametrize("board_name", sorted(BOARD_TRACES.keys()))
    def test_board(
        self,
        board_name,
        megamek_dir,
        # All trace fixtures listed explicitly so _all_traces collects them.
        java_trace,
        mountain_walk_patrol_trace,
        bf2_walk_trace,
        downtown_trebuchet_probes,
    ):
        from tests.conftest import load_board_for_trace
        from tests.sim_validation.test_board import validate_board

        traces = {
            "java_trace": java_trace,
            "mountain_walk_patrol_trace": mountain_walk_patrol_trace,
            "bf2_walk_trace": bf2_walk_trace,
            "downtown_trebuchet_probes": downtown_trebuchet_probes,
        }
        trace_or_probes = traces[BOARD_TRACES[board_name]]
        board = load_board_for_trace(trace_or_probes, megamek_dir)
        # Support both DualGameTrace (has .steps) and PositionProbeResult (has .probes)
        if hasattr(trace_or_probes, "steps"):
            first_obs = trace_or_probes.steps[0].raw_obs
        else:
            first_obs = trace_or_probes.probes[0].raw_obs

        result = validate_board(first_obs, board=board)

        assert result.dimension_mismatch is None, (
            f"Board dimension mismatch: {result.dimension_mismatch}"
        )
        assert not result.elevation_mismatches, (
            f"{len(result.elevation_mismatches)} elevation mismatches. "
            f"First: {result.elevation_mismatches[0]}"
        )
        assert not result.terrain_mismatches, (
            f"{len(result.terrain_mismatches)} terrain mismatches. "
            f"First: {result.terrain_mismatches[0]}"
        )


class TestSupportedTerrainTypes:
    """Verify every supported board contains only supported terrain types."""

    @pytest.mark.parametrize("board_name", sorted(SUPPORTED_BOARDS.keys()))
    def test_no_unsupported_terrain(self, board_name, request):
        megamek_dir = request.config.getoption("--megamek-dir")
        info = SUPPORTED_BOARDS[board_name]

        if info.embedded:
            board = Board.from_embedded(
                board_name.rsplit("/", 1)[-1].split(None, 1)[-1]
            )
        else:
            if not megamek_dir:
                pytest.skip("--megamek-dir not provided")
            board_path = (
                Path(megamek_dir) / "megamek" / "data" / "boards"
                / (board_name + ".board")
            )
            if not board_path.exists():
                pytest.skip(f"Board file not found: {board_path}")
            board = Board.from_file(board_path)

        unsupported = []
        for x in range(board.width):
            for y in range(board.height):
                t = board.terrain(x, y)
                if t not in SUPPORTED_TERRAINS:
                    unsupported.append(f"({x},{y}): terrain={t}")

        assert not unsupported, (
            f"{len(unsupported)} hexes with unsupported terrain types. "
            f"First: {unsupported[0]}. "
            f"Supported: {sorted(Terrain(t).name for t in SUPPORTED_TERRAINS)}"
        )
