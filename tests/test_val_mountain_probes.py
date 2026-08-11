"""Desert Mountain 2 board position-probe cross-validation tests.

Validates legal moves at every hex on the Desert Mountain 2 board.
Key terrain: extreme elevation (0-7), 138+ cliff edges (>2 elev diff),
rough terrain at high elevation. No water, woods, or buildings.

Probes every hex programmatically — no hand-picked positions.

Deselected by default; run with:

    poetry run pytest -m validation --megamek-dir ../megamek -k mountain_probes
"""

from __future__ import annotations

import pytest


@pytest.mark.validation
class TestMountainTrebuchetPositions:
    """Legal move validation at all Mountain hexes with Trebuchet (50t).

    Tests cliff blocking (>2 elev diff impassable for walking), rough
    terrain MP cost, and movement from peak hexes (elev 5-7).
    """

    def test_all_positions(self, mountain_trebuchet_probes, megamek_dir):
        from tests.conftest import load_board_for_trace, validate_position_probes

        probes = mountain_trebuchet_probes
        board = load_board_for_trace(probes, megamek_dir)
        validated, failures, diagnostics = validate_position_probes(
            probes, board, "Trebuchet TBT-5S", "Trebuchet TBT-5S",
        )

        print(f"\nMountain Trebuchet: {validated}/{len(probes.probes)} positions validated")
        assert validated > 0, "No positions validated"
        assert not failures, (
            f"Tier 2 FAIL: {len(failures)}/{validated} positions have missing destinations.\n"
            + "\n".join(failures[:10])
            + ("\n\nDiagnostics:\n" + "\n\n".join(diagnostics) if diagnostics else "")
        )


@pytest.mark.validation
class TestMountainJennerPositions:
    """Legal move validation at all Mountain hexes with Jenner (35t, jump 5).

    Jump movement can cross cliff edges that are impassable by walking,
    testing a fundamentally different pathfinding code path.
    """

    def test_all_positions(self, mountain_jenner_probes, megamek_dir):
        from tests.conftest import load_board_for_trace, validate_position_probes

        probes = mountain_jenner_probes
        board = load_board_for_trace(probes, megamek_dir)
        validated, failures, diagnostics = validate_position_probes(
            probes, board, "Jenner JR7-D", "Jenner JR7-D",
        )

        print(f"\nMountain Jenner: {validated}/{len(probes.probes)} positions validated")
        assert validated > 0, "No positions validated"
        assert not failures, (
            f"Tier 2 FAIL: {len(failures)}/{validated} positions have missing destinations.\n"
            + "\n".join(failures[:10])
            + ("\n\nDiagnostics:\n" + "\n\n".join(diagnostics) if diagnostics else "")
        )
