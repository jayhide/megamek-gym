"""Woodland board position-probe cross-validation tests.

Validates legal moves at every hex on the Woodland board (embedded).
Key terrain: light/heavy woods (+1/+2 MP), mild elevation (0-3).
No water, buildings, rough, or bridges.

Probes every hex programmatically — no hand-picked positions.

Deselected by default; run with:

    poetry run pytest -m validation --megamek-dir ../megamek -k woodland_probes
"""

from __future__ import annotations

import pytest


@pytest.mark.validation
class TestWoodlandTrebuchetPositions:
    """Legal move validation at all Woodland hexes with Trebuchet (50t).

    Baseline coverage for woods MP cost and mild elevation changes.
    """

    def test_all_positions(self, woodland_trebuchet_probes, megamek_dir):
        from tests.conftest import load_board_for_trace, validate_position_probes

        probes = woodland_trebuchet_probes
        board = load_board_for_trace(probes, megamek_dir)
        validated, failures, diagnostics = validate_position_probes(
            probes, board, "Trebuchet TBT-5S", "Trebuchet TBT-5S",
        )

        print(f"\nWoodland Trebuchet: {validated}/{len(probes.probes)} positions validated")
        assert validated > 0, "No positions validated"
        assert not failures, (
            f"Tier 2 FAIL: {len(failures)}/{validated} positions have missing destinations.\n"
            + "\n".join(failures[:10])
            + ("\n\nDiagnostics:\n" + "\n\n".join(diagnostics) if diagnostics else "")
        )


@pytest.mark.validation
class TestWoodlandJennerPositions:
    """Legal move validation at all Woodland hexes with Jenner (35t, jump 5).

    Jump movement ignores terrain cost through woods, testing a different
    pathfinding code path than ground-only movement.
    """

    def test_all_positions(self, woodland_jenner_probes, megamek_dir):
        from tests.conftest import load_board_for_trace, validate_position_probes

        probes = woodland_jenner_probes
        board = load_board_for_trace(probes, megamek_dir)
        validated, failures, diagnostics = validate_position_probes(
            probes, board, "Jenner JR7-D", "Jenner JR7-D",
        )

        print(f"\nWoodland Jenner: {validated}/{len(probes.probes)} positions validated")
        assert validated > 0, "No positions validated"
        assert not failures, (
            f"Tier 2 FAIL: {len(failures)}/{validated} positions have missing destinations.\n"
            + "\n".join(failures[:10])
            + ("\n\nDiagnostics:\n" + "\n\n".join(diagnostics) if diagnostics else "")
        )
