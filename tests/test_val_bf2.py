"""BattleForce 2 board position-probe cross-validation tests.

Validates legal moves at every hex on the BattleForce 2 board for
multiple mech types. Key terrain: water (depth 1), bridge (CF=40),
elevation ridge (0-3), rough, light/heavy woods.

Probes every hex programmatically — no hand-picked positions.

Deselected by default; run with:

    poetry run pytest -m validation --megamek-dir ../megamek -k bf2
"""

from __future__ import annotations

import pytest


@pytest.mark.validation
class TestBF2TrebuchetPositions:
    """Legal move validation at all BF2 hexes with Trebuchet (50t).

    The Trebuchet cannot cross the bridge (50t > CF=40). Tests water
    entry costs, elevation transitions, and bridge blocking.
    """

    def test_all_positions(self, bf2_trebuchet_probes, megamek_dir):
        from tests.conftest import load_board_for_trace, validate_position_probes

        probes = bf2_trebuchet_probes
        board = load_board_for_trace(probes, megamek_dir)
        validated, failures, diagnostics = validate_position_probes(
            probes, board, "Trebuchet TBT-5S", "Trebuchet TBT-5S",
        )

        print(f"\nBF2 Trebuchet: {validated}/{len(probes.probes)} positions validated")
        assert validated > 0, "No positions validated"
        assert not failures, (
            f"Tier 2 FAIL: {len(failures)}/{validated} positions have missing destinations.\n"
            + "\n".join(failures[:10])
            + ("\n\nDiagnostics:\n" + "\n\n".join(diagnostics) if diagnostics else "")
        )


@pytest.mark.validation
class TestBF2JennerPositions:
    """Legal move validation at all BF2 hexes with Jenner (35t, jump 5).

    The Jenner can cross the bridge (35t <= CF=40) and jump over water
    and elevation barriers.
    """

    def test_all_positions(self, bf2_jenner_probes, megamek_dir):
        from tests.conftest import load_board_for_trace, validate_position_probes

        probes = bf2_jenner_probes
        board = load_board_for_trace(probes, megamek_dir)
        validated, failures, diagnostics = validate_position_probes(
            probes, board, "Jenner JR7-D", "Jenner JR7-D",
        )

        print(f"\nBF2 Jenner: {validated}/{len(probes.probes)} positions validated")
        assert validated > 0, "No positions validated"
        assert not failures, (
            f"Tier 2 FAIL: {len(failures)}/{validated} positions have missing destinations.\n"
            + "\n".join(failures[:10])
            + ("\n\nDiagnostics:\n" + "\n\n".join(diagnostics) if diagnostics else "")
        )


@pytest.mark.validation
class TestBF2LocustPositions:
    """Legal move validation at all BF2 hexes with Locust (20t, walk 8/run 12).

    The Locust can cross the bridge (20t <= CF=40) and has the highest
    MP of any supported mech, testing maximum move radius through water.
    """

    def test_all_positions(self, bf2_locust_probes, megamek_dir):
        from tests.conftest import load_board_for_trace, validate_position_probes

        probes = bf2_locust_probes
        board = load_board_for_trace(probes, megamek_dir)
        validated, failures, diagnostics = validate_position_probes(
            probes, board, "Locust LCT-1V", "Locust LCT-1V",
        )

        print(f"\nBF2 Locust: {validated}/{len(probes.probes)} positions validated")
        assert validated > 0, "No positions validated"
        assert not failures, (
            f"Tier 2 FAIL: {len(failures)}/{validated} positions have missing destinations.\n"
            + "\n".join(failures[:10])
            + ("\n\nDiagnostics:\n" + "\n\n".join(diagnostics) if diagnostics else "")
        )
