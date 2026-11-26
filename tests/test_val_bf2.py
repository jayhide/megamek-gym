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


def _min_mp_by_end(moves) -> dict:
    """(x, y, facing, jumping) -> least MP of the legal moves ending there."""
    out: dict = {}
    for m in moves:
        k = (m["dest_x"], m["dest_y"], m["facing"], bool(m.get("is_jump") or m.get("jumping")))
        out[k] = min(out.get(k, 99), m["mp_used"])
    return out


@pytest.mark.validation
class TestUltraRough:
    """BattleForce 2 (10,11) is ``rough:2`` (ultra-rough): 2 MP extra to enter
    (Java ``Terrain.movementCost``, Terrain.java:556-564), not rough's 1. On
    every hex within two of it, facings 0 and 3, three units: the sim's legal
    end states and the least MP to each equal Java's exactly. (The all-hex
    probes above accept sim-only destinations, so 1 MP too little there
    passed; before the fix 4, 1 and 2 of these 38 probes per unit matched.)"""

    def test_exact_end_states_and_mp(self, ultra_rough_probes, megamek_dir):
        from megamek_gym.sim.board import Board
        from megamek_gym.sim.movement import enumerate_moves
        from tests.conftest import load_board_for_trace
        from tests.sim_validation.reconstruct import extract_unit_state, reconstruct_unit

        n = {}
        for unit, probes in ultra_rough_probes.items():
            board = load_board_for_trace(probes, megamek_dir)
            assert isinstance(board, Board) and board._rough_level[10][11] == 2
            owner = probes.rl_owner_id
            bad = []
            for pr in probes.probes:
                obs = pr.raw_obs
                su = reconstruct_unit(extract_unit_state(obs, owner), unit)
                enemies = [reconstruct_unit(u, unit) for u in obs["units"] if u["owner"] != owner]
                sim = enumerate_moves(su, board, enemy=enemies[0] if enemies else None)
                java, mine = _min_mp_by_end(obs["legal_moves"]), _min_mp_by_end(sim)
                if java != mine:
                    diff = sorted((k, java.get(k), mine.get(k))
                                  for k in set(java) | set(mine) if java.get(k) != mine.get(k))
                    bad.append((pr.desc, len(diff), diff[:3]))
            n[unit] = len(probes.probes)
            assert not bad, (unit, bad[:5])
        assert n == {"Trebuchet TBT-5S": 38, "Locust LCT-1V": 38, "Jenner JR7-D": 38}, n
