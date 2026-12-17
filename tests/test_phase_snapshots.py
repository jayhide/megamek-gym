"""Tests for per-phase unit state snapshots in Game.round_log.

Validates that phase_snapshots are captured at each phase boundary and
that state changes (damage, heat, prone) appear in the correct phase.
"""

import random

import pytest

from megamek_gym.sim.game import Game
from tests.sim_validation.reconstruct import (
    compute_phase_deltas,
    extract_sim_phase_snapshot,
)


@pytest.fixture
def game():
    """Game with fixed positions, deterministic seed."""
    g = Game(
        rl_start=(8, 1),
        opp_starts=(8, 15),
        max_rounds=10,
        rng=random.Random(42),
    )
    return g


def _run_game(game: Game, n_rounds: int = 3, seed: int = 42) -> list[dict]:
    """Run a game for n_rounds and return the round_log."""
    game.reset(seed=seed)
    for _ in range(n_rounds * 5):  # generous iteration limit
        if game.terminated or game.truncated:
            break
        moves = game._cached_rl_moves
        action = 0 if moves else -1
        game.step(action)
    return game.round_log


class TestPhaseSnapshotsExist:
    """Verify that round_log entries contain phase_snapshots."""

    def test_round_log_has_phase_snapshots_key(self, game):
        log = _run_game(game, n_rounds=2)
        assert len(log) >= 1
        for entry in log:
            assert "phase_snapshots" in entry

    def test_complete_round_has_all_four_phases(self, game):
        log = _run_game(game, n_rounds=3)
        # At least one non-terminal round should have all 4 phases
        complete = [e for e in log if len(e["phase_snapshots"]) == 4]
        assert len(complete) >= 1, (
            f"No complete round found. Phase counts: "
            f"{[len(e['phase_snapshots']) for e in log]}"
        )
        for entry in complete:
            assert set(entry["phase_snapshots"].keys()) == {
                "post_movement", "post_firing", "post_physical", "post_heat",
            }

    def test_each_snapshot_has_all_units(self, game):
        log = _run_game(game, n_rounds=2)
        for entry in log:
            for phase, units in entry["phase_snapshots"].items():
                assert len(units) == 2, (
                    f"Round {entry['round']} {phase}: expected 2 units, got {len(units)}"
                )
                # RL unit first, opponent second
                assert units[0]["owner"] == 0
                assert units[1]["owner"] == 1

    def test_unit_states_matches_post_heat(self, game):
        """unit_states should be an alias for post_heat snapshot."""
        log = _run_game(game, n_rounds=2)
        for entry in log:
            if "post_heat" in entry["phase_snapshots"]:
                assert entry["unit_states"] == entry["phase_snapshots"]["post_heat"]


class TestPhaseSnapshotHelpers:
    """Test the reconstruct.py helper functions."""

    def test_extract_sim_phase_snapshot(self, game):
        log = _run_game(game, n_rounds=2)
        entry = log[0]
        snap = extract_sim_phase_snapshot(entry, "post_movement", 0)
        assert snap is not None
        assert snap["owner"] == 0
        assert "x" in snap and "y" in snap

    def test_extract_missing_phase_returns_none(self, game):
        # Fabricate an entry with only post_movement
        entry = {"phase_snapshots": {"post_movement": [{"owner": 0}]}}
        assert extract_sim_phase_snapshot(entry, "post_firing", 0) is None

    def test_extract_out_of_range_index_returns_none(self, game):
        entry = {"phase_snapshots": {"post_movement": [{"owner": 0}]}}
        assert extract_sim_phase_snapshot(entry, "post_movement", 5) is None


class TestPhaseIsolation:
    """Verify that state changes are attributed to the correct phase."""

    def test_positions_unchanged_after_movement(self, game):
        """Post-movement positions should stay constant through later phases."""
        log = _run_game(game, n_rounds=3)
        for entry in log:
            snaps = entry["phase_snapshots"]
            if "post_movement" not in snaps:
                continue
            pm = snaps["post_movement"]
            for phase in ("post_firing", "post_physical", "post_heat"):
                if phase not in snaps:
                    continue
                later = snaps[phase]
                for i in range(len(pm)):
                    assert pm[i]["x"] == later[i]["x"], (
                        f"Round {entry['round']}: unit {i} x changed in {phase}"
                    )
                    assert pm[i]["y"] == later[i]["y"], (
                        f"Round {entry['round']}: unit {i} y changed in {phase}"
                    )

    def test_heat_only_changes_in_heat_phase(self, game):
        """Heat dissipation/shutdown should only appear in post_physical -> post_heat."""
        log = _run_game(game, n_rounds=5, seed=100)
        for entry in log:
            snaps = entry["phase_snapshots"]
            # Firing can add weapon heat, so skip that transition.
            # Physical should not change heat.
            if "post_firing" in snaps and "post_physical" in snaps:
                for i in range(2):
                    pf_heat = snaps["post_firing"][i]["heat"]
                    pp_heat = snaps["post_physical"][i]["heat"]
                    assert pf_heat == pp_heat, (
                        f"Round {entry['round']}: unit {i} heat changed "
                        f"during physical phase ({pf_heat} -> {pp_heat})"
                    )

    def test_no_armor_damage_in_heat_phase(self, game):
        """Heat phase changes heat/shutdown but not armor (absent ammo explosion)."""
        log = _run_game(game, n_rounds=5, seed=200)
        for entry in log:
            snaps = entry["phase_snapshots"]
            if "post_physical" not in snaps or "post_heat" not in snaps:
                continue
            # Skip rounds with ammo explosions (rare, changes armor)
            heat_events = entry.get("heat_events", [])
            has_ammo_explosion = any(
                e.get("event") == "ammo_explosion" for e in heat_events
            )
            if has_ammo_explosion:
                continue
            for i in range(2):
                deltas = compute_phase_deltas(entry, "post_physical", "post_heat", i)
                assert len(deltas) == 0, (
                    f"Round {entry['round']}: unit {i} took armor damage in heat "
                    f"phase without ammo explosion: {deltas}"
                )

    def test_compute_phase_deltas_returns_empty_for_missing_phase(self):
        entry = {"phase_snapshots": {"post_movement": [{"armor": [], "owner": 0}]}}
        assert compute_phase_deltas(entry, "post_movement", "post_firing", 0) == []


class TestEarlyTermination:
    """The terminal round's phase snapshots (T-012)."""

    def test_terminal_round_has_all_four_snapshots(self):
        """A game that ends before the round limit ends at its round's END
        check: every phase of the terminal round was played and snapshotted,
        whichever phase the kill came in (Java checks victory only in the END
        phase, TWPhaseEndManager.java:341-367; before T-012 a kill in the
        movement phase ended the sim's game there, with fewer snapshots)."""
        for seed in range(50):
            g = Game(
                rl_start=(8, 5),
                opp_starts=(8, 10),
                max_rounds=30,
                rng=random.Random(seed),
            )
            g.reset(seed=seed)
            for _ in range(200):
                if g.terminated or g.truncated:
                    break
                moves = g._cached_rl_moves
                g.step(0 if moves else -1)

            if g.terminated and g.round_log:
                last = g.round_log[-1]
                assert last["round"] == g.round
                snaps = last["phase_snapshots"]
                assert list(snaps) == ["post_movement", "post_firing", "post_physical",
                                       "post_heat"]
                for phase, units in snaps.items():
                    assert len(units) == 1 + len(g.opp_units)
                return  # Found and validated a terminal game

        raise AssertionError("no game ended before the round limit in 50 seeds")
