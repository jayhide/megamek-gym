"""Tier 2: Princess AI heat management cross-validation.

Validates that the Python sim's Princess AI handles heat correctly
for jump-capable mechs (Jenner JR7-D), and that ammo explosion
probabilities match BattleTech rules (Total Warfare p.153).
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from megamek_gym.sim.game import Game
from megamek_gym.sim.heat import check_overheat
from megamek_gym.sim.unit import UNIT_TEMPLATES, Unit
from tests.sim_validation.reconstruct import extract_unit_state


# ---------------------------------------------------------------------------
# Ammo explosion TN validation
# ---------------------------------------------------------------------------

def _make_unit_at_heat(heat: int, with_ammo: bool = True) -> Unit:
    """Create a Jenner JR7-D at a specific heat level for testing."""
    template = UNIT_TEMPLATES["Jenner JR7-D"]
    unit = Unit(template, entity_id=1, owner=1)
    unit.heat = heat
    if not with_ammo:
        for i in range(len(unit.ammo_remaining)):
            unit.ammo_remaining[i] = 0
    return unit


def validate_ammo_explosion_tn(heat: int, n_trials: int = 10000,
                               seed: int = 42) -> dict:
    """Run n_trials of check_overheat at a given heat level.

    Returns dict with explosion_count, trial_count, observed_rate,
    and expected_rate (from BattleTech rules).
    """
    # Expected probabilities per Total Warfare p.153:
    # Heat 19-22: avoid on 4+, explode on 3- → P = 3/36 = 8.33%
    # Heat 23-27: avoid on 6+, explode on 5- → P = 10/36 = 27.78%
    # Heat 28+:   avoid on 8+, explode on 7- → P = 21/36 = 58.33%
    if heat >= 28:
        expected = 21 / 36
    elif heat >= 23:
        expected = 10 / 36
    elif heat >= 19:
        expected = 3 / 36
    else:
        expected = 0.0

    rng = random.Random(seed)
    explosions = 0
    for _ in range(n_trials):
        unit = _make_unit_at_heat(heat, with_ammo=True)
        effects = check_overheat(unit, rng=rng)
        if effects.get("ammo_explosion"):
            explosions += 1

    observed = explosions / n_trials
    return {
        "heat": heat,
        "trials": n_trials,
        "explosions": explosions,
        "observed_rate": observed,
        "expected_rate": expected,
        "within_tolerance": abs(observed - expected) < 0.03,  # 3% tolerance
    }


def validate_ammo_explosion_boundary(heat: int, roll: int,
                                     should_explode: bool) -> dict:
    """Test a specific heat + roll combination for deterministic validation.

    Uses a rigged RNG that returns a specific 2d6 result.
    """

    class RiggedRng:
        """RNG that returns a predetermined 2d6 sum."""
        def __init__(self, target_sum: int):
            self._target = target_sum
            self._call_count = 0

        def randint(self, a: int, b: int) -> int:
            self._call_count += 1
            # For 2d6: first die gets (target-1)//6+1 clamped, second gets remainder
            # Simpler: just return values that sum to target
            if self._call_count % 2 == 1:
                return min(self._target - 1, b)  # first die
            else:
                return max(self._target - min(self._target - 1, 6), a)  # second die

    # Actually, check_overheat calls d6(2, r) which calls r.randint(1,6) twice.
    # We need the two calls to sum to `roll`.
    class RiggedRng2:
        def __init__(self, target_sum: int):
            self._target = target_sum

        def randint(self, a: int, b: int) -> int:
            # First call: return as much as possible, second gets the rest
            if not hasattr(self, '_first_done'):
                self._first_done = True
                return min(self._target - 1, 6)
            else:
                del self._first_done
                return self._target - min(self._target - 1, 6)

    rng = RiggedRng2(roll)
    unit = _make_unit_at_heat(heat, with_ammo=True)
    effects = check_overheat(unit, rng=rng)
    exploded = effects.get("ammo_explosion", False)

    return {
        "heat": heat,
        "roll": roll,
        "should_explode": should_explode,
        "did_explode": exploded,
        "passed": exploded == should_explode,
    }


# ---------------------------------------------------------------------------
# Princess heat trajectory comparison
# ---------------------------------------------------------------------------

@dataclass
class HeatTrajectoryResult:
    """Results of comparing Princess heat trajectories between Java and sim."""
    java_max_heat: int = 0
    java_rounds_over_19: int = 0
    java_ammo_explosions: int = 0
    java_rounds_observed: int = 0
    sim_max_heat: float = 0.0
    sim_rounds_over_19: float = 0.0
    sim_ammo_explosions: float = 0.0
    sim_games_run: int = 0
    notes: list[str] = field(default_factory=list)
    mismatches: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.mismatches


def _extract_opponent_heat_trajectory(trace_steps: list,
                                      rl_owner_id: int) -> list[int]:
    """Extract per-round heat values for the opponent from a Java trace."""
    opp_owner = 1 - rl_owner_id
    heats = []
    prev_round = -1
    for step in trace_steps:
        obs = step.raw_obs
        curr_round = obs.get("round", -1)
        if curr_round <= prev_round:
            continue
        prev_round = curr_round

        unit = extract_unit_state(obs, opp_owner)
        if unit is None:
            continue
        heats.append(unit.get("heat", 0))
    return heats


def validate_princess_heat_trajectory(
    trace_steps: list,
    rl_owner_id: int,
    n_sim_games: int = 20,
    seed: int = 42,
) -> HeatTrajectoryResult:
    """Compare Princess-controlled Jenner heat in Java trace vs sim games.

    Runs n_sim_games in the Python sim with the same unit matchup
    (TBT-5S vs Jenner Princess) and compares heat statistics.
    """
    result = HeatTrajectoryResult()

    # --- Java trace analysis ---
    java_heats = _extract_opponent_heat_trajectory(trace_steps, rl_owner_id)
    result.java_rounds_observed = len(java_heats)
    if java_heats:
        result.java_max_heat = max(java_heats)
        result.java_rounds_over_19 = sum(1 for h in java_heats if h >= 19)

    # Check if Java opponent was destroyed by ammo explosion
    for step in trace_steps:
        obs = step.raw_obs
        opp = extract_unit_state(obs, 1 - rl_owner_id)
        if opp and opp.get("destroyed"):
            # Check if heat was high (proxy for ammo explosion)
            heat = opp.get("heat", 0)
            if heat >= 19:
                result.java_ammo_explosions += 1
            break

    # --- Sim game analysis ---
    rng = random.Random(seed)
    sim_max_heats = []
    sim_rounds_over_19 = []
    sim_explosions = 0

    for _ in range(n_sim_games):
        game_seed = rng.randint(0, 2**31)
        game = Game(
            rl_unit_name="Trebuchet TBT-5S",
            opponent_unit_names="Jenner JR7-D",
            rl_start=(14, 1),
            opp_starts=(1, 15),
            max_rounds=15,
        )
        obs = game.reset(seed=game_seed)

        opp_heats = []
        while not obs.get("terminated") and not obs.get("truncated"):
            legal_moves = obs.get("legal_moves", [])
            if legal_moves:
                action = game.rng.randint(0, len(legal_moves) - 1)
            else:
                action = 0
            obs = game.step(action)

            # Track opponent heat
            for opp in game.opp_units:
                if not opp.destroyed:
                    opp_heats.append(opp.heat)

        if opp_heats:
            sim_max_heats.append(max(opp_heats))
            sim_rounds_over_19.append(sum(1 for h in opp_heats if h >= 19))

        # Check for ammo explosion
        for opp in game.opp_units:
            if opp.destroyed and any(a == 0 for a in opp.ammo_remaining):
                sim_explosions += 1

    result.sim_games_run = n_sim_games
    if sim_max_heats:
        result.sim_max_heat = sum(sim_max_heats) / len(sim_max_heats)
        result.sim_rounds_over_19 = sum(sim_rounds_over_19) / len(sim_rounds_over_19)
    result.sim_ammo_explosions = sim_explosions

    # --- Comparison ---
    # If Java Princess rarely overheats but sim Princess routinely does,
    # that's the weapon selection bug
    if result.sim_rounds_over_19 > 2.0 and result.java_rounds_over_19 <= 1:
        result.mismatches.append(
            f"Sim Princess avg {result.sim_rounds_over_19:.1f} rounds at heat>=19, "
            f"Java had {result.java_rounds_over_19} — sim lacks heat-constrained weapon selection"
        )

    # If sim has way more explosions than Java, flag it
    sim_explosion_rate = sim_explosions / n_sim_games if n_sim_games > 0 else 0
    if sim_explosion_rate > 0.5 and result.java_ammo_explosions == 0:
        result.mismatches.append(
            f"Sim explosion rate {sim_explosion_rate:.0%} vs Java 0 — "
            f"sim Princess overheats due to no weapon selection + wrong ammo TNs"
        )

    result.notes.append(
        f"Java: max_heat={result.java_max_heat}, rounds>=19={result.java_rounds_over_19}, "
        f"explosions={result.java_ammo_explosions}"
    )
    result.notes.append(
        f"Sim ({n_sim_games} games): avg_max_heat={result.sim_max_heat:.1f}, "
        f"avg_rounds>=19={result.sim_rounds_over_19:.1f}, "
        f"explosions={sim_explosions}/{n_sim_games}"
    )

    return result
