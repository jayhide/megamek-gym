"""The sim's initiative on Java's dice, over the stored Java records (no JVM).

Every initiative record of the stored real-Java game sets that keep a roll log
(``sprint_states``, ``building_fire_states``, ``building_same_attack_states``,
``round_end_games``) is replayed through the sim's ``Game._roll_initiative``
(``tests/sim_validation/test_roll_log.compare_initiative``): it must draw every
die Java rolled (ties rerolled), end on Java's last pair and let Java's first
mover move first, read from the round's movement decision
(``java_first_mover``). The live counterpart over the session's traces is
``test_val_combat.TestRollLog.test_roll_log_initiative``.

Seeded errors (validator audit, docs/experiments/2026-12-17-validator-audit.md):
ties not rerolled (``init_tie``) and the opponent's roll drawn first
(``init_order``) each fail this file.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest

from tests.sim_validation.test_roll_log import (
    Phase2ValidationResult,
    compare_initiative,
    java_first_mover,
)

DATA = Path(__file__).parent / "data"
SETS = ("sprint_states", "building_fire_states", "building_same_attack_states", "round_end_games")

#: Records per set (replayed, first movers compared): pinned so a re-collection
#: or a reader change that drops records fails here.
EXPECTED = {
    "sprint_states": (358, 330),
    "building_fire_states": (79, 70),
    "building_same_attack_states": (50, 40),
    "round_end_games": (1, 1),
}


def _obs_lists(x):
    """Every list of observations (dicts with a ``round``) in a stored set."""
    if isinstance(x, list):
        if x and all(isinstance(o, dict) for o in x) and any(
                "roll_log" in _observations(o) for o in x):
            yield x
            return
        for v in x:
            yield from _obs_lists(v)
    elif isinstance(x, dict):
        for v in x.values():
            yield from _obs_lists(v)


def _observations(o):
    """A stored step is the observation itself or carries it under ``obs``."""
    return o.get("obs") if isinstance(o.get("obs"), dict) else o


def replay_set(name: str) -> Phase2ValidationResult:
    with gzip.open(DATA / f"{name}.json.gz", "rt") as f:
        data = json.load(f)
    result = Phase2ValidationResult()
    for steps in _obs_lists(data):
        obs = [_observations(o) for o in steps]
        for k, o in enumerate(obs):
            ini = (o.get("roll_log") or {}).get("initiative")
            if not ini:
                continue
            result.total += 1
            rolls = ini["rolls"]
            first = None
            for later in obs[k:]:
                if later.get("round") != o.get("round"):
                    break
                first = java_first_mover(later, rolls)
                if first is not None:
                    break
            if first is None:
                result.no_order += 1
            compare_initiative(rolls, first, f"{name} round {o.get('round')}", result)
    return result


@pytest.mark.parametrize("name", SETS)
def test_initiative_replayed_on_java_dice(name):
    result = replay_set(name)
    assert not result.errors, f"{len(result.errors)} errors:\n" + "\n".join(result.errors[:10])
    assert result.sim_dice == result.total
    assert (result.total, result.sim_order) == EXPECTED[name], (result.total, result.sim_order)
