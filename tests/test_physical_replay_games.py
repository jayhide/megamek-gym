"""Stored ``physical_trebuchet_jenner`` games replayed on Java's dice (no JVM).

61 real-Princess games of the physical fixture ``physical_trebuchet_jenner``
(``tests/sim_validation/physical_exchange.py``: a weaponless Trebuchet kicks
and punches a thin-armored Jenner on the Woodland hilltop), collected
2026-12-09 on megamek ``9d1d9e9efe`` by looping
``collect_physical_trace`` (seed 1 on every other game, the rest
``100 + 10 * worker + game``; Princess's games are not reproducible from a
seed) and stored with ``physical_exchange.game_record``
(``tests/data/physical_trebuchet_jenner_games.json.gz``). Every game is
replayed through the JVM test's own validator (``validate_physical_trace``)
in both role directions, and must be exact.

Four of them failed the replay before 2026-12-09, each for one cause:

* ``w2_g13_s133``, ``w3_g09_s139``: a kick / punch takes a leg's last
  structure and its critical roll is a 12. Java blows a leg off only while it
  has structure (``TWGameManager.criticalEntity``, TWGameManager.java:23059-23066;
  the structure is set to 0 before the critical rolls and the location
  destroyed after them, TWDamageManager.java:1007, 1032-1043, 1168-1171): the
  leg is destroyed, its slots hit rather than missing, so the end-of-phase
  piloting roll has no +2 for its hip (BipedMek.java:315-330). The sim blew it
  off (base roll 7 instead of 5).
* ``w2_g06_s1``: a 12 on the center torso of a Jenner with two engine hits
  hits the gyro and the engine twice. Java keeps an engine slot hittable until
  it is hit (``CriticalSlot.isHittable``, CriticalSlot.java:161-163), a third
  engine hit or not; the sim's pool dropped the engine slots at three hits.
* ``w4_g10_s1``: a punch's transferred critical roll on the right torso was
  matched by the replay to a later fall's ammunition roll on the same torso
  (``fire_exchange._next_crit_record`` looked past the fall's piloting and
  hit-location records for an explosion's outer record).
"""

from __future__ import annotations

import gzip
import json
from contextlib import contextmanager
from pathlib import Path

import pytest

from megamek_gym.sim import firing
from megamek_gym.sim.board import BOARD
from tests.sim_validation.physical_exchange import trace_from_record, validate_physical_trace

FIXTURE = Path(__file__).parent / "data" / "physical_trebuchet_jenner_games.json.gz"

# the games that failed before 2026-12-09, by cause (module docstring)
LEG_AT_ZERO = ("w2_g13_s133", "w3_g09_s139")
ENGINE_SLOTS = ("w2_g06_s1",)
NESTED_SEARCH = ("w4_g10_s1",)


@pytest.fixture(scope="module")
def games():
    with gzip.open(FIXTURE, "rt") as f:
        data = json.load(f)
    assert data["fixture"] == "physical_trebuchet_jenner"
    assert data["board"] == "Map Set 6/16x17 Woodland"
    return data["games"]


def _replay(record, swap):
    return validate_physical_trace(trace_from_record(record), BOARD, swap=swap)


def test_fixture_shape(games):
    assert len(games) == 61
    for tag in LEG_AT_ZERO + ENGINE_SLOTS + NESTED_SEARCH:
        assert tag in games


@pytest.mark.parametrize("swap", [False, True], ids=["princess", "swapped"])
def test_every_game_exact(games, swap):
    """Every stored game, both role directions: no error, and the replay
    covers what it covered when the fixture was stored (a validator that
    silently skips more would otherwise pass)."""
    failed = {}
    totals = dict(rounds=0, physical=0, physical_hits=0, crit_rolls=0, blown_off=0, falls=0,
                  states_compared=0, heat_compared=0)
    for tag, rec in games.items():
        res = _replay(rec, swap)
        if res.errors:
            failed[tag] = res.errors[:4]
        for k in totals:
            totals[k] += getattr(res, k)
    assert failed == {}
    assert totals == EXPECTED_TOTALS


# summed over the 61 games, either direction (the same phases are replayed)
EXPECTED_TOTALS = dict(rounds=436, physical=630, physical_hits=275, crit_rolls=336, blown_off=9,
                       falls=72, states_compared=864, heat_compared=822)
