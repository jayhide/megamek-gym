"""Partial cover and line of sight in water and on a bridge deck, against Java.

Eight dual-bot hold duels on BattleForce 2 and City (Downtown)
(``WATER_FIXTURES`` in ``tests/sim_validation/fire_exchange.py``, seed 1, both
units fire with Princess's fire control). What Java does, and the sim must:

* a mek standing in depth-1 water shot from the bank: no +1 to hit, but leg
  hits strike the water (``HIT_PARTIAL_COVER``; ``ComputeTerrainMods.java:167-205``);
* both in the same water: the water hex next to the target is as high as its
  top, so the line gives cover: +1 and the partial-cover table
  (``LosEffects.java:1486-1497``);
* a mek on the bridge deck above the water: no cover of either kind;
* a mek prone in depth-1 water, or standing in depth-2 water, and one on land:
  no line either way (``LosEffects.java:787-793``).

``test_exchange_replays`` runs the six duels without underwater combat through
the exchange replay (every to-hit number, the hit table of every hit, final
unit states, on Java's dice). ``test_reports`` compares every weapon of every
firing report of all eight (to-hit number, cover, line of sight); the two
underwater-combat duels have weapons Java rules out for being underwater
(not in the sim), which are skipped and counted.

Usage:
    poetry run pytest -m validation --megamek-dir ../megamek -n0 tests/test_val_water_cover.py -v
"""
from functools import lru_cache

import pytest

from tests.sim_validation.fire_exchange import WATER_FIXTURES, WATER_REPLAYED

pytestmark = pytest.mark.validation


@lru_cache(maxsize=None)
def _board(name: str):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "validation"))
    import outcome_parity as op
    from megamek_gym.sim.los import LosTable
    board = op._sim_board(name)
    return board, LosTable(board)


@pytest.fixture(scope="module")
def exchanges(water_traces):
    from tests.sim_validation.fire_exchange import validate_fire_exchange_trace
    out = {}
    for name in WATER_REPLAYED:
        out[name] = validate_fire_exchange_trace(water_traces[name], _board(WATER_FIXTURES[name][0])[0])
        print(f"\n{name}: {out[name].summary()}")
    return out


@pytest.fixture(scope="module")
def reports(water_traces):
    from tests.sim_validation.water_cover import compare_reports
    out = {}
    for name, trace in water_traces.items():
        board, los = _board(WATER_FIXTURES[name][0])
        out[name] = compare_reports(trace.steps, board, los)
        print(f"\n{name}: {dict(out[name].counts)}")
    return out


def _tables(trace) -> dict[tuple[int, str], int]:
    """(target entity id, Java hit table) -> hits."""
    out: dict[tuple[int, str], int] = {}
    for s in trace.steps:
        for h in (s.raw_obs.get("roll_log") or {}).get("hit_locations", []):
            k = (h.get("entity_id"), h.get("table"))
            out[k] = out.get(k, 0) + 1
    return out


class TestWaterCover:

    @pytest.mark.parametrize("name", WATER_REPLAYED)
    def test_exchange_replays(self, exchanges, name):
        res = exchanges[name]
        assert not res.errors, f"{len(res.errors)} differences:\n" + "\n".join(res.errors[:12])

    @pytest.mark.parametrize("name", list(WATER_FIXTURES))
    def test_reports(self, reports, name):
        res = reports[name]
        assert not res.errors, f"{len(res.errors)} differences:\n" + "\n".join(res.errors[:12])

    def test_coverage(self, exchanges, reports, water_traces):
        """The duels contain what the rules are about (pinned seed)."""
        # Water from the bank: hits on the mek in the water (entity 1) on the
        # partial-cover table, Java never adds the +1 against it
        t = _tables(water_traces["water_from_bank"])
        assert t.get((1, "partial_cover"), 0) >= 3 and t.get((2, "normal"), 0) >= 3, t
        assert exchanges["water_from_bank"].phases >= 3
        assert exchanges["water_from_bank"].cover_leg_hits >= 2
        assert reports["water_from_bank"].counts["java_cover"] == 0
        # Same pond: +1 and the partial-cover table both ways
        t = _tables(water_traces["water_same_pond"])
        assert t.get((1, "partial_cover"), 0) >= 3 and t.get((2, "partial_cover"), 0) >= 3, t
        assert reports["water_same_pond"].counts["java_cover"] >= 10
        # Bridge deck: every hit on the deck unit (entity 1) on the normal table
        for name in ("deck_from_bank", "deck_from_pond"):
            t = _tables(water_traces[name])
            assert t.get((1, "normal"), 0) >= 5 and (1, "partial_cover") not in t, (name, t)
        assert _tables(water_traces["deck_from_pond"]).get((2, "partial_cover"), 0) >= 1
        # No line to or from a submerged unit from land
        for name in ("water_prone_bank", "water_depth2_street"):
            r = reports[name]
            assert r.counts["no_los"] >= 10 and r.counts["to_hit"] == 0, (name, r.counts)
        # Underwater combat: weapons compared, the underwater-only ones skipped
        for name in ("water_prone_pond", "water_depth2_depth1"):
            r = reports[name]
            assert r.counts["to_hit"] >= 4 and r.counts["underwater_skipped"] >= 8, (name, r.counts)
