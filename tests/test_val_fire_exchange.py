"""Weapon-fire resolution of whole firing phases against Java, on Java's dice.

Eight pinned dual-bot duels (both units hold their hex and fire with Princess's
fire control). Every firing phase is rebuilt in the sim and
``Game._resolve_firing()`` runs on the dice Java rolled; to-hit numbers, hit
locations, missiles per salvo, armor / structure / ammunition / lost weapons of
both units and which unit is destroyed must then equal Java's, with every
recorded roll used and none invented. See
``tests/sim_validation/fire_exchange.py`` and
``docs/experiments/2026-11-25-simultaneous-fire.md``.

What this pins (all found or fixed 2026-11-25):

* **simultaneous fire**: a unit destroyed, or stripped of weapons, by the volley
  resolved first still lands everything it declared; attacks are resolved in
  the order of the firing turns;
* one AMS engagement per phase;
* through-armor criticals are a roll, made whether or not the armor holds;
* SRMs land missile by missile;
* a limb is blown off on a critical roll of 12;
* leg hits on a unit behind partial cover strike the cover;
* the hit table follows Java's attack-direction arcs, and exactly between two
  tables the defender's side of the line (``TestHitTableBoundary``: seven more
  duels, a Locust firing at a Hunchback that turns through the four boundary
  facings; woods on one side, a hill on one side, the board edge, open ground);
* nothing transfers out of a destroyed head.

Usage:
    poetry run pytest -m validation --megamek-dir ../megamek -n0 tests/test_val_fire_exchange.py -v
"""

import pytest

from tests.sim_validation.fire_exchange import BOUNDARY_FIXTURES, FIRE_EXCHANGE_FIXTURES

pytestmark = pytest.mark.validation


@pytest.fixture(scope="module")
def results(fire_exchange_traces):
    from megamek_gym.sim.board import BOARD
    from tests.sim_validation.fire_exchange import validate_fire_exchange_trace
    out = {}
    for name, trace in fire_exchange_traces.items():
        out[name] = validate_fire_exchange_trace(trace, BOARD)
        print(f"\n{name}: {out[name].summary()}")
    return out


class TestFireExchange:

    @pytest.mark.parametrize("name", list(FIRE_EXCHANGE_FIXTURES))
    def test_phase_resolves_as_in_java(self, results, name):
        """Every replayed firing phase ends in Java's state, roll for roll."""
        res = results[name]
        assert res.phases >= 1, f"no firing phase replayed ({res.skipped})"
        assert not res.errors, f"{len(res.errors)} differences:\n" + "\n".join(res.errors[:12])

    def test_coverage(self, results):
        """The fixtures contain what the rules are about (pinned seeds)."""
        total = lambda attr: sum(getattr(r, attr) for r in results.values())  # noqa: E731
        assert total("phases") >= 25
        assert total("units_compared") >= 35
        # Simultaneity
        assert total("mutual_kills") >= 3
        assert total("dead_unit_hits") >= 8, "no hits landed by a unit destroyed earlier in the phase"
        assert total("lost_weapon_hits") >= 8, "no hits by a weapon destroyed earlier in the phase"
        assert total("order_checked") >= 15
        # Damage resolution
        assert total("tac_rolls") >= 4
        assert total("blown_off") >= 1
        assert total("nested_rolls") >= 2
        assert total("cover_leg_hits") >= 2
        assert total("ams_phases") >= 10 and total("multi_salvo_ams") >= 4
        sides = {}
        for r in results.values():
            for k, v in r.sides.items():
                sides[k] = sides.get(k, 0) + v
        assert sides.get("front", 0) >= 100 and sides.get("left", 0) >= 3, sides


# Java's hit table per fixture at 90 / 150 / 210 / 270 degrees off the target's
# facing (the validator has already compared the table of every hit with the
# sim's; these say which rule each fixture exercised).
_LEFT_BETTER = {90: "right", 150: "rear", 210: "left", 270: "front"}
_RIGHT_BETTER = {90: "front", 150: "right", 210: "rear", 270: "left"}
_NEITHER = {90: "front", 150: "right", 210: "left", 270: "front"}
BOUNDARY_TABLES = {
    "boundary_woods_left": _LEFT_BETTER,
    "boundary_woods_right": _RIGHT_BETTER,
    "boundary_hill_left": _LEFT_BETTER,
    "boundary_hill_right": _RIGHT_BETTER,
    "boundary_edge_right": _RIGHT_BETTER,
    "boundary_edge_left": _LEFT_BETTER,
    "boundary_open": _NEITHER,
}


@pytest.fixture(scope="module")
def boundary_results(boundary_traces):
    from megamek_gym.sim.board import BOARD
    from tests.sim_validation.fire_exchange import validate_fire_exchange_trace
    out = {}
    for name, trace in boundary_traces.items():
        out[name] = validate_fire_exchange_trace(trace, BOARD)
        print(f"\n{name}: {out[name].summary()} boundary {dict(sorted(out[name].boundary.items()))}")
    return out


class TestHitTableBoundary:
    """An attack arriving exactly on the line between two hit tables (90 / 150
    / 210 / 270 degrees off the target's facing, always a line of sight that
    runs between two hexes): Java's ``Entity.sideTable`` lets the defender's
    side of the divided line (``LosEffects.dividedLeftBetter``) pick the table.
    Hit table, to-hit number and partial cover of every hit against Java's, on
    Java's dice; the two ``boundary_edge_*`` lines run along the board edge,
    where one hex of each pair is off the board."""

    @pytest.mark.parametrize("name", list(BOUNDARY_FIXTURES))
    def test_table_of_every_hit_is_javas(self, boundary_results, name):
        res = boundary_results[name]
        assert res.phases >= 12, f"only {res.phases} firing phases replayed ({res.skipped})"
        assert not res.errors, f"{len(res.errors)} differences:\n" + "\n".join(res.errors[:12])

    @pytest.mark.parametrize("name", list(BOUNDARY_FIXTURES))
    def test_every_boundary_is_hit(self, boundary_results, name):
        """Each of the four angles has hits, all on the table Java's rule gives
        for this line (pinned seed)."""
        seen = boundary_results[name].boundary
        for fa, table in BOUNDARY_TABLES[name].items():
            at = {side: n for (a, side), n in seen.items() if a == fa}
            assert at.get(table, 0) >= 5 and set(at) == {table}, (name, fa, at)
