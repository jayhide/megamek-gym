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
* the hit table follows Java's attack-direction arcs;
* nothing transfers out of a destroyed head.

Usage:
    poetry run pytest -m validation --megamek-dir ../megamek -n0 tests/test_val_fire_exchange.py -v
"""

import pytest

from tests.sim_validation.fire_exchange import FIRE_EXCHANGE_FIXTURES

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
