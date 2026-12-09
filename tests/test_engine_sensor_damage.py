"""Tests for engine and sensor damage rules in the Python sim."""

import random

import pytest

from megamek_gym.sim.board import BOARD
from megamek_gym.sim.firing import compute_to_hit, resolve_firing
from megamek_gym.sim.game import Game
from megamek_gym.sim.heat import apply_heat, engine_crit_heat
from megamek_gym.sim.los import LosTable
from megamek_gym.sim.unit import UNIT_TEMPLATES, Unit


@pytest.fixture
def los_table():
    return LosTable(BOARD)


def _make_unit(entity_id=1, owner=0, x=8, y=8, facing=0):
    tmpl = UNIT_TEMPLATES["Trebuchet TBT-5S"]
    u = Unit(template=tmpl, entity_id=entity_id, owner=owner)
    u.x, u.y = x, y
    u.facing = facing
    return u


class TestEngineHeat:
    """Engine crits add +5 heat per damaged slot per turn (Java
    ``Mek.getEngineCritHeat``, Mek.java:1453-1465), in the heat phase
    (``HeatResolver.resolveHeat``, HeatResolver.java:338) -- after the
    physical attacks, so an engine hit by a kick heats the unit that round
    (pinned on Java's games: test_val_physical_exchange.py,
    ``physical_engine_heat``). ``apply_heat`` (the firing phase's heat) adds
    none of it since 2026-12-08."""

    @pytest.mark.parametrize("hits, heat", [(0, 0), (1, 5), (2, 10), (3, 15)])
    def test_engine_crit_heat(self, hits, heat):
        u = _make_unit()
        u.engine_hits = hits
        assert engine_crit_heat(u) == heat

    def test_no_engine_heat_while_shut_down(self):
        """Java Mek.getEngineCritHeat(): 0 for a shut-down mek (engine off)."""
        u = _make_unit()
        u.engine_hits = 2
        u.shutdown = True
        assert engine_crit_heat(u) == 0

    def test_firing_phase_heat_has_no_engine_term(self):
        u = _make_unit()
        u.engine_hits = 2
        u.movement_type = "run"
        u.heat = 0
        apply_heat(u, 3)  # 3 weapon heat + 2 run; the engine's comes in the heat phase
        assert u.heat == 5

    @pytest.mark.parametrize("hits, after", [(0, 0), (1, 2), (2, 7)])
    def test_heat_phase_adds_it_before_dissipation(self, hits, after):
        """``Game._resolve_heat`` adds the engine's heat before dissipating
        (HeatResolver.java:338 adds it to ``heatBuildup``, :477 adds the buildup
        to the heat, the dissipation follows). The unit starts 3 under its
        capacity, so the two orders part: added first, max(0, cap - 3 + 5 * hits
        - cap) = 0 / 2 / 7; dissipated first, max(0, -3) + 5 * hits = 0 / 5 / 10
        (and no engine heat at all: 0 / 0 / 0). Under 14 after it either way,
        so no shutdown roll."""
        game = Game(rl_unit_name="Trebuchet TBT-5S", opponent_unit_names=["Trebuchet TBT-5S"],
                    rl_start=(5, 5), opp_starts=[(10, 10)], board=BOARD, rng=random.Random(1))
        u = game.rl_unit
        u.engine_hits, u.shutdown = hits, False
        u.heat = u.heat_capacity - 3
        game._resolve_heat()
        assert u.heat == after


class TestSensorToHit:
    """Sensor damage adds +2 per hit to to-hit rolls."""

    def test_one_sensor_hit_plus_2(self, los_table):
        attacker = _make_unit(entity_id=1, x=8, y=8, facing=0)
        target = _make_unit(entity_id=2, owner=1, x=8, y=6, facing=3)
        weapon = attacker.template.weapons[0]  # Medium Laser

        attacker.sensor_hits = 0
        base_tn = compute_to_hit(attacker, target, weapon, BOARD, los_table)

        attacker.sensor_hits = 1
        hit_tn = compute_to_hit(attacker, target, weapon, BOARD, los_table)

        assert base_tn is not None
        assert hit_tn is not None
        assert hit_tn == base_tn + 2

    def test_two_sensor_hits_plus_4(self, los_table):
        attacker = _make_unit(entity_id=1, x=8, y=8, facing=0)
        target = _make_unit(entity_id=2, owner=1, x=8, y=6, facing=3)
        weapon = attacker.template.weapons[0]

        attacker.sensor_hits = 0
        base_tn = compute_to_hit(attacker, target, weapon, BOARD, los_table)

        attacker.sensor_hits = 2
        hit_tn = compute_to_hit(attacker, target, weapon, BOARD, los_table)

        assert base_tn is not None
        assert hit_tn is not None
        assert hit_tn == base_tn + 4


class TestSensorsDestroyedCannotFire:
    """2 sensor hits = sensors destroyed = cannot fire any weapons."""

    def test_sensors_destroyed_cannot_fire(self, los_table):
        attacker = _make_unit(entity_id=1, x=8, y=8, facing=0)
        target = _make_unit(entity_id=2, owner=1, x=8, y=6, facing=3)
        attacker.sensor_hits = 2

        result = resolve_firing(attacker, target, BOARD, los_table,
                                rng=random.Random(42))
        assert result["total_damage"] == 0
        assert result["heat_generated"] == 0
        assert result["hits"] == []

    def test_one_sensor_hit_can_still_fire(self, los_table):
        attacker = _make_unit(entity_id=1, x=8, y=8, facing=0)
        target = _make_unit(entity_id=2, owner=1, x=8, y=6, facing=3)
        attacker.sensor_hits = 1

        # With 1 sensor hit, firing should still be attempted.
        # Use a fixed seed — even if all shots miss, heat_generated > 0
        # proves weapons were fired (heat is generated on attempt).
        result = resolve_firing(attacker, target, BOARD, los_table,
                                rng=random.Random(42))
        assert result["heat_generated"] > 0
