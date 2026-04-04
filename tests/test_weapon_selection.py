"""Deterministic unit tests for select_weapons_under_heat().

Tests the Princess AI's heat-constrained weapon selection logic:
greedy selection by damage/heat efficiency with overheat disutility.
"""

import pytest

from megamek_gym.sim.board import BOARD
from megamek_gym.sim.firing import select_weapons_under_heat
from megamek_gym.sim.los import LosTable
from megamek_gym.sim.unit import UNIT_TEMPLATES, Unit


@pytest.fixture(scope="module")
def los_table():
    return LosTable(BOARD)


def _make_unit(template_name, entity_id, owner=0, x=8, y=8, facing=0):
    u = Unit(template=UNIT_TEMPLATES[template_name], entity_id=entity_id, owner=owner)
    u.x, u.y = x, y
    u.facing = facing
    return u


def _make_jenner(**kwargs):
    """Jenner attacker at (8,8) facing north."""
    u = _make_unit("Jenner JR7-D", entity_id=1, owner=0, **kwargs)
    u.movement_type = "walk"
    u.mp_used = 1
    return u


def _make_target():
    """Trebuchet target at (8,5) facing south — distance 3, in front arc."""
    return _make_unit("Trebuchet TBT-5S", entity_id=2, owner=1, x=8, y=5, facing=3)


# --- Jenner JR7-D tests ---
# 10 heat sinks, weapons: 4x ML (5dmg/3heat each), 1x SRM-4 (2dmg/3heat)
# ML efficiency: 5/3 = 1.67, SRM efficiency: 2/3 = 0.67
# MLs selected before SRM due to higher efficiency.


class TestSelectWeaponsUnderHeat:

    def test_cold_walk_all_mls(self, los_table):
        """Heat=0, walk: tolerance=14. 4 MLs (12 heat) fit. SRM rejected.

        SRM would bring total to 15, overheat=1, damage=2 < 5.0*1 → rejected.
        """
        attacker = _make_jenner()
        attacker.heat = 0
        target = _make_target()

        result = select_weapons_under_heat(attacker, target, BOARD, los_table)
        assert set(result) == {0, 1, 2, 3}

    def test_hot_one_ml(self, los_table):
        """Heat=10, walk: tolerance=4. Only 1 ML (3 heat) fits.

        2nd ML would be 6 > 4, overheat=2, damage=5 < 5.0*2=10 → rejected.
        """
        attacker = _make_jenner()
        attacker.heat = 10
        target = _make_target()

        result = select_weapons_under_heat(attacker, target, BOARD, los_table)
        assert len(result) == 1
        # Must be one of the MLs (indices 0-3), not the SRM
        assert result[0] in {0, 1, 2, 3}

    def test_very_hot_nothing(self, los_table):
        """Heat=15, walk: tolerance=-1. No weapon fits.

        1st ML: 3 > -1, overheat=4, damage=5 < 5.0*4=20 → rejected.
        """
        attacker = _make_jenner()
        attacker.heat = 15
        target = _make_target()

        result = select_weapons_under_heat(attacker, target, BOARD, los_table)
        assert result == []

    def test_jump_reduces_tolerance(self, los_table):
        """Heat=0, jump(5 MP): tolerance=10. 3 MLs (9 heat) fit.

        Jump heat = max(3, mp_used) = 5. Tolerance = 10 - 0 - 5 + 5 = 10.
        4th ML: total=12 > 10, overheat=2, damage=5 < 10 → rejected.
        """
        attacker = _make_jenner()
        attacker.heat = 0
        attacker.movement_type = "jump"
        attacker.mp_used = 5
        target = _make_target()

        result = select_weapons_under_heat(attacker, target, BOARD, los_table)
        # 3 MLs, no SRM (SRM has lower efficiency and also fails overheat)
        assert len(result) == 3
        assert all(i in {0, 1, 2, 3} for i in result)

    def test_destroyed_weapon_excluded(self, los_table):
        """Destroyed weapon[0] excluded from selection."""
        attacker = _make_jenner()
        attacker.heat = 0
        attacker.weapon_destroyed[0] = True
        target = _make_target()

        result = select_weapons_under_heat(attacker, target, BOARD, los_table)
        assert 0 not in result
        # 3 remaining MLs (9 heat) + SRM (3 heat) = 12 ≤ 14, all fit
        assert set(result) == {1, 2, 3, 4}

    def test_destroyed_location_excludes_weapons(self, los_table):
        """LA destroyed excludes weapons 0 and 1 (both LA Medium Lasers)."""
        from megamek_gym.sim.unit import Location

        attacker = _make_jenner()
        attacker.heat = 0
        attacker.loc_destroyed[Location.LA] = True
        target = _make_target()

        result = select_weapons_under_heat(attacker, target, BOARD, los_table)
        assert 0 not in result
        assert 1 not in result
        # 2 RA MLs (6 heat) + SRM (3 heat) = 9 ≤ 14, all fit
        assert set(result) == {2, 3, 4}

    def test_out_of_ammo_excludes_srm(self, los_table):
        """SRM-4 excluded when out of ammo. 4 MLs still selected."""
        attacker = _make_jenner()
        attacker.heat = 0
        # Drain all ammo
        for i in range(len(attacker.ammo_remaining)):
            attacker.ammo_remaining[i] = 0
        target = _make_target()

        result = select_weapons_under_heat(attacker, target, BOARD, los_table)
        # SRM (index 4) excluded; 4 MLs remain
        assert 4 not in result
        assert set(result) == {0, 1, 2, 3}

    def test_engine_damage_increases_movement_heat(self, los_table):
        """Engine hit adds +5 to pending movement heat, reducing tolerance.

        engine_hits=1: pending = 1 (walk) + 5 = 6. Tolerance = 10-0-6+5 = 9.
        3 MLs = 9 heat, fits exactly. 4th ML: 12>9, overheat=3, 5<15 → rejected.
        """
        attacker = _make_jenner()
        attacker.heat = 0
        attacker.engine_hits = 1
        target = _make_target()

        result = select_weapons_under_heat(attacker, target, BOARD, los_table)
        assert len(result) == 3
        assert all(i in {0, 1, 2, 3} for i in result)

    def test_sprint_no_fire(self, los_table):
        """Sprint movement prevents all firing (compute_to_hit returns None)."""
        attacker = _make_jenner()
        attacker.heat = 0
        attacker.movement_type = "sprint"
        attacker.mp_used = 14
        target = _make_target()

        result = select_weapons_under_heat(attacker, target, BOARD, los_table)
        assert result == []

    def test_overheat_allows_high_damage_weapon(self, los_table):
        """Hunchback AC/20 passes overheat disutility check.

        HBK-4G: 13 sinks, AC/20 (20dmg/7heat), 2x ML (5/3), SL (3/1).
        Efficiency sort: SL (3.0), AC/20 (2.86), ML (1.67).
        Heat=10, walk: tolerance = 13 - 10 - 1 + 5 = 7.
        SL: total=1 ≤ 7 ✓. AC/20: total=8 > 7, overheat=1, 20 > 5.0 ✓.
        ML: total=11 > 7, overheat=4, 5 < 20 → rejected.
        """
        attacker = _make_unit("Hunchback HBK-4G", entity_id=1, owner=0)
        attacker.movement_type = "walk"
        attacker.mp_used = 1
        attacker.heat = 10
        target = _make_target()

        result = select_weapons_under_heat(attacker, target, BOARD, los_table)
        # AC/20 = index 0, SL = index 3
        assert set(result) == {0, 3}
