"""Deterministic unit tests for select_weapons_under_heat().

Hand-built cases for the weapon set of ``firing.best_firing_plan`` (the port of
Java's fire control; the comparison with Java is tests/test_val_fire_plan.py).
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
        """Heat=0, walk: tolerance = 10 - (0 + 1 walk) + 5 = 14 (this round's
        movement heat counts: FireControl.calcHeatTolerance, T-212). 4 MLs +
        SRM 4 = 15 heat, one over, and still the best plan.
        """
        attacker = _make_jenner()
        attacker.heat = 0
        target = _make_target()

        result = select_weapons_under_heat(attacker, target, BOARD, los_table)
        assert set(result) == {0, 1, 2, 3, 4}

    def test_hot_srm_alone(self, los_table):
        """Heat=10, walk: tolerance=5. The full plan (15 heat) is 10 over, which
        costs more than it is worth, so the arms-flipped plan (the SRM alone,
        arms pointing away) is the base of the heat-limited plan, as in Java
        (FireControl.getBestFiringPlan): the Jenner fires its SRM 4 and no laser.
        Until 2026-11-25 the sim fired one laser here.
        """
        from megamek_gym.sim.firing import best_firing_plan
        attacker = _make_jenner()
        attacker.heat = 10
        target = _make_target()

        result = select_weapons_under_heat(attacker, target, BOARD, los_table)
        assert result == [4]
        assert best_firing_plan(attacker, target, BOARD, los_table).flip_arms

    def test_very_hot_nothing(self, los_table):
        """Heat=15, walk: tolerance=-1. No weapon fits.

        1st ML: 3 > -1, overheat=4, damage=5 < 5.0*4=20 → rejected.
        """
        attacker = _make_jenner()
        attacker.heat = 15
        target = _make_target()

        result = select_weapons_under_heat(attacker, target, BOARD, los_table)
        assert result == []

    def test_jump_heat_is_in_the_budget(self, los_table):
        """Heat=0, a 5-hex jump: tolerance 10 - (0 + 5 jump heat) + 5 = 10.
        The new Java counts this round's movement heat (``heatBuildup`` in
        ``FireControl.predictUnavoidableHeat``, T-212); the pre-merge Java did
        not (trace 2026-11-25: a cold Jenner fired all 15 heat after jumping)."""
        from megamek_gym.sim.firing import heat_tolerance
        attacker = _make_jenner()
        attacker.heat = 0
        attacker.movement_type = "jump"
        attacker.mp_used = 5
        attacker.moved_hexes = 5
        assert heat_tolerance(attacker) == 10
        attacker.moved_hexes = 2           # a short jump builds 3
        assert heat_tolerance(attacker) == 12
        attacker.movement_type, attacker.standup_attempts = "run", 1
        assert heat_tolerance(attacker) == 12   # 2 run + 1 stand-up attempt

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

    @pytest.mark.parametrize("unit_name, weapon, shots", [
        ("UrbanMech UM-R60", "AC/10", 10),
        ("Hunchback HBK-4G", "AC/20", 10),
        ("Jenner JR7-D", "SRM 4", 25),
    ])
    def test_ammo_fed_weapons_run_dry(self, unit_name, weapon, shots):
        """Every weapon with an ammo bin (autocannon as well as missiles) spends one
        shot per firing and stops being fireable when its bins are empty; energy
        weapons are unaffected."""
        u = _make_unit(unit_name, entity_id=1)
        names = [w.name for w in u.template.weapons]
        wi = names.index(weapon)
        assert sum(u.ammo_remaining[i] for i, ab in enumerate(u.template.ammo)
                   if ab.weapon_name == weapon) == shots
        for fired in range(shots):
            assert u.has_ammo_for(wi), f"dry after {fired} shots"
            u.consume_ammo(wi)
        assert not u.has_ammo_for(wi)
        u.consume_ammo(wi)  # firing an empty weapon is a no-op, never negative
        assert all(a >= 0 for a in u.ammo_remaining)
        energy = [i for i, w in enumerate(u.template.weapons)
                  if all(ab.weapon_name != w.name for ab in u.template.ammo)]
        assert energy and all(u.has_ammo_for(i) for i in energy)

    def test_out_of_ammo_excludes_autocannon(self, los_table):
        """An UrbanMech with an empty AC/10 bin fires only its Small Laser."""
        attacker = _make_unit("UrbanMech UM-R60", entity_id=1)
        attacker.movement_type = "walk"
        attacker.heat = 0
        attacker.ammo_remaining = [0] * len(attacker.ammo_remaining)
        target = _make_target()
        names = [w.name for w in attacker.template.weapons]
        result = select_weapons_under_heat(attacker, target, BOARD, los_table)
        assert names.index("AC/10") not in result

    def test_engine_crit_heat_is_in_the_budget(self, los_table):
        """One engine hit (+5 heat a turn, added in the heat phase): tolerance
        10 - (0 + 1 walk + 5 engine) + 5 = 9 (``getEngineCritHeat`` in
        ``FireControl.predictUnavoidableHeat``, T-212): three lasers, 9 heat."""
        from megamek_gym.sim.firing import heat_tolerance
        attacker = _make_jenner()
        attacker.heat = 0
        attacker.engine_hits = 1
        target = _make_target()

        assert heat_tolerance(attacker) == 9
        result = select_weapons_under_heat(attacker, target, BOARD, los_table)
        assert set(result) == {0, 1, 2}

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
        Heat=10, walk: tolerance = 13 - (10 + 1) + 5 = 7 (T-212). The AC/20
        alone (7 heat) is the best plan; standing still (tolerance 8) the
        small laser joins it.
        """
        attacker = _make_unit("Hunchback HBK-4G", entity_id=1, owner=0)
        attacker.movement_type = "walk"
        attacker.mp_used = 1
        attacker.heat = 10
        target = _make_target()

        result = select_weapons_under_heat(attacker, target, BOARD, los_table)
        # AC/20 = index 0, SL = index 3
        assert set(result) == {0}
        attacker.movement_type = "none"
        assert set(select_weapons_under_heat(attacker, target, BOARD, los_table)) == {0, 3}
