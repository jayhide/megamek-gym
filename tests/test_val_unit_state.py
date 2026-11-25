"""Unit template and initial state cross-validation tests.

Deselected by default; run with:

    poetry run pytest -m validation --megamek-dir ../megamek
"""

from __future__ import annotations

import pytest

from megamek_gym.sim.unit import (
    SUPPORTED_UNITS,
    SUPPORTED_WEAPON_TYPES,
    SUPPORTED_AMMO_TYPES,
    SUPPORTED_EQUIPMENT_TYPES,
    UNIT_BV,
    UNIT_TEMPLATES,
)


class TestSupportedUnitsConstant:
    """Verify SUPPORTED_UNITS stays in sync with UNIT_TEMPLATES."""

    def test_supported_units_matches_templates(self):
        assert SUPPORTED_UNITS == frozenset(UNIT_TEMPLATES), (
            f"SUPPORTED_UNITS out of sync with UNIT_TEMPLATES. "
            f"Missing: {frozenset(UNIT_TEMPLATES) - SUPPORTED_UNITS}, "
            f"Extra: {SUPPORTED_UNITS - frozenset(UNIT_TEMPLATES)}"
        )


class TestBattleValue:
    """Every template carries a positive Battle Value and UNIT_BV mirrors it."""

    @pytest.mark.parametrize("unit_name", sorted(UNIT_TEMPLATES.keys()))
    def test_template_has_bv(self, unit_name):
        assert UNIT_TEMPLATES[unit_name].bv > 0

    def test_unit_bv_matches_templates(self):
        assert UNIT_BV == {n: t.bv for n, t in UNIT_TEMPLATES.items()}


class TestSupportedUnitComponents:
    """Verify every supported unit only uses supported component types."""

    @pytest.mark.parametrize("unit_name", sorted(UNIT_TEMPLATES.keys()))
    def test_no_unsupported_components(self, unit_name):
        template = UNIT_TEMPLATES[unit_name]

        unsupported = []
        for w in template.weapons:
            if w.name not in SUPPORTED_WEAPON_TYPES:
                unsupported.append(f"weapon {w.name!r}")
        for a in template.ammo:
            if a.weapon_name not in SUPPORTED_AMMO_TYPES:
                unsupported.append(f"ammo {a.weapon_name!r}")
        for e in template.equipment:
            if e.name not in SUPPORTED_EQUIPMENT_TYPES:
                unsupported.append(f"equipment {e.name!r}")

        assert not unsupported, (
            f"Unit {unit_name!r} has unsupported components: {unsupported}"
        )


@pytest.mark.validation
class TestUnitTemplate:
    def test_unit_template(self, java_trace):
        from tests.sim_validation.test_unit_template import validate_unit_template
        from tests.sim_validation.reconstruct import extract_unit_state

        first_obs = java_trace.steps[0].raw_obs
        rl_unit = extract_unit_state(first_obs, java_trace.rl_owner_id)
        assert rl_unit is not None, "No RL unit in first observation"

        result = validate_unit_template(rl_unit)
        assert not result.mismatches, (
            f"{len(result.mismatches)} mismatches. First: {result.mismatches[0]}"
        )


@pytest.mark.validation
class TestHeatSinkCapacity:
    """Every sim unit's heat-sink count and heat capacity against Java.

    Capacity is the number the heat phase and Princess's heat budget use; it is
    twice the count for double heat sinks (the Preta). Exact comparison.
    """

    def test_every_sim_unit(self, heat_sink_units):
        from megamek_gym.sim.unit import UNIT_TEMPLATES
        from tests.sim_validation.test_unit_template import validate_heat_sinks

        assert set(heat_sink_units) == set(UNIT_TEMPLATES), (
            f"Java units collected: {sorted(heat_sink_units)}"
        )
        mismatches = []
        for name in sorted(UNIT_TEMPLATES):
            result = validate_heat_sinks(heat_sink_units[name], name)
            mismatches += [f"{name}: {m}" for m in result.mismatches]
        assert not mismatches, "; ".join(mismatches)

    def test_preta_capacity_is_twice_its_count(self, heat_sink_units):
        """The case a count comparison cannot see: 11 double sinks sink 22."""
        crit = heat_sink_units["Preta C-PRT-O Invictus"]["crit_state"]
        assert crit["heat_sinks_total"] == 11
        assert crit["heat_capacity"] == 22


@pytest.mark.validation
class TestInitialFacing:
    def test_initial_facing(self, java_trace):
        from tests.sim_validation.test_unit_template import validate_initial_facing

        first_obs = java_trace.steps[0].raw_obs
        result = validate_initial_facing(first_obs, java_trace.rl_owner_id)
        assert not result.mismatches, (
            f"Initial facing mismatch: {', '.join(result.mismatches)}"
        )
