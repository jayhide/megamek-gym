"""Heat capacity vs heat-sink count (double heat sinks).

``UnitTemplate.heat_sinks`` is a count; what a unit sinks per turn is
count x ``heat_sink_capacity`` (Java ``Mek.getHeatCapacity()``: 1 per single
sink, 2 per double). The Preta C-PRT-O Invictus carries 11 *double* sinks and
was simulated with a capacity of 11 until 2026-11-24
(docs/experiments/2026-11-24-preta-double-heat-sinks.md).

The MTF test reads the sink line of every sim unit from MegaMek's unit files,
so a new template with the wrong sink type fails here without a JVM; the
Java-side comparison of the same number is in tests/test_val_unit_state.py
and the dissipation trace in tests/test_val_heat.py.
"""

import zipfile
from pathlib import Path

import pytest

from megamek_gym.sim.board import BOARD
from megamek_gym.sim.firing import select_weapons_under_heat
from megamek_gym.sim.heat import compute_water_heat_bonus, dissipate_heat
from megamek_gym.sim.los import LosTable
from megamek_gym.sim.unit import UNIT_TEMPLATES, Unit

PRETA = "Preta C-PRT-O Invictus"

# Heat sunk per turn by the pristine unit (Java Mek.getHeatCapacity()).
EXPECTED_CAPACITY = {
    "Trebuchet TBT-5S": 18,
    PRETA: 22,
    "Hunchback HBK-4G": 13,
    "Locust LCT-1V": 10,
    "Jenner JR7-D": 10,
    "UrbanMech UM-R60": 11,
}

_MTF_CAPACITY_PER_SINK = {"single": 1, "double": 2}


def _parse_mtf_heat_sinks(line):
    """(count, kind) from an MTF "heat sinks:" line, read as Java's MtfFile does.

    MtfFile (megamek/common/loaders/MtfFile.java, ``heatSinks``): the count is
    ``line.substring(11, 13).trim()``; the type is a case-sensitive substring
    test in the order Laser, Double, Compact, else single. A tech-base word
    ("IS" / "Clan", e.g. "heat sinks:11 IS Double") only picks the double
    sink's tech base, so it is ignored here.
    """
    count = int(line[11:13].strip())
    for word, kind in (("Laser", "laser"), ("Double", "double"), ("Compact", "compact")):
        if word in line:
            return count, kind
    return count, "single"


@pytest.mark.parametrize("line, expected", [
    ("heat sinks:18 Single", (18, "single")),
    ("heat sinks:11 Double", (11, "double")),
    ("heat sinks:11 IS Double", (11, "double")),
    ("heat sinks:12 Clan Double", (12, "double")),
    ("heat sinks:10 Laser", (10, "laser")),
    ("heat sinks:10 Compact", (10, "compact")),
    ("heat sinks:9 Single", (9, "single")),
])
def test_parse_mtf_heat_sinks(line, expected):
    assert _parse_mtf_heat_sinks(line) == expected


def _unit(name, **attrs):
    u = Unit(template=UNIT_TEMPLATES[name], entity_id=attrs.pop("entity_id", 1),
             owner=attrs.pop("owner", 0))
    for k, v in attrs.items():
        setattr(u, k, v)
    return u


def test_expected_capacity_covers_every_template():
    assert set(EXPECTED_CAPACITY) == set(UNIT_TEMPLATES)


@pytest.mark.parametrize("name", sorted(EXPECTED_CAPACITY))
def test_pristine_capacity(name):
    assert _unit(name).heat_capacity == EXPECTED_CAPACITY[name]


@pytest.mark.parametrize("name", sorted(UNIT_TEMPLATES))
def test_sink_count_and_type_match_mtf(name, megamek_dir):
    """Count and type from the unit's MTF ("heat sinks:11 IS Double")."""
    if not megamek_dir:
        pytest.skip("needs --megamek-dir for the MTF unit files")
    zpath = Path(megamek_dir) / "megamek" / "data" / "mekfiles" / "unit_files.zip"
    if not zpath.exists():
        pytest.skip(f"{zpath} not found")
    with zipfile.ZipFile(zpath) as z:
        members = [m for m in z.namelist() if m.endswith(f"/{name}.mtf")]
        assert len(members) == 1, members
        text = z.read(members[0]).decode("utf-8", errors="replace")
    lines = [ln for ln in text.splitlines() if ln.strip().lower().startswith("heat sinks:")]
    assert len(lines) == 1, f"heat sink lines in {members[0]}: {lines}"
    count, kind = _parse_mtf_heat_sinks(lines[0].strip())
    assert kind in _MTF_CAPACITY_PER_SINK, f"unsupported heat sink type {kind!r}"
    t = UNIT_TEMPLATES[name]
    assert t.heat_sinks == count
    assert t.heat_sink_capacity == _MTF_CAPACITY_PER_SINK[kind]


class TestDissipation:

    def test_preta_sinks_22(self):
        u = _unit(PRETA, heat=30)
        dissipate_heat(u)
        assert u.heat == 8

    def test_destroyed_double_sink_removes_2(self):
        u = _unit(PRETA, heat=30, heat_sinks_destroyed=1)
        assert u.effective_heat_sinks == 10
        assert u.heat_capacity == 20
        dissipate_heat(u)
        assert u.heat == 10

    def test_single_sinks_unchanged(self):
        u = _unit("Hunchback HBK-4G", heat=30, heat_sinks_destroyed=1)
        assert u.heat_capacity == 12
        dissipate_heat(u)
        assert u.heat == 18

    def test_water_bonus_is_capped_capacity(self):
        # Fully submerged: min(6, capacity) for any unit with >= 6 capacity.
        assert compute_water_heat_bonus(_unit(PRETA), 2) == 6
        assert compute_water_heat_bonus(_unit(PRETA, heat_sinks_destroyed=9), 2) == 4
        # Standing in depth 1: leg sinks only (the Preta has none).
        assert compute_water_heat_bonus(_unit(PRETA), 1) == 0
        assert compute_water_heat_bonus(_unit("Hunchback HBK-4G"), 1) == 4


class TestPretaHeatBudget:
    """Princess's budget is capacity - heat + 5 (Java
    FireControl.calcHeatTolerance uses getHeatCapacity())."""

    @pytest.fixture(scope="class")
    def los_table(self):
        return LosTable(BOARD)

    def _pair(self, **attacker_attrs):
        attacker = _unit(PRETA, x=8, y=8, facing=0, movement_type="run", mp_used=9,
                         **attacker_attrs)
        target = _unit("Hunchback HBK-4G", entity_id=2, owner=1, x=8, y=5, facing=3)
        return attacker, target

    def test_cold_run_fires_both_ppcs(self, los_table):
        """Budget 22 - 0 - 2 + 5 = 25 >= 15: Snub-Nose PPC and Light PPC."""
        attacker, target = self._pair(heat=0)
        assert set(select_weapons_under_heat(attacker, target, BOARD, los_table)) == {0, 1}

    def test_steady_state_is_heat_neutral(self, los_table):
        """Both PPCs + a run make 17 heat against 22 capacity: no build-up."""
        attacker, target = self._pair(heat=0)
        idxs = select_weapons_under_heat(attacker, target, BOARD, los_table)
        heat = sum(attacker.template.weapons[i].heat for i in idxs) + 2
        attacker.heat += heat
        dissipate_heat(attacker)
        assert attacker.heat == 0

    def test_hot_drops_light_ppc(self, los_table):
        """Heat 13: budget 22 - 13 + 5 = 14 -> Snub-Nose only (15 > 14 and
        5 damage does not beat the overheat disutility 5 x 1). Movement heat is
        not part of the budget (Java trace 2026-11-25)."""
        attacker, target = self._pair(heat=13)
        assert select_weapons_under_heat(attacker, target, BOARD, los_table) == [0]
