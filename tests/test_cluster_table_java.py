"""The sim's cluster-hits table against Java's.

Two checks, both exact:

1. Java's table source. ``Compute.clusterHitsTable`` is parsed out of
   ``megamek/src/megamek/common/compute/Compute.java`` (the ``int[][]`` at line 155
   when written) and every cell the sim can look up is compared with
   ``Compute.missilesHit`` (Compute.java:5406-5457: ``nRoll += nMod``, clamped to
   2..12 without advanced AMS, then the row whose first entry is the rack size):
   the sim carries every row Java has (racks 1-30 and 40) and no other, and each
   is compared on every modified roll from -12 to 24 (the sim's only modifier is
   AMS, -4: MissileWeaponHandler.java:268 ``getAMSHitsMod``); a rack size without
   a row (Java splits it and rolls again, :5449-5454) is refused. Skips without
   the megamek source tree (CI checks out boards only).

2. Stored Java records. Every missile attack in the stored roll logs
   (``tests/data``; at least one per rack size a supported unit carries) whose
   ``cluster_hits`` is set must be a value the sim's table gives for that rack at
   some roll, with the AMS modifier when the target carries
   AMS. Java's roll log does not carry the cluster roll (MissileWeaponHandler.java
   ``recordWeaponAttack(..., -1, hits)``: ``Compute.missilesHit`` rolls internally),
   so no record pins a (rack, roll) cell; a record that ever does carry one is
   compared exactly.

Until 054ebdd the 4-rack column had 1 at roll 3 and 2 at roll 7 and the 2-rack
column 2 at rolls 6 and 7; check 1 fails on that table, check 2 does not (the wrong
values are still values of the column).
"""

from __future__ import annotations

import gzip
import json
import re
from pathlib import Path

import pytest

from megamek_gym.sim.unit import CLUSTER_HITS, UNIT_TEMPLATES, cluster_hits

DATA = Path(__file__).parent / "data"
COMPUTE_JAVA = Path("megamek") / "src" / "megamek" / "common" / "compute" / "Compute.java"
# Stored Java records with missile attacks (roll_log.weapon_attacks entries).
RECORD_FILES = ("building_fire_states", "building_same_attack_states", "sprint_states",
                "cluster_states")
AMS_MOD = -4   # MissileWeaponHandler.getAMSHitsMod, one standard AMS

# Rack sizes the sim can be asked about: every cluster weapon of a template, every
# row of the table.
SIM_RACKS = sorted({w.cluster_size for t in UNIT_TEMPLATES.values()
                    for w in t.weapons if w.is_cluster} | set(CLUSTER_HITS))


def parse_cluster_table(source: str) -> tuple[dict[int, list[int]], int]:
    """``Compute.clusterHitsTable`` as {rack size: hits for rolls 2..12}, and the
    1-based line of its declaration."""
    m = re.search(r"clusterHitsTable\s*=\s*new\s+int\s*\[\s*\]\s*\[\s*\]\s*\{(.*?)\}\s*;",
                  source, re.S)
    assert m, "Compute.clusterHitsTable not found"
    line = source.count("\n", 0, m.start()) + 1
    table = {}
    for row in re.findall(r"\{([^{}]*)\}", m.group(1)):
        vals = [int(v) for v in row.split(",") if v.strip()]
        assert len(vals) == 12, row
        assert vals[0] not in table, vals[0]
        table[vals[0]] = vals[1:]
    return table, line


def java_missiles_hit(table: dict[int, list[int]], rack: int, roll: int, mod: int) -> int:
    """Compute.missilesHit(rack, mod) on a 2d6 roll of *roll* (not hot-loaded, not
    streak, no advanced AMS), for a rack size that has a row."""
    n = min(max(roll + mod, 2), 12)
    return table[rack][n - 2]


@pytest.fixture(scope="module")
def java_table(request):
    from megamek_gym.pytest_plugin import megamek_dir_for
    try:
        megamek_dir = megamek_dir_for(request.config)
    except (ValueError, AttributeError):
        megamek_dir = None
    path = Path(megamek_dir) / COMPUTE_JAVA if megamek_dir else None
    if path is None or not path.is_file():
        pytest.skip(f"needs the megamek source tree ({COMPUTE_JAVA} under --megamek-dir)")
    return parse_cluster_table(path.read_text())


class TestJavaTableSource:
    def test_table_parsed(self, java_table):
        table, _ = java_table
        assert sorted(table) == list(range(1, 31)) + [40]
        # the rows are the rack sizes' own maxima at 11-12
        assert all(row[-1] == rack for rack, row in table.items())

    def test_sim_has_every_java_row(self, java_table):
        table, line = java_table
        assert sorted(CLUSTER_HITS) == sorted(table), f"Compute.java:{line}"

    @pytest.mark.parametrize("rack", [0, 31, 35, 39, 41, 60])
    def test_rack_without_a_row_is_refused(self, java_table, rack):
        """Java splits such a rack into a 30- or 40-rack and the rest and rolls
        the rest again (Compute.missilesHit, the second loop): the sim's
        one-roll lookup refuses it rather than answer from another row."""
        table, _ = java_table
        assert rack not in table
        with pytest.raises(ValueError):
            cluster_hits(7, rack)

    @pytest.mark.parametrize("rack", SIM_RACKS)
    def test_column_matches_java(self, java_table, rack):
        """Every modified roll -12..24 (the sim clamps as Java does) and the AMS
        modifier on every 2d6 roll."""
        table, line = java_table
        assert rack in table, f"rack {rack}: no row in Compute.clusterHitsTable"
        bad = [(total, cluster_hits(total, rack), java_missiles_hit(table, rack, total, 0))
               for total in range(-12, 25)
               if cluster_hits(total, rack) != java_missiles_hit(table, rack, total, 0)]
        bad += [(f"{roll}{AMS_MOD:+d}", cluster_hits(roll + AMS_MOD, rack),
                 java_missiles_hit(table, rack, roll, AMS_MOD))
                for roll in range(2, 13)
                if cluster_hits(roll + AMS_MOD, rack)
                != java_missiles_hit(table, rack, roll, AMS_MOD)]
        assert not bad, (f"rack {rack}: (roll, sim, Java Compute.java:{line}) "
                         f"differ at {bad}")


def _missile_records():
    """(fixture, weapon, rack, target has AMS, cluster roll, cluster hits) for every
    stored Java weapon attack with a cluster-hit count."""
    racks = {w.name: w.cluster_size for t in UNIT_TEMPLATES.values()
             for w in t.weapons if w.is_cluster}
    ams = {name: t.has_ams for name, t in UNIT_TEMPLATES.items()}
    out = []

    def walk(o, units, name):
        """Returns the units last seen, so a game-over observation (no units)
        resolves its targets from the step before."""
        if isinstance(o, dict):
            # an observation's units (a step keeps them in its obs, a sprint round
            # in its fire_obs)
            for holder in (o, o.get("obs"), o.get("fire_obs")):
                if isinstance(holder, dict) and isinstance(holder.get("units"), list):
                    units = {u["id"]: f"{u['chassis']} {u['model']}"
                             for u in holder["units"]
                             if isinstance(u, dict) and "chassis" in u} or units
            atts = o.get("weapon_attacks")
            if isinstance(atts, list):
                for a in atts:
                    if a.get("cluster_hits", -1) == -1:
                        continue
                    target = units.get(a["target_id"])
                    assert target in ams, (name, a)
                    out.append((name, a["weapon_name"], racks[a["weapon_name"]],
                                ams[target], a["cluster_roll"], a["cluster_hits"]))
            for v in o.values():
                walk(v, units, name)
        elif isinstance(o, list):
            for v in o:
                units = walk(v, units, name)
        return units

    for name in RECORD_FILES:
        with gzip.open(DATA / f"{name}.json.gz", "rt") as f:
            walk(json.load(f), {}, name)
    return out


class TestJavaRecords:
    def test_records_are_table_values(self):
        recs = _missile_records()
        # 56 missile attacks: 51 SRM 6 (35 building fire, 10 building attack,
        # 6 sprint) and 5 SRM 4 (cluster_states, tools/validation/
        # cluster_states.py), all on the merged Java (megamek 6463b6e96d); a
        # regenerated fixture changes the count: re-read the coverage.
        assert len(recs) == 56, len(recs)
        # at least one record per rack size a supported unit carries
        carried = {w.cluster_size for t in UNIT_TEMPLATES.values()
                   for w in t.weapons if w.is_cluster}
        per_rack = {rack: sum(r[2] == rack for r in recs) for rack in sorted(carried)}
        assert all(n >= 1 for n in per_rack.values()), per_rack
        bad = []
        for name, weapon, rack, has_ams, roll, hits in recs:
            mods = (0, AMS_MOD) if has_ams else (0,)
            if roll != -1:
                ok = any(cluster_hits(roll + m, rack) == hits for m in mods)
            else:
                ok = any(cluster_hits(r + m, rack) == hits
                         for r in range(2, 13) for m in mods)
            if not ok:
                bad.append((name, weapon, roll, hits))
        assert not bad, bad
