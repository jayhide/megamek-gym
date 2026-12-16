"""Partial cover and hit tables of a mek inside a building, against the
merged (upstream) Java, live (T-210).

Dual-bot hold duels on City (Downtown), both units firing with Princess's fire
control, one or both seated inside a building on the server's copy
(``tests/sim_validation/building_fire.py``: the seven B4 duels, the
floor-apart duel and ``COVER_FIRE_FIXTURES``). What Java does, and the sim
must:

* short-building cover only with the target's top at roof level
  (``WeaponAttackAction.targetInShortCoverBuilding``,
  WeaponAttackAction.java:796-817, ``relHeight() == BLDG_ELEV``): one floor
  below the roof of a 2-storey building (``upper_floor``) is covered, its
  ground floor (``ground_floor_two_storey``) and the ground floor of the
  5-storey building (``inside_standing``) are not; a level-1 building's ground
  floor is, as before (``inside_short``);
* that cover adds its +1 only when the line gives none
  (ComputeToHit.java:694-709, ``partialCoverModifier`` rose): +1, not +2,
  behind a level-1 building hex (``line_and_short``);
* the hit tables inside one building compare the attacker's elevation with
  the target's (``ComputeToHit.attackerLevelForHitTables``,
  ComputeToHit.java:483, 2102-2107; ComputeTerrainMods.java:379-393): two
  standing meks on one floor get the normal table and its 2d6
  (``same_building_*``), a floor apart the hits from above / below and their
  1d6 (``same_building_floors``).

``test_exchange_replays``: every firing phase through the sim's exchange
replay on Java's dice and building state (to-hit numbers, tables, locations,
absorption, CF), exact. ``test_reports``: every weapon of every firing report,
to-hit number and "target has partial cover" against
``firing.partial_cover_plus``. ``TestOldRules``: the pre-merge rules fail them.

Usage:
    poetry run pytest -m validation --megamek-dir=../megamek -n0 tests/test_val_building_cover.py -v
"""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import pytest

from tests.sim_validation.building_fire import (BUILDING_FIRE_FIXTURES, COVER_FIRE_FIXTURES,
                                                SAME_BUILDING_FIRE_FIXTURES)

pytestmark = pytest.mark.validation

DOWNTOWN = "Map Set 6/16x17 City (Downtown)"
DUELS = (*BUILDING_FIRE_FIXTURES, *SAME_BUILDING_FIRE_FIXTURES, *COVER_FIRE_FIXTURES)
PORT_OFFSET = 141          # base_port + 141 .. 151 (free in conftest's map)
_PARTIAL = "target has partial cover"


@lru_cache(maxsize=None)
def _board():
    from megamek_gym.sim.los import LosTable
    from tests.sim_validation import corpus as C
    board = C.board_for(DOWNTOWN)
    return board, LosTable(board)


@pytest.fixture(scope="module")
def cover_traces(request, megamek_dir, base_port):
    from tests.sim_validation.building_fire import collect_building_fire_trace
    workers = max(1, request.config.getoption("--trace-workers"))
    with ThreadPoolExecutor(min(workers, len(DUELS))) as ex:
        futures = {name: ex.submit(collect_building_fire_trace, megamek_dir,
                                   base_port + PORT_OFFSET + k, name)
                   for k, name in enumerate(DUELS)}
        return {name: f.result() for name, f in futures.items()}


def _replay(trace):
    from tests.sim_validation.fire_exchange import validate_fire_exchange_trace
    return validate_fire_exchange_trace(trace, _board()[0], buildings=True)


def _reports(trace):
    from tests.sim_validation.water_cover import compare_reports
    board, los = _board()
    return compare_reports(trace.steps, board, los)


def _tables(trace) -> Counter:
    """(target entity id, Java's hit table) -> hits."""
    out: Counter = Counter()
    for s in trace.steps:
        for h in (s.raw_obs.get("roll_log") or {}).get("hit_locations", []):
            out[(h.get("entity_id"), h.get("table"))] += 1
    return out


def _descs(trace) -> Counter:
    """Java's to-hit descriptions of every weapon it can fire, by owner."""
    out: Counter = Counter()
    for s in trace.steps:
        fr = s.raw_obs.get("firing_report") or {}
        if "rl_entity" not in fr:
            continue
        for w in fr.get("rl_weapons") or []:
            if w.get("can_fire") and not w.get("impossible"):
                d = w.get("to_hit_desc", "")
                out[(fr["rl_entity"]["owner"], "cover", d.count(_PARTIAL))] += 1
    return out


@pytest.fixture(scope="module")
def replays(cover_traces):
    out = {n: _replay(t) for n, t in cover_traces.items()}
    for n, r in out.items():
        print(f"\n{n}: {r.summary()}")
    return out


@pytest.fixture(scope="module")
def reports(cover_traces):
    out = {n: _reports(t) for n, t in cover_traces.items()}
    for n, r in out.items():
        print(f"\n{n}: {dict(r.counts)}")
    return out


# Exchange-replay differences that are Princess's fire-plan choice, not cover
# (docs/TODO.md T-339: her ammunition conservation splits a bin's shots among
# the launchers it feeds -- the Trebuchet's two SRM 6 share one; the shot's
# to-hit number is equal, ``test_reports``). Exact; the "^ plans" detail lines
# are left out. Remove with T-339.
PLAN_CHOICE_RESIDUE: dict[str, list[str]] = {
    "upper_floor": [
        "round 3: declared to-hit of unit 1: sim-only [('SRM 6', 2, 6)], Java-only []",
        "round 3 unit 1 (Trebuchet TBT-5S): ammunition sim=[11, 15] java=[12, 15]",
    ],
}


def _unexpected(name: str, errors: list[str]) -> bool:
    return [e for e in errors if ": ^ plans " not in e] != PLAN_CHOICE_RESIDUE.get(name, [])


class TestBuildingCover:
    @pytest.mark.parametrize("name", DUELS)
    def test_exchange_replays(self, replays, name):
        r = replays[name]
        assert not _unexpected(name, r.errors), (
            f"{len(r.errors)} differences:\n" + "\n".join(r.errors[:12]))

    @pytest.mark.parametrize("name", DUELS)
    def test_reports(self, reports, name):
        r = reports[name]
        assert not r.errors, f"{len(r.errors)} differences:\n" + "\n".join(r.errors[:12])
        assert not r.sim_only, dict(r.sim_only)

    def test_coverage(self, cover_traces, replays, reports):
        """The duels contain what the rules are about (pinned seed)."""
        t = {n: _tables(tr) for n, tr in cover_traces.items()}
        d = {n: _descs(tr) for n, tr in cover_traces.items()}
        # one floor below the roof: Java's +1 and partial-cover table on the
        # mek inside (owner 0 = entity 1), a leg hit on its own building
        assert d["upper_floor"][(1, "cover", 1)] >= 4, d["upper_floor"]
        assert t["upper_floor"][(1, "partial_cover")] >= 2, t["upper_floor"]
        # the ground floor of a 2- or 5-storey building: none
        for name in ("ground_floor_two_storey", "inside_standing"):
            assert not any(k[1] == "cover" and k[2] for k in d[name] if k[0] == 1), (name, d[name])
            assert (1, "partial_cover") not in t[name], (name, t[name])
            assert t[name][(1, "normal")] >= 3, (name, t[name])
        # a level-1 building's ground floor: covered (both duels), the line's
        # cover and the building's counted once
        assert t["inside_short"][(1, "partial_cover")] >= 2, t["inside_short"]
        assert d["line_and_short"][(1, "cover", 1)] >= 4, d["line_and_short"]
        assert t["line_and_short"][(1, "partial_cover")] >= 2, t["line_and_short"]
        assert not any(k[2] > 1 for n in DUELS for k in d[n]), "a +1 counted twice"
        # same floor of one building: the normal table both ways, no 1d6 tables
        for name in ("same_building_adjacent", "same_building_apart"):
            assert not {k for k in t[name] if k[1] in ("4", "5")}, (name, t[name])
            assert sum(n for k, n in t[name].items() if k[1] == "normal") >= 6, (name, t[name])
        # a floor apart: from above and from below
        tf = t["same_building_floors"]
        assert tf[(2, "5")] >= 3 and tf[(1, "4")] >= 3, tf   # "5" below, "4" above
        assert sum(r.declared_checked for r in replays.values()) >= 100


class TestOldRules:
    """Seeded-error control: the pre-merge rules (``relHeight() == 1``, two
    +1s, the attacker's firing height for the tables) fail the duels that
    exercise each change."""

    def _failing(self, monkeypatch, cover_traces, patch) -> set[str]:
        patch(monkeypatch)
        return {n for n, tr in cover_traces.items()
                if _unexpected(n, _replay(tr).errors) or _reports(tr).errors}

    def test_old_short_building_predicate(self, monkeypatch, cover_traces):
        from megamek_gym.sim import firing
        from megamek_gym.sim.elevation import unit_elevation

        def old(t, b):
            return not t.prone and b._bldg_cf[t.x][t.y] > 0 and unit_elevation(t, b) == 0
        got = self._failing(monkeypatch, cover_traces,
                            lambda m: m.setattr(firing, "short_building_cover", old))
        assert {"upper_floor", "ground_floor_two_storey", "inside_standing"} <= got, got
        assert "line_and_short" not in got and "inside_short" not in got, got

    def test_old_attacker_height_for_the_tables(self, monkeypatch, cover_traces):
        from megamek_gym.sim import firing
        from megamek_gym.sim.elevation import unit_elevation

        def old(a, t, b, thru):
            if thru < 0 or firing.short_building_cover(t, b):
                return "normal"
            a_elev, t_elev = (0 if a.prone else 1), unit_elevation(t, b)
            return "normal" if a_elev == t_elev else "above" if a_elev > t_elev else "below"
        got = self._failing(monkeypatch, cover_traces,
                            lambda m: m.setattr(firing, "inside_hit_table", old))
        assert {"same_building_adjacent", "same_building_apart"} <= got, got

    def test_two_plus_ones(self, monkeypatch, cover_traces):
        from megamek_gym.sim import firing
        orig = firing.compute_to_hit

        def stacked(attacker, target, weapon, board, los_table, *a, **k):
            tn = orig(attacker, target, weapon, board, los_table, *a, **k)
            if (tn is not None and firing.unit_los(attacker, target, board, los_table)[2]
                    and board.has_any_building and firing.short_building_cover(target, board)):
                tn += 1
            return tn
        got = self._failing(monkeypatch, cover_traces,
                            lambda m: m.setattr(firing, "compute_to_hit", stacked))
        assert "line_and_short" in got, got
