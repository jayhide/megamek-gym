"""Partial cover and line of sight in water and on a bridge deck, against Java.

Eight dual-bot hold duels on BattleForce 2 and City (Downtown)
(``WATER_FIXTURES`` in ``tests/sim_validation/fire_exchange.py``, seed 1, both
units fire with Princess's fire control). What Java does, and the sim must:

* a mek standing in depth-1 water shot from the bank: +1 to hit "target has
  partial cover (water)" and leg hits strike the water (``HIT_PARTIAL_COVER``;
  ``PartialCover.isInPartialWater``, ``ComputeTerrainMods.java:256-295``; the
  +1 since upstream ``25f287ed4c``, T-210);
* both in the same water: the water hex next to the target is as high as its
  top, so the line gives cover: one +1 (not two) and the partial-cover table
  (``LosEffects.java:1486-1497``);
* a mek on the bridge deck above the water: no cover of either kind;
* a mek prone in depth-1 water, or standing in depth-2 water, and one on land:
  no line either way (``LosEffects.java:787-793``).

``test_exchange_replays`` runs the six duels without underwater combat through
the exchange replay (every to-hit number, the hit table of every hit, final
unit states, on Java's dice). ``test_reports`` compares every weapon of every
firing report of all eight (to-hit number, cover, line of sight): every weapon
Java rules out the sim rules out too, except the weapons pinned in
``SIM_ONLY`` -- Java's underwater weapon rules in the two underwater-combat
duels (``Compute.java:1426-1466``, not ported: the sim fires every weapon at
full range there; ``docs/sim-status.md``). ``TestOldRules``: the pre-merge
rules (no water +1, ``pre_merge_rules``) fail the duels with the water's +1.

Usage:
    poetry run pytest -m validation --megamek-dir ../megamek -n0 tests/test_val_water_cover.py -v
"""
from functools import lru_cache

import pytest

from tests.sim_validation.fire_exchange import WATER_FIXTURES, WATER_REPLAYED

pytestmark = pytest.mark.validation

# Weapons Java rules out and the sim fires, per duel: (weapon, Java's reason)
# -> firing reports. Exact. All are Java's underwater weapon rules
# (Compute.java:1426-1466: a weapon in a submerged location fires only with an
# underwater range and only at a submerged / partly submerged target; one above
# water cannot fire at a submerged target), which the sim does not port.
_UW_NO_RANGE = "Weapon cannot fire underwater."       # Compute.java:1446-1449
_UW_TARGET = "Target underwater, but not weapon."     # Compute.java:1465-1466
SIM_ONLY: dict[str, dict[tuple[str, str], int]] = {
    "water_prone_pond": {("Machine Gun", _UW_TARGET): 4, ("SRM 4", _UW_NO_RANGE): 4},
    "water_depth2_depth1": {("Machine Gun", _UW_NO_RANGE): 8, ("Medium Laser", _UW_TARGET): 16,
                            ("SRM 4", _UW_TARGET): 4},
}
# Not an underwater weapon rule, cause not established (proposed docs/TODO.md T-093, former backlog row
# "prone-in-water arc report"): in water_prone_pond the prone Locust (4,14),
# reported facing 4, against the Jenner at (2,14) -- 30 degrees right of
# facing 4, inside the forward and left-arm arcs (FacingArc.java) -- Java
# reports its left-arm Machine Gun and centre-torso Medium Laser "Target not
# in arc." in all four rounds while its right-arm Machine Gun fires: the arc
# check sees another facing than the report's. Pinned so that any change shows.
SIM_ONLY_UNEXPLAINED: dict[str, dict[tuple[str, str], int]] = {
    "water_prone_pond": {("Machine Gun", "Target not in arc."): 4,
                         ("Medium Laser", "Target not in arc."): 4},
}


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


# Exchange-replay differences that are Princess's fire-plan choice, not cover
# (docs/TODO.md T-212: heat tolerance net of this round's movement heat;
# T-339: plan valuation). Every shot's to-hit number is compared and equal
# (``test_reports``); these are the weapons her plan picks. Exact, against the
# upstream-merged Java (2026-12-16-port-cover-water); the "^ plans" detail
# lines are left out. Remove with T-212 / T-339.
PLAN_CHOICE_RESIDUE: dict[str, list[str]] = {
    "water_from_bank": [
        "round 1: declared to-hit of unit 1: sim-only [('SRM 4', 1, 9)], Java-only []",
        "round 1 unit 1 (Jenner JR7-D): ammunition sim=[24] java=[25]",
        "round 3: declared to-hit of unit 1: sim-only [], Java-only [('Medium Laser', 4, 7)]",
        "round 4: declared to-hit of unit 1: sim-only [], Java-only [('Medium Laser', 4, 7)]",
    ],
    "deck_from_bank": [
        "round 1: declared to-hit of unit 2: sim-only [('SRM 4', 1, 10)], Java-only []",
        "round 1 unit 2 (Jenner JR7-D): ammunition sim=[24] java=[25]",
        "round 5: declared to-hit of unit 2: sim-only [('Medium Laser', 4, 8)], "
        "Java-only [('Medium Laser', 5, 8), ('Medium Laser', 5, 8)]",
        "round 8: declared to-hit of unit 2: sim-only [('Medium Laser', 4, 8)], "
        "Java-only [('Medium Laser', 5, 8), ('Medium Laser', 5, 8)]",
    ],
}


class TestWaterCover:

    @pytest.mark.parametrize("name", WATER_REPLAYED)
    def test_exchange_replays(self, exchanges, name):
        res = exchanges[name]
        errors = [e for e in res.errors if ": ^ plans " not in e]
        assert errors == PLAN_CHOICE_RESIDUE.get(name, []), (
            f"{len(res.errors)} differences:\n" + "\n".join(res.errors[:12]))

    @pytest.mark.parametrize("name", list(WATER_FIXTURES))
    def test_reports(self, reports, name):
        res = reports[name]
        assert not res.errors, f"{len(res.errors)} differences:\n" + "\n".join(res.errors[:12])
        want = {**SIM_ONLY.get(name, {}), **SIM_ONLY_UNEXPLAINED.get(name, {})}
        assert dict(res.sim_only) == want, dict(res.sim_only)

    def test_submerged_weapon_plan(self, water_traces):
        """Princess's fire-phase plan rates a submerged weapon's shot at a
        target in depth-1 water at the real to-hit number, without the water's
        +1 (``compare_plans``: Java's fire phase takes ``calcRealToHit``,
        WeaponFireInfo.java:1084-1085; only the path ranker's GUESS plans use
        ``guessToHitModifierForWeapon``, FireControl.java:1035-1049, which adds
        it). The Locust stands in depth-2 water at (7,8), every location WET,
        and fires its centre-torso Medium Laser at the Jenner standing in
        depth 1 at (7,7): Java's plan 5 (walked, round 1) then 4."""
        from tests.sim_validation.water_cover import compare_plans
        board, los = _board(WATER_FIXTURES["water_depth2_depth1"][0])
        res = compare_plans(water_traces["water_depth2_depth1"].steps, board, los)
        assert not res.errors, "\n".join(res.errors)
        assert res.checked >= 4 and res.submerged == res.checked, (res.checked, res.submerged)
        # the sim's plans fire what Java's underwater weapon rules forbid
        # (SIM_ONLY: the Locust's Machine Guns, the Jenner's whole loadout)
        assert dict(res.sim_only) == {"Medium Laser": 16, "SRM 4": 4, "Machine Gun": 8}, dict(res.sim_only)

    def test_coverage(self, exchanges, reports, water_traces):
        """The duels contain what the rules are about (pinned seed)."""
        # Water from the bank: hits on the mek in the water (entity 1) on the
        # partial-cover table, and Java's +1 "(water)" against it
        t = _tables(water_traces["water_from_bank"])
        assert t.get((1, "partial_cover"), 0) >= 2 and t.get((2, "normal"), 0) >= 3, t
        assert exchanges["water_from_bank"].phases >= 3
        # T-017: every declared shot's to-hit number, hits and misses, compared
        assert sum(r.declared_checked for r in exchanges.values()) >= 82
        assert sum(r.declared_misses for r in exchanges.values()) >= 33
        # leg hits that strike the water (the pond unit of deck_from_pond: water
        # cover alone; water_from_bank has none at the merged Java's dice)
        assert exchanges["deck_from_pond"].cover_leg_hits >= 3
        assert reports["water_from_bank"].counts["java_water_cover"] >= 5
        assert (reports["water_from_bank"].counts["java_cover"]
                == reports["water_from_bank"].counts["java_water_cover"])
        # the deck unit's shots at the one in the pond: the water's +1
        assert reports["deck_from_pond"].counts["java_water_cover"] >= 9
        # Same pond: +1 and the partial-cover table both ways
        t = _tables(water_traces["water_same_pond"])
        assert t.get((1, "partial_cover"), 0) >= 3 and t.get((2, "partial_cover"), 0) >= 3, t
        assert reports["water_same_pond"].counts["java_cover"] >= 10
        assert reports["water_same_pond"].counts["java_water_cover"] == 0  # the line's, once
        # Bridge deck: every hit on the deck unit (entity 1) on the normal table
        for name in ("deck_from_bank", "deck_from_pond"):
            t = _tables(water_traces[name])
            assert t.get((1, "normal"), 0) >= 5 and (1, "partial_cover") not in t, (name, t)
        assert _tables(water_traces["deck_from_pond"]).get((2, "partial_cover"), 0) >= 1
        # No line to or from a submerged unit from land
        for name in ("water_prone_bank", "water_depth2_street"):
            r = reports[name]
            assert r.counts["no_los"] >= 10 and r.counts["to_hit"] == 0, (name, r.counts)
        # Underwater combat: weapons compared, the underwater weapon rules pinned
        for name in ("water_prone_pond", "water_depth2_depth1"):
            r = reports[name]
            assert r.counts["to_hit"] >= 4 and sum(SIM_ONLY[name].values()) >= 8, (name, r.counts)


def _water_failures(name: str, trace) -> bool:
    """Whether the duel *name* fails ``TestWaterCover`` under the rules now in
    force: its exchange replay (when replayed) or its reports."""
    from tests.sim_validation.fire_exchange import validate_fire_exchange_trace
    from tests.sim_validation.water_cover import compare_reports
    board, los = _board(WATER_FIXTURES[name][0])
    if name in WATER_REPLAYED:
        errors = [e for e in validate_fire_exchange_trace(trace, board).errors if ": ^ plans " not in e]
        if errors != PLAN_CHOICE_RESIDUE.get(name, []):
            return True
    res = compare_reports(trace.steps, board, los)
    want = {**SIM_ONLY.get(name, {}), **SIM_ONLY_UNEXPLAINED.get(name, {})}
    return bool(res.errors) or dict(res.sim_only) != want


class TestOldRules:
    """Seeded-error control: the pre-merge rules (``pre_merge_rules(cover)``:
    no +1 for the depth-1 water a standing mek stands in, T-210) fail the duels
    with Java's "target has partial cover (water)" and only those."""

    def test_no_water_plus_one(self, monkeypatch, water_traces):
        from tests.sim_validation.pre_merge import pre_merge_rules
        pre_merge_rules(monkeypatch, cover=True, jump_water=False, closing=False)
        got = {n for n, tr in water_traces.items() if _water_failures(n, tr)}
        assert got == {"water_from_bank", "deck_from_pond"}, got
