"""Fire control parity: the plan the sim fires must be the plan Java fires.

Per firing phase and unit: the target, the torso twist, the arm flip and the set
of weapons Princess's fire control sends in Java (``firing_report.fire_plan``,
read from the action vector) against ``firing.best_firing_plan`` on the same
state, plus the firing order. Eight dual-bot games cover every sim unit as the
shooter, held hot by heat re-injection, with the enemy in front, to the side and
behind (torso twists; arm flips for the Jenner, Locust and UrbanMech), damaged
targets, a destroyed weapon and nearly dry bins. See
``tests/sim_validation/fire_plan.py`` and
``docs/experiments/2026-11-25-fire-plan-parity.md``.

Usage:
    poetry run pytest -m validation --megamek-dir ../megamek -n0 tests/test_val_fire_plan.py -v
    poetry run pytest -m validation --megamek-dir ../megamek -n0 tests/test_val_fire_plan.py --rng-seed 3

The games roll dice, but the seeds are pinned (dual-bot games replay exactly;
``--rng-seed N`` plays other games) and every assertion compares the sim with
Java on the state Java reports, so the tests are ``validation``.
"""

import pytest

from tests.sim_validation.fire_plan import FIRE_PLAN_FIXTURES

pytestmark = pytest.mark.validation


@pytest.fixture(scope="module")
def results(fire_plan_traces):
    from megamek_gym.sim.board import BOARD
    from megamek_gym.sim.los import LosTable
    from tests.sim_validation.fire_plan import trace_unit_names, validate_fire_plan_trace
    los = LosTable(BOARD)
    out = {}
    for name, trace in fire_plan_traces.items():
        out[name] = validate_fire_plan_trace(
            trace.steps, trace_unit_names(trace.steps), BOARD, los)
        print(f"\n{name}: {out[name].summary()}")
    return out


class TestFirePlanParity:

    @pytest.mark.parametrize("name", list(FIRE_PLAN_FIXTURES))
    def test_plan_matches_java(self, results, name):
        """Target, twist, arm flip and weapon set equal Java's in every phase;
        so do the weapon-list order, heat capacity and the can-twist / can-flip
        flags the plan is built from."""
        res = results[name]
        assert not res.errors, "\n".join(res.errors[:10])
        assert len(res.records) >= 6, f"only {len(res.records)} firing phases compared"
        bad = [f"{r.detail}\n    java {r.java}\n    sim  {r.sim}" for r in res.mismatches]
        assert not bad, f"{len(bad)} of {len(res.records)} plans differ:\n" + "\n".join(bad[:8])

    @pytest.mark.parametrize("name", list(FIRE_PLAN_FIXTURES))
    def test_firing_order_matches_java(self, results, name):
        """Weapons are fired in Java's order (FiringPlan.sortPlan)."""
        res = results[name]
        bad = [f"{r.detail}\n    java {r.java_order}\n    sim  {r.sim_order}"
               for r in res.records if r.match and r.java_order != r.sim_order]
        assert not bad, "\n".join(bad[:8])

    def test_coverage(self, results):
        """The fixtures exercise what they are there for: heat-limited plans for
        every unit but the UrbanMech, torso twists, arm flips for the three units that can flip,
        the enemy outside every forward arc, and phases where nothing is fired."""
        recs = [r for res in results.values() for r in res.records]
        by_unit: dict[str, list] = {}
        for r in recs:
            by_unit.setdefault(r.unit, []).append(r)
        assert len(by_unit) == 6, sorted(by_unit)
        for unit, rs in by_unit.items():
            # The UrbanMech's two weapons build 4 heat: a heat-limited plan needs
            # it at heat 13+ within 3 hexes, which the fixture game does not
            # reach (32 such phases in the 2026-11-25 measurement set, all equal).
            if unit == "UrbanMech UM-R60":
                continue
            assert any(r.heat_stressed and r.java[3] for r in rs), f"{unit}: no heat-limited plan"
        flippers = {r.unit for r in recs if r.java[2]}
        assert flippers == {"Jenner JR7-D", "Locust LCT-1V", "UrbanMech UM-R60"}, flippers
        assert any(r.java[1] == 1 for r in recs) and any(r.java[1] == -1 for r in recs)
        assert any(r.rear and r.java[3] for r in recs), "no shot at an enemy behind the unit"
        assert any(not r.java[3] for r in recs), "no phase without fire"


class TestToHitNumbers:
    """Per-weapon to-hit numbers of every reported firing phase, exact.

    Java's ``firing_report.rl_weapons`` carries the to-hit number of each weapon
    it could shoot with; the random-walk games reach hex pairs (and woods /
    elevation combinations) the scripted to-hit fixtures of
    ``test_val_combat.py`` do not.
    """

    @pytest.mark.parametrize("name", list(FIRE_PLAN_FIXTURES))
    def test_to_hit_matches_java(self, results, name):
        res = results[name]
        assert res.tn_compared >= 10, f"only {res.tn_compared} to-hit numbers compared"
        assert not res.tn_errors, (f"{len(res.tn_errors)} of {res.tn_compared} differ:\n"
                                   + "\n".join(res.tn_errors[:8]))

    def test_woods_on_a_line_to_a_higher_target(self, uphill_woods_traces):
        """Three Woodland hex pairs whose line runs along hex boundaries through
        woods to a higher target: both directions equal Java's. The sim counted
        the hex behind the first split pair as adjacent to the attacker and gave
        the uphill shot +1 too many until 2026-11-25."""
        from megamek_gym.sim.board import BOARD
        from megamek_gym.sim.los import LosTable
        from tests.sim_validation.fire_plan import (
            UPHILL_WOODS_PAIRS, trace_unit_names, validate_fire_plan_trace,
        )
        los = LosTable(BOARD)
        expected_uphill = {"uphill_woods_a": 0, "uphill_woods_b": 2, "uphill_woods_c": 2}
        for name, (low, high) in UPHILL_WOODS_PAIRS.items():
            trace = uphill_woods_traces[name]
            res = validate_fire_plan_trace(trace.steps, trace_unit_names(trace.steps), BOARD, los)
            assert res.tn_compared >= 8, f"{name}: only {res.tn_compared} to-hit numbers compared"
            assert not res.tn_errors, f"{name}:\n" + "\n".join(res.tn_errors[:6])
            assert los.terrain_modifier(*low, *high) == expected_uphill[name], name

