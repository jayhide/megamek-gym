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

from tests.sim_validation.fire_plan import (
    FIRE_PLAN_FIXTURES, PLAN_RULES, needs_ammo_shots, pre_merge_fire_control,
)

# A shared-bin fixture re-fills its bins at every movement decision; the
# injection is not always in force by the firing phase, so the plan is only
# comparable on the bins Java reports at the volley.
NO_AMMO_SHOTS = ("firing_report has no ammo_shots: this Java build predates megamek branch "
                 "rl-firectl-dump (merge it into main and recompile)")


def _skip_without_ammo_shots(res, name):
    if needs_ammo_shots(name) and not res.ammo_shots:
        pytest.skip(NO_AMMO_SHOTS)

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
        _skip_without_ammo_shots(res, name)
        assert not res.errors, "\n".join(res.errors[:10])
        assert len(res.records) >= 6, f"only {len(res.records)} firing phases compared"
        bad = [f"{r.detail}\n    java {r.java}\n    sim  {r.sim}" for r in res.mismatches]
        assert not bad, f"{len(bad)} of {len(res.records)} plans differ:\n" + "\n".join(bad[:8])

    @pytest.mark.parametrize("name", list(FIRE_PLAN_FIXTURES))
    def test_firing_order_matches_java(self, results, name):
        """Weapons are fired in Java's order (FiringPlan.sortPlan)."""
        res = results[name]
        _skip_without_ammo_shots(res, name)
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

    def test_shared_bin_coverage(self, results):
        """The shared-bin fixtures reach what they are there for (T-339): a
        weapon with rounds in its bins that Java's plan leaves out (a shot
        loadAmmo dropped, or one the split conservation share rated out)."""
        shared = {n: r for n, r in results.items() if needs_ammo_shots(n)}
        if not all(r.ammo_shots for r in shared.values()):
            pytest.skip(NO_AMMO_SHOTS)
        assert any(r.ammo_left_out for res in shared.values() for r in res.records), (
            "no plan leaves out a weapon with rounds in its bins")


class TestPreMergeRulesAreCaught:
    """Seeded-error controls: the pre-merge Java's version of each fire-control
    rule the merge changed (T-212 heat tolerance; T-339 valuation on the damage
    on a hit, split conservation share, loadAmmo's dropped shots;
    ``fire_plan.PRE_MERGE_FIRE_CONTROL``), switched in alone, makes the
    fixtures' plans differ from Java's. Measured counts are in
    docs/experiments/2026-12-16-port-fire-control.md."""

    @pytest.mark.parametrize("rule", PLAN_RULES)
    def test_pre_merge_rule_differs_from_java(self, fire_plan_traces, monkeypatch, rule):
        from megamek_gym.sim.board import BOARD
        from megamek_gym.sim.los import LosTable
        from tests.sim_validation.fire_plan import trace_unit_names, validate_fire_plan_trace
        los = LosTable(BOARD)
        pre_merge_fire_control(monkeypatch, rule)
        differ = 0
        for name, trace in fire_plan_traces.items():
            res = validate_fire_plan_trace(trace.steps, trace_unit_names(trace.steps), BOARD, los)
            if needs_ammo_shots(name) and not res.ammo_shots:
                if rule in ("pooled", "load_ammo"):
                    pytest.skip(NO_AMMO_SHOTS)
                continue
            differ += len(res.mismatches)
        assert differ > 0, f"the pre-merge {rule} rule plays every fixture plan as Java"


def _has_ammo_linked(trace) -> bool:
    return any("ammo_linked" in ((s.raw_obs.get("firing_report") or {}).get("rl_entity") or {})
               for s in trace.steps)


class TestLinkedBinDoesNotDecide:
    """Princess's exact plan loads each launcher from the first bin with a
    round (``getFullFiringPlan`` plans with ``shooter.getAmmo(weapon)``,
    FireControl.java:2417-2419; ``chooseAmmo`` prefers that planned bin), not
    from the bin the weapon is linked to, which persists across rounds
    (``loadWeapon``, FireControl.java:3555). The pooled Trebuchet (one round
    per bin every round) reaches twisted plans with its two SRM 6 linked to
    different bins; a linked-bin rule (``fire_plan.linked_bin_load_ammo``)
    keeps the second launcher there and Java drops it. Needs the report's
    ``ammo_linked`` (megamek ``rl-firectl-dump``)."""

    NAME = "fire_plan_trebuchet_pooled"

    def test_coverage(self, results, fire_plan_traces):
        if not _has_ammo_linked(fire_plan_traces[self.NAME]):
            pytest.skip("firing_report has no ammo_linked: this Java build predates megamek "
                        "branch rl-firectl-dump")
        recs = results[self.NAME].records
        assert any(r.split_links and r.java[1] != 0 and r.match for r in recs), (
            "no twisted plan with the SRM 6 on different bins")

    def test_linked_bin_rule_differs_from_java(self, fire_plan_traces, monkeypatch):
        from megamek_gym.sim import firing
        from megamek_gym.sim.board import BOARD
        from megamek_gym.sim.los import LosTable
        from tests.sim_validation.fire_plan import (
            linked_bin_load_ammo,
            trace_unit_names,
            validate_fire_plan_trace,
        )
        trace = fire_plan_traces[self.NAME]
        if not _has_ammo_linked(trace):
            pytest.skip("firing_report has no ammo_linked: this Java build predates megamek "
                        "branch rl-firectl-dump")
        monkeypatch.setattr(firing, "_load_ammo", linked_bin_load_ammo)
        res = validate_fire_plan_trace(trace.steps, trace_unit_names(trace.steps),
                                       BOARD, LosTable(BOARD))
        assert any(r.split_links for r in res.mismatches), (
            "the linked-bin rule plays every pooled plan as Java")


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
        _skip_without_ammo_shots(res, name)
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

    def test_line_along_the_board_edge(self, edge_line_traces, megamek_dir):
        """Two Desert Mountain hex pairs on the north edge, where one hex of
        every split pair is off the board: partial cover from the hill beside
        the line (Java's to-hit numbers carry the +1) and a line of sight the
        taller hill blocks (Java reports none for either unit). The sim dropped
        the off-board hexes until 2026-11-25 and read the pair's other hex as
        the centre of the line or not at all: no cover, clear line."""
        from megamek_gym.sim.los import LosTable
        from tests.conftest import load_board_for_trace
        from tests.sim_validation.fire_plan import (
            EDGE_LINE_PAIRS, trace_unit_names, validate_fire_plan_trace,
        )
        from tests.sim_validation.test_los import validate_los

        board = los = None
        for name, (a, b) in EDGE_LINE_PAIRS.items():
            trace = edge_line_traces[name]
            if board is None:
                board = load_board_for_trace(trace, megamek_dir)
                los = LosTable(board)
            checks, mismatches, java_los = 0, [], set()
            for step in trace.steps:
                obs = step.raw_obs
                if obs.get("terminated") or obs.get("truncated") or not obs.get("legal_moves"):
                    continue
                owner = trace.entity_owners.get(obs.get("active_entity_id", -1), -1)
                r = validate_los(obs, los, owner)
                checks += r.total_checks
                mismatches += r.mismatches
                java_los |= {m["has_los"] for m in obs["legal_moves"]
                             if (m["dest_x"], m["dest_y"]) in (a, b) and "has_los" in m}
            assert checks >= 100 and not mismatches, f"{name}: {mismatches[:6]}"
            res = validate_fire_plan_trace(trace.steps, trace_unit_names(trace.steps), board, los)
            assert not res.tn_errors, f"{name}:\n" + "\n".join(res.tn_errors[:6])
            if name == "edge_line_cover":
                assert java_los == {True} and res.tn_compared >= 8, (java_los, res.tn_compared)
                assert los.has_partial_cover(*a, *b) and los.has_partial_cover(*b, *a)
            else:
                assert java_los == {False}, java_los
                assert not los.has_los(*a, *b) and not los.has_los(*b, *a)



class TestPrincessFireTurn:
    """The real Princess's firing turn (single-bot): the weapons she sends or,
    when her plan's expected damage is under 1.0, a spot action instead
    (T-340; ``firing.spots_instead_of_firing``, Princess.java:2050-2058). Her
    attack vector is ``roll_log.fire_actions`` (megamek ``rl-firectl-dump``)."""

    NO_FIRE_ACTIONS = ("roll_log has no fire_actions: this Java build predates megamek "
                       "branch rl-firectl-dump (merge it into main and recompile)")

    @pytest.fixture(scope="class")
    def spot_result(self, princess_spot_trace):
        from megamek_gym.sim.board import BOARD
        from megamek_gym.sim.los import LosTable
        from tests.sim_validation.fire_plan import trace_unit_names, validate_princess_fire_trace
        steps = princess_spot_trace.steps
        if not any("fire_actions" in (s.raw_obs.get("roll_log") or {}) for s in steps):
            pytest.skip(self.NO_FIRE_ACTIONS)
        return steps, validate_princess_fire_trace(steps, trace_unit_names(steps), BOARD,
                                                   LosTable(BOARD))

    def test_attack_vector_matches_java(self, spot_result):
        _, res = spot_result
        assert not res.errors, "\n".join(res.errors[:10])
        assert len(res.records) >= 4, f"only {len(res.records)} firing phases compared"
        bad = [f"{r.detail}\n    java {r.java}\n    sim  {r.sim}" for r in res.mismatches]
        assert not bad, f"{len(bad)} of {len(res.records)} differ:\n" + "\n".join(bad[:8])

    def test_coverage(self, spot_result):
        _, res = spot_result
        assert any(r.spot_instead_of_fire and r.java[1] for r in res.records), (
            "no spot instead of a trivial shot")
        assert any(r.java[0] for r in res.records), "no phase she fires"

    def test_firing_every_plan_differs_from_java(self, spot_result, monkeypatch):
        """Seeded-error control: the pre-merge Princess (she fires every plan)."""
        from megamek_gym.sim import firing
        from megamek_gym.sim.board import BOARD
        from megamek_gym.sim.los import LosTable
        from tests.sim_validation.fire_plan import trace_unit_names, validate_princess_fire_trace
        steps, _ = spot_result
        monkeypatch.setattr(firing, "spots_instead_of_firing", lambda plan: False)
        res = validate_princess_fire_trace(steps, trace_unit_names(steps), BOARD, LosTable(BOARD))
        assert res.mismatches, "firing every plan plays the fixture as Java"
