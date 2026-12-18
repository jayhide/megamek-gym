"""Unit tests for the fire-control port (``firing.best_firing_plan``).

The sim-vs-Java comparison is ``tests/test_val_fire_plan.py``; these pin the
individual rules on hand-built states, without a JVM. Every expected plan below
is one Java fired in a trace of 2026-11-25
(docs/experiments/2026-11-25-fire-plan-parity.md).
"""

import pytest

from megamek_gym.sim.board import BOARD
from megamek_gym.sim.firing import (
    _criticals_and_kill,
    best_firing_plan,
    can_flip_arms,
    compute_to_hit,
    conservation_shots,
    heat_tolerance,
    java_hex_direction,
    max_torso_twist,
    resolve_firing,
    to_hit_probability,
)
from megamek_gym.sim.los import LosTable
from megamek_gym.sim.unit import UNIT_TEMPLATES, Location, Unit, cluster_hits

JR7D, LCT, URBIE = "Jenner JR7-D", "Locust LCT-1V", "UrbanMech UM-R60"
HBK, PRETA, TBT = "Hunchback HBK-4G", "Preta C-PRT-O Invictus", "Trebuchet TBT-5S"


@pytest.fixture(scope="module")
def los():
    return LosTable(BOARD)


def _unit(name, eid, x, y, facing, heat=0):
    u = Unit(template=UNIT_TEMPLATES[name], entity_id=eid, owner=eid)
    u.x, u.y, u.facing, u.heat = x, y, facing, heat
    return u


def _names(unit, plan):
    return sorted((unit.template.weapons[wi].name, unit.template.weapons[wi].location.name)
                  for wi in plan.weapons)


class TestToHitRules:

    def test_minimum_range_counts_from_the_minimum(self, los):
        """Java: (min range - distance) + 1 at or inside the minimum range. The
        Light PPC (minimum 3): +1 at 3 hexes, +3 adjacent (Java trace)."""
        lppc = UNIT_TEMPLATES[PRETA].weapons[1]
        assert lppc.name == "Light PPC" and lppc.min_range == 3
        base = {}
        for dist in (4, 3, 1):
            a = _unit(PRETA, 1, 8, 8, 0)
            t = _unit(PRETA, 2, 8, 8 - dist, 3)
            base[dist] = compute_to_hit(a, t, lppc, BOARD, los)
        terrain = {d: los.terrain_modifier(8, 8, 8, 8 - d) for d in base}
        assert base[4] - terrain[4] == 4
        assert base[3] - terrain[3] == 5
        assert base[1] - terrain[1] == 7

    @pytest.mark.parametrize("heat,mod", [(7, 0), (8, 1), (13, 2), (17, 3), (23, 3),
                                          (24, 4), (29, 4)])
    def test_heat_modifier(self, heat, mod):
        """Java Entity.getHeatFiringModifier: +1 at 8, 13, 17 and 24."""
        assert _unit(HBK, 1, 0, 0, 0, heat=heat).gunnery_modifier == mod

    def test_cluster_table_matches_java(self):
        """Java Compute.clusterHitsTable, racks 2-6, rolls 2..12."""
        java = {2: [1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2],
                4: [1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4],
                5: [1, 2, 2, 3, 3, 3, 3, 4, 4, 5, 5],
                6: [2, 2, 3, 3, 4, 4, 4, 5, 5, 6, 6]}
        for rack, row in java.items():
            assert [cluster_hits(r, rack) for r in range(2, 13)] == row, rack

    def test_odds_are_javas_table(self):
        assert [to_hit_probability(tn) for tn in (2, 7, 8, 11, 12, 13)] == pytest.approx(
            [1.0, 0.583, 0.416, 0.083, 0.0278, 0.0], abs=1e-12)

    def test_java_direction_between_two_hexsides(self):
        """Two hexes away and one column over is exactly between two directions;
        Java rounds (8,9)->(7,10) to 4 (debug log: the left-side table is used)."""
        assert java_hex_direction(8, 9, 7, 10) == 4
        assert java_hex_direction(7, 7, 7, 10) == 3
        assert java_hex_direction(7, 10, 7, 7) == 0


class TestArmFlip:

    def test_which_units_can_flip(self):
        flip = {n for n, t in UNIT_TEMPLATES.items() if t.can_flip_arms}
        assert flip == {JR7D, LCT, URBIE}
        prone = _unit(JR7D, 1, 8, 8, 0)
        prone.prone = True
        assert not can_flip_arms(prone)

    def test_every_unit_twists_one_hexside(self):
        assert {t.max_torso_twist for t in UNIT_TEMPLATES.values()} == {1}
        assert max_torso_twist(_unit(URBIE, 1, 8, 8, 0)) == 1

    def test_jenner_fires_its_arms_backwards(self, los):
        """Enemy due south of a Jenner facing north: arms flipped, the four arm
        lasers fire, the center-torso SRM cannot."""
        a = _unit(JR7D, 1, 8, 5, 0)
        t = _unit(TBT, 2, 8, 8, 0)
        plan = best_firing_plan(a, t, BOARD, los)
        assert plan.flip_arms and plan.twist == 0
        assert _names(a, plan) == [("Medium Laser", "LA")] * 2 + [("Medium Laser", "RA")] * 2

    def test_trebuchet_cannot(self, los):
        """Same geometry: a twist brings the right arm's arc onto the rear
        hex-line (120 degrees, inclusive) and nothing else."""
        a = _unit(TBT, 1, 8, 5, 0)
        t = _unit(TBT, 2, 8, 8, 0)
        plan = best_firing_plan(a, t, BOARD, los)
        assert not plan.flip_arms and plan.twist == 1
        assert _names(a, plan) == [("Medium Laser", "RA")] * 2

    def test_flipped_arms_use_the_rear_arc_only(self, los):
        a = _unit(JR7D, 1, 8, 8, 0)
        front, back = _unit(TBT, 2, 8, 5, 3), _unit(TBT, 3, 8, 11, 0)
        laser = a.template.weapons[0]
        assert compute_to_hit(a, front, laser, BOARD, los, twisted_facing=0,
                              arms_flipped=True) is None
        assert compute_to_hit(a, back, laser, BOARD, los, twisted_facing=0,
                              arms_flipped=True) is not None
        assert compute_to_hit(a, back, laser, BOARD, los, twisted_facing=0) is None
        # what the unit could do (no committed twist): either way round
        assert compute_to_hit(a, back, laser, BOARD, los) is not None
        srm = a.template.weapons[4]
        assert compute_to_hit(a, back, srm, BOARD, los) is None

    def test_hot_jenner_with_poor_shots_fires_the_srm_alone(self, los):
        """The mechanism behind the over-firing Jenner. Full plan: 15 heat, 7
        over the tolerance, worth less than the 35 that costs when the shots are
        poor (ran, medium range, moving target: 10+ to hit). The arms-flipped
        plan (the arms point away, the SRM alone) then has the higher utility
        and becomes the base of the heat-limited plan: the unit fires its SRM
        with the arms flipped, where the sim used to fire two lasers."""
        a = _unit(JR7D, 1, 8, 8, 0, heat=5)
        a.movement_type = "run"
        t = _unit(JR7D, 2, 8, 3, 3)
        t.moved_hexes, t.movement_type = 5, "run"
        assert heat_tolerance(a) == 8     # 10 - (5 + 2 run heat) + 5
        plan = best_firing_plan(a, t, BOARD, los)
        assert _names(a, plan) == [("SRM 4", "CT")]
        assert plan.flip_arms and plan.twist == 0 and plan.heat == 3

    def test_hot_jenner_with_good_shots_fires_over_the_tolerance(self, los):
        """Standing 3 hexes from a standing target the full plan is worth more
        than the overheat penalty and all five weapons fire."""
        a = _unit(JR7D, 1, 8, 8, 0, heat=7)
        t = _unit(JR7D, 2, 8, 5, 3)
        plan = best_firing_plan(a, t, BOARD, los)
        assert len(plan.weapons) >= 4 and not plan.flip_arms

    def test_flipped_arms_cannot_punch(self, los):
        import random
        a = _unit(JR7D, 1, 8, 5, 0)
        t = _unit(TBT, 2, 8, 8, 0)
        plan = best_firing_plan(a, t, BOARD, los)
        res = resolve_firing(a, t, BOARD, los, random.Random(1),
                             weapon_indices=list(plan.weapons), twist=plan.twist,
                             flip_arms=plan.flip_arms)
        assert res["arms_fired"] == {0, 1} and res["flip_arms"]
        assert len(res["hits"]) == 4


class TestPlanUnderHeat:

    def test_cold_unit_fires_everything(self, los):
        a = _unit(HBK, 1, 8, 8, 0)
        t = _unit(HBK, 2, 8, 6, 3)
        plan = best_firing_plan(a, t, BOARD, los)
        assert len(plan.weapons) == 4 and plan.heat == 14 and plan.twist == 0

    def test_hot_hunchback_keeps_the_ac20(self, los):
        """Tolerance 4 (heat 14): the AC/20 alone is 3 over and still the best
        plan; the lasers are not worth 5 a point."""
        a = _unit(HBK, 1, 8, 8, 0, heat=14)
        t = _unit(HBK, 2, 8, 6, 3)
        plan = best_firing_plan(a, t, BOARD, los)
        assert heat_tolerance(a) == 4
        assert _names(a, plan)[0] == ("AC/20", "RT")
        assert plan.heat in (7, 8)

    def test_firing_order_is_by_weapon_damage(self, los):
        """FiringPlan.sortPlan: highest weapon damage first, stable."""
        a = _unit(HBK, 1, 8, 8, 0)
        t = _unit(HBK, 2, 8, 6, 3)
        plan = best_firing_plan(a, t, BOARD, los)
        names = [a.template.weapons[wi].name for wi in plan.weapons]
        assert names == ["AC/20", "Medium Laser", "Medium Laser", "Small Laser"]
        # Java lists the left-arm laser first
        assert a.template.weapons[plan.weapons[1]].location == Location.LA

    def test_twist_only_when_strictly_better(self, los):
        """Enemy straight ahead: no twist. Enemy in the right-arm arc only: the
        untwisted plan has one arm, a twist to the right brings everything."""
        a = _unit(HBK, 1, 8, 8, 0)
        assert best_firing_plan(a, _unit(HBK, 2, 8, 6, 3), BOARD, los).twist == 0
        side = _unit(HBK, 2, 11, 8, 4)
        plan = best_firing_plan(a, side, BOARD, los)
        assert plan.twist == 1 and len(plan.weapons) >= 3

    def test_shut_down_unit_does_not_fire(self, los):
        a = _unit(HBK, 1, 8, 8, 0)
        a.shutdown = True
        assert best_firing_plan(a, _unit(HBK, 2, 8, 6, 3), BOARD, los).weapons == ()

    def test_plans_are_made_before_anything_is_resolved(self):
        """Both units' plans come from the state before the firing phase: the
        opponent's plan does not change when the RL unit's fire hits first."""
        from megamek_gym.sim.game import Game
        import random
        game = Game(rl_unit_name=HBK, opponent_unit_names=HBK, rng=random.Random(3))
        game.reset()
        rl, opp = game.rl_unit, game.opp_units[0]
        rl.x, rl.y, rl.facing = 8, 8, 0
        opp.x, opp.y, opp.facing = 8, 6, 3
        expected = best_firing_plan(opp, rl, game.board, game.los_table)
        _, opp_results = game._resolve_firing()
        fired = [h["weapon"] for h in opp_results[0]["hits"]]
        assert fired == [opp.template.weapons[wi].name for wi in expected.weapons]


class TestAmmoRules:
    """The merged Java's ammunition rules of the plan (T-339; live:
    ``tests/test_val_fire_plan.py`` shared-bin fixtures)."""

    @pytest.mark.parametrize("ammo, share", [([15, 15], 15), ([3, 0], 2), ([1, 0], 1), ([0, 0], 0)])
    def test_conservation_share_is_split_among_launchers(self, ammo, share):
        """Princess.calcAmmoConservation (Princess.java:2263-2274): the pooled
        rounds over the launchers that share them, rounded up."""
        a = _unit(TBT, 1, 8, 8, 0)
        a.ammo_remaining[:] = ammo
        srms = [i for i, w in enumerate(a.template.weapons) if w.name == "SRM 6"]
        assert len(srms) == 2
        assert [conservation_shots(a, i) for i in srms] == [share, share]
        assert conservation_shots(a, 0) is None  # a medium laser

    @pytest.mark.parametrize("ammo", [[1, 0], [0, 1]])
    def test_the_last_round_feeds_one_launcher(self, los, ammo):
        """FireControl.loadAmmo (FireControl.java:3520-3588): with one round
        left the second SRM 6 of the plan finds no bin and is dropped."""
        a, t = _unit(TBT, 1, 8, 8, 0), _unit(TBT, 2, 8, 5, 3)
        a.ammo_remaining[:] = ammo
        plan = best_firing_plan(a, t, BOARD, los)
        assert _names(a, plan) == [("Medium Laser", "LA"), ("Medium Laser", "RA"),
                                   ("Medium Laser", "RA"), ("SRM 6", "LA")]

    def test_one_round_in_each_bin_feeds_both_launchers(self, los):
        a, t = _unit(TBT, 1, 8, 8, 0), _unit(TBT, 2, 8, 5, 3)
        a.ammo_remaining[:] = [1, 1]
        assert sum(n == "SRM 6" for n, _ in _names(a, best_firing_plan(a, t, BOARD, los))) == 2

    @pytest.mark.parametrize("damage, kill", [(5.0, True), (4.9, False)])
    def test_kill_needs_the_damage_on_a_hit_to_reach_the_structure(self, damage, kill):
        """WeaponFireInfo.java:1230: ``getDamageOnHit() >= armor + internals``
        on the center torso is a kill chance, whatever the hit chance."""
        t = _unit(TBT, 2, 8, 5, 3)
        front, rear, _ = t.armor[Location.CT]
        t.armor[Location.CT] = (0, rear, 5)
        _, k = _criticals_and_kill(t, damage, 0.25, 0)
        assert (k > 0) == kill


class TestSpotInsteadOfTrivialFire:
    """Princess spots instead of a plan under 1.0 expected damage (T-340,
    Princess.java:2050-2058); the RL unit's fire never spots. The state is a
    Java firing phase of ``princess_spot_trace`` (Locust, one medium laser at
    0.83 expected damage; live: test_val_fire_plan.TestPrincessFireTurn)."""

    @staticmethod
    def _game(rl, opp):
        import random

        from megamek_gym.sim.game import Game
        g = Game(rl_unit_name=rl, opponent_unit_names=opp, rng=random.Random(1))
        g.reset()
        far, near = g.rl_unit, g.opp_units[0]
        if rl == LCT:
            far, near = near, far
        far.x, far.y, far.facing = 14, 1, 3
        near.x, near.y, near.facing = 8, 5, 1
        for u in (far, near):
            u.prone, u.heat = False, 0
            u.movement_type, u.moved_hexes = "none", 0
        near.movement_type, near.moved_hexes = "walk", 3
        return g

    @pytest.mark.parametrize("expected, spots", [(0.0, False), (0.83, True), (0.999, True), (1.0, False)])
    def test_threshold(self, expected, spots):
        from megamek_gym.sim.firing import FirePlan, spots_instead_of_firing
        weapons = (0,) if expected else ()
        assert spots_instead_of_firing(FirePlan(weapons=weapons, expected_damage=expected)) == spots

    def test_princess_spots_and_fires_nothing(self):
        g = self._game(TBT, LCT)
        locust = g.opp_units[0]
        assert best_firing_plan(locust, g.rl_unit, g.board, g.los_table).expected_damage == pytest.approx(0.83)
        _, opp_res = g._resolve_firing()
        assert not opp_res[0].get("hits") and locust.spotting
        assert g._torso_after_firing(locust, g.rl_unit) == (locust.facing, False)
        locust.clear_turn_state()
        assert not locust.spotting               # Entity.newRound

    def test_reward_melee_term_carries_the_spot(self):
        """The ExpectedDamage reward's ``opp_melee_expected`` is her physical
        attack after this firing phase (it already takes the plan's twist and
        fired arms): a spotting Princess kicks at +1 (PhysicalAttackAction.java:
        253; the spot is set in the firing phase, physical attacks come after).
        Adjacent Locust, one machine gun left, sensors hit: a 0.83 plan."""
        import random

        from megamek_gym.sim.game import Game
        from megamek_gym.sim.game_combat import _arms_that_will_fire
        from megamek_gym.sim.melee import select_best_physical
        g = Game(rl_unit_name=TBT, opponent_unit_names=LCT, rng=random.Random(1))
        g.reset()
        rl, loc = g.rl_unit, g.opp_units[0]
        loc.x, loc.y, loc.facing = 8, 8, 0
        rl.x, rl.y, rl.facing = 8, 7, 3
        for u in (rl, loc):
            u.prone, u.heat, u.movement_type, u.moved_hexes = False, 0, "walk", 3
        loc.weapon_destroyed[0] = loc.weapon_destroyed[1] = True
        loc.sensor_hits = 1
        g._fire_plans, g._spotters = {}, set()
        report = g._build_firing_report()
        assert loc.entity_id in g._spotters

        def kick(spotting):
            loc.spotting = spotting
            best = select_best_physical(
                loc, rl, None, arms_fired=_arms_that_will_fire(report["opp_weapons"][0]),
                board=g.board, secondary_facing=loc.facing, arms_flipped=False)
            return best["plain_expected_damage"]

        spotted, plain = kick(True), kick(False)
        assert spotted < plain
        assert report["opp_melee_expected"] == [spotted]

    @pytest.mark.parametrize("source", ["princess", "legal"])
    def test_scripted_opponent_fires_its_trivial_plan(self, source):
        """Only Princess spots instead of the 0.83 plan; a scripted opponent
        (``opponent_move_source = "legal"``: Java's dual-bot client, firing
        through PrincessFireProxy.computeFiringActions, PrincessFireProxy.java:
        107-133, which never spots) fires it. The switch is who controls the
        opponent, not ``opponent_aims`` (left at its default here)
        (docs/experiments/2026-12-17-dual-rl-path-term.md)."""
        g = self._game(TBT, LCT)
        g.opponent_move_source = source
        assert g.opponent_aims
        locust = g.opp_units[0]
        _, opp_res = g._resolve_firing()
        if source == "princess":
            assert not opp_res[0].get("hits") and locust.spotting
        else:
            assert opp_res[0].get("hits") and not locust.spotting
            assert not g._spotters

    @staticmethod
    def _adjacent_melee_report(source):
        import random

        from megamek_gym.sim.game import Game
        g = Game(rl_unit_name=TBT, opponent_unit_names=LCT, rng=random.Random(1))
        g.opponent_move_source = source
        g.reset()
        rl, loc = g.rl_unit, g.opp_units[0]
        loc.x, loc.y, loc.facing = 8, 8, 0
        rl.x, rl.y, rl.facing = 8, 7, 3
        for u in (rl, loc):
            u.prone, u.heat, u.movement_type, u.moved_hexes = False, 0, "walk", 3
        g._fire_plans, g._spotters = {}, set()
        return g._build_firing_report()

    def test_scripted_opponent_has_no_melee_term(self):
        """The firing report's ``opp_melee_expected`` (ExpectedDamageReward)
        is Princess's kick / punch after the firing phase; a scripted opponent
        declares none (RLBotClient.calculatePhysicalTurn returns null,
        ``Game._resolve_physical``), so its term is 0.0. Same adjacent state,
        Princess: her attack's expected damage, positive."""
        princess = self._adjacent_melee_report("princess")["opp_melee_expected"]
        assert len(princess) == 1 and princess[0] > 0
        assert self._adjacent_melee_report("legal")["opp_melee_expected"] == [0.0]

    def test_rl_unit_fires_its_trivial_plan(self):
        g = self._game(LCT, TBT)
        rl_res, _ = g._resolve_firing()
        assert rl_res.get("hits") and not g.rl_unit.spotting
