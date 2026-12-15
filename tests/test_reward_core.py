"""Tests for core reward functions: damage delta, win/loss, location destruction, composite."""

import pytest

from megamek_gym.config import MegaMekConfig
from megamek_gym.reward import (
    CompositeReward, DamageDeltaReward, LocationDestructionReward,
    PotentialShapingReward, RewardFunction, TimeCostReward, WinLossReward,
    build_composite_reward, shaping_anneal_scale,
)


def _make_obs(rl_armor=20, rl_internal=10, enemy_armor=15, enemy_internal=8,
              rl_destroyed=False, enemy_destroyed=False,
              rl_retreated=False, enemy_retreated=False, terminated=False,
              rl_locations=None, enemy_locations=None):
    """Build a test observation.

    *rl_locations* / *enemy_locations* override the default single-location
    armor list with a full list of location dicts (for LocationDestructionReward
    tests).  When ``None``, a single "CT" location is generated from the scalar
    armor/internal args.
    """
    if rl_locations is None:
        rl_locations = [
            {"location": "CT", "armor": rl_armor, "armor_max": 30,
             "internal": rl_internal, "internal_max": 15,
             "rear_armor": 0, "rear_armor_max": 0},
        ]
    if enemy_locations is None:
        enemy_locations = [
            {"location": "CT", "armor": enemy_armor, "armor_max": 20,
             "internal": enemy_internal, "internal_max": 10,
             "rear_armor": 0, "rear_armor_max": 0},
        ]
    return {
        "terminated": terminated,
        "units": [
            {
                "id": 1,
                "owner": 0,
                "destroyed": rl_destroyed,
                "retreated": rl_retreated,
                "armor": rl_locations,
            },
            {
                "id": 2,
                "owner": 1,
                "destroyed": enemy_destroyed,
                "retreated": enemy_retreated,
                "armor": enemy_locations,
            },
        ],
    }


class TestDamageDeltaReward:
    def test_first_obs_returns_zero(self):
        r = DamageDeltaReward()
        r.reset()
        r.set_rl_owner(0)
        obs = _make_obs()
        assert r.compute({}, obs, False) == 0.0

    def test_damage_to_enemy(self):
        r = DamageDeltaReward(normalizer=100.0)
        r.reset()
        r.set_rl_owner(0)
        obs1 = _make_obs(enemy_armor=15)
        r.compute({}, obs1, False)  # baseline

        obs2 = _make_obs(enemy_armor=10)  # enemy lost 5 armor
        reward = r.compute(obs1, obs2, False)
        assert reward == pytest.approx(5 / 100)

    def test_damage_to_self(self):
        r = DamageDeltaReward(normalizer=100.0)
        r.reset()
        r.set_rl_owner(0)
        obs1 = _make_obs()
        r.compute({}, obs1, False)

        obs2 = _make_obs(rl_armor=15)  # RL lost 5 armor
        reward = r.compute(obs1, obs2, False)
        assert reward == pytest.approx(-5 / 100)

    def test_internal_damage_weighted_higher(self):
        """Internal structure damage is worth 2x armor damage by default."""
        r = DamageDeltaReward(normalizer=100.0)  # default internal_multiplier=2.0
        r.reset()
        r.set_rl_owner(0)
        obs1 = _make_obs(enemy_armor=15, enemy_internal=8)
        r.compute({}, obs1, False)

        # Enemy loses 3 internal structure (no armor change)
        obs2 = _make_obs(enemy_armor=15, enemy_internal=5)
        reward = r.compute(obs1, obs2, False)
        # 3 IS * 2x multiplier = 6 weighted HP lost
        assert reward == pytest.approx(6 / 100)

    def test_internal_multiplier_custom(self):
        r = DamageDeltaReward(normalizer=100.0, internal_multiplier=3.0)
        r.reset()
        r.set_rl_owner(0)
        obs1 = _make_obs(enemy_internal=8)
        r.compute({}, obs1, False)

        obs2 = _make_obs(enemy_internal=6)  # lost 2 IS
        reward = r.compute(obs1, obs2, False)
        assert reward == pytest.approx(6 / 100)  # 2 * 3.0 = 6

    def test_destroyed_location_negative_internal_clamped(self):
        """Java sends internal=-3 for destroyed locations; should be treated as 0."""
        r = DamageDeltaReward(normalizer=100.0)
        r.reset()
        r.set_rl_owner(0)
        # Enemy starts with internal=5
        obs1 = _make_obs(enemy_internal=5)
        r.compute({}, obs1, False)

        # Enemy location destroyed: internal=-3 (ARMOR_DESTROYED)
        obs2 = _make_obs(enemy_internal=-3)
        reward = r.compute(obs1, obs2, False)
        # Damage = 5 internal lost * 2x multiplier = 10
        assert reward == pytest.approx(10 / 100)

    @pytest.mark.parametrize("sentinel", [-1, -2, -3])
    def test_destroyed_location_negative_armor_clamped(self, sentinel):
        """Java writes IArmorState sentinels (ARMOR_NA -1, ARMOR_DOOMED -2,
        ARMOR_DESTROYED -3) into armor and rear armor too (Entity.destroyLocation,
        Entity.java:12495-12498): each counts as 0, not as negative HP."""
        r = DamageDeltaReward(normalizer=100.0)
        r.reset()
        r.set_rl_owner(0)
        obs1 = _make_obs(enemy_armor=4, enemy_internal=5)
        obs1["units"][1]["armor"][0]["rear_armor"] = 3
        r.compute({}, obs1, False)
        obs2 = _make_obs(enemy_armor=sentinel, enemy_internal=sentinel)
        obs2["units"][1]["armor"][0]["rear_armor"] = sentinel
        reward = r.compute(obs1, obs2, False)
        # 4 armor + 3 rear + 5 internal * 2 = 17 lost, no more
        assert reward == pytest.approx(17 / 100)

    def test_terminal_empty_units(self):
        r = DamageDeltaReward()
        r.reset()
        r.set_rl_owner(0)
        obs1 = _make_obs()
        r.compute({}, obs1, False)

        terminal = {"terminated": True, "units": []}
        assert r.compute(obs1, terminal, True) == 0.0


class TestWinLossReward:
    def test_no_reward_before_terminal(self):
        r = WinLossReward(scale=10.0)
        r.reset()
        r.set_rl_owner(0)
        obs = _make_obs()
        assert r.compute({}, obs, False) == 0.0

    def test_win(self):
        r = WinLossReward(scale=10.0)
        r.reset()
        r.set_rl_owner(0)
        obs = _make_obs(enemy_destroyed=True)
        assert r.compute({}, obs, True) == 10.0

    def test_loss(self):
        r = WinLossReward(scale=10.0)
        r.reset()
        r.set_rl_owner(0)
        obs = _make_obs(rl_destroyed=True)
        assert r.compute({}, obs, True) == -10.0

    def test_draw(self):
        r = WinLossReward()
        r.reset()
        r.set_rl_owner(0)
        obs = _make_obs(rl_destroyed=True, enemy_destroyed=True)
        assert r.compute({}, obs, True) == 0.0

    def test_terminal_empty_uses_prev(self):
        r = WinLossReward(scale=1.0)
        r.reset()
        r.set_rl_owner(0)
        prev = _make_obs(enemy_destroyed=True)
        terminal = {"terminated": True, "units": []}
        assert r.compute(prev, terminal, True) == 1.0

    def test_game_outcome_win(self):
        r = WinLossReward(scale=10.0)
        r.reset()
        r.set_rl_owner(0)
        terminal = {"terminated": True, "units": [], "game_outcome": "WIN"}
        assert r.compute({}, terminal, True) == 10.0

    def test_game_outcome_loss(self):
        r = WinLossReward(scale=10.0)
        r.reset()
        r.set_rl_owner(0)
        terminal = {"terminated": True, "units": [], "game_outcome": "LOSS"}
        assert r.compute({}, terminal, True) == -10.0

    def test_game_outcome_draw(self):
        r = WinLossReward(scale=10.0)
        r.reset()
        r.set_rl_owner(0)
        terminal = {"terminated": True, "units": [], "game_outcome": "DRAW"}
        assert r.compute({}, terminal, True) == -0.5

    def test_game_outcome_draw_no_penalty(self):
        r = WinLossReward(scale=10.0, draw_penalty=0.0)
        r.reset()
        r.set_rl_owner(0)
        terminal = {"terminated": True, "units": [], "game_outcome": "DRAW"}
        assert r.compute({}, terminal, True) == 0.0

    def test_game_outcome_draw_custom_penalty(self):
        r = WinLossReward(scale=10.0, draw_penalty=0.3)
        r.reset()
        r.set_rl_owner(0)
        terminal = {"terminated": True, "units": [], "game_outcome": "DRAW"}
        assert r.compute({}, terminal, True) == -0.3

    def test_enemy_retreated_is_win(self):
        r = WinLossReward(scale=10.0)
        r.reset()
        r.set_rl_owner(0)
        obs = _make_obs(enemy_retreated=True)
        assert r.compute({}, obs, True) == 10.0

    def test_own_retreated_is_loss(self):
        r = WinLossReward(scale=10.0)
        r.reset()
        r.set_rl_owner(0)
        obs = _make_obs(rl_retreated=True)
        assert r.compute({}, obs, True) == -10.0

    def test_both_retreated_is_draw(self):
        r = WinLossReward()
        r.reset()
        r.set_rl_owner(0)
        obs = _make_obs(rl_retreated=True, enemy_retreated=True)
        assert r.compute({}, obs, True) == 0.0


def _loc(name, armor, armor_max, internal, internal_max, rear_armor=0, rear_armor_max=0):
    """Shorthand for building a location dict."""
    return {"location": name, "armor": armor, "armor_max": armor_max,
            "internal": internal, "internal_max": internal_max,
            "rear_armor": rear_armor, "rear_armor_max": rear_armor_max}


class TestLocationDestructionReward:
    def test_first_obs_returns_zero(self):
        r = LocationDestructionReward()
        r.reset()
        r.set_rl_owner(0)
        obs = _make_obs()
        assert r.compute({}, obs, False) == 0.0

    def test_enemy_ct_destroyed(self):
        r = LocationDestructionReward()
        r.reset()
        r.set_rl_owner(0)
        obs1 = _make_obs(enemy_internal=5)
        r.compute({}, obs1, False)

        obs2 = _make_obs(enemy_internal=0)  # CT destroyed
        reward = r.compute(obs1, obs2, False)
        assert reward == pytest.approx(1.0)  # CT weight = 1.0

    def test_own_ct_destroyed(self):
        r = LocationDestructionReward()
        r.reset()
        r.set_rl_owner(0)
        obs1 = _make_obs(rl_internal=5)
        r.compute({}, obs1, False)

        obs2 = _make_obs(rl_internal=0)  # own CT destroyed
        reward = r.compute(obs1, obs2, False)
        assert reward == pytest.approx(-1.0)

    def test_arm_weighted_less_than_ct(self):
        r = LocationDestructionReward()
        r.reset()
        r.set_rl_owner(0)
        enemy_locs1 = [_loc("RA", 0, 10, 3, 5)]
        obs1 = _make_obs(enemy_locations=enemy_locs1)
        r.compute({}, obs1, False)

        enemy_locs2 = [_loc("RA", 0, 10, 0, 5)]
        obs2 = _make_obs(enemy_locations=enemy_locs2)
        reward = r.compute(obs1, obs2, False)
        assert reward == pytest.approx(0.2)  # RA weight = 0.2

    def test_no_reward_if_internal_decreases_but_not_zero(self):
        r = LocationDestructionReward()
        r.reset()
        r.set_rl_owner(0)
        obs1 = _make_obs(enemy_internal=8)
        r.compute({}, obs1, False)

        obs2 = _make_obs(enemy_internal=3)  # damaged but not destroyed
        reward = r.compute(obs1, obs2, False)
        assert reward == 0.0

    def test_terminal_empty_units(self):
        r = LocationDestructionReward()
        r.reset()
        r.set_rl_owner(0)
        obs1 = _make_obs()
        r.compute({}, obs1, False)

        terminal = {"terminated": True, "units": []}
        assert r.compute(obs1, terminal, True) == 0.0

    def test_multiple_locations_destroyed(self):
        r = LocationDestructionReward()
        r.reset()
        r.set_rl_owner(0)
        enemy_locs1 = [_loc("LA", 0, 5, 3, 5), _loc("RA", 0, 5, 2, 5)]
        obs1 = _make_obs(enemy_locations=enemy_locs1)
        r.compute({}, obs1, False)

        enemy_locs2 = [_loc("LA", 0, 5, 0, 5), _loc("RA", 0, 5, 0, 5)]
        obs2 = _make_obs(enemy_locations=enemy_locs2)
        reward = r.compute(obs1, obs2, False)
        assert reward == pytest.approx(0.4)  # LA(0.2) + RA(0.2)


class TestCompositeReward:
    def test_default_components(self):
        r = CompositeReward()
        r.reset()
        r.set_rl_owner(0)
        obs = _make_obs()
        # First call should be 0 (baseline)
        assert r.compute({}, obs, False) == 0.0

    def test_weighted_sum(self):
        dd = DamageDeltaReward(normalizer=100.0)
        wl = WinLossReward(scale=1.0)
        r = CompositeReward([(dd, 2.0), (wl, 5.0)])
        r.reset()
        r.set_rl_owner(0)

        obs1 = _make_obs(enemy_armor=15)
        r.compute({}, obs1, False)

        # Enemy lost 5 armor, terminated with enemy destroyed
        obs2 = _make_obs(enemy_armor=10, enemy_destroyed=True)
        reward = r.compute(obs1, obs2, True)
        # dd: 2.0 * 5/100 = 0.1, wl: 5.0 * 1.0 = 5.0
        assert reward == pytest.approx(5.1)

    def test_episode_totals_accumulate_and_reset(self):
        dd = DamageDeltaReward(normalizer=100.0)
        wl = WinLossReward(scale=1.0)
        r = CompositeReward([(dd, 2.0), (wl, 5.0)])
        r.reset()
        r.set_rl_owner(0)
        assert r.component_names == ["DamageDeltaReward", "WinLossReward"]
        assert r.episode_totals == {"DamageDeltaReward": 0.0, "WinLossReward": 0.0}

        obs1 = _make_obs(enemy_armor=15)
        r.compute({}, obs1, False)
        obs2 = _make_obs(enemy_armor=10)
        r.compute(obs1, obs2, False)          # dd +0.1
        obs3 = _make_obs(enemy_armor=5, enemy_destroyed=True)
        r.compute(obs2, obs3, True)           # dd +0.1, wl +5.0

        # Weighted sums, and they reproduce the episodic return
        assert r.episode_totals["DamageDeltaReward"] == pytest.approx(0.2)
        assert r.episode_totals["WinLossReward"] == pytest.approx(5.0)
        assert sum(r.episode_totals.values()) == pytest.approx(5.2)

        r.reset()
        assert r.episode_totals == {"DamageDeltaReward": 0.0, "WinLossReward": 0.0}


class _StubPotential(RewardFunction):
    """State-score stub: Φ(s) = curr_obs["phi"]. Tracks reset/owner calls."""

    def __init__(self):
        self.reset_calls = 0
        self.rl_owner = None

    def compute(self, prev_obs, curr_obs, terminated, board=None):
        return curr_obs.get("phi", 0.0)

    def reset(self):
        self.reset_calls += 1

    def set_rl_owner(self, owner_id):
        self.rl_owner = owner_id


class TestPotentialShapingReward:
    def test_emits_potential_difference(self):
        r = PotentialShapingReward(_StubPotential(), gamma=0.9)
        r.reset()
        # First step: prev_obs is the reset observation, so Φ(s0)=2.0
        reward = r.compute({"phi": 2.0}, {"phi": 3.0}, False)
        assert reward == pytest.approx(0.9 * 3.0 - 2.0)
        # Second step continues from Φ=3.0
        reward = r.compute({"phi": 3.0}, {"phi": 1.0}, False)
        assert reward == pytest.approx(0.9 * 1.0 - 3.0)

    def test_terminal_potential_is_zero(self):
        r = PotentialShapingReward(_StubPotential(), gamma=0.9)
        r.reset()
        r.compute({"phi": 2.0}, {"phi": 3.0}, False)
        reward = r.compute({"phi": 3.0}, {"phi": 5.0}, True)
        assert reward == pytest.approx(-3.0)

    def test_truncation_potential_is_zero(self):
        r = PotentialShapingReward(_StubPotential(), gamma=0.9)
        r.reset()
        r.compute({"phi": 2.0}, {"phi": 3.0}, False)
        reward = r.compute({"phi": 3.0}, {"phi": 5.0, "truncated": True}, False)
        assert reward == pytest.approx(-3.0)

    def test_episode_sum_telescopes(self):
        # With gamma=1 the episode sum must be exactly -Φ(s0): no reward for
        # holding a good position, only the net change.
        r = PotentialShapingReward(_StubPotential(), gamma=1.0)
        r.reset()
        phis = [2.0, 4.0, 4.0, 4.0, 1.0]  # long linger at Φ=4 earns nothing
        total = 0.0
        prev = {"phi": phis[0]}
        for i, phi in enumerate(phis[1:]):
            terminal = i == len(phis) - 2
            total += r.compute(prev, {"phi": phi}, terminal)
            prev = {"phi": phi}
        assert total == pytest.approx(-phis[0])

    def test_reset_clears_state_and_propagates(self):
        inner = _StubPotential()
        r = PotentialShapingReward(inner, gamma=0.9)
        r.reset()
        r.compute({"phi": 2.0}, {"phi": 3.0}, False)
        r.reset()
        assert inner.reset_calls == 2
        # After reset, Φ(prev) is re-derived from the new episode's first obs
        reward = r.compute({"phi": 5.0}, {"phi": 5.0}, False)
        assert reward == pytest.approx(0.9 * 5.0 - 5.0)

    def test_set_rl_owner_propagates(self):
        inner = _StubPotential()
        r = PotentialShapingReward(inner, gamma=0.9)
        r.set_rl_owner(7)
        assert inner.rl_owner == 7

    def test_distinct_log_name(self):
        r = PotentialShapingReward(_StubPotential(), gamma=0.9)
        assert r.name == "Potential_StubPotential"
        composite = CompositeReward([(r, 1.0)])
        assert composite.component_names == ["Potential_StubPotential"]


class TestTimeCostReward:
    def test_minus_one_every_step_including_terminal(self):
        r = TimeCostReward()
        r.reset()
        obs = _make_obs()
        assert r.compute({}, obs, False) == -1.0
        assert r.compute(obs, obs, False) == -1.0
        assert r.compute(obs, _make_obs(enemy_destroyed=True), True) == -1.0

    def test_weighted_in_composite_and_logged(self):
        r = CompositeReward([(TimeCostReward(), 0.2), (WinLossReward(), 1.0)])
        r.reset()
        r.set_rl_owner(0)
        obs = _make_obs()
        assert r.compute({}, obs, False) == pytest.approx(-0.2)
        assert r.compute(obs, obs, False) == pytest.approx(-0.2)
        assert r.episode_totals["TimeCostReward"] == pytest.approx(-0.4)
        assert r.episode_totals["WinLossReward"] == 0.0


class TestShapingScale:
    def _composite(self):
        dd = DamageDeltaReward(normalizer=100.0)
        wl = WinLossReward(scale=1.0)
        r = CompositeReward([(dd, 2.0), (TimeCostReward(), 0.5), (wl, 5.0)])
        r.reset()
        r.set_rl_owner(0)
        return r

    def test_default_scale_is_one(self):
        assert self._composite().shaping_scale == 1.0

    def test_scale_applies_to_non_terminal_components_only(self):
        r = self._composite()
        r.set_shaping_scale(0.25)
        obs1 = _make_obs(enemy_armor=15)
        r.compute({}, obs1, False)
        obs2 = _make_obs(enemy_armor=5, enemy_destroyed=True)
        # dd: 2.0*0.25 * 10/100 = 0.05, time: 0.5*0.25 * -1 = -0.125, wl: 5.0 (unscaled)
        reward = r.compute(obs1, obs2, True)
        assert reward == pytest.approx(0.05 - 0.125 + 5.0)
        # episode_totals carry the scaled weights so reward/ logs and
        # win_loss_share reflect the annealed objective
        assert r.episode_totals["DamageDeltaReward"] == pytest.approx(0.05)
        assert r.episode_totals["TimeCostReward"] == pytest.approx(-0.125 * 2)
        assert r.episode_totals["WinLossReward"] == pytest.approx(5.0)

    def test_scale_zero_leaves_only_win_loss(self):
        r = self._composite()
        r.set_shaping_scale(0.0)
        obs1 = _make_obs(enemy_armor=15)
        r.compute({}, obs1, False)
        obs2 = _make_obs(enemy_armor=5, enemy_destroyed=True)
        assert r.compute(obs1, obs2, True) == pytest.approx(5.0)

    def test_scale_survives_reset(self):
        r = self._composite()
        r.set_shaping_scale(0.5)
        r.reset()
        assert r.shaping_scale == 0.5

    def test_base_weights_are_not_mutated(self):
        r = self._composite()
        r.set_shaping_scale(0.1)
        obs = _make_obs()
        r.compute({}, obs, False)
        assert [w for _, w in r.components] == [2.0, 0.5, 5.0]


class TestShapingAnnealSchedule:
    def test_disabled_at_one(self):
        for p in (0.0, 0.5, 0.999, 1.0):
            assert shaping_anneal_scale(p, 1.0) == 1.0

    def test_linear_over_last_half(self):
        assert shaping_anneal_scale(0.0, 0.5) == 1.0
        assert shaping_anneal_scale(0.5, 0.5) == 1.0
        assert shaping_anneal_scale(0.75, 0.5) == pytest.approx(0.5)
        assert shaping_anneal_scale(0.9, 0.5) == pytest.approx(0.2)
        assert shaping_anneal_scale(1.0, 0.5) == 0.0

    def test_clamped(self):
        assert shaping_anneal_scale(1.5, 0.5) == 0.0
        assert shaping_anneal_scale(-1.0, 0.5) == 1.0

    def test_anneal_from_start(self):
        assert shaping_anneal_scale(0.0, 0.0) == 1.0
        assert shaping_anneal_scale(0.25, 0.0) == pytest.approx(0.75)


class TestBuildCompositeReward:
    @staticmethod
    def _components_by_name(composite):
        return {n: (fn, w) for n, (fn, w) in
                zip(composite.component_names, composite.components)}

    def test_win_loss_scale_scales_draw_penalty_too(self):
        cfg = MegaMekConfig(win_loss_scale=5.0, draw_penalty=0.5)
        comps = self._components_by_name(build_composite_reward(cfg))
        wl, weight = comps["WinLossReward"]
        assert wl.scale == pytest.approx(5.0)
        assert wl.draw_penalty == pytest.approx(2.5)
        assert weight == pytest.approx(1.0)

    def test_win_loss_scale_default_unchanged(self):
        cfg = MegaMekConfig()
        comps = self._components_by_name(build_composite_reward(cfg))
        wl, _ = comps["WinLossReward"]
        assert wl.scale == pytest.approx(1.0)
        assert wl.draw_penalty == pytest.approx(0.5)

    def test_win_loss_scale_must_be_positive(self):
        with pytest.raises(ValueError, match="win_loss_scale"):
            MegaMekConfig(win_loss_scale=0.0)

    def test_time_cost_omitted_by_default(self):
        for mode in ("actual", "expected"):
            cfg = MegaMekConfig(reward_mode=mode)
            comps = self._components_by_name(build_composite_reward(cfg))
            assert "TimeCostReward" not in comps
            assert list(comps)[-1] == "WinLossReward"

    def test_time_cost_adds_weighted_component(self):
        for mode in ("actual", "expected"):
            cfg = MegaMekConfig(reward_mode=mode, time_cost=0.2)
            composite = build_composite_reward(cfg)
            comps = self._components_by_name(composite)
            fn, weight = comps["TimeCostReward"]
            assert isinstance(fn, TimeCostReward)
            assert weight == pytest.approx(0.2)
            # Still a non-terminal component: subject to the shaping anneal
            assert composite.component_names[-1] == "WinLossReward"
            assert composite._is_terminal == [False] * (len(composite.components) - 1) + [True]

    def test_time_cost_must_be_non_negative(self):
        with pytest.raises(ValueError, match="time_cost"):
            MegaMekConfig(time_cost=-0.1)

    def test_cover_requires_los_switch(self):
        for mode in ("actual", "expected"):
            default = self._components_by_name(build_composite_reward(MegaMekConfig(reward_mode=mode)))
            off = self._components_by_name(build_composite_reward(
                MegaMekConfig(reward_mode=mode, cover_requires_los=False)))
            assert default["CoverReward"][0].requires_los is True
            assert off["CoverReward"][0].requires_los is False
        wrapped = self._components_by_name(build_composite_reward(
            MegaMekConfig(cover_requires_los=True, potential_shaping=True)))
        assert wrapped["PotentialCoverReward"][0].inner.requires_los is True

    def test_cover_requires_los_ignored_on_java(self):
        # The Java observation has no has_los_current: the default-on flag
        # must not zero the cover reward there.
        java = self._components_by_name(build_composite_reward(MegaMekConfig(backend="java")))
        assert java["CoverReward"][0].requires_los is False

    def test_shaping_anneal_start_range(self):
        MegaMekConfig(shaping_anneal_start=0.0)
        MegaMekConfig(shaping_anneal_start=0.5)
        MegaMekConfig(shaping_anneal_start=1.0)
        with pytest.raises(ValueError, match="shaping_anneal_start"):
            MegaMekConfig(shaping_anneal_start=1.5)
        with pytest.raises(ValueError, match="shaping_anneal_start"):
            MegaMekConfig(shaping_anneal_start=-0.1)

    def test_potential_shaping_wraps_positional_components_actual(self):
        cfg = MegaMekConfig(potential_shaping=True, gamma=0.9)
        comps = self._components_by_name(build_composite_reward(cfg))
        assert "PotentialRangeAdvantageReward" in comps
        assert "PotentialCoverReward" in comps
        assert "RangeAdvantageReward" not in comps
        assert "CoverReward" not in comps
        # Weights preserved; gamma taken from config
        assert comps["PotentialRangeAdvantageReward"][1] == pytest.approx(0.5)
        assert comps["PotentialCoverReward"][1] == pytest.approx(0.05)
        assert comps["PotentialCoverReward"][0].gamma == pytest.approx(0.9)
        # Damage-flow components stay unwrapped
        assert "DamageDeltaReward" in comps
        assert "LocationDestructionReward" in comps

    def test_potential_shaping_expected_mode_wraps_cover_only(self):
        cfg = MegaMekConfig(potential_shaping=True, reward_mode="expected")
        comps = self._components_by_name(build_composite_reward(cfg))
        assert "PotentialCoverReward" in comps
        assert "ExpectedDamageReward" in comps
        assert "PotentialExpectedDamageReward" not in comps

    def test_potential_shaping_off_by_default(self):
        cfg = MegaMekConfig()
        comps = self._components_by_name(build_composite_reward(cfg))
        assert "RangeAdvantageReward" in comps
        assert "CoverReward" in comps
        assert not any(n.startswith("Potential") for n in comps)
