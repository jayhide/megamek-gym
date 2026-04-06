"""Tests for hit probability and ExpectedDamageReward."""

import pytest

from megamek_gym.reward import ExpectedDamageReward, hit_probability


class TestHitProbability:
    def test_tn_2_is_certain(self):
        assert hit_probability(2) == 1.0

    def test_tn_7(self):
        assert hit_probability(7) == pytest.approx(21 / 36)

    def test_tn_12(self):
        assert hit_probability(12) == pytest.approx(1 / 36)

    def test_tn_13_impossible(self):
        assert hit_probability(13) == 0.0

    def test_tn_1_clamps(self):
        assert hit_probability(1) == 1.0

    def test_tn_0_clamps(self):
        assert hit_probability(0) == 1.0


def _make_fr_obs(
    rl_weapons_fr=None, opp_weapons_fr=None,
    rl_unit_weapons=None, opp_unit_weapons=None,
    rl_owner=0, opp_owner=1,
):
    """Build observation with firing_report for testing ExpectedDamageReward."""
    return {
        "units": [
            {"id": 1, "owner": rl_owner, "weapons": rl_unit_weapons or [],
             "armor": [{"location": "CT", "armor": 20, "internal": 10,
                         "rear_armor": 0}]},
            {"id": 2, "owner": opp_owner, "weapons": opp_unit_weapons or [],
             "armor": [{"location": "CT", "armor": 20, "internal": 10,
                         "rear_armor": 0}]},
        ],
        "firing_report": {
            "rl_entity": {"owner": rl_owner},
            "opp_entity": {"owner": opp_owner},
            "rl_weapons": rl_weapons_fr or [],
            "opp_weapons": opp_weapons_fr or [],
        },
    }


class TestExpectedDamageReward:
    def _make_reward(self):
        r = ExpectedDamageReward(normalizer=20.0)
        r.reset()
        r.set_rl_owner(0)
        return r

    def test_no_firing_report_returns_zero(self):
        r = self._make_reward()
        obs = {"units": [{"id": 1, "owner": 0, "weapons": []}]}
        assert r.compute({}, obs, False) == 0.0

    def test_terminal_no_units_returns_zero(self):
        r = self._make_reward()
        obs = {"units": [], "terminated": True}
        assert r.compute({}, obs, True) == 0.0

    def test_single_weapon_hit(self):
        r = self._make_reward()
        obs = _make_fr_obs(
            rl_weapons_fr=[
                {"weapon_name": "Medium Laser", "location": 1,
                 "can_fire": True, "impossible": False, "to_hit_value": 7},
            ],
            rl_unit_weapons=[
                {"name": "Medium Laser", "location": 1, "damage": 5,
                 "destroyed": False},
            ],
        )
        reward = r.compute({}, obs, False)
        expected = 1.0 * (5 * 21 / 36 - 0) / 20.0
        assert reward == pytest.approx(expected)

    def test_symmetric_cancels(self):
        r = self._make_reward()
        weapons_fr = [
            {"weapon_name": "Medium Laser", "location": 1,
             "can_fire": True, "impossible": False, "to_hit_value": 7},
        ]
        unit_weapons = [
            {"name": "Medium Laser", "location": 1, "damage": 5,
             "destroyed": False},
        ]
        obs = _make_fr_obs(
            rl_weapons_fr=weapons_fr, opp_weapons_fr=weapons_fr,
            rl_unit_weapons=unit_weapons, opp_unit_weapons=unit_weapons,
        )
        assert r.compute({}, obs, False) == pytest.approx(0.0)

    def test_impossible_weapon_excluded(self):
        r = self._make_reward()
        obs = _make_fr_obs(
            rl_weapons_fr=[
                {"weapon_name": "Medium Laser", "location": 1,
                 "can_fire": True, "impossible": True, "to_hit_value": 13},
            ],
            rl_unit_weapons=[
                {"name": "Medium Laser", "location": 1, "damage": 5,
                 "destroyed": False},
            ],
        )
        assert r.compute({}, obs, False) == 0.0

    def test_cannot_fire_excluded(self):
        r = self._make_reward()
        obs = _make_fr_obs(
            rl_weapons_fr=[
                {"weapon_name": "Medium Laser", "location": 1,
                 "can_fire": False, "impossible": False},
            ],
            rl_unit_weapons=[
                {"name": "Medium Laser", "location": 1, "damage": 5,
                 "destroyed": False},
            ],
        )
        assert r.compute({}, obs, False) == 0.0

    def test_multiple_weapons_same_location(self):
        """Two Medium Lasers in CT, both fireable."""
        r = self._make_reward()
        obs = _make_fr_obs(
            rl_weapons_fr=[
                {"weapon_name": "Medium Laser", "location": 1,
                 "can_fire": True, "impossible": False, "to_hit_value": 7},
                {"weapon_name": "Medium Laser", "location": 1,
                 "can_fire": True, "impossible": False, "to_hit_value": 8},
            ],
            rl_unit_weapons=[
                {"name": "Medium Laser", "location": 1, "damage": 5,
                 "destroyed": False},
                {"name": "Medium Laser", "location": 1, "damage": 5,
                 "destroyed": False},
            ],
        )
        reward = r.compute({}, obs, False)
        expected = (5 * 21 / 36 + 5 * 15 / 36) / 20.0
        assert reward == pytest.approx(expected)

    def test_dual_bot_key_swap(self):
        """When firing_report rl_entity owner differs from reward's rl_owner, keys swap."""
        r = ExpectedDamageReward(normalizer=20.0)
        r.reset()
        r.set_rl_owner(1)  # RL is owner 1

        # firing_report has rl_entity.owner=0 (swapped from our perspective)
        obs = _make_fr_obs(
            rl_weapons_fr=[],  # FR's "rl" is actually opponent
            opp_weapons_fr=[   # FR's "opp" is actually RL
                {"weapon_name": "Medium Laser", "location": 1,
                 "can_fire": True, "impossible": False, "to_hit_value": 7},
            ],
            rl_unit_weapons=[],
            opp_unit_weapons=[
                {"name": "Medium Laser", "location": 1, "damage": 5,
                 "destroyed": False},
            ],
            rl_owner=0, opp_owner=1,
        )
        reward = r.compute({}, obs, False)
        # RL (owner=1) has one weapon, opponent has none -> positive reward
        expected = (5 * 21 / 36) / 20.0
        assert reward == pytest.approx(expected)

    def test_multi_opponent_sums_damage(self):
        """Two opponents each with a Medium Laser; opp expected = sum of both."""
        r = self._make_reward()
        obs = {
            "units": [
                {"id": 1, "owner": 0, "weapons": []},
                {"id": 2, "owner": 1, "weapons": [
                    {"name": "Medium Laser", "location": 1, "damage": 5, "destroyed": False},
                ]},
                {"id": 3, "owner": 1, "weapons": [
                    {"name": "Large Laser", "location": 2, "damage": 8, "destroyed": False},
                ]},
            ],
            "firing_report": {
                "rl_entity": {"entity_id": 1, "owner": 0},
                "opp_entities": [
                    {"entity_id": 2, "owner": 1},
                    {"entity_id": 3, "owner": 1},
                ],
                "rl_weapons": [],
                "opp_weapons": [
                    [{"weapon_name": "Medium Laser", "location": 1,
                      "can_fire": True, "impossible": False, "to_hit_value": 7}],
                    [{"weapon_name": "Large Laser", "location": 2,
                      "can_fire": True, "impossible": False, "to_hit_value": 8}],
                ],
            },
        }
        reward = r.compute({}, obs, False)
        opp1_exp = 5 * 21 / 36
        opp2_exp = 8 * 15 / 36
        expected = -1.0 * (opp1_exp + opp2_exp) / 20.0
        assert reward == pytest.approx(expected)

    def test_multi_opponent_one_cannot_fire(self):
        """One opponent can fire, other cannot; only active opponent counted."""
        r = self._make_reward()
        obs = {
            "units": [
                {"id": 1, "owner": 0, "weapons": []},
                {"id": 2, "owner": 1, "weapons": [
                    {"name": "Medium Laser", "location": 1, "damage": 5, "destroyed": False},
                ]},
                {"id": 3, "owner": 1, "weapons": [
                    {"name": "Large Laser", "location": 2, "damage": 8, "destroyed": False},
                ]},
            ],
            "firing_report": {
                "rl_entity": {"entity_id": 1, "owner": 0},
                "opp_entities": [
                    {"entity_id": 2, "owner": 1},
                    {"entity_id": 3, "owner": 1},
                ],
                "rl_weapons": [],
                "opp_weapons": [
                    [{"weapon_name": "Medium Laser", "location": 1,
                      "can_fire": True, "impossible": False, "to_hit_value": 7}],
                    [{"weapon_name": "Large Laser", "location": 2,
                      "can_fire": False, "impossible": False}],
                ],
            },
        }
        reward = r.compute({}, obs, False)
        expected = -1.0 * (5 * 21 / 36) / 20.0
        assert reward == pytest.approx(expected)

    def test_single_opponent_list_format(self):
        """1v1 using list-of-lists format (Python sim with num_opponents=1)."""
        r = self._make_reward()
        obs = {
            "units": [
                {"id": 1, "owner": 0, "weapons": []},
                {"id": 2, "owner": 1, "weapons": [
                    {"name": "Medium Laser", "location": 1, "damage": 5, "destroyed": False},
                ]},
            ],
            "firing_report": {
                "rl_entity": {"entity_id": 1, "owner": 0},
                "opp_entities": [{"entity_id": 2, "owner": 1}],
                "opp_entity": {"entity_id": 2, "owner": 1},
                "rl_weapons": [],
                "opp_weapons": [
                    [{"weapon_name": "Medium Laser", "location": 1,
                      "can_fire": True, "impossible": False, "to_hit_value": 7}],
                ],
            },
        }
        reward = r.compute({}, obs, False)
        expected = -1.0 * (5 * 21 / 36) / 20.0
        assert reward == pytest.approx(expected)

    def test_melee_expected_adds_to_opponent(self):
        """opp_melee_expected adds to opponent's expected damage."""
        r = self._make_reward()
        obs = _make_fr_obs()  # no weapons on either side
        obs["firing_report"]["opp_melee_expected"] = [5.0]
        reward = r.compute({}, obs, False)
        # Opponent has 5.0 melee expected, RL has 0 -> negative reward
        expected = -5.0 / 20.0
        assert reward == pytest.approx(expected)

    def test_melee_expected_missing_is_safe(self):
        """Firing report without opp_melee_expected behaves identically to before."""
        r = self._make_reward()
        obs = _make_fr_obs()
        assert "opp_melee_expected" not in obs["firing_report"]
        reward = r.compute({}, obs, False)
        assert reward == pytest.approx(0.0)

    def test_melee_combined_with_firing(self):
        """Melee expected damage combines with weapon expected damage."""
        r = self._make_reward()
        obs = _make_fr_obs(
            opp_weapons_fr=[
                {"weapon_name": "Medium Laser", "location": 1,
                 "can_fire": True, "impossible": False, "to_hit_value": 7},
            ],
            opp_unit_weapons=[
                {"name": "Medium Laser", "location": 1, "damage": 5,
                 "destroyed": False},
            ],
        )
        obs["firing_report"]["opp_melee_expected"] = [3.0]
        reward = r.compute({}, obs, False)
        firing_exp = 5 * 21 / 36
        melee_exp = 3.0
        expected = -1.0 * (firing_exp + melee_exp) / 20.0
        assert reward == pytest.approx(expected)

    def test_flat_format_still_works(self):
        """Java backend flat format (no opp_entities key) still works."""
        r = self._make_reward()
        obs = _make_fr_obs(
            opp_weapons_fr=[
                {"weapon_name": "Medium Laser", "location": 1,
                 "can_fire": True, "impossible": False, "to_hit_value": 7},
            ],
            opp_unit_weapons=[
                {"name": "Medium Laser", "location": 1, "damage": 5,
                 "destroyed": False},
            ],
        )
        reward = r.compute({}, obs, False)
        expected = -1.0 * (5 * 21 / 36) / 20.0
        assert reward == pytest.approx(expected)
