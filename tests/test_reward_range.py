"""Tests for range quality and range advantage reward."""

import pytest

from megamek_gym.reward import RangeAdvantageReward, range_quality


def _weapon(damage, short, medium, long, min_range=0, destroyed=False, location=1):
    return {"damage": damage, "short_range": short, "medium_range": medium,
            "long_range": long, "min_range": min_range, "destroyed": destroyed,
            "location": location}


class TestRangeQuality:
    def test_short_range(self):
        unit = {"weapons": [_weapon(5, 3, 6, 9)]}
        assert range_quality(unit, 2) == pytest.approx(1.0)

    def test_medium_range(self):
        unit = {"weapons": [_weapon(5, 3, 6, 9)]}
        assert range_quality(unit, 5) == pytest.approx(0.5)

    def test_long_range(self):
        unit = {"weapons": [_weapon(5, 3, 6, 9)]}
        assert range_quality(unit, 8) == pytest.approx(0.0)

    def test_out_of_range(self):
        unit = {"weapons": [_weapon(5, 3, 6, 9)]}
        assert range_quality(unit, 15) == pytest.approx(-0.5)

    def test_below_min_range(self):
        unit = {"weapons": [_weapon(10, 6, 12, 18, min_range=3)]}
        assert range_quality(unit, 1) == pytest.approx(-0.5)

    def test_damage_weighted_average(self):
        # Weapon A: damage=10, short=3 -> at dist 2: short -> 1.0
        # Weapon B: damage=5,  short=1, medium=2, long=3 -> at dist 2: medium -> 0.5
        # Weighted avg: (10*1.0 + 5*0.5) / 15 = 12.5/15
        unit = {"weapons": [
            _weapon(10, 3, 6, 9),   # distance 2 -> short -> 1.0
            _weapon(5, 1, 2, 3),    # distance 2 -> medium -> 0.5
        ]}
        assert range_quality(unit, 2) == pytest.approx(12.5 / 15)

    def test_all_weapons_destroyed(self):
        unit = {"weapons": [_weapon(5, 3, 6, 9, destroyed=True)]}
        assert range_quality(unit, 2) == 0.0

    def test_no_weapons(self):
        unit = {"weapons": []}
        assert range_quality(unit, 5) == 0.0

    def test_zero_damage_weapon_ignored(self):
        unit = {"weapons": [_weapon(0, 3, 6, 9), _weapon(5, 3, 6, 9)]}
        assert range_quality(unit, 2) == pytest.approx(1.0)

    def test_missile_weapon_damage_weighted(self):
        """Commando-like loadout: ML(5) + SRM4(8) + SRM6(12) = 25 total damage."""
        unit = {"weapons": [
            _weapon(5, 3, 6, 9),   # Medium Laser
            _weapon(8, 3, 6, 9),   # SRM 4 (4 * 2 dmg)
            _weapon(12, 3, 6, 9),  # SRM 6 (6 * 2 dmg)
        ]}
        # All at short range: (5*1.0 + 8*1.0 + 12*1.0) / 25 = 1.0
        assert range_quality(unit, 2) == pytest.approx(1.0)
        # All at long range: (5*0.0 + 8*0.0 + 12*0.0) / 25 = 0.0
        assert range_quality(unit, 8) == pytest.approx(0.0)


class TestRangeQualityWithFacing:
    def test_weapon_in_arc_unchanged(self):
        """CT weapon facing toward target -- same score as without facing."""
        unit = {"weapons": [_weapon(5, 3, 6, 9, location=1)]}  # CT
        # Without facing
        score_no_facing = range_quality(unit, 2)
        # With facing 0 (north), target due north at (5, 3) from (5, 5)
        score_facing = range_quality(unit, 2, target_x=5, target_y=3,
                                       unit_x=5, unit_y=5, unit_facing=0)
        assert score_no_facing == pytest.approx(1.0)
        assert score_facing == pytest.approx(1.0)

    def test_weapon_out_of_arc_penalized(self):
        """CT weapon facing away from target -- score halved."""
        unit = {"weapons": [_weapon(5, 3, 6, 9, location=1)]}  # CT
        # Facing 3 (south = 180), target is north at (5, 3) from (5, 5)
        score = range_quality(unit, 2, target_x=5, target_y=3,
                                unit_x=5, unit_y=5, unit_facing=3)
        # Normal short-range score is 1.0, halved to 0.5
        assert score == pytest.approx(0.5)

    def test_mixed_weapons_in_and_out_of_arc(self):
        """One weapon in arc (with twist), one out -- damage-weighted average.

        Facing 0 (north), target due south (bearing ~180).
        With twist-aware arcs (+/-1 hex-side = +/-60), forward arc covers up to +/-120.
        180 is still outside forward arc even with twist, but RA (loc 4) with
        twist left (-1 = facing 5) has arc covering up to 180.

        Use leg weapon (loc 6, forward arc, no twist) as the "definitely out" weapon.
        """
        unit = {"weapons": [
            _weapon(10, 3, 6, 9, location=6),  # RL -- leg, no twist, 180 is out
            _weapon(5, 3, 6, 9, location=4),   # RA -- twist right brings 180 in
        ]}
        score = range_quality(unit, 2, target_x=5, target_y=7,
                                unit_x=5, unit_y=5, unit_facing=0)
        # RL: short range 1.0 * 0.5 (out of arc, no twist), weight 10
        # RA: need to check -- facing 0, twist +1 -> facing 1 (60).
        #   RA arc at facing 1: target = (180-60)%360 = 120. RA: target<=120 -> in arc!
        # Weighted avg: (10*0.5 + 5*1.0) / 15 = 10/15 = 0.6667
        assert score == pytest.approx(10.0 / 15.0, abs=0.05)

    def test_backward_compat_no_facing(self):
        """Without facing args, behaves identically to old version."""
        unit = {"weapons": [_weapon(5, 3, 6, 9, location=1)]}
        assert range_quality(unit, 2) == pytest.approx(1.0)


def _make_range_obs(rl_x=5, rl_y=5, enemy_x=8, enemy_y=5,
                    rl_weapons=None, enemy_weapons=None,
                    rl_destroyed=False, enemy_destroyed=False,
                    rl_facing=None, enemy_facing=None,
                    terminated=False):
    """Build an observation for range advantage tests."""
    if rl_weapons is None:
        rl_weapons = [_weapon(5, 3, 6, 9)]
    if enemy_weapons is None:
        enemy_weapons = [_weapon(5, 3, 6, 9)]
    rl_unit = {"id": 1, "owner": 0, "x": rl_x, "y": rl_y,
               "destroyed": rl_destroyed, "weapons": rl_weapons,
               "armor": [{"location": "CT", "armor": 20, "armor_max": 30,
                          "internal": 10, "internal_max": 15,
                          "rear_armor": 0, "rear_armor_max": 0}]}
    enemy_unit = {"id": 2, "owner": 1, "x": enemy_x, "y": enemy_y,
                  "destroyed": enemy_destroyed, "weapons": enemy_weapons,
                  "armor": [{"location": "CT", "armor": 15, "armor_max": 20,
                             "internal": 8, "internal_max": 10,
                             "rear_armor": 0, "rear_armor_max": 0}]}
    if rl_facing is not None:
        rl_unit["facing"] = rl_facing
    if enemy_facing is not None:
        enemy_unit["facing"] = enemy_facing
    obs = {
        "terminated": terminated,
        "units": [rl_unit, enemy_unit],
    }
    return obs


class TestRangeAdvantageReward:
    def test_rl_at_good_range(self):
        """RL has short-range weapons, enemy has long-range; close distance favors RL."""
        r = RangeAdvantageReward()
        r.reset()
        r.set_rl_owner(0)
        # hex distance (0,0)->(2,0) = 2
        # RL weapon short=3: dist 2 <= 3 -> 1.0
        # Enemy weapon short=1, medium=1, long=15: dist 2 > medium(1), <= long(15) -> 0.0
        obs = _make_range_obs(
            rl_x=0, rl_y=0, enemy_x=2, enemy_y=0,
            rl_weapons=[_weapon(5, 3, 6, 9)],      # dist 2 -> short -> 1.0
            enemy_weapons=[_weapon(5, 1, 1, 15)],   # dist 2 -> long -> 0.0
        )
        reward = r.compute({}, obs, False)
        assert reward == pytest.approx(1.0)  # 1.0 - 0.0

    def test_rl_at_bad_range(self):
        """Enemy at better range -> negative reward."""
        r = RangeAdvantageReward()
        r.reset()
        r.set_rl_owner(0)
        obs = _make_range_obs(
            rl_x=0, rl_y=0, enemy_x=2, enemy_y=0,
            rl_weapons=[_weapon(5, 1, 1, 15)],   # dist 2 -> long -> 0.0
            enemy_weapons=[_weapon(5, 3, 6, 9)],  # dist 2 -> short -> 1.0
        )
        reward = r.compute({}, obs, False)
        # 0.3*0.0 + 0.7*(0.0 - 1.0) = -0.7
        assert reward == pytest.approx(-0.7)

    def test_undeployed_rl_unit(self):
        r = RangeAdvantageReward()
        r.reset()
        r.set_rl_owner(0)
        obs = _make_range_obs(rl_x=-1, rl_y=-1)
        assert r.compute({}, obs, False) == 0.0

    def test_undeployed_enemy_unit(self):
        r = RangeAdvantageReward()
        r.reset()
        r.set_rl_owner(0)
        obs = _make_range_obs(enemy_x=-1, enemy_y=-1)
        assert r.compute({}, obs, False) == 0.0

    def test_terminal_empty_units(self):
        r = RangeAdvantageReward()
        r.reset()
        r.set_rl_owner(0)
        terminal = {"terminated": True, "units": []}
        assert r.compute({}, terminal, True) == 0.0

    def test_destroyed_unit_skipped(self):
        r = RangeAdvantageReward()
        r.reset()
        r.set_rl_owner(0)
        obs = _make_range_obs(rl_destroyed=True)
        assert r.compute({}, obs, False) == 0.0

    def test_scale(self):
        r = RangeAdvantageReward(scale=2.0)
        r.reset()
        r.set_rl_owner(0)
        obs = _make_range_obs(
            rl_x=0, rl_y=0, enemy_x=2, enemy_y=0,
            rl_weapons=[_weapon(5, 3, 6, 9)],      # dist 2 -> short -> 1.0
            enemy_weapons=[_weapon(5, 1, 1, 15)],   # dist 2 -> long -> 0.0
        )
        reward = r.compute({}, obs, False)
        assert reward == pytest.approx(2.0)

    def test_mirror_matchup_facing_breaks_tie(self):
        """Mirror matchup: same weapons, same distance. Facing toward target wins."""
        r = RangeAdvantageReward()
        r.reset()
        r.set_rl_owner(0)
        weapons = [_weapon(5, 3, 6, 9, location=1)]  # CT weapon
        # RL at (5, 5) facing 0 (north), enemy at (5, 3) facing 3 (south=toward RL)
        # RL facing north, enemy is north -> RL faces toward enemy -> in arc
        # Enemy facing south, RL is south of enemy -> enemy faces toward RL -> in arc
        # Both face each other -> should still cancel (both in arc)
        # For a real tie-break: RL faces AWAY from enemy
        # RL facing 3 (south), enemy at (5, 3) is north -> RL faces away
        # Enemy facing 3 (south), RL at (5, 5) is south -> enemy faces toward RL
        obs = _make_range_obs(
            rl_x=5, rl_y=5, enemy_x=5, enemy_y=3,
            rl_weapons=weapons, enemy_weapons=weapons,
            rl_facing=3, enemy_facing=3,  # both face south
        )
        reward = r.compute({}, obs, False)
        # RL faces south, enemy is north -> RL weapons out of arc -> score * 0.5 = 0.5
        # Enemy faces south, RL is south -> enemy weapons in arc -> score = 1.0
        # 0.3*0.5 + 0.7*(0.5 - 1.0) = 0.15 - 0.35 = -0.2
        assert reward == pytest.approx(-0.2)

    def test_both_facing_each_other_absolute_bonus(self):
        """Mirror matchup with both facing each other -> absolute term gives positive reward."""
        r = RangeAdvantageReward()
        r.reset()
        r.set_rl_owner(0)
        weapons = [_weapon(5, 3, 6, 9, location=1)]  # CT weapon
        # RL at (5,5) facing 0 (north), enemy at (5,3) facing 3 (south)
        # Both face each other -> both in arc -> rl_quality=1.0, enemy_quality=1.0
        obs = _make_range_obs(
            rl_x=5, rl_y=5, enemy_x=5, enemy_y=3,
            rl_weapons=weapons, enemy_weapons=weapons,
            rl_facing=0, enemy_facing=3,
        )
        reward = r.compute({}, obs, False)
        # 0.3*1.0 + 0.7*(1.0 - 1.0) = 0.3
        assert reward == pytest.approx(0.3)

    def test_no_facing_field_gives_absolute_bonus(self):
        """Without facing, mirror matchup gets absolute bonus (no arc penalty applied)."""
        r = RangeAdvantageReward()
        r.reset()
        r.set_rl_owner(0)
        # Same weapons, same distance -> differential=0, but absolute term adds rl_quality
        obs = _make_range_obs(
            rl_x=0, rl_y=0, enemy_x=2, enemy_y=0,
            rl_weapons=[_weapon(5, 3, 6, 9)],
            enemy_weapons=[_weapon(5, 3, 6, 9)],
        )
        reward = r.compute({}, obs, False)
        # 0.3*1.0 + 0.7*0.0 = 0.3
        assert reward == pytest.approx(0.3)

    def test_mirror_out_of_range_penalty(self):
        """Mirror matchup out of range -> mild negative from absolute term."""
        r = RangeAdvantageReward()
        r.reset()
        r.set_rl_owner(0)
        # Both out of range: short=3, dist=15 -> quality=-0.5 each
        obs = _make_range_obs(
            rl_x=0, rl_y=0, enemy_x=15, enemy_y=0,
            rl_weapons=[_weapon(5, 3, 6, 9)],
            enemy_weapons=[_weapon(5, 3, 6, 9)],
        )
        reward = r.compute({}, obs, False)
        # 0.3*(-0.5) + 0.7*0.0 = -0.15
        assert reward == pytest.approx(-0.15)

    def test_mirror_in_range_positive(self):
        """Mirror matchup in range -> positive from absolute term."""
        r = RangeAdvantageReward()
        r.reset()
        r.set_rl_owner(0)
        # Both in short range: dist=2, short=3 -> quality=1.0 each
        obs = _make_range_obs(
            rl_x=0, rl_y=0, enemy_x=2, enemy_y=0,
            rl_weapons=[_weapon(5, 3, 6, 9)],
            enemy_weapons=[_weapon(5, 3, 6, 9)],
        )
        reward = r.compute({}, obs, False)
        # 0.3*1.0 + 0.7*0.0 = 0.3
        assert reward == pytest.approx(0.3)

    def test_absolute_weight_zero_is_pure_differential(self):
        """absolute_weight=0 gives old pure-differential behavior."""
        r = RangeAdvantageReward(absolute_weight=0.0)
        r.reset()
        r.set_rl_owner(0)
        obs = _make_range_obs(
            rl_x=0, rl_y=0, enemy_x=2, enemy_y=0,
            rl_weapons=[_weapon(5, 3, 6, 9)],
            enemy_weapons=[_weapon(5, 3, 6, 9)],
        )
        reward = r.compute({}, obs, False)
        assert reward == pytest.approx(0.0)

    def test_absolute_weight_one_is_pure_absolute(self):
        """absolute_weight=1.0 gives pure RL range quality."""
        r = RangeAdvantageReward(absolute_weight=1.0)
        r.reset()
        r.set_rl_owner(0)
        obs = _make_range_obs(
            rl_x=0, rl_y=0, enemy_x=2, enemy_y=0,
            rl_weapons=[_weapon(5, 3, 6, 9)],      # dist 2 -> short -> 1.0
            enemy_weapons=[_weapon(5, 1, 1, 15)],   # dist 2 -> long -> 0.0
        )
        reward = r.compute({}, obs, False)
        # Pure absolute: 1.0 * 1.0 = 1.0 (enemy quality ignored)
        assert reward == pytest.approx(1.0)

    def test_prev_round_enemy_position_used_for_reward(self):
        """When prev_round_enemy_* fields are present, use them instead of units[] enemy pos."""
        r = RangeAdvantageReward()
        r.reset()
        r.set_rl_owner(0)
        # Build obs where units[] enemy is at (15, 0) = out of range,
        # but prev_round_enemy is at (2, 0) = short range.
        obs = _make_range_obs(
            rl_x=0, rl_y=0, enemy_x=15, enemy_y=0,
            rl_weapons=[_weapon(5, 3, 6, 9)],
            enemy_weapons=[_weapon(5, 3, 6, 9)],
        )
        # Without prev_round fields: both out of range -> -0.15
        reward_without = r.compute({}, obs, False)
        assert reward_without == pytest.approx(-0.15)

        # Add prev_round fields pointing to (2, 0) = short range
        # Use facing=-1 so it falls back to enemy_unit facing (None -> no arc check)
        obs["prev_round_enemy_x"] = 2
        obs["prev_round_enemy_y"] = 0
        obs["prev_round_enemy_facing"] = -1
        reward_with = r.compute({}, obs, False)
        # dist=2 -> both short range, no facing -> 0.3*1.0 + 0.7*0.0 = 0.3
        assert reward_with == pytest.approx(0.3)

    def test_prev_round_enemy_position_negative_means_unavailable(self):
        """prev_round_enemy_x == -1 means no data; fall back to units[] position."""
        r = RangeAdvantageReward()
        r.reset()
        r.set_rl_owner(0)
        obs = _make_range_obs(
            rl_x=0, rl_y=0, enemy_x=2, enemy_y=0,
            rl_weapons=[_weapon(5, 3, 6, 9)],
            enemy_weapons=[_weapon(5, 3, 6, 9)],
        )
        obs["prev_round_enemy_x"] = -1
        obs["prev_round_enemy_y"] = -1
        obs["prev_round_enemy_facing"] = -1
        reward = r.compute({}, obs, False)
        # Falls back to units[] enemy at (2, 0) -> short range -> 0.3
        assert reward == pytest.approx(0.3)

    def test_prev_round_enemy_matches_by_entity_id(self):
        """With 2 enemies, prev_round_enemy must match by entity_id, not index.

        Regression: previously took index 0 assuming it was the closest enemy,
        but prev_round_enemy lists are in creation order (entity_id 2, 3, ...),
        not sorted by distance.
        """
        r = RangeAdvantageReward()
        r.reset()
        r.set_rl_owner(0)
        # RL at (0,0), enemy_far (id=2) at (10,10), enemy_close (id=3) at (2,0)
        # Closest alive enemy = id=3 at (2,0)
        obs = {
            "terminated": False,
            "units": [
                {"id": 1, "owner": 0, "x": 0, "y": 0, "destroyed": False,
                 "weapons": [_weapon(5, 3, 6, 9)],
                 "armor": [{"location": "CT", "armor": 20, "armor_max": 30,
                            "internal": 10, "internal_max": 15,
                            "rear_armor": 0, "rear_armor_max": 0}]},
                {"id": 2, "owner": 1, "x": 10, "y": 10, "destroyed": False,
                 "weapons": [_weapon(5, 3, 6, 9)],
                 "armor": [{"location": "CT", "armor": 15, "armor_max": 20,
                            "internal": 8, "internal_max": 10,
                            "rear_armor": 0, "rear_armor_max": 0}]},
                {"id": 3, "owner": 1, "x": 2, "y": 0, "destroyed": False,
                 "weapons": [_weapon(5, 3, 6, 9)],
                 "armor": [{"location": "CT", "armor": 15, "armor_max": 20,
                            "internal": 8, "internal_max": 10,
                            "rear_armor": 0, "rear_armor_max": 0}]},
            ],
            # Creation order: id=2 at index 0, id=3 at index 1
            # The far enemy's prev pos is at index 0, close enemy at index 1
            "prev_round_enemy_x": [10, 2],
            "prev_round_enemy_y": [10, 0],
            "prev_round_enemy_facing": [0, 0],
            "prev_round_enemy_id": [2, 3],
        }
        reward = r.compute({}, obs, False)
        # Closest enemy is id=3 at (2,0). Should use prev_round_enemy index 1
        # (where id=3 is), getting pos (2,0). Dist=2 -> short range -> 0.3
        assert reward == pytest.approx(0.3)

        # Now test what happens if we swap the prev positions:
        # If the bug existed (taking index 0), it would use (10,10) instead
        obs2 = {**obs}
        obs2["prev_round_enemy_x"] = [8, 2]  # far enemy moved to (8,10)
        obs2["prev_round_enemy_y"] = [10, 0]
        reward2 = r.compute({}, obs2, False)
        # Should still use id=3's prev pos at index 1 -> (2,0), dist=2 -> 0.3
        assert reward2 == pytest.approx(0.3)

    def test_prev_round_enemy_falls_back_without_id(self):
        """Without prev_round_enemy_id, falls back to first valid entry."""
        r = RangeAdvantageReward()
        r.reset()
        r.set_rl_owner(0)
        obs = _make_range_obs(
            rl_x=0, rl_y=0, enemy_x=2, enemy_y=0,
            rl_weapons=[_weapon(5, 3, 6, 9)],
            enemy_weapons=[_weapon(5, 3, 6, 9)],
        )
        obs["prev_round_enemy_x"] = [2]
        obs["prev_round_enemy_y"] = [0]
        obs["prev_round_enemy_facing"] = [0]
        # No prev_round_enemy_id field
        reward = r.compute({}, obs, False)
        assert reward == pytest.approx(0.3)
