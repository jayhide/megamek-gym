"""Armor a hit overflowed: Java's ARMOR_DESTROYED (-3), read by Princess only
(no JVM).

Java (TWDamageManager.java): the armor block runs only while the location has
armor (``getArmor(hit) > 0``, :3342); a hit no larger than the armor leaves
the rest, 0 when exactly used up (:3492-3507); a larger one writes
``IArmorState.ARMOR_DESTROYED`` (-3) as the armor of the still-live location
(:3548-3561), front or rear, as the hit side. Princess reads that value
unclamped in her facing bias (FacingDiffCalculator.java:179-195, front armor
of the side locations) and in her aimed-shot threshold (Princess.java:
1099-1103, armor + structure of the aimed location). Every other Princess
reader clamps it or tests ``> 0`` / ``< 1``: the morale head ratio and armor
share (Mek.java:6162-6260, ``getTotalArmor`` counts positive values only,
Entity.java:4052-4062), her hazard's bare locations (BasicPathRanker.java:
1711), the aimed-shot ranking (Princess.java:1837-1839), the physical and
weapon expected damage (PhysicalInfo.java:259-262, WeaponFireInfo.java:994).

The sim keeps the armor at 0 and a flag (``Unit.armor_overshot``), which only
Princess's view of a unit (``princess_physical.princess_view``) and the aimed
threshold read: the agent's observation and the rewards are those of armor 0.
"""

from __future__ import annotations

import copy

import numpy as np
import pytest

from megamek_gym.sim import firing, princess
from megamek_gym.sim.firing import aimed_shot_location, apply_damage, declare_fire
from megamek_gym.sim.game import Game
from megamek_gym.sim.princess_physical import princess_view
from megamek_gym.sim.replay_rng import ReplayRng
from megamek_gym.sim.unit import UNIT_TEMPLATES, Location, Unit
from tests.sim_validation.reconstruct import reconstruct_unit

TBT = "Trebuchet TBT-5S"
SIDES = ("LA", "LL", "LT", "RA", "RL", "RT")


def _unit(name=TBT):
    return Unit(UNIT_TEMPLATES[name], entity_id=1, owner=0)


class TestDamageSetsTheFlag:
    def test_overshoot_sets_it_exact_does_not(self):
        u = _unit()
        armor = u.armor[Location.LA][0]
        apply_damage(u, Location.LA, armor, rng=ReplayRng([]))
        assert u.armor[Location.LA][0] == 0 and u.armor_overshot[Location.LA] == [False, False]
        # armor already 0: the armor block does not run (:3342), no -3
        apply_damage(u, Location.LA, 1, rng=ReplayRng([1, 1]))
        assert u.armor_overshot[Location.LA] == [False, False]
        u = _unit()
        apply_damage(u, Location.LA, armor + 1, rng=ReplayRng([1, 1]))
        assert u.armor[Location.LA][0] == 0 and u.armor_overshot[Location.LA] == [True, False]
        assert u.armor[Location.LA][2] == UNIT_TEMPLATES[TBT].armor[Location.LA][2] - 1
        # a later hit keeps it (Java's -3 is not > 0)
        apply_damage(u, Location.LA, 1, rng=ReplayRng([1, 1]))
        assert u.armor_overshot[Location.LA] == [True, False]

    def test_rear_hit_sets_the_rear_flag(self):
        u = _unit()
        rear = u.armor[Location.LT][1]
        apply_damage(u, Location.LT, rear + 1, rear=True, rng=ReplayRng([1, 1]))
        assert u.armor_overshot[Location.LT] == [False, True] and u.armor[Location.LT][0] > 0

    def test_destroyed_location_clears_it(self):
        u = _unit()
        apply_damage(u, Location.LA, 100, rng=ReplayRng([1, 1] * 10))
        assert u.loc_destroyed[Location.LA] and u.armor_overshot[Location.LA] == [False, False]

    def test_clone_and_reset(self):
        u = _unit()
        apply_damage(u, Location.RA, u.armor[Location.RA][0] + 1, rng=ReplayRng([1, 1]))
        assert copy.deepcopy(u).armor_overshot[Location.RA] == [True, False]
        u.reset_state()
        assert u.armor_overshot[Location.RA] == [False, False]


def _java_states():
    from tests.sim_validation.corpus import load_fixture, unit_name
    for st in load_fixture()["states"]:
        for d in st["units"]:
            yield st, d, unit_name(d)


class TestFacingBiasOnJavaStates:
    def test_bias_is_javas(self):
        """Every unit of the stored Java corpus states with a live side
        location at -3: the sim unit rebuilt from it (armor 0 + flag) gets the
        bias Java's own values give; with the armor 0 alone (the sim before the flag)
        146 of them get another (1,575 and 171 on the ce1c938d5f slice)."""
        n = differ_without = 0
        bad = []
        for st, d, name in _java_states():
            if not any(a["location"] in SIDES and a.get("internal", 0) > 0 and a.get("armor") == -3
                       for a in d["armor"]):
                continue
            n += 1
            u = reconstruct_unit(d, name)
            java = princess._armor_bias(d)
            if princess._armor_bias(princess_view(u)) != java:
                bad.append((st["g"], st["i"], d["id"]))
            differ_without += princess._armor_bias(u.to_obs_dict()) != java
        assert not bad, bad[:10]
        assert (n, differ_without) == (1434, 146)


class TestNotInTheObservationOrReward:
    def _env(self):
        from megamek_gym.sim.env import MegaMekSimEnv
        env = MegaMekSimEnv()
        env.reset(seed=3)
        return env

    def test_observation_and_reward_ignore_it(self):
        env = self._env()
        game = env._game
        for u in (game.rl_unit, *game.opp_units):
            for loc in (Location.LA, Location.RT):
                u.armor[loc][0] = 0
        obs0 = game._build_observation()
        flat0 = env._flatten(copy.deepcopy(obs0))
        view0 = env._reward_view(obs0)
        for u in (game.rl_unit, *game.opp_units):
            for loc in (Location.LA, Location.RT):
                u.armor_overshot[loc] = [True, True]
        obs1 = game._build_observation()
        assert obs1 == obs0
        assert "armor_overshot" not in game.rl_unit.to_obs_dict()
        assert np.array_equal(env._flatten(copy.deepcopy(obs1)), flat0)
        view1 = env._reward_view(obs1)
        assert view1 == view0
        prev = copy.deepcopy(view0)
        env._reward_fn.reset()
        r0 = env._reward_fn.compute(prev, view0, False, board=game.board)
        env._reward_fn.reset()
        r1 = env._reward_fn.compute(prev, view1, False, board=game.board)
        assert r0 == r1

    def test_princess_view_carries_it(self):
        u = _unit()
        u.armor[Location.LA][0] = 0
        u.armor_overshot[Location.LA] = [True, False]
        view = princess_view(u)
        assert view["armor_overshot"] == ["LA"]
        # beyond the observation: the arms, clubs and locations lost her
        # physical terms read (``princess_physical.arm_state``, T-213)
        # and the hold credit's heat profile (``princess_hold``, T-331): the
        # unit's gunnery, heat capacities and each weapon's heat / rack;
        # the water hazard's base piloting target (``princess_hazard``, T-334)
        extra = {"armor_overshot", "arms", "clubs", "loc_bad",
                 "gunnery", "heat_capacity", "water_bonus_1", "water_bonus_deep", "piloting_target"}
        assert set(view) - set(u.to_obs_dict()) == extra
        profile = {"heat", "cluster_size", "per_missile"}
        rest = {k: v for k, v in view.items() if k not in extra}
        rest["weapons"] = [{k: v for k, v in w.items() if k not in profile} for w in rest["weapons"]]
        assert rest == u.to_obs_dict()
        # the bias: left = -3 + LL + LT against the right side's
        left = -3 + sum(u.armor[loc][0] for loc in (Location.LL, Location.LT))
        right = sum(u.armor[loc][0] for loc in (Location.RA, Location.RL, Location.RT))
        assert princess._armor_bias(view) == (1 if left > right else -1 if right > left else 0)


class TestAimedShotThreshold:
    @pytest.mark.parametrize("overshot", [False, True])
    def test_threshold_reads_minus_three(self, overshot, monkeypatch):
        """Princess.java:1102: ``getArmor(aim, rear) + getInternal(aim)``,
        unclamped. A shot at TN 13 is aimed only when its damage reaches the
        threshold (+1 to the maximum TN, setAttackAsAimedOrCalled): a medium
        laser (5) against 0 armor and 7 structure reaches -3 + 7, not 0 + 7."""
        game = Game(rl_unit_name=TBT, opponent_unit_names=TBT, rl_start=(8, 8),
                    opp_starts=((8, 11),))
        game.reset(seed=2)
        shooter, target = game.opp_unit, game.rl_unit
        # face to face: the front table (T-880 deploys the RL unit on the
        # centre hex facing north-west)
        shooter.x, shooter.y, shooter.facing = 8, 11, 0
        target.facing = 3
        target.shutdown = True
        loc = aimed_shot_location(target, [shooter.template.weapons[0]], False)
        target.armor[loc][0] = 0
        target.armor[loc][2] = 7
        target.armor_overshot[loc][0] = overshot
        assert aimed_shot_location(target, [shooter.template.weapons[0]], False) == loc
        monkeypatch.setattr(firing, "compute_to_hit", lambda *a, **k: 13)
        v = declare_fire(shooter, target, game.board, game.los_table, ReplayRng([3, 3] * 5),
                         weapon_indices=[0], twist=0, aim=True)
        assert v.side == "front" and shooter.template.weapons[0].name == "Medium Laser"
        assert [s.aimed_loc for s in v.shots] == [loc if overshot else None]
