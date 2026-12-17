"""Hull breach: the rule from Java's source, case by case (no JVM).

Java: ``TWGameManager.doSetLocationsExposure`` (TWGameManager.java:8394-8453),
``breachCheck`` (:23320-23434), ``breachLocation`` (:23446-23561), the check
after damage (TWDamageManager.java:1149), and what reads a breached mount or
slot (``megamek_gym/sim/breach.py`` lists them).  The rule on Java's dice and
states: ``tests/test_breach_replay.py``, ``tests/test_java_corpus_breach.py``.
The classes marked *from source only* are what the stored Java games cannot
pin (``tests/test_breach_replay.py``, module text).

Entry: docs/experiments/2026-11-29-hull-breach.md.
"""
import copy
import random

import numpy as np
import pytest

from megamek_gym.sim import breach
from megamek_gym.sim.battle_value import current_bv
from megamek_gym.sim.breach import BREACHED, NORMAL, WET
from megamek_gym.sim.firing import (
    _apply_critical_choice, ams_active, apply_damage, best_firing_plan, critical_pool,
    declare_fire,
)
from megamek_gym.sim.game import Game
from megamek_gym.sim.heat import compute_water_heat_bonus
from megamek_gym.sim.melee import can_kick
from megamek_gym.sim.movement import landing_roll_needed
from megamek_gym.sim.replay_rng import ReplayRng
from megamek_gym.sim.unit import UNIT_TEMPLATES, Location, Unit

HBK, JR7D, URBIE, PRETA, TBT, LCT = ("Hunchback HBK-4G", "Jenner JR7-D", "UrbanMech UM-R60",
                                     "Preta C-PRT-O Invictus", "Trebuchet TBT-5S", "Locust LCT-1V")
from tests.sim_validation import corpus as C

L = Location
BF2 = "Map Set 6/16x17 BattleForce 2"

pytestmark = pytest.mark.skipif(
    not (C.REPO.parent / "megamek").exists() and not (C.REPO / "megamek").exists(),
    reason="the megamek board files are missing")


def _hexes():
    """BattleForce 2: a depth-1 water hex, a dry hex beside it at its level,
    a second water hex beside it, the bridge hex."""
    b = C.board_for(BF2)
    for x in range(b.width):
        for y in range(b.height):
            if b.water_depth(x, y) != 1 or b.has_bridge(x, y):
                continue
            nbs = [b.neighbor_table[x][y][d] for d in range(6)]
            nbs = [(nx, ny) for nx, ny in nbs if nx >= 0 and not b.has_bridge(nx, ny)
                   and b.elevation(nx, ny) == b.elevation(x, y) and not b.has_building(nx, ny)]
            dry = [h for h in nbs if b.water_depth(*h) == 0 and b.mp_cost_table is not None]
            wet = [h for h in nbs if b.water_depth(*h) == 1]
            if dry and wet:
                deck = next((i, j) for i in range(b.width) for j in range(b.height) if b.has_bridge(i, j))
                return (x, y), dry[0], wet[0], deck
    raise AssertionError("no such hexes")


if (C.REPO.parent / "megamek").exists() or (C.REPO / "megamek").exists():
    WATER, BANK, WATER2, DECK = _hexes()
else:
    WATER = BANK = WATER2 = DECK = (0, 0)


def _unit(name=HBK) -> Unit:
    return Unit(template=UNIT_TEMPLATES[name], entity_id=1, owner=0)


def _game(unit=HBK, rl=(8, 8), opp=(8, 11), seed=2, rl_facing=None):
    """A game after ``reset``; *rl_facing*: the RL unit turned to it and its
    legal moves listed again (the deployment facing is Java's since T-880:
    toward the board centre)."""
    game = Game(rl_unit_name=unit, opponent_unit_names=unit, rl_start=rl, opp_starts=opp,
                board=C.board_for(BF2))
    game.reset(seed=seed)
    if rl_facing is not None:
        game.rl_unit.facing = rl_facing
        game._build_observation()
    return game


def _wet(unit, *locs):
    for loc in locs or L:
        unit.loc_status[loc] = WET
    return unit


class TestExposure:
    """doSetLocationsExposure: which locations are under water."""

    def test_board_facts(self):
        b = _game().board
        assert b.water_depth(*WATER) == 1 and b.water_depth(*BANK) == 0
        assert b.on_bridge_deck(*DECK) and b.water_depth(*DECK) == 1

    def test_standing_in_depth_one_legs_only(self):
        u = _unit()
        breach.set_locations_exposure(u, 1)
        assert u.loc_status == [0, 0, 0, 0, 0, 0, WET, WET]

    def test_prone_or_deep_everything(self):
        u = _unit()
        u.prone = True
        breach.set_locations_exposure(u, 1)
        assert u.loc_status == [WET] * 8
        v = _unit()
        breach.set_locations_exposure(v, 2)
        assert v.loc_status == [WET] * 8

    def test_out_of_water_normal_and_standing_up_dries_the_torso(self):
        u = _unit()
        u.prone = True
        breach.set_locations_exposure(u, 1)
        u.prone = False
        breach.set_locations_exposure(u, 1)
        assert u.loc_status == [0, 0, 0, 0, 0, 0, WET, WET]
        breach.set_locations_exposure(u, 0)
        assert u.loc_status == [NORMAL] * 8

    def test_bridge_deck_is_dry(self):
        g = _game()
        u = g.rl_unit
        u.x, u.y = DECK
        assert g._fall_water_depth(*DECK) == 0
        breach.set_locations_exposure(u, g._fall_water_depth(u.x, u.y))
        assert u.loc_status == [NORMAL] * 8

    def test_breached_never_changes(self):
        """Entity.setLocationStatus: "can't change BREACHED status"."""
        u = _unit()
        u.armor[L.RL][0] = 0
        breach.set_locations_exposure(u, 1)
        assert u.loc_status[L.RL] == BREACHED and u.loc_status[L.LL] == WET
        breach.set_locations_exposure(u, 0)
        assert u.loc_status[L.RL] == BREACHED and u.loc_status[L.LL] == NORMAL
        breach.set_all_wet(u)
        breach.set_all_normal(u)
        assert u.loc_status[L.RL] == BREACHED

    def test_no_armor_breaches_without_dice(self):
        u = _unit()
        u.armor[L.LA][0] = 0
        u.prone = True
        breach.set_locations_exposure(u, 1)             # no rng given: none needed
        assert u.loc_breached(L.LA) and not u.loc_breached(L.RA)
        assert u.breach_log == [{"kind": "breach", "loc": "LA", "cause": "exposure"}]

    def test_torso_rear_armor_counts_limb_does_not_have_one(self):
        """getArmor(loc, true): a torso's rear armor; on a limb the front
        armor again (Mek.java:1779-1784)."""
        u = _unit()
        u.armor[L.RT][1] = 0                # rear gone, front left
        u.prone = True
        breach.set_locations_exposure(u, 1)
        assert u.loc_breached(L.RT) and u.loc_breached(L.RA)      # the arm with its torso
        assert not u.loc_breached(L.LT) and not u.loc_breached(L.RL)

    def test_order_of_the_checks(self):
        """Standing: right leg, left leg. Otherwise location by location,
        the arm of a breached side torso at once."""
        u = _unit()
        u.armor[L.LL][0] = u.armor[L.RL][0] = 0
        breach.set_locations_exposure(u, 1)
        assert [e["loc"] for e in u.breach_log] == ["RL", "LL"]
        v = _unit()
        for loc in (L.LT, L.RT, L.HD):
            v.armor[loc][0] = 0
        v.prone = True
        breach.set_locations_exposure(v, 1)
        assert [e["loc"] for e in v.breach_log] == ["HD", "RT", "RA", "LT", "LA"]

    def test_deployment_sets_it(self):
        g = _game(rl=WATER)
        assert g.rl_unit.loc_status == [0, 0, 0, 0, 0, 0, WET, WET]
        assert g.opp_units[0].loc_status == [NORMAL] * 8

    def test_reset_and_clone(self):
        g = _game(rl=WATER)
        u = g.rl_unit
        u.armor[L.RL][0] = 0
        breach.set_locations_exposure(u, 1)
        c = g.clone(seed=1)
        assert c.rl_unit.loc_status == u.loc_status and c.rl_unit.loc_status is not u.loc_status
        assert c.rl_unit.breach_log == u.breach_log and c.rl_unit.breached_sinks == u.breached_sinks
        c.rl_unit.loc_status[L.HD] = BREACHED
        c.rl_unit.breached_sinks[L.CT] = 9
        assert u.loc_status[L.HD] == NORMAL and L.CT not in u.breached_sinks
        g.reset(seed=3, rl_start=BANK)
        assert g.rl_unit.loc_status == [NORMAL] * 8 and g.rl_unit.breach_log == []
        assert g.rl_unit.breached_sinks == {} and g.rl_unit.breached_jets == {}


class TestDamagePath:
    """*From source only*: the check after damage (TWDamageManager.java:1149)
    for damage that is not a fall's. The stored Java games have no weapon or
    kick damage on a wet location (tests/test_breach_replay.py)."""

    def test_roll_ten_breaches_after_the_damage_before_the_critical_roll(self):
        u = _wet(_unit(), L.RL, L.LL)
        u.armor[L.RL][0] = 3
        # 5 damage: armor 3, structure 2 -> breach roll (4 + 6 = 10), then the
        # critical roll of the structure damage (3 + 3: none)
        rng = ReplayRng([4, 6, 3, 3])
        apply_damage(u, L.RL, 5, rng=rng)
        assert rng.remaining == 0
        assert u.armor[L.RL] == [0, 0, 10]
        # armor gone with the hit: no dice, breached ("breach by lack of armor")
        assert u.breach_log == [{"kind": "breach", "loc": "RL", "cause": "damage"}]

    def test_roll_only_while_armor_is_left(self):
        u = _wet(_unit(), L.RL, L.LL)
        rng = ReplayRng([4, 5])                         # 9: holds
        apply_damage(u, L.RL, 5, rng=rng)
        assert rng.remaining == 0 and not u.loc_breached(L.RL)
        assert u.breach_log == [{"kind": "roll", "loc": "RL", "cause": "damage", "target": 10,
                                 "roll": 9, "success": False}]
        rng = ReplayRng([5, 5])                         # 10: breached
        apply_damage(u, L.RL, 5, rng=rng)
        assert u.loc_breached(L.RL) and [e["kind"] for e in u.breach_log] == ["roll", "roll", "breach"]

    def test_no_roll_on_a_dry_location(self):
        u = _wet(_unit(), L.RL, L.LL)
        apply_damage(u, L.RT, 5, rng=ReplayRng([]))
        assert u.breach_log == []

    def test_one_check_per_location_of_a_transfer(self):
        """A hit that goes through a destroyed arm into the wet side torso:
        the torso is checked, the arm (already gone) is not."""
        u = _wet(_unit())
        u.loc_destroyed[L.RA] = True
        u.armor[L.RA] = [0, 0, 0]
        rng = ReplayRng([1, 1])
        apply_damage(u, L.RA, 5, rng=rng)
        assert rng.remaining == 0 and [e["loc"] for e in u.breach_log] == ["RT"]

    def test_through_armor_critical_rolls_after_the_breach_roll(self):
        u = _wet(_unit())
        rng = ReplayRng([3, 3, 1, 1])       # breach roll 6, then the TAC roll 2
        apply_damage(u, L.CT, 5, rng=rng, is_tac=True)
        assert rng.remaining == 0 and u.breach_log[0]["roll"] == 6

    def test_rear_hit_that_strips_the_rear_armor(self):
        u = _wet(_unit())
        rear = u.armor[L.LT][1]
        apply_damage(u, L.LT, rear, rear=True, rng=ReplayRng([]))
        assert u.loc_breached(L.LT) and u.loc_breached(L.LA)
        assert [(e["loc"], e["cause"]) for e in u.breach_log] == [("LT", "damage"), ("LA", "damage")]

    def test_location_destroyed_by_the_hit_is_breached_first(self):
        """``getInternal`` is 0, not negative, until ``destroyLocation``: the
        leg is breached (its actuators queue their rolls on a standing mek),
        then destroyed. The arm of a side torso that goes this way has just
        been blown off and is not breached."""
        u = _wet(_unit(), L.RL, L.LL)
        u.armor[L.RL] = [0, 0, 1]
        apply_damage(u, L.RL, 1, rng=ReplayRng([1, 1]))             # the critical roll
        assert u.loc_destroyed[L.RL] and u.loc_status[L.RL] == BREACHED
        assert [d for d, _ in u.pending_psrs] == [
            "hip actuator hit", "leg/foot actuator hit", "leg/foot actuator hit",
            "leg/foot actuator hit", "leg destroyed"]
        v = _wet(_unit())
        v.armor[L.RT] = [0, 3, 1]
        apply_damage(v, L.RT, 1, rng=ReplayRng([1, 1]))
        assert v.loc_destroyed[L.RT] and v.loc_destroyed[L.RA]
        assert [e["loc"] for e in v.breach_log] == ["RT"]

    def test_kick_on_a_wet_leg(self):
        """A kick's damage goes through the same function. Both meks stand
        in the same depth-1 water (a kick from the bank lands on the punch
        table: the dry upper body)."""
        from megamek_gym.sim.melee import resolve_physical_attack
        g = _game(rl=WATER, opp=WATER2)
        target, attacker = g.rl_unit, g.opp_units[0]
        assert target.loc_status[L.RL] == WET
        seen = []
        orig = breach.breach_check

        def spy(unit, loc, rng=None, from_damage=False):
            seen.append((int(loc), from_damage))
            return orig(unit, loc, rng, from_damage)
        import megamek_gym.sim.firing as firing
        firing.breach_check = spy
        try:
            for seed in range(60):
                res = resolve_physical_attack(
                    attacker, target, {"attack_type": "kick", "arm_or_leg_idx": 0},
                    random.Random(seed), board=g.board)
                if res["hit"]:
                    break
        finally:
            firing.breach_check = orig
        assert res["hit"] and res["location"] in (L.RL, L.LL)
        assert seen and seen[0] == (int(res["location"]), True)
        assert target.breach_log and target.breach_log[0]["loc"] == res["location"].name

    def test_ammunition_explosion_in_a_wet_location(self):
        """The Preta's AMS bin (CASE: the unit plays on) goes off in a wet
        left torso: the explosion's damage is checked like any other."""
        u = _wet(_unit(PRETA))
        u.ammo_remaining[0] = 1
        before = len(u.breach_log)
        # pilot: 2 hits, consciousness rolls (hit 1: 3+, hit 2: 5+), then the
        # breach roll, then the explosion's critical roll on the torso (2)
        rng = ReplayRng([6, 6, 6, 6, 6, 6, 1, 1])
        _apply_critical_choice(u, L.LT, "ammo", 0, rng, None)
        assert [e["kind"] for e in u.breach_log[before:]][:1] == ["roll"]
        assert u.breach_log[before]["loc"] == "LT"

    def test_the_breach_roll_is_made_without_a_generator(self):
        """``_apply_critical_choice`` and ``apply_damage`` take an optional
        generator; the breach roll is made all the same (Java always rolls,
        TWGameManager.java:23395), on the module generator like the other
        dice of ``firing``."""
        u = _wet(_unit(PRETA))
        u.ammo_remaining[0] = 1
        _apply_critical_choice(u, L.LT, "ammo", 0)
        rolls = [e for e in u.breach_log if e["kind"] == "roll"]
        assert len(rolls) == 1 and rolls[0]["loc"] == "LT" and 2 <= rolls[0]["roll"] <= 12
        u = _wet(_unit(HBK), L.RL)
        apply_damage(u, L.RL, 1)
        assert [e["loc"] for e in u.breach_log if e["kind"] == "roll"] == ["RL"]
        u = _wet(_unit(HBK), L.RL)
        assert breach.breach_check(u, L.RL, None, from_damage=True) in (True, False)
        assert u.breach_log[0]["kind"] == "roll"


class TestBreachedLocation:
    def test_weapons_cannot_fire_and_read_as_destroyed(self):
        g = _game(HBK, rl=(8, 8), opp=(8, 10))
        u, e = g.rl_unit, g.opp_units[0]
        breach.breach_location(_wet(u, L.RT), L.RT, "damage")     # the AC/20; the arm with it
        assert u.weapon_breached(0) and not u.weapon_destroyed[0]
        assert u.weapon_breached(2) and not u.weapon_breached(1)
        plan = best_firing_plan(u, e, g.board, g.los_table)
        assert 0 not in plan.weapons and 2 not in plan.weapons
        volley = declare_fire(u, e, g.board, g.los_table, random.Random(1))
        assert {s.weapon_index for s in volley.shots}.isdisjoint({0, 2})
        obs = u.to_obs_dict()
        # Java's record: destroyed = Mounted.isDestroyed (a breached mount is
        # not), breached = isBreached; the "cannot be used" readers take both
        # (reward.weapon_unusable)
        assert [w["destroyed"] for w in obs["weapons"]] == [False] * 4
        assert [w["breached"] for w in obs["weapons"]] == [True, False, True, False]
        from megamek_gym.reward import weapon_unusable
        assert [weapon_unusable(w, obs) for w in obs["weapons"]] == [True, False, True, False]
        assert [w["mount_destroyed"] for w in obs["weapons"]] == [False] * 4
        tel = g._build_weapon_telemetry(u, e)
        assert [t["can_fire"] for t in tel][0] is False and tel[0]["breached"] is True
        assert tel[0]["destroyed"] is False and "breached" not in tel[1]

    def test_observation_feature_reads_breached_as_destroyed(self):
        """The weapon-destroyed feature reads 1 for a breached weapon (and for
        Java's record, whose ``destroyed`` stays false for it)."""
        import numpy as np
        from megamek_gym import observation
        g = _game(HBK, rl=(8, 8), opp=(8, 10))
        u = g.rl_unit
        breach.breach_location(_wet(u, L.RT), L.RT, "damage")
        d = u.to_obs_dict()
        assert not any(w["destroyed"] for w in d["weapons"])
        # position 2, facing 6, MP 3, heat 1, status 4, armor 8 x 4
        start = 2 + 6 + 3 + 1 + 4 + observation.MAX_ARMOR_LOCATIONS * 4
        buf = np.zeros(observation.UNIT_FEATURES, dtype=np.float32)
        observation._encode_unit(buf, 0, d, 16, 17)
        assert list(buf[start:start + 4]) == [1.0, 0.0, 1.0, 0.0]

    def test_unit_dict_unchanged_without_water(self):
        """No new key in the unit record of a game without water (the game-hash
        references of the open boards)."""
        u = _unit()
        d = u.to_obs_dict()
        assert all("exposure" not in a and "breached" not in a for a in d["armor"])
        assert all("breached" not in w for w in d["weapons"])
        _wet(u, L.RL)
        d = u.to_obs_dict()
        assert [a["exposure"] for a in d["armor"]] == [0, 0, 0, 0, 0, 0, WET, 0]

    def test_breached_bin_feeds_nothing_but_still_explodes(self):
        """A Jenner's SRM 4 sits in the center torso, its bin in the right
        torso (the groundwork's remainder case)."""
        u = _wet(_unit(JR7D))
        breach.breach_location(u, L.RT, "exposure")
        assert u.bin_breached(0) and u.ammo_remaining[0] == 25
        assert not u.has_ammo_for(4) and u.shots_left_for(4) == 0 and u.weapon_inoperable(4)
        assert not u.weapon_breached(4)
        assert ("ammo", 0) in critical_pool(u, L.RT)
        u.consume_ammo(4)
        assert u.ammo_remaining[0] == 25
        # pilot: 2 hits, two consciousness rolls (12, 12), the ejection roll (12);
        # the explosion (armor skipped): the right torso's critical roll (12,
        # two slot choices), the center torso's breach roll (12: breached) and
        # its critical roll (2)
        rng = ReplayRng([6] * 6 + [6, 6, 0, 0] + [6, 6] + [1, 1])
        _apply_critical_choice(u, L.RT, "ammo", 0, rng, None)
        assert rng.remaining == 0
        assert u.destroyed and u.crew_ejected               # the pilot ejects

    def test_crippled_when_the_viable_weapons_are_breached(self):
        u = _wet(_unit(URBIE))
        assert not u.is_crippled()
        breach.breach_location(u, L.RA, "exposure")         # the AC/10
        assert u.is_crippled()

    def test_sinks_and_heat(self):
        u = _wet(_unit(TBT))                                # 18 sinks, 2 per leg and side torso
        breach.breach_location(u, L.LL, "exposure")
        assert (u.heat_capacity, u.heat_sinks_breached, u.heat_sinks_destroyed) == (16, 2, 0)
        # standing in depth 1: only the other leg's sinks are under water
        assert compute_water_heat_bonus(u, 1) == 2
        # a critical hit on one of the breached sinks: destroyed, capacity as before
        assert critical_pool(u, L.LL).count(("spent", "breached:heat_sink")) == 2
        _apply_critical_choice(u, L.LL, "spent", "breached:heat_sink")
        assert (u.heat_capacity, u.heat_sinks_breached, u.heat_sinks_destroyed) == (16, 1, 1)
        # the leg destroyed: its last breached sink is a destroyed one
        u.loc_destroyed[L.LL] = True
        from megamek_gym.sim.firing import _destroy_location
        _destroy_location(u, L.LL)
        assert (u.heat_capacity, u.heat_sinks_breached, u.heat_sinks_destroyed) == (16, 0, 2)

    def test_double_sink_slots(self):
        u = _wet(_unit(PRETA))                              # one double sink (3 slots) in the RT
        breach.breach_location(u, L.RT, "exposure")
        assert (u.heat_capacity, u.heat_sinks_breached) == (20, 1)
        assert u.spent_slots[L.RT].count("breached:heat_sink") == 3
        _apply_critical_choice(u, L.RT, "spent", "breached:heat_sink")
        assert (u.heat_capacity, u.heat_sinks_breached, u.heat_sinks_destroyed) == (20, 0, 1)
        assert u.spent_slots[L.RT].count("heat_sink") == 2

    def test_jump_jets(self):
        u = _wet(_unit(JR7D))
        breach.breach_location(u, L.LT, "exposure")
        assert u.jump_mp == 3 and u.breached_jets == {L.LT: 2}
        assert critical_pool(u, L.LT).count(("spent", "breached:jump_jet")) == 2
        _apply_critical_choice(u, L.LT, "spent", "breached:jump_jet")
        assert u.jump_mp == 3 and u.breached_jets == {L.LT: 1}

    def test_leg_is_a_hip_hit_not_a_lost_leg(self):
        """getGoodCriticalSlots counts no breached slot (Entity.java:5592-5594):
        the hip is out (walk MP halved, +2 on piloting rolls), the leg is not
        "bad" (isLocationBad, Entity.java:4190-4193: no +5, the unit can stand)."""
        u = _wet(_unit(HBK))                                # walk 4
        u.prone = True
        breach.breach_location(u, L.RL, "exposure")
        assert (u.walk_mp, u.run_mp) == (2, 3)
        assert u.legs_destroyed == 0 and not u.loc_destroyed[L.RL]
        assert u.hip_hits == [True, False] and u.leg_actuator_hits == [3, 0]
        assert u.pending_psrs == []                          # prone: canFall(true) is false
        u.prone = False
        assert u.base_piloting_target() == 5 + 2
        breach.breach_location(u, L.LL, "exposure")
        assert u.walk_mp == 0 and u.base_piloting_target() == 5 + 2 + 2
        assert landing_roll_needed(u)

    def test_standing_leg_queues_a_roll_per_actuator(self):
        u = _wet(_unit(), L.RL, L.LL)
        u.upper_leg_destroyed[0] = True                      # hit before: no roll for it
        u.leg_actuator_hits[0] = 1
        breach.breach_location(u, L.RL, "exposure")
        assert u.pending_psrs == [("hip actuator hit", 0), ("leg/foot actuator hit", 1),
                                  ("leg/foot actuator hit", 1)]
        assert u.leg_actuator_hits[0] == 3

    def test_no_kick_with_a_flooded_hip(self):
        g = _game(rl=(8, 8), opp=(8, 9), rl_facing=3)
        u, e = g.rl_unit, g.opp_units[0]
        assert can_kick(u, e, g.board)
        breach.breach_location(_wet(u), L.LL, "exposure")
        assert not can_kick(u, e, g.board)

    def test_critical_pool_keeps_its_slots(self):
        """CriticalSlot.isHittable ignores the breach flag: as many slots to
        land on as before, and a hit on a flooded hip queues its roll again."""
        u = _wet(_unit(HBK))
        for loc in (L.RL, L.RA, L.RT, L.LT):
            n = len(critical_pool(u, loc))
            breach.breach_location(u, loc, "exposure")
            assert len(critical_pool(u, loc)) == n, loc
        u.pending_psrs = []
        _apply_critical_choice(u, L.RL, "spent", "breached:hip")
        assert u.pending_psrs == [("hip actuator hit", 2)]
        assert "breached:hip" not in u.spent_slots[L.RL]

    def test_side_torso_engine_slots(self):
        """*From source only.* The Preta's light engine has two slots in each
        side torso: breached, they are engine hits (getHitCriticalSlots);
        three destroy the unit ("Did the hull breach destroy the engine?")."""
        u = _wet(_unit(PRETA))
        breach.breach_location(u, L.RT, "exposure")
        assert u.engine_hits == 2 and not u.destroyed
        breach.breach_location(u, L.LT, "exposure")
        assert u.engine_hits == 4 and u.destroyed and u.crew_ejected

    def test_center_torso(self):
        """*From source only.* destroyEntity "hull breach"; the crew abandons
        the unit (ejected pilots flee)."""
        u = _wet(_unit())
        u.armor[L.CT][1] = 0
        u.prone = True
        breach.set_locations_exposure(u, 1)
        assert u.destroyed and u.crew_ejected and not u.crew_killed

    def test_head(self):
        """*From source only.* The crew is doomed, the unit destroyed."""
        u = _wet(_unit())
        u.armor[L.HD][0] = 0
        u.prone = True
        breach.set_locations_exposure(u, 1)
        assert u.destroyed and u.crew_killed and u.pilot_hits == 6

    def test_ams(self):
        u = _wet(_unit(PRETA))
        assert ams_active(u) and u.to_obs_dict()["ams_ready"] is True
        breach.breach_location(u, L.LT, "exposure")
        assert not ams_active(u) and not u.has_ams_ammo()
        assert u.to_obs_dict()["ams_ready"] is False

    def test_battle_value(self):
        """An inoperable (breached) weapon has no offensive value; the AMS
        counts while it is not destroyed, its breached bin does not."""
        u = _unit(HBK)
        base = current_bv(u)
        v = copy.deepcopy(u)
        breach.breach_location(_wet(v), L.LA, "exposure")           # a medium laser
        w = copy.deepcopy(u)
        w.weapon_destroyed[1] = True            # out, its mount not "destroyed"
        assert current_bv(v) == current_bv(w) < base
        p = _unit(PRETA)
        q = copy.deepcopy(p)
        breach.breach_location(_wet(q), L.LT, "exposure")           # AMS, its bin, 2 engine slots
        assert not q.destroyed and 0 < current_bv(q) < current_bv(p)


class TestMovement:
    def test_walking_into_water_with_a_bare_leg(self):
        g = _game(rl=BANK, opp=(12, 14), rl_facing=2)
        u = g.rl_unit
        u.armor[L.LL][0] = 0
        moves = g._cached_rl_moves
        idx = next(i for i, m in enumerate(moves)
                   if (m["dest_x"], m["dest_y"]) == WATER and not m.get("is_jump")
                   and len(m.get("path", ())) == 1)
        g.rng = ReplayRng([6, 6])                           # the water-entry roll passes
        g._execute_move(u, moves, idx)
        assert not u.prone and u.loc_status[L.LL] == BREACHED and u.loc_status[L.RL] == WET
        assert [d for d, _ in u.pending_psrs] == ["hip actuator hit"] + ["leg/foot actuator hit"] * 3
        # the end of the movement phase: one target for all four rolls,
        # base 5 + 2 (the hip) + 1 + 1 + 1 + 0; the first roll fails
        g.rng = ReplayRng([4, 5, 0, 3, 4, 1, 1, 6, 6])
        info: dict = {}
        g._resolve_movement_end(info, [None])
        assert u.prone and info["end_phase_falls"][0]["psr_target"] == 10
        assert u.loc_status == [WET if s != BREACHED else BREACHED for s in u.loc_status]

    def test_get_up_drops_queued_rolls(self):
        """getGame().resetPSRs(entity) at the GET_UP step."""
        g = _game(rl=(8, 8))
        u = g.rl_unit
        u.prone = True
        u.pending_psrs = [("hip actuator hit", 0)]
        g.rng = ReplayRng([6, 6])
        g._stand_up(u, {"dest_x": u.x, "dest_y": u.y, "facing": u.facing, "mp_used": 2}, None)
        assert u.pending_psrs == []

    def _step_into_water(self, g, unit=None):
        moves = g._cached_rl_moves
        return next(i for i, m in enumerate(moves)
                    if (m["dest_x"], m["dest_y"]) == WATER and not m.get("is_jump")
                    and len(m.get("path", ())) == 1)

    def test_fall_off_a_bank_through_the_move(self):
        """The height ``moving_fall`` gives is the one the move's fall takes
        (``_resolve_movement_psrs`` -> ``_apply_fall(to_floor=)``): a 50-ton
        mek stepping off a level bank into depth-1 water takes round(50 / 10)
        = 5, all of it under water, not the 2 of a fall in place. (On Java's
        dice: tests/test_breach_replay.py::TestMoveReplay.)"""
        g = _game(rl=BANK, opp=(12, 14), rl_facing=2)
        u = g.rl_unit
        ct = u.armor[L.CT][0]
        # entry roll 2 (fails), facing die 0 (front), location 7 (CT), breach
        # roll 2, pilot's roll 12 (no MP left to stand with)
        g.rng = rng = ReplayRng([1, 1, 0, 3, 4, 1, 1, 6, 6])
        info = g._execute_move(u, g._cached_rl_moves, self._step_into_water(g))
        assert info["fell"] and info["fall_height"] == 1 and info["fall_damage"] == 5
        assert info["fall_hex"] == WATER and (u.x, u.y) == WATER and u.prone
        assert u.armor[L.CT][0] == ct - 5 and rng.remaining == 0
        assert [(e["kind"], e["loc"]) for e in u.breach_log] == [("roll", "CT")]

    def test_recovery_get_up_drops_queued_rolls(self):
        """``getGame().resetPSRs(entity)`` at the GET_UP step of the turn
        after a fall on a step (MovePathHandler.java:2075; in the sim the
        recovery inside ``_resolve_movement_psrs``): what was queued before is
        not rolled when the movement phase ends. From source: the stored Java
        logs hold one turn each, and the sim's recovery is its own."""
        g = _game(TBT, rl=BANK, opp=(12, 14))
        u = g.rl_unit
        u.pending_psrs = [("gyro hit", 3)]
        # entry roll fails; fall (facing, CT, breach roll holds, pilot); the
        # get-up roll passes
        g.rng = rng = ReplayRng([1, 1, 0, 3, 4, 1, 1, 6, 6, 6, 6])
        info = g._execute_move(u, g._cached_rl_moves, self._step_into_water(g))
        assert info["stood_up"] and not u.prone and u.pending_psrs == []
        g._resolve_movement_end(info, [None])
        assert rng.remaining == 0 and "end_phase_falls" not in info and not u.prone

    def test_jump_into_water_falls_from_the_surface(self):
        """A failed water-landing roll of a jump: Java rolls it with the unit
        at elevation 0 (MovePathHandler.java:845-853), so the fall is from
        the surface to the floor: round(35 / 10) x (1 + 1) / 2 = 4 for a
        Jenner in depth 1, not 2. (On Java's dice: TestMoveReplay.)"""
        g = _game(JR7D, rl=BANK, opp=(12, 14))
        u = g.rl_unit
        moves = g._cached_rl_moves
        idx = next(i for i, m in enumerate(moves) if m.get("is_jump")
                   and (m["dest_x"], m["dest_y"]) == WATER)
        ct = u.armor[L.CT][0]
        # water-landing roll 2, facing die 0, location 7 (CT), breach roll 2, pilot 12
        g.rng = ReplayRng([1, 1, 0, 3, 4, 1, 1, 6, 6])
        info = g._execute_move(u, moves, idx)
        assert info["fell"] and info["psr_reason"] == "water_landing" and info["fall_damage"] == 4
        assert u.armor[L.CT][0] == ct - 4 and u.prone

    def test_a_flooded_leg_does_not_turn_the_walk_into_a_run(self):
        """The move's type is its path's (the MP before the move): a walk at
        full walk MP stays a walk when a leg floods on the way and halves the
        MP (Java ``moved``: tests/test_breach_replay.py, the firing report)."""
        g = _game(rl=BANK, opp=(12, 14), rl_facing=2)
        u = g.rl_unit
        u.armor[L.LL][0] = 0
        moves = g._cached_rl_moves
        idx = max((i for i, m in enumerate(moves)
                   if (m["dest_x"], m["dest_y"]) == WATER and not m.get("is_jump")
                   and len(m.get("path", ())) == 1 and m["mp_used"] <= u.walk_mp),
                  key=lambda i: moves[i]["mp_used"])
        walk = u.walk_mp
        assert moves[idx]["mp_used"] > walk // 2
        g.rng = ReplayRng([6, 6])
        g._execute_move(u, moves, idx)
        assert u.loc_status[L.LL] == BREACHED and u.walk_mp < moves[idx]["mp_used"]
        assert u.movement_type == "walk"

    def test_fall_height_on_entering(self):
        """doEntityFallsInto: to the floor of the lower hex."""
        g = _game()
        assert g.moving_fall(BANK, WATER) == (WATER, 1)             # off the bank
        assert g.moving_fall(WATER2, WATER) == (WATER, 0)           # wading on
        u = g.rl_unit                                               # 50 tons
        assert g._fall_facing_and_damage(u, 0, 1, to_floor=1)[:2] == (0, 5)
        assert g._fall_facing_and_damage(u, 0, 1, to_floor=0)[:2] == (0, 2)
        assert g._fall_facing_and_damage(u, 0, 1, to_floor=2)[:2] == (5, 5)
        assert g._fall_facing_and_damage(u, 0, 0, to_floor=0)[:2] == (5, 0)
        # the callers without Java's height keep their totals
        assert sum(g._fall_facing_and_damage(u, 0, 1)[:2]) == 2
        assert sum(g._fall_facing_and_damage(u, 2, 1)[:2]) == 15 // 2 + 5
        assert sum(g._fall_facing_and_damage(u, 1, 1)[:2]) == 5

    def test_fall_in_water_rolls_per_group_then_checks_exposure(self):
        g = _game(rl=WATER)
        u = g.rl_unit
        u.armor[L.LA][0] = 0
        # facing die 0 (front), location roll 7 (CT), breach roll 9, pilot roll 12
        g.rng = ReplayRng([0, 3, 4, 4, 5, 6, 6])
        g._apply_fall(u, u.x, u.y, 0, 0, psr_target=5)
        assert [(e["kind"], e["loc"]) for e in u.breach_log] == [("roll", "CT"), ("breach", "LA")]
        assert u.breach_log[1]["cause"] == "exposure"
        assert u.loc_status == [WET, WET, WET, WET, WET, BREACHED, WET, WET]

    def test_a_skid_does_not_set_exposure_the_end_of_the_move_does(self):
        g = _game(rl=BANK)
        u = g.rl_unit
        u.armor[L.RA][0] = 0
        u.prone = True
        u.x, u.y = WATER                                    # carried there by a skid
        assert u.loc_status == [NORMAL] * 8
        moves = [{"dest_x": u.x, "dest_y": u.y, "facing": u.facing, "mp_used": 0,
                  "hexes_moved": 0, "path": (), "prone": True}]
        g._execute_move(u, moves, 0)
        assert u.loc_status[L.RA] == BREACHED and u.loc_status[L.CT] == WET

    def test_jump_lands_dry_or_wet(self):
        g = _game(JR7D, rl=WATER)
        u = g.rl_unit
        assert u.loc_status[L.RL] == WET
        moves = g._cached_rl_moves
        idx = next(i for i, m in enumerate(moves) if m.get("is_jump")
                   and g.board.water_depth(m["dest_x"], m["dest_y"]) == 0)
        g._execute_move(u, moves, idx)
        assert u.loc_status == [NORMAL] * 8


class TestSeededGames:
    def test_water_games_are_deterministic_and_breach(self):
        """Seeded UrbanMech mirrors on BattleForce 2, random legal moves: the
        same seed gives the same game, and breaches happen in play."""
        def play(seed):
            g = _game(URBIE, rl=BANK, opp=WATER2, seed=seed)
            rng = random.Random(seed)
            log = []
            for _ in range(40):
                if g.terminated or g.truncated:
                    break
                n = len(g._cached_rl_moves)
                g.step(rng.randrange(n) if n else 0)
            for u in (g.rl_unit, *g.opp_units):
                log.append((list(u.loc_status), [dict(e) for e in u.breach_log]))
            return log, g.game_outcome
        runs = [play(s) for s in range(12)]
        assert runs == [play(s) for s in range(12)]
        assert any(e["kind"] == "breach" for log, _ in runs for _st, bl in log for e in bl)

    def test_dry_board_game_has_no_exposure(self):
        from megamek_gym.sim.board import Board
        g = Game(rl_unit_name=HBK, opponent_unit_names=HBK, rl_start=(8, 2), opp_starts=(8, 14),
                 board=Board.from_embedded("Woodland"))
        g.reset(seed=5)
        rng = random.Random(5)
        while not (g.terminated or g.truncated):
            n = len(g._cached_rl_moves)
            g.step(rng.randrange(n) if n else 0)
        for u in (g.rl_unit, *g.opp_units):
            assert u.loc_status == [NORMAL] * 8 and u.breach_log == []
        assert np.all([("exposure" not in a) for a in g.rl_unit.to_obs_dict()["armor"]])
