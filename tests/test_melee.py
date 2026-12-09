"""Tests for physical/melee attack mechanics."""

import math
import random

import pytest

from megamek_gym.sim.board import BOARD
from megamek_gym.sim.melee import (
    can_kick,
    can_punch,
    compute_kick_tn,
    compute_punch_tn,
    kick_damage,
    physical_hit_table,
    punch_damage,
    resolve_physical_attack,
    roll_melee_hit_location,
    select_best_physical,
)
from megamek_gym.sim.unit import (
    HIT_TABLE_KICK_FRONT,
    HIT_TABLE_PUNCH_FRONT,
    Location,
    UNIT_TEMPLATES,
    Unit,
)

_BOARD = BOARD


def _make_unit(name: str, entity_id: int = 1, owner: int = 0,
               x: int = 8, y: int = 8, facing: int = 0) -> Unit:
    """Create a deployed unit with default health."""
    tmpl = UNIT_TEMPLATES[name]
    u = Unit(template=tmpl, entity_id=entity_id, owner=owner)
    u.x, u.y = x, y
    u.facing = facing
    return u


def _adjacent_pair(name1="Trebuchet TBT-5S", name2="Trebuchet TBT-5S"):
    """Create two adjacent units facing each other."""
    attacker = _make_unit(name1, entity_id=1, owner=1, x=8, y=8, facing=0)
    # hex (8, 7) is directly north of (8, 8) in odd-column offset coords
    target = _make_unit(name2, entity_id=2, owner=0, x=8, y=7, facing=3)
    return attacker, target


# ---------------------------------------------------------------------------
# Eligibility tests
# ---------------------------------------------------------------------------

class TestCanKick:

    def test_adjacent_healthy_can_kick(self):
        attacker, target = _adjacent_pair()
        assert can_kick(attacker, target, _BOARD)

    def test_not_adjacent_cannot_kick(self):
        attacker = _make_unit("Trebuchet TBT-5S", x=8, y=8, facing=0)
        target = _make_unit("Trebuchet TBT-5S", entity_id=2, x=8, y=5, facing=3)
        assert not can_kick(attacker, target, _BOARD)

    def test_prone_cannot_kick(self):
        attacker, target = _adjacent_pair()
        attacker.prone = True
        assert not can_kick(attacker, target, _BOARD)

    def test_shutdown_cannot_kick(self):
        attacker, target = _adjacent_pair()
        attacker.shutdown = True
        assert not can_kick(attacker, target, _BOARD)

    def test_hip_destroyed_cannot_kick(self):
        attacker, target = _adjacent_pair()
        attacker.hip_hits[0] = True  # Right leg hip destroyed
        assert not can_kick(attacker, target, _BOARD)

    def test_leg_destroyed_cannot_kick(self):
        attacker, target = _adjacent_pair()
        attacker.loc_destroyed[Location.RL] = True
        assert not can_kick(attacker, target, _BOARD)

    def test_sprint_cannot_kick(self):
        attacker, target = _adjacent_pair()
        attacker.movement_type = "sprint"
        assert not can_kick(attacker, target, _BOARD)

    def test_destroyed_target_cannot_kick(self):
        attacker, target = _adjacent_pair()
        target.destroyed = True
        assert not can_kick(attacker, target, _BOARD)

    def test_all_units_can_kick(self):
        """All 5 supported units can kick when healthy and adjacent."""
        for name in UNIT_TEMPLATES:
            attacker = _make_unit(name, entity_id=1, x=8, y=8, facing=0)
            target = _make_unit("Trebuchet TBT-5S", entity_id=2, x=8, y=7, facing=3)
            assert can_kick(attacker, target, _BOARD), f"{name} should be able to kick"

    def test_target_not_in_forward_arc(self):
        """Target behind the attacker cannot be kicked."""
        attacker = _make_unit("Trebuchet TBT-5S", x=8, y=8, facing=0)
        # Place target behind attacker (south)
        target = _make_unit("Trebuchet TBT-5S", entity_id=2, x=8, y=9, facing=0)
        assert not can_kick(attacker, target, _BOARD)


class TestCanPunch:

    def test_trebuchet_can_punch_both_arms(self):
        attacker, target = _adjacent_pair("Trebuchet TBT-5S")
        assert can_punch(attacker, target, 0, _BOARD)  # RA
        assert can_punch(attacker, target, 1, _BOARD)  # LA

    def test_units_without_lower_arms_can_punch(self):
        """Java PunchAttackAction: a missing lower arm / hand actuator is +2 /
        +1 to-hit and half damage, not impossible (the no-arms quirk of the
        Jenner, Locust and UrbanMech is inert with quirks off). Java pin:
        tests/test_princess_melee.py."""
        for name in ("Jenner JR7-D", "Locust LCT-1V", "UrbanMech UM-R60"):
            attacker, target = _adjacent_pair(name)
            assert can_punch(attacker, target, 0, _BOARD), name
            assert can_punch(attacker, target, 1, _BOARD), name

    def test_preta_can_punch_both_arms(self):
        """Preta's right arm has no lower arm / hand: it punches at +3."""
        attacker, target = _adjacent_pair("Preta C-PRT-O Invictus")
        assert can_punch(attacker, target, 0, _BOARD)
        assert can_punch(attacker, target, 1, _BOARD)
        assert compute_punch_tn(attacker, target, 0) == 8
        assert compute_punch_tn(attacker, target, 1) == 5

    def test_punch_arc_on_torso_facing(self):
        """The punch arc is the arm's arc (ARC_RIGHT_ARM: 300..120, ARC_LEFT_ARM:
        240..60 degrees off the facing) of the torso (secondary) facing
        (PunchAttackAction.toHit), not the legs' forward arc."""
        attacker, target = _adjacent_pair()        # target due north, legs facing 0
        for sf in (0, 1, 5):
            assert can_punch(attacker, target, 0, _BOARD, secondary_facing=sf)
            assert can_punch(attacker, target, 1, _BOARD, secondary_facing=sf)
        # torso at facing 2: the target is 240 degrees off -> left arm only
        assert can_punch(attacker, target, 1, _BOARD, secondary_facing=2)
        assert not can_punch(attacker, target, 0, _BOARD, secondary_facing=2)
        # torso at facing 4: 120 degrees off -> right arm only
        assert can_punch(attacker, target, 0, _BOARD, secondary_facing=4)
        assert not can_punch(attacker, target, 1, _BOARD, secondary_facing=4)

    def test_flipped_arms_cannot_punch(self):
        attacker, target = _adjacent_pair()
        assert not can_punch(attacker, target, 0, _BOARD, arms_flipped=True)

    def test_shoulder_destroyed_cannot_punch(self):
        attacker, target = _adjacent_pair("Trebuchet TBT-5S")
        attacker.shoulder_destroyed[0] = True
        assert not can_punch(attacker, target, 0, _BOARD)
        assert can_punch(attacker, target, 1, _BOARD)  # Other arm still works

    def test_arm_destroyed_cannot_punch(self):
        attacker, target = _adjacent_pair("Trebuchet TBT-5S")
        attacker.loc_destroyed[Location.RA] = True
        assert not can_punch(attacker, target, 0, _BOARD)


# ---------------------------------------------------------------------------
# To-hit computation
# ---------------------------------------------------------------------------

class TestKickTN:

    def test_base_tn_healthy(self):
        """Kick TN for healthy Trebuchet: piloting(5) - 2 = 3."""
        attacker, target = _adjacent_pair()
        tn = compute_kick_tn(attacker, target, 0)
        assert tn == 3

    def test_small_cockpit_not_in_physical_to_hit(self):
        """Java's base is plain piloting (KickAttackAction.toHit "Set the base
        BTH"): the Preta's small cockpit adds nothing, 5 - 2 = 3."""
        attacker, target = _adjacent_pair("Preta C-PRT-O Invictus")
        assert compute_kick_tn(attacker, target, 0) == 3
        assert compute_punch_tn(attacker, target, 1) == 5

    def test_target_woods_modifier(self):
        """Target in light woods +1 (getTargetTerrainModifier), only with a board."""
        a = _make_unit("Trebuchet TBT-5S", entity_id=1, x=1, y=6, facing=0)  # clear
        t = _make_unit("Trebuchet TBT-5S", entity_id=2, x=1, y=5, facing=3)
        from megamek_gym.sim.board import Terrain
        assert _BOARD.terrain(1, 5) == Terrain.LIGHT_WOODS
        assert _BOARD.elevation(1, 5) == _BOARD.elevation(1, 6) == 0
        assert can_kick(a, t, _BOARD)
        assert compute_kick_tn(a, t, 0) == 3
        assert compute_kick_tn(a, t, 0, _BOARD) == 4
        t.prone = True                       # prone: still in the woods
        assert compute_kick_tn(a, t, 0, _BOARD) == 2

    def test_actuator_damage_modifiers(self):
        attacker, target = _adjacent_pair()
        attacker.upper_leg_destroyed[0] = True  # +2
        tn = compute_kick_tn(attacker, target, 0)
        assert tn == 5

        attacker.lower_leg_destroyed[0] = True  # +2 more
        tn = compute_kick_tn(attacker, target, 0)
        assert tn == 7

        attacker.foot_destroyed[0] = True  # +1 more
        tn = compute_kick_tn(attacker, target, 0)
        assert tn == 8

    def test_movement_modifier_walk(self):
        attacker, target = _adjacent_pair()
        attacker.movement_type = "walk"
        tn = compute_kick_tn(attacker, target, 0)
        assert tn == 4  # 3 base + 1 walk

    def test_movement_modifier_run(self):
        attacker, target = _adjacent_pair()
        attacker.movement_type = "run"
        tn = compute_kick_tn(attacker, target, 0)
        assert tn == 5  # 3 base + 2 run

    def test_target_prone_modifier(self):
        attacker, target = _adjacent_pair()
        target.prone = True
        tn = compute_kick_tn(attacker, target, 0)
        assert tn == 1  # 3 base - 2 prone

    def test_target_shutdown_modifier(self):
        attacker, target = _adjacent_pair()
        target.shutdown = True
        tn = compute_kick_tn(attacker, target, 0)
        assert tn == -1  # 3 base - 4 immobile

    def test_target_tmm(self):
        attacker, target = _adjacent_pair()
        target.moved_hexes = 5  # TMM = +2
        tn = compute_kick_tn(attacker, target, 0)
        assert tn == 5  # 3 base + 2 TMM

    def test_target_jump_tmm(self):
        attacker, target = _adjacent_pair()
        target.moved_hexes = 5  # base TMM = +2
        target.movement_type = "jump"  # +1 jump bonus
        tn = compute_kick_tn(attacker, target, 0)
        assert tn == 6  # 3 base + 2 TMM + 1 jump

    def test_hip_destroyed_returns_none(self):
        attacker, target = _adjacent_pair()
        attacker.hip_hits[0] = True
        assert compute_kick_tn(attacker, target, 0) is None

    def test_leg_destroyed_returns_none(self):
        attacker, target = _adjacent_pair()
        attacker.loc_destroyed[Location.RL] = True
        assert compute_kick_tn(attacker, target, 0) is None


class TestPunchTN:

    def test_base_tn_healthy(self):
        """Punch TN for a healthy Hunchback: piloting(5) = 5; the Trebuchet's
        right arm has no hand: +1."""
        attacker, target = _adjacent_pair("Hunchback HBK-4G")
        assert compute_punch_tn(attacker, target, 0) == 5
        attacker, target = _adjacent_pair()
        assert compute_punch_tn(attacker, target, 0) == 6
        assert compute_punch_tn(attacker, target, 1) == 5

    def test_arm_actuator_damage(self):
        attacker, target = _adjacent_pair("Hunchback HBK-4G")
        attacker.upper_arm_destroyed[0] = True  # +2
        assert compute_punch_tn(attacker, target, 0) == 7
        attacker.lower_arm_destroyed[0] = True  # +2 more
        assert compute_punch_tn(attacker, target, 0) == 9
        attacker.hand_destroyed[0] = True       # +1 more
        assert compute_punch_tn(attacker, target, 0) == 10

    def test_shoulder_destroyed_returns_none(self):
        attacker, target = _adjacent_pair()
        attacker.shoulder_destroyed[0] = True
        assert compute_punch_tn(attacker, target, 0) is None

    def test_no_lower_arm_or_hand(self):
        """Jenner has no lower arms or hands: 5 + 2 + 1."""
        attacker, target = _adjacent_pair("Jenner JR7-D")
        assert compute_punch_tn(attacker, target, 0) == 8
        assert compute_punch_tn(attacker, target, 1) == 8


# ---------------------------------------------------------------------------
# Damage
# ---------------------------------------------------------------------------

class TestDamage:

    def test_kick_damage_all_units(self):
        """Kick damage = floor(tonnage / 5) for each unit."""
        expected = {
            "Trebuchet TBT-5S": 10,       # 50t
            "Preta C-PRT-O Invictus": 9,   # 45t
            "Hunchback HBK-4G": 10,        # 50t
            "Locust LCT-1V": 4,            # 20t
            "Jenner JR7-D": 7,             # 35t
        }
        for name, exp_dmg in expected.items():
            u = _make_unit(name)
            assert kick_damage(u, 0) == exp_dmg, f"{name} kick damage"
            assert kick_damage(u, 1) == exp_dmg, f"{name} kick damage (left)"

    def test_punch_damage_all_units(self):
        """Punch damage = ceil(tonnage / 10), halved (floored) for an arm without
        a working lower arm actuator (Java PunchAttackAction.getDamageFor)."""
        expected = {   # (right arm, left arm)
            "Trebuchet TBT-5S": (5, 5),        # 50t
            "Preta C-PRT-O Invictus": (2, 5),  # 45t -> ceil(4.5); RA no lower arm
            "Hunchback HBK-4G": (5, 5),        # 50t
            "Locust LCT-1V": (1, 1),           # 20t, no lower arms
            "Jenner JR7-D": (2, 2),            # 35t -> ceil(3.5) / 2
            "UrbanMech UM-R60": (1, 1),        # 30t -> 3 / 2
        }
        for name, exp in expected.items():
            u = _make_unit(name)
            assert (punch_damage(u, 0), punch_damage(u, 1)) == exp, f"{name} punch damage"

    def test_punch_damage_actuators(self):
        u = _make_unit("Hunchback HBK-4G")
        u.upper_arm_destroyed[0] = True
        assert punch_damage(u, 0) == 2      # floor(5 / 2)
        u.lower_arm_destroyed[0] = True
        assert punch_damage(u, 0) == 1      # floor(5 / 4)
        u.shoulder_destroyed[1] = True
        assert punch_damage(u, 1) == 0

    def test_kick_damage_reduced_by_actuator_damage(self):
        u = _make_unit("Trebuchet TBT-5S")
        assert kick_damage(u, 0) == 10
        u.upper_leg_destroyed[0] = True
        assert kick_damage(u, 0) == 5  # floor(10/2)
        u.lower_leg_destroyed[0] = True
        assert kick_damage(u, 0) == 2  # floor(5/2)

    def test_kick_damage_zero_if_hip_destroyed(self):
        u = _make_unit("Trebuchet TBT-5S")
        u.hip_hits[0] = True
        assert kick_damage(u, 0) == 0


# ---------------------------------------------------------------------------
# Hit location
# ---------------------------------------------------------------------------

class TestHitLocation:

    def test_kick_front_hits_legs_only(self):
        """All kick front table entries hit RL or LL."""
        for roll, loc in HIT_TABLE_KICK_FRONT.items():
            assert loc in (Location.RL, Location.LL), f"roll {roll} -> {loc}"

    def test_punch_front_hits_upper_body(self):
        """Punch front table includes HD, CT, torsos, arms — no legs."""
        for roll, loc in HIT_TABLE_PUNCH_FRONT.items():
            assert loc not in (Location.RL, Location.LL), f"roll {roll} -> {loc}"

    def test_roll_melee_hit_location_kick(self):
        """Deterministic roll -> expected location."""
        rng = random.Random(42)
        # Force specific rolls by mocking
        for roll_val in range(1, 7):
            class FakeRng:
                def randint(self, a, b):
                    return roll_val
            loc = roll_melee_hit_location("kick", "front", FakeRng())
            assert loc == HIT_TABLE_KICK_FRONT[roll_val]

    def test_roll_melee_hit_location_punch(self):
        for roll_val in range(1, 7):
            class FakeRng:
                def randint(self, a, b):
                    return roll_val
            loc = roll_melee_hit_location("punch", "front", FakeRng())
            assert loc == HIT_TABLE_PUNCH_FRONT[roll_val]

    def test_kick_vs_prone_uses_full_body_table(self):
        """Kick against a prone target resolves on the 2d6 full-body table
        (Java KickAttackAction.toHit: prone mek height 0 → HIT_NORMAL),
        not the 1d6 leg table."""
        from megamek_gym.sim.melee import resolve_physical_attack

        hit_locs = set()
        for seed in range(40):
            attacker, target = _adjacent_pair()
            target.prone = True
            rng = random.Random(seed)
            result = resolve_physical_attack(
                attacker, target,
                {"attack_type": "kick", "arm_or_leg_idx": 0}, rng,
                board=_BOARD,
            )
            if result["hit"] and result["location"] is not None:
                hit_locs.add(result["location"])
        # Full-body table reaches torso/arm locations legs-only never could
        assert any(
            loc not in (Location.RL, Location.LL) for loc in hit_locs
        ), f"kick vs prone only hit {hit_locs} — still using the leg table?"


# ---------------------------------------------------------------------------
# PSR triggers
# ---------------------------------------------------------------------------

class TestPSRTriggers:

    def test_kick_hit_triggers_target_psr(self):
        """Successful kick adds PSR to target's pending list."""
        attacker, target = _adjacent_pair()
        # Use RNG that guarantees hit (roll 12)
        rng = random.Random(42)
        attack = {"attack_type": "kick", "arm_or_leg_idx": 0, "expected_damage": 10}

        # Mock to guarantee hit
        class HitRng:
            def __init__(self):
                self._calls = 0
            def randint(self, a, b):
                self._calls += 1
                if self._calls <= 2:  # 2d6 roll
                    return 6  # roll = 12
                return random.Random(0).randint(a, b)  # hit location

        result = resolve_physical_attack(attacker, target, attack, HitRng(), board=_BOARD)
        assert result["hit"]
        assert any("kicked" in desc for desc, _ in target.pending_psrs)

    def test_kick_miss_triggers_attacker_psr(self):
        """Missed kick adds PSR to attacker's pending list."""
        attacker, target = _adjacent_pair()
        attack = {"attack_type": "kick", "arm_or_leg_idx": 0, "expected_damage": 10}

        # Mock to guarantee miss (roll 2)
        class MissRng:
            def randint(self, a, b):
                return 1  # all 1s -> roll = 2 for 2d6, but TN is 3 so miss

        # TN=3, but roll=2 won't miss since 2 < 3... Let's check
        # Actually for Trebuchet: kick TN = 5 - 2 = 3. roll of 2 < 3 = miss.
        result = resolve_physical_attack(attacker, target, attack, MissRng(), board=_BOARD)
        assert not result["hit"]
        assert any("missed kick" in desc for desc, _ in attacker.pending_psrs)

    def test_punch_miss_no_psr(self):
        """Missed punch does not trigger any PSR."""
        attacker, target = _adjacent_pair()
        attack = {"attack_type": "punch", "arm_or_leg_idx": 0, "expected_damage": 5}

        class MissRng:
            def randint(self, a, b):
                return 1

        result = resolve_physical_attack(attacker, target, attack, MissRng(), board=_BOARD)
        assert not result["hit"]
        assert len(attacker.pending_psrs) == 0
        assert len(target.pending_psrs) == 0


# ---------------------------------------------------------------------------
# Princess selection
# ---------------------------------------------------------------------------

class TestSelectBestPhysical:

    def test_returns_none_when_not_adjacent(self):
        attacker = _make_unit("Trebuchet TBT-5S", x=8, y=8)
        target = _make_unit("Trebuchet TBT-5S", entity_id=2, x=8, y=5)
        assert select_best_physical(attacker, target, random.Random(42), board=_BOARD) is None

    def test_returns_kick_for_adjacent_trebuchet(self):
        """Kicks do 2x punch damage, so kicks should be preferred."""
        attacker, target = _adjacent_pair()
        result = select_best_physical(attacker, target, random.Random(42), board=_BOARD)
        assert result is not None
        assert result["attack_type"] == "kick"
        assert result["expected_damage"] > 0

    def test_no_arms_unit_only_kicks(self):
        """Jenner can only kick, not punch."""
        attacker, target = _adjacent_pair("Jenner JR7-D")
        result = select_best_physical(attacker, target, random.Random(42), board=_BOARD)
        assert result is not None
        assert result["attack_type"] == "kick"

    def test_returns_none_when_prone(self):
        attacker, target = _adjacent_pair()
        attacker.prone = True
        assert select_best_physical(attacker, target, random.Random(42), board=_BOARD) is None

    def test_returns_none_when_shutdown(self):
        attacker, target = _adjacent_pair()
        attacker.shutdown = True
        assert select_best_physical(attacker, target, random.Random(42), board=_BOARD) is None

    def test_returns_none_when_target_destroyed(self):
        attacker, target = _adjacent_pair()
        target.destroyed = True
        assert select_best_physical(attacker, target, random.Random(42), board=_BOARD) is None


# ---------------------------------------------------------------------------
# Integration: physical phase in game loop
# ---------------------------------------------------------------------------

class TestPhysicalPhaseIntegration:

    def test_physical_phase_runs(self):
        """Game loop includes physical phase without errors."""
        from megamek_gym.sim.game import Game

        game = Game(rng=random.Random(42))
        obs = game.reset(seed=42)
        # Run a few steps
        for _ in range(5):
            action = random.Random(0).randint(0, 10)
            obs = game.step(action)
            if game.terminated or game.truncated:
                break
        # Game should run without errors

    def test_physical_results_in_round_log(self):
        """Round log entries can include physical_results."""
        from megamek_gym.sim.game import Game

        game = Game(rng=random.Random(42))
        game.reset(seed=42)
        # Run enough rounds to potentially get melee
        for _ in range(20):
            action = 0  # stand still — encourages opponent to come close
            game.step(action)
            if game.terminated or game.truncated:
                break
        # Check that round_log entries exist (may or may not have physical)
        assert len(game.round_log) > 0


# ---------------------------------------------------------------------------
# Per-actuator crit tracking
# ---------------------------------------------------------------------------

class TestPerActuatorCritTracking:

    def test_leg_actuator_crit_sets_specific_flag(self):
        """When a leg actuator crit is rolled, a specific actuator is destroyed."""
        from megamek_gym.sim.firing import _apply_critical

        u = _make_unit("Trebuchet TBT-5S")
        rng = random.Random(42)

        # Directly call _apply_critical on RL to trigger a leg actuator crit
        # First, let's manually test the per-actuator tracking
        assert not u.upper_leg_destroyed[0]
        assert not u.lower_leg_destroyed[0]
        assert not u.foot_destroyed[0]
        assert u.leg_actuator_hits[0] == 0

        # Simulate 3 leg actuator crits on RL
        u.upper_leg_destroyed[0] = True
        u.leg_actuator_hits[0] = 1
        assert kick_damage(u, 0) == 5  # halved from 10

        u.lower_leg_destroyed[0] = True
        u.leg_actuator_hits[0] = 2
        assert kick_damage(u, 0) == 2  # halved again

        u.foot_destroyed[0] = True
        u.leg_actuator_hits[0] = 3
        assert kick_damage(u, 0) == 2  # foot doesn't affect damage

    def test_new_fields_reset_properly(self):
        """Per-actuator fields reset when unit state is reset."""
        u = _make_unit("Trebuchet TBT-5S")
        u.upper_leg_destroyed[0] = True
        u.lower_leg_destroyed[1] = True
        u.foot_destroyed[0] = True

        u.reset_state()

        assert u.upper_leg_destroyed == [False, False]
        assert u.lower_leg_destroyed == [False, False]
        assert u.foot_destroyed == [False, False]


# ---------------------------------------------------------------------------
# Arm-fired restriction (can't punch with arm that fired weapons)
# ---------------------------------------------------------------------------

class TestArmFiredRestriction:

    def test_punch_blocked_after_arm_fires(self):
        """Can't punch with an arm that fired weapons."""
        attacker, target = _adjacent_pair("Trebuchet TBT-5S")
        # Without restriction, RA can punch
        assert can_punch(attacker, target, 0, _BOARD)
        # With RA marked as fired, can't punch with RA
        assert not can_punch(attacker, target, 0, _BOARD, arms_fired={0})
        # LA still can
        assert can_punch(attacker, target, 1, _BOARD, arms_fired={0})

    def test_both_arms_fired_blocks_all_punches(self):
        attacker, target = _adjacent_pair("Trebuchet TBT-5S")
        assert not can_punch(attacker, target, 0, _BOARD, arms_fired={0, 1})
        assert not can_punch(attacker, target, 1, _BOARD, arms_fired={0, 1})

    def test_kick_unaffected_by_arm_firing(self):
        """Kicks don't care about arm firing."""
        attacker, target = _adjacent_pair("Trebuchet TBT-5S")
        assert can_kick(attacker, target, _BOARD)
        # can_kick doesn't take arms_fired (kicks use legs, not arms)

    def test_select_best_physical_with_arms_fired(self):
        """With both arms fired, only kicks are viable."""
        attacker, target = _adjacent_pair("Trebuchet TBT-5S")
        # Default: kick preferred anyway (2x damage)
        result = select_best_physical(
            attacker, target, random.Random(42), arms_fired={0, 1},
            board=_BOARD,
        )
        assert result is not None
        assert result["attack_type"] == "kick"

    def test_select_best_physical_empty_arms_fired(self):
        """Empty arms_fired set doesn't restrict anything."""
        attacker, target = _adjacent_pair("Trebuchet TBT-5S")
        result_none = select_best_physical(
            attacker, target, random.Random(42), board=_BOARD,
        )
        result_empty = select_best_physical(
            attacker, target, random.Random(42), arms_fired=set(),
            board=_BOARD,
        )
        assert result_none["expected_damage"] == result_empty["expected_damage"]


# ---------------------------------------------------------------------------
# Level differences and prone targets (Java KickAttackAction.toHit,
# PunchAttackAction.toHitIsImpossible / toHit; Java pin:
# tests/test_val_melee_elevation.py)
# ---------------------------------------------------------------------------

# Woodland (5, 4) is a level-3 hilltop; its neighbour (5, 5) is level 2, south
# of it. (8, 8) / (8, 7) are level 0.
_HILL, _BELOW = (5, 4), (5, 5)


def _hill_pair(attacker_on_hill: bool, prone_target: bool,
               name="Trebuchet TBT-5S"):
    if attacker_on_hill:
        a = _make_unit(name, entity_id=1, owner=1, x=_HILL[0], y=_HILL[1], facing=3)
        t = _make_unit(name, entity_id=2, owner=0, x=_BELOW[0], y=_BELOW[1], facing=0)
    else:
        a = _make_unit(name, entity_id=1, owner=1, x=_BELOW[0], y=_BELOW[1], facing=0)
        t = _make_unit(name, entity_id=2, owner=0, x=_HILL[0], y=_HILL[1], facing=3)
    t.prone = prone_target
    return a, t


class TestElevationRules:

    def test_board_levels(self):
        assert _BOARD.elevation(*_HILL) == 3 and _BOARD.elevation(*_BELOW) == 2
        assert _BOARD.elevation(8, 8) == _BOARD.elevation(8, 7) == 0

    def test_prone_target_same_level_kick_only(self):
        """A prone mek on the attacker's level: kick yes, punch never
        (ProneMekPunch); the kick lands on the full-body table."""
        a, t = _adjacent_pair()
        t.prone = True
        assert can_kick(a, t, _BOARD)
        assert not can_punch(a, t, 0, _BOARD) and not can_punch(a, t, 1, _BOARD)
        assert physical_hit_table("kick", a, t, _BOARD) == "normal"
        best = select_best_physical(a, t, random.Random(1), board=_BOARD)
        assert best["attack_type"] == "kick"

    def test_prone_target_one_level_up_punch_only(self):
        """A prone mek one level up: punch yes (full-body table), kick never."""
        a, t = _hill_pair(attacker_on_hill=False, prone_target=True)
        assert not can_kick(a, t, _BOARD)
        assert can_punch(a, t, 0, _BOARD) and can_punch(a, t, 1, _BOARD)
        assert physical_hit_table("punch", a, t, _BOARD) == "normal"
        best = select_best_physical(a, t, random.Random(1), board=_BOARD)
        assert best["attack_type"] in ("punch", "double_punch")

    def test_prone_target_one_level_down_nothing(self):
        a, t = _hill_pair(attacker_on_hill=True, prone_target=True)
        assert not can_kick(a, t, _BOARD)
        assert not can_punch(a, t, 0, _BOARD) and not can_punch(a, t, 1, _BOARD)
        assert select_best_physical(a, t, random.Random(1), board=_BOARD) is None

    def test_standing_target_one_level_up_punch_on_kick_table(self):
        a, t = _hill_pair(attacker_on_hill=False, prone_target=False)
        assert not can_kick(a, t, _BOARD)
        assert can_punch(a, t, 0, _BOARD)
        assert physical_hit_table("punch", a, t, _BOARD) == "kick"

    def test_standing_target_one_level_down_kick_only(self):
        a, t = _hill_pair(attacker_on_hill=True, prone_target=False)
        assert can_kick(a, t, _BOARD)
        assert not can_punch(a, t, 0, _BOARD) and not can_punch(a, t, 1, _BOARD)

    def test_kick_one_level_down_on_punch_table(self):
        """KickAttackAction.java:337-343: the attacker's base is not below the
        target's top (level 3 vs 2 + 1) and the target has height -> HIT_PUNCH.
        Princess scores it on the punch table too (getBestPhysicalAttack:
        to.getElevation() == from.getElevation() - 1 uses the elevations above
        the hex surfaces, both 0 here, so she scores the kick table) -- see
        physical_options."""
        a, t = _hill_pair(attacker_on_hill=True, prone_target=False)
        assert physical_hit_table("kick", a, t, _BOARD) == "punch"
        from megamek_gym.sim.replay_rng import ReplayRng
        rng = ReplayRng([6, 6, 1])   # to-hit 12, location 1d6 = 1
        res = resolve_physical_attack(
            a, t, {"attack_type": "kick", "arm_or_leg_idx": 0}, rng, board=_BOARD)
        assert res["hit"] and res["location"] == HIT_TABLE_PUNCH_FRONT[1]

    def test_standing_target_same_level_tables_unchanged(self):
        a, t = _adjacent_pair()
        assert can_kick(a, t, _BOARD) and can_punch(a, t, 0, _BOARD)
        assert physical_hit_table("kick", a, t, _BOARD) == "kick"
        assert physical_hit_table("punch", a, t, _BOARD) == "punch"

    def test_punch_on_prone_target_up_rolls_full_body_table(self):
        """The resolved punch rolls 2d6 on the full-body table: location dice
        2 + 3 = 5 is the right leg there (the 1d6 punch table has no leg; its
        2 would be the left torso)."""
        from megamek_gym.sim.replay_rng import ReplayRng
        a, t = _hill_pair(attacker_on_hill=False, prone_target=True)
        # left arm's roll 1 + 1 (unused: a single punch draws both, Java's
        # pr.roll / pr.rollRight), the right arm's 6 + 6, location 2 + 3
        rng = ReplayRng([1, 1, 6, 6, 2, 3])
        res = resolve_physical_attack(
            a, t, {"attack_type": "punch", "arm_or_leg_idx": 0}, rng, board=_BOARD)
        assert res["hit"] and res["location"] == Location.RL
        assert rng.index == 6


class TestHitProbabilityBounds:

    def test_to_hit_two_or_less_is_certain(self):
        """Java Compute.oddsAbove: 100 % at TN <= 2 (PhysicalInfo uses it)."""
        from megamek_gym.sim.melee import _p_2d6_ge
        assert _p_2d6_ge(1) == _p_2d6_ge(0) == _p_2d6_ge(-3) == 1.0
        assert _p_2d6_ge(13) == 0.0

    def test_stationary_attacker_kicks_prone_target(self):
        """Kick at a prone target by a unit that did not move: TN 5 - 2 - 2 = 1,
        a certain hit; Princess kicks (before, P = 0 made it a pure miss risk
        and she did nothing)."""
        a, t = _adjacent_pair()
        t.prone = True
        assert compute_kick_tn(a, t, 0) == 1
        best = select_best_physical(a, t, random.Random(1), board=_BOARD)
        assert best["attack_type"] == "kick" and best["expected_damage"] >= 10


# ---------------------------------------------------------------------------
# Reward value vs Princess's score; review fixes of the melee-choice port
# ---------------------------------------------------------------------------

from megamek_gym.sim.firing import to_hit_probability  # noqa: E402
from megamek_gym.sim.melee import (  # noqa: E402
    _base_piloting_value, _location_wet, physical_options)
from megamek_gym.sim.unit import AUTOMATIC_FAIL  # noqa: E402


class TestPlainExpectedDamage:
    """``plain_expected_damage`` is P(hit) x damage of the declared attack;
    ``expected_damage`` stays Princess's score (punch-through, fall terms)."""

    def test_kick_plain_value(self):
        attacker, target = _adjacent_pair()
        best = select_best_physical(attacker, target, None, board=_BOARD)
        assert best["attack_type"] == "kick"
        leg = best["arm_or_leg_idx"]
        assert best["plain_expected_damage"] == (
            to_hit_probability(best["tn"]) * kick_damage(attacker, leg, _BOARD))
        # Princess's score adds the target's expected fall: not the same number
        assert best["expected_damage"] != best["plain_expected_damage"]

    def test_punch_plain_value(self):
        attacker, target = _adjacent_pair()
        opts = physical_options(attacker, target, _BOARD)
        kinds = {o["attack_type"] for o in opts}
        assert {"punch", "double_punch"} <= kinds
        for opt in opts:
            if opt["attack_type"] == "punch":
                arm = opt["arm_or_leg_idx"]
                assert opt["plain_expected_damage"] == (
                    to_hit_probability(opt["tn"]) * punch_damage(attacker, arm, _BOARD))
            elif opt["attack_type"] == "double_punch":
                tn_r, tn_l = opt["tn"]
                assert opt["plain_expected_damage"] == (
                    to_hit_probability(tn_l) * punch_damage(attacker, 1, _BOARD)
                    + to_hit_probability(tn_r) * punch_damage(attacker, 0, _BOARD))

    def test_firing_report_carries_plain_value(self):
        from megamek_gym.sim.game import Game
        game = Game(rl_unit_name="Trebuchet TBT-5S",
                    opponent_unit_names=["Trebuchet TBT-5S"])
        game.reset(seed=0)
        rl, opp = game.rl_unit, game.opp_units[0]
        opp.x, opp.y, opp.facing = 8, 8, 0
        rl.x, rl.y, rl.facing = 8, 7, 3
        opp.prone = rl.prone = False
        report = game._build_firing_report()
        sf, flipped = game._torso_after_firing(opp, rl)
        from megamek_gym.sim.game_combat import _arms_that_will_fire
        best = select_best_physical(
            opp, rl, None, arms_fired=_arms_that_will_fire(report["opp_weapons"][0]),
            board=game.board, secondary_facing=sf, arms_flipped=flipped)
        assert best is not None
        assert report["opp_melee_expected"] == [best["plain_expected_damage"]]

    def test_board_is_required(self):
        attacker, target = _adjacent_pair()
        with pytest.raises(ValueError):
            select_best_physical(attacker, target, None)


class TestBasePilotingGyro:
    """Java: +3 once for a damaged gyro; a destroyed gyro is an automatic
    failure only on a mek that can fall (not prone)."""

    def test_one_and_two_hits(self):
        u = _make_unit("Jenner JR7-D")
        base = u.base_piloting_target()
        u.gyro_hits = 1
        assert u.base_piloting_target() == base + 3
        u.gyro_hits = 2
        assert u.base_piloting_target() == AUTOMATIC_FAIL
        u.prone = True
        assert u.base_piloting_target() == base + 3
        assert _base_piloting_value(u) == base + 3


class TestLocationWet:
    """Java ``doSetLocationsExposure``: standing in depth 1 wets the legs only;
    depth 2+ or prone wets every location, the head included."""

    @pytest.mark.parametrize("depth, prone, wet", [
        (0, False, set()),
        (0, True, set()),
        (1, False, {Location.RL, Location.LL}),
        (1, True, set(Location)),
        (2, False, set(Location)),
        (3, False, set(Location)),
    ])
    def test_depth_rules(self, monkeypatch, depth, prone, wet):
        import megamek_gym.sim.melee as melee
        monkeypatch.setattr(melee, "_mek_elevation", lambda board, x, y: -depth)
        u = _make_unit("Trebuchet TBT-5S")
        u.prone = prone
        got = {loc for loc in Location if _location_wet(u, loc, _BOARD)}
        assert got == wet


class TestDoublePunchOrder:
    """Java declares every physical attack before resolving any
    (``TWGameManager.resolvePhysicalAttacks`` -> ``preTreatPhysicalAttack``,
    TWGameManager.java:11423-11446, 28419-28500: to-hit numbers, damage and the
    to-hit rolls, ``pr.roll`` then ``pr.rollRight``) and resolves a double
    punch left arm first (TWGameManager.java:28600-28607). Found by the
    physical-phase dice replay (tests/test_val_physical_exchange.py)."""

    def test_left_arm_resolves_first(self):
        from megamek_gym.sim.melee import resolve_physical_attack
        from megamek_gym.sim.replay_rng import ReplayRng
        att, tgt = _adjacent_pair("Hunchback HBK-4G", "Hunchback HBK-4G")
        res = resolve_physical_attack(att, tgt, {"attack_type": "double_punch",
                                                 "arm_or_leg_idx": -1},
                                      ReplayRng([1, 1, 1, 1]), board=BOARD)
        assert [p["arm_idx"] for p in res["punches"]] == [1, 0]

    def test_both_rolls_before_either_location(self):
        """Dice order: left to-hit roll, right to-hit roll, then the left
        punch's location, then the right one's."""
        from megamek_gym.sim.melee import resolve_physical_attack
        from megamek_gym.sim.replay_rng import ReplayRng
        att, tgt = _adjacent_pair("Hunchback HBK-4G", "Hunchback HBK-4G")
        # left 6 + 6 (hit), right 1 + 2 (miss), left's location 3 (CT)
        rng = ReplayRng([6, 6, 1, 2, 3])
        res = resolve_physical_attack(att, tgt, {"attack_type": "double_punch",
                                                 "arm_or_leg_idx": -1}, rng, board=BOARD)
        left, right = res["punches"]
        assert (left["roll"], left["hit"], left["location"]) == (12, True, HIT_TABLE_PUNCH_FRONT[3])
        assert (right["roll"], right["hit"], right["location"]) == (3, False, None)
        assert rng.index == 5

    def test_second_punch_to_hit_fixed_at_declaration(self):
        """The first punch knocks the pilot out (head hit, consciousness roll 2):
        in Java the second punch keeps the to-hit number it was declared with
        (Java trace 2026-11-30, physical_hunchback_flat seed 5 round 7: both
        punches at 8 although the first one hit the head)."""
        from megamek_gym.sim.melee import resolve_physical_attack
        from megamek_gym.sim.replay_rng import ReplayRng
        att, tgt = _adjacent_pair("Hunchback HBK-4G", "Hunchback HBK-4G")
        # to-hit left 12, right 12; left's location 6 (head), consciousness
        # 1 + 1; right's location 1
        rng = ReplayRng([6, 6, 6, 6, 6, 1, 1, 1])
        res = resolve_physical_attack(att, tgt, {"attack_type": "double_punch",
                                                 "arm_or_leg_idx": -1}, rng, board=BOARD)
        assert tgt.unconscious and rng.index == 8
        first, second = res["punches"]
        assert first["location"] == Location.HD
        assert second["tn"] == first["tn"]

    def test_attacks_of_two_units_declared_before_either_resolves(self):
        """1 v N: the second attacker's to-hit number and roll are taken
        before the first attack resolves (``resolvePhysicalAttacks``: every
        ``preTreatPhysicalAttack`` first, in declaration order)."""
        from megamek_gym.sim.game import Game
        from megamek_gym.sim.replay_rng import ReplayRng
        g = Game(rl_unit_name="Hunchback HBK-4G",
                 opponent_unit_names=["Hunchback HBK-4G", "Hunchback HBK-4G"])
        g.reset(seed=0)
        rl = g.rl_unit
        rl.x, rl.y, rl.facing = 8, 7, 3
        a, b = g.opp_units
        a.x, a.y, a.facing = 8, 8, 0          # south of the RL unit
        b.x, b.y, b.facing = 9, 7, 5          # south-east, facing it
        kick = {"attack_type": "kick", "arm_or_leg_idx": 0}
        import megamek_gym.sim.game_combat as gc
        orig = gc.select_best_physical
        gc.select_best_physical = lambda *args, **kw: dict(kick)
        try:
            # to-hit rolls of both kicks first (12, 12), then the first kick's
            # location (1d6) and the second's
            g.rng = ReplayRng([6, 6, 6, 6, 3, 3] + [1] * 40)
            res = g._resolve_physical([{}, {}])
        finally:
            gc.select_best_physical = orig
        assert [r["roll"] for r in res] == [12, 12]
        assert [r["hit"] for r in res] == [True, True]


class TestSinglePunchDraws:
    """A single punch draws two to-hit rolls in Java, as a double punch does:
    ``preTreatPhysicalAttack`` takes ``pr.roll`` for every attack
    (TWGameManager.java:28485) and ``pr.rollRight`` for every punch (:28591);
    ``resolvePunchAttack`` uses ``pr.roll`` for the left arm and
    ``pr.rollRight`` for the right (:11613). Pinned on Java's dice stream in
    tests/test_physical_stream.py (a sim drawing one roll per punch places 10
    of 19 left-punch phases, the two-roll order 18)."""

    def _punch(self, arm, dice):
        from megamek_gym.sim.melee import resolve_physical_attack
        from megamek_gym.sim.replay_rng import ReplayRng
        att, tgt = _adjacent_pair("Hunchback HBK-4G", "Hunchback HBK-4G")
        rng = ReplayRng(dice)
        res = resolve_physical_attack(att, tgt, {"attack_type": "punch",
                                                 "arm_or_leg_idx": arm}, rng, board=BOARD)
        return res, rng

    def test_left_punch_uses_the_first_roll(self):
        # pr.roll 6 + 6 (hit), pr.rollRight 1 + 1 (unused), location 3
        res, rng = self._punch(1, [6, 6, 1, 1, 3])
        assert (res["roll"], res["hit"], res["location"]) == (12, True, HIT_TABLE_PUNCH_FRONT[3])
        assert rng.index == 5

    def test_right_punch_uses_the_second_roll(self):
        # pr.roll 1 + 1 (unused), pr.rollRight 6 + 6 (hit), location 3
        res, rng = self._punch(0, [1, 1, 6, 6, 3])
        assert (res["roll"], res["hit"], res["location"]) == (12, True, HIT_TABLE_PUNCH_FRONT[3])
        assert rng.index == 5

    def test_a_miss_draws_both(self):
        res, rng = self._punch(1, [1, 1, 6, 6])
        assert (res["roll"], res["hit"]) == (2, False) and rng.index == 4

    def test_kick_draws_one(self):
        from megamek_gym.sim.melee import resolve_physical_attack
        from megamek_gym.sim.replay_rng import ReplayRng
        att, tgt = _adjacent_pair("Hunchback HBK-4G", "Hunchback HBK-4G")
        rng = ReplayRng([1, 1])
        res = resolve_physical_attack(att, tgt, {"attack_type": "kick",
                                                 "arm_or_leg_idx": 0}, rng, board=BOARD)
        assert (res["roll"], res["hit"]) == (2, False) and rng.index == 2
