"""Sim rules around ammo bins that run low or dry, and what the empty-bin
cross-validation (tests/test_val_ammo.py) corrected on the way.

Unit tests, no JVM. Each rule here is pinned against Java by a trace in
tests/test_val_ammo.py or, where noted, by the Java source alone.
"""

import random

import pytest

from megamek_gym.reward import hex_distance
from megamek_gym.sim.board import BOARD
from megamek_gym.sim.firing import (
    _apply_critical,
    ammo_conservation_threshold,
    compute_to_hit,
    max_torso_twist,
    select_weapons_under_heat,
    to_hit_probability,
)
from megamek_gym.sim.game import Game
from megamek_gym.sim.los import LosTable
from megamek_gym.sim.princess import _sum_weapon_damage
from megamek_gym.sim.unit import UNIT_TEMPLATES, Location, Unit

URBIE = "UrbanMech UM-R60"


@pytest.fixture(scope="module")
def los_table():
    return LosTable(BOARD)


def _unit(name, entity_id, x, y, facing, owner=0):
    u = Unit(template=UNIT_TEMPLATES[name], entity_id=entity_id, owner=owner)
    u.x, u.y, u.facing = x, y, facing
    return u


def _weapon(u, name):
    return [w.name for w in u.template.weapons].index(name)


class TestAmmoConservation:
    """Port of Princess.calcAmmoConservation (default aggression index 5)."""

    def test_to_hit_probability(self):
        """Java's Compute.oddsAbove table (truncated percentages), not the exact
        fractions: plan utilities are compared on these values."""
        assert to_hit_probability(2) == 1.0
        assert to_hit_probability(7) == pytest.approx(0.583)
        assert to_hit_probability(10) == pytest.approx(0.166)
        assert to_hit_probability(11) == pytest.approx(0.083)
        assert to_hit_probability(12) == pytest.approx(0.0278)
        assert to_hit_probability(13) == 0.0

    @pytest.mark.parametrize("shots, worst_tn_fired", [
        (None, 12),            # energy weapons: "just require a 12 or lower"
        (10, 12), (5, 12), (4, 12),
        (3, 11), (2, 11),      # no TN-12 shot with 3 or fewer rounds
        (1, 10),               # no TN-11 shot with the last round
    ])
    def test_worst_shot_taken(self, shots, worst_tn_fired):
        thr = ammo_conservation_threshold(shots)
        fired = [tn for tn in range(2, 14) if to_hit_probability(tn) > thr]
        assert max(fired) == worst_tn_fired

    def test_exact_threshold_values(self):
        # 0.6 / 44 + 4 / (28 n^2 + 2/3), the Java expression at aggression 5
        assert ammo_conservation_threshold(1) == pytest.approx(0.6 / 44 + 4 / (28 + 2 / 3))
        assert ammo_conservation_threshold(3) == pytest.approx(0.6 / 44 + 4 / (252 + 2 / 3))
        assert ammo_conservation_threshold(None) == 0.01

    def test_last_round_held_at_tn_11(self, los_table):
        """The geometry of ammo_conserve_trace: (3,2) -> (8,12) is a TN-11 AC/10 shot."""
        attacker = _unit(URBIE, 1, 3, 2, 3)
        target = _unit(URBIE, 2, 8, 12, 0, owner=1)
        ac = _weapon(attacker, "AC/10")
        assert compute_to_hit(attacker, target, attacker.template.weapons[ac], BOARD, los_table) == 11
        attacker.ammo_remaining = [2]
        assert ac in select_weapons_under_heat(attacker, target, BOARD, los_table)
        attacker.ammo_remaining = [1]
        assert ac not in select_weapons_under_heat(attacker, target, BOARD, los_table)
        attacker.ammo_remaining = [0]
        assert ac not in select_weapons_under_heat(attacker, target, BOARD, los_table)

    def test_tn_12_held_with_three_rounds(self, los_table):
        attacker = _unit(URBIE, 1, 8, 12, 0)
        target = _unit(URBIE, 2, 3, 2, 3, owner=1)
        ac = _weapon(attacker, "AC/10")
        assert compute_to_hit(attacker, target, attacker.template.weapons[ac], BOARD, los_table) == 12
        attacker.ammo_remaining = [4]
        assert ac in select_weapons_under_heat(attacker, target, BOARD, los_table)
        attacker.ammo_remaining = [3]
        assert ac not in select_weapons_under_heat(attacker, target, BOARD, los_table)

    def test_shots_left_pools_bins(self):
        hbk = _unit("Hunchback HBK-4G", 1, 8, 8, 0)
        ac = _weapon(hbk, "AC/20")
        assert hbk.shots_left_for(ac) == 10          # two bins of five
        assert hbk.shots_left_for(_weapon(hbk, "Medium Laser")) is None


class TestUrbanMechToHit:
    def test_no_low_profile_modifier(self, los_table):
        """Java adds no to-hit modifier for an UrbanMech target (quirks are off, and
        low_profile is a glancing-blow rule): a standing shot in the open is gunnery 4."""
        attacker = _unit(URBIE, 1, 8, 12, 0)
        target = _unit(URBIE, 2, 8, 8, 3, owner=1)
        ac = attacker.template.weapons[_weapon(attacker, "AC/10")]
        assert compute_to_hit(attacker, target, ac, BOARD, los_table) == 4
        assert not any(t.low_profile for t in UNIT_TEMPLATES.values())

    def test_prone_mek_cannot_twist(self, los_table):
        """The geometry of urbie_arc_trace: from (7,7) facing 2 the enemy at (9,5) is in
        the arm arcs only after a torso twist, which a prone mek cannot make."""
        attacker = _unit(URBIE, 1, 7, 7, 2)
        target = _unit(URBIE, 2, 9, 5, 0, owner=1)
        ac = attacker.template.weapons[_weapon(attacker, "AC/10")]
        assert compute_to_hit(attacker, target, ac, BOARD, los_table) is not None
        attacker.prone = True
        assert max_torso_twist(attacker) == 0
        assert compute_to_hit(attacker, target, ac, BOARD, los_table) is None
        # The Small Laser in the left arm still bears (its arc is the mirror image).
        assert _weapon(attacker, "AC/10") not in select_weapons_under_heat(
            attacker, target, BOARD, los_table)

    def test_standing_urbanmech_covers_rear_wedge(self, los_table):
        """Standing, both arm weapons reach every bearing (Java: arm flip + twist)."""
        attacker = _unit(URBIE, 1, 9, 5, 0)
        target = _unit(URBIE, 2, 7, 7, 2, owner=1)
        ac = attacker.template.weapons[_weapon(attacker, "AC/10")]
        assert compute_to_hit(attacker, target, ac, BOARD, los_table) is not None


class TestCrippled:
    """Port of Mek.isCrippled() / Entity.hasViableWeapons()."""

    def test_pristine_units_are_not_crippled(self):
        for name in UNIT_TEMPLATES:
            assert not _unit(name, 1, 8, 8, 0).is_crippled(), name

    def test_dry_ac10_cripples_urbanmech(self):
        u = _unit(URBIE, 1, 8, 8, 0)
        u.ammo_remaining = [1]
        assert u.has_viable_weapons() and not u.is_crippled()
        u.ammo_remaining = [0]
        # Small Laser alone: 3 damage (< 5) and range 3 (< 6)
        assert not u.has_viable_weapons() and u.is_crippled()

    @pytest.mark.parametrize("name", ["Hunchback HBK-4G", "Locust LCT-1V", "Jenner JR7-D",
                                      "Trebuchet TBT-5S"])
    def test_other_units_stay_viable_with_dry_bins(self, name):
        u = _unit(name, 1, 8, 8, 0)
        u.ammo_remaining = [0] * len(u.ammo_remaining)
        assert u.has_viable_weapons() and not u.is_crippled()

    def test_damage_conditions(self):
        u = _unit("Trebuchet TBT-5S", 1, 8, 8, 0)
        u.armor[Location.RL][2] -= 1
        u.armor[Location.LL][2] -= 1
        assert not u.is_crippled()
        u.armor[Location.LA][2] -= 1
        assert u.is_crippled()                       # 3 limbs with internal damage

        u = _unit("Trebuchet TBT-5S", 1, 8, 8, 0)
        for loc in (Location.CT, Location.LT):
            u.armor[loc][2] -= 1
        assert not u.is_crippled()                   # front armor still there
        for loc in (Location.CT, Location.LT):
            u.armor[loc][0] = 0
        assert u.is_crippled()                       # 2 torsos, armor gone + internal damage

        u = _unit("Trebuchet TBT-5S", 1, 8, 8, 0)
        u.loc_destroyed[Location.RT] = True
        assert u.is_crippled()

        u = _unit("Trebuchet TBT-5S", 1, 8, 8, 0)
        u.engine_hits = 1
        assert not u.is_crippled()
        u.gyro_hits = 1
        assert u.is_crippled()
        u.gyro_hits = 2           # upstream Mek.isCrippled: >= 1 each (test_val_crippled.py)
        assert u.is_crippled()
        u.gyro_hits, u.engine_hits = 0, 2
        assert u.is_crippled()

        u = _unit("Trebuchet TBT-5S", 1, 8, 8, 0)
        u.sensor_hits = 2
        assert u.is_crippled()

        u = _unit("Trebuchet TBT-5S", 1, 8, 8, 0)
        assert not u.is_crippled(pilot_hits=3) and u.is_crippled(pilot_hits=4)


class TestDryWeaponInPrincessEstimate:
    """Java FireControl.getMaxDamageAtRange skips weapon.isCrippled() (source reading;
    Princess's path scores are not exact-validated)."""

    def test_dry_ac10_not_counted(self):
        u = _unit(URBIE, 1, 8, 8, 0)
        assert _sum_weapon_damage(u.to_obs_dict(), 4) == 10
        assert _sum_weapon_damage(u.to_obs_dict(), 2) == 13
        u.ammo_remaining = [0]
        assert _sum_weapon_damage(u.to_obs_dict(), 4) == 0
        assert _sum_weapon_damage(u.to_obs_dict(), 2) == 3

    def test_energy_weapons_never_flagged(self):
        u = _unit("Trebuchet TBT-5S", 1, 8, 8, 0)
        u.ammo_remaining = [0] * len(u.ammo_remaining)
        flags = {w["name"]: w["out_of_ammo"] for w in u.to_obs_dict()["weapons"]}
        assert flags["Medium Laser"] is False
        assert all(v for k, v in flags.items() if "LRM" in k or "SRM" in k)


class TestEmptyBinCritSlot:
    """A bin fired dry still occupies a hittable critical slot (Java
    CriticalSlot.isHittable ignores the shot count); source reading."""

    class _PickAmmo:
        def __init__(self):
            self.pools = []

        def choice(self, pool):
            self.pools.append(list(pool))
            # the bin when the pool has one; the explosion's own critical
            # rolls (its structure damage rolls, here 12s) take the first
            return next((p for p in pool if p[0] == "ammo"), pool[0])

        def randint(self, a, b):
            # the pilot's dice of an explosion (two consciousness rolls, the
            # ejection roll; sim/crew.py): all sixes, awake and out safely
            return 6

    def test_dry_bin_absorbs_one_crit(self):
        u = _unit(URBIE, 1, 8, 8, 0)
        u.ammo_remaining = [0]
        before = [list(a) for a in u.armor]
        rng = self._PickAmmo()
        _apply_critical(u, Location.RT, rng)
        assert ("ammo", 0) in rng.pools[0]
        assert u.ammo_slot_hit == [True] and not u.destroyed
        assert [list(a) for a in u.armor] == before          # nothing left to explode
        # The slot is spent: the next crit in the location cannot land on it.
        rng2 = random.Random(0)
        seen = []
        rng2.choice = lambda pool: (seen.append(list(pool)), pool[0])[1]
        _apply_critical(u, Location.RT, rng2)
        assert seen and ("ammo", 0) not in seen[0]

    def test_loaded_bin_still_explodes(self):
        u = _unit(URBIE, 1, 8, 8, 0)
        rng = self._PickAmmo()
        _apply_critical(u, Location.RT, rng)
        assert u.ammo_remaining == [0] and u.ammo_slot_hit == [True]
        assert u.destroyed and u.loc_destroyed[Location.RT]   # 100 points of AC/10 ammo

    def test_explosion_removes_the_unit_whatever_the_damage(self):
        """One AC/10 round (10 damage, RT internal 7) still takes the unit out:
        the pilot auto-ejects on any ammo explosion (Java TWDamageManager;
        Hunchback traces in docs/experiments/2026-11-25-unit-template-crossval.md)."""
        u = _unit(URBIE, 1, 8, 8, 0)
        u.ammo_remaining[0] = 1
        _apply_critical(u, Location.RT, self._PickAmmo())
        assert u.ammo_remaining == [0] and u.destroyed

    def test_dry_bin_crit_does_not_remove_the_unit(self):
        u = _unit(URBIE, 1, 8, 8, 0)
        u.ammo_remaining[0] = 0
        _apply_critical(u, Location.RT, self._PickAmmo())
        assert u.ammo_slot_hit == [True] and not u.destroyed


class TestCrippledPrincessFightsOn:
    """Forced withdrawal is not in the sim, and since 2026-11-25 it is off in the Java
    harness too (``RLGameRunner`` arg ``forcedWithdrawal``, default false; user
    decision, docs/sim-status.md "Forced withdrawal").

    A crippled Princess (here: an UrbanMech whose AC/10 bin is dry) keeps closing and
    fights with the Small Laser and her kicks. tests/test_val_ammo.py
    ``TestPrincessDryBin.test_java_princess_fights_on_by_default`` pins that Java's
    does not withdraw on a game with the same start hexes (her combat posture makes
    her step back some rounds there, T-583); ``test_java_princess_withdraws`` pins
    upstream's withdrawal with the switch on. Until 2026-11-25 this was a strict
    xfail asserting the withdrawal the sim does not have.
    """

    def test_sim_princess_closes_with_a_dry_bin(self):
        game = Game(rl_unit_name=URBIE, opponent_unit_names=URBIE,
                    rl_start=(8, 6), opp_starts=(8, 12), max_rounds=12,
                    rng=random.Random(7))
        game.reset(seed=7)
        opp = game.opp_units[0]
        opp.ammo_remaining = [0]
        assert opp.is_crippled()
        start = hex_distance(game.rl_unit.x, game.rl_unit.y, opp.x, opp.y)
        for _ in range(4):
            if game.terminated or game.truncated:
                break
            rl = game.rl_unit
            stay = [i for i, m in enumerate(game._cached_rl_moves)
                    if (m["dest_x"], m["dest_y"], m["facing"]) == (rl.x, rl.y, rl.facing)
                    and m.get("mp_used", 0) == 0]
            game.step(stay[0] if stay else 0)
        end = hex_distance(game.rl_unit.x, game.rl_unit.y, opp.x, opp.y)
        assert end < start, f"sim Princess went from {start} to {end} hexes with a dry bin"


class TestValidatorChecks:
    """The checks tests/test_val_ammo.py runs on its Java traces (no JVM)."""

    @staticmethod
    def _round(desc, java_tn, sim_tn):
        from tests.sim_validation.test_ammo import AmmoWeaponRound
        return AmmoWeaponRound(round_num=3, owner=0, weapon_name="AC/10", shots_before=1,
                               shots_after=0, java_fireable=True, java_tn=java_tn,
                               java_desc=desc, sim_fireable=True, sim_tn=sim_tn,
                               sim_selected=True)

    def test_listed_sum_reads_signs(self):
        """ammo_empty_trace, seed 2: the target's pilot knocked out, Java's 1 is
        4 - 4 + 1. Read unsigned (the regex before) the terms added up to 9."""
        from tests.sim_validation.test_ammo import listed_sum_errors
        desc = "4 (gunnery skill) - 4 (target immobile) + 1 (target in light woods)"
        assert listed_sum_errors([self._round(desc, 1, 1)]) == []
        assert listed_sum_errors([self._round("4 (gunnery skill)", 4, 4)]) == []

    def test_listed_sum_rejects_a_wrong_sum(self):
        from tests.sim_validation.test_ammo import listed_sum_errors
        desc = "4 (gunnery skill) - 4 (target immobile) + 1 (target in light woods)"
        assert len(listed_sum_errors([self._round(desc, 9, 9)])) == 1     # Java's number off its terms
        assert len(listed_sum_errors([self._round(desc, 1, 5)])) == 1     # the sim off Java's
        assert len(listed_sum_errors([self._round("Target not in arc.", 1, 1)])) == 1   # no terms

    def test_an_attacker_out_cannot_fire(self):
        """validate_ammo_trace's sim side: an unconscious pilot or a shut-down
        unit has no fireable weapon (firing.resolve_volley's gate), as Java's
        firing report says (can_fire false) since the harness stopped waking him."""
        from tests.sim_validation.test_ammo import _can_attack
        u = _unit(URBIE, 1, 7, 7, 2)
        assert _can_attack(u)
        u.immobile = True                  # set_firing_state: Java's ``immobile``
        assert u.unconscious and not _can_attack(u)
        u.unconscious = False
        u.shutdown = True
        assert not _can_attack(u)
