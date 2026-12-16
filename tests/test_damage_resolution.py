"""Weapon-damage resolution rules ported from Java on 2026-11-25 (no JVM).

Each was found by replaying Java's own dice through the sim's firing phase
(``tests/test_val_fire_exchange.py``, the Java comparison); these pin them one
at a time. See docs/experiments/2026-11-25-simultaneous-fire.md.
"""

import pytest

from megamek_gym.sim.board import BOARD
from megamek_gym.sim.firing import (
    _apply_critical_choice,
    _check_critical,
    _destroy_location,
    apply_damage,
    cluster_group_size,
    critical_pool,
    critical_transfer_location,
    declare_fire,
    determine_hit_side,
    resolve_volley,
)
from megamek_gym.sim.los import LosTable, divided_left_better
from megamek_gym.sim.replay_rng import ReplayRng
from megamek_gym.sim.unit import TRANSFER_TABLE, UNIT_TEMPLATES, Location, Unit

HBK, PRETA, TBT, JR7D = ("Hunchback HBK-4G", "Preta C-PRT-O Invictus",
                         "Trebuchet TBT-5S", "Jenner JR7-D")
LCT = "Locust LCT-1V"


@pytest.fixture(scope="module")
def los():
    return LosTable(BOARD)


def _unit(name, eid=1, x=8, y=8, facing=0):
    u = Unit(template=UNIT_TEMPLATES[name], entity_id=eid, owner=eid - 1)
    u.x, u.y, u.facing = x, y, facing
    return u


def _slot(unit, loc, kind, idx):
    return critical_pool(unit, loc).index((kind, idx))


class TestThroughArmorCritical:
    """A location roll of 2 is a *chance* of a critical hit: one roll on the
    critical table, made although the armor holds (Java TWDamageManager:
    ``crits = 1`` on HitData.EFFECT_CRITICAL, one ``criticalEntity`` roll)."""

    def test_roll_is_made_through_intact_armor(self):
        u = _unit(TBT)
        rng = ReplayRng([4, 4, _slot(u, Location.CT, "system", "gyro")])
        dealt = apply_damage(u, Location.CT, 5, rng=rng, is_tac=True)
        assert dealt == 5 and u.armor[Location.CT][2] == u.template.armor[Location.CT][2]
        assert u.gyro_hits == 1 and rng.remaining == 0

    def test_roll_can_fail(self):
        u = _unit(TBT)
        rng = ReplayRng([3, 4])                   # 7: no critical hit
        apply_damage(u, Location.CT, 5, rng=rng, is_tac=True)
        assert u.gyro_hits == 0 and u.engine_hits == 0 and rng.remaining == 0

    def test_no_roll_without_it(self):
        u = _unit(TBT)
        rng = ReplayRng([])
        apply_damage(u, Location.CT, 5, rng=rng, is_tac=False)

    def test_second_roll_for_internal_damage(self):
        u = _unit(TBT)
        u.armor[Location.CT][0] = 0
        rng = ReplayRng([3, 4, 3, 4])             # two rolls, no hit on either
        apply_damage(u, Location.CT, 5, rng=rng, is_tac=True)
        assert rng.remaining == 0

    def test_goes_inward_from_a_location_lost_in_an_earlier_phase(self):
        u = _unit(TBT)
        u.loc_destroyed[Location.RT] = True
        u.armor[Location.RT] = [0, 0, 0]
        rng = ReplayRng([3, 4])
        apply_damage(u, Location.RT, 5, rng=rng, is_tac=True)
        assert rng.remaining == 0                 # rolled on the center torso

    def test_lost_with_a_location_destroyed_this_phase(self):
        """Java: "cannot transfer a through armor crit" from a section destroyed
        earlier in the same phase."""
        u = _unit(TBT)
        u.loc_destroyed[Location.RT] = True
        u.armor[Location.RT] = [0, 0, 0]
        u.locs_lost_this_phase.add(Location.RT)
        rng = ReplayRng([])
        apply_damage(u, Location.RT, 5, rng=rng, is_tac=True)
        u.start_damage_phase()
        assert not u.locs_lost_this_phase


class TestMissileGroups:

    def test_srm_missiles_land_one_by_one(self, los):
        """Java SRMHandler.calculateNumCluster() == 1: every missile rolls its
        own location (LRMs: groups of 5)."""
        a, t = _unit(TBT, 1, 8, 8, 0), _unit(HBK, 2, 8, 6, 3)
        srm = next(i for i, w in enumerate(a.template.weapons) if w.is_cluster)
        assert cluster_group_size(a.template.weapons[srm]) == 1

        class Rng:
            def __init__(self):
                self.calls = 0

            def randint(self, lo, hi):
                self.calls += 1
                return 4                           # 8: a hit, 4 missiles, left torso

            def choice(self, seq):
                return seq[0]

        volley = declare_fire(a, t, BOARD, los, Rng(), weapon_indices=[srm])
        rng = Rng()
        res = resolve_volley(volley, BOARD, rng)
        missiles = res["hits"][0]["missiles"]
        assert missiles == 4
        # cluster roll + one location roll per missile, 2 points each
        assert rng.calls == 2 + 2 * missiles
        lt = t.template.armor[Location.LT][0] - t.armor[Location.LT][0]
        assert lt == 2 * missiles and res["total_damage"] == 2 * missiles

    def test_lrm_groups_of_five(self):
        w = UNIT_TEMPLATES[TBT].weapons[0]._replace(name="LRM 15")
        assert cluster_group_size(w) == 5


def _empty(unit, loc):
    """Hit every critical slot of a location (no reroll: straight from the pool)."""
    while True:
        pool = critical_pool(unit, loc)
        if not pool:
            return
        _apply_critical_choice(unit, loc, *pool[0])


def _dry_hunchback():
    """A Hunchback whose AC/20 bins (the only two slots of its left torso) are dry."""
    u = _unit(HBK)
    u.ammo_remaining = [0] * len(u.ammo_remaining)
    return u


class TestCriticalTransfer:
    """Java ``TWGameManager.criticalEntity``: when every critical slot of the
    location is destroyed (``Entity.canTransferCriticalSlots``) the hits of the
    roll are applied in the location its damage transfers to
    (``Mek.getTransferLocation``). "Destroyed" is a slot hit in an earlier
    phase: ``Entity.applyDamage`` runs when a phase is over. Java comparison:
    ``tests/test_val_fire_exchange.py::TestCriticalTransfer``."""

    def test_pristine_units(self):
        """Only the Locust has a location without a critical slot: both side
        torsos. Every critical hit rolled on one is the center torso's (Java
        duel ``exchange_crit_transfer_bare_locusts``)."""
        for name in UNIT_TEMPLATES:
            u = _unit(name)
            moved = {loc: critical_transfer_location(u, loc) for loc in Location
                     if critical_transfer_location(u, loc) != loc}
            want = ({Location.RT: Location.CT, Location.LT: Location.CT}
                    if name == LCT else {})
            assert moved == want, name

    def test_locust_side_torso_roll_hits_the_engine(self):
        u = _unit(LCT)
        u.armor[Location.RT][0] = 0
        rng = ReplayRng([4, 5, _slot(u, Location.CT, "system", "engine")])
        apply_damage(u, Location.RT, 2, rng=rng)
        assert u.engine_hits == 1 and rng.remaining == 0
        assert u.crit_locs_this_phase == {Location.CT}

    def test_empty_side_torso_passes_the_hits_to_the_center_torso(self):
        u = _dry_hunchback()
        _empty(u, Location.LT)
        assert not u.destroyed and not u.loc_destroyed[Location.LT]     # dry bins: no explosion
        u.start_damage_phase()
        assert critical_transfer_location(u, Location.LT) == Location.CT
        rng = ReplayRng([4, 4, _slot(u, Location.CT, "system", "engine")])
        _check_critical(u, Location.LT, rng)
        assert u.engine_hits == 1 and rng.remaining == 0

    def test_the_number_of_hits_goes_with_the_roll(self):
        """12 on a torso is three hits, all three in the center torso."""
        u = _dry_hunchback()
        _empty(u, Location.LT)
        u.start_damage_phase()
        gyro = _slot(u, Location.CT, "system", "gyro")
        rng = ReplayRng([6, 6, gyro, gyro, gyro])
        _check_critical(u, Location.LT, rng)
        assert u.gyro_hits == 3 and rng.remaining == 0

    def test_through_a_hit_that_reaches_the_structure(self):
        """apply_damage: the roll for internal damage on the emptied torso."""
        u = _dry_hunchback()
        _empty(u, Location.LT)
        u.start_damage_phase()
        u.armor[Location.LT][0] = 0
        rng = ReplayRng([4, 5, _slot(u, Location.CT, "system", "gyro")])
        apply_damage(u, Location.LT, 5, rng=rng)
        assert u.gyro_hits == 1 and rng.remaining == 0
        assert u.armor[Location.CT] == list(u.template.armor[Location.CT])

    def test_slots_hit_this_phase_do_not_transfer(self):
        """Hit is not destroyed: a second roll in the phase stays in the
        location, finds no slot and is lost (Java trace: roll 8 on LT after a
        12 took both bins, ``exchange_crit_transfer_jenner`` round 1)."""
        u = _dry_hunchback()
        rng = ReplayRng([6, 6, 0, 0])            # 12: three hits, two slots
        _check_critical(u, Location.LT, rng)
        assert critical_pool(u, Location.LT) == [] and rng.remaining == 0
        assert critical_transfer_location(u, Location.LT) == Location.LT
        rng = ReplayRng([4, 4])
        _check_critical(u, Location.LT, rng)
        assert rng.remaining == 0
        assert u.engine_hits == 0 and u.gyro_hits == 0
        u.start_damage_phase()                    # next phase: destroyed
        assert critical_transfer_location(u, Location.LT) == Location.CT

    def test_transfer_is_decided_before_the_first_hit(self):
        """One slot left and two hits: the second is lost, not moved inward."""
        u = _dry_hunchback()
        _apply_critical_choice(u, Location.LT, "ammo", 0)
        u.start_damage_phase()
        rng = ReplayRng([5, 5, 0])
        _check_critical(u, Location.LT, rng)
        assert u.ammo_slot_hit == [True, True] and rng.remaining == 0
        assert u.engine_hits == 0 and u.gyro_hits == 0

    def test_limb_to_side_torso_and_on(self):
        u = _dry_hunchback()
        _empty(u, Location.LA)
        u.start_damage_phase()
        assert critical_transfer_location(u, Location.LA) == Location.LT
        rng = ReplayRng([4, 4, 0])
        _check_critical(u, Location.LA, rng)
        assert u.ammo_slot_hit.count(True) == 1 and rng.remaining == 0
        _empty(u, Location.LT)
        # the torso's slots went this phase: the arm's hits stop there
        assert critical_transfer_location(u, Location.LA) == Location.LT
        u.start_damage_phase()
        assert critical_transfer_location(u, Location.LA) == Location.CT
        assert critical_transfer_location(u, Location.LL) == Location.LL    # leg: slots left

    def test_side_torso_destroyed_earlier_passes_hits_on(self):
        """A location destroyed in an earlier phase has only destroyed slots and
        passes the hits on; one destroyed in this phase that still had a slot
        not already destroyed has that slot *hit* (Entity.destroyLocation sets
        hit, not destroyed) and keeps (loses) the hits."""
        u = _unit(HBK)
        _empty(u, Location.RL)
        u.loc_destroyed[Location.RT] = True
        u.armor[Location.RT] = [0, 0, 0]
        _destroy_location(u, Location.RT)
        assert critical_transfer_location(u, Location.RL) == Location.RL    # leg hit this phase
        u.crit_locs_this_phase.discard(Location.RL)
        assert critical_transfer_location(u, Location.RL) == Location.RT    # torso lost this phase
        rng = ReplayRng([4, 4])
        _check_critical(u, Location.RL, rng)
        assert rng.remaining == 0 and u.engine_hits == 0 and u.gyro_hits == 0
        u.start_damage_phase()
        assert critical_transfer_location(u, Location.RL) == Location.CT

    def test_torso_destroyed_this_phase_without_a_slot_left_passes_hits_on(self):
        """Java canTransferCriticalSlots looks only at slots: a side torso
        destroyed this phase whose every ever-hittable slot was already
        destroyed (the Locust's have none at all) transfers like one lost
        earlier.  Locust leg with all slots hit in earlier rounds, side torso
        destroyed earlier this phase: the leg's hits go to the center torso."""
        u = _unit("Locust LCT-1V")
        assert critical_pool(u, Location.LT) == []
        _empty(u, Location.LL)
        u.start_damage_phase()
        assert critical_transfer_location(u, Location.LL) == Location.CT    # intact, slotless torso
        u.loc_destroyed[Location.LT] = True
        u.armor[Location.LT] = [0, 0, 0]
        _destroy_location(u, Location.LT)
        assert Location.LT in u.locs_lost_this_phase
        assert Location.LT not in u.crit_locs_this_phase
        assert critical_transfer_location(u, Location.LL) == Location.CT
        rng = ReplayRng([4, 4, _slot(u, Location.CT, "system", "gyro")])
        _check_critical(u, Location.LL, rng)
        assert u.gyro_hits == 1 and rng.remaining == 0

    def test_head_and_center_torso_keep_their_hits(self):
        """Mek.getTransferLocation: LOC_DESTROYED for both."""
        u = _unit(HBK)
        _empty(u, Location.HD)
        _empty(u, Location.CT)
        u.start_damage_phase()
        assert critical_transfer_location(u, Location.HD) == Location.HD
        assert critical_transfer_location(u, Location.CT) == Location.CT

    def test_twelve_on_an_emptied_limb_still_blows_it_off(self):
        """The limb goes before the transfer is looked at."""
        u = _dry_hunchback()
        _empty(u, Location.LA)
        u.start_damage_phase()
        rng = ReplayRng([6, 6])
        _check_critical(u, Location.LA, rng)
        assert u.loc_destroyed[Location.LA] and rng.remaining == 0
        assert u.ammo_slot_hit == [False, False]

    def test_phase_tracking(self):
        u = _unit(HBK)
        _apply_critical_choice(u, Location.CT, "system", "gyro")
        assert u.crit_locs_this_phase == {Location.CT}
        u.start_damage_phase()
        assert u.crit_locs_this_phase == set()
        _apply_critical_choice(u, Location.RA, "weapon", 2)
        u.clear_turn_state()
        assert u.crit_locs_this_phase == set()


class TestBlownOff:

    @pytest.mark.parametrize("loc", [Location.RA, Location.LA, Location.RL, Location.LL])
    def test_limb_is_blown_off_on_a_twelve(self, loc):
        """Java criticalEntity: a roll of 12 on an arm or leg blows the limb off
        (three critical hits only on a torso)."""
        u = _unit(HBK)
        rng = ReplayRng([6, 6])
        _check_critical(u, loc, rng)
        assert u.loc_destroyed[loc] and u.armor[loc] == [0, 0, 0]
        assert rng.remaining == 0 and not u.destroyed
        assert all(u.weapon_destroyed[i] for i, w in enumerate(u.template.weapons)
                   if w.location == loc)
        if loc in (Location.RL, Location.LL):
            assert ("leg destroyed", None) in u.pending_psrs

    def test_blown_off_leg_keeps_its_heat_sinks(self):
        """Java trace 2026-11-30 (physical_hunchback_hill): a Hunchback whose left
        leg (two sinks) a kick's critical 12 blew off reports heat capacity 13
        in every later observation. Entity.destroyLocation(loc, true) marks the
        mounts missing, not hit (Entity.java:12518-12527, 12548-12549), and
        Mek.getHeatCapacity skips only destroyed / breached sinks (Mek.java:1576).
        The slots are gone (nothing left to hit) and the leg's jump jets too
        (Mek.getJumpMP counts operable mounts only)."""
        u = _unit(HBK)
        _check_critical(u, Location.LL, ReplayRng([6, 6]))
        assert u.loc_destroyed[Location.LL] and Location.LL in u.blown_off_locs
        assert u.heat_capacity == 13 and u.heat_sinks_destroyed == 0
        assert u.heat_sink_slots_remaining[Location.LL] == 0
        assert u.blown_off_sinks == {Location.LL: 2}

    def test_blown_off_leg_sinks_count_in_depth_one_water(self):
        """Mek.sinksUnderwater (standing in depth 1) counts the leg sinks that
        are not destroyed or breached (Mek.java:1650-1652): a missing one
        counts. Leg destroyed by damage: its sinks do not."""
        from megamek_gym.sim.heat import compute_water_heat_bonus
        u = _unit(HBK)
        _check_critical(u, Location.LL, ReplayRng([6, 6]))
        assert compute_water_heat_bonus(u, 1) == 4
        v = _unit(HBK)
        v.armor[Location.LL] = [0, 0, 1]
        apply_damage(v, Location.LL, 5, rng=ReplayRng([1, 1] * 4))
        assert compute_water_heat_bonus(v, 1) == 2

    def test_blown_off_leg_sink_hit_before_stays_destroyed(self):
        """A sink a critical hit destroyed before the leg was blown off stays
        destroyed (the mount was destroyed, not missing)."""
        u = _unit(HBK)
        u.heat_sink_slots_remaining[Location.LL] = 1
        u.heat_sinks_destroyed = 1
        _check_critical(u, Location.LL, ReplayRng([6, 6]))
        assert u.heat_capacity == 12 and u.blown_off_sinks == {Location.LL: 1}

    def test_arm_taken_by_a_side_torso_keeps_its_heat_sinks(self):
        """Java blows the arm of a destroyed side torso off
        (Entity.destroyLocation's dependent location, destroyLocation(dep, true)):
        sinks mounted in it keep dissipating; the torso's own sinks, destroyed
        by damage, do not (no sim unit mounts sinks in an arm: the rule on a
        made-up slot table)."""
        u = _unit(HBK)
        u.heat_sink_slots_remaining[Location.LA] = 1      # one sink in the arm
        u.armor[Location.LT] = [0, 0, 1]
        apply_damage(u, Location.LT, 5, rng=ReplayRng([1, 1] * 4))
        assert u.loc_destroyed[Location.LT] and u.loc_destroyed[Location.LA]
        assert u.blown_off_sinks == {Location.LA: 1}
        assert u.heat_sinks_destroyed == 0

    def test_leg_destroyed_by_damage_loses_its_heat_sinks(self):
        """The other way to lose a leg: Java marks the mounts hit, destroyed at
        the phase end (Java trace 2026-11-25: a Trebuchet 18 -> 16)."""
        u = _unit(HBK)
        u.armor[Location.LL] = [0, 0, 1]
        apply_damage(u, Location.LL, 5, rng=ReplayRng([1, 1] * 4))
        assert u.loc_destroyed[Location.LL] and Location.LL not in u.blown_off_locs
        assert u.heat_capacity == 11

    def test_leg_at_zero_structure_is_not_blown_off(self):
        """A hit that takes a leg's last structure and rolls a 12: Java blows a
        leg off only while ``getInternal(loc) > 0`` (TWGameManager.java:23064-23066);
        the structure is already 0 at the roll (TWDamageManager.java:1007), so
        the leg is destroyed by damage after the rolls: slots hit, not missing.
        No critical hit; its sinks are lost (capacity 13 -> 11); the phase's
        piloting roll has no +2 for its hip (Java trace 2026-12-09,
        tests/test_physical_replay_games.py: base 5, not 7)."""
        u = _unit(HBK)
        u.armor[Location.LL] = [0, 0, 1]
        rng = ReplayRng([6, 6])
        apply_damage(u, Location.LL, 5, rng=rng)
        assert rng.remaining == 0
        assert u.loc_destroyed[Location.LL] and Location.LL not in u.blown_off_locs
        assert u.blown_off_this_phase == set() and u.blown_off_sinks == {}
        assert u.heat_capacity == 11
        assert u.pending_psrs.count(("leg destroyed", None)) == 1
        assert u.base_piloting_target() == u.template.piloting

    def test_leg_with_structure_is_blown_off(self):
        """The same 12 on a leg that keeps structure (a through-armor roll):
        blown off, slots missing at once (+2 for its hip this phase), sinks
        kept."""
        u = _unit(HBK)
        rng = ReplayRng([6, 6])
        apply_damage(u, Location.LL, 1, rng=rng, is_tac=True)
        assert rng.remaining == 0 and Location.LL in u.blown_off_this_phase
        assert u.heat_capacity == 13 and u.base_piloting_target() == u.template.piloting + 2

    def test_arm_at_zero_structure_is_blown_off(self):
        """An arm goes on a 12 whatever its structure: Java calls
        ``destroyLocation(loc, true)`` unconditionally (TWGameManager.java:23097),
        and the location is not destroyed yet at the roll."""
        u = _unit(HBK)
        u.armor[Location.LA] = [0, 0, 1]
        apply_damage(u, Location.LA, 5, rng=ReplayRng([6, 6]))
        assert u.loc_destroyed[Location.LA] and Location.LA in u.blown_off_locs

    @pytest.mark.parametrize("loc", [Location.LA, Location.LL])
    def test_second_twelve_does_not_blow_off_again(self, loc):
        """Through-armor and internal rolls of one hit, both 12: the limb goes
        on the first; the second finds it gone (``destroyLocation`` returns on a
        location already destroyed, Entity.java:12487-12489; a blown-off leg's
        ``getInternal`` is not above 0): no second "leg destroyed" roll."""
        u = _unit(HBK)
        u.armor[loc] = [0, 0, 5]
        rng = ReplayRng([6, 6, 6, 6])
        apply_damage(u, loc, 2, rng=rng, is_tac=True)
        assert rng.remaining == 0 and loc in u.blown_off_locs
        assert u.pending_psrs.count(("leg destroyed", None)) == (loc == Location.LL)

    def test_control_old_rule_blows_the_leg_off(self, monkeypatch):
        """Seeded error: the rule before 2026-12-09 (every limb blown off on a
        12) gives the leg at 0 structure the blown-off state the test above
        rules out."""
        from megamek_gym.sim import firing
        monkeypatch.setattr(firing, "limb_blows_off", lambda t, loc: not t.loc_destroyed[loc])
        u = _unit(HBK)
        u.armor[Location.LL] = [0, 0, 1]
        apply_damage(u, Location.LL, 5, rng=ReplayRng([6, 6]))
        assert Location.LL in u.blown_off_locs
        assert u.base_piloting_target() == u.template.piloting + 2

    def test_nothing_transfers_out_of_a_destroyed_head(self):
        """Java Mek.getTransferLocation(head) is LOC_DESTROYED."""
        assert TRANSFER_TABLE[Location.HD] is None
        u = _unit(HBK)
        u.loc_destroyed[Location.HD] = True
        u.armor[Location.HD] = [0, 0, 0]
        u.destroyed = True
        before = [list(v) for v in u.armor]
        assert apply_damage(u, Location.HD, 10, rng=ReplayRng([])) == 0
        assert u.armor == before


class TestDestroyedLocationReadsEmpty:
    """T-201: a destroyed location has nothing left, whatever the hit used.

    Java ``Entity.destroyLocation`` marks a location destroyed by damage
    ARMOR_DOOMED (front armor, rear armor, structure; Entity.java:12494-12500;
    ARMOR_DESTROYED from ``applyDamage`` on, :7418-7422), and a blown-off one
    reads ARMOR_DESTROYED / ARMOR_DOOMED through ``Mek.getArmor`` /
    ``getInternal`` (Mek.java:1771-1776, 6305-6309); ``getTotalArmor`` /
    ``getTotalInternal`` count positive values only (Entity.java:4052-4062,
    4157-4165). The sim's form is [0, 0, 0]; before, the armor a hit did not use
    (the rear of a torso hit from the front, the front of one hit from behind,
    a head's armor under a critical 12) stayed and reached the observation, the
    reward totals and Princess's estimates. The stored Java records check the
    same in ``fire_exchange`` / ``physical_exchange`` / ``breach_replay``
    (no location masked)."""

    def test_torso_hit_from_the_front_loses_its_rear_armor(self):
        u = _unit(HBK)
        u.armor[Location.RT] = [3, 4, 5]
        # internal damage: one critical roll (2: none)
        apply_damage(u, Location.RT, 8, rng=ReplayRng([1, 1]))
        assert u.loc_destroyed[Location.RT] and u.armor[Location.RT] == [0, 0, 0]
        rt = next(a for a in u.to_obs_dict()["armor"] if a["location"] == "RT")
        assert (rt["armor"], rt["rear_armor"], rt["internal"]) == (0, 0, 0)
        assert u.armor[Location.RA] == [0, 0, 0]          # the arm goes with it

    def test_torso_hit_from_behind_loses_its_front_armor(self):
        u = _unit(HBK)
        u.armor[Location.LT] = [20, 2, 4]
        apply_damage(u, Location.LT, 6, rear=True, rng=ReplayRng([1, 1]))
        assert u.loc_destroyed[Location.LT] and u.armor[Location.LT] == [0, 0, 0]

    def test_damage_beyond_the_location_transfers_unchanged(self):
        """Only the location's own leftovers go: the transfer is as before."""
        u = _unit(HBK)
        u.armor[Location.RT] = [0, 4, 2]
        apply_damage(u, Location.RT, 5, rng=ReplayRng([1, 1, 1, 1]))
        assert u.armor[Location.RT] == [0, 0, 0]
        assert u.armor[Location.CT] == [23, 5, 16]

    def test_head_blown_off_by_a_twelve(self):
        """Java ``criticalEntity`` on the head: ``destroyLocation(HD, true)``
        (TWGameManager.java:23111-23117), a blown-off head: no armor left
        (``Mek.getArmor``), in the sim's blown-off list. The Java-reachable
        path: the hit takes head structure, and the critical roll that internal
        damage earns is a 12. The sim kept the head's armor and zeroed only its
        structure. On Java's dice: test_val_fire_exchange.py::TestHeadBlownOff
        (two hold duels, T-204)."""
        u = _unit(HBK)
        u.armor[Location.HD] = [1, 0, 3]
        rng = ReplayRng([6, 6])
        apply_damage(u, Location.HD, 2, rng=rng)   # 1 armor, 1 structure
        assert rng.remaining == 0 and u.destroyed
        assert u.armor[Location.HD] == [0, 0, 0]
        assert Location.HD in u.blown_off_locs and Location.HD in u.blown_off_this_phase

    def test_ammo_explosion_destroys_the_location_whole(self):
        """An ammunition explosion is damage to the structure (Java
        damageEntity with ``damageIS``; the location then goes through
        ``destroyLocation``, TWDamageManager.java:1166-1171): the Preta's left
        torso (CASE) loses its armor too."""
        import random
        u = _unit(PRETA)
        bin_idx = next(i for i, a in enumerate(u.template.ammo) if a.location == Location.LT)
        _apply_critical_choice(u, Location.LT, "ammo", bin_idx, random.Random(1))
        assert u.loc_destroyed[Location.LT] and u.armor[Location.LT] == [0, 0, 0]
        assert u.armor[Location.LA] == [0, 0, 0]


class TestRollsOnALostLocation:
    """A critical roll on a location lost earlier in the same damage
    application. Java rolls every critical roll the hit owes the location: the
    ``getInternal != ARMOR_DESTROYED`` guard of ``dealSpecialCritEffects``
    (TWDamageManager.java:3014-3016) is read once before the loop, and a
    location lost this phase is ``ARMOR_DOOMED`` anyway (Mek.java:6305-6311).
    In ``criticalEntity`` the roll is made (TWGameManager.java:22991), then the
    transfer check: a blown-off limb's slots are *missing*, not destroyed
    (Entity.destroyLocation, Entity.java:12524-12534), a limb destroyed by
    damage has them *hit* (:12546), so ``canTransferCriticalSlots``
    (Entity.java:5546-5553) is false and the hits stay; the location has no
    hittable slot (``CriticalSlot.isHittable``: not hit, destroyed or missing,
    CriticalSlot.java:161-163), so ``getHittableCriticalSlots`` is 0 and the
    loop breaks before drawing a slot (TWGameManager.java:23179-23186).
    Reviewer's probe 2026-12-09: Hunchback left arm, through-armor roll 12
    then 8 -- the sim hit the shoulder."""

    @pytest.mark.parametrize("second", [[4, 4], [5, 5], [6, 6]])
    def test_roll_after_the_arm_is_blown_off_hits_nothing(self, second):
        u = _unit(HBK)
        u.armor[Location.LA] = [0, 0, 5]
        rng = ReplayRng([6, 6] + second)        # no slot index: none is drawn
        apply_damage(u, Location.LA, 2, rng=rng, is_tac=True)
        assert rng.remaining == 0 and Location.LA in u.blown_off_locs
        assert not any(u.shoulder_destroyed + u.upper_arm_destroyed
                       + u.lower_arm_destroyed + u.hand_destroyed)
        assert u.ammo_slot_hit == [False, False]          # nothing moved to LT
        assert u.crit_locs_this_phase == {Location.LA}

    def test_roll_after_the_leg_is_blown_off_hits_nothing(self):
        u = _unit(HBK)
        u.armor[Location.LL] = [0, 0, 5]
        rng = ReplayRng([6, 6, 5, 5])
        apply_damage(u, Location.LL, 2, rng=rng, is_tac=True)
        assert rng.remaining == 0 and Location.LL in u.blown_off_locs
        assert u.hip_hits == [False, False] and u.leg_actuator_hits == [0, 0]
        assert u.pending_psrs == [("leg destroyed", None)]

    def test_roll_after_the_head_is_blown_off_hits_nothing(self):
        u = _unit(HBK)
        u.armor[Location.HD] = [0, 0, 3]
        rng = ReplayRng([6, 6, 4, 4])
        apply_damage(u, Location.HD, 1, rng=rng, is_tac=True)
        assert rng.remaining == 0 and u.loc_destroyed[Location.HD]
        assert (u.sensor_hits, u.life_support_hits, u.cockpit_hits) == (0, 0, 0)

    def test_blown_off_arm_keeps_its_hits_in_the_phase(self):
        """Missing slots never count as destroyed: no transfer to the torso."""
        u = _unit(HBK)
        _check_critical(u, Location.LA, ReplayRng([6, 6]))
        assert critical_transfer_location(u, Location.LA) == Location.LA

    @pytest.mark.parametrize("name", [HBK, PRETA, TBT, JR7D, LCT, "UrbanMech UM-R60"])
    def test_a_destroyed_location_has_no_hittable_slot(self, name):
        for loc in Location:
            u = _unit(name)
            u.armor[loc] = [0, 0, 0]
            u.loc_destroyed[loc] = True
            _destroy_location(u, loc)
            assert critical_pool(u, loc) == [], loc

    def test_control_old_pool_hits_the_shoulder(self, monkeypatch):
        """Seeded error: the pool before the fix (a destroyed location's
        actuators still listed) draws a slot on the second roll."""
        from megamek_gym.sim import firing
        monkeypatch.setattr(firing, "critical_pool", firing.location_slots)
        u = _unit(HBK)
        u.armor[Location.LA] = [0, 0, 5]
        gone = _unit(HBK)
        _check_critical(gone, Location.LA, ReplayRng([6, 6]))
        pool = firing.location_slots(gone, Location.LA)    # the arm's weapon went
        rng = ReplayRng([6, 6, 4, 4, pool.index(("system", "shoulder"))])
        apply_damage(u, Location.LA, 2, rng=rng, is_tac=True)
        assert rng.remaining == 0 and u.shoulder_destroyed[1]


class TestSlotsOfADestroyedUnit:
    """A critical slot is hittable until it is hit (``CriticalSlot.isHittable``,
    CriticalSlot.java:161-163: hittable, not hit, destroyed or missing): the
    third engine hit destroys the unit, and the rest of the roll's hits (and
    the next roll's) can land on the engine again, or on the cockpit. Java
    trace 2026-12-09 (the physical_trebuchet_jenner set of that day, ``w2_g06_s1``): a
    12 on the center torso of a Jenner with two engine hits applies gyro,
    engine, engine."""

    def _jenner_two_engine_hits(self):
        u = _unit(JR7D)
        u.engine_hits = 2
        u.engine_slot_hits[Location.CT] = 2
        return u

    def test_engine_slots_stay_after_the_third_hit(self):
        u = self._jenner_two_engine_hits()
        _apply_critical_choice(u, Location.CT, "system", "engine")
        assert u.engine_hits == 3 and u.destroyed
        assert critical_pool(u, Location.CT).count(("system", "engine")) == 3

    def test_twelve_on_the_center_torso_hits_the_engine_twice(self):
        u = self._jenner_two_engine_hits()
        pool = critical_pool(u, Location.CT)
        gyro = pool.index(("system", "gyro"))
        rng = ReplayRng([6, 6, gyro, pool.index(("system", "engine")) - 1,
                         pool.index(("system", "engine")) - 1])
        _check_critical(u, Location.CT, rng)
        assert rng.remaining == 0
        assert (u.gyro_hits, u.engine_hits, u.engine_slot_hits[Location.CT]) == (1, 4, 4)

    def test_side_torso_engine_slots_stay(self):
        """A Preta's light engine: two slots per side torso, hittable after
        three engine hits."""
        u = _unit(PRETA)
        u.engine_hits = 3
        u.destroyed = True
        assert critical_pool(u, Location.LT).count(("system", "engine")) == 2

    def test_cockpit_stays_hittable_until_hit(self):
        u = _unit(HBK)
        u.destroyed = True
        assert ("system", "cockpit") in critical_pool(u, Location.HD)
        _apply_critical_choice(u, Location.HD, "system", "cockpit")
        assert ("system", "cockpit") not in critical_pool(u, Location.HD)

    def test_control_old_pool_drops_the_engine(self, monkeypatch):
        """Seeded error: the pool before 2026-12-09 (no engine slot once the
        unit has three engine hits) has nothing for Java's fourth engine hit."""
        from megamek_gym.sim import firing
        orig = firing.critical_pool
        monkeypatch.setattr(firing, "critical_pool", lambda t, loc: [
            e for e in orig(t, loc) if not (e == ("system", "engine") and t.engine_hits >= 3)])
        u = self._jenner_two_engine_hits()
        _apply_critical_choice(u, Location.CT, "system", "engine")
        assert ("system", "engine") not in firing.critical_pool(u, Location.CT)


class TestPartialCover:

    def test_leg_hits_strike_the_cover(self, los):
        """With partial cover (+1 to hit) a hit located on a leg does nothing
        to the unit (Java Mek.removePartialCoverHits, horizontal cover)."""
        pair = next(((ax, ay, tx, ty)
                     for ax in range(BOARD.width) for ay in range(BOARD.height)
                     for tx in range(BOARD.width) for ty in range(BOARD.height)
                     if 2 <= BOARD.hex_distance(ax, ay, tx, ty) <= 4
                     and los.has_los(ax, ay, tx, ty)
                     and los.has_partial_cover(ax, ay, tx, ty)
                     and BOARD.water_depth(tx, ty) == 0), None)
        assert pair is not None
        ax, ay, tx, ty = pair
        from megamek_gym.sim.princess import _hex_direction

        for covered in (True, False):
            a = _unit(HBK, 1, ax, ay, _hex_direction(ax, ay, tx, ty))
            t = _unit(HBK, 2, tx, ty, _hex_direction(tx, ty, ax, ay))
            ml = [i for i, w in enumerate(a.template.weapons) if w.name == "Medium Laser"]
            volley = declare_fire(a, t, BOARD, los, ReplayRng([6, 6] * len(ml)),
                                  weapon_indices=ml)
            assert volley.shots and volley.cover
            volley.shots[:] = [s._replace(roll=12) for s in volley.shots]
            volley.cover = covered
            assert volley.side == "front"
            before = [list(v) for v in t.armor]
            # location roll 4 + 5 = 9: left leg on the front table
            res = resolve_volley(volley, BOARD, ReplayRng([4, 5] * len(volley.shots)))
            if covered:
                assert t.armor == before and res["total_damage"] == 0
                assert all(h.get("cover") for h in res["hits"])
            else:
                assert t.armor[Location.LL][0] == before[Location.LL][0] - 5 * len(volley.shots)

    def test_prone_target_has_no_cover(self, los):
        from megamek_gym.sim.firing import target_has_partial_cover
        a, t = _unit(HBK, 1, 8, 8, 0), _unit(HBK, 2, 8, 6, 3)
        assert not target_has_partial_cover(a, t, BOARD, los)


class TestHitTable:
    """Java Entity.sideTable for a mek: rear is the 60 degrees behind the unit,
    left and right the 60 degrees either side of it, front the other 180."""

    def _side(self, facing, ax, ay, tx=8, ty=8):
        return determine_hit_side(_unit(HBK, 1, ax, ay, 0), _unit(HBK, 2, tx, ty, facing), BOARD)

    def test_straight_lines(self):
        # Attacker due south of a target at (8, 8); the target's facing turns.
        # Direction of the attack off the facing: 180, 120, 60, 0, 300, 240.
        sides = [self._side(f, 8, 11) for f in range(6)]
        assert sides == ["rear", "right", "front", "front", "front", "left"]

    def test_front_table_reaches_ninety_degrees(self):
        """The sim used 60 degrees either side for the front table and 120
        behind for the rear: an attacker two hexsides off the back of the unit
        hit the rear armor. Java: the side table."""
        assert self._side(1, 8, 11) == "right"       # 120 degrees
        assert self._side(5, 8, 11) == "left"        # 240 degrees
        assert self._side(2, 8, 11) == "front"       # 60 degrees

    def test_same_hex_is_front(self):
        assert self._side(0, 8, 8) == "front"

    # What Java did on these Woodland hex pairs (attacker hex, target hex) with
    # the attack 90 / 150 / 210 / 270 degrees off the target's facing: the hit
    # table of every hit in the seven ``boundary_*`` duels of
    # tests/test_val_fire_exchange.py::TestHitTableBoundary (2026-11-25, 15
    # firing phases each). Left of the line better for the defender: the tables
    # shift one way (right, rear, left, front), right better: the other (front,
    # right, rear, left), neither: Java's defaults.
    JAVA_BOUNDARY_SIDES = {
        "boundary_woods_left": ("right", "rear", "left", "front"),
        "boundary_woods_right": ("front", "right", "rear", "left"),
        "boundary_hill_left": ("right", "rear", "left", "front"),
        "boundary_hill_right": ("front", "right", "rear", "left"),
        "boundary_edge_right": ("front", "right", "rear", "left"),
        "boundary_edge_left": ("right", "rear", "left", "front"),
        "boundary_open": ("front", "right", "left", "front"),
    }

    @pytest.mark.parametrize("name", list(JAVA_BOUNDARY_SIDES))
    def test_boundary_line_takes_the_defenders_side(self, name):
        """Exactly between two tables (a line along hex edges) the side the
        line is drawn on decides: woods, or a hex above the target's floor, on
        one side of it make that side "better" for the defender. Expected
        values are Java's (see ``JAVA_BOUNDARY_SIDES``), not the sim's."""
        from tests.sim_validation.fire_exchange import BOUNDARY_FIXTURES, boundary_facings
        (ax, ay), (tx, ty) = BOUNDARY_FIXTURES[name]
        sides = tuple(self._side(f, ax, ay, tx, ty) for f in boundary_facings((ax, ay), (tx, ty)))
        assert sides == self.JAVA_BOUNDARY_SIDES[name]


class TestDividedLineGeometry:
    """Lines that run between two hexes: Java's ``Coords.intervening(split)``
    keeps the hexes that are off the board, so the list is always source, then
    (left, right, centre) per step."""

    def test_line_along_the_board_edge_keeps_off_board_hexes(self):
        from megamek_gym.sim.los import _intervening_split
        assert _intervening_split(0, 0, 2, 0) == [(0, 0), (1, -1), (1, 0), (2, 0)]
        line = _intervening_split(0, 0, 4, 0)
        assert line == [(0, 0), (1, -1), (1, 0), (2, 0), (3, -1), (3, 0), (4, 0)]
        # South edge, odd columns: the off-board hex is the other one of the pair.
        line = _intervening_split(1, 16, 3, 16)
        assert len(line) == 4 and (2, 17) in line and (2, 16) in line

    def test_every_divided_line_is_whole_triplets(self):
        from megamek_gym.sim.los import _degree, _intervening_split
        for x1 in range(BOARD.width):
            for y1 in range(BOARD.height):
                for x2 in range(BOARD.width):
                    for y2 in (0, 1, 8, 15, 16):
                        if (x1, y1) != (x2, y2) and _degree(x1, y1, x2, y2) % 60 == 30:
                            line = _intervening_split(x1, y1, x2, y2)
                            assert len(line) % 3 == 1 and line[-1] == (x2, y2), (x1, y1, x2, y2)

    def test_woods_beside_an_edge_line_count(self, los):
        """(8,0) <-> (10,0) on Woodland: light woods at (9,0), the other hex of
        the pair is off the board. Java: +1 to hit both ways, and the woods'
        side is the defender's (``boundary_edge_*`` duels). With off-board
        hexes dropped the sim took the woods for the centre hex of a pair that
        was never scored: +0, neither side better."""
        assert los.terrain_modifier(8, 0, 10, 0) == 1
        assert los.terrain_modifier(10, 0, 8, 0) == 1
        assert divided_left_better(BOARD, 8, 0, 10, 0) == 0
        assert divided_left_better(BOARD, 10, 0, 8, 0) == 1
        assert divided_left_better(BOARD, 0, 0, 2, 0) == 2      # open ground, was not evaluated

    def test_target_height_is_floor_plus_elevation(self):
        """``Entity.sideTable`` draws the line to ``curHex.floor() +
        getElevation()``: a mek standing in depth-1 water is at the hex level
        minus 2 (floor = level - 1, elevation = -1), so a hex one below the
        surface beside the line blocks that side. No such pair with line of
        sight exists on the five supported boards within 3 hexes (roofs: only
        on buildings no supported mek can stand on), hence a synthetic board."""
        from megamek_gym.sim.board import Board, HexData, Terrain
        from megamek_gym.sim.los import _intervening_split
        _, left, right, _ = _intervening_split(2, 2, 4, 2)
        hexes = {(x, y): HexData(0, Terrain.CLEAR) for x in range(7) for y in range(6)}
        hexes[(4, 2)] = HexData(0, Terrain.WATER, 1)
        hexes[left] = HexData(-1, Terrain.CLEAR)
        hexes[right] = HexData(-2, Terrain.CLEAR)
        board = Board(7, 6, hexes)
        assert divided_left_better(board, 2, 2, 4, 2) == 1
        # The same hexes around a target on dry ground at level 0: neither blocks.
        hexes[(4, 2)] = HexData(0, Terrain.CLEAR)
        assert divided_left_better(Board(7, 6, hexes), 2, 2, 4, 2) == 2
