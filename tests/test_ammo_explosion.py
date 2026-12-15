"""Ammunition explosion damage: the rule, against the Java source.

Java ``explodeEquipment`` (TWGameManager.java:24150-24366) deals the pilot two
hits (:24323-24351), then ``damageEntity(en, new HitData(loc), damage,
ammoExplosion=true)`` (:24291, 24358). In ``TWDamageManager.damageMek`` an
auto-ejecting mek ejects first (:732-740); the loop then skips the armor in
every location (``applyEntityArmorDamage``: ``!ammoExplosion``, :3342), the
structure takes the damage and owes a critical roll whenever there is
structure to hit (:903-943, the roll at :1152 before ``destroyLocation`` at
:1170), the rest moves inward unless the location has CASE (:1098-1107), a
destroyed center torso destroys the unit and dooms a crew that did not eject
before that location's critical rolls (:1026-1094), and the structure taken
counts toward the phase's 20-damage piloting roll (:933, :1009).

The sim: ``firing.apply_damage(.., ammo_explosion=True)`` from
``firing._apply_critical_choice``. The rule on Java's own dice: the stored
explosions in ``test_physical_replay_games.py`` (``test_explosions_replayed``
and the seeded-error controls there).
"""

from __future__ import annotations

from contextlib import contextmanager

from megamek_gym.sim import firing
from megamek_gym.sim.firing import _apply_critical_choice, apply_damage
from megamek_gym.sim.heat import check_overheat
from megamek_gym.sim.replay_rng import ReplayRng
from megamek_gym.sim.unit import UNIT_TEMPLATES, Location, Unit

HBK, PRETA, JR7D, LCT = ("Hunchback HBK-4G", "Preta C-PRT-O Invictus", "Jenner JR7-D",
                         "Locust LCT-1V")


def _unit(name):
    return Unit(UNIT_TEMPLATES[name], entity_id=0, owner=0)


@contextmanager
def _crit_rolls(calls):
    """Record each critical roll's location; roll nothing."""
    orig = firing._check_critical
    firing._check_critical = lambda target, loc, rng=None, board=None: calls.append(loc)
    try:
        yield
    finally:
        firing._check_critical = orig


def _bin(u, loc):
    return next(i for i, b in enumerate(u.template.ammo) if b.location == loc)


# pilot dice of an explosion on an auto-ejecting mek: two consciousness rolls
# (pass), the ejection roll (12)
_PILOT = [6, 6, 6, 6, 6, 6]


class TestArmorSkipped:
    def test_every_location_of_the_chain(self):
        """One AC/20 round (20) in the Hunchback's left torso: 12 structure
        there, 8 in the center torso, no armor anywhere (:3342), no armor
        overshoot flag (Java's armor block, the -3, is never entered)."""
        u = _unit(HBK)
        armor = [list(a) for a in u.armor]
        i = _bin(u, Location.LT)
        u.ammo_remaining[i] = 1
        calls = []
        with _crit_rolls(calls):
            _apply_critical_choice(u, Location.LT, "ammo", i, ReplayRng(_PILOT))
        assert [a[:2] for a in u.armor] == [
            [0, 0] if lo in (Location.LT, Location.LA) else a[:2]
            for lo, a in zip(Location, armor)]      # LT, LA: destroyed (zeroed)
        assert u.loc_destroyed[Location.LT] and not u.loc_destroyed[Location.CT]
        assert u.armor[Location.CT][2] == armor[Location.CT][2] - (20 - armor[Location.LT][2])
        assert u.armor_overshot == [[False, False]] * len(Location)
        assert calls == [Location.LT, Location.CT]   # a roll per location hit (:928, 943)

    def test_normal_damage_still_uses_the_armor(self):
        u = _unit(HBK)
        before = u.armor[Location.LT][0]
        with _crit_rolls([]):
            apply_damage(u, Location.LT, 5, rng=ReplayRng([]))
        assert u.armor[Location.LT][0] == before - 5


class TestCriticalRolls:
    def test_location_the_explosion_leaves_standing(self):
        """Structure left: one roll on the bin's location, nothing inward."""
        u = _unit(HBK)
        calls = []
        with _crit_rolls(calls):
            apply_damage(u, Location.LT, 5, rng=ReplayRng([]), ammo_explosion=True)
        assert calls == [Location.LT] and u.armor[Location.LT][2] == 12 - 5

    def test_location_at_zero_rolls_nothing(self):
        """The bin's location already at 0 structure, not destroyed yet (the hit
        that set the bin off took it: its critical rolls come before
        ``destroyLocation``, :1152 / :1170): no roll there (``getInternal(hit)
        > 0``, :903), all of the damage inward."""
        u = _unit(JR7D)
        u.armor[Location.RT][2] = 0
        ct = u.armor[Location.CT][2]
        calls = []
        with _crit_rolls(calls):
            apply_damage(u, Location.RT, 3, rng=ReplayRng([]), ammo_explosion=True)
        assert calls == [Location.CT] and u.armor[Location.CT][2] == ct - 3
        assert u.loc_destroyed[Location.RT]

    def test_roll_is_real_and_can_chain(self):
        """The explosion's roll on the left torso hits the Hunchback's other
        loaded bin: it explodes inside the first explosion (the
        ``physical_preta_hunchback_2`` / ``physical_punch_left_4`` chains): its
        two pilot hits find an ejected crew, its damage finds the torso at 0
        and goes on into the center torso, which it destroys; the first
        explosion's rest then finds the center torso gone."""
        u = _unit(HBK)
        a, b = [i for i, bn in enumerate(u.template.ammo) if bn.location == Location.LT]
        # the pool of the explosion's roll: the left torso without A's slot
        pool = [e for e in firing.critical_pool(u, Location.LT) if e != ("ammo", a)]
        # A's pilot dice, A's LT roll 8 (1 crit) -> slot b, B's CT roll 2
        rng = ReplayRng(_PILOT + [4, 4, pool.index(("ammo", b)), 1, 1])
        _apply_critical_choice(u, Location.LT, "ammo", a, rng)
        assert rng.remaining == 0
        assert u.ammo_remaining[a] == u.ammo_remaining[b] == 0
        assert u.ammo_slot_hit[a] and u.ammo_slot_hit[b]
        assert u.loc_destroyed[Location.LT] and u.loc_destroyed[Location.CT]
        assert u.crew_ejected and not u.crew_killed and u.pilot_hits == 2


class TestCase:
    def test_case_holds_the_rest(self):
        """The Preta's AMS bin (24 damage) in its CASE'd left torso (11
        structure): the torso is destroyed, its roll made, the rest held
        (:1098-1107: "Remaining damage prevented by CASE"); the unit plays
        on (no auto-eject with CASE)."""
        u = _unit(PRETA)
        ct = list(u.armor[Location.CT])
        calls = []
        with _crit_rolls(calls):
            _apply_critical_choice(u, Location.LT, "ammo", 0, ReplayRng([6, 6, 6, 6]))
        assert calls == [Location.LT]
        assert u.loc_destroyed[Location.LT] and u.armor[Location.CT] == ct
        assert not u.destroyed and u.damage_this_phase == 11

    def test_no_case_moves_on(self):
        """The same explosion without the CASE mount: 13 into the center torso."""
        u = _unit(PRETA)
        u.template = u.template._replace(
            equipment=[e for e in u.template.equipment if e.name != "CASE"])
        ct = u.armor[Location.CT][2]
        calls = []
        with _crit_rolls(calls):
            _apply_critical_choice(u, Location.LT, "ammo", 0, ReplayRng([6, 6, 6, 6]))
        assert calls == [Location.LT, Location.CT]
        assert u.armor[Location.CT][2] == ct - 13


class TestCenterTorso:
    def test_explosion_dooms_a_crew_that_did_not_eject(self):
        """A center torso destroyed by an explosion dooms the crew of a unit
        that does not auto-eject (:1083-1087, ``ammoExplosion &&
        !autoEject``); normal damage lets it abandon the unit (:1088-1090)."""
        for explosion, killed, ejected in ((True, True, False), (False, False, True)):
            u = _unit(PRETA)
            u.armor[Location.CT] = [0, 0, 1]
            with _crit_rolls([]):
                apply_damage(u, Location.CT, 5, rng=ReplayRng([]), ammo_explosion=explosion)
            assert u.destroyed and (u.crew_killed, u.crew_ejected) == (killed, ejected)

    def test_auto_ejecting_unit_is_not_doomed(self):
        u = _unit(HBK)
        i = _bin(u, Location.LT)
        with _crit_rolls([]):
            _apply_critical_choice(u, Location.LT, "ammo", i, ReplayRng(_PILOT))
        assert u.destroyed and u.crew_ejected and not u.crew_killed

    def test_unit_destroyed_before_the_center_torsos_rolls(self):
        """A Locust's center torso destroyed by a hit; its critical roll hits
        the machine-gun bin there. Java destroys the unit and the crew
        abandons it before the location's rolls (:1046-1090 before :1152): the
        explosion's two pilot hits find no crew (``damageCrew`` on an ejected
        crew: no hits, no consciousness roll) and no ejection is rolled
        (``ejectEntity``: already ejected, :28859-28862)."""
        u = _unit(LCT)
        u.armor[Location.CT] = [0, 0, 1]
        mg = _bin(u, Location.CT)
        pool = firing.critical_pool(u, Location.CT)
        # the CT's roll 8 (1 crit) on the bin; the explosion's damage finds
        # the center torso at 0 (nothing transfers from it): no more dice
        rng = ReplayRng([4, 4, pool.index(("ammo", mg))])
        apply_damage(u, Location.CT, 5, rng=rng)
        assert rng.remaining == 0
        assert u.destroyed and u.crew_ejected and u.pilot_hits == 0 and u.crew_log == []
        assert u.ammo_remaining[mg] == 0


class TestBookkeeping:
    def test_damage_this_phase_counts_the_structure(self):
        """:933 / :1009: what the structure took, armor never touched."""
        u = _unit(HBK)
        with _crit_rolls([]):
            apply_damage(u, Location.LT, 20, rng=ReplayRng([]), ammo_explosion=True)
        assert u.damage_this_phase == 20

    def test_breach_check_in_every_location_under_water(self, monkeypatch):
        """:1149, per location of the loop, the explosion's included."""
        u = _unit(HBK)
        u.loc_status = [1] * len(Location)
        seen = []
        monkeypatch.setattr(firing, "breach_check",
                            lambda unit, loc, rng=None, from_damage=False: seen.append(
                                (loc, from_damage)))
        with _crit_rolls([]):
            apply_damage(u, Location.LT, 20, rng=ReplayRng([]), ammo_explosion=True)
        assert seen == [(Location.LT, True), (Location.CT, True)]

    def test_heat_explosion_takes_the_same_path(self):
        """``explodeAmmoFromHeat`` -> ``explodeEquipment`` (TWGameManager.java:
        24371-24428): the Hunchback's AC/20 bin at heat 19 (roll 3 < 4)."""
        u = _unit(HBK)
        u.heat = 19
        u.shutdown = True
        calls = []
        with _crit_rolls(calls):
            effects = check_overheat(u, ReplayRng([1, 2] + _PILOT), may_shut_down=False)
        assert effects["ammo_explosion"] and calls == [Location.LT, Location.CT]
        assert u.loc_destroyed[Location.CT] and u.armor[Location.CT][0] == 0
