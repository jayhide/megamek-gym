"""Weapon-damage resolution rules ported from Java on 2026-11-25 (no JVM).

Each was found by replaying Java's own dice through the sim's firing phase
(``tests/test_val_fire_exchange.py``, the Java comparison); these pin them one
at a time. See docs/experiments/2026-11-25-simultaneous-fire.md.
"""

import pytest

from megamek_gym.sim.board import BOARD
from megamek_gym.sim.firing import (
    _check_critical,
    apply_damage,
    cluster_group_size,
    critical_pool,
    declare_fire,
    determine_hit_side,
    resolve_volley,
)
from megamek_gym.sim.los import LosTable, divided_left_better
from megamek_gym.sim.replay_rng import ReplayRng
from megamek_gym.sim.unit import TRANSFER_TABLE, UNIT_TEMPLATES, Location, Unit

HBK, PRETA, TBT, JR7D = ("Hunchback HBK-4G", "Preta C-PRT-O Invictus",
                         "Trebuchet TBT-5S", "Jenner JR7-D")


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

    def test_boundary_line_takes_the_defenders_side(self):
        """Exactly between two tables (a line along hex edges) the side the
        line is drawn on decides: woods on one side of it make that side
        "better" for the defender. Open ground both sides: Java's defaults
        (150 right, 210 left, 90 and 270 front)."""
        found = {}
        for ax in range(BOARD.width):
            for ay in range(BOARD.height):
                for tx in range(BOARD.width):
                    for ty in range(BOARD.height):
                        if not 2 <= BOARD.hex_distance(ax, ay, tx, ty) <= 4:
                            continue
                        from megamek_gym.sim.los import _degree
                        if _degree(tx, ty, ax, ay) != 150:
                            continue
                        lb = divided_left_better(BOARD, ax, ay, tx, ty)
                        found.setdefault(lb, (ax, ay, tx, ty))
        assert 2 in found
        ax, ay, tx, ty = found[2]
        assert self._side(0, ax, ay, tx, ty) == "right"        # fa 150, neither side better
        assert self._side(4, ax, ay, tx, ty) == "front"        # fa 270
        assert self._side(5, ax, ay, tx, ty) == "left"         # fa 210
        assert self._side(1, ax, ay, tx, ty) == "front"        # fa 90
        if 1 in found:
            ax, ay, tx, ty = found[1]
            assert self._side(0, ax, ay, tx, ty) == "rear"     # fa 150, left better
            assert self._side(1, ax, ay, tx, ty) == "right"    # fa 90, left better
        if 0 in found:
            ax, ay, tx, ty = found[0]
            assert self._side(5, ax, ay, tx, ty) == "rear"     # fa 210, right better
            assert self._side(4, ax, ay, tx, ty) == "left"     # fa 270, right better
        assert len(found) >= 2, "no divided line with woods on one side on this board"
