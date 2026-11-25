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
