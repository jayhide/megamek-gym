"""To-hit on a divided line: woods and partial cover from one side (T-023; no JVM).

Java ``LosEffects.losDivided`` (LosEffects.java:1290-1466, unchanged from the
pre-upstream fork): the line runs between two hexes at each split pair; each
side's total is ``losModifiers(game).getValue()`` of its split hexes alone --
woods, building levels and, under Total Warfare (no TacOps partial cover
option), +1 for the target's partial cover (``partialCoverModifier``,
:1176-1186). The worse side for the attacker is taken whole (:1450-1458):
``lVal > rVal``, a tie going left only when the left side has attacker cover
(``isAttackerCover``). So the cover of the side not taken never counts, and
the side taken for its cover brings its woods (maybe fewer) with it.

The sim's line table took the worse side's woods and either side's cover
(``los_effects``): one too many where the cover is on the side the woods lose
to, as in ``fire_plan_urbanmech`` seeds 18 and 19 (``docs/experiments/
2026-12-16-jumped-target-tohit.md``). The fire rule now uses the side Java
takes (``firing.unit_fire_los``), and so does the observation under
``obs_divided_java`` (the default, ``Game.obs_los_table``; tests/test_obs_cover_java.py).

The case was filed as a target-movement difference against a target that jumped.
It is not: the rule below is the sim's already (hand values from the source).
"""
from __future__ import annotations

from megamek_gym.sim import firing
from megamek_gym.sim.board import BOARD, Board, HexData, Terrain
from megamek_gym.sim.los import LosTable
from megamek_gym.sim.unit import UNIT_TEMPLATES, Unit

URBIE = "UrbanMech UM-R60"


def _unit(x: int, y: int, eid: int, prone: bool = False) -> Unit:
    u = Unit(UNIT_TEMPLATES[URBIE], entity_id=eid, owner=eid - 1)
    u.x, u.y, u.facing, u.prone = x, y, 0, prone
    return u


class TestJumpedTarget:
    def test_target_movement_modifier_of_a_jump(self):
        """Compute.getTargetMovementModifier(int, boolean, boolean, Game)
        (Compute.java:3218-3266): the table on ``delta_distance`` (hexes
        entered, MoveStep.java:585, set at MovePathHandler.java:1278), +1 for
        jumping on top. A jump of 0-2 hexes is +1 alone ("target jumped", no
        "target moved" line), 3-4 hexes +2. Same in the pre-upstream fork."""
        tmm = firing.target_movement_modifier
        assert [tmm(n, True) for n in range(0, 8)] == [1, 1, 1, 2, 2, 3, 3, 4]
        assert [tmm(n, False) for n in range(0, 8)] == [0, 0, 0, 1, 1, 2, 2, 3]


def _flat(cells: dict) -> Board:
    """6x6 level-0 clear board; ``cells`` = {(x, y): HexData}."""
    hexes = {(x, y): HexData(0, Terrain.CLEAR) for x in range(6) for y in range(6)}
    hexes.update(cells)
    return Board(6, 6, hexes)


# (2,2) -> (3,3) is divided: split pair left (3,2), right (2,3), both
# adjacent to both units (``los._intervening_split``).
A, T = (2, 2), (3, 3)
LEFT, RIGHT = (3, 2), (2, 3)
HILL = HexData(1, Terrain.CLEAR)
LIGHT = HexData(0, Terrain.LIGHT_WOODS)
HEAVY = HexData(0, Terrain.HEAVY_WOODS)


def _fire_line(board: Board, target_prone: bool = False):
    a, t = _unit(*A, eid=1), _unit(*T, eid=2, prone=target_prone)
    return firing.unit_fire_los(a, t, board, LosTable(board, cache=False))


class TestDividedSides:
    """Hand values from LosEffects.losDivided / losForCoords (:1486-1497:
    the hill hex next to the target at the target's top height gives target
    cover; next to the attacker at its height, attacker cover)."""

    def test_woods_side_beats_cover_side(self):
        # left heavy woods: lVal 2; right hill: target cover, rVal 1 -> left
        b = _flat({LEFT: HEAVY, RIGHT: HILL})
        assert _fire_line(b) == (True, 2, False)
        # the observation's table keeps either side's cover (unchanged)
        assert LosTable(b, cache=False).effects(*A, 1, *T, 1) == (True, 2, True)

    def test_tie_goes_right_without_left_attacker_cover(self):
        # left light woods 1, right hill: cover 1 (and attacker cover) -> right
        b = _flat({LEFT: LIGHT, RIGHT: HILL})
        assert _fire_line(b) == (True, 0, True)
        assert LosTable(b, cache=False).effects(*A, 1, *T, 1) == (True, 1, True)

    def test_tie_goes_left_with_left_attacker_cover(self):
        # left hill: cover 1 and attacker cover; right light woods 1 -> left
        b = _flat({LEFT: HILL, RIGHT: LIGHT})
        assert _fire_line(b) == (True, 0, True)

    def test_cover_on_both_sides(self):
        b = _flat({LEFT: HILL, RIGHT: HILL})
        assert _fire_line(b) == (True, 0, True)

    def test_no_cover_for_a_prone_target(self):
        # prone target (height 0): the hill next to it is above its top and
        # blocks the right side (impossible, the worse) -> no line
        b = _flat({LEFT: LIGHT, RIGHT: HILL})
        assert _fire_line(b, target_prone=True)[0] is False


class TestWoodlandUrbanMech:
    """``fire_plan_urbanmech`` seed 19 round 3 on Woodland: (8,10) and (9,11)
    are divided by heavy woods (9,10) and the level-1 hex (8,11). Java took the
    woods both ways ("1 intervening heavy woods", no partial cover)."""

    def test_line_both_ways(self):
        table = LosTable(BOARD)
        a, t = _unit(8, 10, eid=1), _unit(9, 11, eid=2)
        # +2 heavy woods, +1 "target in light woods" (9,11), no cover
        assert firing.unit_fire_los(a, t, BOARD, table) == (True, 3, False)
        assert firing.unit_fire_los(t, a, BOARD, table) == (True, 2, False)

    def test_small_laser_to_hit(self):
        """Both standing, unmoved, cool: 4 gunnery + 2 medium (2 hexes) +
        2 heavy woods + 1 target in light woods = 9 (the sim had 10)."""
        table = LosTable(BOARD)
        a, t = _unit(8, 10, eid=1), _unit(9, 11, eid=2)
        laser = next(w for w in a.template.weapons if w.name == "Small Laser")
        a.facing = 2                    # (9,11) in the front arc
        assert firing.compute_to_hit(a, t, laser, BOARD, table) == 9
