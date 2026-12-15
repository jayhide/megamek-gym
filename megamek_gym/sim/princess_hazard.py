"""Princess's water hazard: the hazard term of a path's expected damage.

Java's ``BasicPathRanker.rankPath`` starts the damage a path is expected to
cost her with ``checkPathForHazards(pathCopy, movingUnit, game)``
(BasicPathRanker.java:852; the enemy's estimates are added to it, and the sum
is subtracted in the bravery term). ``checkPathForHazards`` (:1394-1445):

* a jumping path: the landing hex only, with the path's last step (:1410-1421);
* any other path: every step whose hex is not the hex of the step before it
  (:1423-1442) -- so each hex the path enters, and **her start hex when the
  path has a step there** (a turn, ``GET_UP``, the ``CLIMB_MODE_ON`` of a
  long-range path), read with the *first* step in the hex. The empty path
  (she stands still, or stays prone without turning) has no step: 0.

``checkHexForHazards`` (:1447-1516) sums a term per hazard terrain of the hex
(``Terrains.HAZARDS``, Terrains.java:213-226). Of those, the boards the sim
plays hold water, buildings and a bridge; this module is the **water** term,
``calcWaterHazard`` (:1619-1733), for a biped mek:

* depth 0: nothing (:1621-1625); a bridge hex with the unit on the deck:
  nothing (:1648-1657; in the sim a unit in a hex with a standing bridge is on
  its deck, ``Board.on_bridge_deck``);
* submerged locations (:1684-1704): every location in depth 2+ or when the
  step is prone (``MoveStep.isProne``), else the two legs;
* a submerged location whose **front** armor is not above 0
  (``Entity.getArmor(loc)``, :1710: a location with no armor left, and a
  destroyed or blown-off one, whose armor reads ``ARMOR_DESTROYED``): the
  head, the center torso **or the right torso** make the hex's term 1000
  (``UNIT_DESTRUCTION_FACTOR``, returned at once, :1717-1725); any other adds
  50 (:1729). The right torso is Java's: the test names ``Mek.LOC_HEAD`` (0),
  ``Mek.LOC_CENTER_TORSO`` (1), ``ProtoMek.LOC_HEAD`` (1) and
  ``ProtoMek.LOC_TORSO`` (**2**, ProtoMek.java:102 = ``Mek.LOC_RIGHT_TORSO``,
  Mek.java:112) without asking which kind of unit it is. The left torso adds
  50.

A breached location is not looked at (it scores like any other location
without armor), nor is rear armor.

Not ported (``docs/sim-status.md`` "Princess AI Fidelity"): the building term
(``calcBuildingHazard``, :1531-1556: every non-jump step in a building hex)
and the bridge term for a unit below a deck (``calcBridgeHazard``,
:1558-1570; no such unit in the sim). The other hazard terrains (fire, magma,
ice, snow, swamp, mud, tundra, hazardous liquid, ultra sublevel; pavement
only with black ice) are on none of the sim's boards.

Pinned on real-Princess decisions with Java's per-path hazard
(``tests/test_princess_hazard.py``).
"""
from __future__ import annotations

from types import SimpleNamespace

from megamek_gym.sim.board import Board
from megamek_gym.sim.princess_paths import _starts_with_a_step_on_the_start_hex

UNIT_DESTRUCTION_FACTOR = 1000.0    # BasicPathRanker.java:106
BREACH_HAZARD = 50.0                # BasicPathRanker.java:1729

_LOC_INDEX = {"HD": 0, "CT": 1, "RT": 2, "LT": 3, "RA": 4, "LA": 5, "RL": 6, "LL": 7}
_RIGHT_LEG, _LEFT_LEG = 6, 7
# the locations whose breach Java scores as the unit's destruction: head and
# center torso, and the right torso (ProtoMek.LOC_TORSO == 2, see above)
_DEADLY = frozenset((0, 1, 2))


def bare_locations(unit_obs: dict) -> frozenset[int]:
    """The locations whose ``Entity.getArmor(loc)`` is not above 0: no front
    armor left, or the location destroyed (structure 0; Java's armor value is
    then ``ARMOR_DESTROYED``), or blown off.

    A blown-off location reads ``ARMOR_DESTROYED`` in Java whatever it held
    (``Mek.getArmor``, Mek.java:1771-1776), and one destroyed by damage
    ARMOR_DOOMED / ARMOR_DESTROYED (Entity.destroyLocation, Entity.java:
    12494-12500). The sim zeroes the armor and structure of every destroyed
    location, blown off or not (``firing._destroy_location``), so the armor
    test covers it; the sim's ``blown_off`` list is read as well (a Java
    observation reports -3 and has no such list)."""
    out = set(int(loc) for loc in unit_obs.get("blown_off", ()))
    for loc in unit_obs.get("armor", ()):
        if loc.get("armor", 0) <= 0 or loc.get("internal", 1) <= 0:
            out.add(_LOC_INDEX[loc["location"]])
    return frozenset(out)


def hex_hazard(depth: int, prone: bool, bare: frozenset[int]) -> float:
    """``calcWaterHazard`` of one hex of water *depth* (the unit not on a
    bridge deck) for a step that is *prone* or not."""
    if depth <= 0 or not bare:
        return 0.0
    if depth >= 2 or prone:
        if not _DEADLY.isdisjoint(bare):
            return UNIT_DESTRUCTION_FACTOR
        return BREACH_HAZARD * len(bare)
    return BREACH_HAZARD * ((_RIGHT_LEG in bare) + (_LEFT_LEG in bare))


class HazardContext:
    """One Princess decision's inputs of the hazard term: her bare locations,
    her start state and the water hexes of the board as it stands (depth by
    hex; a hex with a standing bridge left out)."""
    __slots__ = ("bare", "water", "start", "board")

    def __init__(self, bare: frozenset[int], water: dict, start, board: Board):
        self.bare = bare
        self.water = water
        self.start = start
        self.board = board


def _water_hexes(board: Board) -> dict:
    """Depth by hex of the water a unit can stand in (a hex with a standing
    bridge left out), kept on the board until its terrain changes (a
    collapse)."""
    got = getattr(board, "_hazard_water", None)
    if got is None or got[0] != board._terrain_generation:
        depth, bridge = board._depth, board._bridge_cf
        got = (board._terrain_generation,
               {(x, y): depth[x][y]
                for x in range(board.width) for y in range(board.height)
                if depth[x][y] > 0 and bridge[x][y] <= 0})
        board._hazard_water = got
    return got[1]


def hazard_context(unit_obs: dict, board: Board) -> HazardContext | None:
    """The decision's context, or None when the term is 0 for every path: no
    location without armor, or no water on the board."""
    bare = bare_locations(unit_obs)
    if not bare:
        return None
    water = _water_hexes(board)
    if not water:
        return None
    start = SimpleNamespace(x=unit_obs["x"], y=unit_obs["y"], facing=unit_obs["facing"],
                            prone=bool(unit_obs.get("prone", False)))
    return HazardContext(bare, water, start, board)


def path_hazard(move: dict, ctx: HazardContext | None) -> float:
    """``checkPathForHazards`` of a Princess path (a move dict of
    ``princess_paths`` / ``princess_longrange``), water term."""
    if ctx is None:
        return 0.0
    water, bare = ctx.water, ctx.bare
    if move.get("is_jump"):
        # the landing hex with the last step (not prone)
        return hex_hazard(water.get((move["dest_x"], move["dest_y"]), 0), False, bare)
    start = ctx.start
    total = 0.0
    prev = None
    if _starts_with_a_step_on_the_start_hex(move, start, ctx.board):
        prev = (start.x, start.y)
        d = water.get(prev, 0)
        if d:
            total += hex_hazard(d, _first_step_prone(move, start), bare)
    for h in move.get("path", ()):
        h = (h[0], h[1])
        if h == prev:
            continue
        prev = h
        d = water.get(h, 0)
        if d:
            total += hex_hazard(d, False, bare)      # a hex is entered standing
    return total


def _first_step_prone(move: dict, start) -> bool:
    """``MoveStep.isProne`` of the path's first step, a step on her start
    hex: a step takes the state of the step before it (the unit's, for the
    first: MoveStep.java:895, :935) and ``GET_UP`` clears it (:2696). Prone
    for a prone unit's turn lying down and for the ``CLIMB_MODE_ON`` that
    opens a long-range ground path; not for ``GET_UP``."""
    if not start.prone:
        return False
    if move.get("climb_start"):
        return True
    steps = move.get("steps")
    if steps is not None:
        return steps[0] != "U"
    return bool(move.get("prone"))
