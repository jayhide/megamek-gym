"""Princess's water and building hazards: the hazard term of a path's expected damage.

Java's ``BasicPathRanker.rankPath`` starts the damage a path is expected to
cost her with ``checkPathForHazards(pathCopy, movingUnit, game)``
(BasicPathRanker.java:1993, megamek ``39282d3e55``; the enemy's estimates are
added to it, and the sum is subtracted in the bravery term).
``checkPathForHazards`` (:2780-2853):

* a jumping path: the landing hex only, with the path's last step (:2805-2816);
* any other path: every step whose hex is not the hex of the step before it
  (:2818-2835) -- so each hex the path enters, and **her start hex when the
  path has a step there** (a turn, ``GET_UP``, the ``CLIMB_MODE_ON`` of a
  long-range path), read with the *first* step in the hex;
* the empty path (she stands still, or stays prone without turning) has no
  step: upstream prices the water of the hex she stays in when she is in it
  (elevation < 0: not on a bridge deck), in her current pose, with no
  water-entry roll (:2837-2850; ``standing_hazard``, T-334).

``checkHexForHazards`` (:2855-2924) sums a term per hazard terrain of the hex
(``Terrains.HAZARDS``). Of those, the boards the sim plays hold water,
buildings and a bridge; this module is the **water** term, ``waterHazard``
(:3046-3153, upstream's rewrite; T-334), for a biped mek:

* depth 0: nothing (:3050-3053); a bridge hex with the unit on the deck:
  nothing (:3079-3085; in the sim a unit in a hex with a standing bridge is on
  its deck, ``Board.on_bridge_deck``);
* submerged locations (``submergedLocations``, :3163-3184): every location in
  depth 2+ or in a prone pose (``MoveStep.isProne``), else the two legs;
* certain breaches (:3121-3132): a location submerged in the step's pose whose
  **front** armor is not above 0 (``Entity.getArmor(loc)``: no armor left, or
  a destroyed or blown-off location, whose armor reads ``ARMOR_DESTROYED``),
  in location order: the head or the center torso make the hex's term 1000
  (``UNIT_DESTRUCTION_FACTOR``, returned at once), any other adds 50
  (``breachConsequence``, :3194-3208: by the unit's type, so the right torso
  is 50; base's index collision made it 1000);
* fall-contingent breaches (:3134-3149), a moving path only: a location
  submerged only when prone (depth 1, standing: head, torsos, arms) without
  armor adds its weight (1000 / 50) times the raw water-entry fall
  probability (``waterEntryFallProbability``, :3219-3233:
  1 - oddsAbove(base piloting + the depth modifier) / 100, the jump table for
  a jumping path: T-351).

A breached location is not looked at (it scores like any other location
without armor), nor is rear armor.

The **building** term (``calcBuildingHazard``, BasicPathRanker.java:2948-2973,
megamek ``6463b6e96d``; ``building_hazard``): every hex of a non-jump path's
steps that holds a building (counted as the water term counts its hexes: her
start hex when the path has a step there) adds the building's current CF there
/ 10 times the chance to fail a piloting roll at her raw piloting skill,
``1 - oddsAbove(piloting) / 100`` -- on a roof as well as inside; a jumping
path adds nothing (:2960-2962, its landing is ``validatePaths``'s), nor does
the empty path. Her collapse check stays in ``princess_paths``
(``will_building_collapse``).

Not ported: the bridge term for a unit below a deck (``calcBridgeHazard``,
:2975-2987; no such unit in the sim) and the rubble term (``calcRubbleHazard``,
:3645-3675: a hex of rubble, which the sim's boards hold only after a
collapse; TODO.md T-038). The other hazard terrains (fire, magma,
ice, snow, swamp, mud, tundra, hazardous liquid, ultra sublevel; pavement
only with black ice) are on none of the sim's boards.

Pinned on real-Princess decisions with Java's per-path hazard
(``tests/test_princess_rank_terms_terrain.py``, the water set; the pre-merge
rule of ``tests/test_princess_hazard.py``'s old-Java records is
``tests/sim_validation/pre_merge.py``'s ``water`` switch).
"""
from __future__ import annotations

from types import SimpleNamespace

from megamek_gym.sim import movement
from megamek_gym.sim.board import Board
from megamek_gym.sim.firing import to_hit_probability
from megamek_gym.sim.movement import _PSR_PROBS
from megamek_gym.sim.princess_paths import _starts_with_a_step_on_the_start_hex

UNIT_DESTRUCTION_FACTOR = 1000.0    # BasicPathRanker.java:106
BREACH_HAZARD = 50.0                # BasicPathRanker.java:3204

_LOC_INDEX = {"HD": 0, "CT": 1, "RT": 2, "LT": 3, "RA": 4, "LA": 5, "RL": 6, "LL": 7}
_RIGHT_LEG, _LEFT_LEG = 6, 7
_LEGS = frozenset((_RIGHT_LEG, _LEFT_LEG))
# the locations whose breach upstream scores as the unit's destruction on a
# Mek: head and center torso (breachConsequence, BasicPathRanker.java:3202-3205)
_DEADLY = frozenset((0, 1))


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


def _breach_weight(loc: int) -> float:
    """``breachConsequence`` of a Mek location (BasicPathRanker.java:3194-3208)."""
    return UNIT_DESTRUCTION_FACTOR if loc in _DEADLY else BREACH_HAZARD


def hex_hazard(depth: int, prone: bool, bare: frozenset[int], fall=None) -> float:
    """``waterHazard`` of one hex of water *depth* (the unit not on a bridge
    deck) in a pose *prone* or not (BasicPathRanker.java:3046-3153, T-334).
    *fall*: a callable giving the path's water-entry fall probability for the
    hex (``HazardContext.fall``), read once and only when a location
    submerged only when prone lacks armor; None for a unit that does not
    move (no roll, no fall-contingent breach)."""
    if depth <= 0 or not bare:
        return 0.0
    whole = depth >= 2 or prone
    total = 0.0
    # certain breaches, in location order (a HashSet of small Integers)
    for loc in sorted(bare if whole else bare & _LEGS):
        if loc in _DEADLY:
            return UNIT_DESTRUCTION_FACTOR
        total += BREACH_HAZARD
    if fall is None or whole:
        return total
    p = None
    for loc in sorted(bare - _LEGS):
        if p is None:
            p = fall()
        total += p * _breach_weight(loc)
    return total


def standing_hazard(depth: int, prone: bool, bare: frozenset[int]) -> float:
    """The empty path's water (T-334, BasicPathRanker.java:2842-2850): the
    hex she stays in, in her current pose, without a water-entry roll."""
    return hex_hazard(depth, prone, bare)


class HazardContext:
    """One Princess decision's inputs of the hazard term: her bare locations,
    her start state, the water hexes of the board as it stands (depth by
    hex; a hex with a standing bridge left out; empty when no location is
    bare: the water term is then 0), her base piloting target
    (``unit_obs["piloting_target"]``, ``Unit.base_piloting_target``; read
    only by a fall-contingent breach) and, on a board with a building, her
    chance to fail a piloting roll at her raw skill (``bldg_fail``; None
    without a building)."""
    __slots__ = ("bare", "water", "start", "board", "unit_obs", "bldg_fail")

    def __init__(self, bare: frozenset[int], water: dict, start, board: Board, unit_obs: dict,
                 bldg_fail: float | None = None):
        self.bare = bare
        self.water = water
        self.start = start
        self.board = board
        self.unit_obs = unit_obs
        self.bldg_fail = bldg_fail

    def fall(self, depth: int, jump: bool):
        """``waterEntryFallProbability`` (BasicPathRanker.java:3219-3233) of
        a hex of *depth* as a callable: 1 - oddsAbove(target) / 100 of
        ``Entity.checkWaterMove(depth, movement type)`` (Entity.java:
        9668-9700), the walking table for a walk / run / sprint (and an
        illegal end, read as a walk), the jump table for a jumping path
        (``movement.jump_water_psr_modifier``: T-351). Total Warfare rolls
        every water entry (``TWRulesPSR.psrForWaterEntry``); unlike her path
        success probability no forgiveness, and a prone start rolls too
        (the two-argument check does not ask ``canFall``)."""
        mod = movement.jump_water_psr_modifier if jump else movement.water_psr_modifier
        return lambda: 1.0 - _PSR_PROBS.get(self.unit_obs["piloting_target"] + mod(depth), 0.0)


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


def building_fail(piloting: int) -> float:
    """``calcBuildingHazard``'s odds (BasicPathRanker.java:2965): the chance
    to fail a piloting roll at the raw skill, ``1 - oddsAbove(piloting) /
    100`` on Java's rounded table."""
    return 1.0 - to_hit_probability(piloting)


def building_hazard(board: Board, x: int, y: int, fail: float) -> float:
    """``calcBuildingHazard`` of a non-jump step in hex (x, y)
    (BasicPathRanker.java:2948-2973, :2968): the building's current CF there / 10
    times *fail*; 0 without a building."""
    cf = board.building_cf(x, y)
    return cf / 10.0 * fail if cf > 0 else 0.0


def hazard_context(unit_obs: dict, board: Board) -> HazardContext | None:
    """The decision's context, or None when the term is 0 for every path: no
    building on the board (or no board: a scoring call without one), and no
    location without armor or no water."""
    bare = bare_locations(unit_obs)
    if board is None:
        return None
    water = _water_hexes(board) if bare else {}
    bldg = board.has_any_building
    if not water and not bldg:
        return None
    start = SimpleNamespace(x=unit_obs["x"], y=unit_obs["y"], facing=unit_obs["facing"],
                            prone=bool(unit_obs.get("prone", False)))
    fail = building_fail(int(unit_obs["piloting"])) if bldg else None
    return HazardContext(bare, water, start, board, unit_obs, fail)


def path_hazard(move: dict, ctx: HazardContext | None) -> float:
    """``checkPathForHazards`` of a Princess path (a move dict of
    ``princess_paths`` / ``princess_longrange``): the water and building
    terms."""
    if ctx is None:
        return 0.0
    water, bare, fail, board = ctx.water, ctx.bare, ctx.bldg_fail, ctx.board
    if move.get("is_jump"):
        # the landing hex with the last step (not prone), the jump's roll; a
        # jump landing has no building term (:2960-2962)
        d = water.get((move["dest_x"], move["dest_y"]), 0)
        return hex_hazard(d, False, bare, ctx.fall(d, True)) if d else 0.0
    start = ctx.start
    total = 0.0
    prev = None
    if _starts_with_a_step_on_the_start_hex(move, start, board):
        prev = (start.x, start.y)
        d = water.get(prev, 0)
        if d:
            total += hex_hazard(d, _first_step_prone(move, start), bare, ctx.fall(d, False))
        if fail is not None:
            total += building_hazard(board, start.x, start.y, fail)
    for h in move.get("path", ()):
        h = (h[0], h[1])
        if h == prev:
            continue
        prev = h
        d = water.get(h, 0)
        if d:
            # a hex is entered standing
            total += hex_hazard(d, False, bare, ctx.fall(d, False))
        if fail is not None:
            total += building_hazard(board, h[0], h[1], fail)
    if prev is None:
        # no step: she stays in her hex (T-334)
        d = water.get((start.x, start.y), 0)
        if d:
            total += standing_hazard(d, start.prone, bare)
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
