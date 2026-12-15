"""Princess's physical-attack terms of the path score (Java ``BasicPathRanker``).

Three terms, each a port of the Java code that computes it for one ranked path:

- **own kick** (``my_kick_damage``, Java ``calculateMyKickDamagePotential``,
  BasicPathRanker.java:511-529): when the enemy has moved and the path ends
  within one hex of it, a ``PhysicalInfo`` for a ``RIGHT_KICK`` from the path's
  end state at the enemy as it stands, built on FireControl's *guess* of the
  to-hit number (``guessToHitModifierPhysical``, FireControl.java:473), not on
  the kick's real legality. It is 0 when the probability to hit is at most
  0.5, else ``floor(weight / 5) * P(hit)`` (PhysicalInfo.initDamage). It goes
  into the path's damage estimate (``FiringPhysicalDamage.physicalDamage``,
  inside the bravery term and the tie-break's expected damage).
- **the enemy's kick** (``their_kick_damage``, ``calculateKickDamagePotential``,
  :428-448): the same guess with the roles swapped (the enemy as it stands
  kicking the path's end state); added to the expected damage taken.
- **the enemy flanking and kicking** (``flank_kick_damage``, ``canFlankAndKick``
  in ``evaluateUnmovedEnemy``, :209-224 / :285-287): when the enemy has not
  moved, ``ceil(weight / 5) * 0.25`` if any of nine (hex, facing) combinations
  behind or beside the path's end is among the enemy's potential end
  positions; added to the expected damage taken.

The guess reads some of its inputs from the units' *current* state, not from
the path, and that is ported as Java has it: the woods along the line of sight
between the units' current hexes (``LosEffects.calculateLOS(game, shooter,
target)``: light + heavy + ultra woods hexes, each 1, on top of the target hex's
woods level), the moving unit's current elevation above its hex (added to the
level of the path's end hex) and, for the enemy's kick, her current height
(prone now: 0). The elevations are the units' own (``Entity.getElevation()``,
FireControl.java:524-527): an observation dict's ``elevation`` (Java's
observation carries it; the sim's callers add it, ``obs_with_elevation``),
else the elevation a move puts a unit at in its hex. The woods count draws
each unit at its own elevation on a building hex too (inside, on the roof, in
the basement; since buildings step B4), and through the building when both are
inside it (``los.java_los``).
"""

from __future__ import annotations

import math
from typing import NamedTuple

from megamek_gym.reward import hex_distance as _hex_distance_math, weapon_unusable
from megamek_gym.sim.board import Board, Terrain
from megamek_gym.sim.firing import target_movement_modifier, to_hit_probability
from megamek_gym.sim.los import (
    _degree, _intervening, _intervening_split, _mek_elevation, _translated, java_los,
    los_in_building,
)
from megamek_gym.sim.unit import LOC_NAMES, Location

_KICK_GATE = 0.5          # PhysicalInfo: P(hit) <= 0.5 scores nothing
_FLANK_DISCOUNT = 0.25    # evaluateUnmovedEnemy's damageDiscount

# Compute.getAttackerMovementModifier (no special pilot abilities)
_ATTACKER_MOVE_MOD = {"none": 0, "walk": 1, "run": 2, "jump": 3, "skid": 3}
_JAVA_MOVE_TYPES = {"MOVE_NONE": "none", "MOVE_WALK": "walk", "MOVE_RUN": "run",
                    "MOVE_JUMP": "jump", "MOVE_SPRINT": "sprint",
                    "MOVE_CAREFUL_STAND": "walk", "MOVE_SKID": "skid"}


# ---------------------------------------------------------------------------
# Unit state read off an observation dict (the sim's ``Unit.to_obs_dict`` or
# a Java observation, which carry the same fields)
# ---------------------------------------------------------------------------

def princess_view(unit) -> dict:
    """``unit.to_obs_dict()`` with the state only Princess reads: the front
    armor Java reads ARMOR_DESTROYED (-3) for, a hit having overflowed it
    (``armor_overshot``: location names; ``Unit.armor_overshot``), which her
    facing bias sums (``princess._armor_bias``). Not in ``to_obs_dict``: the
    agent's observation and the rewards read the armor as 0."""
    obs = unit.to_obs_dict()
    obs["armor_overshot"] = [LOC_NAMES[loc] for loc in Location
                             if unit.armor_overshot[loc][0] and not unit.loc_destroyed[loc]]
    return obs


def obs_with_elevation(unit, board: Board) -> dict:
    """``princess_view(unit)`` with the unit's own elevation above its hex
    (``elevation.unit_elevation``; Java's observation field ``elevation``),
    which the physical guess reads."""
    from megamek_gym.sim.elevation import unit_elevation
    obs = princess_view(unit)
    obs["elevation"] = unit_elevation(unit, board)
    # what the kick guess reads off the entity (hasHipCrit, hasWorkingSystem:
    # Unit.kick_leg_state), not off Java's observation fields
    obs.update(unit.kick_leg_state())
    return obs


def _own_elevation(obs: dict, board: Board) -> int:
    """The unit's ``Entity.getElevation()``: the observation's ``elevation``,
    else where a move puts a unit in its hex."""
    e = obs.get("elevation")
    return _mek_elevation(board, obs["x"], obs["y"]) if e is None else e


_ARMOR_DOOMED = -2       # IArmorState.ARMOR_DOOMED: destroyed this phase


def _internal(obs: dict, name: str) -> int | None:
    for loc in obs.get("armor", []):
        if loc.get("location") == name:
            return loc.get("internal")
    return None


def _loc_bad(obs: dict, name: str) -> bool:
    """Java ``isLocationBad`` of a leg (Entity.java:4190-4193): destroyed
    before the current phase. The sim's flag (``Unit.leg_bad``), else no
    internal structure left on a Java observation, whose ``internal`` is
    ``getInternal``: ``ARMOR_DOOMED`` (-2) for a location lost this phase,
    which is not bad until ``applyDamage``."""
    key = {"RL": "right_leg", "LL": "left_leg"}[name]
    leg = obs.get("crit_state", {}).get(key, {})
    if "destroyed" in leg:
        return bool(leg["destroyed"])
    for loc in obs.get("armor", []):
        if loc.get("location") == name:
            internal = loc.get("internal", 1)
            return (internal <= 0 and internal != _ARMOR_DOOMED
                    and loc.get("internal_max", 1) > 0)
    return False


def _has_hip_crit(obs: dict) -> bool:
    """Java ``Mek.hasHipCrit``: a leg that is not bad with its hip slot
    destroyed or breached (``getGoodCriticalSlots`` == 0). The sim's
    ``hip_crit`` (``Unit.kick_leg_state``) when the dict has it; else from a
    Java observation's ``getBadCriticalSlots`` (which also counts a missing
    hip, which ``hasHipCrit`` does not)."""
    if "hip_crit" in obs:
        return bool(obs["hip_crit"])
    cs = obs.get("crit_state", {})
    for key, loc in (("right_leg", "RL"), ("left_leg", "LL")):
        if cs.get(key, {}).get("hip_hits", 0) > 0 and not _loc_bad(obs, loc):
            return True
    return False


def _right_leg_mod(obs: dict) -> int:
    """Upper leg +2, lower leg +2, foot +1 for each actuator of the right leg
    that is not working (``hasWorkingSystem``: a slot hit or destroyed, at
    once; a leg destroyed by damage has none working). The sim's
    ``right_leg_damaged`` (``Unit.kick_leg_state``) when the dict has it;
    else a Java observation's slot counts (``getBadCriticalSlots``: from
    ``applyDamage`` on)."""
    if "right_leg_damaged" in obs:
        upper, lower, foot = obs["right_leg_damaged"]
        return 2 * upper + 2 * lower + foot
    if _loc_bad(obs, "RL") or _internal(obs, "RL") == _ARMOR_DOOMED:
        return 5
    leg = obs.get("crit_state", {}).get("right_leg", {})
    return (2 * (leg.get("upper_leg_hits", 0) > 0) + 2 * (leg.get("lower_leg_hits", 0) > 0)
            + (leg.get("foot_hits", 0) > 0))


def _in_weapon_range(obs: dict) -> bool:
    """``guessToHitModifierHelperForAnyAttack``'s range check at distance 1:
    ``Princess.getMaxWeaponRange`` = ``Entity.getMaxWeaponRange``, whose
    "account for physical attacks" floor of 1 applies only when
    ``getEntityType() == ETYPE_MEK`` — false for a ``BipedMek``
    (``ETYPE_MEK | ETYPE_BIPED_MEK``) — so a mek with no ready weapon (every
    weapon destroyed; ``Mounted.isReady`` does not look at ammunition) cannot
    kick in the guess. The loop runs over every ``WeaponMounted``, the AMS
    included (the Preta's Inner Sphere ``ISAMS``, "ISAntiMissileSystem" in
    its MTF: short to extreme range 1, ISAMS.java:66-69): Java's observation
    lists it among the weapons, the sim's carries it as ``ams_ready``."""
    if obs.get("ams_ready"):
        return True
    return any(not weapon_unusable(w, obs) for w in obs.get("weapons", []))


def _movement_type(obs: dict) -> str:
    mt = obs.get("movement_type")
    if mt is None:
        mt = _JAVA_MOVE_TYPES.get(obs.get("moved", "MOVE_NONE"), "none")
    return mt


def _weight(obs: dict) -> float:
    return float(obs.get("tonnage", obs.get("weight", 50)))


def path_movement_type(move: dict, walk_mp: int, unit_obs: dict | None = None) -> str:
    """Java ``MovePath.getLastStepMovementType`` of a sim move. A prone unit
    with 1 run MP that gets up runs (MoveStep.java:2297-2303: a mek with 1 MP
    may stand, as a run)."""
    if move.get("is_sprint"):
        return "sprint"
    if move.get("is_jump"):
        return "jump"
    if move["mp_used"] == 0:
        return "none"
    if (unit_obs is not None and unit_obs.get("prone") and unit_obs.get("mp_run") == 1
            and not path_final_prone(move, unit_obs)):
        return "run"
    return "walk" if move["mp_used"] <= walk_mp else "run"


def path_final_prone(move: dict, unit_obs: dict) -> bool:
    """Java ``MovePath.getFinalProne``: a prone unit stays down on a move that
    spends no MP (the sim's game: also with a destroyed gyro), and on one of
    Princess's prone turns (``princess_paths``: ``"prone": True``)."""
    if not unit_obs.get("prone"):
        return False
    if move.get("prone"):
        return True
    gyro = unit_obs.get("crit_state", {}).get("gyro_hits", 0)
    return move["mp_used"] == 0 or (gyro >= 2 and not move.get("is_jump"))


# ---------------------------------------------------------------------------
# Line of sight: woods counts of LosEffects.calculateLOS
# ---------------------------------------------------------------------------

def _abs_height(board: Board, x: int, y: int, prone: bool, elev: int | None = None) -> int:
    """``hex level + entity elevation + height`` (Mek height 1, prone 0); the
    elevation is the unit's own (*elev*, an observation's) on a building hex
    (inside it, on its roof, in its basement: buildings step B4), else where
    a move puts a unit in the hex."""
    if elev is None or not board.has_building(x, y):
        elev = _mek_elevation(board, x, y)
    return board.elevation(x, y) + elev + (0 if prone else 1)


def _hex_woods(board: Board, hx: int, hy: int, ax: int, ay: int, tx: int, ty: int,
               att_h: int, tgt_h: int) -> tuple[int, int, bool]:
    """(light, heavy, blocked) of one intervening hex (``losForCoords``)."""
    if not board.in_bounds(hx, hy) or (hx, hy) == (ax, ay) or (hx, hy) == (tx, ty):
        return 0, 0, False
    hex_el = board.elevation(hx, hy)
    max_h = max(att_h, tgt_h)
    att_adj = _hex_distance_math(ax, ay, hx, hy) == 1
    tgt_adj = _hex_distance_math(tx, ty, hx, hy) == 1
    total_el = hex_el + (board.building_elev(hx, hy) if board.has_building(hx, hy) else 0)
    blocked = (total_el > max_h or (total_el > att_h and att_adj)
               or (total_el > tgt_h and tgt_adj))
    terrain = board.terrain(hx, hy)
    if terrain not in (Terrain.LIGHT_WOODS, Terrain.HEAVY_WOODS):
        return 0, 0, blocked
    terrain_el = hex_el + 2
    if (terrain_el > max_h or (terrain_el > att_h and att_adj)
            or (terrain_el > tgt_h and tgt_adj)):
        return (1, 0, blocked) if terrain == Terrain.LIGHT_WOODS else (0, 1, blocked)
    return 0, 0, blocked


def los_woods_count(board: Board, ax: int, ay: int, a_prone: bool,
                    tx: int, ty: int, t_prone: bool,
                    a_elev: int | None = None, t_elev: int | None = None) -> int:
    """Intervening light + heavy woods hexes on Java's line of sight from the
    attacker's hex to the target's (``LosEffects.calculateLOS``; the counts
    ``guessToHitModifierHelperForAnyAttack`` adds, each hex 1). A divided line
    takes the side with the larger modifier (``losDivided``: light + 2 x heavy,
    impossible when blocked or over 2), the right side on a tie, and stops
    before the split hexes when the shared hexes alone already block the line.
    No woods when either unit is under water. *a_elev* / *t_elev*: the
    units' own elevations (``_abs_height``); both units inside a building:
    Java's line through it (``los.java_los``, ``thruBldg``)."""
    if (ax, ay) == (tx, ty):
        return 0
    att_h = _abs_height(board, ax, ay, a_prone, a_elev)
    tgt_h = _abs_height(board, tx, ty, t_prone, t_elev)
    if att_h < board.elevation(ax, ay) or tgt_h < board.elevation(tx, ty):
        return 0        # underwater combat: woods are not checked
    if (board.has_any_building
            and los_in_building(board, ax, ay, att_h - board.elevation(ax, ay))
            and los_in_building(board, tx, ty, tgt_h - board.elevation(tx, ty))):
        j = java_los(board, ax, ay, att_h, 0 if a_prone else 1, tx, ty, tgt_h,
                     0 if t_prone else 1, both_inside=True)
        return j.light + j.heavy
    if _degree(ax, ay, tx, ty) % 60 != 30:
        light = heavy = 0
        for hx, hy in _intervening(ax, ay, tx, ty, board.neighbor_table):
            lw, hw, _ = _hex_woods(board, hx, hy, ax, ay, tx, ty, att_h, tgt_h)
            light += lw
            heavy += hw
        return light + heavy
    line = _intervening_split(ax, ay, tx, ty)
    light = heavy = 0
    blocked = False
    for i in range(3, len(line) - 2, 3):
        lw, hw, bl = _hex_woods(board, *line[i], ax, ay, tx, ty, att_h, tgt_h)
        light += lw
        heavy += hw
        blocked = blocked or bl
    if blocked or light + 2 * heavy > 2:
        return light + heavy    # losDivided returns before the split hexes
    sides = [[0, 0, False], [0, 0, False]]
    for i in range(1, len(line) - 2, 3):
        for s in (0, 1):
            lw, hw, bl = _hex_woods(board, *line[i + s], ax, ay, tx, ty, att_h, tgt_h)
            sides[s][0] += lw
            sides[s][1] += hw
            sides[s][2] = sides[s][2] or bl

    def value(side) -> float:
        lw, hw, bl = side
        if bl or lw + 2 * hw > 2:
            return math.inf
        return lw + 2 * hw

    chosen = sides[0] if value(sides[0]) > value(sides[1]) else sides[1]
    return light + heavy + chosen[0] + chosen[1]


# ---------------------------------------------------------------------------
# Per-decision context and the three terms
# ---------------------------------------------------------------------------

class PhysicalContext(NamedTuple):
    """What the three terms need of one Princess decision."""
    moved: bool                 # enemy evaluated as moved (evaluateMovedEnemy)
    ex: int
    ey: int
    walk_mp: int
    # own kick: the enemy as the target
    my_dmg: int                 # floor(weight / 5)
    my_fixed: int | None        # path-independent part of the TN; None = impossible
    my_elev: int                # Princess's current elevation above her hex
    tgt_elev: int               # enemy's base level
    tgt_top: int                # enemy's base level + height
    # the enemy's kick: Princess's path end as the target
    their_dmg: int
    their_fixed: int | None
    their_facing: int           # enemy's secondary facing
    att_elev: int               # enemy's base level
    my_height_now: int          # Princess's current height (prone: 0)
    their_woods_los: int        # woods on the line enemy -> Princess (current hexes)
    # the flank kick
    flank_dmg: float
    enemy_ends: frozenset | None


def physical_context(unit_obs: dict, enemy_obs: dict, board: Board, enemy_has_moved: bool,
                     enemy_ends=None) -> PhysicalContext:
    """The decision's constants: everything that does not depend on the path."""
    ux, uy = unit_obs["x"], unit_obs["y"]
    ex, ey = enemy_obs["x"], enemy_obs["y"]
    u_prone = bool(unit_obs.get("prone"))
    e_prone = bool(enemy_obs.get("prone"))
    # EntityState.isImmobile = Entity.isImmobile: shut down or pilot unconscious
    u_immobile = bool(unit_obs.get("shutdown") or unit_obs.get("crew_unconscious"))

    # own kick: PhysicalInfo(me, EntityState(path), enemy, null): initDamage
    # builds the missing target state as ``new EntityState(getTarget())``,
    # and getTarget() is a Targetable, so the Targetable constructor runs:
    # immobile (-4), not prone, no movement (no TMM) — whatever the enemy did.
    my_fixed: int | None = None
    if not _has_hip_crit(unit_obs) and _in_weapon_range(unit_obs):
        my_fixed = -4
        my_fixed += _woods_mod(board, ex, ey, los_woods_count(
            board, ux, uy, u_prone, ex, ey, e_prone,
            _own_elevation(unit_obs, board), _own_elevation(enemy_obs, board)))
        my_fixed += unit_obs.get("piloting", 5) - 2 + _right_leg_mod(unit_obs)
    tgt_elev = board.elevation(ex, ey) + _own_elevation(enemy_obs, board)

    # the enemy's kick: guessToHitModifierPhysical(enemy, EntityState(enemy), me, path)
    their_fixed: int | None = None
    e_mt = _movement_type(enemy_obs)
    if (not e_prone and not _has_hip_crit(enemy_obs) and e_mt in _ATTACKER_MOVE_MOD
            and _in_weapon_range(enemy_obs)):
        their_fixed = _ATTACKER_MOVE_MOD[e_mt]
        if u_immobile:
            their_fixed -= 4
        their_fixed += enemy_obs.get("piloting", 5) - 2 + _right_leg_mod(enemy_obs)

    return PhysicalContext(
        moved=enemy_has_moved, ex=ex, ey=ey, walk_mp=unit_obs.get("mp_walk", 0),
        my_dmg=int(math.floor(_weight(unit_obs) / 5.0)), my_fixed=my_fixed,
        my_elev=_own_elevation(unit_obs, board), tgt_elev=tgt_elev,
        tgt_top=tgt_elev + (0 if e_prone else 1),
        their_dmg=int(math.floor(_weight(enemy_obs) / 5.0)), their_fixed=their_fixed,
        their_facing=enemy_obs.get("secondary_facing", enemy_obs.get("facing", 0)),
        att_elev=tgt_elev, my_height_now=0 if u_prone else 1,
        their_woods_los=los_woods_count(board, ex, ey, e_prone, ux, uy, u_prone,
                                        _own_elevation(enemy_obs, board),
                                        _own_elevation(unit_obs, board)),
        flank_dmg=math.ceil(_weight(enemy_obs) / 5.0) * _FLANK_DISCOUNT,
        enemy_ends=frozenset(enemy_ends) if enemy_ends is not None else None,
    )


def board_woods_level(board: Board, x: int, y: int) -> int:
    """``hex.terrainLevel(WOODS)``: light 1, heavy 2."""
    t = board.terrain(x, y)
    return 1 if t == Terrain.LIGHT_WOODS else 2 if t == Terrain.HEAVY_WOODS else 0


def _woods_mod(board: Board, x: int, y: int, los_count: int) -> int:
    """The guess's woods modifier: ``targetHex.terrainLevel(WOODS)`` plus the
    intervening woods hexes. ``terrainLevel`` of a hex without woods is
    ``Terrain.LEVEL_NONE`` (Integer.MIN_VALUE), so the sum stays below 1 and
    the line's woods add nothing unless the target hex is wooded."""
    level = board_woods_level(board, x, y)
    return level + los_count if level >= 1 else 0


def _rel_dir(board: Board, x1: int, y1: int, x2: int, y2: int, facing: int) -> int:
    return int(((round(board.hex_bearing(x1, y1, x2, y2)) - facing * 60) % 360) // 60)


def _in_forward_arc(board: Board, x1: int, y1: int, facing: int, x2: int, y2: int) -> bool:
    """``Compute.ARC_FORWARD`` for an adjacent hex: relative angle 300-60."""
    return _rel_dir(board, x1, y1, x2, y2, facing) in (5, 0, 1)


def kick_expected(dmg: int, tn: int | None) -> float:
    """PhysicalInfo: expected damage of a kick at to-hit ``tn``."""
    if tn is None or tn > 12:
        return 0.0
    p = to_hit_probability(tn)
    if p <= _KICK_GATE:
        return 0.0
    return dmg * p


def my_kick_tn(move: dict, unit_obs: dict, ctx: PhysicalContext, board: Board) -> int | None:
    """Java's guessed to-hit number of Princess's right kick from the path's
    end at the enemy (None: impossible)."""
    dx, dy, f = move["dest_x"], move["dest_y"], move["facing"]
    if ctx.my_fixed is None or board.hex_distance(dx, dy, ctx.ex, ctx.ey) > 1:
        return None
    mt = path_movement_type(move, ctx.walk_mp, unit_obs)
    if mt == "sprint" or path_final_prone(move, unit_obs):
        return None     # sprinted: automatic failure; prone: no kick
    if not _in_forward_arc(board, dx, dy, f, ctx.ex, ctx.ey):
        return None
    a_elev = ctx.my_elev + board.elevation(dx, dy)
    if a_elev < ctx.tgt_elev or a_elev > ctx.tgt_top:
        return None
    return ctx.my_fixed + _ATTACKER_MOVE_MOD[mt]


def their_kick_tn(move: dict, unit_obs: dict, ctx: PhysicalContext, board: Board) -> int | None:
    """Java's guessed to-hit number of the enemy's right kick at the path's
    end (None: impossible)."""
    dx, dy = move["dest_x"], move["dest_y"]
    if ctx.their_fixed is None or board.hex_distance(dx, dy, ctx.ex, ctx.ey) > 1:
        return None
    if not _in_forward_arc(board, ctx.ex, ctx.ey, ctx.their_facing, dx, dy):
        return None
    t_elev = ctx.my_elev + board.elevation(dx, dy)
    if ctx.att_elev < t_elev or ctx.att_elev > t_elev + ctx.my_height_now:
        return None
    mt = path_movement_type(move, ctx.walk_mp, unit_obs)
    tn = ctx.their_fixed + target_movement_modifier(move.get("hexes_moved", 0),
                                                    is_jump=(mt == "jump"))
    if mt == "sprint":
        tn -= 1     # TH_TAR_SPRINT (FireControl.java:384-387)
    tn += _woods_mod(board, dx, dy, ctx.their_woods_los)
    if path_final_prone(move, unit_obs):
        tn -= 2
    return tn


def my_kick_damage(move: dict, unit_obs: dict, ctx: PhysicalContext, board: Board) -> float:
    """``calculateMyKickDamagePotential`` (moved enemy, path within one hex)."""
    if not ctx.moved:
        return 0.0
    return kick_expected(ctx.my_dmg, my_kick_tn(move, unit_obs, ctx, board))


def their_kick_damage(move: dict, unit_obs: dict, ctx: PhysicalContext, board: Board) -> float:
    """``calculateKickDamagePotential`` (moved enemy, path within one hex)."""
    if not ctx.moved:
        return 0.0
    return kick_expected(ctx.their_dmg, their_kick_tn(move, unit_obs, ctx, board))


def flank_kick_damage(move: dict, ctx: PhysicalContext) -> float:
    """``canFlankAndKick`` term of ``evaluateUnmovedEnemy``."""
    if ctx.moved or not ctx.enemy_ends:
        return 0.0
    x, y, f = move["dest_x"], move["dest_y"], move["facing"]
    behind = _translated(x, y, (f + 3) % 6)
    left = _translated(x, y, (f + 2) % 6)
    right = _translated(x, y, (f + 4) % 6)
    ends = ctx.enemy_ends
    for (hx, hy), facings in ((behind, (f, f + 1, f + 5)), (left, (f, f + 4, f + 5)),
                              (right, (f, f + 1, f + 2))):
        for g in facings:
            if (hx, hy, g % 6) in ends:
                return ctx.flank_dmg
    return 0.0
