"""Where a unit is in its hex: ``Unit.elevation`` and its accessor.

``Unit.elevation`` is Java's ``Entity.getElevation()``: the unit's base above
the level of its hex -- 0 on the ground, minus the depth standing on the bottom
of water, the building's height on a roof, the bridge's elevation on a deck
(and, once the buildings port has them, 0 inside a building at ground level and
-1 / -2 in a basement).

Scope step B1 (2026-11-29) introduced the state **without changing a game**:
every code path that sets a unit's position seats it with ``place`` at the value
the sim's hex-derived rules have always implied (``hex_elevation``: deck, else
roof, else the bottom of the water), and the readers of a *unit's own*
elevation go through ``unit_elevation``. A later step that puts a unit somewhere
else in its hex (a skid into a building, a basement, the water under a bridge)
calls ``unit.place(x, y, elevation)`` with that value and the switched readers
follow.

Staleness. ``Unit.place`` records the hex the elevation was set for
(``Unit.elevation_at``). ``unit_elevation`` returns the stored value only while
the unit is still on that hex; a unit whose ``x`` / ``y`` were assigned directly
(test fixtures, probes, tools) reads ``hex_elevation`` of the hex it is on, the
elevation a move there would give it; a hypothetical copy of a unit (a ghost
of ``reply.py``) says so with ``elevation_at = None``. Terrain that changes under a unit (a
collapse) does not move it: the code that collapses the hex calls ``settle``.

``MEGAMEK_CHECK_ELEVATION`` (read at import) turns the accessor into a checker
for test runs: ``stale`` raises when the game reads a unit whose position was
set without ``place``; ``hex`` also raises when the stored value is not
``hex_elevation`` of the unit's hex, except for a unit inside a building
(``in_building``): the B1 invariant narrowed by step B2, which seats units
inside buildings and in basements (a skid, a displacement, a basement
collapse) and keeps them there through stays, turns and falls in place.
"""
from __future__ import annotations

import os

_CHECK = os.environ.get("MEGAMEK_CHECK_ELEVATION", "")
if _CHECK not in ("", "stale", "hex"):
    raise ValueError(f"MEGAMEK_CHECK_ELEVATION={_CHECK!r}: expected 'stale' or 'hex'")


class StaleElevation(AssertionError):
    """Raised under ``MEGAMEK_CHECK_ELEVATION`` (see the module docstring)."""


def hex_elevation(board, x: int, y: int) -> int:
    """Elevation of a mek that a move puts in hex (x, y), above the hex level,
    with climb mode on (the sim's only mode): on the bridge deck, else on the
    roof (the hex's own ``bldg_elev``), else on the bottom of the water, 0 on
    open ground. The one definition of what was ``los._mek_elevation`` and
    ``princess_longrange.unit_elevation``; use it for a *hypothetical* position
    (a candidate destination, a ghost) and ``unit_elevation`` for a unit."""
    if board._bridge_cf[x][y] > 0:
        return board._bridge_elev[x][y]
    if board._bldg_cf[x][y] > 0:
        return board._bldg_elev[x][y]
    return -board._depth[x][y]


def place(unit, board, x: int, y: int) -> None:
    """Put *unit* in hex (x, y) where a move puts it (``hex_elevation``)."""
    unit.place(x, y, hex_elevation(board, x, y))


def settle(unit, board) -> None:
    """Re-seat *unit* in the hex it is in: after the terrain under it changed
    (a building or bridge collapse -- today the occupant is left standing on
    what remains, as before B1), or for a unit positioned by direct
    assignment."""
    unit.place(unit.x, unit.y, hex_elevation(board, unit.x, unit.y))


def settle_hex(units, board, x: int, y: int) -> None:
    """``settle`` every unit of *units* that is in hex (x, y)."""
    for u in units:
        if u is not None and u.x == x and u.y == y:
            settle(u, board)


def move_end_elevation(unit, board, move: dict) -> int:
    """The elevation *move* leaves *unit* at: the move's ``end_elevation``
    when it carries one (a move from inside a building, whose steps' elevations
    Java computes with ``Entity.calcElevation``), else the unit's own for a
    ground move that stays in its hex (Java computes a step's elevation only
    on a hex step: a stay, turns and getting up keep it, MoveStep.java:605-650),
    else where a move puts a unit in the destination hex (``hex_elevation``)."""
    e = move.get("end_elevation")
    if e is not None:
        return e
    x, y = move["dest_x"], move["dest_y"]
    if (x, y) == (unit.x, unit.y) and not (move.get("is_jump") or move.get("jumping")):
        return unit_elevation(unit, board)
    return hex_elevation(board, x, y)


def unit_elevation(unit, board) -> int:
    """*unit*'s elevation above the level of its hex (Java
    ``Entity.getElevation()``): the stored ``Unit.elevation`` while the unit is
    on the hex it was set for, else ``hex_elevation`` of the hex it is on."""
    x, y = unit.x, unit.y
    try:
        if unit.elevation_at == (x, y):
            return unit.elevation
    except AttributeError:      # a stand-in without the state (test doubles)
        pass
    return hex_elevation(board, x, y)


def _checked_unit_elevation(unit, board) -> int:
    x, y = unit.x, unit.y
    implied = hex_elevation(board, x, y)
    at = getattr(unit, "elevation_at", None)
    if at is None:      # a ghost / stand-in: deliberately where its hex implies
        return implied
    if at != (x, y):
        raise StaleElevation(
            f"unit {unit.entity_id} at ({x}, {y}): elevation was set for {at}")
    if (_CHECK == "hex" and unit.elevation != implied
            and not in_building_at(board, unit.elevation, x, y)):
        raise StaleElevation(
            f"unit {unit.entity_id} at ({x}, {y}): elevation {unit.elevation}, "
            f"the hex implies {implied}")
    return unit.elevation


if _CHECK:
    _fast_unit_elevation = unit_elevation
    unit_elevation = _checked_unit_elevation    # noqa: F811


def base_level(unit, board) -> int:
    """Absolute level of *unit*'s base: Java ``hex.getLevel() +
    entity.getElevation()``."""
    return board._elev[unit.x][unit.y] + unit_elevation(unit, board)


def legacy_los_height(unit, board) -> int:
    """Absolute height of *unit*'s top as the sim's line of sight and fire draw
    it (was ``los.los_height(board, x, y, prone)`` on the unit's hex): hex
    level + elevation + height (1 standing, 0 prone) -- **except on a building
    hex, where the unit is drawn standing on the hex surface (level + 1)
    whether it stands or lies prone and whatever its elevation**. That
    exception is the LOS / fire subsystem's own convention, kept by B1 (the
    movement, melee and Princess readers put the same unit on the roof); scope
    step B4 replaces it with level + elevation + height.
    ``tests/test_water_cover.py::TestRoofUnchanged`` pins it."""
    x, y = unit.x, unit.y
    if board._bldg_cf[x][y] > 0 and board._bridge_cf[x][y] <= 0:
        return board._elev[x][y] + 1
    return board._elev[x][y] + unit_elevation(unit, board) + (0 if unit.prone else 1)


def in_building_at(board, elevation: int, x: int, y: int) -> bool:
    """Java ``Compute.isInBuilding(game, elevation, coords, boardId)``
    (Compute.java:6328-6346): the hex has a building (``BLDG_ELEV``) and
    ``-basementDepth <= elevation < its height`` -- the hex's own height,
    the basement depth once rolled. On the roof (elevation = height) a unit
    is not inside."""
    if board._bldg_cf[x][y] <= 0:
        return False
    return -board.basement_depth(x, y) <= elevation < board._bldg_elev[x][y]


def in_building(unit, board) -> bool:
    """Java ``Compute.isInBuilding(game, entity)``: *unit* at its own
    elevation inside the building of its hex (ground floor, an upper floor
    or the basement). A unit not seated on its hex (a probe, a ghost) reads
    the hex's elevation, which is never inside (``hex_elevation``: the roof)."""
    if getattr(unit, "elevation_at", None) != (unit.x, unit.y):
        return False
    return in_building_at(board, unit.elevation, unit.x, unit.y)


#: Mek.getMaxElevationChange() for the sim's biped meks
_MAX_ELEVATION_CHANGE = 2
_LEVEL_NONE = -(2 ** 31)        # Terrain.LEVEL_NONE (Hex.terrainLevel of a terrain the hex lacks)


def calc_elevation(board, cur: tuple[int, int], nxt: tuple[int, int], assumed: int,
                   climb: bool, own_elevation: int) -> int:
    """Java ``Entity.calcElevation(current, next, assumedElevation, climb)``
    (Entity.java:2317-2480, megamek 0f4d8ec25c) for a biped mek on the
    ground that is not jumping: the elevation above *nxt*'s level a mek at
    *assumed* above *cur*'s level comes to in *nxt*. *own_elevation* is the
    entity's own ``elevation`` field, which branch C reads (Entity.java:
    2445). Water (:2380-2407): the depth of the hex left is added, the depth
    of the hex entered taken off. Buildings (:2410-2458), with ``building*``
    = max(-depth incl. a rolled basement, the hex's own ``BLDG_ELEV``):
    A) on the current building level in climb mode, or above the next one:
    the next level; B) the next building top higher: in climb mode the roof,
    or the next hex's level when that top is above 2 (a mek steps in at the
    ground floor); else into a collapsed basement, else the same absolute
    height; C) the entity at the bottom of its hex (``elevation ==
    -depth(true)``): in climb mode the next roof, from a known basement's
    floor the next basement's floor, else the same absolute height.
    Bridges (:2460-2478): the deck when reachable and in climb mode or the
    ground is no valid elevation (the sim's meks: water deeper than the
    surface, ``isElevationValid`` stands in as "the hex has water")."""
    cx, cy = cur
    nx, ny = nxt
    ret = assumed
    prev_water = board._depth[cx][cy]
    ret += prev_water
    water = board._depth[nx][ny]
    ret -= water
    cur_bldg = board._bldg_cf[cx][cy] > 0
    nxt_bldg = board._bldg_cf[nx][ny] > 0
    if cur_bldg or nxt_bldg:
        c_level, n_level = board._elev[cx][cy], board._elev[nx][ny]
        c_depth = prev_water + (board.basement_depth(cx, cy) if cur_bldg else 0)
        n_depth = water + (board.basement_depth(nx, ny) if nxt_bldg else 0)
        b_cur = max(-c_depth, board._bldg_elev[cx][cy] if cur_bldg else _LEVEL_NONE)
        b_next = max(-n_depth, board._bldg_elev[nx][ny] if nxt_bldg else _LEVEL_NONE)
        if (assumed == b_cur and climb) or ret > b_next:
            ret = b_next
        elif b_next + n_level > b_cur + c_level:
            n_base = board._bldg_basement[nx][ny] if nxt_bldg else 0
            if climb:
                if b_next + n_level > _MAX_ELEVATION_CHANGE and nxt_bldg:
                    ret = n_level
                else:
                    ret = b_next + n_level
            elif (assumed == 0 and n_base > 1
                    and nxt_bldg and board._bldg_basement_collapsed[nx][ny]):
                ret -= board.basement_depth(nx, ny)
            else:
                ret += c_level - n_level
        elif own_elevation == -c_depth:
            c_base = board._bldg_basement[cx][cy] if cur_bldg else 0
            if climb:
                ret = b_next + n_level
            elif c_base > 1 and assumed == -board.basement_depth(cx, cy):
                ret = -(board.basement_depth(nx, ny) if nxt_bldg else 0)
            else:
                ret += c_level - n_level
    if board._bridge_cf[nx][ny] > 0 or board._bridge_cf[cx][cy] > 0:
        bridge_elev = board._bridge_elev[nx][ny] if board._bridge_cf[nx][ny] > 0 else 0
        diff = abs((board._elev[nx][ny] + bridge_elev) - (board._elev[cx][cy] + assumed))
        if diff <= _MAX_ELEVATION_CHANGE and (climb or water > 0):
            ret = bridge_elev
    return ret
