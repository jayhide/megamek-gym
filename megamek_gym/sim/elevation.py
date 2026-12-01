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
``hex_elevation`` of the unit's hex -- the B1 invariant ("exactly what the hex
implied"), which a step that seats units inside buildings must stop asserting.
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
    if _CHECK == "hex" and unit.elevation != implied:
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
