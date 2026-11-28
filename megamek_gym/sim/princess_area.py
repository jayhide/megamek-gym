"""Princess's picture of an enemy that has not moved yet: the convex hex area
of its potential end hexes and the two geometric questions her path score
asks of it.

Java's ``BasicPathRanker.evaluateUnmovedEnemy`` (BasicPathRanker.java:233-290)
does not look at the enemy's reachable hexes one by one. It reads the
``ConvexBoardArea`` the path enumerator built from the enemy's potential end
positions (``PathEnumerator.recalculateMovesForWorker``, PathEnumerator.java:
344-348: ``addCoordFacingCombos`` over ``getUnitPotentialLocations``, hexes on
the board only) and asks

* ``getClosestCoordsTo(her end hex)`` (``BasicPathRanker.getClosestCoordsTo``,
  :149-155): the range both weapon estimates are taken at;
* ``isInMyLoS`` (:157-160): whether the whole area lies between two hex lines
  through the hex behind her end hex (``HexLine.judgeArea``), the condition for
  crediting her own fire.

This module is a line-for-line port of ``geometry/HexLine.java`` and
``geometry/ConvexBoardArea.java`` with Java's integer arithmetic (``/``
truncates toward zero, ``(int)`` casts truncate) and ``Coords.distance`` /
``Coords.translated`` (board/Coords.java:291-353, 486-505), which also take the
off-board coordinates the area's vertices and the hex behind an edge hex can
have. Pinned per path against the real Princess in
``tests/test_princess_unmoved.py``.
"""
from __future__ import annotations

from typing import Iterable


def _jdiv(a: int, b: int) -> int:
    """Java's ``int`` division (truncates toward zero)."""
    q = abs(a) // abs(b)
    return q if (a >= 0) == (b > 0) else -q


def java_distance(x1: int, y1: int, x2: int, y2: int) -> int:
    """``Coords.distance`` (Coords.java:491-505), for any coordinates."""
    xd = abs(x1 - x2)
    yo = xd // 2 + (1 if (x1 & 1) == 0 and (x2 & 1) == 1 else 0)
    y_min = y1 - yo
    y_max = y_min + xd
    ym = 0
    if y2 < y_min:
        ym = y_min - y2
    if y2 > y_max:
        ym = y2 - y_max
    return xd + ym


def translated(x: int, y: int, d: int) -> tuple[int, int]:
    """``Coords.translated(dir)`` (Coords.java:291-353): the adjacent hex in
    direction *d*."""
    nx = x + 1 if d in (1, 2) else x - 1 if d in (4, 5) else x
    if d == 0:
        ny = y - 1
    elif d in (1, 5):
        ny = y - _jdiv(2 - (x & 1), 2)
    elif d in (2, 4):
        ny = y + _jdiv(1 + (x & 1), 2)
    else:
        ny = y + 1
    return nx, ny


def _intercept(x: int, y: int, d: int) -> int:
    """``HexLine(Coords, dir)``'s intercept (HexLine.java:39-49)."""
    if d in (0, 3):
        return x
    if d in (1, 4):
        return y + _jdiv(x + 1, 2)
    return y - _jdiv(x, 2)


class HexLine:
    """``geometry/HexLine.java``."""
    __slots__ = ("direction", "intercept")

    def __init__(self, x: int, y: int, d: int):
        self.direction = d
        self.intercept = _intercept(x, y, d)

    def judge_point(self, x: int, y: int) -> int:
        """``judgePoint`` (:57-66): -1 left, +1 right, 0 on the line."""
        c = _intercept(x, y, self.direction)
        if c < self.intercept:
            return -1 if self.direction < 3 else 1
        if c > self.intercept:
            return 1 if self.direction < 3 else -1
        return 0

    def judge_area(self, area: "ConvexBoardArea") -> int:
        """``judgeArea`` (:84-107): -1 the area wholly left of the line, +1
        wholly right, 0 divided (or an edge on the line, or no area)."""
        d = self.direction
        flip = d > 2
        e1, e2 = area.edges[d], area.edges[(d + 3) % 6]
        if e1 is None or e2 is None:
            return 0        # Java logs an error and returns 0
        if e1.intercept == self.intercept or e2.intercept == self.intercept:
            return 0
        one = (e1.intercept < self.intercept) ^ flip
        two = (e2.intercept < self.intercept) ^ flip
        if one and two:
            return 1
        if not one and not two:
            return -1
        return 0

    def y_from_x(self, x: int) -> int:
        """``getYFromX`` (:112-121)."""
        d = self.direction
        if d in (0, 3):
            return 0
        if d in (1, 4):
            return self.intercept - _jdiv(x + 1, 2)
        return self.intercept + _jdiv(x, 2)

    def intersection(self, other: "HexLine") -> tuple[int, int] | None:
        """``getIntersection`` (:127-143); None for parallel lines."""
        if other.direction % 3 == self.direction % 3:
            return None
        if other.direction == 0:
            return other.intersection(self)
        if self.direction == 2:
            return other.intersection(self)
        if self.direction in (0, 3):
            return self.intercept, other.y_from_x(self.intercept)
        x = self.intercept - other.intercept
        return x, self.y_from_x(x)

    def closest_point(self, x: int, y: int) -> tuple[int, int]:
        """``getClosestPoint`` (:148-159), with Java's ``(int)`` casts."""
        d = self.direction
        if d in (0, 3):
            return self.intercept, y
        if d in (1, 4):
            mx = int((-2.0 / 3.0) * (self.intercept - 0.5 - y - (2.0 * x)))
        else:
            mx = int((-5.0 / 3.0) * (self.intercept - float(y) - (2.0 * x)))
        return mx, self.y_from_x(mx)


class ConvexBoardArea:
    """``geometry/ConvexBoardArea.java``: six edge lines, one per direction,
    each through the most extreme point added in its direction."""
    __slots__ = ("edges", "_vertices")

    def __init__(self, points: Iterable[tuple[int, int]] = ()):
        self.edges: list[HexLine | None] = [None] * 6
        self._vertices: list[tuple[int, int] | None] = [None] * 6
        for x, y in points:
            self.expand_to_include(x, y)

    @classmethod
    def of_potential_locations(cls, ends: Iterable[tuple], board) -> "ConvexBoardArea":
        """``addCoordFacingCombos`` (:79-86): the hexes of (x, y, ...) end
        positions that are on the board."""
        w, h = board.width, board.height
        return cls((e[0], e[1]) for e in ends if 0 <= e[0] < w and 0 <= e[1] < h)

    def expand_to_include(self, x: int, y: int) -> None:
        """``expandToInclude`` (:106-114)."""
        for i in range(6):
            e = self.edges[i]
            if e is None or e.judge_point(x, y) > 0:
                self.edges[i] = HexLine(x, y, i)
        self._vertices = [None] * 6

    def contains(self, x: int, y: int) -> bool:
        """``contains`` (:91-101)."""
        if self.edges[0] is None:
            return False
        return all(e.judge_point(x, y) <= 0 for e in self.edges)

    def vertex(self, i: int) -> tuple[int, int] | None:
        """``getVertexNum`` (:119-133)."""
        v = self._vertices[i]
        if v is None:
            a, b = self.edges[i], self.edges[(i + 1) % 6]
            if a is None or b is None:
                return None
            v = self._vertices[i] = a.intersection(b)
        return v

    def closest_coords_to(self, x: int, y: int) -> tuple[int, int]:
        """``getClosestCoordsTo`` (:138-164): the vertex or edge point nearest
        a hex outside the area, the hex itself when inside (or with no
        area)."""
        closest = None
        closest_dist = 0
        for i in range(6):
            e = self.edges[i]
            if e is None:
                continue
            if e.judge_point(x, y) > 0:
                vx, vy = self.vertex(i)
                vd = java_distance(vx, vy, x, y)
                if closest is None or vd < closest_dist:
                    closest, closest_dist = (vx, vy), vd
                ox, oy = e.closest_point(x, y)
                if self.contains(ox, oy):
                    od = java_distance(ox, oy, x, y)
                    if od < closest_dist:
                        closest, closest_dist = (ox, oy), od
        return (x, y) if closest is None else closest


def closest_range(area: ConvexBoardArea, x: int, y: int) -> int:
    """``evaluateUnmovedEnemy``'s range (BasicPathRanker.java:250-256):
    ``closest.distance(finalCoords)``, with ``Coords.distance`` taken from the
    closest point (it is not symmetric for off-board points)."""
    cx, cy = area.closest_coords_to(x, y)
    return java_distance(cx, cy, x, y)


def in_my_los(area: ConvexBoardArea, x: int, y: int, facing: int,
              can_twist: bool) -> bool:
    """``isInMyLoS`` with the bounds of ``evaluateUnmovedEnemy``
    (BasicPathRanker.java:242, 258-273): two hex lines through the hex behind
    her end hex, at facing ± 2 hexsides for a unit that can change its
    secondary facing (``Mek.canChangeSecondaryFacing``: not prone, no
    no-twist quirk), ± 1 otherwise; the whole area right of the left bound
    and left of the right bound."""
    bx, by = translated(x, y, (facing + 3) % 6)
    if can_twist:
        left, right = (facing + 2) % 6, (facing + 4) % 6
    else:
        left, right = (facing + 1) % 6, (facing + 5) % 6
    return (HexLine(bx, by, left).judge_area(area) > 0
            and HexLine(bx, by, right).judge_area(area) < 0)
