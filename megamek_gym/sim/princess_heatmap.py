"""Princess's friendly heat map: the anchor of her herding term.

Java's path ranker herds to ``Princess.getFriendlyHotSpot(her hex)``
(``PathRanker.java:119``), the friendly ``HeatMap``'s nearest top-rated hot
spot, and only without one to her allies' centre (none in 1 v 1). The
herding term is ``distance(anchor, path's final hex) x herdMentality``
(``BasicPathRanker.calculateHerdingMod``, BasicPathRanker.java:622-633).

The map (``Princess.initFriendlyHeatMap``, Princess.java:4186: movement
weight 5, trim threshold 0.6, activity decay -200, friendly team) changes at
two points of a round:

* her move (``Princess.calculateMoveTurn``, Princess.java:2226;
  ``HeatMap.updateTrackers(MovePath)``): nothing for an empty path; else the
  activity at the path's last step hex grows by the unit's weight
  (``getTeamWeightAdjustment``: ``max(BV - 100 x max(any-type jump MP, walk
  MP), 1)``, BV her current battle value, ``battle_value.current_bv``), and
  that hex becomes her last known position;
* the end phase (``Princess.updateFriendlyHeatMap``, Princess.java:4214):
  her team's units that are not hers (none: one Princess owns every
  opponent) would be tracked; the last known positions are refreshed to the
  units' hexes (a unit out of the game is dropped); ``ageMaps``: an entry
  that is not a tracked unit's last known hex halves (floor), one that is
  loses 200 (floor 0); if 60 % or more of the entries are 0 they all go; at
  most 100 entries.

``getHotSpot(position, true)`` reads Java's ``HashMap`` iteration order (the
top-rated positions in that order, then a loop that keeps the first nearer
than a running bound the loop sets to a *direction*, not a distance), so the
activity map here keeps that order (``JavaCoordsMap``). The movement maps
of ``HeatMap`` do not feed the hot spot and are not kept.

Pinned per decision on the real Princess (``tests/test_princess_herding.py``).
A new Princess plays every game in the RL harness (``RLGameRunner
.replacePrincess``), so the map starts empty each game (``Game.reset``).
"""
from __future__ import annotations

import math

_MIN_DECAY = -1
_ACTIVITY_DECAY = -200      # initFriendlyHeatMap: setActivityDecay(-200)
_TRIM_THRESHOLD = 0.6       # setMapTrimThreshold(0.6)
_ENEMY_TRIM_THRESHOLD = 0.5  # initEnemyHeatMaps: setMapTrimThreshold(0.5)
_REMOVAL_WEIGHT = 0         # HeatMap default
_MAX_ENTRIES = 100          # MAX_TRACKER_ENTRIES
_HEX_SIDE = math.pi / 3.0


def java_hash(x: int, y: int) -> int:
    """``HashMap.hash(Coords)``: ``Objects.hash(x, y)`` spread by ``h ^ h >>> 16``."""
    h = (31 * (31 + x) + y) & 0xFFFFFFFF
    return h ^ (h >> 16)


class JavaCoordsMap:
    """A ``java.util.HashMap<Coords, Integer>`` with Java's iteration order:
    by bucket (``hash & (capacity - 1)``), within a bucket by insertion
    (a split on resize keeps the relative order; a re-inserted key goes to
    the tail). Capacity 16, doubled past 3/4 load or when a bucket would hold
    nine entries below capacity 64 (``treeifyBin`` resizes instead).

    Not ported: at capacity 64 or more a ninth key in one bucket makes Java
    turn the bucket into a red-black tree (``HashMap.treeifyBin`` →
    ``TreeNode.treeify``), whose ``moveRootToFront`` and ``putTreeVal``
    (a new node linked after its tree parent) change the bucket's iteration
    order. ``treeified`` counts such insertions (``Game`` reports it in the
    round log as ``princess_heatmap_treeified``); from the first one on the
    order here is not Java's. Only a 32-column board can hold nine hexes in
    one bucket of 64 (Grasslands; ``tests/test_princess_herding.py
    ::TestRules::test_treeify_reachable_only_on_wide_boards``), and only a map
    that has held more than 48 entries has capacity 64 (docs/sim-status.md)."""

    __slots__ = ("_vals", "_seq", "_next", "cap", "treeified")

    def __init__(self) -> None:
        self._vals: dict[tuple[int, int], int] = {}
        self._seq: dict[tuple[int, int], int] = {}
        self._next = 0
        self.cap = 16
        self.treeified = 0

    def copy(self) -> "JavaCoordsMap":
        c = JavaCoordsMap()
        c._vals = dict(self._vals)
        c._seq = dict(self._seq)
        c._next = self._next
        c.cap = self.cap
        c.treeified = self.treeified
        return c

    def __len__(self) -> int:
        return len(self._vals)

    def __contains__(self, k) -> bool:
        return k in self._vals

    def get(self, k, default=None):
        return self._vals.get(k, default)

    def put(self, k: tuple[int, int], v: int) -> None:
        if k in self._vals:
            self._vals[k] = v
            return
        mask = self.cap - 1
        b = java_hash(*k) & mask
        if sum(1 for o in self._vals if java_hash(*o) & mask == b) >= 8:
            if self.cap < 64:
                self.cap *= 2          # treeifyBin resizes a small table
            else:
                self.treeified += 1    # Java treeifies the bucket: not ported
        self._vals[k] = v
        self._seq[k] = self._next
        self._next += 1
        while len(self._vals) > self.cap * 3 // 4:
            self.cap *= 2

    def remove_if(self, pred) -> None:
        for k in [k for k, v in self._vals.items() if pred(v)]:
            del self._vals[k]
            del self._seq[k]

    def keys(self) -> list[tuple[int, int]]:
        """Keys in Java's iteration order."""
        mask = self.cap - 1
        return sorted(self._vals, key=lambda k: (java_hash(*k) & mask, self._seq[k]))

    def items(self) -> list[tuple[tuple[int, int], int]]:
        return [(k, self._vals[k]) for k in self.keys()]


def _java_round(v: float) -> int:
    """``Math.round(double)``: floor(v + 0.5)."""
    return math.floor(v + 0.5)


def java_direction(x1: int, y1: int, x2: int, y2: int) -> int:
    """``Coords.direction`` (Coords.java:388): ``Math.round(radian / (pi / 3)) % 6``
    with Java's rounding (half up: 5 for a hex to itself)."""
    from megamek_gym.sim.los import _radian
    return _java_round(_radian(x1, y1, x2, y2) / _HEX_SIDE) % 6


def _hex_distance(x1: int, y1: int, x2: int, y2: int) -> int:
    from megamek_gym.reward import hex_distance
    return hex_distance(x1, y1, x2, y2)


def java_double_sum(values) -> float:
    """``DoubleStream.sum()`` of the JDK the bridge runs on (17.0.21):
    Kahan-compensated, final ``sum - compensation`` (checked bit for bit on
    20,000 random sums against ``java``)."""
    s = c = 0.0
    for v in values:
        t = v - c
        u = s + t
        c = (u - s) - t
        s = u
    return s - c


def _rating(activity: JavaCoordsMap, pos: tuple[int, int]) -> int:
    """``HeatMap.getHotSpotRating`` (HeatMap.java:921-945) on *activity*: the
    single entry's weight, else ``floor(sum w * (L - d) / L)`` over every
    entry in iteration order (L: the farthest entry's distance)."""
    items = activity.items()
    if len(items) == 1:
        return items[0][1]
    px, py = pos
    dists = [_hex_distance(px, py, x, y) for (x, y), _ in items]
    longest = max(dists)
    return math.floor(java_double_sum(
        w * float(longest - d) / longest for (_, w), d in zip(items, dists)))


def _age_and_trim(activity: JavaCoordsMap, active: set, threshold: float) -> None:
    """``HeatMap.ageMaps`` on the activity map (HeatMap.java:516-535,
    :637-667, :834-861): an entry above 0 that is not a tracked unit's last
    known hex halves (floor), one that is loses 200 (activity decay -200,
    floor 0); if the share of entries at 0 reaches *threshold* they all go;
    at most 100 entries (the lowest weights go first)."""
    for k, w in activity.items():
        if w <= 0:
            continue
        if k not in active:
            w = max(w // 2, 0)
        else:
            w = max(w + _ACTIVITY_DECAY, 0)
        activity.put(k, w)
    n = len(activity)
    if n and sum(1 for _, w in activity.items() if w <= _REMOVAL_WEIGHT) / n >= threshold:
        activity.remove_if(lambda w: w <= _REMOVAL_WEIGHT)
    while len(activity) > _MAX_ENTRIES:
        low = min(w for _, w in activity.items())
        activity.remove_if(lambda w: w == low)  # noqa: B023 (called at once)


class FriendlyHeatMap:
    """Java ``HeatMap`` as ``Princess.initFriendlyHeatMap`` sets it up (the
    parts that decide ``getHotSpot``)."""

    __slots__ = ("activity", "last")

    def __init__(self) -> None:
        self.activity = JavaCoordsMap()
        # unit key -> last known hex (HeatMap.lastPositionCache)
        self.last: dict[object, tuple[int, int] | None] = {}

    def copy(self) -> "FriendlyHeatMap":
        c = FriendlyHeatMap()
        c.activity = self.activity.copy()
        c.last = dict(self.last)
        return c

    # --- updates ---------------------------------------------------------

    def record_move(self, key, empty: bool, last_hex: tuple[int, int], weight: int) -> None:
        """``updateTrackers(MovePath)``: her move ending on *last_hex*."""
        if empty:
            return
        self.activity.put(last_hex, self.activity.get(last_hex, 0) + weight)
        self.last[key] = last_hex

    def end_phase(self, positions: dict) -> None:
        """``updateFriendlyHeatMap`` after her team's moves: *positions* maps
        each of her units' keys to its hex, or None once it is out of the game
        (dropped from the last known positions)."""
        for k in list(self.last):
            if positions.get(k) is None:
                del self.last[k]
            else:
                self.last[k] = positions[k]
        _age_and_trim(self.activity, set(self.last.values()), _TRIM_THRESHOLD)

    # --- reads -----------------------------------------------------------

    def rating(self, pos: tuple[int, int]) -> int:
        """``getHotSpotRating``: the single entry's weight, else
        ``floor(sum w * (L - d) / L)`` over every entry in iteration order."""
        return _rating(self.activity, pos)

    def hot_spot(self, test: tuple[int, int]) -> tuple[int, int] | None:
        """``getHotSpot(test, true)`` (Princess.getFriendlyHotSpot;
        HeatMap.java:356-403): among the entries at the top rating, the
        first in iteration order nearest *test*."""
        items = self.activity.items()
        if not items or all(w == 0 for _, w in items):
            return None
        working = [k for k, w in items if w > 0]
        ratings = [self.rating(k) for k in working]
        top = max(ratings)
        ranked = [k for k, r in zip(working, ratings) if r == top]
        shortest = 2 ** 31 - 1
        best = None
        tx, ty = test
        for (x, y) in ranked:
            rng = _hex_distance(x, y, tx, ty)
            if rng < shortest:
                best = (x, y)
                shortest = rng
        return best


class EnemyHeatMap:
    """Java ``HeatMap`` as ``Princess.initEnemyHeatMaps`` sets it up for the
    enemy team (Princess.java:6102-6114: trim threshold 0.5, activity decay
    -200, not the friendly team), the parts that decide ``getHotSpots``: her
    long-range destinations under ``MoveToContact``
    (``PathEnumerator.updateLongRangePaths``, PathEnumerator.java:508-521;
    ``princess_longrange.contact_destinations``).

    It changes once a round, in the end phase (``Princess.updateEnemyHeatMaps``,
    Princess.java:6131-6145, from ``endOfTurnProcessing``):
    ``updateTrackers(entities)`` adds each tracked enemy's weight
    (``getTeamWeightAdjustment``) to the activity at its hex and makes the hex
    its last known one (``processEntity``, HeatMap.java:561-597), then
    ``ageMaps`` (``_age_and_trim``). The weight reads ``retrieveBV()``: the
    enemy's client object is new since the round's morale check computed it,
    so -1 and the initial BV (its base BV, ``move_weight(template BV, ...)``),
    less 100 x max(jump MP, walk MP) as they are in the end phase (heat
    included). Measured on the stored new-Java decisions
    (``tests/test_princess_rank_terms_terrain.py::test_long_range_destinations``).
    The movement maps do not feed ``getHotSpots`` and are not kept."""

    __slots__ = ("activity", "last")

    def __init__(self) -> None:
        self.activity = JavaCoordsMap()
        self.last: dict[object, tuple[int, int]] = {}

    def copy(self) -> "EnemyHeatMap":
        c = EnemyHeatMap()
        c.activity = self.activity.copy()
        c.last = dict(self.last)
        return c

    def end_phase(self, tracked: dict) -> None:
        """One end phase: *tracked* maps each enemy's key to ``(hex,
        weight)`` while it is tracked (on the board, not destroyed), or None
        once it is out of the game (dropped from the last known positions,
        ``trimLastKnownPositions``)."""
        for k, v in tracked.items():
            if v is None:
                self.last.pop(k, None)
                continue
            pos, w = v
            self.activity.put(pos, self.activity.get(pos, 0) + w)
            self.last[k] = pos
        _age_and_trim(self.activity, set(self.last.values()), _ENEMY_TRIM_THRESHOLD)

    def hot_spots(self) -> list[tuple[int, int]] | None:
        """``getHotSpots`` (HeatMap.java:310-330): None when every entry is 0,
        else the entries above 0 by rating, highest first, entries of the
        same rating in the map's order (a stable sort)."""
        items = self.activity.items()
        if all(w == 0 for _, w in items):
            return None
        pos = [k for k, w in items if w > 0]
        r = {k: _rating(self.activity, k) for k in pos}
        return sorted(pos, key=lambda k: -r[k])


def move_weight(bv: int, walk_mp: int, any_jump_mp: int) -> int:
    """``HeatMap.getTeamWeightAdjustment`` (weight scaling 1.0)."""
    return max(bv - 100 * max(any_jump_mp, walk_mp), 1)
