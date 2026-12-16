"""Princess's combat posture (upstream ``PostureResolver``, default ``AUTO``; T-330).

Java (megamek ``39282d3e55``, ``megamek/src/megamek/client/bot/princess/``):

- ``BasicPathRanker.resolvePosture`` (BasicPathRanker.java:470-497) resolves
  the posture once per round (per board) on the first call of the round, i.e.
  at her first ``rankPath`` of the round (``calculateAggressionMod``,
  :1096, called for every ranked path, the first operand of its test). A
  round in which she ranks no path (her unit shut down, its pilot unconscious,
  no valid path) resolves nothing: the history gets no entry and the posture
  stands. Every unit of hers moves under the round's answer. The resolver is
  per game (a round going backwards clears it, :473-479).
- ``PostureResolver.resolve`` / ``resolveAuto`` (PostureResolver.java:130-205):
  the mean distance from the centroid of her deployed units to the enemy's
  deployed units (``meanEnemyDistance``, :218-228: ``total`` summed in list
  order, divided by the count) is recorded for the round; entries older than
  ``round - 3`` are dropped; the baseline is the earliest recorded of
  ``round - 3 .. round - 1``; none: ATTACK ("first reading"). The closing
  rate is ``(baseline - mean) / (round - baseline round)``. Hysteresis on the
  previous answer: from DEFEND, DEFEND while the rate is > 0.1, else ATTACK;
  otherwise DEFEND at a rate >= 0.5, else ATTACK. No enemy (or none of hers)
  on the board: ATTACK, the round resolved, the history untouched. The flee
  order ("the mission requires movement") is not the sim's (no flee edge).
- ``FormationGeometry.centroid`` (FormationGeometry.java:164-176):
  ``Math.round((float) total / n)`` per axis (float division, half up).
- The score reads it in ``calculateAggressionMod`` (:1096-1100): under DEFEND,
  with her current distance to the closest enemy at most
  ``THREAT_CONTACT_RANGE`` (15), aggression is 0 (``princess.score_move_parts``,
  ``defend``). The hold credit's cap (:2424, T-331) reads it too.

State, carried per game by ``Game`` (``princess_posture``): reset with the
game, copied by ``Game.clone``. ``preview`` gives the answer a ranking would
get now without committing it (the reply oracle's hypothetical enemy hexes).
"""
from __future__ import annotations

import math

import numpy as np

ATTACK = "ATTACK"
DEFEND = "DEFEND"
# PostureResolver.java:67, 76, 82
CLOSING_THRESHOLD_HEXES_PER_ROUND = 0.5
DEFEND_EXIT_THRESHOLD_HEXES_PER_ROUND = 0.1
CLOSING_WINDOW_ROUNDS = 3
# BasicPathRanker.THREAT_CONTACT_RANGE (:152): the DEFEND gate of the aggression term
THREAT_CONTACT_RANGE = 15


def centroid(positions) -> tuple[int, int] | None:
    """``FormationGeometry.centroid``: per axis ``Math.round((float) total / n)``
    (a float32 quotient, rounded half up); None for no position."""
    n = len(positions)
    if n == 0:
        return None
    tx = sum(x for x, _ in positions)
    ty = sum(y for _, y in positions)
    fx = np.float32(tx) / np.float32(n)
    fy = np.float32(ty) / np.float32(n)
    return math.floor(float(fx) + 0.5), math.floor(float(fy) + 0.5)


def mean_enemy_distance(own, enemies, board) -> float | None:
    """``PostureResolver.meanEnemyDistance``: the enemies' mean distance to
    the centre of her force (summed in list order), None when either side
    has no position."""
    centre = centroid(own)
    if centre is None or not enemies:
        return None
    cx, cy = centre
    total = 0.0
    for x, y in enemies:
        total += board.hex_distance(cx, cy, x, y)
    return total / len(enemies)


class PostureResolver:
    """``PostureResolver`` under ``AUTO`` with the per-round cache of
    ``BasicPathRanker.resolvePosture``: ``history`` = mean enemy distance by
    round (the closing window), ``resolved_round`` / ``posture`` = the last
    answer (ATTACK before any)."""

    __slots__ = ("history", "resolved_round", "posture")

    def __init__(self) -> None:
        self.history: dict[int, float] = {}
        self.resolved_round = -1
        self.posture = ATTACK

    def copy(self) -> "PostureResolver":
        c = PostureResolver()
        c.history = dict(self.history)
        c.resolved_round = self.resolved_round
        c.posture = self.posture
        return c

    def __eq__(self, other) -> bool:
        return (isinstance(other, PostureResolver) and self.history == other.history
                and self.resolved_round == other.resolved_round and self.posture == other.posture)

    def __repr__(self) -> str:
        return f"PostureResolver(round={self.resolved_round}, {self.posture}, {sorted(self.history.items())})"

    def resolve(self, round_: int, own, enemies, board) -> str:
        """The posture of round *round_* (``resolvePosture``): the cached
        answer when the round is resolved already, else resolved from the
        positions now (her units' hexes *own*, the enemies' *enemies*)."""
        if round_ == self.resolved_round:
            return self.posture
        if round_ < self.resolved_round:
            # a new game on a reused client (BasicPathRanker.java:473-479)
            self.history.clear()
            self.posture = ATTACK
        self.resolved_round = round_
        self.posture = self._resolve_auto(round_, mean_enemy_distance(own, enemies, board))
        return self.posture

    def preview(self, round_: int, own, enemies, board) -> str:
        """What ``resolve`` would answer, without changing this resolver."""
        if round_ == self.resolved_round:
            return self.posture
        return self.copy().resolve(round_, own, enemies, board)

    def _resolve_auto(self, round_: int, mean: float | None) -> str:
        if mean is None:
            return ATTACK                                  # no enemy in sight
        hist = self.history
        hist[round_] = mean
        for r in [r for r in hist if r < round_ - CLOSING_WINDOW_ROUNDS]:
            del hist[r]
        baseline_round = round_
        for past in range(round_ - CLOSING_WINDOW_ROUNDS, round_):
            if past in hist:
                baseline_round = past
                break
        if baseline_round == round_:
            return ATTACK                                  # first reading
        # (Java then divides by hexesPerEngagementHex, 1 for ground units: no change)
        closing = (hist[baseline_round] - mean) / float(round_ - baseline_round)
        if self.posture == DEFEND:
            return DEFEND if closing > DEFEND_EXIT_THRESHOLD_HEXES_PER_ROUND else ATTACK
        return DEFEND if closing >= CLOSING_THRESHOLD_HEXES_PER_ROUND else ATTACK
