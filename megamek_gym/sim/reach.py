"""Enemy reachable-set channels (``enemy_reach_channels``).

The generalizable core of the Princess-reply channels (``reply.py``): *where
the enemy can stand at the firing phase* is a rules fact — the destinations
of its legal moves — and holds against any opponent (another bot, a self-play
copy, a human), unlike the reply oracle, which encodes one opponent's
decision procedure.  ``compute_reach`` returns a ``(REACH_CHANNELS, H*W)``
block:

* channel 0, every hex: 1.0 where the enemy can end its move this round
  (its legal destinations when the RL unit moves first; its current hex when
  it has already moved or is shut down);
* channels 1–4, RL-reachable hexes only, over that enemy set: the closest the
  enemy could get (min range / 20), the farthest it could stay (max range /
  20), the fraction of enemy hexes with LOS to the candidate, and the closest
  the enemy could get *with* LOS (min range among LOS hexes / 20; 0 when no
  enemy hex has LOS — channel 3 is 0 there too, so the two are not confused).
  Under ``obs_los_rule`` the line is the firing rule's at the units' heights
  (``obs_los.los_block``: the RL unit in its representative move's state at
  each candidate, the enemy standing at each reachable hex, as it is at its
  own); else the standing table.

Approximations:

* the enemy's moves are enumerated once with no blocked hex (the RL unit
  will have left its current hex) rather than once per candidate with that
  candidate blocked — the same shortcut ``reply.py`` takes; an enemy hex
  equal to the candidate hex is excluded from that candidate's statistics
  (stacking forbids it);
* PSR falls on the enemy's path are ignored (a filtered legal move is a
  reachable destination).
* 1v1 only: the config validator rejects ``enemy_reach_channels`` with more
  than one opponent.

Cost: one ``enumerate_moves`` for the enemy per observation on moves-first
rounds (~1–2 ms) plus vectorised table lookups; the distance and LOS tables
are mirrored into numpy once per table object.
"""

from __future__ import annotations

import numpy as np

from megamek_gym.sim.movement import enumerate_moves

REACH_CHANNELS = 5
DIST_SCALE = 20.0

# numpy mirrors of the flat Python lookup tables, keyed by the list object's
# id; the list itself is kept in the value so the id cannot be recycled.
_NP_CACHE: dict[int, tuple[list, np.ndarray]] = {}


def _np_table(flat: list, n: int, dtype) -> np.ndarray:
    key = id(flat)
    hit = _NP_CACHE.get(key)
    if hit is not None and hit[0] is flat:
        return hit[1]
    arr = np.asarray(flat, dtype=dtype).reshape(n, n)
    _NP_CACHE[key] = (flat, arr)
    return arr


def enemy_reachable_hexes(game, enemy_moves: list[dict] | None = None) -> set[tuple[int, int]]:
    """Hexes the enemy can occupy at the firing phase this round.  ``enemy_moves``
    is the enemy's legal-move list when the caller already enumerated it
    (``pred_reply.enemy_legal_moves``: empty when the enemy cannot move this
    round); None enumerates here."""
    opp = game.opp_unit
    if opp.destroyed or not opp.deployed:
        return set()
    if enemy_moves is None:
        if not game.rl_moves_first or opp.immobile:
            return {(opp.x, opp.y)}
        # the enemy's RL list (on a board with buildings Java's step search,
        # as the RL unit's: tests/test_other_unit_lists_java.py)
        enemy_moves = enumerate_moves(opp, game.board, None, allow_sprint=game.allow_sprint)
    if not enemy_moves:
        return {(opp.x, opp.y)}
    return {(m["dest_x"], m["dest_y"]) for m in enemy_moves}


def compute_reach(game, legal_moves: list[dict],
                  enemy_moves: list[dict] | None = None) -> np.ndarray | None:
    """The reach block for the current observation, ``(REACH_CHANNELS, H*W)``
    float32, or None when there is no enemy to reason about.

    Reads the game only (no RNG, no unit mutation); safe between
    ``_build_observation`` and ``step`` on the live game or any clone.
    ``enemy_moves`` as in ``enemy_reachable_hexes``.
    """
    board = game.board
    W, H = board.width, board.height
    n = W * H
    enemy = enemy_reachable_hexes(game, enemy_moves)
    if not enemy or not legal_moves:
        return None
    out = np.zeros((REACH_CHANNELS, n), dtype=np.float32)
    e_idx = np.fromiter((y * W + x for x, y in enemy), dtype=np.int64, count=len(enemy))
    out[0, e_idx] = 1.0

    cands = list({(m["dest_x"], m["dest_y"]) for m in legal_moves})
    enemy = list(enemy)
    c_idx = np.fromiter((y * W + x for x, y in cands), dtype=np.int64, count=len(cands))

    dist = _np_table(board._dist_table, n, np.int16)
    D = dist[c_idx][:, e_idx]                      # (n_c, n_e)
    if getattr(game, "obs_los_rule", False):
        # the rule's line at the units' heights (obs_los; module docstring there)
        from megamek_gym.sim.obs_los import los_block
        L = los_block(game, cands, enemy, legal_moves)
    else:
        L = game.obs_los_table.los_block(c_idx, e_idx)     # T-023: Java's side under obs_divided_java
    valid = D != 0                                 # the enemy cannot share the candidate hex
    none_valid = ~valid.any(axis=1)
    valid[none_valid] = True                       # degenerate: fall back to the full set
    big = np.int16(999)
    d_min = np.where(valid, D, big).min(axis=1)
    d_max = np.where(valid, D, -1).max(axis=1)
    los_valid = L & valid
    n_los = los_valid.sum(axis=1)
    los_frac = n_los / valid.sum(axis=1)
    d_min_los = np.where(los_valid, D, big).min(axis=1)
    d_min_los = np.where(n_los > 0, d_min_los, 0)

    out[1, c_idx] = d_min / DIST_SCALE
    out[2, c_idx] = d_max / DIST_SCALE
    out[3, c_idx] = los_frac
    out[4, c_idx] = d_min_los / DIST_SCALE
    return out
