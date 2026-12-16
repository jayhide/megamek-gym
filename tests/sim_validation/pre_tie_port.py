"""Princess's tie rule before the T-335 port, for stored sim measurements made
with it (docs/experiments/2026-12-16-port-tie-break.md).

Until 2026-12-16 the sim broke a full tie in Princess's path order (equal rank,
hexes moved and expected damage) with a stand-in for the old Java's identity
hash: a uniform pick among the tied paths, the largest of 64-bit hashes of the
path keyed by a per-game seed (read off the dice stream's state at reset, no
draw), the round and the unit's index; her long-range list numbered its
repeated end states so each entry hashed apart; her jump paths came in the
pathfinder's own order. The port replaced it with upstream Java's rule (the
first path of her list, the list in Java's order).

``old_tie_rule(monkeypatch)`` puts the stand-in back for one test, so a stored
measurement made with it (``megamek_gym/sim/passive_opponent_starts.json``:
``tests/test_passive_starts.py``) still checks the tool exactly. Remove it
with the re-measurement (``docs/TODO.md`` T-385).
"""
from __future__ import annotations

import hashlib
import random
from typing import NamedTuple

from megamek_gym.sim import game_movement, princess_paths
from megamek_gym.sim.game import Game
from megamek_gym.sim.princess import _order_keys


class TieBreak(NamedTuple):
    seed: int
    round: int
    unit: int


def tie_seed(rng) -> int:
    """The per-game seed, read off *rng*'s state without a draw."""
    getstate = getattr(rng, "getstate", None)
    if getstate is None:
        return 0
    try:
        state = getstate()
    except Exception:
        return 0
    return int.from_bytes(hashlib.blake2b(repr(state).encode(), digest_size=8).digest(), "big")


def tie_break_key(move: dict, ctx: TieBreak | None) -> int:
    if ctx is None:
        return 0
    ident = (ctx.seed, ctx.round, ctx.unit, move["dest_x"], move["dest_y"], move["facing"],
             move["mp_used"], move.get("hexes_moved", 0), bool(move.get("is_jump")),
             bool(move.get("is_sprint")), move.get("bfs_pass"))
    if move.get("copy"):
        ident += (move["copy"],)
    return int.from_bytes(hashlib.blake2b(repr(ident).encode(), digest_size=8).digest(), "big")


def number_copies(paths: list[dict]) -> list[dict]:
    seen: dict = {}
    out = []
    for m in paths:
        ident = (m["dest_x"], m["dest_y"], m["facing"], m["mp_used"], m.get("hexes_moved", 0),
                 bool(m.get("is_jump")), bool(m.get("prone")), m.get("bfs_pass"))
        k = seen.get(ident, 0)
        seen[ident] = k + 1
        out.append(dict(m, copy=k) if k else m)
    return out


def _keys(moves, unit_obs, enemy_obs, board, board_hexes, los_table, enemy_has_moved=True,
          friends_coords=..., enemy_reachable_hexes=None, enemy_reachable_ends=None, keys=None,
          defend=False):
    if keys is not None:
        return keys
    return _order_keys(moves, unit_obs, enemy_obs, board, board_hexes, los_table,
                       enemy_has_moved, friends_coords, enemy_reachable_hexes,
                       enemy_reachable_ends, defend)


def select_move(moves, *args, tie_break=None, **kw):
    if not moves:
        return 0
    keys = _keys(moves, *args, **kw)
    best = max(keys)
    tied = [i for i, k in enumerate(keys) if k == best]
    if len(tied) == 1 or tie_break is None:
        return tied[0]
    return max(tied, key=lambda i: tie_break_key(moves[i], tie_break))


def rank_moves(moves, *args, tie_break=None, **kw):
    keys = _keys(moves, *args, **kw)
    full = [(-r, -h, -d, -tie_break_key(m, tie_break)) for (r, h, d), m in zip(keys, moves)]
    return sorted(range(len(moves)), key=lambda i: full[i])


def old_tie_rule(monkeypatch) -> None:
    """The stand-in tie rule in every game the test plays (``Game`` and its
    movement phase only: the reply oracle keeps the ported rule)."""
    orig_reset = Game.reset
    orig_context = game_movement.MovementPhaseMixin._princess_context
    orig_ranked_list = game_movement.ranked_list

    def reset(self, seed=None, *a, **k):
        self.princess_tie_seed = tie_seed(random.Random(seed) if seed is not None else self.rng)
        return orig_reset(self, seed, *a, **k)

    def context(self, opp, rl_has_moved, *a, **k):
        ctx = orig_context(self, opp, rl_has_moved, *a, **k)
        ctx["tie_break"] = TieBreak(getattr(self, "princess_tie_seed", 0), self.round,
                                    self.opp_units.index(opp))
        return ctx

    def ranked_list(*a, **k):
        choice = orig_ranked_list(*a, **k)
        if choice.long_range is not None and choice.long_range.result == "long":
            choice = choice._replace(paths=number_copies(choice.paths))
        return choice

    monkeypatch.setattr(Game, "reset", reset)
    monkeypatch.setattr(game_movement.MovementPhaseMixin, "_princess_context", context)
    monkeypatch.setattr(game_movement, "ranked_list", ranked_list)
    monkeypatch.setattr(game_movement, "select_move", select_move)
    monkeypatch.setattr(game_movement, "rank_moves", rank_moves)
    monkeypatch.setattr(princess_paths, "java_jump_order", lambda moves, unit, board: moves)
