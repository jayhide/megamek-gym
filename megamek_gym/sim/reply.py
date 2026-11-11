"""Princess-reply prediction for per-destination observation channels.

The sim's Princess is deterministic, so her movement reply to any
destination the RL unit might pick is computable at observation time.
``predict_replies`` returns, for every reachable RL destination hex, the
enemy's predicted position at the firing phase and the exchange that
follows from it:

* when the RL unit **moves first** this round, Princess's reply to the RL
  unit standing at that hex (her ``select_move`` over her legal moves, the
  same call ``Game._move_all_opponents`` makes after the RL move);
* when the RL unit **moves second**, the enemy has already moved, so the
  "reply" is her current hex for every destination.

Either way the channels mean "the enemy at firing time, given I end here",
which is what the current per-destination channels (distance / LOS to the
enemy's *current* hex) only approximate on RL-moves-first rounds.

Approximations (documented, measured in ``tests/test_reply.py``):

* Princess's legal moves are enumerated once with no blocked hex and then
  filtered per destination (moves ending on, or passing through, the RL
  destination are dropped) instead of re-running the pathfinder with that
  hex blocked.  Enumeration is ~1 ms and dominates otherwise.
* The RL unit's facing at the destination is taken to be the facing toward
  the enemy's current hex (Princess's damage estimate reads the enemy
  facing); the agent chooses its real facing afterwards.
* PSR falls during her reply are ignored (her move is applied as chosen).
* 1v1 only: the config validator rejects ``princess_reply_channels`` with
  more than one opponent.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

from megamek_gym.reward import hit_probability
from megamek_gym.sim.firing import (compute_to_hit, select_weapons_under_heat,
                                    weapon_damage_at_range)
from megamek_gym.sim.movement import enumerate_moves
from megamek_gym.sim.princess import _hex_direction, select_move

REPLY_CHANNELS = 4  # dist / LOS / expected damage to RL / expected damage to enemy
DAMAGE_SCALE = 20.0


@dataclass(frozen=True)
class Reply:
    x: int                 # enemy hex at firing time
    y: int
    facing: int
    dist: int              # RL destination ↔ enemy hex
    los: bool
    exp_to_rl: float       # expected damage enemy → RL this firing phase
    exp_to_opp: float      # expected damage RL → enemy (RL facing toward enemy)
    predicted: bool        # True = Princess's reply was computed (RL moves first)

    def channels(self) -> tuple[float, float, float, float]:
        return (self.dist / 20.0, 1.0 if self.los else 0.0,
                self.exp_to_rl / DAMAGE_SCALE, self.exp_to_opp / DAMAGE_SCALE)


def expected_damage(attacker, target, board, los_table) -> float:
    """Expected damage from ``attacker`` to ``target`` this firing phase:
    the heat-constrained weapon set × P(hit) × damage at range."""
    idxs = select_weapons_under_heat(attacker, target, board, los_table)
    if not idxs:
        return 0.0
    dist = board.hex_distance(attacker.x, attacker.y, target.x, target.y)
    total = 0.0
    for wi in idxs:
        w = attacker.template.weapons[wi]
        tn = compute_to_hit(attacker, target, w, board, los_table)
        if tn is None:
            continue
        total += hit_probability(tn) * weapon_damage_at_range(w, dist)
    return total


def _ghost(unit, x: int, y: int, facing: int, move: dict | None):
    """A shallow copy of ``unit`` standing at (x, y, facing) with the movement
    state ``move`` would leave (for TMM / attacker movement modifiers).
    Only scalar attributes are written, so the copy never mutates the live
    unit's lists."""
    g = copy.copy(unit)
    g.x, g.y, g.facing = x, y, facing
    if move is None:
        g.mp_used, g.moved_hexes, g.movement_type = 0, 0, "none"
        return g
    mp = move.get("mp_used", 0)
    g.mp_used = mp
    g.moved_hexes = move.get("hexes_moved", 0)
    if move.get("is_jump") or move.get("jumping"):
        g.movement_type = "jump"
    elif mp == 0:
        g.movement_type = "none"
    elif move.get("is_sprint"):
        g.movement_type = "sprint"
    elif mp <= unit.walk_mp:
        g.movement_type = "walk"
    else:
        g.movement_type = "run"
    return g


def representative_moves(legal_moves: list[dict], board, ex: int, ey: int) -> dict[tuple[int, int], dict]:
    """One move per destination hex: facing toward the enemy when available
    (else the first facing), ground over jump, lowest MP."""
    best: dict[tuple[int, int], tuple[tuple, dict]] = {}
    for m in legal_moves:
        key = (m["dest_x"], m["dest_y"])
        toward = _hex_direction(m["dest_x"], m["dest_y"], ex, ey, board) if key != (ex, ey) else m["facing"]
        rank = (0 if m["facing"] == toward else 1,
                1 if (m.get("is_jump") or m.get("jumping")) else 0,
                m.get("mp_used", 0))
        cur = best.get(key)
        if cur is None or rank < cur[0]:
            best[key] = (rank, m)
    return {k: v[1] for k, v in best.items()}


def predict_replies(game, legal_moves: list[dict]) -> dict[tuple[int, int], Reply]:
    """Reply features for every destination hex in ``legal_moves``.

    Reads the game only (no RNG, no unit mutation); safe to call between
    ``_build_observation`` and ``step`` on the live game or any clone.
    """
    rl, opp = game.rl_unit, game.opp_unit
    board, los = game.board, game.los_table
    if not legal_moves or opp.destroyed or not opp.deployed:
        return {}
    reps = representative_moves(legal_moves, board, opp.x, opp.y)
    predict = bool(game.rl_moves_first) and not opp.shutdown

    opp_moves: list[dict] = []
    opp_obs = rl_obs = None
    if predict:
        opp_moves = enumerate_moves(opp, board, None, allow_sprint=game.allow_sprint)
        if not opp_moves:
            predict = False
        else:
            opp_obs = opp.to_obs_dict()
            rl_obs = rl.to_obs_dict()

    out: dict[tuple[int, int], Reply] = {}
    for (hx, hy), move in reps.items():
        facing = move["facing"]
        if predict:
            cands = [m for m in opp_moves
                     if (m["dest_x"], m["dest_y"]) != (hx, hy) and (hx, hy) not in m.get("path", ())]
            if not cands:
                cands = opp_moves
            e_obs = dict(rl_obs, x=hx, y=hy, facing=facing)
            om = cands[select_move(cands, opp_obs, e_obs, board, game.board_hexes, los,
                                   enemy_has_moved=True, friends_coords=None,
                                   enemy_reachable_hexes=set())]
            opp_g = _ghost(opp, om["dest_x"], om["dest_y"], om["facing"], om)
        else:
            opp_g = _ghost(opp, opp.x, opp.y, opp.facing, None) if game.rl_moves_first else opp
        rl_g = _ghost(rl, hx, hy, facing, move)
        out[(hx, hy)] = reply_from_ghosts(board, los, rl_g, opp_g, predict)
    return out


def reply_from_ghosts(board, los, rl_g, opp_g, predicted: bool) -> Reply:
    """The ``Reply`` record for the RL ghost standing at its hex and the enemy
    ghost at its own: distance, LOS and the expected exchange this firing
    phase (zero without LOS).  Shared by the oracle (``predict_replies``) and
    the learned predictor (``megamek_gym.sim.pred_reply``)."""
    dist = board.hex_distance(rl_g.x, rl_g.y, opp_g.x, opp_g.y)
    has_los = los.has_los(rl_g.x, rl_g.y, opp_g.x, opp_g.y)
    if has_los:
        exp_to_rl = expected_damage(opp_g, rl_g, board, los)
        exp_to_opp = expected_damage(rl_g, opp_g, board, los)
    else:
        exp_to_rl = exp_to_opp = 0.0
    return Reply(opp_g.x, opp_g.y, opp_g.facing, dist, has_los,
                 exp_to_rl, exp_to_opp, predicted)
