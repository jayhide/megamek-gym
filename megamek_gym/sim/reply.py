"""Princess-reply prediction for per-destination observation channels.

The sim's Princess is deterministic given the game (a full tie goes to the
first path of her list, as Java's ``RankedPath`` creation order), so her
movement reply to any destination the RL unit might pick is computable at
observation time.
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

* None left in her candidate paths: they are the live game's
  (``princess_paths.RoundPaths``: Java's own enumeration around the RL
  unit's current hex, found again around the destination when that is one
  of her potential end hexes, validated per destination: her range rule
  reads the RL unit's hex). One pathfinder run per destination inside her
  reach, none for the others.
* The RL unit's facing at the destination is taken to be the facing toward
  the enemy's current hex (Princess's damage estimate reads the enemy
  facing); the agent chooses its real facing afterwards.
* PSR falls during her reply are ignored (her move is applied as chosen).
* 1v1 only: the config validator rejects ``princess_reply_channels`` with
  more than one opponent.

``princess_reply_ghost`` (``predict_replies(..., ghost=True)``) is a
diagnostic variant: the enemy's *hex* is still Princess's reply, but its
facing and movement state there follow the predicted-reply block's guess
(``pred_reply.py``: facing toward the candidate, the cheapest legal move to
that hex) instead of her chosen path.  It isolates how much of the oracle's
value is the hex and how much the facing / movement input of the exchange
planes (``docs/experiments/2026-11-20-oracle-ghost-facing.md``).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

from megamek_gym.reward import hit_probability
from megamek_gym.sim.firing import (compute_to_hit, select_weapons_under_heat, unit_los,
                                    weapon_damage_at_range)
from megamek_gym.sim.movement import enumerate_moves, stacking_occupant
from megamek_gym.sim.obs_los import move_ends_prone
from megamek_gym.sim.princess import (
    _hex_direction, _order_keys, _sum_weapon_damage, select_move,
)
from megamek_gym.sim.princess_hold import expected_cluster_hits
from megamek_gym.sim.princess_longrange import ranked_list
from megamek_gym.sim.princess_paths import RoundPaths, max_weapon_range
from megamek_gym.sim.princess_physical import obs_with_elevation
from megamek_gym.sim.elevation import move_end_elevation
from megamek_gym.sim.game_movement import _stand_movement_type, move_stays_down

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


def damage_on_hit(w, dist: int) -> float:
    """Expected damage of weapon ``w`` when it hits at ``dist``: a cluster rack's
    expected missiles on an unmodified 2d6 cluster roll (``unit.CLUSTER_HITS``, as
    ``princess_hold.expected_cluster_hits``) x its damage per missile; any other
    weapon its damage at range (``weapon_damage_at_range``: the variable-damage
    Snub-Nose PPC by bracket).  The target's anti-missile system (-4 to the
    cluster roll of one attack a phase, ``firing.assign_ams``) is left out: which
    attack it meets depends on which hit, and the sim has no rule for that
    expectation (T-780)."""
    if w.is_cluster:
        return expected_cluster_hits(w.cluster_size) * weapon_damage_at_range(w, dist)
    return weapon_damage_at_range(w, dist)


def expected_damage(attacker, target, board, los_table) -> float:
    """Expected damage from ``attacker`` to ``target`` this firing phase:
    the heat-constrained weapon set × P(hit) × expected damage on a hit
    (``damage_on_hit``)."""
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
        total += hit_probability(tn) * damage_on_hit(w, dist)
    return total


def _ghost(unit, x: int, y: int, facing: int, move: dict | None):
    """A shallow copy of ``unit`` standing at (x, y, facing) with the movement
    state ``move`` would leave (for TMM / attacker movement modifiers, and the
    movement heat its fire plan is held to), as the game plays the move when
    every roll passes: a prone unit's move that spends MP and does not keep it
    down (``game_movement.move_stays_down``) stands up first, one attempt
    (+1 heat, ``Unit.standup_attempts``; MovePathHandler.java:3133), and a
    walk / run get-up takes the stand-up's type (``_stand_movement_type``: a
    mek with run MP 1 stands as a run, MoveStep.java:2717-2721) (T-781).
    Only scalar attributes are written, so the copy never mutates the live
    unit's lists."""
    g = copy.copy(unit)
    g.x, g.y, g.facing = x, y, facing
    if move is not None and move.get("end_elevation") is not None:
        # a move from inside a building: where its steps leave the unit
        g.elevation, g.elevation_at = move["end_elevation"], (x, y)
    elif (x, y) != (unit.x, unit.y):
        g.elevation_at = None   # elsewhere: where that hex implies (elevation.unit_elevation)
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
    if unit.prone and mp > 0 and not move_stays_down(unit, move):
        g.standup_attempts = unit.standup_attempts + 1
        if g.movement_type in ("walk", "run"):
            g.movement_type = _stand_movement_type(unit, mp)
    return g


def posed(g, unit, move: dict | None, rule_los: bool, game):
    """Under ``obs_los_rule``, ghost *g* of *unit* in the posture *move* leaves
    it in when *game* plays it (``obs_los.move_ends_prone``: a prone unit stays
    down on the stay, on a move the game keeps it down on -- Princess's prone
    turns, a destroyed gyro -- and on a get-up that cannot succeed); else *g* as
    it is (the unit's own prone state)."""
    if rule_los:
        g.prone = move_ends_prone(game, unit, move)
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


def cheapest_moves_by_hex(moves: list[dict]) -> dict[tuple[int, int], dict]:
    """One move per destination hex: ground over jump, then lowest MP."""
    best: dict[tuple[int, int], tuple[tuple, dict]] = {}
    for m in moves:
        key = (m["dest_x"], m["dest_y"])
        rank = (1 if (m.get("is_jump") or m.get("jumping")) else 0, m.get("mp_used", 0))
        cur = best.get(key)
        if cur is None or rank < cur[0]:
            best[key] = (rank, m)
    return {k: v[1] for k, v in best.items()}


def ghost_at(opp, ex: int, ey: int, hx: int, hy: int, by_hex: dict, board):
    """The enemy ghosted at (ex, ey) the way the predicted-reply block guesses
    it: facing toward the candidate (hx, hy), movement state of its cheapest
    legal move to that hex (``by_hex`` from ``cheapest_moves_by_hex``)."""
    facing = _hex_direction(ex, ey, hx, hy, board) if (ex, ey) != (hx, hy) else opp.facing
    return _ghost(opp, ex, ey, facing, by_hex.get((ex, ey)))


def predict_replies(game, legal_moves: list[dict], ghost: bool = False) -> dict[tuple[int, int], Reply]:
    """Reply features for every destination hex in ``legal_moves``.

    ``ghost=True`` (``princess_reply_ghost``): Princess's reply hex, but the
    predicted-reply block's facing / movement guess at it (module docstring).

    Reads the game only (no RNG, no unit mutation); safe to call between
    ``_build_observation`` and ``step`` on the live game or any clone.
    """
    rl, opp = game.rl_unit, game.opp_unit
    board, los = game.board, game.los_table
    rule = bool(getattr(game, "obs_los_rule", False))
    if not legal_moves or opp.destroyed or not opp.deployed:
        return {}
    reps = representative_moves(legal_moves, board, opp.x, opp.y)
    predict = bool(game.rl_moves_first) and not opp.immobile

    opp_moves: list[dict] = []
    opp_obs = rl_obs = None
    max_range = 0
    if predict:
        # (the RL unit inside a building: the level-aware stacking check)
        round_paths = RoundPaths(opp, board, (rl.x, rl.y),
                                 stacking_occupant(rl, board) if board.has_any_building else None,
                                 sprint=game.allow_sprint, share_searches=True)
        opp_moves = round_paths.base
        if not opp_moves:
            predict = False
        else:
            opp_obs = obs_with_elevation(opp, board)     # her own elevation (physical guess)
            rl_obs = obs_with_elevation(rl, board)       # as Game._opponent_moves reads it
            max_range = max_weapon_range(opp)
            damage_at_1 = _sum_weapon_damage(opp_obs, 1)
            crippled = rl.is_crippled()
            # her herding anchor (Game.princess_anchor; 1v1: no allies' centre)
            anchor = game.princess_anchor(opp) if hasattr(game, "princess_anchor") else None
            # her enemy heat map's hot spots (her MoveToContact destinations)
            hot_spots = game.princess_hot_spots() if hasattr(game, "princess_hot_spots") else None
    # the ghost variant guesses her movement state from her legal moves, as
    # the predicted-reply block does (pred_reply.enemy_legal_moves)
    by_hex = cheapest_moves_by_hex(
        enumerate_moves(opp, board, None, allow_sprint=game.allow_sprint,
                        step_search=False)     # T-760
    ) if (ghost and predict) else {}

    out: dict[tuple[int, int], Reply] = {}
    for (hx, hy), move in reps.items():
        facing = move["facing"]
        if predict:
            free = round_paths.after_enemy_move((hx, hy)) or opp_moves
            # the RL unit as Princess sees it after this move (her path score
            # reads its movement type and prone state: princess_physical)
            mg = _ghost(rl, hx, hy, facing, move)
            stays_prone = rl.prone and not (move.get("is_jump") or move.get("jumping")) and (
                move.get("mp_used", 0) == 0 or rl.gyro_hits >= 2)
            e_obs = dict(rl_obs, x=hx, y=hy, facing=facing, movement_type=mg.movement_type,
                         mp_used=mg.mp_used, prone=bool(stays_prone),
                         delta_distance=mg.moved_hexes,
                         elevation=move_end_elevation(rl, board, move))
            # her posture as her ranking after this move would resolve it
            # (Game.princess_defends with the RL unit at the hex; T-330)
            defend = (game.princess_defends_preview((hx, hy))
                      if hasattr(game, "princess_defends_preview") else False)
            # as Game._opponent_moves: the list she ranks last (her valid unit
            # paths, or her long-range list: princess_longrange.ranked_list)
            choice = ranked_list(
                opp, board, free, (hx, hy),
                # both called inside ranked_list, in this iteration
                lambda: round_paths.long_paths((hx, hy), damage_at_1, crippled),  # noqa: B023
                lambda ms: _order_keys(ms, opp_obs, e_obs, board, game.board_hexes, los,  # noqa: B023
                                       True, anchor, set(), None, defend),  # noqa: B023
                damage_at_1, max_range, calc_enemy_xy=round_paths.search_hex((hx, hy)),
                others={(hx, hy): rl.template.tonnage}, sprint=game.allow_sprint,
                contact_paths=lambda: round_paths.contact_paths((hx, hy), damage_at_1, hot_spots))  # noqa: B023
            cands = choice.paths
            om = cands[select_move(cands, opp_obs, e_obs, board, game.board_hexes, los,
                                   enemy_has_moved=True, friends_coords=anchor,
                                   enemy_reachable_hexes=set(),
                                   keys=choice.keys, defend=defend)]
            if ghost:
                opp_g = ghost_at(opp, om["dest_x"], om["dest_y"], hx, hy, by_hex, board)
                opp_g = posed(opp_g, opp, by_hex.get((opp_g.x, opp_g.y)), rule, game)
            else:
                opp_g = posed(_ghost(opp, om["dest_x"], om["dest_y"], om["facing"], om), opp, om, rule, game)
        else:
            opp_g = _ghost(opp, opp.x, opp.y, opp.facing, None) if game.rl_moves_first else opp
        rl_g = posed(_ghost(rl, hx, hy, facing, move), rl, move, rule, game)
        out[(hx, hy)] = reply_from_ghosts(board, game.obs_los_table, rl_g, opp_g, predict, rule)  # T-023
    return out


def reply_from_ghosts(board, los, rl_g, opp_g, predicted: bool, rule_los: bool = False) -> Reply:
    """The ``Reply`` record for the RL ghost standing at its hex and the enemy
    ghost at its own: distance, LOS and the expected exchange this firing
    phase (zero without LOS).  Shared by the oracle (``predict_replies``) and
    the learned predictor (``megamek_gym.sim.pred_reply``).

    ``rule_los`` (``obs_los_rule``): the line is ``firing.unit_los`` at the
    ghosts' heights (the callers pose them first, ``posed``), else the
    standing table."""
    dist = board.hex_distance(rl_g.x, rl_g.y, opp_g.x, opp_g.y)
    if rule_los:
        has_los = bool(unit_los(rl_g, opp_g, board, los)[0])
    else:
        has_los = los.has_los(rl_g.x, rl_g.y, opp_g.x, opp_g.y)
    if has_los:
        exp_to_rl = expected_damage(opp_g, rl_g, board, los)
        exp_to_opp = expected_damage(rl_g, opp_g, board, los)
    else:
        exp_to_rl = exp_to_opp = 0.0
    return Reply(opp_g.x, opp_g.y, opp_g.facing, dist, has_los,
                 exp_to_rl, exp_to_opp, predicted)
