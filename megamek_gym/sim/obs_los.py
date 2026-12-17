"""The observation's line of sight and cover at the firing rule's heights
(``MegaMekConfig.obs_los_rule``, off by default).

Without the switch every line-of-sight / cover value of the observation reads
``LosTable`` -- the table of standing meks on the hex *surface*: the per-move
``has_los`` / ``has_los_per_enemy`` and the two partial-cover fields (the CNN's
per-destination LOS and cover channels), ``has_los_current`` (a base feature,
and the gate of ``CoverReward`` under ``cover_requires_los``), the reach
block's LOS planes (``reach.compute_reach``), the reply / predicted-reply
blocks' LOS plane (``reply.reply_from_ghosts``) and the agent-target fire mask
(``env.spatial_target_mask``).  The firing phase draws the line at the units
as they stand (``firing.unit_los``: prone one level lower, in water at the
bottom, on a bridge deck), so the two differ when a unit lies prone or stands
in water (``docs/experiments/2026-12-06-obs-los-gap-and-cap80-column.md``).

Under the switch each of those values is the rule's for the units in the state
the candidate leaves them in:

* **the RL unit at a destination** (``move_ends_prone`` / ``rl_ghost``): prone
  on a move that leaves it lying where it lies, read from the game's own rules
  for playing the move -- it starts prone and the move is the stay (no MP
  spent), the game keeps it down without a roll (``game_movement.move_stays_down``:
  a destroyed gyro; for Princess's units also her prone turns), or the get-up
  cannot succeed (``Game.stand_up_target``, the target ``_stand_up`` rolls
  against, above 12: e.g. a destroyed leg + a gyro hit, or terrain at the
  hex).  Every other move of a prone unit begins with GET_UP
  (``movement._apply_move_legality_filter``; a jump too) and is shown
  standing: the observation shows the move as planned -- every roll that can
  pass passes -- not a failed roll (as it shows no
  fall or skid).  Elevation: ``elevation.move_end_elevation`` -- a move from
  inside a building ends at its steps' elevation (``end_elevation``), a stay /
  turn / get-up keeps the unit's own, else where a move puts a mek in that hex
  (``hex_elevation``: the bottom of the water, a bridge deck, a roof);
* **the enemy** as it stands now (its hex, prone state, elevation) for the
  per-move fields and ``has_los_current`` -- the line the firing phase would
  draw if it did not move; in the reach block at each reachable hex standing
  where a move puts it (``hex_elevation``), at its own hex as it is (the
  no-move option; the reach block's single-hex set when it has moved or cannot
  move is exact);
* **one value per hex** (the per-destination CNN channels read one move per
  hex, ``observation._group_moves_by_destination``; the reach block is per
  hex): the hex's representative move, the one the channels read
  (``hex_representatives``).  The posture differs between moves of one hex
  only in a prone unit's own hex (the stay vs a get-up in place).

Cover: the existing fields keep their meaning, "+1 to hit" -- Java's one
+1 for partial cover (``firing.partial_cover_plus``): the line's
(``firing.unit_los(...)[2]``; none for a prone target), the short building a
standing mek stands in with its top at roof level, or the depth-1 water a
standing mek stands in (upstream's "+1 (water)", T-210; Java covers its legs
too).

On a divided line (the line runs between two hexes) the observation takes
the side Java takes under ``obs_divided_java`` (the default since T-023;
``Game.obs_los_table`` is then ``los.JavaSideLos`` and ``firing.unit_los``
draws ``unit_fire_los``' line), else either side's cover (legacy).

Heights are ``firing.unit_top`` (a mek on a roof, inside a building, in a
basement at its own elevation, since buildings step B4), and where both units'
tops are inside a building on the line's terms the line is Java's through it
(``LosTable.effects_inside``), as ``firing.unit_los_full`` draws it.

Off: nothing here runs and the observation is bit-identical to before.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from megamek_gym.sim import firing
from megamek_gym.sim.elevation import hex_elevation, move_end_elevation
from megamek_gym.sim.firing import unit_top
from megamek_gym.sim.los import los_in_building


def move_ends_prone(game, unit, move: dict | None) -> bool:
    """Whether *unit* lies prone after *move* as planned (module docstring),
    by the game's own rules for playing it: down on a move that keeps it down
    without a roll (``game_movement.move_stays_down``: Princess's prone turns, a
    destroyed gyro) or that spends no MP (the stay), and on a get-up that cannot
    succeed (``Game.stand_up_target`` above 12: no roll of 2d6 makes it) --
    read as the game rolls it: a sprint's get-up with the unit's movement type
    set to sprint first (+2 on every roll of a sprint,
    ``Unit.base_piloting_target``; ``_execute_move_steps``), any other move's
    with the type the unit has. ``move`` None: the unit does not move (as it is)."""
    from megamek_gym.sim.game_movement import move_stays_down
    from megamek_gym.sim.movement import _psr_success_prob
    if not unit.prone:
        return False
    if move is None:
        return True
    if move_stays_down(unit, move) or move.get("mp_used", 0) == 0:
        return True
    if not move.get("is_sprint"):
        return _psr_success_prob(game.stand_up_target(unit)) == 0.0
    kept = unit.movement_type
    unit.movement_type = "sprint"
    try:
        return _psr_success_prob(game.stand_up_target(unit)) == 0.0
    finally:
        unit.movement_type = kept


def ghost(x: int, y: int, prone: bool, elevation: int) -> SimpleNamespace:
    """A unit as ``firing.unit_los`` reads it (hex, prone state, elevation)."""
    return SimpleNamespace(x=x, y=y, prone=prone, elevation=elevation, elevation_at=(x, y))


def rl_ghost(game, unit, move: dict) -> SimpleNamespace:
    """The RL unit at *move*'s destination in the state the move leaves it in
    (elevation: ``move_end_elevation`` -- a move from inside a building ends at
    its steps' elevation, a stay / turn / get-up keeps the unit's own, else
    where a move puts a mek in that hex)."""
    x, y = move["dest_x"], move["dest_y"]
    return ghost(x, y, move_ends_prone(game, unit, move), move_end_elevation(unit, game.board, move))


def annotate_moves(game, moves: list[dict]) -> None:
    """Write ``has_los`` / ``has_los_per_enemy`` and the two partial-cover
    fields per move at the rule's heights (``Game._build_observation`` under
    ``obs_los_rule``): ``has_los`` = ``unit_los(self@dest, enemy)[0]``,
    offensive cover = ``partial_cover_plus(self@dest, enemy)`` (the enemy as
    target), defensive cover = ``partial_cover_plus(enemy, self@dest)``."""
    board, table = game.board, game.obs_los_table
    rl = game.rl_unit
    live = [(not o.destroyed and o.deployed) for o in game.opp_units]
    cache: dict[tuple, tuple[list, list, list]] = {}
    for m in moves:
        s = rl_ghost(game, rl, m)
        key = (s.x, s.y, s.prone, s.elevation)
        hit = cache.get(key)
        if hit is None:
            los, dfn, off = [], [], []
            for o, ok in zip(game.opp_units, live):
                if not ok:
                    los.append(False)
                    dfn.append(False)
                    off.append(False)
                    continue
                line = firing.unit_los(s, o, board, table)[0]
                los.append(bool(line))
                off.append(bool(firing.partial_cover_plus(s, o, board, table)))
                dfn.append(bool(firing.partial_cover_plus(o, s, board, table)))
            hit = cache[key] = (los, dfn, off)
        los, dfn, off = hit
        m["has_los"] = any(los)
        m["has_los_per_enemy"] = list(los)
        m["defensive_partial_cover_per_enemy"] = list(dfn)
        m["offensive_partial_cover_per_enemy"] = list(off)


def los_current(game) -> tuple[bool, list[bool]]:
    """(any, per enemy) ``unit_los(rl, enemy)[0]`` on the units as they stand."""
    rl = game.rl_unit
    per_enemy = [False] * len(game.opp_units)
    if rl.x >= 0 and rl.y >= 0:
        for i, o in enumerate(game.opp_units):
            if not o.destroyed and o.deployed:
                per_enemy[i] = bool(firing.unit_los(rl, o, game.board, game.obs_los_table)[0])
    return any(per_enemy), per_enemy


def hex_representatives(legal_moves: list[dict], walk_mp: int) -> dict[tuple[int, int], dict]:
    """Per destination hex the move the per-destination CNN channels read
    (``observation._encode_board_channels``: of the hex's lowest-MP move
    group, the move of its first facing option)."""
    from megamek_gym.observation import _group_moves_by_destination
    by_index = {m["index"]: m for m in legal_moves}
    groups, _ = _group_moves_by_destination(legal_moves, walk_mp)
    best: dict[tuple[int, int], dict] = {}
    for g in groups:
        key = (g["dest_x"], g["dest_y"])
        if key not in best or g["mp_used"] < best[key]["mp_used"]:
            best[key] = g
    return {k: by_index[next(iter(g["facing_options"].values()))] for k, g in best.items()}


def los_block(game, cands: list[tuple[int, int]], enemy: list[tuple[int, int]],
              legal_moves: list[dict]) -> np.ndarray:
    """``(len(cands), len(enemy))`` bool: the rule's line from the RL unit at
    each candidate hex (its representative move's state) to the enemy at each
    reachable hex (standing at ``hex_elevation``; at its own hex as it is).
    The table block where both stand on the hex surface (``LosTable.effects``
    reads the table there) and not both inside a building, Java's line through
    the building (``LosTable.effects_inside``, as ``firing.unit_los_full``)
    where both tops are inside one on the line's terms
    (``los.los_in_building``), ``LosTable.los_at`` for the other pairs
    (under ``obs_divided_java``: ``LosTable.fire_effects``, Java's side)."""
    board, table = game.board, game.obs_los_table
    java = getattr(table, "java_side", False)
    W = board.width
    rl, opp = game.rl_unit, game.opp_unit
    c_idx = np.fromiter((y * W + x for x, y in cands), dtype=np.int64, count=len(cands))
    e_idx = np.fromiter((y * W + x for x, y in enemy), dtype=np.int64, count=len(enemy))
    L = table.los_block(c_idx, e_idx).copy()
    reps = hex_representatives(legal_moves, rl.walk_mp)
    c_t = [unit_top(rl_ghost(game, rl, reps[c]), board) for c in cands]
    e_t = [unit_top(opp if (x, y) == (opp.x, opp.y)
                    else ghost(x, y, False, hex_elevation(board, x, y)), board)
           for x, y in enemy]
    elev = board._elev
    c_off = [t[0] != elev[x][y] + 1 for (x, y), t in zip(cands, c_t)]
    e_off = [t[0] != elev[x][y] + 1 for (x, y), t in zip(enemy, e_t)]
    if board.has_any_building:
        c_in = [los_in_building(board, x, y, t[0] - elev[x][y]) for (x, y), t in zip(cands, c_t)]
        e_in = [los_in_building(board, x, y, t[0] - elev[x][y]) for (x, y), t in zip(enemy, e_t)]
    else:
        c_in = [False] * len(cands)
        e_in = [False] * len(enemy)
    if not (any(c_off) or any(e_off) or (any(c_in) and any(e_in))):
        return L
    los_at, inside = table.los_at, table.effects_inside
    e_off_j = [j for j, off in enumerate(e_off) if off]
    e_in_j = [j for j, i_ in enumerate(e_in) if i_]
    for i, ((cx, cy), (ch, chh)) in enumerate(zip(cands, c_t)):
        if c_off[i]:
            cols = range(len(enemy))
        else:
            cols = sorted(set(e_off_j) | set(e_in_j)) if c_in[i] else e_off_j
        row = L[i]
        for j in cols:
            ex, ey = enemy[j]
            eh, ehh = e_t[j]
            if c_in[i] and e_in[j]:
                row[j] = inside(cx, cy, ch, chh, ex, ey, eh, ehh)[0]
            elif java:      # Java's side on a divided line (T-023)
                row[j] = table.fire_effects(cx, cy, ch, chh, ex, ey, eh, ehh)[0]
            else:
                row[j] = los_at(cx, cy, ch, ex, ey, eh)
    return L


def water_cover_hexes(game, legal_moves: list[dict], lookup: dict) -> set[tuple[int, int]]:
    """The destination hexes of the water leg-cover plane
    (``water_cover_channel``, T-683): a hex where a move the env's (hex,
    facing) lookup executes (``sim.env.build_hex_move_lookup``; any mode)
    leaves the RL unit with its legs covered by the water it stands in --
    ``firing.water_partial_cover`` (Java ``PartialCover.isInPartialWater``,
    PartialCover.java:83-93: a mek, standing, in water exactly depth 1, its
    top at the surface) of the unit in the state the move leaves it in
    (``rl_ghost``: prone after a stay of a prone unit, a get-up that cannot
    succeed or a move that keeps it down; on the bottom, or on a bridge deck
    above the water, which covers nothing). A prone unit, deeper water (the
    mek is under water: no line to it from land at all) and a deck give no
    cover. Java applies it to every weapon attack whoever fires and from
    wherever, a higher attacker too (ComputeTerrainMods.java:254-298: the hit
    table's partial cover; +1 to hit only when the line gives no cover and
    the weapon is not under water); never to a kick or a punch (their own
    tables, KickAttackAction.java:398-420, PunchAttackAction.java:345-378).
    Rules facts of the RL unit's own position: valid against any opponent."""
    board = game.board
    rl = game.rl_unit
    out: set[tuple[int, int]] = set()
    seen: set[tuple[int, int, int, bool]] = set()
    wd = board.water_depth
    for idx in lookup.values():
        m = legal_moves[idx]
        x, y = m["dest_x"], m["dest_y"]
        if (x, y) in out or wd(x, y) != 1:
            continue
        g = rl_ghost(game, rl, m)
        key = (x, y, g.elevation, g.prone)
        if key in seen:
            continue
        seen.add(key)
        if firing.water_partial_cover(g, board):
            out.add((x, y))
    return out
