"""Convert variable-structure JSON observations into fixed-size numpy arrays."""

from __future__ import annotations

import math

import numpy as np

from megamek_gym.reward import cover_value, hex_bearing, hex_distance, range_quality


# ===========================================================================
# Constants & observation size
# ===========================================================================

def _norm_rq(rq: float) -> float:
    """Normalize range_quality from [-0.5, 1.0] to [0.0, 1.0]."""
    return (rq + 0.5) / 1.5

# Board elevation grid — disabled for MLP (spatial grid is hard for MLPs to use;
# per-dest elevation_diff already captures the decision-relevant signal).
# Re-enable for CNN architecture by setting to True.
INCLUDE_BOARD_ELEVATION = False

BOARD_WIDTH = 16
BOARD_HEIGHT = 17
BOARD_SIZE = BOARD_WIDTH * BOARD_HEIGHT if INCLUDE_BOARD_ELEVATION else 0
UNIT_FEATURES = 60
MAX_OPPONENTS = 2
DEST_FEATURES = 11 # Multi-Discrete Mode
FACING_FEATURES = 3 * MAX_OPPONENTS  # per facing: (rl_range_quality + bearing_cos + bearing_sin) × MAX_OPPONENTS
GLOBAL_FEATURES = 1  # rl_moves_first
TACTICAL_FEATURES = 6  # hex_distance, rl_range_quality, enemy_range_quality, has_los, relative_elev, round
MOVE_FEATURE_NAMES = [
    "dest_x", "dest_y", "facing", "mp_used",
    "dist_to_enemy", "range_quality", "enemy_range_quality",
    "terrain_cover", "elevation_diff", "has_los",
    "defensive_partial_cover", "offensive_partial_cover",
]
MOVE_FEATURES = len(MOVE_FEATURE_NAMES)
# OBS_SIZE: 1 RL unit + MAX_OPPONENTS enemy unit blocks + global + tactical
OBS_SIZE = BOARD_SIZE + (1 + MAX_OPPONENTS) * UNIT_FEATURES + GLOBAL_FEATURES + TACTICAL_FEATURES  # 187

# Multi-channel CNN board encoding (30 base channels over H×W grid)
# See channel layout documentation in _encode_board_channels().
#
# Channels 0-6: Static terrain (elevation, woods, rough, water, bridge, building, road)
# Channels 7-8: RL unit (location, facing)
# Channels 9-12: Enemy units (2 per enemy: location, facing)
# Channels 13-15: Per-destination RL features (reachable, mp_used, terrain_cover)
# Channels 16-21: Per-destination enemy_1 relative (distance, elev_adv, LOS, rq, def_cover, off_cover)
# Channels 22-27: Per-destination enemy_2 relative
# Channel 28: Best RL range quality across facings (vs closest enemy)
# Channel 29: Rubble terrain (1.0 at collapsed-building hexes)
# Channels 30-32: Jump channels (only when jump_mode="action")
BOARD_CHANNELS = 31
JUMP_CHANNELS = 3  # Additional channels for jump_mode="action"
REPLY_CHANNELS = 4  # Additional channels for princess_reply_channels=true (sim only)
REACH_CHANNELS = 5  # Additional channels for enemy_reach_channels=true (sim only)
PRED_REPLY_CHANNELS = 4  # Additional channels for predicted_reply_channels (sim only)
PRED_REPLY_CONF_CHANNELS = 1  # Extra confidence channel with predicted_reply_mode="conf" (sim only)

# Named channel offsets for per-enemy groups (6 channels each)
_ENEMY_CH_STRIDE = 6  # channels per enemy in CNN encoding
_ENEMY1_CH_BASE = 16  # first channel of enemy_1 group
_ENEMY2_CH_BASE = _ENEMY1_CH_BASE + _ENEMY_CH_STRIDE  # first channel of enemy_2 group
# Offsets within each enemy group:
_ECH_DISTANCE = 0
_ECH_ELEV_ADV = 1
_ECH_LOS = 2
_ECH_RANGE_QUALITY = 3
_ECH_DEF_COVER = 4
_ECH_OFF_COVER = 5
_CH_BEST_RL_RQ = _ENEMY1_CH_BASE + MAX_OPPONENTS * _ENEMY_CH_STRIDE  # 28
_CH_RUBBLE = _CH_BEST_RL_RQ + 1  # 29
_CH_FALL_RISK = _CH_RUBBLE + 1  # 30
_CH_JUMP_BASE = _CH_FALL_RISK + 1  # 31

MAX_ARMOR_LOCATIONS = 8
MAX_WEAPONS = 7

_FACING_NAMES = ["N", "NE", "SE", "S", "SW", "NW"]


def _board_block_size(board_width: int, board_height: int) -> int:
    """Size of the board elevation block (0 when INCLUDE_BOARD_ELEVATION is False)."""
    return board_width * board_height if INCLUDE_BOARD_ELEVATION else 0


def compute_obs_size(board_width: int, board_height: int, max_legal_moves: int = 0) -> int:
    """Compute observation vector size for a given board.

    When max_legal_moves > 0, includes a block of move features
    (max_legal_moves * MOVE_FEATURES) appended after the unit features.
    """
    return (_board_block_size(board_width, board_height)
            + (1 + MAX_OPPONENTS) * UNIT_FEATURES
            + GLOBAL_FEATURES + TACTICAL_FEATURES
            + max_legal_moves * MOVE_FEATURES)


def compute_obs_size_hierarchical(
    board_width: int, board_height: int, max_destinations: int,
    include_board_channels: bool = False,
) -> int:
    """Compute observation vector size for hierarchical (dest + facing) action space.

    Layout: [board elevations] + (1+MAX_OPPONENTS) units + global + tactical
            + dest features + facing features [+ board_channels if CNN enabled]
    """
    base = (_board_block_size(board_width, board_height)
            + (1 + MAX_OPPONENTS) * UNIT_FEATURES
            + GLOBAL_FEATURES + TACTICAL_FEATURES)
    size = base + max_destinations * DEST_FEATURES + max_destinations * 6 * FACING_FEATURES
    if include_board_channels:
        size += BOARD_CHANNELS * board_height * board_width
    return size


def board_channels_for_jump_mode(jump_mode: str = "heuristic",
                                 princess_reply: bool = False,
                                 enemy_reach: bool = False,
                                 predicted_reply: bool = False,
                                 pred_reply_conf: bool = False) -> int:
    """Total board channel count for a config: base + jump (``jump_mode="action"``)
    + Princess-reply channels (``princess_reply_channels: true``) + enemy
    reachable-set channels (``enemy_reach_channels: true``) + predicted-reply
    channels (``predicted_reply_channels: <checkpoint>``; one more with
    ``pred_reply_conf``, i.e. ``predicted_reply_mode: conf``).

    Channel order is fixed: base | jump | reply | reach | pred, so the reply
    block starts at ``reply_channel_base(jump_mode)``, the reach block at
    ``reach_channel_base(jump_mode, princess_reply)`` and the predicted-reply
    block at ``pred_reply_channel_base(jump_mode, princess_reply, enemy_reach)``.
    """
    n = BOARD_CHANNELS
    if jump_mode == "action":
        n += JUMP_CHANNELS
    if princess_reply:
        n += REPLY_CHANNELS
    if enemy_reach:
        n += REACH_CHANNELS
    if predicted_reply:
        n += pred_reply_block_channels(pred_reply_conf)
    return n


def pred_reply_block_channels(pred_reply_conf: bool = False) -> int:
    """Width of the predicted-reply block: the four reply planes, plus the
    confidence plane with ``predicted_reply_mode: conf``."""
    return PRED_REPLY_CHANNELS + (PRED_REPLY_CONF_CHANNELS if pred_reply_conf else 0)


def reply_channel_base(jump_mode: str = "heuristic") -> int:
    """First channel index of the Princess-reply block."""
    return BOARD_CHANNELS + (JUMP_CHANNELS if jump_mode == "action" else 0)


def reach_channel_base(jump_mode: str = "heuristic", princess_reply: bool = False) -> int:
    """First channel index of the enemy reachable-set block."""
    return reply_channel_base(jump_mode) + (REPLY_CHANNELS if princess_reply else 0)


def pred_reply_channel_base(jump_mode: str = "heuristic", princess_reply: bool = False,
                            enemy_reach: bool = False) -> int:
    """First channel index of the predicted-reply block (always the last block)."""
    return reach_channel_base(jump_mode, princess_reply) + (REACH_CHANNELS if enemy_reach else 0)


def compute_obs_size_spatial(
    board_width: int, board_height: int,
    jump_mode: str = "heuristic",
    princess_reply: bool = False,
    enemy_reach: bool = False,
    predicted_reply: bool = False,
    pred_reply_conf: bool = False,
) -> int:
    """Compute observation vector size for spatial CNN agent.

    Layout: [base features (OBS_SIZE)] + [board channels * H * W]
    No per-dest/facing scalar blocks — those are encoded as board channels.
    """
    n_channels = board_channels_for_jump_mode(jump_mode, princess_reply, enemy_reach,
                                              predicted_reply, pred_reply_conf)
    return OBS_SIZE + n_channels * board_height * board_width


# ===========================================================================
# Unit parsing helpers
# ===========================================================================

def _build_elev_map(board_hexes: list) -> dict[tuple[int, int], float]:
    """Build {(x, y): elevation} lookup from board hex list."""
    return {(h["x"], h["y"]): h.get("elevation", 0) for h in board_hexes}


def _split_units(units: list[dict], rl_owner_id: int) -> tuple[dict | None, list[dict]]:
    """Split units list into RL unit and enemy units, ordered by entity ID."""
    rl_unit = None
    enemy_units = []
    for u in units:
        if u["owner"] == rl_owner_id:
            rl_unit = u
        else:
            enemy_units.append(u)

    # Sort enemies by entity ID for stable slot assignment
    if len(enemy_units) > 1:
        enemy_units.sort(key=lambda e: e.get("id", 0))

    return rl_unit, enemy_units


def _closest_alive_enemy(enemy_units: list[dict], rl_unit: dict | None = None) -> dict | None:
    """Return the closest alive enemy unit by hex distance to RL unit."""
    alive = [e for e in enemy_units if not e.get("destroyed", False)]
    if not alive:
        return enemy_units[0] if enemy_units else None
    if rl_unit is None or len(alive) == 1:
        return alive[0]
    rl_x, rl_y = rl_unit.get("x", 0), rl_unit.get("y", 0)
    return min(alive, key=lambda e: hex_distance(rl_x, rl_y, e.get("x", 0), e.get("y", 0)))


def _get_per_enemy_los_current(
    obs: dict, opp_index: int,
    rl_unit: dict | None, legal_moves: list | None,
) -> bool:
    """Get LOS-from-current-position for a specific enemy by opp_index.

    Uses per-enemy field when available, falls back to OR'd has_los_current,
    then to scanning legal_moves for the stand-still move.
    """
    per_enemy = obs.get("has_los_current_per_enemy")
    if per_enemy is not None and opp_index < len(per_enemy):
        return bool(per_enemy[opp_index])
    # Fall back to OR'd value or legal move scan
    has_los = obs.get("has_los_current")
    if has_los is not None:
        return bool(has_los)
    if legal_moves and rl_unit and rl_unit.get("x", -1) >= 0:
        rl_x, rl_y = rl_unit["x"], rl_unit["y"]
        for m in legal_moves:
            if m.get("dest_x") == rl_x and m.get("dest_y") == rl_y:
                per_enemy_los = m.get("has_los_per_enemy")
                if per_enemy_los is not None and opp_index < len(per_enemy_los):
                    return bool(per_enemy_los[opp_index])
                return bool(m.get("has_los", False))
    return False


def identify_rl_owner(obs: dict, active_entity_id: int) -> int:
    """Determine the RL player's owner ID from the first observation."""
    for unit in obs.get("units", []):
        if unit["id"] == active_entity_id:
            return unit["owner"]
    raise ValueError(
        f"Active entity {active_entity_id} not found in units"
    )


# ===========================================================================
# Action utilities
# ===========================================================================

def _group_moves_by_destination(legal_moves, walk_mp):

    # (x_coord, y_coord, move_tier): {facing: original_index}
    # move_tier: 0=walk, 1=run, 2=sprint
    grouping_dict = {}
    for move in legal_moves:
        index = move["index"]
        facing = move["facing"]
        if move.get("is_sprint"):
            tier = 2
        elif move["mp_used"] > walk_mp:
            tier = 1
        else:
            tier = 0
        dest_idx = (move["dest_x"], move["dest_y"], tier)
        if dest_idx in grouping_dict:
            grouping_dict[dest_idx]["facing_options"][facing] = index
            grouping_dict[dest_idx]["mp_used"] = min(grouping_dict[dest_idx]["mp_used"], move["mp_used"])
            grouping_dict[dest_idx]["success_probability"] = min(
                grouping_dict[dest_idx]["success_probability"],
                move.get("success_probability", 1.0))
        else:
            features = {k:v for k, v in move.items() if k in ["dest_x", "dest_y", "mp_used"]}
            features["success_probability"] = move.get("success_probability", 1.0)
            features["facing_options"] = {facing: index}
            grouping_dict[dest_idx] = features

    grouped_destinations = list(grouping_dict.values())
    lookup = {}
    for i, grouping in enumerate(grouped_destinations):
        for facing, move_idx in grouping["facing_options"].items():
            lookup[(i, facing)] = move_idx
    return grouped_destinations, lookup


# ===========================================================================
# Unit & tactical feature encoding
# ===========================================================================

def _encode_unit(
    buf: np.ndarray,
    offset: int,
    unit: dict,
    board_width: int,
    board_height: int,
    board_hexes: list | None = None,
    elev_map: dict[tuple[int, int], float] | None = None,
    elev_scale: float = 10.0,
) -> None:
    i = offset

    # Position normalized 0-1 (use 0 for undeployed units with -1 coords)
    x = unit.get("x", -1)
    y = unit.get("y", -1)
    buf[i] = max(0.0, x) / board_width
    buf[i + 1] = max(0.0, y) / board_height
    i += 2

    # Facing one-hot (6 directions, 0-5)
    facing = unit.get("facing", 0)
    if 0 <= facing < 6:
        buf[i + facing] = 1.0
    i += 6

    # Movement points normalized by /20
    buf[i] = unit.get("mp_walk", 0) / 20.0
    buf[i + 1] = unit.get("mp_run", 0) / 20.0
    buf[i + 2] = unit.get("mp_jump", 0) / 20.0
    i += 3

    # Heat normalized by /30, clipped at 30 (auto-shutdown threshold) so the
    # feature stays in [0, 1] even though sim heat itself is uncapped
    buf[i] = min(unit.get("heat", 0), 30) / 30.0
    i += 1

    # Status flags
    buf[i] = float(unit.get("prone", False))
    buf[i + 1] = float(unit.get("destroyed", False))
    buf[i + 2] = float(unit.get("deployed", False))
    buf[i + 3] = float(unit.get("retreated", False))
    i += 4

    # Armor locations (8 max, 4 values each)
    armor_locs = unit.get("armor", [])
    for loc_idx in range(MAX_ARMOR_LOCATIONS):
        if loc_idx < len(armor_locs):
            loc = armor_locs[loc_idx]
            armor_max = loc.get("armor_max", 1)
            internal_max = loc.get("internal_max", 1)
            rear_max = loc.get("rear_armor_max", 0)

            buf[i] = loc.get("armor", 0) / max(armor_max, 1)
            buf[i + 1] = max(0.0, loc.get("internal", 0)) / max(internal_max, 1)
            buf[i + 2] = loc.get("rear_armor", 0) / max(rear_max, 1) if rear_max > 0 else 0.0
            buf[i + 3] = float(
                loc.get("armor", 0) <= 0
                and loc.get("internal", 0) <= 0
            )
        i += 4

    # Weapon destroyed flags (7 max)
    weapons = unit.get("weapons", [])
    for w_idx in range(MAX_WEAPONS):
        if w_idx < len(weapons):
            # a weapon in a hull-breached location reads as destroyed (the
            # sim's unit dict already says so; Java's has a separate flag)
            buf[i] = float(weapons[w_idx].get("destroyed", False)
                           or weapons[w_idx].get("breached", False))
        i += 1

    # Terrain cover at current hex (1 feature)
    x_raw = unit.get("x", -1)
    y_raw = unit.get("y", -1)
    if board_hexes and x_raw >= 0 and y_raw >= 0:
        buf[i] = cover_value(board_hexes, x_raw, y_raw) / 2.0
    i += 1

    # Elevation at current hex (1 feature)
    if elev_map and x_raw >= 0 and y_raw >= 0:
        buf[i] = elev_map.get((x_raw, y_raw), 0) / elev_scale
    i += 1

    # System crit hits (3 features)
    crit = unit.get("crit_state", {})
    buf[i] = crit.get("engine_hits", 0) / 3.0
    buf[i + 1] = crit.get("gyro_hits", 0) / 2.0
    buf[i + 2] = crit.get("sensor_hits", 0) / 2.0
    i += 3


def _encode_tactical_features(
    buf: np.ndarray,
    offset: int,
    rl_unit: dict | None,
    enemy_unit: dict | None,
    elev_map: dict[tuple[int, int], float],
    board_width: int,
    board_height: int,
    game_round: int,
    has_los_current: bool,
    max_game_rounds: int = 50,
    elev_scale: float = 10.0,
) -> None:
    """Write 6 relational/tactical features into buf[offset:offset+TACTICAL_FEATURES].

    Features: hex_distance, rl_range_quality, enemy_range_quality, has_los,
    relative_elevation, round_number (normalized by max_game_rounds).
    """
    i = offset
    max_dim = board_width + board_height

    has_rl = (rl_unit is not None and rl_unit.get("x", -1) >= 0
              and rl_unit.get("y", -1) >= 0)
    has_enemy = (enemy_unit is not None and enemy_unit.get("x", -1) >= 0
                 and enemy_unit.get("y", -1) >= 0)

    if has_rl and has_enemy:
        rl_x, rl_y = rl_unit["x"], rl_unit["y"]
        ex, ey = enemy_unit["x"], enemy_unit["y"]
        rl_facing = rl_unit.get("facing", 0)
        enemy_facing = enemy_unit.get("facing", 0)

        dist = hex_distance(rl_x, rl_y, ex, ey)
        buf[i] = dist / max_dim

        buf[i + 1] = _norm_rq(range_quality(
            rl_unit, dist,
            target_x=ex, target_y=ey,
            unit_x=rl_x, unit_y=rl_y,
            unit_facing=rl_facing,
        ))

        buf[i + 2] = _norm_rq(range_quality(
            enemy_unit, dist,
            target_x=rl_x, target_y=rl_y,
            unit_x=ex, unit_y=ey,
            unit_facing=enemy_facing,
        ))

        buf[i + 3] = float(has_los_current)

        rl_elev = elev_map.get((rl_x, rl_y), 0)
        enemy_elev = elev_map.get((ex, ey), 0)
        buf[i + 4] = (rl_elev - enemy_elev) / elev_scale

    # Round number (always available, even without enemy) — 1.0 at truncation
    buf[i + 5] = game_round / max(max_game_rounds, 1)


# ===========================================================================
# Public flatten functions
#
# The three flatten_observation_* variants share identical base encoding:
#   elev_map, board elevation block, unit encoding, global features, tactical features.
# They diverge only in the tail (move features / dest features / board channels).
# If you change the shared base in one, update all three.
# ===========================================================================

def flatten_observation(
    obs: dict,
    rl_owner_id: int,
    board_width: int = BOARD_WIDTH,
    board_height: int = BOARD_HEIGHT,
    legal_moves: list | None = None,
    max_legal_moves: int = 0,
    max_game_rounds: int = 50,
    elev_scale: float = 10.0,
) -> np.ndarray:
    """Flatten a JSON observation dict into a fixed-size float32 array.

    When max_legal_moves > 0, appends a block of move features
    (max_legal_moves * MOVE_FEATURES) after the unit features.
    """
    obs_size = compute_obs_size(board_width, board_height, max_legal_moves)
    result = np.zeros(obs_size, dtype=np.float32)

    board = obs.get("board", {})
    board_hexes = board.get("hexes", [])

    # --- Base encoding (shared with flatten_observation_hierarchical/spatial) ---
    elev_map = _build_elev_map(board_hexes)

    if INCLUDE_BOARD_ELEVATION:
        for h in board_hexes:
            x, y = h["x"], h["y"]
            if 0 <= x < board_width and 0 <= y < board_height:
                idx = y * board_width + x
                result[idx] = h.get("elevation", 0) / elev_scale

    units = obs.get("units", [])
    rl_unit, enemy_units = _split_units(units, rl_owner_id)
    enemy_unit = _closest_alive_enemy(enemy_units, rl_unit)

    offset = _board_block_size(board_width, board_height)
    if rl_unit is not None:
        _encode_unit(result, offset, rl_unit, board_width, board_height,
                     board_hexes=board_hexes, elev_map=elev_map,
                     elev_scale=elev_scale)
    offset += UNIT_FEATURES
    for i in range(MAX_OPPONENTS):
        eu = enemy_units[i] if i < len(enemy_units) else None
        if eu is not None:
            _encode_unit(result, offset, eu, board_width, board_height,
                         board_hexes=board_hexes, elev_map=elev_map,
                     elev_scale=elev_scale)
        offset += UNIT_FEATURES

    result[offset] = float(obs.get("rl_moves_first", False))
    offset += GLOBAL_FEATURES

    closest_opp_idx = enemy_unit.get("id", 2) - 2 if enemy_unit else 0
    has_los_current = _get_per_enemy_los_current(obs, closest_opp_idx, rl_unit, legal_moves)
    _encode_tactical_features(
        result, offset,
        rl_unit=rl_unit, enemy_unit=enemy_unit,
        elev_map=elev_map, board_width=board_width, board_height=board_height,
        game_round=obs.get("round", 0),
        has_los_current=has_los_current,
        max_game_rounds=max_game_rounds,
        elev_scale=elev_scale,
    )
    offset += TACTICAL_FEATURES
    # --- End base encoding ---

    # Encode move features
    if max_legal_moves > 0 and legal_moves:
        closest_opp_idx = enemy_unit.get("id", 2) - 2 if enemy_unit else 0
        _flatten_move_features(
            result, offset, legal_moves, max_legal_moves, board_width, board_height,
            rl_unit=rl_unit, enemy_unit=enemy_unit, board_hexes=board_hexes,
            enemy_opp_index=closest_opp_idx, elev_scale=elev_scale,
        )

    return result


def flatten_observation_hierarchical(
    obs: dict,
    rl_owner_id: int,
    board_width: int = BOARD_WIDTH,
    board_height: int = BOARD_HEIGHT,
    legal_moves: list | None = None,
    max_destinations: int = 100,
    include_board_channels: bool = False,
    board_obj: "Board | None" = None,
    max_game_rounds: int = 50,
    elev_scale: float = 10.0,
) -> np.ndarray:
    """Flatten observation for hierarchical (dest + facing) action space.

    Layout: [board elevations] | RL unit | enemy unit | global | tactical |
            per-dest features (max_dest * 9) | per-dest facing features (max_dest * 6 * 1)
            [| board channels (BOARD_CHANNELS * H * W) if CNN enabled]
    """
    obs_size = compute_obs_size_hierarchical(
        board_width, board_height, max_destinations,
        include_board_channels=include_board_channels,
    )
    result = np.zeros(obs_size, dtype=np.float32)

    board = obs.get("board", {})
    board_hexes = board.get("hexes", [])

    # --- Base encoding (shared with flatten_observation/spatial) ---
    elev_map = _build_elev_map(board_hexes)

    if INCLUDE_BOARD_ELEVATION:
        for h in board_hexes:
            x, y = h["x"], h["y"]
            if 0 <= x < board_width and 0 <= y < board_height:
                idx = y * board_width + x
                result[idx] = h.get("elevation", 0) / elev_scale

    units = obs.get("units", [])
    rl_unit, enemy_units = _split_units(units, rl_owner_id)
    enemy_unit = _closest_alive_enemy(enemy_units, rl_unit)

    offset = _board_block_size(board_width, board_height)
    if rl_unit is not None:
        _encode_unit(result, offset, rl_unit, board_width, board_height,
                     board_hexes=board_hexes, elev_map=elev_map,
                     elev_scale=elev_scale)
    offset += UNIT_FEATURES
    for i in range(MAX_OPPONENTS):
        eu = enemy_units[i] if i < len(enemy_units) else None
        if eu is not None:
            _encode_unit(result, offset, eu, board_width, board_height,
                         board_hexes=board_hexes, elev_map=elev_map,
                     elev_scale=elev_scale)
        offset += UNIT_FEATURES

    result[offset] = float(obs.get("rl_moves_first", False))
    offset += GLOBAL_FEATURES

    closest_opp_idx = enemy_unit.get("id", 2) - 2 if enemy_unit else 0
    has_los_current = _get_per_enemy_los_current(obs, closest_opp_idx, rl_unit, legal_moves)
    _encode_tactical_features(
        result, offset,
        rl_unit=rl_unit, enemy_unit=enemy_unit,
        elev_map=elev_map, board_width=board_width, board_height=board_height,
        game_round=obs.get("round", 0),
        has_los_current=has_los_current,
        max_game_rounds=max_game_rounds,
        elev_scale=elev_scale,
    )
    offset += TACTICAL_FEATURES
    # --- End base encoding ---

    # Destination + facing feature blocks
    if legal_moves:
        walk_mp = rl_unit.get("mp_walk", 0) if rl_unit else 0
        _flatten_dest_features(
            result, offset, legal_moves, max_destinations, board_width, board_height,
            walk_mp=walk_mp, rl_unit=rl_unit, enemy_units=enemy_units,
            board_hexes=board_hexes, board_obj=board_obj, elev_scale=elev_scale,
        )

    # Multi-channel CNN board encoding (appended at end)
    if include_board_channels:
        board_offset = obs_size - BOARD_CHANNELS * board_height * board_width
        walk_mp_cnn = rl_unit.get("mp_walk", 0) if rl_unit else 0
        _encode_board_channels(
            result, board_offset, board_hexes, board_width, board_height,
            rl_unit=rl_unit, enemy_units=enemy_units, legal_moves=legal_moves,
            walk_mp=walk_mp_cnn, board_obj=board_obj, elev_scale=elev_scale,
        )

    return result


def flatten_observation_spatial(
    obs: dict,
    rl_owner_id: int,
    board_width: int = BOARD_WIDTH,
    board_height: int = BOARD_HEIGHT,
    legal_moves: list | None = None,
    jump_mode: str = "heuristic",
    board_obj=None,
    max_game_rounds: int = 50,
    elev_scale: float = 10.0,
    princess_reply: bool = False,
    reply_features: dict | None = None,
    enemy_reach: bool = False,
    reach_features: np.ndarray | None = None,
    predicted_reply: bool = False,
    pred_reply_features: dict | None = None,
    pred_reply_conf: bool = False,
) -> np.ndarray:
    """Flatten observation for spatial CNN agent.

    Layout: [base features (OBS_SIZE)] | [board channels * H * W]

    ``princess_reply`` adds the REPLY_CHANNELS block after the jump block;
    ``reply_features`` is ``{(x, y): megamek_gym.sim.reply.Reply}`` for the
    reachable hexes (zeros elsewhere / when None).  ``enemy_reach`` adds the
    REACH_CHANNELS block after that; ``reach_features`` is the
    ``(REACH_CHANNELS, H*W)`` array from ``megamek_gym.sim.reach.compute_reach``
    (zeros when None).  ``predicted_reply`` adds the PRED_REPLY_CHANNELS block
    last — the same four planes as the reply block, derived from a learned
    predictor's enemy hex (``megamek_gym.sim.pred_reply``); ``pred_reply_features``
    has the reply block's ``{(x, y): Reply}`` format (zeros when None, so the
    caller can fill the block in afterwards with ``write_pred_reply_block``);
    ``pred_reply_conf`` widens the block by the confidence plane
    (``predicted_reply_mode: conf``).
    """
    if legal_moves is None:
        legal_moves = obs.get("legal_moves", [])

    obs_size = compute_obs_size_spatial(board_width, board_height, jump_mode=jump_mode,
                                        princess_reply=princess_reply, enemy_reach=enemy_reach,
                                        predicted_reply=predicted_reply,
                                        pred_reply_conf=pred_reply_conf)
    result = np.zeros(obs_size, dtype=np.float32)

    board = obs.get("board", {})
    board_hexes = board.get("hexes", [])

    # --- Base encoding (shared with flatten_observation/hierarchical) ---
    elev_map = _build_elev_map(board_hexes)

    if INCLUDE_BOARD_ELEVATION:
        for h in board_hexes:
            x, y = h["x"], h["y"]
            if 0 <= x < board_width and 0 <= y < board_height:
                idx = y * board_width + x
                result[idx] = h.get("elevation", 0) / elev_scale

    units = obs.get("units", [])
    rl_unit, enemy_units = _split_units(units, rl_owner_id)
    enemy_unit = _closest_alive_enemy(enemy_units, rl_unit)

    offset = _board_block_size(board_width, board_height)
    if rl_unit is not None:
        _encode_unit(result, offset, rl_unit, board_width, board_height,
                     board_hexes=board_hexes, elev_map=elev_map,
                     elev_scale=elev_scale)
    offset += UNIT_FEATURES
    for i in range(MAX_OPPONENTS):
        eu = enemy_units[i] if i < len(enemy_units) else None
        if eu is not None:
            _encode_unit(result, offset, eu, board_width, board_height,
                         board_hexes=board_hexes, elev_map=elev_map,
                     elev_scale=elev_scale)
        offset += UNIT_FEATURES

    result[offset] = float(obs.get("rl_moves_first", False))
    offset += GLOBAL_FEATURES

    closest_opp_idx = enemy_unit.get("id", 2) - 2 if enemy_unit else 0
    has_los_current = _get_per_enemy_los_current(obs, closest_opp_idx, rl_unit, legal_moves)
    _encode_tactical_features(
        result, offset,
        rl_unit=rl_unit, enemy_unit=enemy_unit,
        elev_map=elev_map, board_width=board_width, board_height=board_height,
        game_round=obs.get("round", 0),
        has_los_current=has_los_current,
        max_game_rounds=max_game_rounds,
        elev_scale=elev_scale,
    )
    offset += TACTICAL_FEATURES
    # --- End base encoding ---

    # Board channels (25 or 28 channels × H × W depending on jump_mode)
    board_offset = OBS_SIZE
    walk_mp = rl_unit.get("mp_walk", 0) if rl_unit else 0
    _encode_board_channels(
        result, board_offset, board_hexes, board_width, board_height,
        rl_unit=rl_unit, enemy_units=enemy_units, legal_moves=legal_moves,
        walk_mp=walk_mp, jump_mode=jump_mode, board_obj=board_obj,
        elev_scale=elev_scale,
    )
    if princess_reply and reply_features:
        _encode_reply_channels(result, board_offset, board_width, board_height,
                               reply_channel_base(jump_mode), reply_features)
    if enemy_reach and reach_features is not None:
        hw = board_height * board_width
        base = board_offset + reach_channel_base(jump_mode, princess_reply) * hw
        result[base:base + REACH_CHANNELS * hw] = reach_features.reshape(-1)
    if predicted_reply and pred_reply_features:
        write_pred_reply_block(result, board_width, board_height, jump_mode,
                               princess_reply, enemy_reach, pred_reply_features)

    return result


def write_pred_reply_block(obs: np.ndarray, board_width: int, board_height: int,
                           jump_mode: str, princess_reply: bool, enemy_reach: bool,
                           pred_reply_features: dict) -> None:
    """Fill the predicted-reply block of a spatial observation in place (the
    block is the last one, so the observation's prefix — everything before it
    — is exactly the predictor's own input layout)."""
    _encode_reply_channels(obs, OBS_SIZE, board_width, board_height,
                           pred_reply_channel_base(jump_mode, princess_reply, enemy_reach),
                           pred_reply_features)


def _encode_reply_channels(buf: np.ndarray, offset: int, board_width: int,
                           board_height: int, base: int,
                           reply_features: dict) -> None:
    """Write a reply block starting at board channel ``base`` (see
    ``megamek_gym.sim.reply``):
      base+0: enemy distance at firing time / 20
      base+1: LOS to the enemy at firing time
      base+2: expected damage enemy → RL / 20
      base+3: expected damage RL → enemy / 20
      (base+4: the predictor's confidence, predicted-reply block in "conf" mode)
    Each entry writes ``len(rep.channels())`` planes.  Nonzero only at
    reachable hexes."""
    hw = board_height * board_width
    for (x, y), rep in reply_features.items():
        if not (0 <= x < board_width and 0 <= y < board_height):
            continue
        idx = y * board_width + x
        for c, v in enumerate(rep.channels()):
            buf[offset + (base + c) * hw + idx] = v


def compute_spatial_masks(
    legal_moves: list,
    walk_mp: int,
    board_width: int = BOARD_WIDTH,
    board_height: int = BOARD_HEIGHT,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute action masks for spatial CNN agent.

    Returns:
        dest_mask: (H*W,) bool — True at each reachable hex
        facing_mask: (H*W, 6) bool — True at each valid (hex, facing) combo
    """
    n_hexes = board_height * board_width
    dest_mask = np.zeros(n_hexes, dtype=bool)
    facing_mask = np.zeros((n_hexes, 6), dtype=bool)

    # Group by (x, y) — collapse walk/run to same hex, take walk if available
    hex_facings: dict[tuple[int, int], set[int]] = {}
    for m in legal_moves:
        dx, dy = m.get("dest_x", -1), m.get("dest_y", -1)
        if 0 <= dx < board_width and 0 <= dy < board_height:
            key = (dx, dy)
            if key not in hex_facings:
                hex_facings[key] = set()
            hex_facings[key].add(m.get("facing", 0))

    for (hx, hy), facings in hex_facings.items():
        flat_idx = hy * board_width + hx
        dest_mask[flat_idx] = True
        for f in facings:
            if 0 <= f < 6:
                facing_mask[flat_idx, f] = True

    return dest_mask, facing_mask


# ===========================================================================
# Move & destination feature encoding
# ===========================================================================

def _flatten_dest_features(
    buf: np.ndarray,
    offset: int,
    legal_moves: list,
    max_destinations: int,
    board_width: int,
    board_height: int,
    walk_mp: int,
    rl_unit: dict | None = None,
    enemy_units: list | None = None,
    board_hexes: list | None = None,
    board_obj: "Board | None" = None,
    elev_scale: float = 10.0,
) -> None:
    """Write per-destination and per-facing features into the buffer.

    Dest block: buf[offset : offset + max_destinations * DEST_FEATURES]
    Facing block: buf[facing_offset : facing_offset + max_destinations * 6 * FACING_FEATURES]

    Facing features are duplicated per opponent (MAX_OPPONENTS slots per facing).
    Layout per facing: [opp0_rq, opp0_cos, opp0_sin, opp1_rq, opp1_cos, opp1_sin, ...]
    Opponents ordered by distance (closest first). Empty slots stay zero.
    """
    if enemy_units is None:
        enemy_units = []

    # Per-dest features still use closest alive enemy (backward compat)
    enemy_unit = _closest_alive_enemy(enemy_units, rl_unit)
    has_enemy = (enemy_unit is not None
                 and enemy_unit.get("x", -1) >= 0
                 and enemy_unit.get("y", -1) >= 0)
    if has_enemy:
        ex, ey = enemy_unit["x"], enemy_unit["y"]
        enemy_facing = enemy_unit.get("facing")
        enemy_opp_index = enemy_unit.get("id", 2) - 2
    else:
        ex = ey = enemy_facing = None
        enemy_opp_index = 0

    # Build per-opponent info for facing features (distance-sorted)
    opp_infos: list[tuple[int, int] | None] = []
    for i in range(MAX_OPPONENTS):
        if i < len(enemy_units) and not enemy_units[i].get("destroyed", False):
            eu = enemy_units[i]
            ox, oy = eu.get("x", -1), eu.get("y", -1)
            if ox >= 0 and oy >= 0:
                opp_infos.append((ox, oy))
                continue
        opp_infos.append(None)

    max_dim = board_width + board_height
    elev_map = _build_elev_map(board_hexes) if board_hexes else {}
    enemy_elev = elev_map.get((ex, ey), 0) if has_enemy else 0

    # Precompute cover map to avoid O(272) linear scan per destination
    cover_map: dict[tuple[int, int], float] = {}
    if board_hexes:
        for h in board_hexes:
            t = h.get("terrain", "")
            if "Heavy Woods" in t:
                cover_map[(h["x"], h["y"])] = 2.0
            elif "Light Woods" in t:
                cover_map[(h["x"], h["y"])] = 1.0

    # Local references for O(1) table lookups (avoid repeated attribute access)
    _hdist = board_obj.hex_distance if board_obj is not None else hex_distance
    _hbear = board_obj.hex_bearing if board_obj is not None else hex_bearing

    # Group moves into destinations
    destinations, _ = _group_moves_by_destination(legal_moves, walk_mp)
    n_dest = min(len(destinations), max_destinations)

    facing_offset = offset + max_destinations * DEST_FEATURES

    for i in range(n_dest):
        dest = destinations[i]
        dest_x = dest["dest_x"]
        dest_y = dest["dest_y"]

        # --- Per-destination features (9) ---
        base = offset + i * DEST_FEATURES
        buf[base] = dest_x / board_width
        buf[base + 1] = dest_y / board_height
        buf[base + 2] = dest["mp_used"] / 20.0

        best_rl_rq = 0.0

        if has_enemy:
            dist = _hdist(dest_x, dest_y, ex, ey)
            buf[base + 3] = dist / max_dim

            # Terrain cover at destination
            if board_hexes:
                buf[base + 4] = cover_map.get((dest_x, dest_y), 0.0) / 2.0

            # Elevation advantage
            dest_elev = elev_map.get((dest_x, dest_y), 0)
            buf[base + 5] = (dest_elev - enemy_elev) / elev_scale

            # has_los — use per-enemy LOS for closest enemy when available
            any_move_idx = next(iter(dest["facing_options"].values()))
            per_enemy_los = legal_moves[any_move_idx].get("has_los_per_enemy")
            if per_enemy_los is not None and enemy_opp_index < len(per_enemy_los):
                buf[base + 6] = float(per_enemy_los[enemy_opp_index])
            else:
                buf[base + 6] = float(legal_moves[any_move_idx].get("has_los", False))

            # Enemy range quality (facing-independent — depends on enemy's facing, not ours)
            buf[base + 7] = _norm_rq(range_quality(
                enemy_unit, dist,
                target_x=dest_x, target_y=dest_y,
                unit_x=ex, unit_y=ey,
                unit_facing=enemy_facing,
            ))

            # Partial cover (both directions, vs closest enemy)
            def_pc = legal_moves[any_move_idx].get("defensive_partial_cover_per_enemy")
            if def_pc is not None and enemy_opp_index < len(def_pc):
                buf[base + 9] = float(def_pc[enemy_opp_index])
            off_pc = legal_moves[any_move_idx].get("offensive_partial_cover_per_enemy")
            if off_pc is not None and enemy_opp_index < len(off_pc):
                buf[base + 10] = float(off_pc[enemy_opp_index])

        # --- Per-facing features (6 facings × FACING_FEATURES) ---
        # FACING_FEATURES = 3 * MAX_OPPONENTS
        # Layout per facing: [opp0_rq, opp0_cos, opp0_sin, opp1_rq, opp1_cos, opp1_sin]
        for facing, move_idx in dest["facing_options"].items():
            f_base = facing_offset + i * 6 * FACING_FEATURES + facing * FACING_FEATURES

            for opp_i in range(MAX_OPPONENTS):
                opp = opp_infos[opp_i]
                if opp is None:
                    continue
                ox, oy = opp
                opp_slot = opp_i * 3

                dist_opp = _hdist(dest_x, dest_y, ox, oy)

                # RL weapon effectiveness at this facing toward this opponent
                rl_rq = range_quality(
                    rl_unit, dist_opp,
                    target_x=ox, target_y=oy,
                    unit_x=dest_x, unit_y=dest_y,
                    unit_facing=facing,
                ) if rl_unit else 0.0
                buf[f_base + opp_slot] = _norm_rq(rl_rq)
                if opp_i == 0 and rl_rq > best_rl_rq:
                    best_rl_rq = rl_rq

                # Bearing cosine/sine: full unit-circle encoding of relative bearing
                # cosine: 1.0 = pointing at enemy, -1.0 = pointing away
                # sine: +1.0 = enemy on right, -1.0 = enemy on left
                bearing_to_opp = _hbear(dest_x, dest_y, ox, oy)
                facing_deg = facing * 60.0  # 0=N(0°), 1=NE(60°), ..., 5=NW(300°)
                angle_rad = math.radians(facing_deg - bearing_to_opp)
                buf[f_base + opp_slot + 1] = math.cos(angle_rad)
                buf[f_base + opp_slot + 2] = math.sin(angle_rad)

        # Best RL range quality across all available facings (vs closest enemy)
        buf[base + 8] = _norm_rq(best_rl_rq)


def _flatten_move_features(
    buf: np.ndarray,
    offset: int,
    legal_moves: list,
    max_legal_moves: int,
    board_width: int,
    board_height: int,
    rl_unit: dict | None = None,
    enemy_unit: dict | None = None,
    board_hexes: list | None = None,
    enemy_opp_index: int = 0,
    elev_scale: float = 10.0,
) -> None:
    """Write normalized move features into buf[offset:offset + max_legal_moves * MOVE_FEATURES].

    Each move gets MOVE_FEATURES floats:
      Kinematic: dest_x/W, dest_y/H, facing/5, mp_used/20
      Tactical:  dist_to_enemy, range_quality, enemy_range_quality, terrain_cover, elevation_diff, has_los
    Unused slots (index >= len(legal_moves)) stay zero.
    """
    # Pre-compute enemy info and elevation lookup
    has_enemy = (enemy_unit is not None
                 and enemy_unit.get("x", -1) >= 0
                 and enemy_unit.get("y", -1) >= 0)
    if has_enemy:
        ex, ey = enemy_unit["x"], enemy_unit["y"]
        enemy_facing = enemy_unit.get("facing")
    else:
        ex = ey = enemy_facing = None

    max_dim = board_width + board_height
    elev_map = _build_elev_map(board_hexes) if board_hexes else {}

    enemy_elev = elev_map.get((ex, ey), 0) if has_enemy else 0

    n = min(len(legal_moves), max_legal_moves)
    for i in range(n):
        m = legal_moves[i]
        base = offset + i * MOVE_FEATURES
        dest_x = m.get("dest_x", 0)
        dest_y = m.get("dest_y", 0)
        facing = m.get("facing", 0)

        # Kinematic features (4)
        buf[base] = dest_x / board_width
        buf[base + 1] = dest_y / board_height
        buf[base + 2] = facing / 5.0
        buf[base + 3] = m.get("mp_used", 0) / 20.0

        # Tactical features (6)
        if has_enemy:
            dist = hex_distance(dest_x, dest_y, ex, ey)
            buf[base + 4] = dist / max_dim

            # RL weapon effectiveness from this hypothetical position
            buf[base + 5] = _norm_rq(range_quality(
                rl_unit, dist,
                target_x=ex, target_y=ey,
                unit_x=dest_x, unit_y=dest_y,
                unit_facing=facing,
            )) if rl_unit else 0.0

            # Enemy weapon effectiveness at this distance
            buf[base + 6] = _norm_rq(range_quality(
                enemy_unit, dist,
                target_x=dest_x, target_y=dest_y,
                unit_x=ex, unit_y=ey,
                unit_facing=enemy_facing,
            ))

            # Terrain cover at destination
            if board_hexes:
                buf[base + 7] = cover_value(board_hexes, dest_x, dest_y) / 2.0

            # Elevation advantage
            dest_elev = elev_map.get((dest_x, dest_y), 0)
            buf[base + 8] = (dest_elev - enemy_elev) / elev_scale

            # LOS from destination to closest enemy (per-enemy when available)
            per_enemy_los = m.get("has_los_per_enemy")
            if per_enemy_los is not None and enemy_opp_index < len(per_enemy_los):
                buf[base + 9] = float(per_enemy_los[enemy_opp_index])
            else:
                buf[base + 9] = float(m.get("has_los", False))

            # Partial cover (both directions, vs closest enemy)
            def_pc = m.get("defensive_partial_cover_per_enemy")
            if def_pc is not None and enemy_opp_index < len(def_pc):
                buf[base + 10] = float(def_pc[enemy_opp_index])
            off_pc = m.get("offensive_partial_cover_per_enemy")
            if off_pc is not None and enemy_opp_index < len(off_pc):
                buf[base + 11] = float(off_pc[enemy_opp_index])


# ===========================================================================
# Board channel (CNN) encoding
# ===========================================================================

# Hex neighbor offsets for facing channel (odd-column offset coordinates)
_EVEN_COL_DIRS = [(0, -1), (1, -1), (1, 0), (0, 1), (-1, 0), (-1, -1)]  # N NE SE S SW NW
_ODD_COL_DIRS = [(0, -1), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0)]


def _hex_neighbor(x: int, y: int, direction: int) -> tuple[int, int]:
    """Return neighbor hex coords for the given direction (0=N .. 5=NW)."""
    offsets = _ODD_COL_DIRS if x % 2 == 1 else _EVEN_COL_DIRS
    dx, dy = offsets[direction]
    return x + dx, y + dy


def _encode_enemy_unit_channels(
    buf: np.ndarray, offset: int, hw: int,
    loc_ch: int, facing_ch: int,
    enemy: dict,
    board_width: int, board_height: int,
) -> None:
    """Write location + facing channels for one enemy unit."""
    ex, ey = enemy.get("x", -1), enemy.get("y", -1)
    if not (0 <= ex < board_width and 0 <= ey < board_height):
        return
    buf[offset + loc_ch * hw + ey * board_width + ex] = 1.0
    ef = enemy.get("facing")
    if ef is not None:
        buf[offset + facing_ch * hw + ey * board_width + ex] = 1.0
        for d in [(ef - 1) % 6, ef, (ef + 1) % 6]:
            nx, ny = _hex_neighbor(ex, ey, d)
            if 0 <= nx < board_width and 0 <= ny < board_height:
                buf[offset + facing_ch * hw + ny * board_width + nx] = 0.5


def _encode_per_dest_enemy_channels(
    buf: np.ndarray, offset: int, hw: int,
    ch_base: int,
    enemy: dict,
    hex_dests: dict,
    elev_map: dict,
    legal_moves: list,
    max_dim: int,
    board_width: int, board_height: int,
    opp_index: int = 0,
    board_obj=None,
    elev_scale: float = 10.0,
) -> None:
    """Write 6 per-destination channels for one enemy.

    Channels: distance, elev_adv, LOS, rq, defensive_partial_cover, offensive_partial_cover.
    opp_index: creation-order index into opp_units, used to read per-enemy LOS/cover
    from move["has_los_per_enemy"][opp_index] etc.
    """
    _hdist = board_obj.hex_distance if board_obj is not None else hex_distance
    ex = enemy.get("x", -1)
    ey = enemy.get("y", -1)
    if ex < 0 or ey < 0:
        return
    enemy_elev = elev_map.get((ex, ey), 0)
    enemy_facing = enemy.get("facing")

    for (dx, dy), dest in hex_dests.items():
        if not (0 <= dx < board_width and 0 <= dy < board_height):
            continue
        idx = dy * board_width + dx
        dist = _hdist(dx, dy, ex, ey)

        # distance
        buf[offset + ch_base * hw + idx] = dist / max_dim
        # elevation advantage
        dest_elev = elev_map.get((dx, dy), 0)
        buf[offset + (ch_base + 1) * hw + idx] = (dest_elev - enemy_elev) / elev_scale
        # has LOS — use per-enemy value when available, fall back to OR'd
        any_move_idx = next(iter(dest["facing_options"].values()))
        per_enemy_los = legal_moves[any_move_idx].get("has_los_per_enemy")
        if per_enemy_los is not None and opp_index < len(per_enemy_los):
            los_val = per_enemy_los[opp_index]
        else:
            los_val = legal_moves[any_move_idx].get("has_los", False)
        buf[offset + (ch_base + 2) * hw + idx] = float(los_val)
        # enemy range quality
        buf[offset + (ch_base + 3) * hw + idx] = _norm_rq(range_quality(
            enemy, dist,
            target_x=dx, target_y=dy,
            unit_x=ex, unit_y=ey,
            unit_facing=enemy_facing,
        ))
        # defensive partial cover: enemy shooting at this destination
        def_pc = legal_moves[any_move_idx].get("defensive_partial_cover_per_enemy")
        if def_pc is not None and opp_index < len(def_pc):
            buf[offset + (ch_base + 4) * hw + idx] = float(def_pc[opp_index])
        # offensive partial cover: RL shooting from this destination at enemy
        off_pc = legal_moves[any_move_idx].get("offensive_partial_cover_per_enemy")
        if off_pc is not None and opp_index < len(off_pc):
            buf[offset + (ch_base + 5) * hw + idx] = float(off_pc[opp_index])


def _encode_board_channels(
    buf: np.ndarray,
    offset: int,
    board_hexes: list,
    board_width: int,
    board_height: int,
    rl_unit: dict | None = None,
    enemy_units: list[dict] | None = None,
    legal_moves: list | None = None,
    walk_mp: int = 0,
    jump_mode: str = "heuristic",
    board_obj=None,
    elev_scale: float = 10.0,
) -> None:
    """Write board channel floats into buf[offset:].

    Channel layout (channel-major, row-major within each channel):
      buf[offset + c * H * W + y * W + x]

    Static terrain (7 channels):
      0: elevation / elev_scale (10.0, or board max when elevation_scale="board_max")
      1: woods cover (Light=0.5, Heavy=1.0)
      2: rough terrain (1.0 at rough hexes)
      3: water depth (depth / 3.0)
      4: bridge presence (1.0 at intact bridge hexes)
      5: building height (bldg_elev / 15.0)
      6: road presence (1.0)
    RL unit (2 channels):
      7: self location (1.0 at unit hex)
      8: self facing (1.0 at unit hex, 0.5 at front-arc neighbors)
    Enemy units (2 channels per enemy, MAX_OPPONENTS enemies):
      9: enemy_1 location
      10: enemy_1 facing
      11: enemy_2 location
      12: enemy_2 facing
    Per-destination — RL features (3 channels):
      13: reachable mask
      14: mp_used / 20.0
      15: terrain cover / 2.0
    Per-destination — enemy_1 relative (6 channels):
      16: distance to enemy_1
      17: elevation advantage vs enemy_1
      18: has LOS to enemy_1
      19: enemy_1 range quality
      20: defensive partial cover from enemy_1 (enemy→dest, harder for them to hit RL)
      21: offensive partial cover vs enemy_1 (dest→enemy, harder for RL to hit them)
    Per-destination — enemy_2 relative (6 channels):
      22: distance to enemy_2
      23: elevation advantage vs enemy_2
      24: has LOS to enemy_2
      25: enemy_2 range quality
      26: defensive partial cover from enemy_2
      27: offensive partial cover vs enemy_2
    Per-destination — RL firing (1 channel):
      28: best RL range quality (vs closest enemy, across facings)
    Dynamic terrain (1 channel):
      29: rubble presence (1.0 at collapsed-building hexes)
    Per-destination — fall risk (1 channel):
      30: fall risk (1.0 - success_probability; 0=safe, 1=certain fall)
    Jump channels (only when jump_mode="action", 3 channels):
      31: jump reachable mask (1.0 at jump-reachable hexes)
      32: jump MP used / 20.0
      33: jump heat cost (max(3, dist) / 20.0)
    """
    if enemy_units is None:
        enemy_units = []
    hw = board_height * board_width

    _hdist = board_obj.hex_distance if board_obj is not None else hex_distance

    # Channels 0-4: static terrain
    elev_map: dict[tuple[int, int], float] = {}
    for h in board_hexes:
        hx, hy = h.get("x", -1), h.get("y", -1)
        if 0 <= hx < board_width and 0 <= hy < board_height:
            idx = hy * board_width + hx
            elev = h.get("elevation", 0)
            elev_map[(hx, hy)] = elev
            buf[offset + idx] = elev / elev_scale               # Ch 0
            terrain = h.get("terrain", "")
            if "Heavy Woods" in terrain:
                buf[offset + hw + idx] = 1.0                     # Ch 1
            elif "Light Woods" in terrain:
                buf[offset + hw + idx] = 0.5                     # Ch 1
            if "Rough" in terrain:
                buf[offset + 2 * hw + idx] = 1.0                # Ch 2
            if "Water" in terrain:
                depth = h.get("depth", 1)
                buf[offset + 3 * hw + idx] = depth / 3.0        # Ch 3
            if h.get("bridge"):
                buf[offset + 4 * hw + idx] = 1.0                # Ch 4
            if "Building" in terrain:
                bldg_h = h.get("bldg_elev", 0)
                buf[offset + 5 * hw + idx] = bldg_h / 15.0      # Ch 5
            if "Road" in terrain:
                buf[offset + 6 * hw + idx] = 1.0                # Ch 6
            if "Rubble" in terrain:
                buf[offset + _CH_RUBBLE * hw + idx] = 1.0       # Ch 29

    # Ch 7-8: RL unit location + facing
    if rl_unit is not None:
        rx, ry = rl_unit.get("x", -1), rl_unit.get("y", -1)
        if 0 <= rx < board_width and 0 <= ry < board_height:
            buf[offset + 7 * hw + ry * board_width + rx] = 1.0  # Ch 7
            buf[offset + 8 * hw + ry * board_width + rx] = 1.0  # Ch 8
            facing = rl_unit.get("facing", 0)
            for d in [(facing - 1) % 6, facing, (facing + 1) % 6]:
                nx, ny = _hex_neighbor(rx, ry, d)
                if 0 <= nx < board_width and 0 <= ny < board_height:
                    buf[offset + 8 * hw + ny * board_width + nx] = 0.5

    # Ch 9-12: enemy unit location + facing (2 channels per enemy)
    for i in range(MAX_OPPONENTS):
        if i < len(enemy_units):
            eu = enemy_units[i]
            if not eu.get("destroyed", False):
                _encode_enemy_unit_channels(
                    buf, offset, hw,
                    loc_ch=9 + i * 2, facing_ch=10 + i * 2,
                    enemy=eu, board_width=board_width, board_height=board_height,
                )

    max_dim = board_width + board_height

    # Ch 13-28: per-destination features
    if legal_moves:
        destinations, _ = _group_moves_by_destination(legal_moves, walk_mp)
        hex_dests: dict[tuple[int, int], dict] = {}
        for dest in destinations:
            key = (dest["dest_x"], dest["dest_y"])
            if key not in hex_dests or dest["mp_used"] < hex_dests[key]["mp_used"]:
                hex_dests[key] = dest

        for (dx, dy), dest in hex_dests.items():
            if not (0 <= dx < board_width and 0 <= dy < board_height):
                continue
            idx = dy * board_width + dx

            # Ch 13: reachable mask
            buf[offset + 13 * hw + idx] = 1.0
            # Ch 14: mp_used
            buf[offset + 14 * hw + idx] = dest["mp_used"] / 20.0
            # Ch 15: terrain cover
            if board_hexes:
                buf[offset + 15 * hw + idx] = cover_value(board_hexes, dx, dy) / 2.0
            # Ch 30: fall risk (1.0 - success_probability)
            sp = dest.get("success_probability", 1.0)
            buf[offset + _CH_FALL_RISK * hw + idx] = 1.0 - sp

        # Per-dest enemy-relative channels (6 per enemy)
        # enemy_units is in entity-ID order; map to creation-order index
        # via entity_id (opp_units[i].entity_id = i + 2)
        for i in range(MAX_OPPONENTS):
            if i < len(enemy_units) and not enemy_units[i].get("destroyed", False):
                opp_idx = enemy_units[i].get("id", i + 2) - 2
                _encode_per_dest_enemy_channels(
                    buf, offset, hw,
                    ch_base=_ENEMY1_CH_BASE + i * _ENEMY_CH_STRIDE,
                    enemy=enemy_units[i],
                    hex_dests=hex_dests,
                    elev_map=elev_map,
                    legal_moves=legal_moves,
                    max_dim=max_dim,
                    board_width=board_width,
                    board_height=board_height,
                    opp_index=opp_idx,
                    board_obj=board_obj,
                    elev_scale=elev_scale,
                )

        # Best RL range quality (vs closest alive enemy, across facings)
        closest = _closest_alive_enemy(enemy_units, rl_unit)
        if closest is not None and rl_unit is not None:
            cex, cey = closest.get("x", -1), closest.get("y", -1)
            if cex >= 0 and cey >= 0:
                for (dx, dy), dest in hex_dests.items():
                    if not (0 <= dx < board_width and 0 <= dy < board_height):
                        continue
                    idx = dy * board_width + dx
                    dist = _hdist(dx, dy, cex, cey)
                    best_rq = -0.5
                    for facing_val in dest["facing_options"]:
                        rq = range_quality(
                            rl_unit, dist,
                            target_x=cex, target_y=cey,
                            unit_x=dx, unit_y=dy,
                            unit_facing=facing_val,
                            board=board_obj,
                        )
                        if rq > best_rq:
                            best_rq = rq
                    buf[offset + _CH_BEST_RL_RQ * hw + idx] = _norm_rq(best_rq)

        # Jump channels (only when jump_mode="action")
        if jump_mode == "action" and legal_moves:
            jb = _CH_JUMP_BASE
            for m in legal_moves:
                if not (m.get("is_jump") or m.get("jumping")):
                    continue
                dx = m.get("dest_x", -1)
                dy = m.get("dest_y", -1)
                if not (0 <= dx < board_width and 0 <= dy < board_height):
                    continue
                idx = dy * board_width + dx
                mp = m.get("mp_used", 0)
                # the heat is that of the hexes jumped (Engine.getJumpHeat of
                # Entity.delta_distance): a jump from prone spends the get-up
                # step's MP on top of them
                dist = m.get("hexes_moved", mp)
                # jump reachable (take first hit per hex)
                if buf[offset + jb * hw + idx] == 0.0:
                    buf[offset + jb * hw + idx] = 1.0
                    buf[offset + (jb + 1) * hw + idx] = mp / 20.0
                    buf[offset + (jb + 2) * hw + idx] = max(3, dist) / 20.0
                elif mp < buf[offset + (jb + 1) * hw + idx] * 20.0:
                    # Keep lowest MP jump to this hex
                    buf[offset + (jb + 1) * hw + idx] = mp / 20.0
                    buf[offset + (jb + 2) * hw + idx] = max(3, dist) / 20.0


# ===========================================================================
# Debug formatting
# ===========================================================================

def format_observation(obs: dict, rl_owner_id: int | None = None, hierarchical: bool = False) -> str:
    """Format a JSON observation dict as a readable multi-line string.

    Args:
        obs: Raw observation dict from the Java bridge.
        rl_owner_id: RL player's owner ID. If None, inferred from active_entity_id.
        hierarchical: If True, group legal moves by destination (hex + walk/run).

    Returns:
        Human-readable multi-line string.
    """
    lines: list[str] = []
    phase = obs.get("phase", "?")
    rnd = obs.get("round", "?")
    active_id = obs.get("active_entity_id", -1)
    terminated = obs.get("terminated", False)
    truncated = obs.get("truncated", False)

    lines.append(f"=== OBSERVATION: Round {rnd}, Phase {phase} ===")

    reward_str = f"{obs.get('reward', 0.0):.4f}"
    rl_first = obs.get("rl_moves_first", False)
    parts = [f"Active Entity: id={active_id}", f"Reward: {reward_str}",
             f"Terminated: {terminated}", f"Truncated: {truncated}"]
    if "rl_moves_first" in obs:
        parts.append(f"RL Moves First: {rl_first}")
    if "auto_wake_count" in obs:
        parts.append(f"Auto-wake: {obs['auto_wake_count']}")
    lines.append(" | ".join(parts))

    # Terminal observation shortcut
    if terminated or truncated:
        outcome = obs.get("game_outcome")
        if outcome:
            lines.append(f"Game Outcome: {outcome}")
        units = obs.get("units", [])
        if not units:
            return "\n".join(lines)

    # Determine RL owner
    if rl_owner_id is None and active_id >= 0:
        units = obs.get("units", [])
        for u in units:
            if u["id"] == active_id:
                rl_owner_id = u["owner"]
                break

    # Board
    board = obs.get("board", {})
    bw = board.get("width", 0)
    bh = board.get("height", 0)
    lines.append("")
    lines.append(f"--- BOARD ({bw} x {bh}) ---")
    hexes = board.get("hexes", [])
    non_zero = [(h["x"], h["y"], h.get("elevation", 0)) for h in hexes
                if h.get("elevation", 0) != 0]
    if non_zero:
        elev_strs = [f"({x},{y})={e}" for x, y, e in non_zero]
        lines.append("Non-zero elevations: " + "  ".join(elev_strs))
    else:
        lines.append("All hexes at elevation 0")

    # Units
    units = obs.get("units", [])
    rl_units = [u for u in units if rl_owner_id is not None and u.get("owner") == rl_owner_id]
    enemy_units = [u for u in units if rl_owner_id is not None and u.get("owner") != rl_owner_id]

    for label, unit_list in [("RL UNIT", rl_units), ("ENEMY UNIT", enemy_units)]:
        for u in unit_list:
            lines.append("")
            chassis = u.get("chassis", "?")
            model = u.get("model", "")
            uid = u.get("id", "?")
            owner = u.get("owner", "?")
            name = f"{chassis} {model}".strip()
            lines.append(f"--- {label}: {name} (id={uid}, owner={owner}) ---")

            # Position and facing
            x, y = u.get("x", -1), u.get("y", -1)
            facing = u.get("facing", 0)
            facing_name = _FACING_NAMES[facing] if 0 <= facing < 6 else str(facing)
            pos_str = f"({x}, {y})" if x >= 0 else "undeployed"
            mp_w, mp_r, mp_j = u.get("mp_walk", 0), u.get("mp_run", 0), u.get("mp_jump", 0)
            heat = u.get("heat", 0)
            lines.append(f"Position: {pos_str} facing {facing_name} | "
                         f"MP: walk={mp_w} run={mp_r} jump={mp_j} | Heat: {heat}")

            # Status flags
            flags = []
            if u.get("prone"):
                flags.append("PRONE")
            if u.get("destroyed"):
                flags.append("DESTROYED")
            if u.get("retreated"):
                flags.append("RETREATED")
            if u.get("deployed"):
                flags.append("deployed")
            else:
                flags.append("not deployed")
            lines.append(f"Status: {', '.join(flags)}")

            # Armor - build location abbreviation map for weapons
            armor_locs = u.get("armor", [])
            loc_abbrs: dict[int, str] = {}
            armor_parts = []
            for loc_idx, loc in enumerate(armor_locs):
                abbr = loc.get("location", f"L{loc_idx}")
                loc_abbrs[loc_idx] = abbr
                a, a_max = loc.get("armor", 0), loc.get("armor_max", 0)
                i, i_max = loc.get("internal", 0), loc.get("internal_max", 0)
                destroyed = a <= 0 and i <= 0
                part = f"{abbr} {a}/{a_max}"
                if "rear_armor" in loc:
                    ra, ra_max = loc["rear_armor"], loc.get("rear_armor_max", 0)
                    part += f"({ra}/{ra_max}r)"
                if loc.get("internal_max", 0) > 0:
                    part += f" is={i}/{i_max}"
                if destroyed:
                    part += " [DEST]"
                armor_parts.append(part)
            lines.append("Armor: " + "  ".join(armor_parts))

            # Weapons
            weapons = u.get("weapons", [])
            if weapons:
                wpn_strs = []
                for w in weapons:
                    wname = w.get("name", "?")
                    wloc = w.get("location", -1)
                    loc_name = loc_abbrs.get(wloc, f"L{wloc}")
                    status = "DEST" if w.get("destroyed") else "ok"
                    dmg = w.get("damage", 0)
                    sr = w.get("short_range", 0)
                    mr = w.get("medium_range", 0)
                    lr = w.get("long_range", 0)
                    wpn_strs.append(f"{wname} [{loc_name}, {status}, dmg={dmg}, r={sr}/{mr}/{lr}]")
                lines.append("Weapons: " + " | ".join(wpn_strs))
            else:
                lines.append("Weapons: none")

    # Legal moves
    moves = obs.get("legal_moves", [])
    lines.append("")
    if not moves:
        lines.append("--- LEGAL MOVES (0) ---")
    elif hierarchical and moves and "mp_used" in moves[0]:
        _format_moves_hierarchical(lines, moves, rl_owner_id, obs.get("units", []))
    else:
        _format_moves_flat(lines, moves)

    return "\n".join(lines)


def _format_moves_flat(lines: list[str], moves: list) -> None:
    """Format legal moves as a flat list (original format)."""
    is_deployment = "elevation" in moves[0] and "mp_used" not in moves[0]

    if is_deployment:
        lines.append(f"--- DEPLOYMENT MOVES ({len(moves)} total) ---")
        for m in moves[:5]:
            idx = m.get("index", "?")
            dx, dy = m.get("dest_x", "?"), m.get("dest_y", "?")
            f = m.get("facing", 0)
            fn = _FACING_NAMES[f] if 0 <= f < 6 else str(f)
            elev = m.get("elevation", 0)
            lines.append(f"  #{idx}: ({dx},{dy}) facing {fn}, elev={elev}")
        if len(moves) > 5:
            lines.append(f"  ... and {len(moves) - 5} more")
    else:
        mp_vals = [m.get("mp_used", 0) for m in moves]
        xs = [m["dest_x"] for m in moves if m.get("dest_x", -1) >= 0]
        ys = [m["dest_y"] for m in moves if m.get("dest_y", -1) >= 0]
        n_jumping = sum(1 for m in moves if m.get("jumping"))
        n_prone = sum(1 for m in moves if m.get("prone"))

        mp_lo, mp_hi = min(mp_vals), max(mp_vals)
        summary_parts = [f"MP range: {mp_lo}-{mp_hi}"]
        if xs:
            summary_parts.append(f"Dest x=[{min(xs)}..{max(xs)}], y=[{min(ys)}..{max(ys)}]")
        if n_jumping:
            summary_parts.append(f"Jumping: {n_jumping}")
        if n_prone:
            summary_parts.append(f"Prone: {n_prone}")

        lines.append(f"--- LEGAL MOVES ({len(moves)} total) ---")
        lines.append(" | ".join(summary_parts))

        sample_indices: list[int] = [0]
        for si in [1, 2]:
            if si < len(moves) and si not in sample_indices:
                sample_indices.append(si)
        mid = len(moves) // 2
        if mid not in sample_indices and mid < len(moves):
            sample_indices.append(mid)
        closest_idx = None
        closest_dist = float("inf")
        for i, m in enumerate(moves):
            d = m.get("java_dist_to_enemy", -1)
            if d >= 0 and d < closest_dist:
                closest_dist = d
                closest_idx = i
        if closest_idx is not None and closest_idx not in sample_indices:
            sample_indices.append(closest_idx)

        lines.append("Sample moves:")
        for i in sample_indices:
            m = moves[i]
            idx = m.get("index", i)
            dx, dy = m.get("dest_x", -1), m.get("dest_y", -1)
            f = m.get("facing", 0)
            fn = _FACING_NAMES[f] if 0 <= f < 6 else str(f)
            mp = m.get("mp_used", 0)
            tags = []
            if m.get("jumping"):
                tags.append("jumping")
            if m.get("prone"):
                tags.append("prone")
            d = m.get("java_dist_to_enemy", -1)
            if i == closest_idx and d >= 0:
                tags.append(f"closest to enemy, dist={d:.1f}")
            tag_str = f"  [{', '.join(tags)}]" if tags else ""
            lines.append(f"  #{idx}: ({dx},{dy}) facing {fn}, {mp} MP{tag_str}")


def _format_moves_hierarchical(lines: list[str], moves: list, rl_owner_id, units: list) -> None:
    """Format legal moves grouped by destination (hex + walk/run)."""
    # Get walk_mp from RL unit
    walk_mp = 0
    for u in units:
        if u.get("owner") == rl_owner_id:
            walk_mp = u.get("mp_walk", 0)
            break

    destinations, _ = _group_moves_by_destination(moves, walk_mp)

    # Count walk vs run destinations
    n_walk = sum(1 for d in destinations if d["mp_used"] <= walk_mp)
    n_run = len(destinations) - n_walk

    lines.append(f"--- DESTINATIONS ({len(destinations)} from {len(moves)} moves, "
                 f"{n_walk} walk + {n_run} run) ---")

    # Show all destinations (usually 60-80, manageable)
    max_show = 15
    for i, dest in enumerate(destinations[:max_show]):
        x, y = dest["dest_x"], dest["dest_y"]
        mp = dest["mp_used"]
        speed = "run" if mp > walk_mp else "walk"
        facings = dest["facing_options"]
        facing_strs = [_FACING_NAMES[f] for f in sorted(facings.keys())]
        lines.append(
            f"  dest {i:>3d}: ({x:>2d},{y:>2d}) {speed:<4s} {mp:>2d}MP "
            f"facings=[{', '.join(facing_strs)}]"
        )
    if len(destinations) > max_show:
        lines.append(f"  ... and {len(destinations) - max_show} more destinations")
