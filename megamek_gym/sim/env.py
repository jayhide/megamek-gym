"""Gymnasium environment wrapping the Python MegaMek simulator.

Drop-in replacement for MegaMekEnv (Java bridge) — same observation and
action spaces, same reward computation.
"""

from __future__ import annotations

import hashlib
import random as _random
from typing import NamedTuple

import gymnasium
import numpy as np

from megamek_gym.config import MegaMekConfig, drop_retired_keys
from megamek_gym.observation import (
    MAX_OPPONENTS,
    board_channels_for_jump_mode,
    contact_channel_base,
    flatten_observation_spatial,
    compute_obs_size_spatial,
    identify_rl_owner,
    write_contact_plane,
    write_pred_reply_block,
)
from megamek_gym.reward import CompositeReward, build_composite_reward, round_in_contact
from megamek_gym.sim.board import Board
from megamek_gym.sim import obs_los
from megamek_gym.sim.game import Game

# Minimum PSR advantage required to prefer jump over ground for the same
# (hex, facing).  Jump replaces ground when: jump_prob - ground_prob >= threshold.
_PSR_JUMP_THRESHOLD = 0.25


# ---------------------------------------------------------------------------
# Spatial action codec (pure functions)
#
# The CNN action space is MultiDiscrete[n_hexes, (2,) 6, (n_targets)].  These
# functions map between that space and the flat legal-move list the sim
# executes.  They carry no env state so they can be applied to many Game
# snapshots at once (search rollouts); the env methods below are thin
# wrappers that also cache the lookup on the instance.
# ---------------------------------------------------------------------------

def build_hex_move_lookup(legal_moves: list, walk_mp: int, jump_mode: str) -> dict[tuple, int]:
    """Map (x, y, facing[, mode]) -> index into ``legal_moves``.

    jump_mode="action": 4-tuple keys with mode 0=ground, 1=jump.  Within
    ground, walk beats run/sprint; for jump, the first (shortest) jump wins.

    jump_mode="heuristic": 3-tuple keys.  Ground is preferred unless a jump
    to the same (hex, facing) is at least ``_PSR_JUMP_THRESHOLD`` safer.
    """
    lookup: dict[tuple, int] = {}
    if jump_mode == "action":
        for i, m in enumerate(legal_moves):
            dx, dy, f = m.get("dest_x", -1), m.get("dest_y", -1), m.get("facing", 0)
            is_jump = m.get("is_jump", False)
            mode = 1 if is_jump else 0
            key = (dx, dy, f, mode)
            if mode == 0:
                is_sprint = m.get("is_sprint", False)
                is_run = not is_sprint and m.get("mp_used", 0) > walk_mp
                if key not in lookup:
                    lookup[key] = i
                elif not (is_sprint or is_run):
                    lookup[key] = i  # walk replaces run/sprint
            else:
                if key not in lookup:
                    lookup[key] = i
        return lookup

    jump_keys: set[tuple[int, int, int]] = set()
    for i, m in enumerate(legal_moves):
        dx, dy, f = m.get("dest_x", -1), m.get("dest_y", -1), m.get("facing", 0)
        is_jump = m.get("is_jump", False)
        key = (dx, dy, f)
        if is_jump:
            if key not in lookup:
                lookup[key] = i
                jump_keys.add(key)
            elif key not in jump_keys:
                # Ground already stored — replace only if jump is much safer
                ground_prob = legal_moves[lookup[key]].get("success_probability", 1.0)
                jump_prob = m.get("success_probability", 1.0)
                if jump_prob - ground_prob >= _PSR_JUMP_THRESHOLD:
                    lookup[key] = i
                    jump_keys.add(key)
        else:
            is_sprint = m.get("is_sprint", False)
            is_run = not is_sprint and m.get("mp_used", 0) > walk_mp
            if key not in lookup:
                lookup[key] = i
            elif key in jump_keys:
                # Jump stored — only replace if ground is safe enough
                jump_prob = legal_moves[lookup[key]].get("success_probability", 1.0)
                ground_prob = m.get("success_probability", 1.0)
                if jump_prob - ground_prob < _PSR_JUMP_THRESHOLD:
                    lookup[key] = i
                    jump_keys.discard(key)
            elif not (is_sprint or is_run):
                lookup[key] = i  # walk replaces run/sprint
    return lookup


def spatial_action_masks(lookup: dict, board_width: int, board_height: int,
                         jump_mode: str) -> dict[str, np.ndarray]:
    """Build dest/facing(/mode) masks indexed by flat hex position."""
    n_hexes = board_height * board_width
    dest_mask = np.zeros(n_hexes, dtype=bool)
    if jump_mode == "action":
        mode_mask = np.zeros((n_hexes, 2), dtype=bool)
        facing_mask = np.zeros((n_hexes, 2, 6), dtype=bool)
        for key in lookup:
            hx, hy, f, mode = key
            if 0 <= hx < board_width and 0 <= hy < board_height and 0 <= f < 6:
                flat_idx = hy * board_width + hx
                dest_mask[flat_idx] = True
                mode_mask[flat_idx, mode] = True
                facing_mask[flat_idx, mode, f] = True
        return {"dest_mask": dest_mask, "mode_mask": mode_mask, "facing_mask": facing_mask}

    facing_mask = np.zeros((n_hexes, 6), dtype=bool)
    for key in lookup:
        hx, hy, f = key
        if 0 <= hx < board_width and 0 <= hy < board_height and 0 <= f < 6:
            flat_idx = hy * board_width + hx
            dest_mask[flat_idx] = True
            facing_mask[flat_idx, f] = True
    return {"dest_mask": dest_mask, "facing_mask": facing_mask}


def spatial_target_mask(lookup: dict, game: Game, board_width: int,
                        n_hexes: int, n_targets: int) -> np.ndarray:
    """Per-hex fire-target mask, shape (n_hexes, n_targets).

    Slot 0 (no_fire) is always valid at reachable hexes; slot k+1 is valid
    when opponent k is alive and has LOS from that hex (the observation's
    line, ``Game.obs_los_table``; under ``obs_los_rule`` the rule's line of
    the hex's representative move, ``obs_los``).  On a
    decision before the opponents move (``game.rl_moves_first``) a mobile
    opponent's line at the firing phase is not known yet: its slot is valid
    at every reachable hex, and the firing phase's own line-of-sight gate
    decides (an immobile opponent keeps the line from where it stands).
    """
    mask = np.zeros((n_hexes, n_targets), dtype=bool)
    reachable_hexes = {(key[0], key[1]) for key in lookup}
    reps = (obs_los.hex_representatives(game._cached_rl_moves, game.rl_unit.walk_mp)
            if game.obs_los_rule else None)
    for (hx, hy) in reachable_hexes:
        flat_idx = hy * board_width + hx
        mask[flat_idx, 0] = True
        for i, opp in enumerate(game.opp_units):
            if i >= MAX_OPPONENTS:
                break
            if opp.destroyed:
                continue
            if game.rl_moves_first and not opp.immobile:
                los = True
            elif reps is not None:
                # the rule's line (obs_los) of the move the hex's LOS channel reads
                los = reps[(hx, hy)]["has_los_per_enemy"][i]
            else:
                los = game.obs_los_table.has_los(hx, hy, opp.x, opp.y)
            if los:
                mask[flat_idx, i + 1] = True
    return mask


def resolve_spatial_move(lookup: dict, hex_idx: int, facing_idx: int, board_width: int,
                         jump_mode: str, mode_idx: int | None = None) -> int:
    """Map a spatial (hex, facing[, mode]) action to a flat move index.

    Falls back to the other mode, then any facing at that hex, then move 0
    (stand still) when the exact key is not legal.
    """
    if not lookup:
        return 0
    hx = hex_idx % board_width
    hy = hex_idx // board_width

    if jump_mode == "action" and mode_idx is not None:
        move_idx = lookup.get((hx, hy, facing_idx, mode_idx))
        if move_idx is not None:
            return move_idx
        other_mode = 1 - mode_idx
        move_idx = lookup.get((hx, hy, facing_idx, other_mode))
        if move_idx is not None:
            return move_idx
        for f in range(6):
            for m in (mode_idx, other_mode):
                move_idx = lookup.get((hx, hy, f, m))
                if move_idx is not None:
                    return move_idx
    else:
        move_idx = lookup.get((hx, hy, facing_idx))
        if move_idx is not None:
            return move_idx
        for f in range(6):
            move_idx = lookup.get((hx, hy, f))
            if move_idx is not None:
                return move_idx
    return 0


def decode_spatial_action(action, jump_mode: str, agent_firing: bool
                          ) -> tuple[int, int | None, int, int | None]:
    """Split a spatial action into (hex_idx, mode_idx, facing_idx, fire_target).

    Layout: [hex, (mode if jump_mode="action"), facing, (target if agent_firing)].
    """
    i = 0
    hex_idx = int(action[i]); i += 1
    if jump_mode == "action":
        mode_idx: int | None = int(action[i]); i += 1
    else:
        mode_idx = None
    facing_idx = int(action[i]); i += 1
    fire_target = int(action[i]) if agent_firing else None
    return hex_idx, mode_idx, facing_idx, fire_target


class EncodedState(NamedTuple):
    """A Game observation encoded for the spatial agent, plus its action lookup."""
    obs: np.ndarray
    masks: dict[str, np.ndarray]
    lookup: dict[tuple, int]


class MegaMekSimEnv(gymnasium.Env):
    """Pure-Python MegaMek simulator environment.

    Same interface as MegaMekEnv but runs entirely in Python —
    no JVM, no TCP, no subprocess overhead.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        config: MegaMekConfig | None = None,
        *,
        # Backwards-compatible kwargs for direct usage (tests, bench_sim)
        rl_unit: str = "Trebuchet TBT-5S",
        opponent_unit: str = "Trebuchet TBT-5S",
        rl_fixed_coords: tuple[int, int] = (14, 1),
        opponent_fixed_coords: tuple[int, int] = (1, 15),
        max_game_rounds: int = 40,
        board_width: int = 16,
        board_height: int = 17,
        **kwargs,
    ) -> None:
        super().__init__()
        # A config.RETIRED_KEYS keyword is dropped (or refused when it selected
        # a removed mode), as in a YAML; any other is not a parameter here
        unknown = drop_retired_keys(kwargs)
        if unknown:
            raise TypeError(f"MegaMekSimEnv got unexpected keyword arguments: {sorted(unknown)}")

        if config is not None:
            # Config-based construction (from train_ppo.py)
            self.config = config
            self.board_width = config.resolved_board_width
            self.board_height = config.resolved_board_height

            # Load board from .board file or embedded data
            board = self._load_board(config)

            # opponent_unit is normalized to list by config.__post_init__
            opp_units = config.opponent_unit
            opp_coords = config.opponent_fixed_coords
            # Default start positions derived from board dimensions
            bw = self.board_width
            bh = self.board_height
            default_starts = [
                (1, bh - 2 - 2 * i) for i in range(4)
            ]
            opp_starts = []
            for i in range(len(opp_units)):
                coord = opp_coords[i] if i < len(opp_coords) else None
                opp_starts.append(coord or default_starts[i % len(default_starts)])

            self._game = Game(
                rl_unit_name=config.rl_unit,
                opponent_unit_names=opp_units,
                rl_start=config.rl_fixed_coords or (bw - 2, 1),
                opp_starts=opp_starts,
                max_rounds=config.max_game_rounds,
                board=board,
                allow_sprint=config.allow_sprint,
                opponent_move_epsilon=getattr(config, "opponent_move_epsilon", 0.0),
                opponent_move_top_k=getattr(config, "opponent_move_top_k", 0),
                rl_physical=getattr(config, "rl_physical", "none"),
            )
        else:
            # Backwards-compatible kwargs construction
            self.config = None
            self.board_width = board_width
            self.board_height = board_height

            self._game = Game(
                rl_unit_name=rl_unit,
                opponent_unit_names=opponent_unit,
                rl_start=rl_fixed_coords,
                opp_starts=opponent_fixed_coords,
                max_rounds=max_game_rounds,
            )

        # The observation's line of sight / cover at the firing rule's heights
        # (sim/obs_los.py); off = the standing table
        self._game.obs_los_rule = bool(getattr(config, "obs_los_rule", False))
        # ... and on a divided line Java's side (T-023); off = either side's cover
        self._game.obs_divided_java = bool(getattr(config, "obs_divided_java", False))

        # Random deployment settings
        self._randomize_start = config.randomize_start if config is not None else False
        self._swap_start_sides = config.swap_start_sides if config is not None else False
        self._deploy_axis = config.deploy_axis if config is not None else "ns"
        self._deploy_rng = _random.Random()
        if self._randomize_start:
            from megamek_gym.sim.deploy import deployment_zones
            templates = {u.template.name: u.template
                         for u in [self._game.rl_unit] + list(self._game.opp_units)}
            # The opponent's zones are the RL unit's minus, per strip, the start
            # hexes from which the sim's Princess never comes to the fight
            # (measured per board and opponent unit, sim/deploy.py; a no-op
            # where nothing is listed).  The RL unit deploys anywhere in
            # _zone_a / _zone_b.
            self._exclude_passive = bool(config is None or config.exclude_passive_opponent_starts)
            zones = deployment_zones(
                self._game.board, self.board_width, self.board_height, self._deploy_axis,
                templates.values(), config.board if config is not None else "",
                [o.template.name for o in self._game.opp_units], self._exclude_passive)
            self._zone_a, self._zone_b = zones["rl"]
            self._opp_zone_a, self._opp_zone_b = zones["opp"]

        # Elevation feature divisor: fixed 10, or the board's max elevation
        self._elev_scale = 10.0
        if config is not None and config.elevation_scale == "board_max":
            board = self._game.board
            self._elev_scale = float(max(
                1, max(board.elevation(x, y) for x in range(board.width)
                       for y in range(board.height))
            ))

        # Jump mode
        self._jump_mode = config.jump_mode if config is not None else "heuristic"
        self._princess_reply = bool(getattr(config, "princess_reply_channels", False)) if config is not None else False
        self._reply_ghost = bool(getattr(config, "princess_reply_ghost", False)) if config is not None else False
        self._enemy_reach = bool(getattr(config, "enemy_reach_channels", False)) if config is not None else False
        self._pred_reply_path = str(getattr(config, "predicted_reply_channels", "") or "") if config is not None else ""
        self._pred_mode = str(getattr(config, "predicted_reply_mode", "argmax")) if config is not None else "argmax"
        self._pred_top_k = int(getattr(config, "predicted_reply_top_k", 5)) if config is not None else 5
        self._pred_conf = bool(self._pred_reply_path) and self._pred_mode == "conf"
        self._pred_oracle_hex = bool(getattr(config, "predicted_reply_oracle_hex", False)) if config is not None else False
        # Dose of predictor accuracy (predicted_reply_correct_prob): per decision,
        # the oracle-hex block with this probability.  Own RNG so the game's dice
        # stream is not consumed.
        self._pred_correct_prob = float(getattr(config, "predicted_reply_correct_prob", 0.0)) if config is not None else 0.0
        self._pred_correct_rng = _random.Random(0)
        # Eval-only ablation of the block (predicted_reply_ablate; sim/pred_reply.py
        # ablate_pred_replies). "none" = the block as computed.
        self._pred_ablate = str(getattr(config, "predicted_reply_ablate", "none")) if config is not None else "none"
        self._pred_ablate_kind = str(getattr(config, "predicted_reply_ablate_kind", "flat")) if config is not None else "flat"
        _planes = getattr(config, "predicted_reply_ablate_planes", None) if config is not None else None
        self._pred_ablate_planes = tuple(_planes) if _planes is not None else (0, 1, 2, 3)
        # Eval-only ablation of the Princess-reply (oracle) block (princess_reply_ablate;
        # the same sim/pred_reply.py ablate_pred_replies on the oracle's entries).
        self._reply_ablate = str(getattr(config, "princess_reply_ablate", "none")) if config is not None else "none"
        self._reply_ablate_kind = str(getattr(config, "princess_reply_ablate_kind", "flat")) if config is not None else "flat"
        _rplanes = getattr(config, "princess_reply_ablate_planes", None) if config is not None else None
        self._reply_ablate_planes = tuple(_rplanes) if _rplanes is not None else (0, 1, 2, 3)
        # The same block without a predictor (known_reply_channels; sim/pred_reply.py
        # compute_known_replies): fill on pending decisions, optional class plane.
        self._known_reply = bool(getattr(config, "known_reply_channels", False)) if config is not None else False
        self._known_fill = str(getattr(config, "known_reply_fill", "zero")) if config is not None else "zero"
        self._known_flag = bool(getattr(config, "known_reply_flag", False)) if config is not None else False
        self._predictor = None
        if self._pred_reply_path:
            from megamek_gym.sim.pred_reply import ReplyPredictor
            self._predictor = ReplyPredictor(
                self._pred_reply_path, self.board_height, self.board_width,
                expected_channels=board_channels_for_jump_mode(
                    self._jump_mode, self._princess_reply, self._enemy_reach),
                jump_mode=self._jump_mode,
                expected_sha256=getattr(config, "predicted_reply_channels_sha256", "") or "")
        # Predicted enemy hex per destination of the last observation, and the
        # prediction-vs-actual outcome of the last step (info pred_reply_*).
        self._pred_hex_by_dest: dict = {}
        self._pred_reply_hit: int = 0
        self._pred_reply_valid: int = 0

        # Agent-controlled firing
        self._agent_firing = (
            config.firing_mode == "agent_target" if config is not None else False
        )
        self._n_fire_targets = MAX_OPPONENTS + 1  # 0=no_fire, 1..N=opponents

        # Observation and action spaces (the spatial CNN layout)
        # the reply block after the reach block: the predictor's, or the known-hex one
        self._reply_block = bool(self._predictor) or self._known_reply
        self._reply_block_conf = self._pred_conf or (self._known_reply and self._known_flag)
        # Contact counter (contact_counter_channel, D-030): consecutive played
        # rounds that ended out of contact (reward.round_in_contact on the
        # round's reward view, by no_contact_def), an input plane and the
        # count the no-contact grace period charges on.  Off = not tracked.
        self._contact_counter = bool(getattr(config, "contact_counter_channel", False)) if config is not None else False
        self._contact_def = str(getattr(config, "no_contact_def", "los")) if config is not None else "los"
        self._no_contact_rounds: int = 0
        # Unit-state and destination-move blocks (D-010 / D-011): rules facts,
        # computed from the observation's unit records and the (hex, facing) lookup
        self._unit_state = bool(getattr(config, "unit_state_channels", False)) if config is not None else False
        self._dest_move = bool(getattr(config, "dest_move_channels", False)) if config is not None else False
        # Water leg-cover plane (T-683): per destination, the RL unit standing in depth-1 water
        self._water_cover = bool(getattr(config, "water_cover_channel", False)) if config is not None else False
        # the contact plane's channel when blocks follow it (None: it is the last plane)
        self._contact_ch = (contact_channel_base(self._jump_mode, self._princess_reply, self._enemy_reach,
                                                 self._reply_block, self._reply_block_conf)
                            if (self._unit_state or self._dest_move or self._water_cover) else None)
        obs_size = compute_obs_size_spatial(
            self.board_width, self.board_height, jump_mode=self._jump_mode,
            princess_reply=self._princess_reply, enemy_reach=self._enemy_reach,
            predicted_reply=self._reply_block, pred_reply_conf=self._reply_block_conf,
            contact_counter=self._contact_counter,
            unit_state=self._unit_state, dest_move=self._dest_move,
            water_cover=self._water_cover,
        )
        n_hexes = self.board_height * self.board_width
        dims = [n_hexes]
        if self._jump_mode == "action":
            dims.append(2)  # mode: 0=ground, 1=jump
        dims.append(6)  # facing
        if self._agent_firing:
            dims.append(self._n_fire_targets)
        self.action_space = gymnasium.spaces.MultiDiscrete(dims)
        self.observation_space = gymnasium.spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_size,), dtype=np.float32
        )

        # Reward function
        self._reward_fn = build_composite_reward(config)

        # State
        self._rl_owner: int = -1
        self._prev_obs: dict = {}
        self._curr_obs: dict = {}
        self._last_raw_obs: dict | None = None
        self._n_legal_moves: int = 0
        # heuristic: (x,y,facing)->move_idx; action: (x,y,facing,mode)->move_idx
        self._hex_move_lookup: dict[tuple, int] = {}
        # Auxiliary enemy-position target for the step just taken (see
        # _enemy_firing_hex): flat hex index of the enemy at the firing
        # phase, and whether it is a valid prediction target.
        self._aux_target: int = -1
        self._aux_valid: int = 0

    # Class-level board cache: avoids re-parsing the same .board file
    # when multiple envs are created in one process.
    _board_cache: dict[str, Board] = {}

    @classmethod
    def _load_board(cls, config: MegaMekConfig) -> Board:
        """Load a Board from the .board file specified by config, or fall back to embedded."""
        cache_key = config.board
        if cache_key in cls._board_cache:
            return cls._board_cache[cache_key]

        from pathlib import Path
        board_path = Path(config.megamek_dir) / "megamek" / "data" / "boards" / (config.board + ".board")
        if board_path.exists():
            board = Board.from_file(board_path)
        else:
            # Fallback: extract board name after last '/' and try embedded
            board_name = config.board.rsplit("/", 1)[-1] if "/" in config.board else config.board
            # Strip dimension prefix like "16x17 " if present
            import re
            m = re.match(r"\d+x\d+\s+(.+)", board_name)
            if m:
                board_name = m.group(1)
            board = Board.from_embedded(board_name)

        cls._board_cache[cache_key] = board
        return board

    @property
    def reward_fn(self) -> CompositeReward:
        return self._reward_fn

    def deploy_zone_summary(self) -> dict | None:
        """The deployment zones this env draws from, for run / eval records
        (``deploy.zone_summary``); None without ``randomize_start``."""
        if not self._randomize_start:
            return None
        from megamek_gym.sim.deploy import zone_summary
        return zone_summary({"rl": (self._zone_a, self._zone_b),
                             "opp": (self._opp_zone_a, self._opp_zone_b)},
                            self._deploy_axis, self._exclude_passive)

    @classmethod
    def zone_summary_for_config(cls, config: MegaMekConfig) -> dict | None:
        """``deploy_zone_summary`` of the env *config* would build, without building it
        (run records; ``board_pool`` gives one summary per board)."""
        import dataclasses
        from megamek_gym.sim.deploy import deployment_zones, zone_summary
        from megamek_gym.sim.unit import UNIT_TEMPLATES
        if config.backend != "sim" or not config.randomize_start:
            return None
        names = [config.rl_unit] + list(config.opponent_unit)
        templates = {n: UNIT_TEMPLATES[n] for n in names}
        out = {}
        for board_name in (config.board_pool or [config.board]):
            cfg = dataclasses.replace(config, board=board_name, board_pool=None)
            zones = deployment_zones(
                cls._load_board(cfg), cfg.resolved_board_width, cfg.resolved_board_height,
                cfg.deploy_axis, templates.values(), board_name, list(cfg.opponent_unit),
                bool(cfg.exclude_passive_opponent_starts))
            out[board_name] = zone_summary(zones, cfg.deploy_axis, cfg.exclude_passive_opponent_starts)
        return out

    def set_shaping_scale(self, scale: float) -> None:
        """Scale every non-WinLoss reward weight (trainer-driven shaping anneal)."""
        self._reward_fn.set_shaping_scale(scale)

    def set_no_contact_scale(self, scale: float) -> None:
        """Scale the no-contact cost's weight alone (trainer-driven fade,
        ``no_contact_fade_start`` / ``_end``)."""
        self._reward_fn.set_component_scale("NoContactCostReward", scale)

    def seed_streams(self, seed: int) -> None:
        """Seed every RNG this env owns, each its own stream derived from
        *seed*: the game's dice (``Game.rng``, which also draws the
        ``opponent_move_epsilon`` picks), the deployment stream (start hexes,
        side swap) and the ``predicted_reply_correct_prob`` dose stream.

        Later resets without a seed continue the streams.  The trainer's
        workers call it once at construction (``train_ppo.env_stream_seed``);
        ``reset(seed=...)`` (eval.py) seeds the streams its own way and is
        unchanged.
        """
        def derived(name: str) -> int:
            digest = hashlib.blake2b(repr((int(seed), name)).encode(), digest_size=8).digest()
            return int.from_bytes(digest, "big")
        self._game.rng = _random.Random(derived("game"))
        self._deploy_rng.seed(derived("deploy"))
        self._pred_correct_rng.seed(derived("pred_correct"))

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._game.rng.seed(seed)
            self._deploy_rng.seed(seed)
            self._pred_correct_rng.seed(seed + 7919)

        # Pick random deployment positions if enabled
        rl_start = None
        opp_start = None
        if self._randomize_start:
            zone_rl, zone_opp = self._zone_a, self._opp_zone_b
            if self._swap_start_sides and self._deploy_rng.random() < 0.5:
                zone_rl, zone_opp = self._zone_b, self._opp_zone_a
            rl_start = self._deploy_rng.choice(zone_rl)
            # Pick distinct positions for each opponent
            n_opp = len(self._game.opp_units)
            opp_start = self._deploy_rng.sample(zone_opp, min(n_opp, len(zone_opp)))

        obs_dict = self._game.reset(seed=seed, rl_start=rl_start, opp_starts=opp_start)
        self._last_raw_obs = obs_dict

        self._rl_owner = identify_rl_owner(
            obs_dict, obs_dict["active_entity_id"]
        )
        self._reward_fn.reset()
        self._reward_fn.set_rl_owner(self._rl_owner)

        # Rewards compare end-of-round states (_reward_view).  The first step's
        # "previous" state is the deployment, before any opponent move.
        self._prev_obs = {}
        self._curr_obs = self._reward_view(obs_dict)
        self._no_contact_rounds = 0
        self._aux_target, self._aux_valid = -1, 0
        self._pred_reply_hit, self._pred_reply_valid = 0, 0

        flat_obs = self._flatten(obs_dict)
        info = self._build_info(obs_dict)

        return flat_obs, info

    def step(self, action):
        # Decode the spatial action.  Layout depends on jump_mode:
        #   heuristic: [hex_idx, facing_idx, (fire_target)]
        #   action:    [hex_idx, mode_idx, facing_idx, (fire_target)]
        dest_idx, mode_idx, facing_idx, fire_target = decode_spatial_action(
            action, self._jump_mode, self._agent_firing)

        # Map the action to a flat move index using the cached
        # legal moves from the observation the agent saw
        move_idx = self._resolve_action(dest_idx, facing_idx, mode_idx=mode_idx)
        pred_hex = self._pred_hex_by_dest.get(divmod(int(dest_idx), self.board_width)[::-1])

        # Execute game step (uses game's cached legal moves internally)
        self._prev_obs = self._curr_obs
        rl_moved_first = self._game.rl_moves_first
        played_round = self._game.round
        obs_dict = self._game.step(move_idx, fire_target=fire_target)
        reward_obs = self._reward_view(obs_dict)
        self._curr_obs = reward_obs
        self._last_raw_obs = obs_dict
        self._aux_target, self._aux_valid = self._enemy_firing_hex(rl_moved_first, played_round)
        # Predicted-reply diagnostic: did the predictor name the hex the enemy
        # actually took in reply to the destination the agent chose?
        self._pred_reply_valid = int(bool(self._aux_valid) and pred_hex is not None)
        self._pred_reply_hit = int(self._pred_reply_valid and pred_hex == self._aux_target)

        terminated = obs_dict.get("terminated", False)
        truncated = obs_dict.get("truncated", False)

        if self._contact_counter:
            # the round just played, by the reward's own contact rule; a
            # game-ending step leaves the count (nothing is charged there)
            if not (terminated or truncated):
                self._no_contact_rounds = (
                    0 if round_in_contact(reward_obs, self._rl_owner, self._contact_def)
                    else self._no_contact_rounds + 1)
            reward_obs = {**reward_obs, "no_contact_rounds": self._no_contact_rounds}
            self._curr_obs = reward_obs

        # Compute reward
        reward = self._reward_fn.compute(self._prev_obs, reward_obs, terminated,
                                         board=self._game.board)

        flat_obs = self._flatten(obs_dict)
        info = self._build_info(obs_dict)

        return flat_obs, reward, terminated, truncated, info

    @staticmethod
    def _reward_view(obs_dict: dict) -> dict:
        """The observation as the reward functions should see it: the state at
        the end of the round just played.

        When the opponents move first in the next round they have already
        moved in the observation ``Game.step`` returns (``Game._open_round``);
        its ``round_end`` holds the units and ``has_los_current`` from before
        that move.  Paying a step for consecutive end-of-round states keeps
        every reward component on the round the action was taken in: cover /
        LOS against the enemy the RL unit was actually exposed to, and damage
        a unit takes while moving (a fall) in the step of its own round.  A
        terminal observation's units are the state the game ended in; its
        ``round_end`` holds only the line of sight (``has_los_current`` /
        ``_per_enemy``) for the reward, the observation's own fields staying
        False (``Game._build_terminal_observation``).
        """
        round_end = obs_dict.get("round_end")
        if round_end is None:
            return obs_dict
        return {**obs_dict, **round_end}

    def _enemy_firing_hex(self, rl_moved_first: bool, played_round: int) -> tuple[int, int]:
        """(flat hex index, valid) of the first enemy's position at the firing
        phase of the step just executed — the supervised target of the
        auxiliary enemy-position head (``aux_enemy_coef``).

        Valid only when the RL unit moved first this round (otherwise the
        enemy had already moved and its hex was in the observation) and the
        enemy is still in the game when the movement phase ends.  Since T-012
        that includes a round in which the RL unit was destroyed in its own
        move: the enemy still moves (with no enemy left, on the sim's stub of
        Princess's no-enemy movement, docs/TODO.md T-840) and its hex is the
        target.  The hex is where its move of ``played_round`` ended, read
        from the round log: after ``Game.step`` the unit itself may already
        have moved again, for the next round.  The target is whatever the
        opponent actually did, so it is opponent-agnostic.
        """
        if not rl_moved_first:
            return -1, 0
        entry = next((e for e in reversed(self._game.round_log[-2:])
                      if e["round"] == played_round), None)
        if entry is None or not entry.get("opp_movements"):
            return -1, 0
        # Everything from the round-log entry of the played round: the unit's
        # current state may already belong to the next round (an opening move
        # that kills it does not invalidate where it stood at this firing phase).
        # Every logged round was played to its END and has its four phase
        # snapshots (T-012), the first enemy second in each.
        o = entry["phase_snapshots"]["post_movement"][1]
        if o.get("destroyed") or not o.get("deployed", True):
            return -1, 0
        x, y = o["x"], o["y"]
        if x < 0 or y < 0:
            return -1, 0
        return y * self.board_width + x, 1

    def _resolve_action(self, dest_idx: int, facing_idx: int, *, mode_idx: int | None = None) -> int:
        """Map a spatial (hex, facing[, mode]) action to a flat move index."""
        return self._resolve_action_spatial(dest_idx, facing_idx, mode_idx=mode_idx)

    def _resolve_action_spatial(self, hex_idx: int, facing_idx: int, *, mode_idx: int | None = None) -> int:
        """Map spatial (hex_index, facing, [mode]) action to a flat move index."""
        return resolve_spatial_move(self._hex_move_lookup, hex_idx, facing_idx,
                                    self.board_width, self._jump_mode, mode_idx=mode_idx)

    def _flatten(self, obs_dict: dict) -> np.ndarray:
        """Flatten observation dict to fixed-size array."""
        legal_moves = obs_dict.get("legal_moves", [])
        self._n_legal_moves = len(legal_moves)
        return self._flatten_spatial(obs_dict, legal_moves)

    def _flatten_spatial(self, obs_dict: dict, legal_moves: list) -> np.ndarray:
        """Flatten for spatial CNN mode."""
        self._hex_move_lookup = build_hex_move_lookup(
            legal_moves, self._game.rl_unit.walk_mp, self._jump_mode)
        obs, self._pred_hex_by_dest = self._spatial_obs(self._game, obs_dict, legal_moves,
                                                        self._no_contact_rounds,
                                                        lookup=self._hex_move_lookup)
        return obs

    def _spatial_obs(self, game: Game, obs_dict: dict, legal_moves: list,
                     contact_rounds: int = 0, lookup: dict | None = None) -> tuple[np.ndarray, dict]:
        """The spatial observation of ``game`` plus, with the predicted-reply
        channels on, the predictor's enemy hex per destination (empty when the
        enemy's hex was known).  Reads the game only; *contact_rounds* is the
        contact counter the plane carries under ``contact_counter_channel``;
        *lookup* the decision's (hex, facing) -> move map, which the
        destination-move block reads (built here when None)."""
        enemy_moves = None
        if (self._dest_move or self._water_cover) and lookup is None:
            lookup = build_hex_move_lookup(legal_moves, game.rl_unit.walk_mp, self._jump_mode)
        if self._enemy_reach or self._predictor is not None or self._known_reply:
            from megamek_gym.sim.pred_reply import enemy_legal_moves
            enemy_moves = enemy_legal_moves(game)
        obs = flatten_observation_spatial(
            obs_dict,
            self._rl_owner,
            board_width=self.board_width,
            board_height=self.board_height,
            legal_moves=legal_moves,
            jump_mode=self._jump_mode,
            board_obj=game.board,
            max_game_rounds=game.max_rounds,
            elev_scale=self._elev_scale,
            princess_reply=self._princess_reply,
            reply_features=self._reply_features(game, legal_moves),
            enemy_reach=self._enemy_reach,
            reach_features=self._reach_features(game, legal_moves, enemy_moves),
            predicted_reply=self._reply_block,
            pred_reply_conf=self._reply_block_conf,
            contact_counter=self._contact_counter,
            unit_state=self._unit_state,
            dest_move=self._dest_move,
            dest_move_lookup=lookup if self._dest_move else None,
            water_cover=self._water_cover,
            water_cover_hexes=(obs_los.water_cover_hexes(game, legal_moves, lookup)
                               if self._water_cover else None),
        )
        if self._contact_counter:
            write_contact_plane(obs, self.board_width, self.board_height, contact_rounds,
                                channel=self._contact_ch)
        pred_hex: dict = {}
        if self._known_reply:
            from megamek_gym.sim.pred_reply import compute_known_replies
            feats = compute_known_replies(game, legal_moves, self._known_fill, self._known_flag,
                                          enemy_moves=enemy_moves)
            if feats:
                write_pred_reply_block(obs, self.board_width, self.board_height, self._jump_mode,
                                       self._princess_reply, self._enemy_reach, feats)
        if self._predictor is not None:
            # The block is last, so obs's prefix is the predictor's input layout.
            if self._pred_oracle_hex or (self._pred_correct_prob > 0
                                         and self._pred_correct_rng.random() < self._pred_correct_prob):
                # Diagnostic: a perfect predictor (Princess's reply hex, ghosted
                # facing / movement) — the block compute_pred_replies would write
                # if the head named her hex for every destination.
                from megamek_gym.sim.reply import predict_replies
                feats = predict_replies(game, legal_moves, ghost=True)
                pred_hex = {k: r.y * self.board_width + r.x for k, r in feats.items() if r.predicted}
            else:
                from megamek_gym.sim.pred_reply import compute_pred_replies
                feats, pred_hex = compute_pred_replies(game, legal_moves, self._predictor, obs,
                                                      enemy_moves=enemy_moves, mode=self._pred_mode,
                                                      top_k=self._pred_top_k)
                if self._pred_ablate != "none":
                    from megamek_gym.sim.pred_reply import ablate_pred_replies
                    feats, _ = ablate_pred_replies(feats, self._pred_ablate, self._pred_ablate_kind,
                                                   self._pred_ablate_planes, game, legal_moves,
                                                   self._predictor, obs)
            if feats:
                write_pred_reply_block(obs, self.board_width, self.board_height, self._jump_mode,
                                       self._princess_reply, self._enemy_reach, feats)
        return obs, pred_hex

    def _reply_features(self, game: Game, legal_moves: list) -> dict | None:
        """Princess-reply per-destination features (None unless enabled)."""
        if not self._princess_reply:
            return None
        from megamek_gym.sim.reply import predict_replies
        feats = predict_replies(game, legal_moves, ghost=self._reply_ghost)
        if self._reply_ablate != "none":
            # eval-only princess_reply_ablate: the entries' class is the oracle's
            # own (Reply.predicted: Princess's reply computed); "stay" = the
            # planes with the enemy at its current hex (no predictor needed)
            from megamek_gym.sim.pred_reply import ablate_pred_replies
            feats, _ = ablate_pred_replies(feats, self._reply_ablate, self._reply_ablate_kind,
                                           self._reply_ablate_planes, game, legal_moves)
        return feats

    def _reach_features(self, game: Game, legal_moves: list, enemy_moves: list | None = None):
        """Enemy reachable-set block (None unless enabled)."""
        if not self._enemy_reach:
            return None
        from megamek_gym.sim.reach import compute_reach
        return compute_reach(game, legal_moves, enemy_moves=enemy_moves)

    def action_masks(self) -> dict:
        """Return the spatial action masks."""
        return self._action_masks_spatial()

    def _action_masks_spatial(self) -> dict:
        """Return spatial action masks indexed by hex position."""
        return self._spatial_masks_for(self._hex_move_lookup, self._game)

    def _spatial_masks_for(self, lookup: dict, game: Game) -> dict:
        masks = spatial_action_masks(lookup, self.board_width, self.board_height,
                                     self._jump_mode)
        if self._agent_firing:
            n_hexes = self.board_height * self.board_width
            masks["target_mask"] = spatial_target_mask(
                lookup, game, self.board_width, n_hexes, self._n_fire_targets)
        return masks

    def encode_game(self, game: Game, obs_dict: dict) -> EncodedState:
        """Encode any Game's observation for the spatial agent, without touching env state.

        Reads only config-derived fields (board dims, jump mode, elevation
        scale, firing mode); never reads or writes ``self._game``,
        ``self._hex_move_lookup`` or the reward function.  Used by search
        rollouts that hold many Game snapshots at once.
        """
        legal_moves = obs_dict.get("legal_moves", [])
        lookup = build_hex_move_lookup(legal_moves, game.rl_unit.walk_mp, self._jump_mode)
        # The contact counter is env state, not game state: a search clone sees
        # the live decision's count (rollouts do not advance it; TODO.md T-706)
        obs, _ = self._spatial_obs(game, obs_dict, legal_moves, self._no_contact_rounds, lookup=lookup)
        return EncodedState(obs=obs, masks=self._spatial_masks_for(lookup, game), lookup=lookup)

    def move_index_for(self, lookup: dict, action) -> tuple[int, int | None]:
        """(flat move index, fire_target) for a spatial action under ``lookup``."""
        hex_idx, mode_idx, facing_idx, fire_target = decode_spatial_action(
            action, self._jump_mode, self._agent_firing)
        move_idx = resolve_spatial_move(lookup, hex_idx, facing_idx, self.board_width,
                                        self._jump_mode, mode_idx=mode_idx)
        return move_idx, fire_target

    def _build_info(self, obs_dict: dict) -> dict:
        """Build info dict (vector-safe types only for AsyncVectorEnv).

        Matches MegaMekEnv._build_info output shape so train_ppo.py works
        with both backends.
        """
        terminated = obs_dict.get("terminated", False)
        truncated = obs_dict.get("truncated", False)
        game_round = obs_dict.get("round", 0)

        game_outcome = 0
        if terminated or truncated:
            outcome_str = obs_dict.get("game_outcome", "UNKNOWN")
            game_outcome = {"WIN": 1, "LOSS": -1, "DRAW": 0}.get(outcome_str, 0)

        n_dest = len({(key[0], key[1]) for key in self._hex_move_lookup})

        return {
            "action_mask": self.action_masks(),
            "round": game_round,
            "phase": obs_dict.get("phase", "MOVEMENT"),
            "n_legal_moves": self._n_legal_moves,
            "n_destinations": n_dest,
            "game_outcome": game_outcome,
            "game_rounds": game_round,
            "java_crash": 0,
            "early_termination": 0,
            "auto_wake_count": 0,
            # Enemy hex at the firing phase of the step just taken (flat index,
            # -1 when not a valid target) — see _enemy_firing_hex.
            "aux_target": self._aux_target,
            "aux_valid": self._aux_valid,
            # Predicted-reply channels: whether the predictor's enemy hex for the
            # chosen destination matched the enemy's actual hex (valid on the
            # same steps as aux_target) — see megamek_gym/sim/pred_reply.py.
            "pred_reply_hit": self._pred_reply_hit,
            "pred_reply_valid": self._pred_reply_valid,
            # Per-component episodic return so far (weighted); at episode end
            # this is the full decomposition of the episodic return.
            "reward_components": dict(self._reward_fn.episode_totals),
        }
