"""MegaMek environment configuration."""

from __future__ import annotations

import dataclasses
import re
import warnings
from pathlib import Path

import yaml


def parse_board_dimensions(board_name: str) -> tuple[int, int] | None:
    """Extract WxH from board name like 'Map Set 6/16x17 BattleForce 2'."""
    match = re.search(r"(\d+)x(\d+)", board_name)
    if match:
        return int(match.group(1)), int(match.group(2))
    return None


# Fields whose default changed the behaviour of runs saved before the field existed:
# the value a saved config without the key (MegaMekConfig.from_saved) gets.
LEGACY_DEFAULTS: dict = {
    "exclude_passive_opponent_starts": False,   # added 2026-11-25 (default on)
    "rl_physical": "none",                      # added 2026-12-03 (default off): a run saved
                                                # before it never kicked or punched
    "obs_los_rule": False,                      # added 2026-12-06 (default off): a run saved
                                                # before it saw the standing table
    "predicted_reply_ablate": "none",           # added 2026-12-07 (eval-only diagnostic, off)
    "princess_reply_ablate": "none",            # added 2026-12-09 (eval-only diagnostic, off)
    "known_reply_channels": False,              # added 2026-12-08 (default off)
    "no_contact_cost": 0.0,                     # added 2026-12-09 (default off): a run saved
                                                # before it paid nothing out of contact
    "no_contact_grace": 0,                      # added 2026-12-17 (D-030, default off)
    "contact_counter_channel": False,           # added 2026-12-17 (D-030, default off)
    "no_contact_fade_start": 1.0,               # added 2026-12-17 (D-030, default off)
    "no_contact_fade_end": 1.0,                 # added 2026-12-17 (D-030, default off)
    "unit_state_channels": False,               # added 2026-12-17 (D-010 / D-011, default off)
    "dest_move_channels": False,                # added 2026-12-17 (D-010, default off)
    "obs_divided_java": False,                  # added 2026-12-17 (T-023, default ON): a run saved
                                                # before it saw either side's cover on divided lines
    "water_cover_channel": False,               # added 2026-12-17 (T-683, default off)
}


# Named in the refusals of a removed training mode.
MLP_REMOVAL = ("removed on 2026-12-06 with the flat agent "
               "(docs/architecture-trim-assessment.md, batches 2-3)")


def _retired_use_cnn(value, data: dict) -> str | None:
    """``use_cnn`` (retired 2026-12-06): the CNN observation is the only one
    for ``action_space_type: hierarchical``; ``flat`` (Java env only) never had
    a CNN.  So the key may only say what the action-space type implies."""
    flat = data.get("action_space_type", "hierarchical") == "flat"
    if bool(value) == (not flat):
        return None
    if not value:
        return (f"use_cnn: false selects the hierarchical MLP mode, {MLP_REMOVAL}: a config or "
                f"checkpoint trained in it no longer loads (use_cnn: true is the only mode)")
    return "use_cnn: true requires action_space_type: hierarchical (flat has no CNN observation)"


def _retired_any(value, data: dict) -> str | None:
    """A key no current mode reads at any value (``max_destinations`` shaped
    only the removed MLP observation, whose configs ``use_cnn`` refuses;
    ``cnn_embed_dim`` was never read): dropped whatever it says."""
    return None


# Config keys that are no longer fields, with their rule: a function of the
# value (and the whole dict) returning None when the key may be dropped
# (its value is one the current code reproduces) or the refusal message.
# Applied by MegaMekConfig.from_dict / load / from_saved before construction,
# so checked-in YAMLs and checkpoint configs that still name a key keep
# loading, and one trained in a removed mode refuses instead of silently
# loading on the CNN layout.
RETIRED_KEYS: dict = {
    "use_cnn": _retired_use_cnn,          # 2026-12-06: the CNN is the only hierarchical observation
    "max_destinations": _retired_any,     # 2026-12-06: read only by the removed MLP observation
    "cnn_embed_dim": _retired_any,        # 2026-12-06: never read by any code
}


def drop_retired_keys(data: dict) -> dict:
    """A copy of *data* without the ``RETIRED_KEYS``; raises ``ValueError``
    (naming the removal) when one of them carries a value that selected a
    removed mode."""
    out = dict(data)
    for key, rule in RETIRED_KEYS.items():
        if key in out:
            msg = rule(out[key], data)
            if msg is not None:
                raise ValueError(msg)
            del out[key]
    return out


@dataclasses.dataclass
class MegaMekConfig:
    """Configuration for a MegaMek RL environment instance."""

    backend: str = "sim"              # "java" or "sim"
    megamek_dir: str = "../megamek"
    rl_unit: str = "Trebuchet TBT-5S"
    opponent_unit: str | list[str] = "Trebuchet TBT-5S"
    num_opponents: int = 1
    max_bv_ratio: float = 1.5         # warn when the stronger side's total Battle Value exceeds
                                       # the weaker side's by more than this factor (0 disables).
                                       # BV per sim unit lives in megamek_gym.sim.unit.UNIT_BV.
    board: str = "Map Set 6/16x17 BattleForce 2"
    board_width: int | None = None
    board_height: int | None = None
    board_pool: list[str] | None = None  # sim training only: multi-board training. Env i of the vector env
                                       # plays board_pool[i % len(board_pool)] for the whole run (per-env
                                       # assignment; see board_for_env), so each rollout mixes the boards in
                                       # equal step shares. Every board must have the dimensions of `board`
                                       # (the envs share one observation shape). `board` stays the board that
                                       # eval.py / tools use when no --config is given. None = single board.
    rl_port: int = 9999
    env_index: int = 0
    java_timeout_minutes: int = 10
    connection_retries: int = 60
    connection_retry_delay: float = 1.0
    max_legal_moves: int = 400
    max_rotating_round_saves: int = 0
    paranoid_autosave: bool = False
    save_budget_mb: int = 1000
    rl_starting_pos: int = 2
    opponent_starting_pos: int | list[int] = 6
    rl_deployment: bool = False
    firing_strategy: str = "princess"
    step_timeout_seconds: int = 30
    max_game_rounds: int = 50
    perf_log: bool = False
    opponent_type: str = "princess"
    force_gc: bool = False
    mem_log: int = 0
    # Java backend only: the RL client wakes its copy of a knocked-out pilot
    # (RLBotClient.java:715). Off by default since 2026-12-17 (user decision 2026-12-16, follow Java; T-361);
    # kept for a possible mode in which AI-run mechs play without pilot mechanics
    # (docs/java-bridge.md "Unconscious pilot")
    auto_wake_pilot: bool = False
    force_unconscious_on_turn: int = 0
    rl_fixed_coords: tuple[int, int] | None = None
    opponent_fixed_coords: tuple[int, int] | list[tuple[int, int]] | None = None
    enable_game_reports: bool = False
    # Java backend only: Princess's caches checked during path ranking (megamek
    # RLGameRunner arg validateCaches; LosLookupTable.validate), AssertionError on a
    # mismatch. Same game with it on or off. The smoke tests switch it on.
    validate_caches: bool = False
    scripted_rolls_path: str = ""
    rng_seed: int = -1
    # Java backend only: the Princess opponent follows MegaMek's Forced Withdrawal rule
    # (a crippled unit holds fire, walks off the board and concedes; she also holds fire
    # against a crippled enemy until it attacks her). Upstream default is on; off here
    # because the sim's Princess never withdraws (docs/sim-status.md "Forced withdrawal").
    forced_withdrawal: bool = False
    # Training hyperparameters (used by train_ppo.py)
    exp_name: str = "megamek-ppo"
    seed: int | None = None
    cuda: bool = True
    num_envs: int = 8
    stagger_delay: float = 3.0
    total_timesteps: int = 500_000
    num_steps: int = 256
    num_minibatches: int = 4
    update_epochs: int = 4
    learning_rate: float = 3e-4
    anneal_lr: bool = True
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    clip_vloss: bool = False
    ent_coef: float = 0.05
    ent_coef_end: float | None = None  # entropy coefficient at the end of training: linear anneal from
                                       # ent_coef (train_ppo.ent_coef_at); None = constant ent_coef (D-015,
                                       # docs/experiments/2026-12-15-ent-coef-anneal.md)
    ent_anneal_start: float = 0.0      # with ent_coef_end: fraction of training at which the anneal starts
                                       # (ent_coef until then); in [0, 1)
    vf_coef: float = 0.25
    max_grad_norm: float = 0.5
    target_kl: float = 0.03
    hidden_size: int = 512
    save_interval: int = 50
    action_space_type: str = "hierarchical"  # "hierarchical" = the spatial CNN observation and
                                       # MultiDiscrete[n_hexes, 6] action (every training run);
                                       # "flat" = Java env only: one Discrete index into the legal-move
                                       # list (the validation collector's mode; no agent trains on it)
    randomize_start: bool = False      # randomize deployment hex within starting zone each game
    swap_start_sides: bool = False     # randomly swap which side RL and opponent start on
    deploy_axis: str = "ns"             # "ns" (north/south) or "ew" (east/west) deployment zones
    # Sim, with randomize_start: leave out of the opponent's deployment zone the start
    # hexes from which Java's Princess is shown to park, out of the fight (City (Downtown);
    # measured per unit and strip, megamek_gym/sim/passive_opponent_starts.json; sim/deploy.py).
    # Default since 2026-11-25; false restores the zones every earlier run trained on.
    # A config saved before the key existed (an old checkpoint's) loads with false
    # (from_saved / LEGACY_DEFAULTS), so it is evaluated on the zones it trained on.
    exclude_passive_opponent_starts: bool = True
    reward_mode: str = "actual"        # "actual" (HP deltas) or "expected" (P(hit)*damage)
    draw_penalty: float = 0.5          # WinLossReward penalty for draws/truncation (0.0 = no penalty),
                                       # as a fraction of win_loss_scale
    win_loss_scale: float = 1.0        # WinLossReward scale (win=+s, loss=-s, draw=-draw_penalty*s);
                                       # raise to make the terminal outcome outvote dense shaping
    potential_shaping: bool = False    # convert positional holding rewards (RangeAdvantage, Cover)
                                       # to potential-based shaping gamma*phi(s')-phi(s) (Ng et al. 1999)
    cover_requires_los: bool = True    # CoverReward pays only while an enemy has line of sight to the RL
                                       # unit; false = paid every round in woods, seen or not (farmable
                                       # in a standoff: 2026-11-16 Downtown draw-cause entry; the recipe
                                       # before 2026-11-17). Sim only: the Java observation has no
                                       # has_los_current, so the Java backend always pays every round.
    time_cost: float = 0.0             # per-decision (= per game round) cost subtracted from the reward on
                                       # every step (0 = off); removes the per-step incentive to prolong games
    no_contact_cost: float = 0.0       # sim only: cost per step whose round ended without contact with any
                                       # live enemy (reward.NoContactCostReward; 0 = off, adds no component).
                                       # Never charged on the step that ends the game; no exemptions.
                                       # Opt-in ablation switch (docs/no-contact-cost-design.md)
    no_contact_def: str = "los"        # what counts as contact: "los" = has_los_current (the observation's
                                       # own line of sight, option A1); "los_range" = line of sight to an
                                       # enemy within the longer of the two units' longest usable weapon
                                       # range (A2)
    no_contact_anneal: bool = False    # whether shaping_anneal_start decays the no-contact cost with the
                                       # shaping weights (default: never annealed, as the WinLoss term)
    no_contact_grace: int = 0          # B2 grace period: the first k consecutive rounds out of contact are
                                       # free, round k + 1 of the spell on is charged (0 = every round, B1).
                                       # Needs no_contact_cost > 0 and contact_counter_channel (the counter
                                       # the charge depends on is then an input: the reward stays a function
                                       # of what the agent observes). D-030
    contact_counter_channel: bool = False  # sim only: one more board plane, last of all: the number of
                                       # consecutive played rounds that ended out of contact (by
                                       # no_contact_def; 0 after a round in contact, 0 at the start),
                                       # min(n, 10) / 10 on every hex. Observation layout change (a new
                                       # checkpoint shape); False = no plane, no counter. D-030
    no_contact_fade_start: float = 1.0  # the no-contact cost's own schedule: its weight is multiplied by 1
    no_contact_fade_end: float = 1.0   # until fade_start (fraction of total_timesteps), linearly down to 0 at
                                       # fade_end, 0 after; the other shaping terms are untouched (unlike
                                       # no_contact_anneal). 1.0 / 1.0 = off. Needs no_contact_cost > 0. D-030
    shaping_anneal_start: float = 1.0  # fraction of total_timesteps at which every non-WinLoss reward weight
                                       # (shaping + time_cost) starts a linear decay to 0 at the end of
                                       # training (1.0 = never anneal, 0.5 = anneal over the last half)
    allow_sprint: bool = False         # TacOps sprint: 2x walk MP, +3 heat, no firing
    rl_physical: str = "none"          # sim only: the RL unit's kick / punch in the physical phase.
                                       # "none" = it never attacks physically (as the Java bridge);
                                       # "princess" = it declares Princess's own choice for it
                                       # (melee.select_best_physical), declared with hers in initiative
                                       # order: a baseline / comparison arm only, never the recipe
                                       # (user decision 2026-12-03). Game.rl_physical_phase /
                                       # rl_physical_policy are the sim API under it.
    firing_mode: str = "heuristic"     # "heuristic" (closest enemy) or "agent_target" (agent picks target)
    jump_mode: str = "heuristic"       # "heuristic" (auto-pick walk/jump per hex) or "action" (model picks mode)
    princess_reply_channels: bool = False  # sim + CNN + 1v1 only: add 4 per-destination channels with the
                                       # enemy's predicted position at firing time (Princess's reply to each
                                       # destination when the RL unit moves first) — distance, LOS, expected
                                       # damage both ways. See megamek_gym/sim/reply.py.
    princess_reply_ghost: bool = False  # diagnostic variant of princess_reply_channels: Princess's reply hex,
                                       # but the enemy's facing / movement state there guessed the way the
                                       # predicted-reply block does (toward the candidate, cheapest move)
                                       # instead of taken from her path. Needs princess_reply_channels.
    obs_los_rule: bool = False         # sim only: every line-of-sight / cover value of the observation (per-move
                                       # LOS and cover channels, has_los_current, the reach / reply blocks' LOS
                                       # planes, the agent-target fire mask) is the firing rule's
                                       # (firing.unit_los) for the units at their heights in the state the
                                       # move leaves them in (prone, in water, on a deck) instead of the
                                       # standing table; same shape. CoverReward's LOS gate follows. See
                                       # megamek_gym/sim/obs_los.py. False = the table (bit-identical).
    obs_divided_java: bool = True      # sim: on a divided line (it runs between two hexes) the observation's
                                       # line of sight and partial cover take the side Java takes, its woods
                                       # with its cover (LosEffects.losDivided, as fire already does:
                                       # los.JavaSideLos, Game.obs_los_table), in every reader (per-move LOS /
                                       # cover, has_los_current and the CoverReward gate, reach / reply / known-
                                       # reply LOS planes, agent-target mask; with obs_los_rule too). False =
                                       # either side's cover (the table; LEGACY_DEFAULTS for older checkpoints).
                                       # Rules and Princess never read it. T-023
    enemy_reach_channels: bool = False  # sim + CNN + 1v1 only: add 5 channels with the enemy's reachable set
                                       # at firing time (a rules fact, valid against any opponent): reachable
                                       # mask + per destination min / max range, LOS fraction, min range with
                                       # LOS. See megamek_gym/sim/reach.py.
    predicted_reply_channels: str = ""  # sim + CNN + 1v1 only, needs enemy_reach_channels: path to a checkpoint
                                       # trained with aux_enemy_coef > 0 (and the same reach-on layout). Adds
                                       # 4 channels with the reply oracle's planes — distance, LOS, expected
                                       # damage both ways at the firing phase — computed from that frozen
                                       # head's predicted enemy hex per destination instead of Princess's
                                       # actual reply. Opponent-agnostic (the predictor learned from play).
                                       # See megamek_gym/sim/pred_reply.py. "" = off.
    known_reply_channels: bool = False  # sim + CNN + 1v1 only, needs enemy_reach_channels; not with
                                       # predicted_reply_channels / princess_reply_channels: the predicted-reply
                                       # block's planes (distance, LOS, expected damage both ways at the firing
                                       # phase, same position and width) WITHOUT a predictor. On decisions where
                                       # the enemy's firing hex is known (the RL unit moves second, or the enemy
                                       # cannot move): the planes at its actual hex (= the predicted-reply
                                       # block there); on pending ones (it moves after the RL unit) the
                                       # known_reply_fill. Rules facts only, opponent-agnostic. See
                                       # sim/pred_reply.py compute_known_replies, docs/experiments/
                                       # 2026-12-08-known-reply.md. False = off.
    unit_state_channels: bool = False  # sim only: 15 more board planes after every other block (each fact a
                                       # constant plane): per unit slot (RL, enemy 1, enemy 2) the damage
                                       # share of its usable weapons that is out of ammunition, pilot hits / 6
                                       # and immobile (shut down or pilot unconscious); per enemy slot its move
                                       # this round when it moved before the RL unit (done, target movement
                                       # modifier / 6, attacker movement modifier / 4). Rules facts, any
                                       # opponent. Observation layout change. False = no planes. D-010 / D-011
    dest_move_channels: bool = False   # sim only: 3 more board planes, last of all: per destination hex the
                                       # best case over its facings (of the moves the (hex, facing) lookup
                                       # executes, the one with the largest target movement modifier): its
                                       # target movement modifier / 6, attacker movement modifier / 4 (walk 1,
                                       # run 2, jump 3, sprint 4) and fall risk. Observation layout change.
                                       # False = off. D-010
    water_cover_channel: bool = False  # sim only: 1 more board plane, last of all: per destination hex 1.0
                                       # when the move there leaves the RL unit standing on the bottom of
                                       # depth-1 water (Java PartialCover.isInPartialWater: its legs are
                                       # covered from every weapon attack, any attacker position or height).
                                       # Observation layout change. False = no plane. T-683
    known_reply_fill: str = "zero"     # pending decisions: "zero" = nothing (the block all zero: known-only);
                                       # "stay" = the planes with the enemy at its current hex, facing, no
                                       # movement (the consequence if it does not move). Needs known_reply_channels
    known_reply_flag: bool = False     # a fifth plane: 1.0 at every destination hex when the enemy's hex is
                                       # known, 0.0 on pending decisions (the "conf" layout's width). Needs
                                       # known_reply_channels
    predicted_reply_channels_sha256: str = ""  # sha256 the predicted_reply_channels checkpoint must have; the
                                       # predictor checks it at load and refuses a mismatch. Written by
                                       # train_queue.py into a chained entry's config copy (the immutable
                                       # copy of the parent's checkpoint it trains from). "" = not checked.
    predicted_reply_mode: str = "argmax"  # how the predicted-reply block uses the predictor's distribution over
                                       # enemy hexes: "argmax" = the four planes at its most likely hex;
                                       # "expect" = the planes' expectation over its predicted_reply_top_k
                                       # most likely hexes (weights below 1 % dropped, renormalised);
                                       # "conf" = the argmax planes plus a fifth channel with the top-1
                                       # probability (1.0 when the enemy's hex is known). Ignored unless
                                       # predicted_reply_channels is set. See docs/experiments/
                                       # 2026-11-11-pred-reply-distribution.md.
    predicted_reply_top_k: int = 5     # predicted_reply_mode "expect": hexes the planes are averaged over
    predicted_reply_oracle_hex: bool = False  # diagnostic (eval configs): the predicted-reply block takes the
                                       # enemy hex from Princess's actual reply instead of the predictor (a
                                       # perfect predictor; facing / movement still guessed). Opponent-specific
                                       # oracle, never a training default. Needs predicted_reply_channels and
                                       # predicted_reply_mode "argmax".
    predicted_reply_correct_prob: float = 0.0  # diagnostic (eval configs): per decision, with this probability the
                                       # predicted-reply block is the oracle-hex block (as
                                       # predicted_reply_oracle_hex) instead of the predictor's — a dose of
                                       # predictor accuracy between the predictor (0) and a perfect one (1).
                                       # Drawn from its own RNG (seeded at reset), not the game's. Same
                                       # requirements; never a training default. See docs/experiments/
                                       # 2026-11-20-predictor-accuracy.md.
    predicted_reply_ablate: str = "none"  # diagnostic (eval configs only; train_ppo.py refuses it): ablate the
                                       # predicted-reply block on "predicted" decisions (the predictor
                                       # consulted: RL moves first, enemy can move), "known" ones (the enemy's
                                       # hex known) or "all"; "none" = off (bit-identical). See
                                       # sim/pred_reply.py ablate_pred_replies, docs/experiments/
                                       # 2026-12-07-pred-ablate.md.
    predicted_reply_ablate_kind: str = "flat"  # "flat" (a plane's mean over the observation's destinations),
                                       # "zero", or "stay" (predicted decisions only: the planes with the enemy
                                       # at its current hex, a predictor-free block)
    predicted_reply_ablate_planes: list[int] | None = None  # planes ablated (None = all four):
                                       # 0 distance, 1 LOS, 2 expected damage enemy -> RL, 3 RL -> enemy
    princess_reply_ablate: str = "none"  # diagnostic (eval configs only; train_ppo.py refuses it): the same
                                       # ablation on the princess_reply_channels (oracle) block, by the
                                       # block's own class: "predicted" decisions (Princess's reply computed:
                                       # RL moves first, enemy can move), "known" ones, "all"; "none" = off
                                       # (bit-identical). See docs/experiments/2026-12-09-oracle-ablate.md.
    princess_reply_ablate_kind: str = "flat"  # "flat", "zero" or "stay" (predicted decisions only: the
                                       # planes with the enemy at its current hex, facing, no movement =
                                       # the known_reply_channels "stay" fill)
    princess_reply_ablate_planes: list[int] | None = None  # planes ablated (None = all four), as above
    aux_enemy_coef: float = 0.0        # sim + CNN + 1v1 only: weight of the auxiliary enemy-position loss.
                                       # > 0 adds a head (agent.EnemyHexHead) that predicts, from the per-hex
                                       # encoder features at the chosen destination, which hex the enemy
                                       # occupies at the firing phase; supervised on what actually happened
                                       # (env info aux_target), only on rounds where the RL unit moved first.
                                       # Opponent-agnostic: the target is whatever the opponent did. 0 = off.
    opponent_move_epsilon: float = 0.0  # sim only, robustness probe: probability per opponent move that Princess
                                       # picks uniformly among her `opponent_move_top_k` best-scored moves (0 = all
                                       # legal moves) instead of her best. Drawn from the game RNG (seeded evals stay
                                       # reproducible). The reply channels keep predicting the deterministic reply,
                                       # so with epsilon > 0 they are wrong whenever the random pick fires — a test
                                       # of how much a policy leans on an opponent-specific oracle. Never a training
                                       # default; see the Project Goal in CLAUDE.md.
    opponent_move_top_k: int = 0
    normalize_obs: bool = False        # ablation only: re-add NormalizeObservation running whitening on top of
                                       # observation.py's fixed scaling. Checkpoints from such runs are not
                                       # resumable (obs_rms is no longer saved/restored).
    elevation_scale: str = "fixed"     # elevation feature divisor: "fixed" (/10) or "board_max"
                                       # (/max elevation of the board, so elevation spans the full [0, 1])

    def __post_init__(self):
        # YAML deserializes [x, y] as list; convert to tuple
        if isinstance(self.rl_fixed_coords, list):
            self.rl_fixed_coords = tuple(self.rl_fixed_coords)

        if self.max_bv_ratio < 0:
            raise ValueError(
                f"max_bv_ratio must be >= 0 (0 disables), got {self.max_bv_ratio}"
            )

        if self.win_loss_scale <= 0:
            raise ValueError(
                f"win_loss_scale must be positive, got {self.win_loss_scale}"
            )

        if self.time_cost < 0:
            raise ValueError(f"time_cost must be >= 0 (0 disables), got {self.time_cost}")

        if self.no_contact_cost < 0:
            raise ValueError(
                f"no_contact_cost must be >= 0 (0 disables), got {self.no_contact_cost}")
        if self.no_contact_def not in ("los", "los_range"):
            raise ValueError(
                f"no_contact_def must be 'los' or 'los_range', got {self.no_contact_def!r}")
        if self.no_contact_cost > 0 and self.backend != "sim":
            # the Java observation has no has_los_current: every round would
            # read as out of contact
            raise ValueError("no_contact_cost is sim only (the Java observation carries no "
                             "has_los_current)")
        if not isinstance(self.no_contact_grace, int) or self.no_contact_grace < 0:
            raise ValueError(f"no_contact_grace must be an integer >= 0, got {self.no_contact_grace!r}")
        if self.no_contact_grace > 0:
            if self.no_contact_cost <= 0:
                raise ValueError("no_contact_grace needs no_contact_cost > 0")
            if not self.contact_counter_channel:
                raise ValueError("no_contact_grace needs contact_counter_channel: true (the charge "
                                 "depends on the counter, which the agent must observe)")
        if self.contact_counter_channel and self.backend != "sim":
            raise ValueError("contact_counter_channel is sim only")
        for key in ("unit_state_channels", "dest_move_channels", "water_cover_channel"):
            if getattr(self, key) and self.backend != "sim":
                raise ValueError(f"{key} is sim only")
        fs, fe = self.no_contact_fade_start, self.no_contact_fade_end
        if fs < 1.0 or fe < 1.0:
            if not (0.0 <= fs < fe <= 1.0):
                raise ValueError("no_contact_fade_start / _end must satisfy 0 <= start < end <= 1 "
                                 f"(1.0 / 1.0 = no fade), got {fs} / {fe}")
            if self.no_contact_cost <= 0:
                raise ValueError("no_contact_fade_start / _end need no_contact_cost > 0")
            if self.no_contact_anneal:
                raise ValueError("no_contact_fade_* cannot be combined with no_contact_anneal "
                                 "(one schedule for the cost)")

        if not 0.0 <= self.shaping_anneal_start <= 1.0:
            raise ValueError(
                f"shaping_anneal_start must be in [0, 1] (1.0 disables), got {self.shaping_anneal_start}"
            )

        if self.ent_coef_end is not None and self.ent_coef_end < 0:
            raise ValueError(f"ent_coef_end must be >= 0 or null (constant ent_coef), got {self.ent_coef_end}")
        if not 0.0 <= self.ent_anneal_start < 1.0:
            raise ValueError(f"ent_anneal_start must be in [0, 1), got {self.ent_anneal_start}")
        if self.ent_anneal_start > 0 and self.ent_coef_end is None:
            raise ValueError("ent_anneal_start has no effect without ent_coef_end (constant ent_coef)")

        if self.elevation_scale not in ("fixed", "board_max"):
            raise ValueError(
                f"elevation_scale must be 'fixed' or 'board_max', got {self.elevation_scale!r}"
            )

        # Normalize opponent_unit to list
        if isinstance(self.opponent_unit, str):
            self.opponent_unit = [self.opponent_unit] * self.num_opponents
        if len(self.opponent_unit) != self.num_opponents:
            raise ValueError(
                f"opponent_unit has {len(self.opponent_unit)} entries "
                f"but num_opponents={self.num_opponents}"
            )

        # Normalize opponent_starting_pos to list
        if isinstance(self.opponent_starting_pos, int):
            self.opponent_starting_pos = [self.opponent_starting_pos] * self.num_opponents
        if len(self.opponent_starting_pos) != self.num_opponents:
            raise ValueError(
                f"opponent_starting_pos has {len(self.opponent_starting_pos)} entries "
                f"but num_opponents={self.num_opponents}"
            )

        # Normalize opponent_fixed_coords to list of tuples/None
        if self.opponent_fixed_coords is None:
            self.opponent_fixed_coords = [None] * self.num_opponents
        elif isinstance(self.opponent_fixed_coords, tuple):
            # Single tuple: replicate for all opponents (backward compat)
            self.opponent_fixed_coords = [self.opponent_fixed_coords] * self.num_opponents
        elif (isinstance(self.opponent_fixed_coords, list)
              and len(self.opponent_fixed_coords) == 2
              and all(isinstance(c, (int, float)) for c in self.opponent_fixed_coords)):
            # Flat [x, y] list (YAML deserializes tuples as lists)
            coord = tuple(self.opponent_fixed_coords)
            self.opponent_fixed_coords = [coord] * self.num_opponents
        else:
            # List of coords/None from YAML
            self.opponent_fixed_coords = [
                tuple(c) if isinstance(c, list) else c
                for c in self.opponent_fixed_coords
            ]
        if len(self.opponent_fixed_coords) != self.num_opponents:
            raise ValueError(
                f"opponent_fixed_coords has {len(self.opponent_fixed_coords)} entries "
                f"but num_opponents={self.num_opponents}"
            )
        if self.action_space_type not in ("hierarchical", "flat"):
            raise ValueError("action_space_type must be 'hierarchical' or 'flat', "
                             f"got {self.action_space_type!r}")
        if self.backend == "sim" and self.action_space_type != "hierarchical":
            raise ValueError("backend='sim' requires action_space_type='hierarchical' ('flat' is "
                             "a Java-env-only mode of the validation collector; the flat agent "
                             "was removed on 2026-12-06)")
        if self.backend == "sim":
            from megamek_gym.sim.board import SUPPORTED_BOARDS
            from megamek_gym.sim.unit import SUPPORTED_UNITS
            if self.board not in SUPPORTED_BOARDS:
                warnings.warn(
                    f"Board {self.board!r} is not in SUPPORTED_BOARDS; "
                    f"sim backend may fail to load it. "
                    f"Supported: {list(SUPPORTED_BOARDS)}",
                    UserWarning,
                    stacklevel=2,
                )
            if self.rl_unit not in SUPPORTED_UNITS:
                warnings.warn(
                    f"rl_unit {self.rl_unit!r} is not in SUPPORTED_UNITS; "
                    f"sim backend will fail with KeyError. "
                    f"Supported: {sorted(SUPPORTED_UNITS)}",
                    UserWarning,
                    stacklevel=2,
                )
            for opp in self.opponent_unit:
                if opp not in SUPPORTED_UNITS:
                    warnings.warn(
                        f"opponent_unit {opp!r} is not in SUPPORTED_UNITS; "
                        f"sim backend will fail with KeyError. "
                        f"Supported: {sorted(SUPPORTED_UNITS)}",
                        UserWarning,
                        stacklevel=2,
                    )
        # Matchup balance: warn when one side's Battle Value dwarfs the other's.
        bv = self.bv_summary()
        if bv is not None and self.max_bv_ratio > 0:
            rl_bv, opp_bv, ratio = bv
            if ratio > self.max_bv_ratio:
                stronger = "rl_unit" if rl_bv > opp_bv else "opponent_unit"
                warnings.warn(
                    f"Unbalanced matchup: rl_unit {self.rl_unit!r} BV={rl_bv} vs "
                    f"opponent_unit {self.opponent_unit!r} total BV={opp_bv} "
                    f"(ratio {ratio:.2f} > max_bv_ratio={self.max_bv_ratio}; "
                    f"{stronger} is stronger). Pick units with closer BV or raise "
                    f"max_bv_ratio if the mismatch is intentional.",
                    UserWarning,
                    stacklevel=2,
                )
        if self.jump_mode not in ("heuristic", "action"):
            raise ValueError(
                f"jump_mode must be 'heuristic' or 'action', got '{self.jump_mode}'"
            )
        if self.princess_reply_channels:
            if self.backend != "sim":
                raise ValueError("princess_reply_channels requires backend='sim'")
            if self.num_opponents != 1:
                raise ValueError("princess_reply_channels supports exactly one opponent (1v1)")
        if self.princess_reply_ghost and not self.princess_reply_channels:
            raise ValueError("princess_reply_ghost requires princess_reply_channels=True")
        if self.obs_los_rule and self.backend != "sim":
            raise ValueError("obs_los_rule requires backend='sim'")
        if self.enemy_reach_channels:
            if self.backend != "sim":
                raise ValueError("enemy_reach_channels requires backend='sim'")
            if self.num_opponents != 1:
                raise ValueError("enemy_reach_channels supports exactly one opponent (1v1)")
        if self.predicted_reply_channels:
            if self.backend != "sim":
                raise ValueError("predicted_reply_channels requires backend='sim'")
            if self.num_opponents != 1:
                raise ValueError("predicted_reply_channels supports exactly one opponent (1v1)")
            if not self.enemy_reach_channels:
                raise ValueError("predicted_reply_channels requires enemy_reach_channels=True "
                                 "(the predictor reads the reach mask)")
            if self.princess_reply_channels:
                raise ValueError("predicted_reply_channels cannot be combined with "
                                 "princess_reply_channels (the predictor's input layout is "
                                 "base | jump | reach)")
        if self.known_reply_fill not in ("zero", "stay"):
            raise ValueError(f"known_reply_fill must be 'zero' or 'stay', got {self.known_reply_fill!r}")
        if self.known_reply_channels:
            if self.backend != "sim":
                raise ValueError("known_reply_channels requires backend='sim'")
            if self.num_opponents != 1:
                raise ValueError("known_reply_channels supports exactly one opponent (1v1)")
            if not self.enemy_reach_channels:
                raise ValueError("known_reply_channels requires enemy_reach_channels=True (the block "
                                 "takes the predicted-reply block's place after the reach block)")
            if self.predicted_reply_channels:
                raise ValueError("known_reply_channels cannot be combined with predicted_reply_channels "
                                 "(one reply block: with or without a predictor)")
            if self.princess_reply_channels:
                raise ValueError("known_reply_channels cannot be combined with princess_reply_channels")
        elif self.known_reply_fill != "zero" or self.known_reply_flag:
            raise ValueError("known_reply_fill / known_reply_flag require known_reply_channels")
        if self.predicted_reply_channels_sha256 and not self.predicted_reply_channels:
            raise ValueError("predicted_reply_channels_sha256 requires predicted_reply_channels")
        if self.predicted_reply_mode not in ("argmax", "expect", "conf"):
            raise ValueError("predicted_reply_mode must be 'argmax', 'expect' or 'conf', "
                             f"got {self.predicted_reply_mode!r}")
        if self.predicted_reply_oracle_hex and (not self.predicted_reply_channels
                                                or self.predicted_reply_mode != "argmax"):
            raise ValueError("predicted_reply_oracle_hex requires predicted_reply_channels and "
                             "predicted_reply_mode 'argmax'")
        if not 0.0 <= self.predicted_reply_correct_prob <= 1.0:
            raise ValueError("predicted_reply_correct_prob must be in [0, 1], "
                             f"got {self.predicted_reply_correct_prob}")
        if self.predicted_reply_correct_prob > 0 and (not self.predicted_reply_channels
                                                      or self.predicted_reply_mode != "argmax"):
            raise ValueError("predicted_reply_correct_prob requires predicted_reply_channels and "
                             "predicted_reply_mode 'argmax'")
        if self.predicted_reply_ablate not in ("none", "predicted", "known", "all"):
            raise ValueError("predicted_reply_ablate must be 'none', 'predicted', 'known' or 'all', "
                             f"got {self.predicted_reply_ablate!r}")
        if self.predicted_reply_ablate_kind not in ("flat", "zero", "stay"):
            raise ValueError("predicted_reply_ablate_kind must be 'flat', 'zero' or 'stay', "
                             f"got {self.predicted_reply_ablate_kind!r}")
        if self.predicted_reply_ablate != "none":
            if not self.predicted_reply_channels or self.predicted_reply_mode != "argmax":
                raise ValueError("predicted_reply_ablate requires predicted_reply_channels and "
                                 "predicted_reply_mode 'argmax'")
            if self.predicted_reply_oracle_hex or self.predicted_reply_correct_prob > 0:
                raise ValueError("predicted_reply_ablate cannot be combined with "
                                 "predicted_reply_oracle_hex / predicted_reply_correct_prob")
            if self.predicted_reply_ablate_kind == "stay" and self.predicted_reply_ablate != "predicted":
                raise ValueError("predicted_reply_ablate_kind 'stay' applies to predicted decisions "
                                 "only: set predicted_reply_ablate: predicted")
            planes = (list(self.predicted_reply_ablate_planes)
                      if self.predicted_reply_ablate_planes is not None else [0, 1, 2, 3])
            if not planes or any(not isinstance(p, int) or isinstance(p, bool) or not 0 <= p <= 3
                                 for p in planes) or len(set(planes)) != len(planes):
                raise ValueError("predicted_reply_ablate_planes must be distinct ints in 0..3, "
                                 f"got {self.predicted_reply_ablate_planes!r}")
        if self.princess_reply_ablate not in ("none", "predicted", "known", "all"):
            raise ValueError("princess_reply_ablate must be 'none', 'predicted', 'known' or 'all', "
                             f"got {self.princess_reply_ablate!r}")
        if self.princess_reply_ablate_kind not in ("flat", "zero", "stay"):
            raise ValueError("princess_reply_ablate_kind must be 'flat', 'zero' or 'stay', "
                             f"got {self.princess_reply_ablate_kind!r}")
        if self.princess_reply_ablate != "none":
            if not self.princess_reply_channels:
                raise ValueError("princess_reply_ablate requires princess_reply_channels")
            if self.princess_reply_ghost:
                raise ValueError("princess_reply_ablate cannot be combined with princess_reply_ghost")
            if self.princess_reply_ablate_kind == "stay" and self.princess_reply_ablate != "predicted":
                raise ValueError("princess_reply_ablate_kind 'stay' applies to predicted decisions "
                                 "only: set princess_reply_ablate: predicted")
            planes = (list(self.princess_reply_ablate_planes)
                      if self.princess_reply_ablate_planes is not None else [0, 1, 2, 3])
            if not planes or any(not isinstance(p, int) or isinstance(p, bool) or not 0 <= p <= 3
                                 for p in planes) or len(set(planes)) != len(planes):
                raise ValueError("princess_reply_ablate_planes must be distinct ints in 0..3, "
                                 f"got {self.princess_reply_ablate_planes!r}")
        if self.predicted_reply_top_k < 1:
            raise ValueError(f"predicted_reply_top_k must be >= 1, got {self.predicted_reply_top_k}")
        if self.aux_enemy_coef < 0:
            raise ValueError(f"aux_enemy_coef must be >= 0 (0 disables), got {self.aux_enemy_coef}")
        if self.aux_enemy_coef > 0:
            if self.backend != "sim":
                raise ValueError("aux_enemy_coef requires backend='sim'")
            if self.num_opponents != 1:
                raise ValueError("aux_enemy_coef supports exactly one opponent (1v1)")
        if not 0.0 <= self.opponent_move_epsilon <= 1.0:
            raise ValueError(f"opponent_move_epsilon must be in [0, 1], got {self.opponent_move_epsilon}")
        if not isinstance(self.opponent_move_top_k, int) or self.opponent_move_top_k < 0:
            raise ValueError(f"opponent_move_top_k must be a non-negative int, got {self.opponent_move_top_k!r}")
        if self.opponent_move_epsilon > 0 and self.backend != "sim":
            raise ValueError("opponent_move_epsilon requires backend='sim'")
        if self.rl_physical not in ("none", "princess"):
            raise ValueError(f"rl_physical must be 'none' or 'princess', got {self.rl_physical!r}")
        if self.rl_physical != "none" and self.backend != "sim":
            raise ValueError("rl_physical requires backend='sim' (the Java bridge's RL client "
                             "never attacks physically)")
        if self.rl_physical != "none" and self.reward_mode == "expected":
            # Not refused: the reward is the user's design. The asymmetry is
            # stated so an arm under this pairing is read with it in mind.
            warnings.warn(
                f"rl_physical={self.rl_physical!r} with reward_mode='expected': the "
                f"expected-damage reward charges Princess's expected kick / punch "
                f"damage to the RL side (firing report 'opp_melee_expected', "
                f"reward.ExpectedDamageReward) but has no expected term for the RL "
                f"unit's own physical attack, so its melee earns nothing in the "
                f"reward while hers is charged. Compare arms under reward_mode="
                f"'actual', or read this arm's result with the asymmetry in mind.",
                UserWarning,
                stacklevel=2,
            )
        # Validate that board dimensions can be resolved
        _ = self.resolved_board_width
        _ = self.resolved_board_height
        if self.board_pool is not None:
            if self.backend != "sim":
                raise ValueError("board_pool requires backend='sim'")
            if (not isinstance(self.board_pool, (list, tuple)) or not self.board_pool
                    or not all(isinstance(b, str) and b for b in self.board_pool)):
                raise ValueError(f"board_pool must be a non-empty list of board names, got {self.board_pool!r}")
            self.board_pool = list(self.board_pool)
            if len(set(self.board_pool)) != len(self.board_pool):
                raise ValueError(f"board_pool has duplicate boards: {self.board_pool}")
            want = (self.resolved_board_width, self.resolved_board_height)
            from megamek_gym.sim.board import SUPPORTED_BOARDS
            for b in self.board_pool:
                dims = parse_board_dimensions(b)
                if dims != want:
                    raise ValueError(
                        f"board_pool entry {b!r} is {dims}, but the envs share one observation shape "
                        f"of {want[0]}x{want[1]} (from `board` / board_width / board_height)")
                if b not in SUPPORTED_BOARDS:
                    warnings.warn(f"board_pool entry {b!r} is not in SUPPORTED_BOARDS; "
                                  f"sim backend may fail to load it.", UserWarning, stacklevel=2)

    def board_for_env(self, env_index: int) -> str:
        """Board that env `env_index` of a training vector env plays (`board` when no pool is set)."""
        if not self.board_pool:
            return self.board
        return self.board_pool[env_index % len(self.board_pool)]

    def bv_summary(self) -> tuple[int, int, float] | None:
        """Battle Value of each side: (rl_bv, opponent_total_bv, ratio).

        ``ratio`` is max(side)/min(side), so 1.0 is a perfectly even matchup.
        Returns None when any unit is not a sim template (BV unknown).
        """
        from megamek_gym.sim.unit import UNIT_BV

        opponents = (
            [self.opponent_unit] if isinstance(self.opponent_unit, str)
            else list(self.opponent_unit)
        )
        if self.rl_unit not in UNIT_BV or any(o not in UNIT_BV for o in opponents):
            return None
        rl_bv = UNIT_BV[self.rl_unit]
        opp_bv = sum(UNIT_BV[o] for o in opponents)
        ratio = max(rl_bv, opp_bv) / min(rl_bv, opp_bv)
        return rl_bv, opp_bv, ratio

    @property
    def resolved_board_width(self) -> int:
        if self.board_width is not None:
            return self.board_width
        dims = parse_board_dimensions(self.board)
        if dims is None:
            raise ValueError(
                f"Cannot derive board width from '{self.board}'. "
                "Set board_width explicitly."
            )
        return dims[0]

    @property
    def resolved_board_height(self) -> int:
        if self.board_height is not None:
            return self.board_height
        dims = parse_board_dimensions(self.board)
        if dims is None:
            raise ValueError(
                f"Cannot derive board height from '{self.board}'. "
                "Set board_height explicitly."
            )
        return dims[1]

    def save(self, path: str | Path) -> None:
        """Save configuration to a YAML file."""
        d = dataclasses.asdict(self)
        # Omit None board dimensions (they auto-derive)
        d = {k: v for k, v in d.items() if v is not None}
        Path(path).write_text(yaml.safe_dump(d, sort_keys=False))

    @classmethod
    def from_saved(cls, data: dict) -> MegaMekConfig:
        """A config stored with a run (a checkpoint's ``config`` dict).

        A ``RETIRED_KEYS`` key is dropped, or refused when its value selected
        a removed mode (a checkpoint trained in it).  Other keys that are not
        fields (e.g. ``critic_obs_size``) are dropped, and a field in
        ``LEGACY_DEFAULTS`` that the dict does not have gets its legacy value
        instead of the current default: the dict was saved before the field
        existed, so the run trained without it.  YAML configs written by hand
        (``load``) get the current defaults.
        """
        data = drop_retired_keys(data)
        valid = {f.name for f in dataclasses.fields(cls)}
        kwargs = {k: v for k, v in data.items() if k in valid}
        for key, legacy in LEGACY_DEFAULTS.items():
            kwargs.setdefault(key, legacy)
        return cls(**kwargs)

    @classmethod
    def from_dict(cls, data: dict) -> MegaMekConfig:
        """A config from a dict of fields (a YAML file's): ``RETIRED_KEYS``
        are dropped or refused (``drop_retired_keys``); any other unknown key
        is a ``TypeError``."""
        return cls(**drop_retired_keys(data))

    @classmethod
    def load(cls, path: str | Path) -> MegaMekConfig:
        """Load configuration from a YAML file."""
        data = yaml.safe_load(Path(path).read_text())
        return cls.from_dict(data)
