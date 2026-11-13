import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from megamek_gym.checkpoints import load_checkpoint
from megamek_gym.observation import (
    BOARD_CHANNELS, BOARD_HEIGHT, BOARD_WIDTH, DEST_FEATURES, FACING_FEATURES,
    MAX_OPPONENTS, OBS_SIZE, board_channels_for_jump_mode, reach_channel_base,
)


OUTCOME_MAP = {1: "WIN", -1: "LOSS", 0: "DRAW"}


class Agent(nn.Module):
    def __init__(self, obs_size, action_size, hidden_size=512, critic_obs_size=None):
        super().__init__()
        self.critic_obs_size = critic_obs_size
        critic_input = critic_obs_size if critic_obs_size is not None else obs_size
        self.critic = nn.Sequential(
            nn.Linear(critic_input, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1),
        )
        self.actor = nn.Sequential(
            nn.Linear(obs_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, action_size),
        )

    def get_value(self, obs):
        if self.critic_obs_size is not None:
            obs = obs[:, :self.critic_obs_size]
        return self.critic(obs)

    def get_action_and_value(self, obs, action_mask, action=None):
        logits = self.actor(obs)
        invalid_mask = ~action_mask
        logits = logits.masked_fill(invalid_mask, -1e8)

        probs = Categorical(logits=logits)
        if action is None:
            action = probs.sample()
        return action, probs.log_prob(action), probs.entropy(), self.get_value(obs)


class HierarchicalAgent(nn.Module):
    """Autoregressive agent: pick destination, then pick facing conditioned on destination."""

    def __init__(self, obs_size, max_destinations, num_facings=6, hidden_size=512,
                 critic_obs_size=None, agent_firing: bool = False):
        super().__init__()
        self.max_destinations = max_destinations
        self.num_facings = num_facings
        self.critic_obs_size = critic_obs_size
        self.agent_firing = agent_firing
        self.n_fire_targets = MAX_OPPONENTS + 1
        self.dest_block_offset = OBS_SIZE  # where dest features start in flat obs
        self.facing_block_offset = OBS_SIZE + max_destinations * DEST_FEATURES

        # Shared feature extractor
        self.feature_net = nn.Sequential(
            nn.Linear(obs_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
        )

        # Destination selection head
        self.dest_head = nn.Linear(hidden_size, max_destinations)

        # Facing selection head (conditioned on dest features + per-facing features)
        facing_input_size = hidden_size + DEST_FEATURES + num_facings * FACING_FEATURES
        self.facing_head = nn.Sequential(
            nn.Linear(facing_input_size, 64),
            nn.ReLU(),
            nn.Linear(64, num_facings),
        )

        # Target head: features + dest features + facing one-hot → target logits
        if agent_firing:
            target_input_size = hidden_size + DEST_FEATURES + 6  # +6 for facing one-hot
            self.target_head = nn.Sequential(
                nn.Linear(target_input_size, 64),
                nn.ReLU(),
                nn.Linear(64, self.n_fire_targets),
            )

        # Value head (state-only input — no action-space features)
        critic_input = critic_obs_size if critic_obs_size is not None else obs_size
        self.critic = nn.Sequential(
            nn.Linear(critic_input, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1),
        )

    def get_value(self, obs):
        if self.critic_obs_size is not None:
            obs = obs[:, :self.critic_obs_size]
        return self.critic(obs)

    @torch.no_grad()
    def greedy_action(self, obs, dest_mask, facing_mask, target_mask=None):
        """Argmax action per stage: dest, facing, (target). Returns (batch, A) long."""
        features = self.feature_net(obs)
        dest_logits = self.dest_head(features).masked_fill(~dest_mask, -1e8)
        dest_action = dest_logits.argmax(dim=1)

        off = self.dest_block_offset
        dest_start = off + dest_action * DEST_FEATURES
        idx = dest_start.unsqueeze(1) + torch.arange(DEST_FEATURES, device=obs.device)
        dest_feats = obs.gather(1, idx)
        f_off = self.facing_block_offset
        n_facing_feats = self.num_facings * FACING_FEATURES
        facing_start = f_off + dest_action * n_facing_feats
        f_idx = facing_start.unsqueeze(1) + torch.arange(n_facing_feats, device=obs.device)
        facing_feats = obs.gather(1, f_idx)

        batch_idx = torch.arange(dest_action.shape[0], device=obs.device)
        facing_logits = self.facing_head(torch.cat([features, dest_feats, facing_feats], dim=-1))
        facing_logits = facing_logits.masked_fill(~facing_mask[batch_idx, dest_action], -1e8)
        facing_action = facing_logits.argmax(dim=1)

        parts = [dest_action, facing_action]
        if self.agent_firing:
            facing_onehot = torch.nn.functional.one_hot(facing_action, num_classes=6).float()
            target_logits = self.target_head(torch.cat([features, dest_feats, facing_onehot], dim=-1))
            target_logits = target_logits.masked_fill(~target_mask[batch_idx, dest_action], -1e8)
            parts.append(target_logits.argmax(dim=1))
        return torch.stack(parts, dim=-1)

    def get_action_and_value(self, obs, dest_mask, facing_mask, action=None,
                             target_mask=None):
        """Autoregressive action selection: destination, facing, then optionally target.

        Args:
            obs: (batch, obs_size) float tensor
            dest_mask: (batch, max_destinations) bool tensor
            facing_mask: (batch, max_destinations, 6) bool tensor
            action: optional (batch, 2 or 3) long tensor [dest_idx, facing, (target)]
            target_mask: optional (batch, max_destinations, n_fire_targets) bool tensor

        Returns:
            action: (batch, 2 or 3) long tensor
            log_prob: (batch,) joint log probability
            entropy: (batch,) joint entropy
            value: (batch, 1) state value
        """
        features = self.feature_net(obs)

        # Stage 1: destination selection
        dest_logits = self.dest_head(features)
        dest_logits = dest_logits.masked_fill(~dest_mask, -1e8)
        dest_dist = Categorical(logits=dest_logits)

        if action is None:
            dest_action = dest_dist.sample()
        else:
            dest_action = action[:, 0]

        # Stage 2: facing selection (conditioned on dest features + per-facing features)
        off = self.dest_block_offset
        dest_start = off + dest_action * DEST_FEATURES  # (batch,)
        idx = dest_start.unsqueeze(1) + torch.arange(DEST_FEATURES, device=obs.device)
        dest_feats = obs.gather(1, idx)  # (batch, DEST_FEATURES)

        # Gather per-facing features for the selected destination
        f_off = self.facing_block_offset
        n_facing_feats = self.num_facings * FACING_FEATURES
        facing_start = f_off + dest_action * n_facing_feats  # (batch,)
        f_idx = facing_start.unsqueeze(1) + torch.arange(n_facing_feats, device=obs.device)
        facing_feats = obs.gather(1, f_idx)  # (batch, num_facings * FACING_FEATURES)

        facing_input = torch.cat([features, dest_feats, facing_feats], dim=-1)
        facing_logits = self.facing_head(facing_input)

        # Gather the facing mask for each sample's chosen destination
        batch_idx = torch.arange(dest_action.shape[0], device=dest_action.device)
        per_sample_facing_mask = facing_mask[batch_idx, dest_action]  # (batch, 6)
        facing_logits = facing_logits.masked_fill(~per_sample_facing_mask, -1e8)
        facing_dist = Categorical(logits=facing_logits)

        if action is None:
            facing_action = facing_dist.sample()
        else:
            facing_action = action[:, 1]

        # Joint log prob and entropy (autoregressive factorization)
        log_prob = dest_dist.log_prob(dest_action) + facing_dist.log_prob(facing_action)
        entropy = dest_dist.entropy() + facing_dist.entropy()

        # Stage 3: target selection (optional)
        if self.agent_firing:
            facing_onehot = torch.nn.functional.one_hot(
                facing_action, num_classes=6
            ).float()
            target_input = torch.cat([features, dest_feats, facing_onehot], dim=-1)
            target_logits = self.target_head(target_input)

            per_sample_target_mask = target_mask[batch_idx, dest_action]
            target_logits = target_logits.masked_fill(~per_sample_target_mask, -1e8)
            target_dist = Categorical(logits=target_logits)

            if action is None:
                target_action = target_dist.sample()
            else:
                target_action = action[:, 2]

            log_prob = log_prob + target_dist.log_prob(target_action)
            entropy = entropy + target_dist.entropy()

            combined_action = torch.stack(
                [dest_action, facing_action, target_action], dim=-1
            )
        else:
            combined_action = torch.stack([dest_action, facing_action], dim=-1)

        value = self.get_value(obs)

        return combined_action, log_prob, entropy, value


class SpatialEncoder(nn.Module):
    """CNN that produces full-resolution per-hex feature maps from board channels."""

    def __init__(self, in_channels: int = BOARD_CHANNELS, hidden_channels: int = 32):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1),
            nn.ReLU(),
        )

    def forward(self, board: torch.Tensor) -> torch.Tensor:
        """Process board tensor through conv layers.

        Args:
            board: (batch, in_channels, H, W)
        Returns:
            (batch, hidden_channels, H, W) — full-resolution feature maps
        """
        return self.conv(board)


class EnemyHexHead(nn.Module):
    """Auxiliary enemy-position head (``aux_enemy_coef``).

    Predicts which hex the enemy occupies at the firing phase, *given the
    destination the agent chose*: a per-hex score over the board from the
    encoder's features at that hex, the features at the chosen destination,
    and the base features.  Mathematically a per-hex MLP on
    ``[hex_j, hex_dest, base]``; implemented as a 1×1 conv on the map plus a
    broadcast linear on the context so the concatenation is never
    materialised.

    Why conditioned on the destination: the reply-channel experiments
    showed the decisive information is "where the enemy goes *if I stand
    here*".  The destination head reads a 1×1 conv of the per-hex features,
    so putting the enemy-reply prediction behind the features of the chosen
    hex pushes every hex's feature vector to carry its own reply — which the
    destination head can then read linearly.  The target is the hex the
    opponent actually chose, so the head works unchanged against any
    opponent (self-play included).
    """

    def __init__(self, hidden_channels: int, base_size: int = OBS_SIZE, width: int = 64):
        super().__init__()
        self.hex_proj = nn.Conv2d(hidden_channels, width, 1)
        self.ctx_proj = nn.Linear(hidden_channels + base_size, width)
        self.out = nn.Conv2d(width, 1, 1)

    def forward(self, hex_features: torch.Tensor, dest_feats: torch.Tensor,
                base: torch.Tensor) -> torch.Tensor:
        """(batch, H*W) unmasked logits."""
        ctx = self.ctx_proj(torch.cat([dest_feats, base], dim=-1))  # (batch, width)
        h = torch.relu(self.hex_proj(hex_features) + ctx[:, :, None, None])
        return self.out(h).flatten(1)

    def forward_many(self, hex_features: torch.Tensor, dest_feats: torch.Tensor,
                     base: torch.Tensor) -> torch.Tensor:
        """One observation, many candidate destinations: ``hex_features``
        (1, C, H, W) and ``base`` (1, OBS_SIZE) shared, ``dest_feats`` (k, C)
        per candidate → (k, H*W) unmasked logits.  The hex projection runs
        once; only the broadcast context differs per candidate."""
        k = dest_feats.shape[0]
        ctx = self.ctx_proj(torch.cat([dest_feats, base.expand(k, -1)], dim=-1))  # (k, width)
        h = torch.relu(self.hex_proj(hex_features) + ctx[:, :, None, None])     # (k, width, H, W)
        return self.out(h).flatten(1)


def aux_enemy_loss(logits: torch.Tensor, target: torch.Tensor, valid: torch.Tensor
                   ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Masked cross-entropy of the enemy-hex prediction.

    Args:
        logits: (batch, H*W), already masked (-1e8) outside the enemy's
            reachable set.
        target: (batch,) long flat hex index (any value where ``valid`` is 0).
        valid: (batch,) bool/0-1 — samples with a target (RL moved first and
            the enemy moved).  A target outside the masked set (e.g. the
            enemy fell mid-path) is excluded here, so the loss is finite.

    Returns:
        (mean NLL over valid samples, argmax accuracy over them, n_valid) —
        loss and accuracy are 0 when nothing is valid.
    """
    target = target.clamp(min=0)
    valid = valid.bool() & (logits.gather(1, target[:, None]).squeeze(1) > -1e7)
    logp = torch.log_softmax(logits, dim=1)
    nll = -logp.gather(1, target[:, None]).squeeze(1)
    n = valid.sum()
    denom = n.clamp(min=1).to(nll.dtype)
    loss = (nll * valid).sum() / denom
    with torch.no_grad():
        acc = ((logits.argmax(1) == target) & valid).sum() / denom
    return loss, acc, n


class SpatialHierarchicalAgent(nn.Module):
    """Spatial CNN agent: pick destination hex from the board grid, then pick facing.

    Destination selection uses a 1×1 conv over per-hex CNN feature maps.
    Facing selection uses features at the chosen hex + base scalar features.
    Optional mode selection (jump_mode="action") picks walk vs jump.
    Optional target selection picks a firing target.
    Optional auxiliary head (``aux_enemy_head``) predicts the enemy's
    firing-phase hex from the chosen destination (``EnemyHexHead``); its
    softmax is restricted to the enemy's reachable set when the observation
    carries the reach block (``enemy_mask_channel``), else the whole board.
    Critic uses global-avg-pooled CNN features + base features.
    """

    def __init__(self, board_h: int = BOARD_HEIGHT, board_w: int = BOARD_WIDTH,
                 cnn_channels: int = BOARD_CHANNELS, hidden_channels: int = 32,
                 hidden_size: int = 512, agent_firing: bool = False,
                 jump_mode: str = "heuristic", aux_enemy_head: bool = False,
                 enemy_mask_channel: int | None = None):
        super().__init__()
        self.board_h = board_h
        self.board_w = board_w
        self.n_hexes = board_h * board_w
        self.cnn_channels = cnn_channels
        self.hidden_channels = hidden_channels
        self.board_channel_size = cnn_channels * board_h * board_w
        self.agent_firing = agent_firing
        self.jump_mode = jump_mode
        self.n_fire_targets = MAX_OPPONENTS + 1  # 0=no_fire, 1..N=opponents
        self.enemy_mask_channel = enemy_mask_channel
        if enemy_mask_channel is not None and not 0 <= enemy_mask_channel < cnn_channels:
            raise ValueError(f"enemy_mask_channel {enemy_mask_channel} outside {cnn_channels} channels")

        # Auxiliary enemy-position head (trained only; unused when acting)
        self.aux_head = EnemyHexHead(hidden_channels, OBS_SIZE) if aux_enemy_head else None

        # Spatial encoder (preserves H×W resolution)
        self.spatial_encoder = SpatialEncoder(cnn_channels, hidden_channels)

        # Destination head: per-hex logits via 1×1 conv
        self.dest_head = nn.Conv2d(hidden_channels, 1, 1)

        # Mode head: hex features + base → 2 mode logits (only for jump_mode="action")
        if jump_mode == "action":
            mode_input = hidden_channels + OBS_SIZE
            self.mode_head = nn.Sequential(
                nn.Linear(mode_input, 32),
                nn.ReLU(),
                nn.Linear(32, 2),
            )
            mode_onehot_size = 2
        else:
            mode_onehot_size = 0

        # Facing head: hex features + base + mode one-hot → 6 facing logits
        facing_input = hidden_channels + OBS_SIZE + mode_onehot_size
        self.facing_head = nn.Sequential(
            nn.Linear(facing_input, 64),
            nn.ReLU(),
            nn.Linear(64, 6),
        )

        # Target head: hex features + base + mode one-hot + facing one-hot → target logits
        if agent_firing:
            target_input = hidden_channels + OBS_SIZE + mode_onehot_size + 6
            self.target_head = nn.Sequential(
                nn.Linear(target_input, 64),
                nn.ReLU(),
                nn.Linear(64, self.n_fire_targets),
            )

        # Critic: pooled CNN features + base features → value
        critic_input = hidden_channels + OBS_SIZE
        self.critic = nn.Sequential(
            nn.Linear(critic_input, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))

    def _split_obs(self, obs: torch.Tensor):
        """Split flat observation into base scalar features and board tensor."""
        base = obs[:, :OBS_SIZE]
        board_flat = obs[:, OBS_SIZE:]
        board = board_flat.view(-1, self.cnn_channels, self.board_h, self.board_w)
        return base, board

    def get_value(self, obs: torch.Tensor) -> torch.Tensor:
        base, board = self._split_obs(obs)
        hex_features = self.spatial_encoder(board)
        pooled = self.pool(hex_features).squeeze(-1).squeeze(-1)
        critic_input = torch.cat([pooled, base], dim=-1)
        return self.critic(critic_input)

    def enemy_mask(self, obs: torch.Tensor) -> torch.Tensor:
        """(batch, H*W) bool: hexes the enemy can occupy at the firing phase —
        the reach block's mask channel when present, else every hex."""
        if self.enemy_mask_channel is None:
            return torch.ones(obs.shape[0], self.n_hexes, dtype=torch.bool, device=obs.device)
        _, board = self._split_obs(obs)
        return board[:, self.enemy_mask_channel].flatten(1) > 0

    def _aux_logits(self, hex_features, dest_action, base, obs):
        hex_y = dest_action // self.board_w
        hex_x = dest_action % self.board_w
        batch_idx = torch.arange(obs.shape[0], device=obs.device)
        dest_feats = hex_features[batch_idx, :, hex_y, hex_x]
        logits = self.aux_head(hex_features, dest_feats, base)
        return logits.masked_fill(~self.enemy_mask(obs), -1e8)

    def aux_enemy_logits(self, obs: torch.Tensor, dest_action: torch.Tensor) -> torch.Tensor:
        """(batch, H*W) masked enemy-hex logits given the chosen destination
        (standalone; recomputes the encoder — for evaluation / diagnostics)."""
        if self.aux_head is None:
            raise ValueError("agent has no auxiliary enemy head")
        base, board = self._split_obs(obs)
        hex_features = self.spatial_encoder(board)
        return self._aux_logits(hex_features, dest_action, base, obs)

    def predict_enemy_hex(self, obs: torch.Tensor, dests: torch.Tensor) -> torch.Tensor:
        """(k, H*W) masked enemy-hex logits for one observation ``obs``
        (1, obs_size) and k candidate destinations ``dests`` (k,) flat hex
        indices — the auxiliary head evaluated for every candidate at once
        (one encoder pass).  Used by the predicted-reply channels
        (``megamek_gym.sim.pred_reply``)."""
        if self.aux_head is None:
            raise ValueError("agent has no auxiliary enemy head")
        if obs.shape[0] != 1:
            raise ValueError("predict_enemy_hex takes a single observation")
        base, board = self._split_obs(obs)
        hex_features = self.spatial_encoder(board)                    # (1, C, H, W)
        dest_feats = hex_features[0, :, dests // self.board_w, dests % self.board_w].T  # (k, C)
        logits = self.aux_head.forward_many(hex_features, dest_feats, base)
        return logits.masked_fill(~self.enemy_mask(obs), -1e8)

    def _complete_actions(self, base, hex_features, hexes, facing_mask,
                          mode_mask=None, target_mask=None):
        """Greedy completion of (batch, k) destination hexes into full actions.

        For each hex: argmax mode under ``mode_mask`` (jump_mode="action"),
        argmax facing under ``facing_mask[hex(, mode)]``, argmax target under
        ``target_mask[hex]``.  Returns (batch, k, A) long with the same action
        layout as ``get_action_and_value``.
        """
        batch_size, k = hexes.shape
        b_idx = torch.arange(batch_size, device=hexes.device).unsqueeze(1).expand(batch_size, k)
        hex_y = hexes // self.board_w
        hex_x = hexes % self.board_w
        feats = hex_features[b_idx, :, hex_y, hex_x]  # (batch, k, C)
        base_k = base.unsqueeze(1).expand(batch_size, k, base.shape[-1])

        parts = [hexes]
        if self.jump_mode == "action":
            mode_logits = self.mode_head(torch.cat([feats, base_k], dim=-1))
            mode_logits = mode_logits.masked_fill(~mode_mask[b_idx, hexes], -1e8)
            mode = mode_logits.argmax(dim=-1)  # (batch, k)
            mode_onehot = torch.nn.functional.one_hot(mode, num_classes=2).float()
            facing_in = torch.cat([feats, base_k, mode_onehot], dim=-1)
            per_facing_mask = facing_mask[b_idx, hexes, mode]
            parts.append(mode)
        else:
            mode_onehot = None
            facing_in = torch.cat([feats, base_k], dim=-1)
            per_facing_mask = facing_mask[b_idx, hexes]
        facing_logits = self.facing_head(facing_in).masked_fill(~per_facing_mask, -1e8)
        facing = facing_logits.argmax(dim=-1)  # (batch, k)
        parts.append(facing)

        if self.agent_firing:
            facing_onehot = torch.nn.functional.one_hot(facing, num_classes=6).float()
            t_parts = [feats, base_k]
            if mode_onehot is not None:
                t_parts.append(mode_onehot)
            t_parts.append(facing_onehot)
            target_logits = self.target_head(torch.cat(t_parts, dim=-1))
            target_logits = target_logits.masked_fill(~target_mask[b_idx, hexes], -1e8)
            parts.append(target_logits.argmax(dim=-1))
        return torch.stack(parts, dim=-1)

    @torch.no_grad()
    def top_k_actions(self, obs, dest_mask, facing_mask, k, mode_mask=None, target_mask=None):
        """The k highest-logit legal hexes, each completed greedily.

        Returns:
            actions: (batch, k, A) long — same layout as ``get_action_and_value``
            dest_logits: (batch, k) masked destination logits, descending
            valid: (batch, k) bool — False for slots beyond the number of legal hexes
        """
        base, board = self._split_obs(obs)
        hex_features = self.spatial_encoder(board)
        dest_logits = self.dest_head(hex_features).view(-1, self.n_hexes)
        dest_logits = dest_logits.masked_fill(~dest_mask, -1e8)
        k = min(k, self.n_hexes)
        top_logits, hexes = dest_logits.topk(k, dim=1)
        valid = dest_mask.gather(1, hexes)
        actions = self._complete_actions(base, hex_features, hexes, facing_mask,
                                         mode_mask=mode_mask, target_mask=target_mask)
        return actions, top_logits, valid

    @torch.no_grad()
    def greedy_action(self, obs, dest_mask, facing_mask, mode_mask=None, target_mask=None):
        """Argmax action per stage: hex, (mode), facing, (target). Returns (batch, A) long."""
        actions, _, _ = self.top_k_actions(obs, dest_mask, facing_mask, 1,
                                           mode_mask=mode_mask, target_mask=target_mask)
        return actions[:, 0]

    def get_action_and_value(self, obs, dest_mask, facing_mask, action=None,
                             target_mask=None, mode_mask=None, return_aux=False,
                             aux_valid=None):
        """Spatial action selection: pick hex, then [mode], then facing, then [target].

        Args:
            obs: (batch, obs_size) float tensor
            dest_mask: (batch, H*W) bool tensor — which hexes are reachable
            facing_mask: (batch, H*W, 6) or (batch, H*W, 2, 6) bool tensor
            action: optional long tensor [hex, (mode), facing, (target)]
            target_mask: optional (batch, H*W, n_fire_targets) bool tensor
            mode_mask: optional (batch, H*W, 2) bool tensor (jump_mode="action" only)
            return_aux: also return the auxiliary head's (batch, H*W) masked
                enemy-hex logits for the chosen destination (requires the head)
            aux_valid: optional (batch,) bool — with ``return_aux``, evaluate the
                head only on these rows (the ones with a target; ~half of a
                rollout) and return zeros elsewhere, which the masked loss
                ignores anyway.  Saves most of the head's cost.

        Returns:
            action, log_prob, entropy, value[, aux_logits]
        """
        if return_aux and self.aux_head is None:
            raise ValueError("return_aux requires an agent built with aux_enemy_head=True")
        base, board = self._split_obs(obs)
        hex_features = self.spatial_encoder(board)  # (batch, C, H, W)

        # Stage 1: destination (hex) selection
        dest_logits = self.dest_head(hex_features)  # (batch, 1, H, W)
        dest_logits = dest_logits.view(-1, self.n_hexes)  # (batch, H*W)
        dest_logits = dest_logits.masked_fill(~dest_mask, -1e8)
        dest_dist = Categorical(logits=dest_logits)

        if action is None:
            dest_action = dest_dist.sample()  # (batch,) flat hex index
        else:
            dest_action = action[:, 0]

        # Gather per-hex features at selected destination
        hex_y = dest_action // self.board_w
        hex_x = dest_action % self.board_w
        batch_size = obs.shape[0]
        batch_idx = torch.arange(batch_size, device=obs.device)
        selected_hex_feats = hex_features[batch_idx, :, hex_y, hex_x]  # (batch, C)

        log_prob = dest_dist.log_prob(dest_action)
        entropy = dest_dist.entropy()

        # Track action index for decoding provided actions
        act_idx = 1

        # Stage 2 (optional): mode selection (jump_mode="action")
        if self.jump_mode == "action":
            mode_input = torch.cat([selected_hex_feats, base], dim=-1)
            mode_logits = self.mode_head(mode_input)

            # Gather mode mask for chosen hex: (batch, 2)
            per_sample_mode_mask = mode_mask[batch_idx, dest_action]
            mode_logits = mode_logits.masked_fill(~per_sample_mode_mask, -1e8)
            mode_dist = Categorical(logits=mode_logits)

            if action is None:
                mode_action = mode_dist.sample()
            else:
                mode_action = action[:, act_idx]
            act_idx += 1

            log_prob = log_prob + mode_dist.log_prob(mode_action)
            entropy = entropy + mode_dist.entropy()

            mode_onehot = torch.nn.functional.one_hot(
                mode_action, num_classes=2
            ).float()  # (batch, 2)
        else:
            mode_action = None
            mode_onehot = None  # Not used in heuristic mode

        # Stage 3: facing selection
        if mode_onehot is not None:
            facing_in = torch.cat([selected_hex_feats, base, mode_onehot], dim=-1)
        else:
            facing_in = torch.cat([selected_hex_feats, base], dim=-1)
        facing_logits = self.facing_head(facing_in)

        # Gather facing mask — shape depends on jump_mode
        if self.jump_mode == "action":
            # facing_mask: (batch, H*W, 2, 6) — index by dest and mode
            per_sample_facing_mask = facing_mask[batch_idx, dest_action, mode_action]  # (batch, 6)
        else:
            # facing_mask: (batch, H*W, 6) — index by dest only
            per_sample_facing_mask = facing_mask[batch_idx, dest_action]  # (batch, 6)
        facing_logits = facing_logits.masked_fill(~per_sample_facing_mask, -1e8)
        facing_dist = Categorical(logits=facing_logits)

        if action is None:
            facing_action = facing_dist.sample()
        else:
            facing_action = action[:, act_idx]
        act_idx += 1

        log_prob = log_prob + facing_dist.log_prob(facing_action)
        entropy = entropy + facing_dist.entropy()

        # Stage 4 (optional): target selection
        if self.agent_firing:
            facing_onehot = torch.nn.functional.one_hot(
                facing_action, num_classes=6
            ).float()  # (batch, 6)
            parts = [selected_hex_feats, base]
            if mode_onehot is not None:
                parts.append(mode_onehot)
            parts.append(facing_onehot)
            target_input = torch.cat(parts, dim=-1)
            target_logits = self.target_head(target_input)

            per_sample_target_mask = target_mask[batch_idx, dest_action]
            target_logits = target_logits.masked_fill(~per_sample_target_mask, -1e8)
            target_dist = Categorical(logits=target_logits)

            if action is None:
                target_action = target_dist.sample()
            else:
                target_action = action[:, act_idx]

            log_prob = log_prob + target_dist.log_prob(target_action)
            entropy = entropy + target_dist.entropy()

        # Build combined action tensor
        action_parts = [dest_action]
        if mode_action is not None:
            action_parts.append(mode_action)
        action_parts.append(facing_action)
        if self.agent_firing:
            action_parts.append(target_action)
        combined_action = torch.stack(action_parts, dim=-1)

        # Critic
        pooled = self.pool(hex_features).squeeze(-1).squeeze(-1)
        critic_input = torch.cat([pooled, base], dim=-1)
        value = self.critic(critic_input)

        if return_aux:
            if aux_valid is None:
                aux_logits = self.aux_head(hex_features, selected_hex_feats, base)
                aux_logits = aux_logits.masked_fill(~self.enemy_mask(obs), -1e8)
            else:
                aux_valid = aux_valid.bool()
                aux_logits = torch.zeros(batch_size, self.n_hexes, dtype=value.dtype,
                                         device=obs.device)
                if aux_valid.any():
                    sub = self.aux_head(hex_features[aux_valid], selected_hex_feats[aux_valid],
                                        base[aux_valid])
                    sub = sub.masked_fill(~self.enemy_mask(obs[aux_valid]), -1e8)
                    aux_logits = aux_logits.index_put((aux_valid.nonzero(as_tuple=True)[0],), sub)
            return combined_action, log_prob, entropy, value, aux_logits
        return combined_action, log_prob, entropy, value


def spatial_agent_kwargs(cfg: dict) -> dict:
    """Constructor kwargs for ``SpatialHierarchicalAgent`` from a config dict
    (a ``MegaMekConfig`` as dict, or a checkpoint's ``config``): channel count,
    heads and the enemy-mask channel, all derived from the same flags."""
    jump_mode = cfg.get("jump_mode", "heuristic")
    reply = cfg.get("princess_reply_channels", False)
    reach = cfg.get("enemy_reach_channels", False)
    pred = bool(cfg.get("predicted_reply_channels", ""))
    pred_conf = pred and cfg.get("predicted_reply_mode", "argmax") == "conf"
    return {
        "cnn_channels": board_channels_for_jump_mode(jump_mode, reply, reach, pred, pred_conf),
        "hidden_channels": cfg.get("hidden_channels", 32),
        "hidden_size": cfg.get("hidden_size", 512),
        "agent_firing": cfg.get("firing_mode", "heuristic") == "agent_target",
        "jump_mode": jump_mode,
        "aux_enemy_head": cfg.get("aux_enemy_coef", 0.0) > 0,
        "enemy_mask_channel": reach_channel_base(jump_mode, reply) if reach else None,
    }


def load_config_from_checkpoint(checkpoint_path, device=None):
    """Load the MegaMekConfig dict stored in a checkpoint."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = load_checkpoint(checkpoint_path, map_location=device)
    return checkpoint.get("config", {})


def load_agent(checkpoint_path, obs_size, action_size, device=None):
    """Load a trained Agent from a checkpoint file.

    Returns (agent, checkpoint_dict, device).
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = load_checkpoint(checkpoint_path, map_location=device)
    cfg = checkpoint.get("config", checkpoint.get("args", {}))
    hidden_size = cfg.get("hidden_size", 512)
    # Old checkpoints lack critic_obs_size — fall back to full obs (no slicing)
    critic_obs_size = cfg.get("critic_obs_size", None)
    agent = Agent(obs_size, action_size, hidden_size=hidden_size, critic_obs_size=critic_obs_size).to(device)
    agent.load_state_dict(checkpoint["model"])
    agent.eval()
    return agent, checkpoint, device


def load_hierarchical_agent(checkpoint_path, obs_size, max_destinations, device=None):
    """Load a trained HierarchicalAgent from a checkpoint file.

    Returns (agent, checkpoint_dict, device).
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = load_checkpoint(checkpoint_path, map_location=device)
    cfg = checkpoint.get("config", checkpoint.get("args", {}))
    hidden_size = cfg.get("hidden_size", 512)
    # Old checkpoints lack critic_obs_size — fall back to full obs (no slicing)
    critic_obs_size = cfg.get("critic_obs_size", None)
    agent = HierarchicalAgent(obs_size, max_destinations, hidden_size=hidden_size, critic_obs_size=critic_obs_size).to(device)
    agent.load_state_dict(checkpoint["model"])
    agent.eval()
    return agent, checkpoint, device


def checkpoint_board_dims(cfg: dict) -> tuple[int, int]:
    """``(board_h, board_w)`` of the board a checkpoint's saved config trained
    on: explicit ``board_height`` / ``board_width`` first, then the ``WxH`` in
    the board name, then the 16x17 default (checkpoints saved without a
    config)."""
    from megamek_gym.config import parse_board_dimensions
    dims = parse_board_dimensions(str(cfg.get("board") or ""))
    w = cfg.get("board_width") or (dims[0] if dims else BOARD_WIDTH)
    h = cfg.get("board_height") or (dims[1] if dims else BOARD_HEIGHT)
    return int(h), int(w)


def load_spatial_agent(checkpoint_path, board_h=None, board_w=None, device=None):
    """Load a trained SpatialHierarchicalAgent from a checkpoint file.

    ``board_h`` / ``board_w`` default to the board the checkpoint's saved
    config trained on (``checkpoint_board_dims``): the conv heads are
    board-size agnostic, so a 16x17 agent loads a 32x17 checkpoint's weights
    without complaint and then disagrees with the env's destination mask at
    the first step.  Returns (agent, checkpoint_dict, device).
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = load_checkpoint(checkpoint_path, map_location=device)
    cfg = checkpoint.get("config", checkpoint.get("args", {}))
    ckpt_h, ckpt_w = checkpoint_board_dims(cfg)
    board_h = ckpt_h if board_h is None else board_h
    board_w = ckpt_w if board_w is None else board_w
    agent = SpatialHierarchicalAgent(board_h=board_h, board_w=board_w,
                                     **spatial_agent_kwargs(cfg)).to(device)
    agent.load_state_dict(checkpoint["model"])
    agent.eval()
    return agent, checkpoint, device


def select_action(agent, obs, action_mask, device, deterministic=False):
    """Select an action using the agent for a single observation.

    Returns an int action index.
    """
    obs_t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0).to(device)
    mask_t = torch.tensor(action_mask, dtype=torch.bool).unsqueeze(0).to(device)

    with torch.no_grad():
        if deterministic:
            logits = agent.actor(obs_t)
            logits = logits.masked_fill(~mask_t, -1e8)
            return logits.argmax(dim=1).item()
        else:
            action, _, _, _ = agent.get_action_and_value(obs_t, mask_t)
            return action.item()


def masks_to_tensors(action_mask: dict, device) -> dict:
    """Tensorize an env action-mask dict (bool, batch dim added) for the two-stage agents."""
    out = {}
    for key in ("dest_mask", "facing_mask", "mode_mask", "target_mask"):
        m = action_mask.get(key)
        if m is not None:
            out[key] = torch.tensor(np.asarray(m), dtype=torch.bool).unsqueeze(0).to(device)
    return out


def select_action_greedy(agent, obs, action_mask: dict, device) -> np.ndarray:
    """Greedy (argmax per stage) action for a single observation.

    Works for SpatialHierarchicalAgent and HierarchicalAgent; passes the
    mode mask through when present (jump_mode="action").  Returns a numpy
    action in the env's MultiDiscrete layout.
    """
    obs_t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0).to(device)
    m = masks_to_tensors(action_mask, device)
    if isinstance(agent, SpatialHierarchicalAgent):
        action = agent.greedy_action(obs_t, m["dest_mask"], m["facing_mask"],
                                     mode_mask=m.get("mode_mask"),
                                     target_mask=m.get("target_mask"))
    else:
        action = agent.greedy_action(obs_t, m["dest_mask"], m["facing_mask"],
                                     target_mask=m.get("target_mask"))
    return action[0].cpu().numpy()
