"""Predicted-reply channels (``predicted_reply_channels``).

The reply oracle (``reply.py``) hands the policy, per candidate destination,
the *consequence* of the opponent's reply — distance, LOS and the expected
exchange at the firing phase — computed from Princess's deterministic
``select_move``.  That is an opponent-specific oracle.  This module derives
the same four planes from a **learned** opponent model instead: a frozen
``EnemyHexHead`` (``megamek_gym.agent``) pre-trained with ``aux_enemy_coef``
on what the opponent actually did, which predicts, for every candidate
destination, which hex the enemy picks when the RL unit stands there.  The
predictor is a checkpoint path, so it is opponent-agnostic by construction:
retrain it against a different opponent (or a self-play copy) and nothing
else changes.

Per observation on RL-moves-first rounds:

1. the predictor's own input is the observation prefix (the predicted-reply
   block is the last block, so everything before it is exactly the layout
   the predictor was trained on: base | jump | reach);
2. one encoder pass and one batched head pass give masked logits over the
   enemy's reachable set for every candidate destination
   (``SpatialHierarchicalAgent.predict_enemy_hex``); the candidate's own hex
   is excluded (stacking); the argmax is the predicted enemy hex;
3. the enemy is ghosted at that hex — facing toward the candidate, movement
   state of its cheapest legal move there — and ``reply.reply_from_ghosts``
   computes the four planes exactly as the oracle does.

When the RL unit moves second (or the enemy is shut down) the enemy's hex is
known and the planes are the oracle's moves-second planes; the predictor is
not consulted.

Approximations beyond the oracle's: the enemy's facing and movement
modifiers at the predicted hex are guessed (toward the candidate; cheapest
move), where the oracle takes them from Princess's chosen path.  The env
reports whether the prediction for the destination the agent then chose
matched the enemy's actual hex (``info["pred_reply_hit"]`` /
``info["pred_reply_valid"]``) so the predictor's online accuracy under the
trained policy's state distribution is logged (``charts/pred_reply_acc``).
"""

from __future__ import annotations

import multiprocessing
import os

import numpy as np
import torch

from megamek_gym.observation import OBS_SIZE
from megamek_gym.sim.movement import enumerate_moves
from megamek_gym.sim.princess import _hex_direction
from megamek_gym.sim.reply import Reply, _ghost, reply_from_ghosts, representative_moves


class ReplyPredictor:
    """A frozen enemy-hex predictor loaded from a checkpoint with an
    auxiliary head (``aux_enemy_coef > 0``, ``enemy_reach_channels: true``).

    ``cnn_channels`` / ``jump_mode`` must match the env's layout *before*
    the predicted-reply block; the constructor checks it so a mismatched
    checkpoint fails at env construction, not silently at step time.
    """

    def __init__(self, path: str, board_h: int, board_w: int, expected_channels: int,
                 jump_mode: str):
        from megamek_gym.agent import load_spatial_agent
        if not os.path.exists(path):
            raise FileNotFoundError(f"predicted_reply_channels checkpoint not found: {path}")
        if multiprocessing.parent_process() is not None:
            # An env worker (AsyncVectorEnv): a tiny forward pass per step must not
            # spin up a per-process intra-op thread pool next to the trainer's.
            torch.set_num_threads(1)
        agent, ckpt, _ = load_spatial_agent(path, board_h=board_h, board_w=board_w,
                                            device=torch.device("cpu"))
        cfg = ckpt.get("config", {})
        if agent.aux_head is None:
            raise ValueError(f"predicted_reply_channels checkpoint {path} has no auxiliary "
                             "enemy head (train it with aux_enemy_coef > 0)")
        if agent.enemy_mask_channel is None:
            raise ValueError(f"predicted_reply_channels checkpoint {path} was trained without "
                             "enemy_reach_channels (the predictor needs the reach mask)")
        if agent.cnn_channels != expected_channels or cfg.get("jump_mode", "heuristic") != jump_mode:
            raise ValueError(
                f"predicted_reply_channels checkpoint {path} expects {agent.cnn_channels} board "
                f"channels / jump_mode {cfg.get('jump_mode', 'heuristic')!r}; the env's layout "
                f"before the predicted-reply block is {expected_channels} / {jump_mode!r}")
        for p in agent.parameters():
            p.requires_grad_(False)
        self.agent = agent.eval()
        self.path = path
        self.n_hexes = board_h * board_w
        self.input_size = OBS_SIZE + agent.board_channel_size

    @torch.no_grad()
    def predict(self, obs_prefix: np.ndarray, cand_idx: np.ndarray) -> np.ndarray:
        """(k,) predicted enemy flat hex per candidate destination (flat hex
        indices ``cand_idx``), argmax over the enemy's reachable set with each
        candidate's own hex excluded."""
        obs_t = torch.as_tensor(obs_prefix[None, :self.input_size], dtype=torch.float32)
        dests = torch.as_tensor(cand_idx, dtype=torch.long)
        logits = self.agent.predict_enemy_hex(obs_t, dests)        # (k, H*W)
        logits[torch.arange(len(dests)), dests] = -1e8               # stacking
        return logits.argmax(1).numpy()


def enemy_legal_moves(game) -> list[dict]:
    """The enemy's legal moves this round when the RL unit moves first and
    the enemy can act (empty otherwise) — shared by the reach block and the
    predicted-reply block so the pathfinder runs once per observation."""
    opp = game.opp_unit
    if opp.destroyed or not opp.deployed or not game.rl_moves_first or opp.shutdown:
        return []
    return enumerate_moves(opp, game.board, None, allow_sprint=game.allow_sprint)


def cheapest_moves_by_hex(moves: list[dict]) -> dict[tuple[int, int], dict]:
    """One move per destination hex: ground over jump, then lowest MP."""
    best: dict[tuple[int, int], dict] = {}
    for m in moves:
        key = (m["dest_x"], m["dest_y"])
        rank = (1 if (m.get("is_jump") or m.get("jumping")) else 0, m.get("mp_used", 0))
        cur = best.get(key)
        if cur is None or rank < cur[0]:
            best[key] = (rank, m)
    return {k: v[1] for k, v in best.items()}


def compute_pred_replies(game, legal_moves: list[dict], predictor: ReplyPredictor,
                         obs_prefix: np.ndarray, enemy_moves: list[dict] | None = None,
                         ) -> tuple[dict[tuple[int, int], Reply], dict[tuple[int, int], int]]:
    """Predicted-reply features for every destination hex in ``legal_moves``.

    Returns ``({(x, y): Reply}, {(x, y): predicted enemy flat hex})``; the
    second map is empty when the enemy's hex was known (RL moves second).
    Reads the game only (no RNG, no unit mutation).
    """
    rl, opp = game.rl_unit, game.opp_unit
    board, los = game.board, game.los_table
    if not legal_moves or opp.destroyed or not opp.deployed:
        return {}, {}
    W = board.width
    reps = representative_moves(legal_moves, board, opp.x, opp.y)
    if enemy_moves is None:
        enemy_moves = enemy_legal_moves(game)
    out: dict[tuple[int, int], Reply] = {}
    predicted: dict[tuple[int, int], int] = {}
    if not enemy_moves:
        opp_g = _ghost(opp, opp.x, opp.y, opp.facing, None) if game.rl_moves_first else opp
        for (hx, hy), move in reps.items():
            rl_g = _ghost(rl, hx, hy, move["facing"], move)
            out[(hx, hy)] = reply_from_ghosts(board, los, rl_g, opp_g, False)
        return out, predicted

    by_hex = cheapest_moves_by_hex(enemy_moves)
    keys = list(reps)
    cand_idx = np.fromiter((y * W + x for x, y in keys), dtype=np.int64, count=len(keys))
    pred_idx = predictor.predict(obs_prefix, cand_idx)
    for (hx, hy), move, e_flat in zip(keys, (reps[k] for k in keys), pred_idx):
        ey, ex = divmod(int(e_flat), W)
        em = by_hex.get((ex, ey))
        if em is None:
            # The predictor's mask is the reach block's mask channel (the same
            # destination set); only a degenerate mask lands here.
            ex, ey, em = opp.x, opp.y, None
        facing = _hex_direction(ex, ey, hx, hy, board) if (ex, ey) != (hx, hy) else opp.facing
        opp_g = _ghost(opp, ex, ey, facing, em)
        rl_g = _ghost(rl, hx, hy, move["facing"], move)
        out[(hx, hy)] = reply_from_ghosts(board, los, rl_g, opp_g, True)
        predicted[(hx, hy)] = ey * W + ex
    return out, predicted
