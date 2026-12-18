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

``predicted_reply_mode`` chooses what the block carries of the predictor's
distribution (``docs/experiments/2026-11-11-pred-reply-distribution.md``):

* ``"argmax"`` — the four planes at the most likely hex (above);
* ``"expect"`` — the expectation of the four planes over the
  ``predicted_reply_top_k`` most likely hexes (masked softmax, weights below
  1 % dropped, renormalised): a wrong guess is hedged instead of asserted;
* ``"conf"`` — the argmax planes plus a fifth plane with the top-1
  probability (1.0 when the enemy's hex is known), so the policy can
  discount an uncertain prediction.

``known_reply_channels`` (``compute_known_replies``) writes the same block
without a predictor: the planes at the enemy's actual hex when it is known,
and on the other decisions nothing or the planes with the enemy staying where
it is (``known_reply_fill``).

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
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from megamek_gym.observation import OBS_SIZE
from megamek_gym.sim.movement import enumerate_moves
from megamek_gym.sim.princess import _hex_direction
from megamek_gym.sim.reply import (Reply, _ghost, cheapest_moves_by_hex,  # noqa: F401 (re-export)
                                    posed, reply_from_ghosts, representative_moves)


PRED_MODES = ("argmax", "expect", "conf")
ABLATE_DECISIONS = ("none", "predicted", "known", "all")
ABLATE_KINDS = ("flat", "zero", "stay")
MIN_WEIGHT = 0.01  # "expect": predicted hexes below this probability are dropped


@dataclass(frozen=True)
class PredPlanes:
    """Channel values of a predicted-reply entry that is not one hex's
    ``Reply``: the expected planes over several predicted hexes
    (``predicted_reply_mode: expect``) or the argmax planes plus the
    predictor's confidence (``conf``).  Same ``channels()`` protocol as
    ``Reply`` for the block writer."""
    values: tuple[float, ...]
    predicted: bool

    def channels(self) -> tuple[float, ...]:
        return self.values


def file_sha256(path: str) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def resolve_predictor_path(path: str, checkout: str | os.PathLike | None = None) -> tuple[str, str | None]:
    """``predicted_reply_channels`` as ``(path to open, base)``.

    Checkpoints store the predictor relative to the repo root the run trained
    in (``runs/queue__…/checkpoints/NN_<parent>.pt``), so a tool run from
    another directory, or from a git worktree without the main checkout's
    ``runs/``, would not find it.  A relative path is tried against the
    working directory first (the trainer's case: unchanged), then *checkout*
    (default: the checkout this module is imported from), then the main
    checkout's root (a git worktree shares the main checkout's ``runs/``); the
    first that is a file wins, and *base* names which ("cwd", "checkout",
    "main checkout"; "absolute" for an absolute path; None when none exists:
    the path is returned unchanged).  The file found is still checked against
    ``predicted_reply_channels_sha256`` by ``ReplyPredictor``.
    """
    p = Path(path)
    if p.is_absolute():
        return str(p), "absolute"
    if p.is_file():
        return str(p), "cwd"
    here = Path(checkout) if checkout is not None else Path(__file__).resolve().parents[2]
    bases = [("checkout", here)]
    try:
        common = subprocess.run(
            ["git", "-C", str(here), "rev-parse", "--path-format=absolute", "--git-common-dir"],
            capture_output=True, text=True, timeout=10).stdout.strip()
        if common:
            bases.append(("main checkout", Path(common).parent))
    except (OSError, subprocess.SubprocessError):
        pass
    for label, base in bases:
        cand = base / p
        if cand.is_file():
            return str(cand), label
    return path, None


class ReplyPredictor:
    """A frozen enemy-hex predictor loaded from a checkpoint with an
    auxiliary head (``aux_enemy_coef > 0``, ``enemy_reach_channels: true``).

    ``cnn_channels`` / ``jump_mode`` must match the env's layout *before*
    the predicted-reply block; the constructor checks it so a mismatched
    checkpoint fails at env construction, not silently at step time.
    """

    def __init__(self, path: str, board_h: int, board_w: int, expected_channels: int,
                 jump_mode: str, expected_sha256: str = ""):
        from megamek_gym.agent import load_spatial_agent
        stored = path
        path, base = resolve_predictor_path(path)
        if base is None:
            raise FileNotFoundError(
                f"predicted_reply_channels checkpoint not found: {stored} (tried the working "
                "directory, this checkout and the main checkout's root)")
        if expected_sha256:
            actual = file_sha256(path)
            if actual != expected_sha256.lower():
                raise ValueError(
                    f"predicted_reply_channels checkpoint {path} has sha256 {actual}, but the "
                    f"config's predicted_reply_channels_sha256 is {expected_sha256}: the file "
                    "changed since the config was written")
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
    def _logits(self, obs_prefix: np.ndarray, cand_idx: np.ndarray) -> torch.Tensor:
        """(k, H*W) enemy-hex logits per candidate, masked to the enemy's
        reachable set with each candidate's own hex excluded (stacking)."""
        obs_t = torch.as_tensor(obs_prefix[None, :self.input_size], dtype=torch.float32)
        dests = torch.as_tensor(cand_idx, dtype=torch.long)
        logits = self.agent.predict_enemy_hex(obs_t, dests)        # (k, H*W)
        logits[torch.arange(len(dests)), dests] = -1e8               # stacking
        return logits

    def predict(self, obs_prefix: np.ndarray, cand_idx: np.ndarray) -> np.ndarray:
        """(k,) predicted enemy flat hex per candidate destination (flat hex
        indices ``cand_idx``), argmax over the enemy's reachable set with each
        candidate's own hex excluded."""
        return self._logits(obs_prefix, cand_idx).argmax(1).numpy()

    def predict_dist(self, obs_prefix: np.ndarray, cand_idx: np.ndarray, top_k: int
                     ) -> tuple[np.ndarray, np.ndarray]:
        """``(hexes, probs)``, both ``(k, top_k)``: per candidate destination the
        ``top_k`` most likely enemy flat hexes (descending) and their softmax
        probabilities over the enemy's reachable set (the candidate's hex
        excluded; masked hexes have probability 0; not renormalised over the
        top-k).  Column 0 is ``predict``'s hex."""
        probs = torch.softmax(self._logits(obs_prefix, cand_idx), 1)
        p, i = probs.topk(min(top_k, probs.shape[1]), dim=1)
        return i.numpy(), p.numpy()


def enemy_legal_moves(game) -> list[dict]:
    """The enemy's legal moves this round when the RL unit moves first and
    the enemy can act (empty otherwise) — shared by the reach block and the
    predicted-reply block so the pathfinder runs once per observation."""
    opp = game.opp_unit
    if opp.destroyed or not opp.deployed or not game.rl_moves_first or opp.immobile:
        return []
    # the enemy's RL list (on a board with buildings Java's step search, as
    # the RL unit's: tests/test_other_unit_lists_java.py)
    return enumerate_moves(opp, game.board, None, allow_sprint=game.allow_sprint)


def compute_pred_replies(game, legal_moves: list[dict], predictor: ReplyPredictor,
                         obs_prefix: np.ndarray, enemy_moves: list[dict] | None = None,
                         mode: str = "argmax", top_k: int = 5,
                         ) -> tuple[dict[tuple[int, int], Reply | PredPlanes], dict[tuple[int, int], int]]:
    """Predicted-reply features for every destination hex in ``legal_moves``.

    Returns ``({(x, y): Reply | PredPlanes}, {(x, y): predicted enemy flat hex})``;
    the second map is empty when the enemy's hex was known (RL moves second)
    and holds the most likely hex in every mode (the online-accuracy
    diagnostic).  ``mode`` is ``predicted_reply_mode`` (module docstring);
    ``top_k`` is read in ``"expect"`` mode only.  Reads the game only (no
    RNG, no unit mutation).
    """
    if mode not in PRED_MODES:
        raise ValueError(f"predicted_reply_mode must be one of {PRED_MODES}, got {mode!r}")
    rl, opp = game.rl_unit, game.opp_unit
    board, los = game.board, game.obs_los_table      # the observation's line (T-023)
    rule = bool(getattr(game, "obs_los_rule", False))
    if not legal_moves or opp.destroyed or not opp.deployed:
        return {}, {}
    W = board.width
    reps = representative_moves(legal_moves, board, opp.x, opp.y)
    if enemy_moves is None:
        enemy_moves = enemy_legal_moves(game)
    out: dict[tuple[int, int], Reply | PredPlanes] = {}
    predicted: dict[tuple[int, int], int] = {}
    if not enemy_moves:
        # The enemy's hex is known: the oracle's moves-second block, with a
        # confidence of 1.0 in "conf" mode.
        opp_g = _ghost(opp, opp.x, opp.y, opp.facing, None) if game.rl_moves_first else opp
        for (hx, hy), move in reps.items():
            rl_g = posed(_ghost(rl, hx, hy, move["facing"], move), rl, move, rule, game)
            rep = reply_from_ghosts(board, los, rl_g, opp_g, False, rule)
            out[(hx, hy)] = PredPlanes(rep.channels() + (1.0,), False) if mode == "conf" else rep
        return out, predicted

    by_hex = cheapest_moves_by_hex(enemy_moves)
    keys = list(reps)
    cand_idx = np.fromiter((y * W + x for x, y in keys), dtype=np.int64, count=len(keys))
    if mode == "argmax":
        top_idx = predictor.predict(obs_prefix, cand_idx)[:, None]
        top_p = np.ones_like(top_idx, dtype=np.float64)
    else:
        top_idx, top_p = predictor.predict_dist(obs_prefix, cand_idx, top_k if mode == "expect" else 1)
    for (hx, hy), hexes, probs in zip(keys, top_idx, top_p):
        move = reps[(hx, hy)]
        rl_g = posed(_ghost(rl, hx, hy, move["facing"], move), rl, move, rule, game)
        replies: list[Reply] = []
        weights: list[float] = []
        for e_flat, p in zip(hexes, probs):
            if replies and p < MIN_WEIGHT:
                break  # probabilities descend; the most likely hex is always kept
            ey, ex = divmod(int(e_flat), W)
            em = by_hex.get((ex, ey))
            if em is None:
                # The predictor's mask is the reach block's mask channel (the same
                # destination set); only a degenerate mask lands here.
                if replies:
                    continue
                ex, ey, em = opp.x, opp.y, None
            facing = _hex_direction(ex, ey, hx, hy, board) if (ex, ey) != (hx, hy) else opp.facing
            opp_g = posed(_ghost(opp, ex, ey, facing, em), opp, em, rule, game)
            replies.append(reply_from_ghosts(board, los, rl_g, opp_g, True, rule))
            weights.append(float(p))
        top = replies[0]
        predicted[(hx, hy)] = top.y * W + top.x
        if mode == "argmax":
            out[(hx, hy)] = top
        elif mode == "conf":
            out[(hx, hy)] = PredPlanes(top.channels() + (weights[0],), True)
        else:
            w = np.asarray(weights) / sum(weights)
            mix = np.asarray([r.channels() for r in replies]).T @ w
            out[(hx, hy)] = PredPlanes(tuple(float(v) for v in mix), True)
    return out, predicted


KNOWN_FILLS = ("zero", "stay")


def compute_known_replies(game, legal_moves: list[dict], fill: str = "zero", flag: bool = False,
                          enemy_moves: list[dict] | None = None,
                          ) -> dict[tuple[int, int], Reply | PredPlanes]:
    """The ``known_reply_channels`` block: the predicted-reply block's planes
    without a predictor (docs/experiments/2026-12-08-known-reply.md).

    The decision's class is the predicted-reply block's own: *known* when the
    enemy has no move left before the firing phase (``enemy_moves`` empty: the
    RL unit moves second, or the enemy is immobile / has no legal move) --
    the planes at its actual hex, exactly the entries ``compute_pred_replies``
    writes there; *pending* otherwise (the enemy moves after the RL unit) --
    ``fill``: ``"zero"`` nothing (``{}``: the block stays zero), ``"stay"`` the
    planes with the enemy ghosted at its current hex, facing, no movement (the
    ``predicted_reply_ablate`` ``stay`` block).  ``flag`` appends a fifth
    value, 1.0 on known and 0.0 on pending decisions (written at the
    destination hexes; zero elsewhere).  ``enemy_moves`` as in
    ``compute_pred_replies`` (None enumerates here).  Reads the game only (no
    RNG, no unit mutation); honours ``game.obs_los_rule`` as the predicted-reply
    block does."""
    if fill not in KNOWN_FILLS:
        raise ValueError(f"known_reply_fill must be one of {KNOWN_FILLS}, got {fill!r}")
    opp = game.opp_unit
    if not legal_moves or opp.destroyed or not opp.deployed:
        return {}
    if enemy_moves is None:
        enemy_moves = enemy_legal_moves(game)
    known = not enemy_moves
    if not known and fill == "zero":
        return {}
    out, _ = compute_pred_replies(game, legal_moves, None, None, enemy_moves=[])
    if known and not flag:
        return out
    tail = ((1.0 if known else 0.0),) if flag else ()
    return {k: PredPlanes(r.channels() + tail, not known) for k, r in out.items()}


def ablate_pred_replies(feats: dict, which: str, kind: str, planes, game=None,
                        legal_moves: list[dict] | None = None,
                        predictor: ReplyPredictor | None = None,
                        obs_prefix: np.ndarray | None = None,
                        ) -> tuple[dict, bool]:
    """Eval-only diagnostic ``predicted_reply_ablate`` (docs/experiments/
    2026-12-07-pred-ablate.md): the block's entries ``feats`` (from
    ``compute_pred_replies``) with ``planes`` ablated when the observation is of
    the class ``which``.  Returns ``(entries, ablated)``; ``feats`` is not
    modified.

    The class is the block's own: *predicted* when its entries came from the
    predictor (``.predicted``: the RL unit moves first and the enemy can move),
    *known* otherwise (the enemy's hex known).  ``kind``:

    * ``"flat"`` — each ablated plane takes, at every destination, its mean
      over this observation's destinations;
    * ``"zero"`` — each ablated plane 0 (the off-destination value);
    * ``"stay"`` (predicted observations only) — the ablated planes take the
      values of the block computed with the enemy at its current hex, facing,
      no movement (``compute_pred_replies`` with no enemy move: the block
      written when the enemy cannot move); needs ``game`` / ``legal_moves`` /
      ``predictor`` / ``obs_prefix``.

    Entries come back as ``PredPlanes`` keeping their ``predicted`` flag."""
    if which == "none" or not feats:
        return feats, False
    predicted = next(iter(feats.values())).predicted
    if which != "all" and (which == "predicted") != bool(predicted):
        return feats, False
    if kind == "stay" and not predicted:
        return feats, False
    planes = tuple(sorted(set(int(p) for p in planes)))
    keys = list(feats)
    vals = np.asarray([feats[k].channels() for k in keys], dtype=np.float64)
    if any(p < 0 or p >= vals.shape[1] for p in planes):
        raise ValueError(f"predicted_reply_ablate_planes {planes} outside the block's "
                         f"{vals.shape[1]} planes")
    new = vals.copy()
    cols = list(planes)
    if kind == "flat":
        new[:, cols] = vals[:, cols].mean(axis=0)
    elif kind == "zero":
        new[:, cols] = 0.0
    elif kind == "stay":
        stay, _ = compute_pred_replies(game, legal_moves, predictor, obs_prefix, enemy_moves=[])
        svals = np.asarray([stay[k].channels() for k in keys], dtype=np.float64)
        new[:, cols] = svals[:, cols]
    else:
        raise ValueError(f"predicted_reply_ablate_kind must be one of {ABLATE_KINDS}, got {kind!r}")
    return ({k: PredPlanes(tuple(float(v) for v in row), bool(predicted))
             for k, row in zip(keys, new)}, True)
