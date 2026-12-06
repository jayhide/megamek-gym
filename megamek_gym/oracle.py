"""Greedy 1-ply search oracle and per-decision regret.

At each RL movement decision of a sim game, clone the ``Game``, try a set of
candidate actions (policy top-k hexes, alternative facings at the agent's
hex, random legal moves), and score each candidate by the win fraction of M
rollouts.  Rollouts sample real dice from an independent per-rollout RNG,
with the trained policy acting greedily on the RL side and Princess opposing,
so the score estimates P(win | action) directly.

Outputs per decision: the value of the agent's action, the best candidate,
and their difference (regret).  Best-of-k selection is optimistically biased,
so the best candidate and the agent's action are re-scored with a fresh batch
of rollouts and regret is reported from the re-scored values.

Two drive modes decide which action the live game plays:
  agent  — the agent's greedy action; regret is measured along the agent's
           own trajectory (where is the policy wrong?).
  oracle — the best candidate; the live win rate is the oracle's win rate
           (an empirical upper bound for this policy's rollouts).

The live game's RNG is never touched by the search.  See
docs/benchmarking.md ("Search Oracle") and search_oracle.py for the CLI.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import random
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean, median

import numpy as np
import torch

from megamek_gym.agent import load_spatial_agent
from megamek_gym.config import MegaMekConfig
from megamek_gym.sim.env import EncodedState, MegaMekSimEnv
from megamek_gym.sim.game import Game

OUTCOMES = ("WIN", "LOSS", "DRAW")
RANGE_BANDS = (("adjacent", 1, 1), ("short", 2, 3), ("medium", 4, 6),
               ("long", 7, 9), ("far", 10, 10 ** 6))
ROUND_BUCKETS = (("1-3", 1, 3), ("4-6", 4, 6), ("7-10", 7, 10), ("11+", 11, 10 ** 6))
HP_BUCKETS = (("0-25%", 0.0, 0.25), ("25-50%", 0.25, 0.5),
              ("50-75%", 0.5, 0.75), ("75-100%", 0.75, 1.01))


# ---------------------------------------------------------------------------
# Config and records
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class OracleConfig:
    k: int = 8                    # policy top-k hexes (each with its greedy facing)
    n_random: int = 4             # random legal (hex[, mode], facing) candidates
    rollouts: int = 32            # M rollouts per candidate
    rescore: bool = True          # re-score best + agent with a fresh batch of rollouts
    rescore_rollouts: int | None = None  # rollouts per rescored candidate (None = ``rollouts``)
    drive: str = "agent"          # "agent" | "oracle": which action the live game plays
    max_rollout_rounds: int = 40  # rounds a rollout may advance before it is capped (scored 0)
    facing_alts: bool = True      # every other legal facing at the agent's hex
    forward_chunk: int = 64       # policy forward batch size during rollouts
    seed: int = 1

    def __post_init__(self):
        if self.drive not in ("agent", "oracle"):
            raise ValueError(f"drive must be 'agent' or 'oracle', got {self.drive!r}")
        if self.k < 1 or self.rollouts < 1 or self.max_rollout_rounds < 1:
            raise ValueError("k, rollouts and max_rollout_rounds must be >= 1")
        if self.rescore_rollouts is not None and self.rescore_rollouts < 1:
            raise ValueError("rescore_rollouts must be >= 1 (or None to reuse rollouts)")

    @property
    def n_rescore(self) -> int:
        """Rollouts per rescored candidate (best + agent).

        Rescoring the two candidates that define the label with more rollouts
        than the initial k-way screen tightens the rescored best − agent
        difference (SE ≈ sqrt(2 p(1-p) / n)) at a cost that grows only with
        two candidates, not k.
        """
        return self.rollouts if self.rescore_rollouts is None else self.rescore_rollouts


@dataclass
class Score:
    wins: int = 0
    draws: int = 0
    losses: int = 0
    capped: int = 0

    @property
    def n(self) -> int:
        return self.wins + self.draws + self.losses + self.capped

    @property
    def value(self) -> float:
        return self.wins / self.n if self.n else 0.0

    def add(self, outcome: str | None) -> None:
        if outcome == "WIN":
            self.wins += 1
        elif outcome == "LOSS":
            self.losses += 1
        elif outcome == "DRAW":
            self.draws += 1
        else:
            self.capped += 1

    def to_dict(self) -> dict:
        return {"wins": self.wins, "draws": self.draws, "losses": self.losses,
                "capped": self.capped, "n": self.n, "value": round(self.value, 4)}


@dataclass
class Candidate:
    hex: int
    x: int
    y: int
    facing: int
    mode: int | None
    target: int | None
    move_idx: int
    source: str                   # "agent" | "topk" | "facing_alt" | "random"
    rank: int | None = None       # position in the policy top-k (None for others)
    dest_logit: float | None = None
    score: Score = field(default_factory=Score)
    rescored: Score | None = None
    situation: dict = field(default_factory=dict)

    @property
    def key(self) -> tuple:
        return (self.hex, self.mode, self.facing)

    @property
    def value(self) -> float:
        return self.score.value

    @property
    def final_value(self) -> float:
        return self.rescored.value if self.rescored is not None else self.value

    def action(self) -> np.ndarray:
        parts = [self.hex]
        if self.mode is not None:
            parts.append(self.mode)
        parts.append(self.facing)
        if self.target is not None:
            parts.append(self.target)
        return np.array(parts, dtype=np.int64)

    def to_dict(self) -> dict:
        d = {"hex": self.hex, "x": self.x, "y": self.y, "mode": self.mode,
             "facing": self.facing, "target": self.target, "move_idx": self.move_idx,
             "source": self.source, "rank": self.rank,
             "dest_logit": None if self.dest_logit is None else round(self.dest_logit, 4)}
        d.update(self.score.to_dict())
        d["rescored"] = self.rescored.to_dict() if self.rescored is not None else None
        d["situation"] = self.situation
        return d


@dataclass
class DecisionRecord:
    game: int
    decision: int
    round: int
    rl_moves_first: bool
    n_legal_moves: int
    n_legal_hexes: int
    state: dict
    candidates: list[Candidate]
    agent_cand: int
    best_cand: int
    played_cand: int
    seconds: float

    @property
    def agent(self) -> Candidate:
        return self.candidates[self.agent_cand]

    @property
    def best(self) -> Candidate:
        return self.candidates[self.best_cand]

    @property
    def regret(self) -> float:
        return self.best.final_value - self.agent.final_value

    @property
    def regret_initial(self) -> float:
        return self.best.value - self.agent.value

    @property
    def best_differs_by(self) -> str:
        if self.best_cand == self.agent_cand:
            return "none"
        if self.best.hex == self.agent.hex and self.best.mode == self.agent.mode:
            return "facing"
        return "hex"

    @property
    def agent_rank(self) -> int:
        """Rank (0 = best) of the agent's action by initial value; ties favour the agent."""
        return sum(1 for c in self.candidates if c.value > self.agent.value)

    def to_dict(self) -> dict:
        return {
            "game": self.game, "decision": self.decision, "round": self.round,
            "rl_moves_first": self.rl_moves_first,
            "n_legal_moves": self.n_legal_moves, "n_legal_hexes": self.n_legal_hexes,
            "state": self.state,
            "candidates": [c.to_dict() for c in self.candidates],
            "agent_cand": self.agent_cand, "best_cand": self.best_cand,
            "agent_value": round(self.agent.value, 4),
            "best_value": round(self.best.value, 4),
            "agent_value_rescored": None if self.agent.rescored is None else round(self.agent.rescored.value, 4),
            "best_value_rescored": None if self.best.rescored is None else round(self.best.rescored.value, 4),
            "regret": round(self.regret, 4),
            "regret_initial": round(self.regret_initial, 4),
            "agent_rank": self.agent_rank,
            "best_source": self.best.source,
            "best_differs_by": self.best_differs_by,
            "played_cand": self.played_cand,
            "seconds": round(self.seconds, 2),
        }


# ---------------------------------------------------------------------------
# Seeds and situation features
# ---------------------------------------------------------------------------

def derive_seed(master: int, *parts) -> int:
    """Deterministic 64-bit seed from a master seed and a tuple of indices/labels."""
    digest = hashlib.blake2b(repr((master, *parts)).encode(), digest_size=8).digest()
    return int.from_bytes(digest, "big")


def _bucket(value, buckets) -> str:
    for name, lo, hi in buckets:
        if lo <= value <= hi:
            return name
    return buckets[-1][0] if value > buckets[-1][2] else buckets[0][0]


def range_band(distance: int) -> str:
    return _bucket(distance, RANGE_BANDS)


def unit_hp_fraction(unit) -> float:
    total = sum(f + r + i for (f, r, i) in unit.template.armor.values())
    current = sum(sum(loc) for loc in unit.armor)
    return current / total if total else 0.0


def nearest_alive_enemy(game: Game):
    alive = [o for o in game.opp_units if not o.destroyed and o.deployed]
    if not alive:
        return None
    rl = game.rl_unit
    return min(alive, key=lambda o: game.board.hex_distance(rl.x, rl.y, o.x, o.y))


def facing_relative(board, x: int, y: int, facing: int, enemy) -> int:
    """0 = facing the enemy, 3 = back to the enemy (hex-side distance from ideal)."""
    ideal = round(board.hex_bearing(x, y, enemy.x, enemy.y) / 60.0) % 6
    d = abs(facing - ideal)
    return min(d, 6 - d)


def state_features(game: Game) -> dict:
    rl = game.rl_unit
    enemy = nearest_alive_enemy(game)
    return {
        "rl_x": rl.x, "rl_y": rl.y, "rl_facing": rl.facing,
        "rl_prone": bool(rl.prone),
        "dist_to_enemy": game.board.hex_distance(rl.x, rl.y, enemy.x, enemy.y) if enemy else None,
        "own_hp_frac": round(unit_hp_fraction(rl), 4),
        "enemy_hp_frac": round(unit_hp_fraction(enemy), 4) if enemy else None,
        "enemies_alive": sum(1 for o in game.opp_units if not o.destroyed),
    }


def situation_features(game: Game, move: dict, enemy) -> dict:
    """Features of one candidate move, relative to the nearest alive enemy."""
    board = game.board
    rl = game.rl_unit
    dx, dy = move["dest_x"], move["dest_y"]
    feats = {
        "is_jump": bool(move.get("is_jump", False)),
        "mp_used": int(move.get("mp_used", 0)),
        "has_los": bool(move.get("has_los", False)),
        "elev": board.elevation(dx, dy),
    }
    if enemy is None:
        feats.update({"dist_after": None, "range_band": None, "approach": None, "facing_rel": None})
        return feats
    dist_now = board.hex_distance(rl.x, rl.y, enemy.x, enemy.y)
    dist_after = board.hex_distance(dx, dy, enemy.x, enemy.y)
    feats["dist_after"] = dist_after
    feats["range_band"] = range_band(dist_after)
    feats["approach"] = ("closes" if dist_after < dist_now
                         else "opens" if dist_after > dist_now else "holds")
    feats["facing_rel"] = facing_relative(board, dx, dy, move.get("facing", 0), enemy)
    return feats


# ---------------------------------------------------------------------------
# Reading stored oracle records (runs/<run>/oracle/oracle_<ts>.json + _decisions.jsonl)
# ---------------------------------------------------------------------------

def candidate_action(c: dict) -> np.ndarray:
    """Env action array for a candidate dict (same layout as ``Candidate.action``)."""
    parts = [c["hex"]]
    if c.get("mode") is not None:
        parts.append(c["mode"])
    parts.append(c["facing"])
    if c.get("target") is not None:
        parts.append(c["target"])
    return np.array(parts, dtype=np.int64)


def group_decisions(decisions: list[dict]) -> dict[int, list[dict]]:
    """Decision dicts grouped by game index, in record order."""
    by_game: dict[int, list[dict]] = {}
    for d in decisions:
        by_game.setdefault(int(d["game"]), []).append(d)
    return by_game


def read_oracle_record(json_path) -> tuple[dict, list[dict]]:
    """(summary record, decision dicts) for an ``oracle_<ts>.json`` path."""
    json_path = Path(json_path)
    record = json.loads(json_path.read_text())
    jsonl = json_path.with_name(json_path.name[: -len(".json")] + "_decisions.jsonl")
    if not jsonl.exists():
        raise FileNotFoundError(f"decision file not found: {jsonl}")
    decisions = [json.loads(line) for line in jsonl.read_text().splitlines() if line.strip()]
    expected = record.get("summary", {}).get("decisions")
    if expected is not None and expected != len(decisions):
        raise ValueError(f"{jsonl}: {len(decisions)} decisions, summary says {expected}")
    return record, decisions


# ---------------------------------------------------------------------------
# Worker: env + agent, candidate generation, rollouts
# ---------------------------------------------------------------------------

class OracleWorker:
    """One env + one agent, reused across games and rollouts in a process."""

    def __init__(self, env: MegaMekSimEnv, agent, mm_cfg: MegaMekConfig, cfg: OracleConfig):
        self.env = env
        self.agent = agent
        self.mm_cfg = mm_cfg
        self.cfg = cfg
        self.device = torch.device("cpu")
        self.jump_action = mm_cfg.jump_mode == "action"
        self.agent_firing = mm_cfg.firing_mode == "agent_target"

    @classmethod
    def create(cls, mm_cfg: MegaMekConfig, checkpoint_path, cfg: OracleConfig) -> "OracleWorker":
        if mm_cfg.backend != "sim":
            raise ValueError("search oracle requires backend='sim'")
        env = MegaMekSimEnv(config=mm_cfg)
        agent, _, _ = load_spatial_agent(
            checkpoint_path,
            board_h=mm_cfg.resolved_board_height, board_w=mm_cfg.resolved_board_width,
            device=torch.device("cpu"))
        return cls(env, agent, mm_cfg, cfg)

    # -- policy -------------------------------------------------------------

    def _mask_tensors(self, masks_list: list[dict]) -> dict:
        out = {}
        for key in ("dest_mask", "facing_mask", "mode_mask", "target_mask"):
            if key in masks_list[0]:
                out[key] = torch.from_numpy(np.stack([m[key] for m in masks_list]))
        return out

    def greedy_actions(self, encs: list[EncodedState]) -> np.ndarray:
        """Greedy actions for a list of encoded states, chunked forward passes."""
        results = []
        chunk = max(1, self.cfg.forward_chunk)
        for start in range(0, len(encs), chunk):
            part = encs[start:start + chunk]
            obs = torch.from_numpy(np.stack([e.obs for e in part])).float()
            m = self._mask_tensors([e.masks for e in part])
            acts = self.agent.greedy_action(obs, m["dest_mask"], m["facing_mask"],
                                            mode_mask=m.get("mode_mask"),
                                            target_mask=m.get("target_mask"))
            results.append(acts.numpy())
        return np.concatenate(results, axis=0)

    def top_k(self, enc: EncodedState, k: int):
        obs = torch.from_numpy(enc.obs).float().unsqueeze(0)
        m = self._mask_tensors([enc.masks])
        actions, logits, valid = self.agent.top_k_actions(
            obs, m["dest_mask"], m["facing_mask"], k,
            mode_mask=m.get("mode_mask"), target_mask=m.get("target_mask"))
        return actions[0].numpy(), logits[0].numpy(), valid[0].numpy()

    def greedy_targets(self, enc: EncodedState, hexes: list[int]) -> list[int | None]:
        """Agent's greedy fire target at each hex (agent_firing only)."""
        if not self.agent_firing or not hexes:
            return [None] * len(hexes)
        obs = torch.from_numpy(enc.obs).float().unsqueeze(0)
        m = self._mask_tensors([enc.masks])
        base, board = self.agent._split_obs(obs)
        with torch.no_grad():
            feats = self.agent.spatial_encoder(board)
            acts = self.agent._complete_actions(
                base, feats, torch.tensor([hexes]), m["facing_mask"],
                mode_mask=m.get("mode_mask"), target_mask=m.get("target_mask"))
        return [int(t) for t in acts[0, :, -1].tolist()]

    # -- candidates ---------------------------------------------------------

    def _decode(self, action) -> tuple[int, int | None, int, int | None]:
        i = 0
        hex_idx = int(action[i]); i += 1
        mode = None
        if self.jump_action:
            mode = int(action[i]); i += 1
        facing = int(action[i]); i += 1
        target = int(action[i]) if self.agent_firing else None
        return hex_idx, mode, facing, target

    def _make(self, game: Game, enc: EncodedState, hex_idx, mode, facing, target,
              source, rank=None, dest_logit=None) -> Candidate:
        w = self.env.board_width
        action = [hex_idx] + ([mode] if mode is not None else []) + [facing] + \
                 ([target] if target is not None else [])
        move_idx, fire_target = self.env.move_index_for(enc.lookup, np.array(action))
        n_moves = len(game._cached_rl_moves)
        if not (0 <= move_idx < n_moves):
            raise RuntimeError(f"candidate move index {move_idx} out of range [0, {n_moves})")
        return Candidate(hex=hex_idx, x=hex_idx % w, y=hex_idx // w, facing=facing,
                         mode=mode, target=fire_target, move_idx=move_idx, source=source,
                         rank=rank, dest_logit=dest_logit)

    def make_candidates(self, game: Game, enc: EncodedState, rng: random.Random) -> list[Candidate]:
        """Agent action first, then top-k, facing alternatives, random moves (deduped)."""
        cfg = self.cfg
        actions, logits, valid = self.top_k(enc, cfg.k)
        cands: list[Candidate] = []
        seen: set[tuple] = set()

        def add(c: Candidate) -> bool:
            if c.key in seen:
                return False
            seen.add(c.key)
            cands.append(c)
            return True

        for rank in range(len(actions)):
            if not valid[rank]:
                break
            hex_idx, mode, facing, target = self._decode(actions[rank])
            add(self._make(game, enc, hex_idx, mode, facing, target,
                           "agent" if rank == 0 else "topk", rank=rank,
                           dest_logit=float(logits[rank])))
        if not cands:
            raise RuntimeError("no legal candidate actions")
        agent = cands[0]

        if cfg.facing_alts:
            for key in enc.lookup:
                x, y, f = key[0], key[1], key[2]
                mode = key[3] if self.jump_action else None
                if (x, y) == (agent.x, agent.y) and mode == agent.mode and f != agent.facing:
                    add(self._make(game, enc, agent.hex, mode, f, agent.target, "facing_alt"))

        if cfg.n_random > 0:
            keys = [k for k in enc.lookup
                    if (k[1] * self.env.board_width + k[0],
                        k[3] if self.jump_action else None, k[2]) not in seen]
            rng.shuffle(keys)
            picked = keys[:cfg.n_random]
            hexes = [k[1] * self.env.board_width + k[0] for k in picked]
            targets = self.greedy_targets(enc, hexes)
            for key, hex_idx, target in zip(picked, hexes, targets):
                mode = key[3] if self.jump_action else None
                add(self._make(game, enc, hex_idx, mode, key[2], target, "random"))

        enemy = nearest_alive_enemy(game)
        for c in cands:
            c.situation = situation_features(game, game._cached_rl_moves[c.move_idx], enemy)
        return cands

    # -- rollouts -----------------------------------------------------------

    def run_rollouts(self, root: Game, cands: list[Candidate], seeds: list[list[int]]) -> list[Score]:
        """Score each candidate by rollouts from ``root`` (lockstep, batched policy).

        seeds[c][r] is the RNG seed for rollout r of candidate c.  The first
        step of each rollout applies the candidate's move; later steps use the
        agent's greedy action.  A rollout that reaches ``max_rollout_rounds``
        without ending is scored as capped.
        """
        scores = [Score() for _ in cands]
        active: list[tuple[int, Game, dict, int]] = []  # (cand_idx, clone, obs_dict, rounds)
        for ci, cand in enumerate(cands):
            for seed in seeds[ci]:
                clone = root.clone(seed)
                obs_dict = clone.step(cand.move_idx, fire_target=cand.target)
                active.append((ci, clone, obs_dict, 1))

        max_rounds = self.cfg.max_rollout_rounds
        while active:
            still: list[tuple[int, Game, dict, int]] = []
            for ci, clone, obs_dict, rounds in active:
                if clone.terminated or clone.truncated:
                    scores[ci].add(clone.game_outcome)
                elif rounds >= max_rounds:
                    scores[ci].add(None)
                else:
                    still.append((ci, clone, obs_dict, rounds))
            if not still:
                break
            encs = [self.env.encode_game(clone, obs_dict) for _, clone, obs_dict, _ in still]
            actions = self.greedy_actions(encs)
            active = []
            for (ci, clone, _, rounds), enc, action in zip(still, encs, actions):
                move_idx, fire_target = self.env.move_index_for(enc.lookup, action)
                obs_dict = clone.step(move_idx, fire_target=fire_target)
                active.append((ci, clone, obs_dict, rounds + 1))
        return scores

    def score_decision(self, game: Game, enc: EncodedState, game_idx: int,
                       decision_idx: int) -> DecisionRecord:
        cfg = self.cfg
        t0 = time.perf_counter()
        rng_state = game.rng.getstate()
        cand_rng = random.Random(derive_seed(cfg.seed, game_idx, decision_idx, "cand"))
        cands = self.make_candidates(game, enc, cand_rng)

        seeds = [[derive_seed(cfg.seed, game_idx, decision_idx, ci, r, 0)
                  for r in range(cfg.rollouts)] for ci in range(len(cands))]
        for cand, score in zip(cands, self.run_rollouts(game, cands, seeds)):
            cand.score = score

        best_idx = max(range(len(cands)), key=lambda i: (cands[i].value, -i))
        if cfg.rescore:
            idxs = [best_idx] if best_idx == 0 else [best_idx, 0]
            seeds = [[derive_seed(cfg.seed, game_idx, decision_idx, ci, r, 1)
                      for r in range(cfg.n_rescore)] for ci in idxs]
            for ci, score in zip(idxs, self.run_rollouts(game, [cands[i] for i in idxs], seeds)):
                cands[ci].rescored = score

        if game.rng.getstate() != rng_state:
            raise RuntimeError("search touched the live game's RNG")

        played = 0 if cfg.drive == "agent" else best_idx
        return DecisionRecord(
            game=game_idx, decision=decision_idx, round=game.round,
            rl_moves_first=game.rl_moves_first,
            n_legal_moves=len(game._cached_rl_moves),
            n_legal_hexes=int(enc.masks["dest_mask"].sum()),
            state=state_features(game), candidates=cands,
            agent_cand=0, best_cand=best_idx, played_cand=played,
            seconds=time.perf_counter() - t0)

    # -- live game ----------------------------------------------------------

    def play_game(self, game_idx: int, on_decision=None) -> dict:
        """Play one live game; returns a game record with per-decision dicts."""
        env = self.env
        seed = derive_seed(self.cfg.seed, "live", game_idx)
        obs, info = env.reset(seed=seed)
        decisions: list[DecisionRecord] = []
        done = False
        while not done:
            enc = EncodedState(obs=obs, masks=info["action_mask"], lookup=env._hex_move_lookup)
            rec = self.score_decision(env._game, enc, game_idx, len(decisions))
            decisions.append(rec)
            if on_decision is not None:
                on_decision(rec)
            obs, _, terminated, truncated, info = env.step(rec.candidates[rec.played_cand].action())
            done = terminated or truncated
        outcome = {1: "WIN", -1: "LOSS", 0: "DRAW"}.get(info.get("game_outcome", 0), "DRAW")
        record = {"game": game_idx, "seed": seed, "outcome": outcome,
                  "rounds": int(info.get("game_rounds", env._game.round)),
                  "decisions": [d.to_dict() for d in decisions]}
        return record


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

def _breakdown(decisions: list[dict], key_fn) -> dict:
    groups: dict[str, list[dict]] = {}
    for d in decisions:
        k = key_fn(d)
        if k is None:
            continue
        groups.setdefault(str(k), []).append(d)
    out = {}
    for k, ds in sorted(groups.items()):
        out[k] = {"n": len(ds),
                  "mean_regret": round(mean(d["regret"] for d in ds), 4),
                  "mean_agent_value": round(mean(d["agent_value"] for d in ds), 4),
                  "mean_best_value": round(mean(d["best_value"] for d in ds), 4)}
    return out


def _agent_situation(d: dict, key: str):
    return d["candidates"][d["agent_cand"]]["situation"].get(key)


def summarize(games: list[dict]) -> dict:
    decisions = [d for g in games for d in g["decisions"]]
    n_games = len(games)
    outcomes = [g["outcome"] for g in games]
    wins, losses, draws = (outcomes.count(o) for o in OUTCOMES)
    summary = {
        "games": n_games,
        "wins": wins, "losses": losses, "draws": draws,
        "live_win_rate": round(100 * wins / n_games, 1) if n_games else None,
        "avg_rounds": round(mean(g["rounds"] for g in games), 1) if games else None,
        "decisions": len(decisions),
    }
    if not decisions:
        return summary
    regrets = [d["regret"] for d in decisions]
    summary.update({
        "mean_regret": round(mean(regrets), 4),
        "median_regret": round(median(regrets), 4),
        "frac_regret_gt_0_1": round(sum(r > 0.1 for r in regrets) / len(regrets), 4),
        "mean_regret_initial": round(mean(d["regret_initial"] for d in decisions), 4),
        "mean_agent_value": round(mean(d["agent_value"] for d in decisions), 4),
        "mean_best_value": round(mean(d["best_value"] for d in decisions), 4),
        "seconds_per_decision": round(mean(d["seconds"] for d in decisions), 2),
        "by_round_bucket": _breakdown(decisions, lambda d: _bucket(d["round"], ROUND_BUCKETS)),
        "by_range_band": _breakdown(decisions, lambda d: _agent_situation(d, "range_band")),
        "by_approach": _breakdown(decisions, lambda d: _agent_situation(d, "approach")),
        "by_facing_rel": _breakdown(decisions, lambda d: _agent_situation(d, "facing_rel")),
        "by_initiative": _breakdown(
            decisions, lambda d: "moves_first" if d["rl_moves_first"] else "moves_second"),
        "by_best_differs_by": _breakdown(decisions, lambda d: d["best_differs_by"]),
        "by_hp_bucket": _breakdown(
            decisions, lambda d: _bucket(d["state"]["own_hp_frac"], HP_BUCKETS)),
        "agent_rank_hist": _hist(d["agent_rank"] for d in decisions),
        "best_source_hist": _hist(d["best_source"] for d in decisions),
    })
    return summary


def _hist(values) -> dict:
    out: dict[str, int] = {}
    for v in values:
        out[str(v)] = out.get(str(v), 0) + 1
    return dict(sorted(out.items()))


# ---------------------------------------------------------------------------
# Driver (single process or pool)
# ---------------------------------------------------------------------------

_WORKER: OracleWorker | None = None


def _init_worker(mm_cfg: MegaMekConfig, checkpoint_path, cfg: OracleConfig) -> None:
    global _WORKER
    torch.set_num_threads(1)
    _WORKER = OracleWorker.create(mm_cfg, checkpoint_path, cfg)


def _play_game_task(game_idx: int) -> dict:
    assert _WORKER is not None
    return _WORKER.play_game(game_idx)


def run_oracle(mm_cfg: MegaMekConfig, checkpoint_path, cfg: OracleConfig, num_games: int,
               workers: int = 1, on_game=None, on_decision=None) -> tuple[dict, list[dict]]:
    """Play ``num_games`` live games with per-decision search; returns (summary, games).

    ``on_game(game_record)`` fires as each game completes (in completion
    order when pooled); ``on_decision(DecisionRecord)`` only fires with
    ``workers == 1``.
    """
    games: list[dict] = []
    if workers <= 1:
        worker = OracleWorker.create(mm_cfg, checkpoint_path, cfg)
        for g in range(num_games):
            rec = worker.play_game(g, on_decision=on_decision)
            games.append(rec)
            if on_game is not None:
                on_game(rec)
    else:
        import multiprocessing
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx,
                                 initializer=_init_worker,
                                 initargs=(mm_cfg, checkpoint_path, cfg)) as pool:
            futures = [pool.submit(_play_game_task, g) for g in range(num_games)]
            for fut in as_completed(futures):
                rec = fut.result()
                games.append(rec)
                if on_game is not None:
                    on_game(rec)
        games.sort(key=lambda g: g["game"])
    return summarize(games), games


def config_summary(cfg: OracleConfig) -> dict:
    return dataclasses.asdict(cfg)
