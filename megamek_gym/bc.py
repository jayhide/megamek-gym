"""Behavior cloning from the search oracle.

Datasets pair the agent's exact inputs at each oracle-labelled decision (the
flat observation plus the movement masks) with the oracle's candidate set
and rollout values.  They are written next to the oracle's decision records
as ``runs/<run>/oracle/oracle_<ts>_obs.npz`` (row *i* is jsonl line *i*),
either live by ``search_oracle.py --save-obs`` or after the fact by
``oracle_replay.py``, which re-plays a recorded game from its stored seed
and checks every decision against the record.

The loss is a candidate-renormalised cross-entropy on the destination head:
the policy's hex distribution restricted to the hexes the oracle actually
scored, pushed toward the oracle's best candidate.  Unlabelled legal hexes
get exactly zero gradient (they are unknown, not known-worse).  See
docs/training.md ("Behavior cloning from the search oracle") and
train_bc.py for the trainer.
"""

from __future__ import annotations

import glob
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from megamek_gym.oracle import derive_seed, obs_row, state_features
from megamek_gym.sim.env import EncodedState, MegaMekSimEnv

# 2: observations built on the RL unit's own movement turn (f6983d3: in rounds it
# moves second the enemy has already moved); version-1 datasets observed the
# enemy's pre-move state and are refused.
SCHEMA_VERSION = 2
OBS_SUFFIX = "_obs.npz"
SOURCE_CODES = {"agent": 0, "topk": 1, "facing_alt": 2, "random": 3}
OUTCOME_CODES = {"WIN": 1, "LOSS": -1, "DRAW": 0}
LABEL_RULES = ("best_cand", "confirmed", "mixed")
DEFAULT_LABEL_THRESHOLD = 0.1
LOSS_MASKS = ("candidates", "legal")
TRAIN_GROUPS = ("dest", "head")
MASK_KEYS = ("dest_mask", "facing_mask", "mode_mask")
_PAD_HEX = -1


# ---------------------------------------------------------------------------
# Dataset schema
# ---------------------------------------------------------------------------

def obs_path_for(record_path) -> Path:
    """``oracle_<ts>.json`` or ``oracle_<ts>_decisions.jsonl`` → sibling ``oracle_<ts>_obs.npz``."""
    p = Path(record_path)
    name = p.name
    if name.endswith("_decisions.jsonl"):
        stem = name[: -len("_decisions.jsonl")]
    elif name.endswith(".json"):
        stem = name[: -len(".json")]
    elif name.endswith(OBS_SUFFIX):
        return p
    else:
        raise ValueError(f"not an oracle record path: {record_path}")
    return p.with_name(stem + OBS_SUFFIX)


def candidate_action(c: dict) -> np.ndarray:
    """Env action array for a candidate dict (same layout as ``Candidate.action``)."""
    parts = [c["hex"]]
    if c.get("mode") is not None:
        parts.append(c["mode"])
    parts.append(c["facing"])
    if c.get("target") is not None:
        parts.append(c["target"])
    return np.array(parts, dtype=np.int64)


def build_rows(decisions: list[dict], games: list[dict]) -> dict[str, np.ndarray]:
    """Candidate/label arrays for a list of decision dicts (jsonl lines).

    ``games`` supplies the per-game live seed and outcome (the ``games`` list
    of the oracle summary JSON, or the full game records).
    """
    n = len(decisions)
    cmax = max((len(d["candidates"]) for d in decisions), default=0)
    by_game = {g["game"]: g for g in games}
    out = {
        "cand_hex": np.full((n, cmax), _PAD_HEX, dtype=np.int16),
        "cand_facing": np.full((n, cmax), -1, dtype=np.int8),
        "cand_mode": np.full((n, cmax), -1, dtype=np.int8),
        "cand_target": np.full((n, cmax), -1, dtype=np.int8),
        "cand_source": np.full((n, cmax), -1, dtype=np.int8),
        "cand_value": np.full((n, cmax), np.nan, dtype=np.float32),
        "cand_final_value": np.full((n, cmax), np.nan, dtype=np.float32),
        "cand_rescored": np.zeros((n, cmax), dtype=bool),
        "n_cands": np.zeros(n, dtype=np.int16),
        "best_cand": np.zeros(n, dtype=np.int16),
        "agent_cand": np.zeros(n, dtype=np.int16),
        "played_cand": np.zeros(n, dtype=np.int16),
        "game": np.zeros(n, dtype=np.int32),
        "decision": np.zeros(n, dtype=np.int16),
        "round": np.zeros(n, dtype=np.int16),
        "game_seed": np.zeros(n, dtype=np.uint64),
        "outcome": np.zeros(n, dtype=np.int8),
    }
    for i, d in enumerate(decisions):
        g = by_game[d["game"]]
        cands = d["candidates"]
        for j, c in enumerate(cands):
            out["cand_hex"][i, j] = c["hex"]
            out["cand_facing"][i, j] = c["facing"]
            out["cand_mode"][i, j] = -1 if c.get("mode") is None else c["mode"]
            out["cand_target"][i, j] = -1 if c.get("target") is None else c["target"]
            out["cand_source"][i, j] = SOURCE_CODES[c["source"]]
            out["cand_value"][i, j] = c["value"]
            r = c.get("rescored")
            out["cand_final_value"][i, j] = r["value"] if r else c["value"]
            out["cand_rescored"][i, j] = r is not None
        out["n_cands"][i] = len(cands)
        out["best_cand"][i] = d["best_cand"]
        out["agent_cand"][i] = d["agent_cand"]
        out["played_cand"][i] = d["played_cand"]
        out["game"][i] = d["game"]
        out["decision"][i] = d["decision"]
        out["round"][i] = d["round"]
        out["game_seed"][i] = np.uint64(g["seed"])
        out["outcome"][i] = OUTCOME_CODES[g["outcome"]]
    return out


def write_obs_dataset(path, obs_rows: list[dict], decisions: list[dict], games: list[dict],
                      meta: dict) -> Path:
    """Write one ``_obs.npz`` dataset; ``obs_rows[i]`` must belong to ``decisions[i]``."""
    if len(obs_rows) != len(decisions):
        raise ValueError(f"{len(obs_rows)} observation rows for {len(decisions)} decisions")
    if not obs_rows:
        raise ValueError("cannot write an empty dataset")
    arrays = build_rows(decisions, games)
    arrays["obs"] = np.stack([r["obs"] for r in obs_rows]).astype(np.float32)
    for key in MASK_KEYS:
        if key in obs_rows[0]:
            arrays[key] = np.stack([r[key] for r in obs_rows]).astype(bool)
    full_meta = {"schema_version": SCHEMA_VERSION, "n_rows": len(obs_rows),
                 "obs_size": int(arrays["obs"].shape[1]),
                 "n_hexes": int(arrays["dest_mask"].shape[1]), **meta}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, meta=json.dumps(full_meta), **arrays)
    return path


def dataset_meta(mm_cfg, record: dict, producer: str, json_path, jsonl_path) -> dict:
    """Provenance block for ``write_obs_dataset`` from an oracle summary record."""
    return {
        "producer": producer,
        "source_json": str(json_path),
        "source_jsonl": str(jsonl_path),
        "checkpoint": record.get("checkpoint"),
        "drive": record.get("args", {}).get("drive"),
        "oracle_args": record.get("args"),
        "matchup": {"rl_unit": mm_cfg.rl_unit, "opponent_unit": mm_cfg.opponent_unit,
                    "board": mm_cfg.board},
        "board_h": mm_cfg.resolved_board_height,
        "board_w": mm_cfg.resolved_board_width,
        "jump_mode": mm_cfg.jump_mode,
        "firing_mode": mm_cfg.firing_mode,
        "record_git": record.get("git"),
        "record_created_at": record.get("created_at"),
    }


_ROW_KEYS = ("obs", "dest_mask", "facing_mask", "mode_mask", "cand_hex", "cand_facing",
             "cand_mode", "cand_target", "cand_source", "cand_value", "cand_final_value",
             "cand_rescored", "n_cands", "best_cand", "agent_cand", "played_cand", "game",
             "decision", "round", "game_seed", "outcome", "source_idx")
_COMPAT_META = ("obs_size", "n_hexes", "jump_mode", "firing_mode")


@dataclass
class BCDataset:
    """In-memory behavior-cloning dataset (one or more ``_obs.npz`` files)."""
    obs: np.ndarray                 # (N, obs_size) float32
    dest_mask: np.ndarray           # (N, n_hexes) bool
    facing_mask: np.ndarray         # (N, n_hexes, 6) or (N, n_hexes, 2, 6) bool
    mode_mask: np.ndarray | None    # (N, n_hexes, 2) bool, jump_mode="action" only
    cand_hex: np.ndarray            # (N, Cmax) int16, pad -1
    cand_facing: np.ndarray         # (N, Cmax) int8
    cand_mode: np.ndarray           # (N, Cmax) int8, -1 = None
    cand_target: np.ndarray         # (N, Cmax) int8, -1 = None
    cand_source: np.ndarray         # (N, Cmax) int8, SOURCE_CODES
    cand_value: np.ndarray          # (N, Cmax) float32 initial win fraction, pad NaN
    cand_final_value: np.ndarray    # (N, Cmax) float32 rescored where present, else initial
    cand_rescored: np.ndarray       # (N, Cmax) bool
    n_cands: np.ndarray             # (N,)
    best_cand: np.ndarray           # (N,) index of the oracle's best candidate (initial values)
    agent_cand: np.ndarray          # (N,) index of the agent's greedy action (always 0)
    played_cand: np.ndarray         # (N,)
    game: np.ndarray                # (N,) game index within its oracle run
    decision: np.ndarray            # (N,)
    round: np.ndarray               # (N,)
    game_seed: np.ndarray           # (N,) uint64 live-game seed — the split key
    outcome: np.ndarray             # (N,) live outcome, OUTCOME_CODES
    source_idx: np.ndarray          # (N,) index into ``meta`` (which file the row came from)
    meta: list[dict]

    @property
    def n(self) -> int:
        return int(self.obs.shape[0])

    @property
    def n_hexes(self) -> int:
        return int(self.dest_mask.shape[1])

    @property
    def cmax(self) -> int:
        return int(self.cand_hex.shape[1])

    def n_games(self) -> int:
        return int(np.unique(self.game_seed).size)

    def subset(self, rows: np.ndarray) -> "BCDataset":
        kw = {f.name: getattr(self, f.name) for f in fields(self)}
        for key in _ROW_KEYS:
            if kw[key] is not None:
                kw[key] = kw[key][rows]
        return BCDataset(**kw)

    # -- splits -------------------------------------------------------------

    def holdout_mask(self, holdout_frac: float, split_seed: int = 0) -> np.ndarray:
        """Row mask of the held-out split; every row of a game lands on one side.

        Keyed on the live game seed so the same game recorded in two oracle
        runs (agent-drive and oracle-drive share game starts under one
        master seed) never straddles the split.
        """
        if not 0.0 <= holdout_frac < 1.0:
            raise ValueError("holdout_frac must be in [0, 1)")
        threshold = int(round(holdout_frac * 10_000))
        seeds = np.unique(self.game_seed)
        held = {int(s) for s in seeds if derive_seed(split_seed, int(s)) % 10_000 < threshold}
        return np.array([int(s) in held for s in self.game_seed], dtype=bool)

    def subsample_games(self, rows: np.ndarray, max_games: int | None, seed: int = 0) -> np.ndarray:
        """Restrict a row mask to at most ``max_games`` distinct games (deterministic)."""
        if max_games is None:
            return rows
        seeds = np.unique(self.game_seed[rows])
        if seeds.size <= max_games:
            return rows
        rng = np.random.default_rng(seed)
        keep = set(int(s) for s in rng.choice(seeds, size=max_games, replace=False))
        return rows & np.array([int(s) in keep for s in self.game_seed], dtype=bool)

    # -- labels and per-hex views -------------------------------------------

    def rescored_regret(self) -> np.ndarray:
        """(N,) rescored best − rescored agent; NaN where either was not rescored.

        The oracle rescores its best and the agent's candidate with fresh
        rollouts, so this difference is free of the best-of-k winner's curse
        on the initial values.  Zero by construction where best == agent.
        """
        rows = np.arange(self.n)
        bi = self.best_cand.astype(np.int64)
        ai = self.agent_cand.astype(np.int64)
        out = (self.cand_final_value[rows, bi] - self.cand_final_value[rows, ai]).astype(np.float32)
        both = self.cand_rescored[rows, bi] & self.cand_rescored[rows, ai]
        out[~both] = np.nan
        out[bi == ai] = 0.0
        return out

    def confirmed_mask(self, threshold: float = DEFAULT_LABEL_THRESHOLD) -> np.ndarray:
        """(N,) bool — decisions whose best candidate beats the agent's by ``threshold``
        after rescoring (the oracle's label counts as a confirmed improvement)."""
        rr = self.rescored_regret()
        return (~np.isnan(rr)) & (rr >= threshold) & (self.best_cand != self.agent_cand)

    def labels(self, rule: str = "best_cand",
               threshold: float = DEFAULT_LABEL_THRESHOLD) -> tuple[np.ndarray, np.ndarray]:
        """(target candidate index, target hex) per row.

        ``best_cand``: the candidate the oracle chose (argmax of initial
        values, ties → earlier index) — the action oracle-drive played.
        ``confirmed``: ``best_cand`` only where ``confirmed_mask(threshold)``
        holds (rescored best − rescored agent ≥ threshold), else the agent's
        own candidate.  Unconfirmed overrides are winner's-curse noise on the
        initial values (2026-09-05 label audit); this rule keeps the ~15%
        of labels that survive rescoring and tells the clone to stay put
        elsewhere.  Rows without rescored values are never confirmed.
        ``mixed``: argmax of rescored-where-present values.  Only best and
        agent are rescored, so this systematically demotes the best candidate
        below still-optimistic runners-up; kept for measurement only.
        """
        if rule == "best_cand":
            idx = self.best_cand.astype(np.int64)
        elif rule == "confirmed":
            idx = np.where(self.confirmed_mask(threshold), self.best_cand, self.agent_cand).astype(np.int64)
        elif rule == "mixed":
            vals = np.where(np.isnan(self.cand_final_value), -np.inf, self.cand_final_value)
            idx = np.argmax(vals, axis=1)  # first max = earliest index
        else:
            raise ValueError(f"unknown label rule {rule!r}; expected one of {LABEL_RULES}")
        hexes = self.cand_hex[np.arange(self.n), idx].astype(np.int64)
        return idx, hexes

    def cand_hex_mask(self) -> np.ndarray:
        """(N, n_hexes) bool — hexes that appear in the candidate set (deduped)."""
        mask = np.zeros((self.n, self.n_hexes), dtype=bool)
        rows = np.repeat(np.arange(self.n), self.cmax)
        hexes = self.cand_hex.reshape(-1).astype(np.int64)
        valid = hexes >= 0
        mask[rows[valid], hexes[valid]] = True
        return mask

    def hex_value(self) -> np.ndarray:
        """(N, n_hexes) float32 — max initial value over candidates at each hex, NaN elsewhere."""
        out = np.full((self.n, self.n_hexes), np.nan, dtype=np.float32)
        for i in range(self.n):
            for j in range(int(self.n_cands[i])):
                h = int(self.cand_hex[i, j])
                v = self.cand_value[i, j]
                if np.isnan(out[i, h]) or v > out[i, h]:
                    out[i, h] = v
        return out

    def agent_hex(self) -> np.ndarray:
        return self.cand_hex[np.arange(self.n), self.agent_cand.astype(np.int64)].astype(np.int64)

    def best_value(self) -> np.ndarray:
        """Initial value of the oracle's best candidate per row."""
        return self.cand_value[np.arange(self.n), self.best_cand.astype(np.int64)]

    def agent_value(self) -> np.ndarray:
        return self.cand_value[np.arange(self.n), self.agent_cand.astype(np.int64)]


def load_obs_dataset(path) -> BCDataset:
    """Load one ``_obs.npz`` file."""
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        if meta.get("schema_version") != SCHEMA_VERSION:
            hint = (" (made before f6983d3: observations from before the enemy's move in "
                    "moves-second rounds; regenerate with oracle_replay.py)"
                    if meta.get("schema_version") == 1 else "")
            raise ValueError(f"{path}: schema_version {meta.get('schema_version')} != {SCHEMA_VERSION}{hint}")
        meta["path"] = str(path)
        kw = {key: z[key] for key in _ROW_KEYS if key in z.files}
    kw.setdefault("mode_mask", None)
    n = kw["obs"].shape[0]
    kw["source_idx"] = np.zeros(n, dtype=np.int32)
    return BCDataset(meta=[meta], **kw)


def expand_paths(patterns) -> list[Path]:
    """Expand globs / paths to a sorted, de-duplicated list of dataset files."""
    out: list[Path] = []
    for pat in patterns:
        matches = sorted(glob.glob(str(pat)))
        if not matches:
            if Path(pat).exists():
                matches = [str(pat)]
            else:
                raise FileNotFoundError(f"no dataset matches {pat}")
        out.extend(Path(m) for m in matches)
    seen: set[Path] = set()
    unique = []
    for p in out:
        rp = p.resolve()
        if rp not in seen:
            seen.add(rp)
            unique.append(p)
    return unique


def load_datasets(patterns) -> BCDataset:
    """Load and concatenate several ``_obs.npz`` files (globs allowed)."""
    paths = expand_paths(patterns)
    parts = [load_obs_dataset(p) for p in paths]
    if len(parts) == 1:
        return parts[0]
    first = parts[0].meta[0]
    for ds in parts[1:]:
        m = ds.meta[0]
        for key in _COMPAT_META:
            if m.get(key) != first.get(key):
                raise ValueError(f"incompatible datasets: {m['path']} has {key}={m.get(key)!r}, "
                                 f"{first['path']} has {first.get(key)!r}")
        if (ds.mode_mask is None) != (parts[0].mode_mask is None):
            raise ValueError("incompatible datasets: mode_mask present in some files only")
    cmax = max(ds.cmax for ds in parts)
    kw: dict = {}
    for key in _ROW_KEYS:
        if key == "source_idx":
            kw[key] = np.concatenate([np.full(ds.n, i, dtype=np.int32) for i, ds in enumerate(parts)])
            continue
        arrays = [getattr(ds, key) for ds in parts]
        if arrays[0] is None:
            kw[key] = None
            continue
        if key.startswith("cand_"):
            arrays = [_pad_cands(a, cmax) for a in arrays]
        kw[key] = np.concatenate(arrays, axis=0)
    return BCDataset(meta=[ds.meta[0] for ds in parts], **kw)


def _pad_cands(a: np.ndarray, cmax: int) -> np.ndarray:
    if a.shape[1] == cmax:
        return a
    fill = np.nan if a.dtype.kind == "f" else (False if a.dtype == bool else -1)
    out = np.full((a.shape[0], cmax), fill, dtype=a.dtype)
    out[:, : a.shape[1]] = a
    return out


# ---------------------------------------------------------------------------
# Replay of recorded oracle games
# ---------------------------------------------------------------------------

class ReplayMismatch(Exception):
    """A replayed game diverged from its oracle record."""

    def __init__(self, game: int, decision: int | None, field: str, expected, got):
        self.game, self.decision, self.field = game, decision, field
        self.expected, self.got = expected, got
        where = f"game {game}" + ("" if decision is None else f" decision {decision}")
        super().__init__(f"replay mismatch at {where}: {field} expected {expected!r}, got {got!r}")


def replay_recorded_game(env: MegaMekSimEnv, game: dict, decisions: list[dict]) -> list[dict]:
    """Re-play one recorded game and return its observation rows.

    Resets the env with the game's stored live seed and steps the played
    candidate of each decision, checking the record's invariants at every
    decision (round, initiative, legal-move counts, state features, move
    index) and the outcome at the end.  Raises ``ReplayMismatch`` on the
    first divergence.
    """
    g = int(game["game"])
    decisions = sorted(decisions, key=lambda d: d["decision"])
    if [d["decision"] for d in decisions] != list(range(len(decisions))):
        raise ReplayMismatch(g, None, "decision indices", list(range(len(decisions))),
                             [d["decision"] for d in decisions])
    obs, info = env.reset(seed=int(game["seed"]))
    rows: list[dict] = []
    done = False
    for d in decisions:
        k = int(d["decision"])
        if done:
            raise ReplayMismatch(g, k, "game over before decision", False, True)
        live = env._game
        enc = EncodedState(obs=obs, masks=info["action_mask"], lookup=env._hex_move_lookup)
        checks = (
            ("round", d["round"], live.round),
            ("rl_moves_first", d["rl_moves_first"], live.rl_moves_first),
            ("n_legal_moves", d["n_legal_moves"], len(live._cached_rl_moves)),
            ("n_legal_hexes", d["n_legal_hexes"], int(enc.masks["dest_mask"].sum())),
            ("state", d["state"], state_features(live)),
        )
        for name, expected, got in checks:
            if expected != got:
                raise ReplayMismatch(g, k, name, expected, got)
        played = d["candidates"][d["played_cand"]]
        action = candidate_action(played)
        move_idx, fire_target = env.move_index_for(enc.lookup, action)
        if move_idx != played["move_idx"]:
            raise ReplayMismatch(g, k, "move_idx", played["move_idx"], move_idx)
        if fire_target != played.get("target"):
            raise ReplayMismatch(g, k, "target", played.get("target"), fire_target)
        rows.append(obs_row(enc))
        obs, _, terminated, truncated, info = env.step(action)
        done = terminated or truncated
    if not done:
        raise ReplayMismatch(g, None, "game over after last decision", True, False)
    outcome = {1: "WIN", -1: "LOSS", 0: "DRAW"}.get(info.get("game_outcome", 0), "DRAW")
    if outcome != game["outcome"]:
        raise ReplayMismatch(g, None, "outcome", game["outcome"], outcome)
    rounds = int(info.get("game_rounds", env._game.round))
    if rounds != int(game["rounds"]):
        raise ReplayMismatch(g, None, "rounds", game["rounds"], rounds)
    return rows


def group_decisions(decisions: list[dict]) -> dict[int, list[dict]]:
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


_REPLAY_ENV: MegaMekSimEnv | None = None


def _replay_init(mm_cfg) -> None:
    global _REPLAY_ENV
    torch.set_num_threads(1)
    _REPLAY_ENV = MegaMekSimEnv(config=mm_cfg)


def _replay_task(game: dict, decisions: list[dict]) -> tuple[int, list[dict]]:
    assert _REPLAY_ENV is not None
    return int(game["game"]), replay_recorded_game(_REPLAY_ENV, game, decisions)


def replay_record(json_path, mm_cfg, workers: int = 1, on_game=None) -> tuple[dict, list[dict], list[dict]]:
    """Replay every game of an oracle record; returns (record, decisions, obs_rows).

    ``obs_rows[i]`` belongs to ``decisions[i]`` (jsonl order).  Any
    ``ReplayMismatch`` propagates after the pool is shut down.
    """
    record, decisions = read_oracle_record(json_path)
    by_game = group_decisions(decisions)
    games = {int(g["game"]): g for g in record["games"]}
    if set(by_game) != set(games):
        raise ValueError(f"{json_path}: games in summary {sorted(games)} != games with decisions "
                         f"{sorted(by_game)}")
    rows_by_game: dict[int, list[dict]] = {}
    if workers <= 1:
        env = MegaMekSimEnv(config=mm_cfg)
        for g in sorted(games):
            rows_by_game[g] = replay_recorded_game(env, games[g], by_game[g])
            if on_game is not None:
                on_game(g, len(rows_by_game[g]))
    else:
        import multiprocessing
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx,
                                 initializer=_replay_init, initargs=(mm_cfg,)) as pool:
            futures = [pool.submit(_replay_task, games[g], by_game[g]) for g in sorted(games)]
            try:
                for fut in as_completed(futures):
                    g, rows = fut.result()
                    rows_by_game[g] = rows
                    if on_game is not None:
                        on_game(g, len(rows))
            except BaseException:
                for f in futures:
                    f.cancel()
                raise
    obs_rows = [rows_by_game[int(d["game"])][int(d["decision"])] for d in decisions]
    return record, decisions, obs_rows


# ---------------------------------------------------------------------------
# Loss and metrics (torch)
# ---------------------------------------------------------------------------

def dest_logits(agent, obs: torch.Tensor):
    """(dest logits (B, n_hexes), hex features (B, C, H, W), base features (B, OBS_SIZE))."""
    base, board = agent._split_obs(obs)
    hex_features = agent.spatial_encoder(board)
    logits = agent.dest_head(hex_features).view(-1, agent.n_hexes)
    return logits, hex_features, base


def masked_log_softmax(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """log-softmax over the unmasked entries, using the agent's ``-1e8`` masking idiom."""
    if not bool(mask.any(dim=-1).all()):
        raise ValueError("every row must have at least one unmasked entry")
    return F.log_softmax(logits.masked_fill(~mask, -1e8), dim=-1)


def candidate_ce(logits: torch.Tensor, loss_mask: torch.Tensor,
                 target_hex: torch.Tensor) -> torch.Tensor:
    """Per-row cross-entropy of the hex distribution renormalised over ``loss_mask``.

    With ``loss_mask`` = candidate hexes the gradient on logit *h* is
    ``pi_C(h) - 1[h == target]``: zero on every hex the oracle did not score.
    With ``loss_mask`` = the legal mask this is the plain masked cross-entropy
    (unlabelled legal hexes treated as negatives).
    """
    lp = masked_log_softmax(logits, loss_mask)
    return -lp.gather(1, target_hex.view(-1, 1)).squeeze(1)


def facing_ce(agent, hex_features: torch.Tensor, base: torch.Tensor, target_hex: torch.Tensor,
              facing_mask: torch.Tensor, target_facing: torch.Tensor,
              mode: torch.Tensor | None = None) -> torch.Tensor:
    """Per-row cross-entropy of the facing head at ``target_hex`` toward ``target_facing``."""
    b = torch.arange(target_hex.shape[0], device=target_hex.device)
    feats = hex_features[b, :, target_hex // agent.board_w, target_hex % agent.board_w]
    if agent.jump_mode == "action":
        if mode is None:
            raise ValueError("mode is required for jump_mode='action'")
        onehot = F.one_hot(mode, num_classes=2).float()
        facing_in = torch.cat([feats, base, onehot], dim=-1)
        per_mask = facing_mask[b, target_hex, mode]
    else:
        facing_in = torch.cat([feats, base], dim=-1)
        per_mask = facing_mask[b, target_hex]
    lp = masked_log_softmax(agent.facing_head(facing_in), per_mask)
    return -lp.gather(1, target_facing.view(-1, 1)).squeeze(1)


@torch.no_grad()
def bc_metrics(logits: torch.Tensor, dest_mask: torch.Tensor, cand_hex_mask: torch.Tensor,
               target_hex: torch.Tensor, agent_hex: torch.Tensor, hex_value: torch.Tensor,
               best_value: torch.Tensor) -> dict[str, float]:
    """Batch-mean diagnostics of a hex distribution against oracle labels.

    top1_cand      argmax over candidate hexes == target
    top1_legal     argmax over legal hexes == target (what greedy eval plays)
    agree_agent    argmax over legal hexes == the original agent's hex
    noncand_frac   argmax over legal hexes is a hex the oracle never scored
    regret_proxy   best initial value − initial value at the legal argmax
                   (rows whose argmax is unlabelled are excluded)
    """
    pick_cand = logits.masked_fill(~cand_hex_mask, -1e8).argmax(dim=-1)
    pick_legal = logits.masked_fill(~dest_mask, -1e8).argmax(dim=-1)
    picked_value = hex_value.gather(1, pick_legal.view(-1, 1)).squeeze(1)
    labelled = ~torch.isnan(picked_value)
    regret = best_value[labelled] - picked_value[labelled]
    return {
        "top1_cand": (pick_cand == target_hex).float().mean().item(),
        "top1_legal": (pick_legal == target_hex).float().mean().item(),
        "agree_agent": (pick_legal == agent_hex).float().mean().item(),
        "noncand_frac": (~labelled).float().mean().item(),
        "regret_proxy": regret.mean().item() if regret.numel() else float("nan"),
    }


def select_trainable(agent, train: str, train_facing: bool) -> list[torch.nn.Parameter]:
    """Freeze everything, then unfreeze the requested modules; returns their parameters.

    ``dest``: spatial encoder + destination head.  ``head``: destination
    head only (the encoder stays fixed).  ``train_facing`` adds the facing
    head.  Mode/target heads and the critic are always frozen.
    """
    if train not in TRAIN_GROUPS:
        raise ValueError(f"train must be one of {TRAIN_GROUPS}, got {train!r}")
    for p in agent.parameters():
        p.requires_grad_(False)
    modules = [agent.dest_head] if train == "head" else [agent.spatial_encoder, agent.dest_head]
    if train_facing:
        modules.append(agent.facing_head)
    params: list[torch.nn.Parameter] = []
    for m in modules:
        for p in m.parameters():
            p.requires_grad_(True)
            params.append(p)
    return params
