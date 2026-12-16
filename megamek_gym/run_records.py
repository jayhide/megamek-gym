"""Per-run experiment records (runs/<run>/run.json).

Every training run writes a single run.json record: created at launch,
atomically updated at checkpoint time (which doubles as a liveness
heartbeat), and finalized on exit with a completed/aborted/crashed status.
Eval results are appended as separate files under runs/<run>/evals/.

All writers degrade to stderr warnings on failure — record-keeping must
never abort a training run.
"""

import json
import math
import os
import socket
import subprocess
import sys
import time
from collections import deque
from datetime import datetime, timedelta
from pathlib import Path

SCHEMA_VERSION = 1
RECORD_NAME = "run.json"
EVALS_DIRNAME = "evals"
ORACLE_DIRNAME = "oracle"

# Statuses written by train_ppo.py. "crashed?" is never written by training;
# it is inferred by infer_status() for records stuck in "running".
STATUSES = ("running", "completed", "aborted", "crashed")

_REPO_ROOT = Path(__file__).resolve().parent.parent


def now_iso():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _warn(msg):
    print(f"run_records: {msg}", file=sys.stderr)


# ---------------------------------------------------------------------------
# Git capture
# ---------------------------------------------------------------------------

def git_info(repo_dir):
    """Return {"commit", "dirty", "branch"} for a git repo, or None on any failure."""
    repo_dir = Path(repo_dir)
    if not repo_dir.is_dir():
        return None

    def _git(*args):
        result = subprocess.run(
            ["git", "-C", str(repo_dir), *args],
            capture_output=True, text=True, timeout=5,
        )
        if result.returncode != 0:
            raise RuntimeError(result.stderr.strip())
        return result.stdout.strip()

    try:
        commit = _git("rev-parse", "HEAD")
        dirty = bool(_git("status", "--porcelain"))
        branch = _git("rev-parse", "--abbrev-ref", "HEAD")
        return {"commit": commit, "dirty": dirty, "branch": branch}
    except Exception:
        return None


def pathfind_info():
    """Which form of the sim's movement search this process runs (the compiled
    pathfinder or the Python body, and why): ``movement.pathfind_status()``.
    Env workers fork from (or re-import with the environment of) this process,
    so it is the form they run as well."""
    try:
        from megamek_gym.sim import movement
        return movement.pathfind_status()
    except Exception as exc:  # noqa: BLE001 -- record keeping never aborts a run
        return {"form": "unknown", "reason": repr(exc)}


def collect_git(megamek_dir=None):
    """Capture git state of this repo and the sibling megamek repo."""
    return {
        "megamek_gym": git_info(_REPO_ROOT),
        "megamek": git_info(megamek_dir) if megamek_dir else None,
    }


def num_updates_for(cfg):
    """PPO update count implied by a config (None if the fields are missing)."""
    try:
        batch = int(cfg.num_envs) * int(cfg.num_steps)
        return int(cfg.total_timesteps) // batch if batch > 0 else None
    except (AttributeError, TypeError, ValueError):
        return None


def live_progress(*, global_step, update, num_updates, start_update, elapsed,
                  sps, update_seconds):
    """Per-update progress block written by train_ppo.py as a heartbeat.

    `experiments.py status` renders it (pct / ETA / SPS / stall detection),
    so training progress is readable without tailing a log.
    """
    updates_done = max(update - start_update + 1, 1)
    remaining = max(num_updates - update, 0)
    eta = elapsed / updates_done * remaining if elapsed > 0 else None
    return {
        "global_step": global_step,
        "update": update,
        "num_updates": num_updates,
        "pct": round(100.0 * update / num_updates, 2) if num_updates else None,
        "eta_seconds": round(eta, 1) if eta is not None else None,
        "sps": sps,
        "update_seconds": round(update_seconds, 1),
        "elapsed_seconds": round(elapsed, 1),
        "last_update_at": now_iso(),
    }


# Per-update TensorBoard scalars whose final-window mean the trainer keeps in
# run.json (`scalar_summary`), so close-outs need not parse the event files
# (~190 MB per long run). The window is the one close-outs quote ("last 20
# updates"); a tag the run never logs (aux / predicted-reply heads off) is absent.
SUMMARY_SCALAR_WINDOW = 20
SUMMARY_SCALARS = (
    "losses/aux_acc",
    "losses/aux_loss",
    "losses/aux_uniform_nll",
    "charts/aux_valid_frac",
    "charts/pred_reply_acc",
    "losses/entropy",
    "losses/approx_kl",
    "losses/clipfrac",
    "losses/explained_variance",
    "losses/value_loss",
    "losses/policy_loss",
    "charts/reward_mean",
    "charts/value_mean",
    "charts/return_mean",
)


class ScalarWindow:
    """Last `window` values of the per-update scalars in `SUMMARY_SCALARS`.

    Read-only bookkeeping: `add` copies a float already logged to TensorBoard;
    nothing here touches tensors, RNGs or the training state. Non-finite values
    (an explained variance of NaN) are skipped. A resumed run starts an empty
    window (`n` says how many values the mean covers).
    """

    def __init__(self, window=SUMMARY_SCALAR_WINDOW, tags=SUMMARY_SCALARS):
        self.window = window
        self.tags = frozenset(tags)
        self._values: dict[str, deque] = {}
        self._last_update: dict[str, int] = {}

    def add(self, tag, value, update=None):
        if tag not in self.tags or value is None:
            return
        value = float(value)
        if not math.isfinite(value):
            return
        self._values.setdefault(tag, deque(maxlen=self.window)).append(value)
        if update is not None:
            self._last_update[tag] = int(update)

    def summary(self):
        """`{"window": N, "scalars": {tag: {"mean", "last", "n", "last_update"}}}`."""
        scalars = {}
        for tag in sorted(self._values):
            vals = self._values[tag]
            scalars[tag] = {
                "mean": round(sum(vals) / len(vals), 6),
                "last": round(vals[-1], 6),
                "n": len(vals),
                "last_update": self._last_update.get(tag),
            }
        return {"window": self.window, "scalars": scalars}


# ---------------------------------------------------------------------------
# Record IO
# ---------------------------------------------------------------------------

def atomic_write_json(path, obj):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
        f.write("\n")
    os.replace(tmp, path)


def load_record(run_dir):
    """Load runs/<run>/run.json; None if missing or corrupt (warns on corrupt)."""
    path = Path(run_dir) / RECORD_NAME
    if not path.exists():
        return None
    try:
        with open(path) as f:
            return json.load(f)
    except Exception as e:
        _warn(f"failed to read {path}: {e}")
        return None


def create_record(run_dir, cfg, *, argv=None, cli_overrides=None, git=None,
                  resume_info=None, queue_info=None):
    """Create (or, on resume, reopen) the run.json record for a run.

    On resume with an existing record, appends a session entry and keeps the
    original created_at/git; otherwise writes a fresh record.
    Returns the record dict, or None if writing failed.
    """
    run_dir = Path(run_dir)
    session = {
        "started_at": now_iso(),
        "ended_at": None,
        "start_step": (resume_info or {}).get("at_global_step", 0) or 0,
        "pid": os.getpid(),
        "image": os.environ.get("MEGAMEK_IMAGE"),  # Docker image tag when run in the container
        "exit": None,
    }
    try:
        existing = load_record(run_dir)
        if existing is not None:
            record = existing
            record["status"] = "running"
            record["error"] = None
            record["ended_at"] = None
            record["pid"] = os.getpid()
            record["hostname"] = socket.gethostname()
            if resume_info is not None:
                record["resume"] = resume_info
            session["git"] = git  # per-session git; record["git"] stays original
            record.setdefault("sessions", []).append(session)
        else:
            record = {
                "schema_version": SCHEMA_VERSION,
                "run_name": run_dir.name,
                "exp_name": getattr(cfg, "exp_name", None),
                "seed": getattr(cfg, "seed", None),
                "created_at": now_iso(),
                "updated_at": None,
                "ended_at": None,
                "status": "running",
                "error": None,
                "hostname": socket.gethostname(),
                "image": os.environ.get("MEGAMEK_IMAGE"),
                "pid": os.getpid(),
                "command": list(argv) if argv else None,
                "cli_overrides": dict(cli_overrides) if cli_overrides else {},
                "config_path": "config.yaml",
                "git": git,
                "queue": queue_info,
                "resume": resume_info,
                "sessions": [session],
                "progress": {
                    "global_step": session["start_step"],
                    "update": None,
                    "num_updates": num_updates_for(cfg),
                    "total_timesteps": getattr(cfg, "total_timesteps", None),
                    "last_checkpoint": None,
                    "last_checkpoint_at": None,
                },
                "metrics": None,
                "notes": "",
                "tags": [],
                "backfilled": False,
            }
        record["updated_at"] = now_iso()
        atomic_write_json(run_dir / RECORD_NAME, record)
        return record
    except Exception as e:
        _warn(f"failed to create record in {run_dir}: {e}")
        return None


def update_record(run_dir, *, progress=None, metrics=None, **fields):
    """Read-modify-write of run.json; merges progress/metrics, bumps updated_at."""
    try:
        record = load_record(run_dir)
        if record is None:
            return
        if progress:
            record.setdefault("progress", {}).update(progress)
        if metrics:
            record["metrics"] = {**(record.get("metrics") or {}), **metrics}
        record.update(fields)
        record["updated_at"] = now_iso()
        atomic_write_json(Path(run_dir) / RECORD_NAME, record)
    except Exception as e:
        _warn(f"failed to update record in {run_dir}: {e}")


def finalize_record(run_dir, status, *, metrics=None, error=None):
    """Set final status, close the last session, stamp ended_at."""
    try:
        record = load_record(run_dir)
        if record is None:
            return
        ts = now_iso()
        record["status"] = status
        record["ended_at"] = ts
        record["updated_at"] = ts
        if error is not None:
            record["error"] = error
        if metrics:
            record["metrics"] = {**(record.get("metrics") or {}), **metrics}
        sessions = record.get("sessions") or []
        if sessions and sessions[-1].get("ended_at") is None:
            sessions[-1]["ended_at"] = ts
            sessions[-1]["exit"] = status
        atomic_write_json(Path(run_dir) / RECORD_NAME, record)
    except Exception as e:
        _warn(f"failed to finalize record in {run_dir}: {e}")


# ---------------------------------------------------------------------------
# Status inference
# ---------------------------------------------------------------------------

def create_run_dir(prefix, runs_root="runs", clock=time.time, sleep=time.sleep):
    """Create ``<runs_root>/<prefix>__%Y%m%d_%H%M%S`` exclusively and return its
    name: two runs started in the same second (two queue lanes admitted
    together) would otherwise share a directory. A taken name waits for the
    next second; the format stays the one tools parse (experiments.py,
    tools/analysis/budget_screen.py)."""
    os.makedirs(runs_root, exist_ok=True)
    while True:
        t = clock()
        name = f"{prefix}__{time.strftime('%Y%m%d_%H%M%S', time.localtime(t))}"
        try:
            os.mkdir(os.path.join(runs_root, name))
            return name
        except FileExistsError:
            sleep(max(0.05, 1.0 - t % 1.0))


def is_pid_alive(pid):
    if not pid:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except Exception:
        return False


def infer_status(record, *, stale_after_hours=6.0):
    """Effective status: 'running' records with a dead pid become 'crashed?'.

    Only reinterprets 'running'; final statuses are returned as-is. On the
    recording host, liveness is a pid check; on other hosts, staleness of
    updated_at (checkpoint heartbeat) beyond stale_after_hours.
    """
    status = record.get("status")
    if status != "running":
        return status
    if record.get("hostname") == socket.gethostname():
        return "running" if is_pid_alive(record.get("pid")) else "crashed?"
    updated = record.get("updated_at") or record.get("created_at")
    if updated:
        try:
            age = datetime.now().astimezone() - datetime.fromisoformat(updated)
            if age > timedelta(hours=stale_after_hours):
                return "crashed?"
        except ValueError:
            pass
    return "running"


# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------

def iter_run_dirs(runs_root="runs"):
    """Directories under runs/ that look like training runs (skips queue__*)."""
    root = Path(runs_root)
    if not root.is_dir():
        return []
    dirs = []
    for d in sorted(root.iterdir()):
        if not d.is_dir() or d.name.startswith("queue__"):
            continue
        if (d / RECORD_NAME).exists() or (d / "config.yaml").exists():
            dirs.append(d)
    return dirs


def iter_records(runs_root="runs"):
    """Load every run record under runs/; attaches a 'run_dir' key to each."""
    records = []
    for d in iter_run_dirs(runs_root):
        record = load_record(d)
        if record is not None:
            record["run_dir"] = str(d)
            records.append(record)
    return records


# ---------------------------------------------------------------------------
# Eval records
# ---------------------------------------------------------------------------

def append_eval_record(run_dir, record):
    """Write an eval record to runs/<run>/evals/eval_<ts>.json; returns the path."""
    evals_dir = Path(run_dir) / EVALS_DIRNAME
    evals_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    path = evals_dir / f"eval_{stamp}.json"
    n = 1
    while path.exists():
        path = evals_dir / f"eval_{stamp}_{n}.json"
        n += 1
    atomic_write_json(path, record)
    return path


def append_oracle_record(run_dir, record, decisions=None):
    """Write a search-oracle record to runs/<run>/oracle/oracle_<ts>.json.

    ``decisions`` (a list of per-decision dicts) is written alongside as
    oracle_<ts>_decisions.jsonl.  Returns (json_path, jsonl_path_or_None).
    """
    out_dir = Path(run_dir) / ORACLE_DIRNAME
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    stem = f"oracle_{stamp}"
    n = 1
    while (out_dir / f"{stem}.json").exists():
        stem = f"oracle_{stamp}_{n}"
        n += 1
    path = out_dir / f"{stem}.json"
    atomic_write_json(path, record)
    jsonl_path = None
    if decisions is not None:
        jsonl_path = out_dir / f"{stem}_decisions.jsonl"
        with open(jsonl_path, "w") as f:
            for d in decisions:
                f.write(json.dumps(d) + "\n")
    return path, jsonl_path


def is_predictor_swap(record) -> bool:
    """True for an eval record of a checkpoint played with another predictor in
    place of its own (``eval.py --predictor``): not the checkpoint's own result,
    so tables of a run's own evals leave it out."""
    return bool((record.get("args") or {}).get("predictor") or record.get("predictor_override"))


def is_pred_reply_ablation(record) -> bool:
    """True for an eval record played with the eval-only ``predicted_reply_ablate``
    switch on (the record's ``pred_reply_ablation``, written by ``eval.py``;
    docs/experiments/2026-12-07-pred-ablate.md)."""
    return bool(record.get("pred_reply_ablation"))


def is_princess_reply_ablation(record) -> bool:
    """True for an eval record played with the eval-only ``princess_reply_ablate``
    switch on (the record's ``princess_reply_ablation``, written by ``eval.py``;
    docs/experiments/2026-12-09-oracle-ablate.md)."""
    return bool(record.get("princess_reply_ablation"))


# eval.py's episode-seeding schemes (T-198; docs/training.md "Evaluation"):
# ``episode-streams`` (the default since 2026-12-15) gives episode k its own env
# seed and derives independent dice / deployment / pred-correct streams from it
# (``MegaMekSimEnv.seed_streams``); ``episode`` is the first per-episode scheme
# (6f672b8, ``env.reset(seed=k)``: start hexes and round-1 initiative coupled,
# T-237), recorded by no eval outside tests and no longer played; ``stream``.
EVAL_SEEDING_EPISODE_STREAMS = "episode-streams"
EVAL_SEEDING_COUPLED = "episode"


def eval_seeding(record) -> str:
    """The episode-seeding scheme an ``eval.py`` record was played under:
    ``episode-streams`` (every episode with its own env seed and independent
    derived streams, the default since 2026-12-15), ``stream`` (the first reset
    seeded, the rest continuing its stream; every record without the field) or
    ``episode`` (the coupled 6f672b8 scheme, T-237). Starts and dice are drawn
    independently of each other under ``episode-streams`` and in every stream
    game after the first (training's distribution); the games differ between
    schemes, so two records are the same games only under one scheme (T-198).
    ``survey_table.py`` / ``transfer_table.py`` mark cells, ``experiments.py``
    shows the scheme, ``pred_ablate.py same --run-evals`` matches on it."""
    return record.get("seeding") or (record.get("args") or {}).get("seeding") or "stream"


def is_altered_eval(record) -> bool:
    """True for an eval record that is *not the checkpoint's own result*: played
    with another predictor (``is_predictor_swap``) or with the predicted-reply
    block ablated (``is_pred_reply_ablation``) or the Princess-reply (oracle)
    block ablated (``is_princess_reply_ablation``).  Tables of a run's own evals
    (``experiments.py compare`` / ``md``, ``survey_table.py``,
    ``transfer_table.py``, ``pred_share.py``) leave such a record out;
    ``experiments.py show`` lists it with a label (``altered_eval_label``)."""
    return (is_predictor_swap(record) or is_pred_reply_ablation(record)
            or is_princess_reply_ablation(record))


def altered_eval_label(record) -> str:
    """``experiments.py show``'s tag of an altered eval record ("" for the
    checkpoint's own result)."""
    tags = []
    if is_predictor_swap(record):
        tags.append("[predictor swapped]")
    if is_pred_reply_ablation(record):
        a = record.get("pred_reply_ablation") or {}
        tags.append(f"[ablated: {a.get('decisions', '?')}/{a.get('kind', '?')}"
                    f"/{','.join(str(p) for p in a.get('planes') or [])}]")
    if is_princess_reply_ablation(record):
        a = record.get("princess_reply_ablation") or {}
        tags.append(f"[oracle block ablated: {a.get('decisions', '?')}/{a.get('kind', '?')}"
                    f"/{','.join(str(p) for p in a.get('planes') or [])}]")
    return " ".join(tags) + (" " if tags else "")


def load_eval_records(run_dir):
    """Load all eval records for a run, oldest first."""
    evals_dir = Path(run_dir) / EVALS_DIRNAME
    if not evals_dir.is_dir():
        return []
    records = []
    for path in sorted(evals_dir.glob("eval_*.json")):
        try:
            with open(path) as f:
                records.append(json.load(f))
        except Exception as e:
            _warn(f"failed to read {path}: {e}")
    return records


def find_run_dir_for_checkpoint(checkpoint_path, checkpoint_dict=None, runs_root="runs"):
    """Resolve the run directory that produced a checkpoint, or None.

    Tries the path shape (runs/<run>/checkpoints/*.pt) first, then the
    run_name recorded inside the checkpoint.
    """
    ckpt = Path(checkpoint_path).resolve()
    parent = ckpt.parent
    if parent.name == "checkpoints":
        run_dir = parent.parent
        if (run_dir / RECORD_NAME).exists() or (run_dir / "config.yaml").exists():
            return run_dir
    if checkpoint_dict:
        run_name = checkpoint_dict.get("run_name")
        if run_name:
            run_dir = Path(runs_root) / run_name
            if run_dir.is_dir():
                return run_dir
    return None


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

# Config keys most useful for understanding a run's setup at a glance.
# Shared by tb_summary.py (single-run config echo) and experiments.py
# (shared-setup block in `compare`).
IMPORTANT_CONFIG_KEYS = [
    "backend", "rl_unit", "opponent_unit", "board",
    "reward_mode", "action_space_type", "jump_mode", "firing_mode",
    "num_envs", "num_steps", "hidden_size",
    "learning_rate", "ent_coef", "ent_coef_end", "ent_anneal_start", "gamma", "gae_lambda",
    "total_timesteps", "max_game_rounds",
]


def config_diff(configs):
    """Keys whose values differ across config dicts → list of (key, [str values])."""
    all_keys = set()
    for c in configs:
        all_keys.update(c.keys())
    diffs = []
    for k in sorted(all_keys):
        vals = [str(c.get(k, "—")) for c in configs]
        if len(set(vals)) > 1:
            diffs.append((k, vals))
    return diffs


def metrics_from_checkpoint(ckpt):
    """Extract the metrics block from a training checkpoint dict."""
    total_games = ckpt.get("total_games", 0)
    total_wins = ckpt.get("total_wins", 0)
    rolling = ckpt.get("rolling_outcomes", [])
    return {
        "total_games": total_games,
        "total_wins": total_wins,
        "total_losses": ckpt.get("total_losses", 0),
        "total_draws": ckpt.get("total_draws", 0),
        "total_crashes": ckpt.get("total_crashes", 0),
        "total_early_terms": ckpt.get("total_early_terms", 0),
        "win_rate": round(total_wins / total_games * 100, 1) if total_games else None,
        "rolling_win_pct": (round(sum(rolling) / len(rolling) * 100, 1)
                            if len(rolling) >= 10 else None),
    }


def queue_info_from_env():
    """Queue membership passed by train_queue.py via env vars, or None."""
    queue_dir = os.environ.get("MEGAMEK_QUEUE_DIR")
    if not queue_dir:
        return None
    info = {"queue_dir": queue_dir, "name": os.environ.get("MEGAMEK_QUEUE_NAME")}
    index = os.environ.get("MEGAMEK_QUEUE_INDEX")
    info["index"] = int(index) if index is not None and index.isdigit() else None
    info["log_file"] = os.environ.get("MEGAMEK_QUEUE_LOG") or None
    if os.environ.get("MEGAMEK_QUEUE_AFTER"):
        # A training entry chained on another queue entry's checkpoint
        # (train_queue.py `after` + `checkpoint_field`): its provenance.
        info["after"] = {
            "name": os.environ["MEGAMEK_QUEUE_AFTER"],
            "checkpoint_field": os.environ.get("MEGAMEK_QUEUE_CHECKPOINT_FIELD"),
            "parent_run_dir": os.environ.get("MEGAMEK_QUEUE_PARENT_RUN"),
            "parent_checkpoint": os.environ.get("MEGAMEK_QUEUE_PARENT_CHECKPOINT"),
            "parent_checkpoint_source": os.environ.get("MEGAMEK_QUEUE_PARENT_CHECKPOINT_SOURCE"),
            "parent_checkpoint_sha256": os.environ.get("MEGAMEK_QUEUE_PARENT_SHA256"),
            "launch_config": os.environ.get("MEGAMEK_QUEUE_LAUNCH_CONFIG"),
        }
    return info


# ---------------------------------------------------------------------------
# Queue state (runs/queue__*/queue_state.yaml, written by train_queue.py)
# ---------------------------------------------------------------------------

QUEUE_STATE_NAME = "queue_state.yaml"
DAEMON_STATE_NAME = "daemon.yaml"
DEFAULT_INBOX = "runs/queue_inbox"


def iter_queue_dirs(runs_root="runs"):
    root = Path(runs_root)
    if not root.is_dir():
        return []
    return sorted(d for d in root.iterdir()
                  if d.is_dir() and d.name.startswith("queue__"))


def load_queue_state(queue_dir):
    """Parsed queue_state.yaml with a 'queue_dir' key, or None if absent/corrupt."""
    path = Path(queue_dir) / QUEUE_STATE_NAME
    if not path.exists():
        return None
    try:
        import yaml
        with open(path) as f:
            state = yaml.safe_load(f) or {}
    except Exception as e:
        _warn(f"failed to read {path}: {e}")
        return None
    state["queue_dir"] = str(queue_dir)
    return state


def queue_is_live(state):
    """A queue runner is live when its recorded pid is alive on this host.

    Pre-pid states (older queues) are never live.
    """
    if not state or state.get("status") == "finished":
        return False
    if state.get("hostname") not in (None, socket.gethostname()):
        return False
    return is_pid_alive(state.get("pid"))


def inbox_pending(inbox):
    """Job files waiting in an inbox, in processing (filename) order.

    Only top-level *.yaml files count; the daemon's own state file and
    dotfiles (editor temp files) are never jobs.
    """
    inbox = Path(inbox)
    return sorted(p for p in inbox.glob("*.yaml")
                  if p.is_file() and p.name != DAEMON_STATE_NAME
                  and not p.name.startswith("."))


def load_daemon_state(inbox=DEFAULT_INBOX):
    """Parsed <inbox>/daemon.yaml with 'inbox' and 'pending' keys, or None."""
    inbox = Path(inbox)
    path = inbox / DAEMON_STATE_NAME
    if not path.exists():
        return None
    try:
        import yaml
        with open(path) as f:
            state = yaml.safe_load(f) or {}
    except Exception as e:
        _warn(f"failed to read {path}: {e}")
        return None
    state["inbox"] = str(inbox)
    state["pending"] = [p.name for p in inbox_pending(inbox)]
    return state


def iter_live_queues(runs_root="runs"):
    out = []
    for d in iter_queue_dirs(runs_root):
        state = load_queue_state(d)
        if state is not None and queue_is_live(state):
            out.append(state)
    return out


def iter_remote_queues(runs_root="runs"):
    """Synced queue states that another host still marks `running`.

    Pids mean nothing here, so liveness is the recorded status; callers show
    the state file's age (rsync keeps mtimes) so a box that died without
    finishing its queue is visible as a stale one."""
    out = []
    here = socket.gethostname()
    for d in iter_queue_dirs(runs_root):
        state = load_queue_state(d)
        if (state is not None and state.get("status") == "running"
                and state.get("hostname") not in (None, here)):
            out.append(state)
    return out


def heartbeat_age_seconds(record, now=None):
    """Seconds since the record's last progress heartbeat (None if never)."""
    p = record.get("progress") if isinstance(record.get("progress"), dict) else {}
    stamp = p.get("last_update_at") or record.get("updated_at") or record.get("created_at")
    if not stamp:
        return None
    try:
        then = datetime.fromisoformat(stamp)
        now = now or datetime.now().astimezone()
        return max((now - then).total_seconds(), 0.0)
    except (ValueError, TypeError):  # malformed, non-string or naive stamp
        return None


def is_stalled(record, *, min_seconds=600.0, factor=3.0, now=None):
    """True when a running record's heartbeat is older than max(min_seconds,
    factor x its own update interval) — a frozen env, a hung JVM, a deadlock.
    ``now`` (an aware datetime) replaces the wall clock, as in
    ``heartbeat_age_seconds``."""
    age = heartbeat_age_seconds(record, now=now)
    if age is None:
        return False
    p = record.get("progress") if isinstance(record.get("progress"), dict) else {}
    interval = p.get("update_seconds")
    if not isinstance(interval, (int, float)) or isinstance(interval, bool):
        interval = 0.0
    return age > max(min_seconds, factor * interval)
