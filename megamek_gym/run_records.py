"""Per-run experiment records (runs/<run>/run.json).

Every training run writes a single run.json record: created at launch,
atomically updated at checkpoint time (which doubles as a liveness
heartbeat), and finalized on exit with a completed/aborted/crashed status.
Eval results are appended as separate files under runs/<run>/evals/.

All writers degrade to stderr warnings on failure — record-keeping must
never abort a training run.
"""

import json
import os
import socket
import subprocess
import sys
import time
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


def collect_git(megamek_dir=None):
    """Capture git state of this repo and the sibling megamek repo."""
    return {
        "megamek_gym": git_info(_REPO_ROOT),
        "megamek": git_info(megamek_dir) if megamek_dir else None,
    }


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
    "reward_mode", "action_space_type", "use_cnn", "jump_mode", "firing_mode",
    "num_envs", "num_steps", "hidden_size",
    "learning_rate", "ent_coef", "gamma", "gae_lambda",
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
    return info
