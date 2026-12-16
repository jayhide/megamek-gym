"""Training queue runner (sequential or parallel lanes).

Runs multiple train_ppo.py sessions with error recovery so a single bad run
doesn't kill the whole batch. With --parallel K, up to K runs execute
concurrently ("lanes") and the next queued run launches whenever a lane
frees up — one training run only uses a fraction of the machine (see
docs/training.md "Throughput Calibration"), so lanes scale sweep throughput
near-linearly.

Usage:
    poetry run python train_queue.py sweep.yaml
    poetry run python train_queue.py sweep.yaml --parallel 2
    poetry run python train_queue.py configs/a.yaml configs/b.yaml --parallel 2   # configs directly
    poetry run python train_queue.py sweep.yaml --parallel 2 --detach             # background
    poetry run python train_queue.py --inbox runs/queue_inbox --parallel 2 --detach  # daemon
    poetry run python train_queue.py sweep.yaml --dry-run
    poetry run python train_queue.py --resume runs/queue__*/queue_state.yaml

Inputs are queue YAMLs (a `runs:` list) or plain training configs (each
becomes a one-run entry); they may be mixed. The resolved list is written to
runs/queue__<ts>/queue.yaml, which is what --resume reads.

--detach re-launches this script in its own session with output going to
runs/queue__<ts>/queue.log (or <inbox>/daemon.log), prints the queue dir,
pid and log, and returns. queue_state.yaml records the runner's pid and the
in-flight lanes, so `experiments.py status` / `stop` / `wait` can find it.

--inbox DIR turns the runner into a daemon: every *.yaml dropped into DIR
(a queue file or a training config) is processed in filename order (prefix
names to prioritise), each as its own runs/queue__<ts>/ queue, then moved
to DIR/done/ or DIR/failed/. The daemon keeps polling until interrupted
(--inbox-once: exit when the inbox is empty). Delete a file from DIR to
cancel it before it starts; `experiments.py stop <queue_dir>` aborts one in
flight. A file is kept in DIR/active/ while its queue runs; on (re)start the
daemon first resumes any file still there (the runner died mid-queue: host
reboot, container restart) exactly like --resume on its queue_state.yaml,
then returns to new inbox files. An active file whose queue dir cannot be
found goes to failed/.

--resume launches runs that never started, and also retries failed/aborted
ones: if a failed run's directory has a checkpoints/latest.pt (written on
graceful abort and periodically during training), it relaunches with
train_ppo.py --resume so training continues from that checkpoint in the
original run dir; otherwise it restarts from scratch. Successful runs are
never rerun.

Queue YAML format:
    runs:
      - name: "lr-high"              # optional display label
        config: configs/lr_high.yaml  # required: complete training config
        evals: {seeds: [1, 2]}        # optional: eval.py on the finished run, one per seed
      - config: configs/lr_low.yaml   # name defaults to config stem
      - kind: eval                    # eval/oracle of a run in this queue, by name
        after: lr-low
        args: {seed: 1}
      - config: configs/pred.yaml     # training entry that reads lr-low's checkpoint
        after: lr-low
        checkpoint_field: predicted_reply_channels

Dependent entries (`evals:` on a training entry, or `kind: eval` / `kind:
oracle` with `after: <training entry name>` instead of `checkpoint:`) are
scheduled as soon as their parent run succeeds, into whatever lane is free,
with `checkpoint:` resolved to the parent's checkpoints/latest.pt. `evals:`
entries are inserted right after their parent, so they take precedence over
training entries further down the queue. If the parent fails they are
recorded as failed (`skipped: <reason>`) and retried together with it on
--resume. Put the longest runs first in a queue: lanes stay busy to the end
and the short follow-ups fill in behind them.

A training entry may also wait for another training entry: `after: <name>`
together with `checkpoint_field: <config key>`. It is not ready until the
parent succeeds; at launch the runner copies the parent's
checkpoints/latest.pt to <queue_dir>/checkpoints/<NN>_<parent>.pt (an
immutable copy: the parent's latest.pt can change later), writes a copy of
the entry's config to <queue_dir>/configs/<NN>_<name>.yaml with that key set
to the checkpoint copy (and `<key>_sha256` to its hash, when the config has
such a field), and trains from the config copy (the record of what ran; the
source config stays the source of truth). A retry writes `_a<N>` copies of
the config and reuses the earlier checkpoint copy. The parent's run dir, both
checkpoint paths and the sha256 go into queue_state.yaml and, through the
MEGAMEK_QUEUE_* environment, into the child's run.json `queue.after`. A
failed parent skips the child exactly as it skips eval dependents; a parent
whose trainer outlived a dead runner is waited for.
"""

import argparse
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import yaml

from megamek_gym import resources, run_records, workstation

POLL_SECONDS = 1.0            # lane poll interval
# Minimum gap between launches: train_ppo run dirs are named with 1-second
# timestamp resolution, so simultaneous launches of the same config+seed
# would collide on the run directory.
LAUNCH_STAGGER_SECONDS = 2.0
STATUS_INTERVAL_SECONDS = 30.0  # default --status-interval for parallel lanes
INBOX_POLL_SECONDS = 15.0       # idle inbox poll interval
DETACH_CONFIRM_SECONDS = 3.0    # how long --detach watches the child for an early exit
DEFAULT_INBOX = run_records.DEFAULT_INBOX


def fmt_time(seconds):
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Run a queue of training sessions")
    parser.add_argument("files", type=str, nargs="*", default=[],
                        help="Queue YAML files (a `runs:` list) and/or training "
                             "config YAMLs (one run each); may be mixed")
    parser.add_argument("--parallel", type=int, default=None,
                        help="Max concurrent training runs (lanes). Default: 1, "
                             "or the value stored in queue_state.yaml on --resume. "
                             "Machine-specific knob — deliberately not a config field.")
    parser.add_argument("--status-interval", type=float, default=STATUS_INTERVAL_SECONDS,
                        help="Seconds between per-lane progress lines when --parallel > 1 "
                             "(tailed from each lane's log; 0 disables)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print commands without executing")
    parser.add_argument("--resume", type=str, default=None,
                        help="Path to queue_state.yaml from an interrupted queue. "
                             "Launches never-started runs and retries failed ones "
                             "(resuming from their checkpoints/latest.pt when present)")
    parser.add_argument("--detach", action="store_true",
                        help="Run the queue (or inbox daemon) in the background: output to "
                             "runs/queue__<ts>/queue.log (or <inbox>/daemon.log); prints "
                             "queue dir, pid and log, then returns")
    parser.add_argument("--inbox", type=str, nargs="?", const=DEFAULT_INBOX, default=None,
                        metavar="DIR",
                        help=f"Daemon mode: process every *.yaml dropped into DIR "
                             f"(default {DEFAULT_INBOX}) in filename order, forever")
    parser.add_argument("--inbox-once", action="store_true",
                        help="With --inbox: exit once the inbox is empty instead of polling")
    parser.add_argument("--inbox-poll", type=float, default=INBOX_POLL_SECONDS,
                        help=argparse.SUPPRESS)
    # Set by the --detach parent so the child reuses the dir it already announced.
    parser.add_argument("--queue-dir", type=str, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.inbox and (args.files or args.resume):
        parser.error("--inbox takes no queue files or --resume")
    if args.inbox_once and not args.inbox:
        parser.error("--inbox-once requires --inbox")
    return args


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

JOB_KINDS = ("train", "eval", "oracle")
JOB_SCRIPTS = {"eval": "eval.py", "oracle": "search_oracle.py"}
EVAL_DEFAULT_ARGS = {"num-episodes": 1000, "deterministic": True}
RUN_KEYS = ("name", "kind", "config", "checkpoint", "after", "checkpoint_field",
            "args", "extra_args")
# Queue-state keys of a chained training entry (`after` + `checkpoint_field`).
CHAIN_KEYS = ("after", "checkpoint_field", "launch_config", "parent_run_dir",
              "parent_checkpoint", "parent_checkpoint_source", "parent_checkpoint_sha256")


def _fail(msg):
    print(f"Error: {msg}")
    sys.exit(1)


def _expand_evals(run, i, source):
    """Derived `kind: eval` entries for a training entry's `evals:` field.

    `evals:` is either a mapping `{seeds: [..], <flag>: <value>, ...}` (one
    eval per seed, the other keys shared) or a list of flag mappings (one eval
    each). Each derived entry depends on the parent through `after`."""
    spec = run.pop("evals")
    if isinstance(spec, dict):
        spec = dict(spec)
        seeds = spec.pop("seeds", None)
        if seeds is None:
            items = [spec]
        elif isinstance(seeds, list) and seeds:
            items = [{**spec, "seed": seed} for seed in seeds]
        else:
            _fail(f"{source} run {i} 'evals.seeds' must be a non-empty list")
    elif isinstance(spec, list) and spec and all(isinstance(a, dict) for a in spec):
        items = spec
    else:
        _fail(f"{source} run {i} 'evals' must be a mapping (seeds: [...] plus flags) "
              f"or a list of flag mappings")
    parent = run["name"]
    out = []
    for k, args in enumerate(items):
        if "seed" in args:
            name = f"eval-{parent}-s{args['seed']}"
        else:
            name = f"eval-{parent}" + (f"-{k + 1}" if len(items) > 1 else "")
        out.append({"name": name, "kind": "eval", "after": parent, "args": args})
    return out


def _normalize_runs(runs, source):
    """Validate queue entries and return the resolved list. `kind` is train
    (default: needs `config`), eval or oracle (need `checkpoint`, or `after`
    naming a training entry of the same queue whose latest.pt they run on;
    optional `config`, `args` dict -> --flags, `extra_args` list passed through
    verbatim). A training entry's `evals:` expands into eval entries placed
    right after it (see _expand_evals)."""
    if not isinstance(runs, list) or len(runs) == 0:
        _fail(f"{source} 'runs' must be a non-empty list")
    expanded = []
    for i, run in enumerate(runs):
        if not isinstance(run, dict):
            _fail(f"{source} run {i} must be a mapping")
        expanded.append(run)
        if "evals" in run:
            if run.get("kind", "train") != "train":
                _fail(f"{source} run {i}: 'evals' belongs on a training entry")
            if "config" not in run:
                _fail(f"{source} run {i} missing 'config' field")
            run.setdefault("name", Path(run["config"]).stem)
            expanded.extend(_expand_evals(run, i, source))
    runs = expanded
    for i, run in enumerate(runs):
        kind = run.setdefault("kind", "train")
        if kind not in JOB_KINDS:
            _fail(f"{source} run {i} has unknown kind {kind!r} (one of {', '.join(JOB_KINDS)})")
        if kind == "train":
            if "config" not in run:
                _fail(f"{source} run {i} missing 'config' field")
            after, field = run.get("after"), run.get("checkpoint_field")
            if (after is None) != (field is None):
                _fail(f"{source} run {i}: a training entry takes 'after' and "
                      f"'checkpoint_field' together (the config key set to the parent's "
                      f"checkpoint), or neither")
            if field is not None and field not in _config_fields():
                _fail(f"{source} run {i}: checkpoint_field {field!r} is not a "
                      f"MegaMekConfig field")
        else:
            if run.get("checkpoint_field") is not None:
                _fail(f"{source} run {i} ({kind}): 'checkpoint_field' is for training entries")
            if run.get("after") is not None:
                if run.get("checkpoint") is not None:
                    _fail(f"{source} run {i} ({kind}) has both 'checkpoint' and 'after'; use one")
                run["checkpoint"] = None  # resolved from the parent's run dir at launch
            else:
                if "checkpoint" not in run:
                    _fail(f"{source} run {i} ({kind}) missing 'checkpoint' field "
                          f"(or 'after: <training entry>')")
                if not os.path.exists(run["checkpoint"]):
                    _fail(f"checkpoint not found: {run['checkpoint']}")
            run.setdefault("config", None)
            if run.get("args") is not None and not isinstance(run["args"], dict):
                print(f"Error: {source} run {i} 'args' must be a mapping of flag -> value")
                sys.exit(1)
            if run.get("extra_args") is not None and not isinstance(run["extra_args"], list):
                print(f"Error: {source} run {i} 'extra_args' must be a list")
                sys.exit(1)
        if run.get("config") is not None and not os.path.exists(run["config"]):
            _fail(f"config not found: {run['config']}")
        if kind == "train":
            # The trainer refuses this at launch; a queue refuses it at load, before
            # its earlier entries have run. A chained entry trains from a copy of
            # this config with only its checkpoint field set: same layout.
            layout = config_layout_error(run["config"])
            if layout:
                _fail(f"{source} run {i} ({run['config']}): {layout}")
        if kind != "train":
            clash = sorted(k for k in (run.get("args") or {}) if k in ("checkpoint", "config"))
            if clash:
                _fail(f"{source} run {i} ({kind}): set {clash} as entry fields, not under 'args'")
        if "name" not in run:
            if kind == "train":
                run["name"] = Path(run["config"]).stem
            elif run.get("after"):
                seed = (run.get("args") or {}).get("seed")
                run["name"] = f"{kind}-{run['after']}" + (f"-s{seed}" if seed is not None else "")
            else:
                run["name"] = f"{kind}-{checkpoint_run_dir(run['checkpoint']).name}"
    train_names = {}
    for i, run in enumerate(runs):
        # Names become log file names and `after` keys: keep them to one path component.
        if not _plain_name(run["name"]):
            _fail(f"{source} run {i}: name {run['name']!r} must not contain path separators or '..'")
        if run["kind"] == "train":
            train_names[run["name"]] = train_names.get(run["name"], 0) + 1
    for i, run in enumerate(runs):
        after = run.get("after")
        if after is not None and train_names.get(after, 0) != 1:
            _fail(f"{source} run {i} ({run['name']}): 'after: {after}' must name exactly one "
                  f"training entry of the same queue (found {train_names.get(after, 0)})")
    # Training entries chained on each other must not form a cycle (it would
    # wait forever). Train names that are `after` targets are unique here.
    parent_of = {r["name"]: r["after"] for r in runs
                 if r["kind"] == "train" and r.get("after") is not None}
    for name in parent_of:
        seen, cur = {name}, parent_of[name]
        while cur in parent_of:
            if cur in seen:
                _fail(f"{source}: training entries chained with 'after' form a cycle "
                      f"through {name!r}")
            seen.add(cur)
            cur = parent_of[cur]
    return runs


def config_layout_error(config_path):
    """`train_ppo.minibatch_layout_error` for a training config file (num_envs x
    num_steps cut into num_minibatches; missing keys at MegaMekConfig's
    defaults), or None. An unreadable file is left to the trainer."""
    import dataclasses

    from megamek_gym.config import MegaMekConfig
    try:
        with open(config_path) as f:
            cfg = yaml.safe_load(f) or {}
    except (OSError, yaml.YAMLError):
        return None
    if not isinstance(cfg, dict):
        return None
    defaults = {f.name: f.default for f in dataclasses.fields(MegaMekConfig)}
    try:
        num_envs, num_steps, num_minibatches = (
            int(cfg.get(k, defaults[k])) for k in ("num_envs", "num_steps", "num_minibatches"))
    except (TypeError, ValueError):
        return None
    return resources.minibatch_layout_error(num_envs * num_steps, num_minibatches)


def _config_fields():
    """Names of the MegaMekConfig fields (what `checkpoint_field` may name)."""
    import dataclasses

    from megamek_gym.config import MegaMekConfig
    return {f.name for f in dataclasses.fields(MegaMekConfig)}


def _plain_name(name):
    name = str(name)
    return bool(name) and "/" not in name and "\\" not in name and ".." not in name


def within_runs(path, runs_root="runs"):
    """True when `path` resolves to somewhere under runs/. Checkpoint paths
    taken from queue state records (which --resume may read from a file
    synced off another machine) must stay inside the runs tree."""
    try:
        Path(path).resolve().relative_to(Path(runs_root).resolve())
        return True
    except ValueError:
        return False


def parent_index(run, runs):
    """Index of the training entry a dependent entry's `after` names."""
    return next(i for i, r in enumerate(runs)
                if r["kind"] == "train" and r["name"] == run["after"])


def dependency_status(run, runs, results, lanes, pending, alive=()):
    """Can a queue entry launch now? Returns one of
    ('ready', checkpoint) -- launch (checkpoint is the entry's own, or the
                              parent's checkpoints/latest.pt for an `after` entry);
    ('wait', None)        -- the parent is pending, in a lane, or (`alive`) a
                              trainer a dead runner left running;
    ('fail', reason)      -- the parent failed, left no usable run dir /
                              checkpoint, or is not run by this queue at all."""
    if not run.get("after"):
        return "ready", run.get("checkpoint")
    parent = parent_index(run, runs)
    if (parent in pending or parent in alive
            or any(lane["index"] == parent for lane in lanes)):
        return "wait", None
    # The last entry for the index is the latest outcome: a resumed queue
    # keeps the failed first attempt in front of its successful retry.
    entry = next((e for e in reversed(results) if e.get("index") == parent), None)
    if entry is None:
        return "fail", f"parent {run['after']} is not run by this queue (running elsewhere?)"
    if entry["status"] != "success":
        return "fail", f"parent {run['after']} failed"
    if not entry.get("run_dir"):
        return "fail", f"run dir of parent {run['after']} unknown"
    if not within_runs(entry["run_dir"]):
        return "fail", f"run dir of parent {run['after']} is outside runs/: {entry['run_dir']}"
    ckpt = Path(entry["run_dir"]) / "checkpoints" / "latest.pt"
    if not ckpt.exists():
        return "fail", f"{ckpt} not found"
    return "ready", str(ckpt)


def checkpoint_run_dir(checkpoint):
    """runs/<run>/ for a runs/<run>/checkpoints/<file>.pt path (else its parent)."""
    path = Path(checkpoint)
    return path.parent.parent if path.parent.name == "checkpoints" else path.parent


def run_target(run):
    """What a queue entry operates on, for display: its config or checkpoint
    (or the parent it waits for)."""
    return (run.get("config") or run.get("checkpoint")
            or (f"after {run['after']}" if run.get("after") else ""))


def load_queue(path):
    """Runs list from a queue YAML (must contain a `runs:` list)."""
    with open(path) as f:
        queue = yaml.safe_load(f)
    if not isinstance(queue, dict) or "runs" not in queue:
        print(f"Error: {path} must contain a 'runs' list")
        sys.exit(1)
    return _normalize_runs(queue["runs"], path)


def is_queue_file(path):
    """True for a queue YAML (`runs:` list); False for a training config."""
    try:
        with open(path) as f:
            data = yaml.safe_load(f)
    except Exception as e:
        print(f"Error: cannot read {path}: {e}")
        sys.exit(1)
    return isinstance(data, dict) and "runs" in data


def load_inputs(paths):
    """Resolve queue files and/or training configs into one runs list."""
    runs = []
    for path in paths:
        if not os.path.exists(path):
            print(f"Error: file not found: {path}")
            sys.exit(1)
        if is_queue_file(path):
            runs.extend(load_queue(path))
        else:
            runs.append({"name": Path(path).stem, "config": str(path)})
    if not runs:
        print("Error: no runs given")
        sys.exit(1)
    return runs


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------

def load_state(path):
    with open(path) as f:
        return yaml.safe_load(f)


def save_state(path, state):
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "w") as f:
        yaml.dump(state, f, default_flow_style=False, sort_keys=False)
    os.replace(tmp, path)


def new_queue_dir():
    """Fresh runs/queue__<ts>/ (suffix on same-second collisions)."""
    stamp = time.strftime("%Y%m%d_%H%M%S")
    queue_dir = Path(f"runs/queue__{stamp}")
    n = 1
    while queue_dir.exists():
        queue_dir = Path(f"runs/queue__{stamp}_{n}")
        n += 1
    queue_dir.mkdir(parents=True)
    return queue_dir


def write_queue_file(queue_dir, runs):
    """Materialise the resolved runs list as queue_dir/queue.yaml."""
    path = queue_dir / "queue.yaml"
    with open(path, "w") as f:
        yaml.dump({"runs": [{k: r[k] for k in RUN_KEYS if r.get(k) is not None
                             or k in ("name", "config")} for r in runs]},
                  f, default_flow_style=False, sort_keys=False)
    return path


def fresh_state(queue_file, parallel, **extra):
    return {
        "queue_file": str(queue_file),
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "parallel": parallel,
        "status": "running",
        "pid": os.getpid(),
        "hostname": socket.gethostname(),
        "lanes": [],
        "completed": [],
        **extra,
    }


def find_run_dir_by_record(queue_dir, index):
    """Find the run dir whose run.json records this queue entry (deterministic).

    Paths are compared resolved: the record holds the spelling the launching
    runner used (usually relative), a --resume may name the dir absolutely.

    Several run dirs can claim the same slot: an entry killed before its
    first checkpoint is retried from scratch into a *new* run dir (the old
    one keeps its stale record). The newest record (by created_at) is the
    retry, so it wins; otherwise a finished retry's dependents would look
    for latest.pt in the dead first attempt (2026-11-12)."""
    queue_dir = Path(queue_dir).resolve()
    best = None
    for record in run_records.iter_records():
        q = record.get("queue")
        if (q and q.get("queue_dir") and q.get("index") == index
                and Path(q["queue_dir"]).resolve() == queue_dir):
            key = str(record.get("created_at") or "")
            if best is None or key >= best[0]:
                best = (key, record["run_dir"])
    return best[1] if best else None


def find_run_dir(exp_name, start_time):
    """Find the run directory created by train_ppo.py after start_time.

    mtime-based fallback for runs without a run.json queue record."""
    runs_dir = Path("runs")
    if not runs_dir.exists():
        return None
    candidates = []
    for d in runs_dir.iterdir():
        if d.is_dir() and d.name.startswith(exp_name + "__"):
            if d.stat().st_mtime >= start_time:
                candidates.append(d)
    if candidates:
        return str(max(candidates, key=lambda d: d.stat().st_mtime))
    return None


def get_exp_name(config_path):
    """Read exp_name from a config YAML."""
    try:
        with open(config_path) as f:
            cfg = yaml.safe_load(f)
        return cfg.get("exp_name", Path(config_path).stem)
    except Exception:
        return Path(config_path).stem


def load_run_stats(run_dir):
    """Load game stats from a run's record (fast) or its checkpoint (fallback)."""
    if not run_dir:
        return None
    record = run_records.load_record(run_dir)
    if record and record.get("metrics"):
        m = record["metrics"]
        return {
            "total_games": m.get("total_games", 0),
            "total_wins": m.get("total_wins", 0),
            "total_losses": m.get("total_losses", 0),
            "total_draws": m.get("total_draws", 0),
            "total_crashes": m.get("total_crashes", 0),
            "total_early_terms": m.get("total_early_terms", 0),
            "rolling_win_pct": m.get("rolling_win_pct"),
        }
    ckpt_path = Path(run_dir) / "checkpoints" / "latest.pt"
    if not ckpt_path.exists():
        return None
    try:
        from megamek_gym.checkpoints import load_checkpoint  # imports torch lazily

        ckpt = load_checkpoint(ckpt_path)
        rolling = ckpt.get("rolling_outcomes", [])
        rolling_wr = sum(rolling) / len(rolling) * 100 if len(rolling) >= 10 else None
        return {
            "total_games": ckpt.get("total_games", 0),
            "total_wins": ckpt.get("total_wins", 0),
            "total_losses": ckpt.get("total_losses", 0),
            "total_draws": ckpt.get("total_draws", 0),
            "total_crashes": ckpt.get("total_crashes", 0),
            "total_early_terms": ckpt.get("total_early_terms", 0),
            "rolling_win_pct": rolling_wr,
        }
    except Exception:
        return None


def fmt_stats(stats):
    """Format stats dict into a readable string."""
    if not stats:
        return ""
    g = stats["total_games"]
    w, l, d = stats["total_wins"], stats["total_losses"], stats["total_draws"]
    c, e = stats["total_crashes"], stats["total_early_terms"]
    wr = w / g * 100 if g > 0 else 0
    rwr = stats.get("rolling_win_pct")
    rwr_str = f", rolling {rwr:.1f}%" if rwr is not None else ""
    return f"{g:,} games (W:{w} L:{l} D:{d} C:{c} E:{e} — {wr:.1f}% win rate{rwr_str})"


def args_to_flags(args):
    """{'num-episodes': 1000, 'deterministic': True, 'skip': False} ->
    ['--num-episodes', '1000', '--deterministic']; underscores become dashes."""
    flags = []
    for key, value in (args or {}).items():
        flag = "--" + str(key).replace("_", "-")
        if value is True:
            flags.append(flag)
        elif value is False or value is None:
            continue
        elif isinstance(value, (list, tuple)):
            flags += [flag, *[str(v) for v in value]]
        else:
            flags += [flag, str(value)]
    return flags


def build_cmd(run, resume_from=None):
    """Command line for one queue entry (also the test seam). Uses this
    interpreter, so the queue works both under `poetry run` and inside the
    Docker image (no Poetry venv there)."""
    kind = run.get("kind", "train")
    if kind == "train":
        # A chained entry trains from the copy written at launch (prepare_chained_config).
        config = (run.get("chain") or {}).get("launch_config") or run["config"]
        cmd = [sys.executable, "train_ppo.py", "--config", config]
        if resume_from:
            cmd += ["--resume", str(resume_from)]
        return cmd
    # An unresolved dependent (dry-run) shows where its checkpoint will come from.
    ckpt = run.get("checkpoint") or f"<{run.get('after')}>/checkpoints/latest.pt"
    cmd = [sys.executable, JOB_SCRIPTS[kind], "--checkpoint", ckpt]
    if run.get("config"):
        cmd += ["--config", run["config"]]
    args = dict(EVAL_DEFAULT_ARGS) if kind == "eval" else {}
    args.update({str(k).replace("_", "-"): v for k, v in (run.get("args") or {}).items()})
    cmd += args_to_flags(args)
    cmd += [str(a) for a in run.get("extra_args") or []]
    return cmd


def resume_checkpoint(entry):
    """Checkpoint a previously-failed queue entry can resume from, if any.

    train_ppo.py --resume restores full training state (model, optimizer,
    global_step, game tallies) and continues in the original run directory."""
    run_dir = entry.get("run_dir")
    if not run_dir or entry.get("kind", "train") != "train" or not within_runs(run_dir):
        return None
    ckpt = Path(run_dir) / "checkpoints" / "latest.pt"
    return str(ckpt) if ckpt.exists() else None


def sha256_file(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def repo_relative(path):
    """`path` relative to the working directory (the repo root the queue runs
    in) when it lies inside it, so records read the same whether the queue
    dir was named relatively or (--resume with an absolute state path) not."""
    path = Path(path)
    try:
        return str(path.resolve().relative_to(Path.cwd().resolve()))
    except ValueError:
        return str(path)


def _attempt_suffix(n):
    return "" if n == 1 else f"_a{n}"


def chained_config_path(queue_dir, index, run, attempt=1):
    return (Path(queue_dir) / "configs"
            / f"{index:02d}_{run['name']}{_attempt_suffix(attempt)}.yaml")


def chained_checkpoint_path(queue_dir, index, run, attempt=1):
    return (Path(queue_dir) / "checkpoints"
            / f"{index:02d}_{run['after']}{_attempt_suffix(attempt)}.pt")


def _copy_atomic(src, dst):
    """Copy src to dst through a temp file in dst's directory and a rename,
    so dst is either absent or complete. Returns the copy's sha256."""
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.tmp")
    shutil.copyfile(src, tmp)
    sha = sha256_file(tmp)
    os.replace(tmp, dst)
    return sha


def prepare_chained_config(run, index, queue_dir, checkpoint, prior=None):
    """Write what a chained training entry trains from: an immutable copy of
    the parent's checkpoint under <queue_dir>/checkpoints/ and a copy of the
    entry's config with `checkpoint_field` set to that copy (and
    `<checkpoint_field>_sha256` to its hash when MegaMekConfig has the field,
    so the loader verifies it). `prior` is an earlier attempt's provenance
    (queue_state entry): its checkpoint copy is reused when it is still intact,
    so a retried child keeps the parent checkpoint it started with. A retry
    never overwrites an earlier attempt's copies (`_a<N>` suffix). Returns the
    provenance dict kept on the run (`chain`) and in queue_state.yaml."""
    with open(run["config"]) as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"{run['config']} is not a mapping")
    attempt = 1
    while chained_config_path(queue_dir, index, run, attempt).exists():
        attempt += 1
    prior = prior or {}
    reuse = prior.get("parent_checkpoint")
    copies = (Path(queue_dir) / "checkpoints").resolve()
    if (reuse and prior.get("parent_checkpoint_sha256") and Path(reuse).is_file()
            and Path(reuse).resolve().parent == copies  # a copy, not a live latest.pt
            and sha256_file(reuse) == prior["parent_checkpoint_sha256"]):
        copy, sha = Path(reuse), prior["parent_checkpoint_sha256"]
        source = prior.get("parent_checkpoint_source") or str(checkpoint)
    else:
        n = attempt
        while chained_checkpoint_path(queue_dir, index, run, n).exists():
            n += 1
        copy = chained_checkpoint_path(queue_dir, index, run, n)
        sha = _copy_atomic(checkpoint, copy)
        source = str(checkpoint)
    copy = repo_relative(copy)
    parent_run_dir = str(checkpoint_run_dir(source))
    field = run["checkpoint_field"]
    cfg[field] = copy
    if f"{field}_sha256" in _config_fields():
        cfg[f"{field}_sha256"] = sha
    path = chained_config_path(queue_dir, index, run, attempt)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = (f"# Written by train_queue.py at launch: {run['config']} with\n"
              f"# {field} = a copy of the checkpoint of queue entry {run['after']!r}\n"
              f"# ({source}, sha256 {sha}).\n")
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(header + yaml.safe_dump(cfg, default_flow_style=False, sort_keys=False))
    os.replace(tmp, path)
    return {"after": run["after"], "checkpoint_field": field,
            "launch_config": repo_relative(path), "parent_run_dir": parent_run_dir,
            "parent_checkpoint": copy, "parent_checkpoint_source": source,
            "parent_checkpoint_sha256": sha}


CHAIN_ENV_VARS = ("MEGAMEK_QUEUE_AFTER", "MEGAMEK_QUEUE_CHECKPOINT_FIELD",
                  "MEGAMEK_QUEUE_PARENT_RUN", "MEGAMEK_QUEUE_PARENT_CHECKPOINT",
                  "MEGAMEK_QUEUE_PARENT_CHECKPOINT_SOURCE",
                  "MEGAMEK_QUEUE_PARENT_SHA256", "MEGAMEK_QUEUE_LAUNCH_CONFIG")


def chain_env(chain):
    """Environment that carries a chained entry's provenance into its run.json
    (run_records.queue_info_from_env)."""
    if not chain:
        return {}
    return {"MEGAMEK_QUEUE_AFTER": chain["after"],
            "MEGAMEK_QUEUE_CHECKPOINT_FIELD": chain["checkpoint_field"],
            "MEGAMEK_QUEUE_PARENT_RUN": chain["parent_run_dir"],
            "MEGAMEK_QUEUE_PARENT_CHECKPOINT": chain["parent_checkpoint"],
            "MEGAMEK_QUEUE_PARENT_CHECKPOINT_SOURCE": chain["parent_checkpoint_source"],
            "MEGAMEK_QUEUE_PARENT_SHA256": chain["parent_checkpoint_sha256"],
            "MEGAMEK_QUEUE_LAUNCH_CONFIG": chain["launch_config"]}


def validate_ports(runs, parallel):
    """With parallel lanes, any two runs may overlap in time, so java-backend
    configs must occupy disjoint port ranges [rl_port, rl_port + num_envs).

    Config YAML is the source of truth for ports — the queue never injects
    --port-base; it refuses ambiguous queues instead."""
    if parallel <= 1:
        return
    ranges = []
    for run in runs:
        if run.get("kind", "train") != "train":
            continue
        try:
            with open(run["config"]) as f:
                cfg = yaml.safe_load(f) or {}
        except Exception:
            continue
        if cfg.get("backend", "sim") == "sim":
            continue
        base = cfg.get("rl_port", 9999)
        ranges.append((run["name"], run["config"], base, base + cfg.get("num_envs", 8)))
    for i in range(len(ranges)):
        for j in range(i + 1, len(ranges)):
            a, b = ranges[i], ranges[j]
            if a[2] < b[3] and b[2] < a[3]:
                print(f"Error: java-backend port ranges overlap with --parallel {parallel}:")
                print(f"  {a[0]} ({a[1]}): ports {a[2]}-{a[3] - 1}")
                print(f"  {b[0]} ({b[1]}): ports {b[2]}-{b[3] - 1}")
                print("  Give each java config a disjoint rl_port (stride >= num_envs).")
                sys.exit(1)


# ---------------------------------------------------------------------------
# Lanes
# ---------------------------------------------------------------------------

def lane_env_overrides(parallel, environ=None):
    """Env vars every lane gets: the per-lane torch thread cap, unless the
    operator pre-set MEGAMEK_TORCH_THREADS (compose.yaml, shell)."""
    environ = os.environ if environ is None else environ
    if environ.get(resources.ENV_VAR):
        return {}
    return {resources.ENV_VAR: str(resources.lane_torch_threads(parallel))}


def launch_run(run, index, total, queue_dir, lane_logs, resume_from=None, extra_env=None):
    """Launch one training subprocess; returns its lane dict."""
    env = {**os.environ,
           **(extra_env or {}),
           **chain_env(run.get("chain")),
           "MEGAMEK_QUEUE_DIR": str(queue_dir),
           "MEGAMEK_QUEUE_NAME": run["name"],
           "MEGAMEK_QUEUE_INDEX": str(index)}
    if not run.get("chain"):
        for key in CHAIN_ENV_VARS:  # never inherit another entry's provenance
            env.pop(key, None)
    log_path = None
    log_file = None
    if lane_logs:
        logs_dir = queue_dir / "logs"
        logs_dir.mkdir(exist_ok=True)
        log_path = logs_dir / f"{index:02d}_{run['name']}.log"
        log_file = open(log_path, "a" if resume_from else "w")
        env["MEGAMEK_QUEUE_LOG"] = str(log_path)

    print(f"[{index + 1}/{total}] {run['name']} ({run_target(run)})")
    if run.get("chain"):
        c = run["chain"]
        print(f"  {c['checkpoint_field']} = {c['parent_checkpoint']} "
              f"(after {c['after']}, sha256 {c['parent_checkpoint_sha256'][:12]}); "
              f"config {c['launch_config']}")
    if resume_from:
        print(f"  Resuming from {resume_from}")
    print(f"  Started: {time.strftime('%Y-%m-%d %H:%M:%S')}"
          + (f" | log: {log_path}" if log_path else ""), flush=True)

    # Each lane is a workstation job of its own (megamek_gym/workstation.py):
    # admitted against the memory budget when it starts, capped at one lane's
    # memory, gone from the budget when it ends; the runner and an idle inbox
    # daemon hold nothing. A training lane goes through `ws.py run`; eval and
    # oracle entries size themselves (eval.py, search_oracle.py). Lanes wait
    # for admission up to LANE_ADMIT_WAIT (nobody waits at a terminal); one
    # that gives up fails with exit 75 and --resume retries it.
    # MEGAMEK_WS_MEM in the queue's environment sizes its training lanes only:
    # an eval / oracle lane sizes itself (eval_cap, its workers), never as a
    # training lane.
    cmd = build_cmd(run, resume_from)
    wait = workstation.admit_wait(env, default=workstation.LANE_ADMIT_WAIT)
    env[workstation.ADMIT_WAIT_ENV] = str(wait)
    if run.get("kind", "train") == "train":
        cmd = workstation.lane_argv(cmd, "train", label=env.get(workstation.LABEL_ENV) or run["name"],
                                    wait=wait, env=env)
    else:
        env.pop(workstation.MEM_ENV, None)
    # start_new_session detaches the child from our process group so a
    # terminal Ctrl+C reaches only the queue, enabling the graceful drain.
    proc = subprocess.Popen(cmd, env=env,
                            start_new_session=True,
                            stdout=log_file, stderr=log_file)
    exp_name = get_exp_name(run["config"]) if run.get("kind", "train") == "train" else run["name"]
    return {"index": index, "run": run, "exp_name": exp_name,
            "proc": proc, "start_time": time.time(), "resume_from": resume_from,
            "log_path": log_path, "log_file": log_file,
            "log_offset": 0, "last_update_line": None}


def job_fields(run):
    """kind/checkpoint for non-train entries; for a chained training entry its
    parent and, once launched, the checkpoint provenance (CHAIN_KEYS). Plain
    training entries stay as before."""
    if run.get("kind", "train") == "train":
        if not run.get("after"):
            return {}
        fields = {"after": run["after"], "checkpoint_field": run["checkpoint_field"]}
        fields.update(run.get("chain") or {})
        return fields
    return {"kind": run["kind"], "checkpoint": run["checkpoint"]}


def lane_state_entry(lane):
    """The queue_state.yaml 'lanes' entry for an in-flight lane."""
    entry = {"index": lane["index"], "name": lane["run"]["name"],
             "config": lane["run"]["config"], "pid": lane["proc"].pid,
             # with the pid, the lane's identity (a recycled pid is not the lane)
             "pid_start": workstation._proc_start(lane["proc"].pid),
             **job_fields(lane["run"]),
             "started_at": time.strftime("%Y-%m-%dT%H:%M:%S",
                                         time.localtime(lane["start_time"]))}
    if lane["log_path"]:
        entry["log_file"] = str(lane["log_path"])
    if lane.get("resume_from"):
        entry["resumed_from"] = lane["resume_from"]
    return entry


def complete_lane(lane, exit_code, queue_dir, parallel):
    """Build the queue_state entry for a finished lane and print its outcome."""
    if lane["log_file"]:
        lane["log_file"].close()
    duration = time.time() - lane["start_time"]
    success = exit_code == 0
    index = lane["index"]
    if lane["run"].get("kind", "train") != "train":
        # eval/oracle jobs write into the checkpoint's run dir (evals/, oracle/)
        run_dir = str(checkpoint_run_dir(lane["run"]["checkpoint"]))
        stats = None
    else:
        run_dir = find_run_dir_by_record(queue_dir, index)
        if run_dir is None and success and parallel == 1:
            # mtime fallback can mis-attribute dirs between concurrent lanes
            run_dir = find_run_dir(lane["exp_name"], lane["start_time"])
        stats = load_run_stats(run_dir)

    status_str = "SUCCESS" if success else f"FAILED (exit code {exit_code})"
    print(f"[{index + 1}] {lane['run']['name']}: {status_str} in {fmt_time(duration)}")
    if run_dir:
        print(f"  Run dir: {run_dir}")
    if stats:
        print(f"  {fmt_stats(stats)}")
    print(flush=True)

    entry = {
        "index": index,
        "name": lane["run"]["name"],
        "config": lane["run"]["config"],
        **job_fields(lane["run"]),
        "status": "success" if success else "failed",
        "exit_code": exit_code,
        "duration_seconds": round(duration, 1),
        "run_dir": run_dir,
        "stats": stats,
    }
    if lane["log_path"]:
        entry["log_file"] = str(lane["log_path"])
    if lane.get("resume_from"):
        entry["resumed_from"] = lane["resume_from"]
    return entry


def poll_lane_progress(lane):
    """Read new log bytes since the last poll and remember the latest
    '[update ...]' line. Incremental + sticky: a rollout emits tens of KB
    of per-episode lines between update lines, so a fixed-size tail would
    intermittently miss them."""
    if not lane["log_path"]:
        return
    try:
        with open(lane["log_path"], "rb") as f:
            f.seek(lane["log_offset"])
            chunk = f.read()
    except OSError:
        return
    if not chunk:
        return
    end = chunk.rfind(b"\n") + 1  # re-read any trailing partial line next poll
    lane["log_offset"] += end
    for line in chunk[:end].decode(errors="replace").splitlines():
        if line.startswith("[update "):
            lane["last_update_line"] = line.strip()


def _trim_update_line(line):
    """Keep the glanceable prefix: '[update N/M | pct | ETA hh:mm:ss] SPS=X'."""
    return line.split(" | pg=")[0]


def print_lane_status(lanes):
    print(f"  --- status {time.strftime('%H:%M:%S')} ---")
    for lane in sorted(lanes, key=lambda l: l["index"]):
        poll_lane_progress(lane)
        line = lane["last_update_line"]
        desc = _trim_update_line(line) if line else "(starting — no updates yet)"
        print(f"  [{lane['index'] + 1}] {lane['run']['name']}: {desc}")
    sys.stdout.flush()


def _signal_lane(lane, sig):
    pid = lane["proc"].pid
    if sig == signal.SIGKILL:
        # A lane that is a workstation job: its supervisor forwards SIGINT /
        # SIGTERM to the job, but SIGKILL kills only the supervisor. The job
        # first, while the supervisor still knows its child.
        workstation.kill_job_of(pid)
    elif workstation.supervisor_of(pid):
        # The job shares the supervisor's group (no terminal): a signal to the
        # group would reach the command twice, directly and forwarded.
        try:
            os.kill(pid, sig)
        except ProcessLookupError:
            pass
        return
    try:
        os.killpg(pid, sig)  # pgid == pid via start_new_session
    except ProcessLookupError:
        pass


# ---------------------------------------------------------------------------
# Signals
# ---------------------------------------------------------------------------

_interrupt_count = 0


def _handle_signal(sig, frame):
    """1st: drain (in-flight runs continue, nothing new launches; an inbox
    daemon exits after the current queue). 2nd: abort in-flight runs
    gracefully (SIGINT -> train_ppo finalizes run.json). 3rd: force-kill.
    The handler only counts + prints; all process actions live in the loop."""
    global _interrupt_count
    _interrupt_count += 1
    if _interrupt_count == 1:
        print("\nInterrupted -- draining: no new runs will launch; "
              "in-flight runs continue. Ctrl+C again to abort them.", flush=True)
    elif _interrupt_count == 2:
        print("\nAborting in-flight runs gracefully. Ctrl+C again to force kill.",
              flush=True)
    else:
        print("\nForce killing in-flight runs.", flush=True)


def install_signal_handlers():
    return {sig: signal.signal(sig, _handle_signal)
            for sig in (signal.SIGINT, signal.SIGTERM)}


def restore_signal_handlers(prev):
    for sig, handler in prev.items():
        signal.signal(sig, handler)


# ---------------------------------------------------------------------------
# One queue
# ---------------------------------------------------------------------------

def print_dry_run(runs, done, resume_ckpts):
    total_runs = len(runs)
    for i, run in enumerate(runs):
        if i in done:
            status = "DONE"
        elif resume_ckpts.get(i):
            status = "RESUME"
        elif i in resume_ckpts:
            status = "RETRY"
        else:
            status = "PENDING"
        print(f"[{i + 1}/{total_runs}] {run['name']} ({status})")
        print(f"  {' '.join(build_cmd(run, resume_ckpts.get(i)))}")
        if run.get("kind", "train") == "train" and run.get("after"):
            print(f"  after {run['after']}: trains from a copy of {run['config']} with "
                  f"{run['checkpoint_field']}: a copy of <{run['after']}>/checkpoints/latest.pt")


def _lane_duration(lane):
    """Seconds since a queue_state lane entry's started_at (0 if unknown)."""
    try:
        started = time.mktime(time.strptime(lane["started_at"], "%Y-%m-%dT%H:%M:%S"))
        return round(max(time.time() - started, 0.0), 1)
    except (KeyError, ValueError, OverflowError):
        return 0.0


def _pid_is_zombie(pid):
    """True when *pid* is a zombie (``/proc/<pid>/stat`` state Z): it has
    exited and waits to be reaped, so ``os.kill(pid, 0)`` still succeeds.
    False where /proc is not readable (the pid check alone then decides)."""
    try:
        stat = Path(f"/proc/{int(pid)}/stat").read_text()
    except (OSError, TypeError, ValueError):
        return False
    # "pid (comm) S ...": comm may hold spaces / parentheses, the state
    # follows the last ")"
    return stat[stat.rfind(")") + 2:stat.rfind(")") + 3] == "Z"


def _trainer_running(lane, queue_dir):
    """A training lane a dead runner left is still this queue's trainer: its
    pid is alive and not a zombie, and the run.json claiming the lane's queue
    slot says ``running`` with that same pid (a recycled pid, or a trainer
    that already wrote its final status, is not watched); or the pid is the
    lane's live workstation supervisor (`workstation.supervisor_of`, pid and
    start time), which may still wait for admission with no run.json yet."""
    pid = lane.get("pid")
    if not run_records.is_pid_alive(pid) or _pid_is_zombie(pid):
        return False
    start = lane.get("pid_start")
    if start is not None and workstation._proc_start(pid) != start:
        return False                    # the lane's pid, recycled
    if workstation.supervisor_of(pid, start):
        return True
    run_dir = find_run_dir_by_record(queue_dir, lane["index"])
    record = run_records.load_record(run_dir) if run_dir else None
    # The lane's pid is the trainer's, or that of its workstation job's
    # supervisor (`ws.py run`), whose child the trainer is.
    return (bool(record) and record.get("status") == "running"
            and pid in (record.get("pid"), _ppid(record.get("pid"))))


def _ppid(pid):
    try:
        stat = Path(f"/proc/{int(pid)}/stat").read_text()
        return int(stat[stat.rfind(")") + 2:].split()[1])
    except (OSError, TypeError, ValueError, IndexError):
        return None


def adopt_dead_lanes(state, queue_dir):
    """Fold the in-flight `lanes` a killed runner left in queue_state.yaml into
    failed `completed` entries, so run_queue retries them from their run's
    checkpoint (resume_checkpoint) instead of from scratch.

    A lane whose training process is still alive on this host (the runner
    alone was killed) is not adopted; its index is returned so the caller
    skips it rather than launch a second trainer into the same run dir. A
    training lane counts as alive only while ``_trainer_running`` holds (its
    run.json says ``running`` with the lane's pid, the pid not a zombie);
    another kind only while its pid is alive and not a zombie.
    Returns {index: lane state entry} of those live lanes (run_queue watches
    them, so an entry chained on one waits for it instead of being skipped)."""
    completed = state.setdefault("completed", [])
    seen = {e["index"] for e in completed}
    still_alive = {}
    for lane in state.get("lanes") or []:
        index = lane["index"]
        if index in seen:
            continue
        if lane.get("kind", "train") == "train":
            alive = _trainer_running(lane, queue_dir)
        else:
            alive = (run_records.is_pid_alive(lane.get("pid"))
                     and not _pid_is_zombie(lane.get("pid")))
        if state.get("hostname") in (None, socket.gethostname()) and alive:
            print(f"  [{index + 1}] {lane['name']}: pid {lane['pid']} still running "
                  f"outside this queue -- not relaunched")
            still_alive[index] = lane
            continue
        if lane.get("kind", "train") != "train":
            run_dir = str(checkpoint_run_dir(lane["checkpoint"]))
        else:
            run_dir = find_run_dir_by_record(queue_dir, index)
        duration = _lane_duration(lane)
        entry = {
            "index": index,
            "name": lane["name"],
            "config": lane.get("config"),
            **{k: lane[k] for k in ("kind", "checkpoint", *CHAIN_KEYS) if k in lane},
            "status": "failed",
            "exit_code": -1,
            "duration_seconds": duration,
            "run_dir": run_dir,
            "stats": None,
            "interrupted": "runner died with the run in flight",
        }
        if lane.get("log_file"):
            entry["log_file"] = lane["log_file"]
        completed.append(entry)
        print(f"  [{index + 1}] {lane['name']}: was in flight when the runner died"
              + (f" (run dir {run_dir})" if run_dir else ""))
    state["lanes"] = []
    return still_alive


def run_queue(runs, queue_dir, state, args, *, lane_logs):
    """Execute one queue to completion (or interrupt); returns the results list.

    `state` is the queue_state.yaml dict (fresh or loaded by --resume); it is
    saved at launch, after every lane change, and on exit."""
    parallel = state["parallel"]
    lane_env = lane_env_overrides(parallel)
    state_path = queue_dir / "queue_state.yaml"
    still_alive = adopt_dead_lanes(state, queue_dir)
    # Training processes a dead runner left running: watched until they exit
    # (their run.json gives the outcome), so entries chained on them wait.
    watched = {i: lane for i, lane in still_alive.items()
               if lane.get("kind", "train") == "train"}
    completed = state.get("completed", [])
    total_runs = len(runs)
    # Only successful entries are done. Failed/aborted entries go back into
    # pending: relaunched with --resume from their run's latest.pt when one
    # exists (continuing in the original run dir), from scratch otherwise.
    by_index = {e["index"]: e for e in completed}
    done = {i for i, e in by_index.items() if e["status"] == "success"}
    resume_ckpts = {i: resume_checkpoint(e) for i, e in by_index.items()
                    if e["status"] != "success"}
    pending = [i for i in range(total_runs) if i not in done and i not in still_alive]
    if resume_ckpts:
        resumable = sum(1 for c in resume_ckpts.values() if c)
        print(f"Retrying {len(resume_ckpts)} failed run(s) "
              f"({resumable} resumable from checkpoint)")

    validate_ports(runs, parallel)

    lane_desc = f", {parallel} parallel lanes" if parallel > 1 else ""
    print(f"\n=== Training Queue: {total_runs} runs{lane_desc} ===")
    if lane_logs and not args.dry_run:
        print(f"  Lane output: {queue_dir}/logs/ (follow live: tail -f {queue_dir}/logs/*.log)")
        if parallel > 1 and args.status_interval > 0:
            print(f"  Progress lines every {args.status_interval:.0f}s (--status-interval)")
    print(flush=True)

    if args.dry_run:
        print_dry_run(runs, done, resume_ckpts)
        return list(completed)

    state["status"] = "running"
    state["pid"] = os.getpid()
    state["hostname"] = socket.gethostname()
    state["lanes"] = [watched[i] for i in sorted(watched)]
    state.pop("ended_at", None)
    save_state(state_path, state)

    queue_start = time.time()
    results = list(completed)  # carry forward completed results

    def record_result(entry):
        """Add a result, replacing any prior entry for the same index (a
        retried run's outcome supersedes its old failed entry)."""
        results[:] = [r for r in results if r.get("index") != entry["index"]]
        results.append(entry)
        state["completed"] = results
        save_state(state_path, state)

    def sync_lanes():
        entries = [lane_state_entry(l) for l in lanes] + list(watched.values())
        state["lanes"] = sorted(entries, key=lambda e: e["index"])
        save_state(state_path, state)

    lanes = []
    last_launch = float("-inf")
    last_status = time.monotonic()
    signaled_stage = 0

    while lanes or (pending and _interrupt_count == 0):
        # Reap finished lanes
        for lane in list(lanes):
            rc = lane["proc"].poll()
            if rc is None:
                continue
            lanes.remove(lane)
            record_result(complete_lane(lane, rc, queue_dir, parallel))
            sync_lanes()
        for i, lane in list(watched.items()):
            # watched until its run.json is terminal or the pid is gone /
            # a zombie (outlived_lane_entry reads the outcome from run.json)
            if _trainer_running(lane, queue_dir):
                continue
            del watched[i]
            record_result(outlived_lane_entry(lane, queue_dir))
            sync_lanes()

        # Interrupt escalation (act once per stage)
        if _interrupt_count >= 2 and signaled_stage < 2:
            for lane in lanes:
                _signal_lane(lane, signal.SIGINT)
            signaled_stage = 2
        if _interrupt_count >= 3 and signaled_stage < 3:
            for lane in lanes:
                _signal_lane(lane, signal.SIGKILL)
            signaled_stage = 3

        # Launch the first pending entry whose dependency (if any) is met --
        # one per tick, enforcing the stagger. Dependents whose parent can no
        # longer succeed in this queue are recorded as failed instead.
        if pending and _interrupt_count == 0:
            launchable = None
            for i in list(pending):
                verdict, detail = dependency_status(runs[i], runs, results, lanes, pending,
                                                    alive=watched)
                if verdict == "fail":
                    pending.remove(i)
                    print(f"[{i + 1}/{total_runs}] {runs[i]['name']}: skipped -- {detail}",
                          flush=True)
                    record_result(_failed_entry(i, runs[i], detail, by_index))
                elif verdict == "ready" and launchable is None:
                    launchable = (i, detail)
            if (launchable is not None and len(lanes) < parallel
                    and time.monotonic() - last_launch >= LAUNCH_STAGGER_SECONDS):
                i, checkpoint = launchable
                pending.remove(i)
                try:
                    if runs[i].get("after"):
                        if runs[i]["kind"] == "train":
                            runs[i]["chain"] = prepare_chained_config(
                                runs[i], i, queue_dir, checkpoint, prior=by_index.get(i))
                        else:
                            runs[i]["checkpoint"] = checkpoint
                    lanes.append(launch_run(runs[i], i, total_runs, queue_dir,
                                            lane_logs, resume_ckpts.get(i),
                                            extra_env=lane_env))
                    last_launch = time.monotonic()
                    sync_lanes()
                except Exception as e:
                    print(f"  Error launching {runs[i]['name']}: {e}")
                    record_result(_failed_entry(i, runs[i], f"launch error: {e}", by_index))

        # Periodic per-lane progress (K>1 only; K=1 inherits child stdio)
        if (parallel > 1 and lanes and args.status_interval > 0
                and time.monotonic() - last_status >= args.status_interval):
            print_lane_status(lanes)
            last_status = time.monotonic()

        if lanes or (pending and _interrupt_count == 0):
            time.sleep(POLL_SECONDS)

    if pending and _interrupt_count > 0:
        print(f"\nStopping queue ({len(pending)} run(s) skipped after interrupt).")

    state["status"] = "finished"
    state["ended_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    state["lanes"] = []
    save_state(state_path, state)

    print_summary(results, total_runs, time.time() - queue_start, state_path)
    return results


def outlived_lane_entry(lane, queue_dir):
    """queue_state entry for a training lane that outlived a dead runner and
    has now exited: no exit code to read, so its run.json status decides
    (`completed` = success)."""
    index = lane["index"]
    run_dir = find_run_dir_by_record(queue_dir, index)
    record = run_records.load_record(run_dir) if run_dir else None
    success = bool(record) and record.get("status") == "completed"
    print(f"[{index + 1}] {lane['name']}: trainer of the dead runner exited "
          f"({'SUCCESS' if success else 'FAILED'}, run.json status "
          f"{(record or {}).get('status')})" + (f"; run dir {run_dir}" if run_dir else ""),
          flush=True)
    entry = {
        "index": index,
        "name": lane["name"],
        "config": lane.get("config"),
        **{k: lane[k] for k in CHAIN_KEYS if k in lane},
        "status": "success" if success else "failed",
        "exit_code": 0 if success else -1,
        "duration_seconds": _lane_duration(lane),
        "run_dir": run_dir,
        "stats": load_run_stats(run_dir),
        "outlived_runner": True,
    }
    if lane.get("log_file"):
        entry["log_file"] = lane["log_file"]
    return entry


def _failed_entry(index, run, reason, by_index):
    """A failed queue_state entry for an entry that never launched. Keeps the
    old run_dir (if any) so a later --resume still finds its checkpoint."""
    return {
        "index": index,
        "name": run["name"],
        "config": run["config"],
        **job_fields(run),
        "status": "failed",
        "exit_code": -1,
        "duration_seconds": 0.0,
        "run_dir": by_index.get(index, {}).get("run_dir"),
        "stats": None,
        "skipped": reason,
    }


def print_summary(results, total_runs, total_time, state_path):
    results.sort(key=lambda r: r.get("index", 0))  # completion order -> queue order
    succeeded = sum(1 for r in results if r["status"] == "success")
    failed = sum(1 for r in results if r["status"] == "failed")

    # Load stats for resumed results that don't have them yet
    for r in results:
        if "stats" not in r and r.get("run_dir"):
            r["stats"] = load_run_stats(r["run_dir"])

    has_stats = any(r.get("stats") for r in results)

    print("=== Queue Summary ===")
    name_width = max(len(r["name"]) for r in results) if results else 10
    if has_stats:
        print(f"  {'Run':<{name_width}}  Status    Duration   Win Rate  Roll50  Games      W/L/D/C              Config/Checkpoint")
        for r in results:
            status = "SUCCESS" if r["status"] == "success" else "FAILED"
            dur = fmt_time(r["duration_seconds"])
            s = r.get("stats")
            if s and s["total_games"] > 0:
                wr = s["total_wins"] / s["total_games"] * 100
                wr_str = f"{wr:>5.1f}%"
                rwr = s.get("rolling_win_pct")
                rwr_str = f"{rwr:>5.1f}%" if rwr is not None else "    —"
                games_str = f"{s['total_games']:>6,}"
                wldc = f"{s['total_wins']}/{s['total_losses']}/{s['total_draws']}/{s['total_crashes']}"
            else:
                wr_str = "    —"
                rwr_str = "    —"
                games_str = "     —"
                wldc = "—"
            print(f"  {r['name']:<{name_width}}  {status:<9} {dur}   {wr_str}  {rwr_str}  {games_str}  {wldc:<20} {run_target(r)}")
    else:
        print(f"  {'Run':<{name_width}}  Status    Duration   Config/Checkpoint")
        for r in results:
            status = "SUCCESS" if r["status"] == "success" else "FAILED"
            dur = fmt_time(r["duration_seconds"])
            print(f"  {r['name']:<{name_width}}  {status:<9} {dur}  {run_target(r)}")
    for r in results:
        if r.get("skipped"):
            print(f"  {r['name']}: {r['skipped']}")

    print()
    completed_count = len(results)
    skipped = total_runs - completed_count
    parts = [f"{succeeded}/{total_runs} succeeded"]
    if failed:
        parts.append(f"{failed} failed")
    if skipped:
        parts.append(f"{skipped} skipped")
    print(f"  {', '.join(parts)}")
    print(f"  Total wall time: {fmt_time(total_time)}")
    print(f"  State: {state_path}", flush=True)


# ---------------------------------------------------------------------------
# Detach
# ---------------------------------------------------------------------------

def _tail(path, n=20):
    try:
        lines = Path(path).read_text(errors="replace").splitlines()
    except OSError:
        return ""
    return "\n".join(lines[-n:])


def detach(args, argv):
    """Re-launch this script in its own session with output to a log file.

    Prints where to find the queue (dir, pid, log) and the status/stop
    commands, waits DETACH_CONFIRM_SECONDS to catch an immediate failure
    (bad config, missing file), then returns 0 — the queue keeps running."""
    child_argv = [a for a in argv if a != "--detach"]
    if args.inbox:
        inbox = Path(args.inbox)
        inbox.mkdir(parents=True, exist_ok=True)
        log_path = inbox / "daemon.log"
        what = f"inbox daemon on {inbox}"
    elif args.resume:
        queue_dir = Path(args.resume).parent
        log_path = queue_dir / "queue.log"
        what = f"queue {queue_dir} (resume)"
    else:
        runs = load_inputs(args.files)
        queue_dir = new_queue_dir()
        queue_file = write_queue_file(queue_dir, runs)
        child_argv = [a for a in child_argv if a not in args.files]
        child_argv = [str(queue_file)] + child_argv + ["--queue-dir", str(queue_dir)]
        log_path = queue_dir / "queue.log"
        what = f"queue {queue_dir} ({len(runs)} runs)"

    cmd = [sys.executable, str(Path(__file__).resolve()), *child_argv]
    log_file = open(log_path, "a")
    proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=log_file,
                            stderr=log_file, start_new_session=True, close_fds=True)
    log_file.close()

    deadline = time.monotonic() + DETACH_CONFIRM_SECONDS
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            print(f"Detached {what} exited immediately (code {proc.returncode}). "
                  f"Log tail ({log_path}):")
            print(_tail(log_path))
            return 1
        time.sleep(0.1)

    target = str(inbox) if args.inbox else str(queue_dir)
    print(f"Detached {what}: pid {proc.pid}")
    print(f"  log:    {log_path}")
    print("  status: poetry run python experiments.py status")
    print(f"  wait:   poetry run python experiments.py wait {target}")
    print(f"  stop:   poetry run python experiments.py stop {target}")
    return 0


# ---------------------------------------------------------------------------
# Inbox daemon
# ---------------------------------------------------------------------------

def _daemon_state_path(inbox):
    return Path(inbox) / run_records.DAEMON_STATE_NAME


def inbox_active(inbox):
    """Files a previous daemon left in <inbox>/active/ (filename order)."""
    return sorted(p for p in (Path(inbox) / "active").glob("*.yaml")
                  if p.is_file() and not p.name.startswith("."))


def find_inbox_queue_dir(inbox_file, runs_root="runs"):
    """(queue_dir, state) of the queue started for an inbox file, found via
    the `inbox_file` that fresh_state() records in queue_state.yaml.

    The same filename can be dropped more than once over time, so an
    unfinished queue is preferred over finished ones and the newest wins."""
    matches = []
    for d in run_records.iter_queue_dirs(runs_root):
        state = run_records.load_queue_state(d)
        if state and state.get("inbox_file") == inbox_file:
            matches.append((state.get("status") != "finished", d.name, d, state))
    if not matches:
        return None, None
    _, _, queue_dir, state = max(matches, key=lambda m: m[:2])
    state.pop("queue_dir", None)  # load_queue_state's annotation, not part of the file
    return queue_dir, state


def _inbox_discard(inbox, active, daemon, daemon_path, status, reason):
    """Move an active file to failed/ with a timestamp (no queue dir to name it after)."""
    dest = inbox / "failed" / f"{time.strftime('%Y%m%d_%H%M%S')}_{active.name}"
    active.rename(dest)
    print(f"  {status}: {reason} -> {dest}", flush=True)
    daemon["processed"].append({"file": active.name, "status": status,
                                "reason": reason, "moved_to": str(dest)})
    save_state(daemon_path, daemon)


def _inbox_run(inbox, active, runs, queue_dir, state, args, daemon, daemon_path,
               *, resumed=False):
    """Run (or resume) one inbox job's queue, then file it under done/ or failed/."""
    daemon["current"] = {"file": active.name, "queue_dir": str(queue_dir),
                         "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                         "resumed": resumed}
    save_state(daemon_path, daemon)

    results = run_queue(runs, queue_dir, state, args, lane_logs=True)
    ok = (len(results) == len(runs)
          and all(r["status"] == "success" for r in results))
    bucket = "done" if ok else "failed"
    dest = inbox / bucket / f"{queue_dir.name}_{active.name}"
    active.rename(dest)
    print(f"  {active.name} -> {bucket}/ ({queue_dir})", flush=True)
    daemon["processed"].append({"file": active.name, "queue_dir": str(queue_dir),
                                "status": "success" if ok else "failed",
                                "moved_to": str(dest), "resumed": resumed})
    daemon["current"] = None
    save_state(daemon_path, daemon)


def resume_active(inbox, active, parallel, args, daemon, daemon_path):
    """Pick up a file a previous daemon left in active/ (it died mid-queue).

    Resumes its queue the way --resume does: successful entries stay done,
    in-flight and failed ones relaunch from checkpoints/latest.pt when they
    have one. Returns False when the queue belongs to a runner that is still
    alive (left in place for it)."""
    print(f"\n[{time.strftime('%Y-%m-%d %H:%M:%S')}] found {active.name} in active/ "
          f"-- resuming", flush=True)
    queue_dir, state = find_inbox_queue_dir(active.name)
    if queue_dir is None:
        _inbox_discard(inbox, active, daemon, daemon_path, "orphaned",
                       "no runs/queue__*/queue_state.yaml records this inbox file")
        return True
    if state.get("pid") != os.getpid() and run_records.queue_is_live(state):
        print(f"  {queue_dir} is still being run by pid {state.get('pid')} -- leaving it",
              flush=True)
        return False
    try:
        runs = load_queue(state["queue_file"])
    except (SystemExit, KeyError, OSError) as e:
        _inbox_discard(inbox, active, daemon, daemon_path, "orphaned",
                       f"cannot reload {state.get('queue_file')} from {queue_dir}: {e}")
        return True
    state["parallel"] = parallel
    succeeded_before = sum(1 for e in state.get("completed", []) if e["status"] == "success")
    print(f"  Resuming queue {queue_dir} ({succeeded_before}/{len(runs)} succeeded)", flush=True)
    _inbox_run(inbox, active, runs, queue_dir, state, args, daemon, daemon_path, resumed=True)
    return True


def inbox_loop(args):
    """Process queue/config YAMLs dropped into the inbox, in filename order.

    Files stranded in active/ by a previous daemon are resumed first."""
    inbox = Path(args.inbox)
    for sub in ("active", "done", "failed"):
        (inbox / sub).mkdir(parents=True, exist_ok=True)
    parallel = args.parallel or 1
    if parallel < 1:
        print(f"Error: --parallel must be >= 1 (got {parallel})")
        return 1

    daemon = {
        "pid": os.getpid(),
        "hostname": socket.gethostname(),
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "parallel": parallel,
        "status": "running",
        "current": None,
        "processed": [],
    }
    daemon_path = _daemon_state_path(inbox)
    save_state(daemon_path, daemon)
    print(f"=== Inbox daemon: {inbox} ({parallel} lane(s), pid {os.getpid()}) ===")
    print(f"  Drop queue YAMLs or training configs into {inbox}/ — processed in "
          f"filename order; results in {inbox}/done/ and {inbox}/failed/.", flush=True)

    idle_announced = False
    left_alone = set()  # active/ files owned by a runner that is still alive
    try:
        while _interrupt_count == 0:
            stranded = [p for p in inbox_active(inbox) if p.name not in left_alone]
            if stranded:
                idle_announced = False
                if not resume_active(inbox, stranded[0], parallel, args, daemon, daemon_path):
                    left_alone.add(stranded[0].name)
                continue

            files = run_records.inbox_pending(inbox)
            if not files:
                if args.inbox_once:
                    print("Inbox empty — exiting (--inbox-once).")
                    break
                if not idle_announced:
                    print(f"  [{time.strftime('%H:%M:%S')}] inbox empty — waiting", flush=True)
                    idle_announced = True
                time.sleep(args.inbox_poll)
                continue
            idle_announced = False

            src = files[0]
            active = inbox / "active" / src.name
            src.rename(active)
            print(f"\n[{time.strftime('%Y-%m-%d %H:%M:%S')}] picked up {src.name}", flush=True)
            try:
                runs = load_inputs([str(active)])
            except SystemExit:
                _inbox_discard(inbox, active, daemon, daemon_path, "rejected",
                               "not a queue file or training config")
                continue

            queue_dir = new_queue_dir()
            queue_file = write_queue_file(queue_dir, runs)
            shutil.copy2(active, queue_dir / "inbox_source.yaml")
            # inbox_file lets a restarted daemon find this queue for the
            # file it finds in active/ (resume_active).
            state = fresh_state(queue_file, parallel, inbox_file=src.name)
            # state is saved by run_queue at launch; write it now too so an
            # interruption before the first launch still leaves a resumable dir
            save_state(queue_dir / "queue_state.yaml", state)
            _inbox_run(inbox, active, runs, queue_dir, state, args, daemon, daemon_path)
    finally:
        daemon["status"] = "finished"
        daemon["ended_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        daemon["current"] = None
        save_state(daemon_path, daemon)
    return 0


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv=None):
    global _interrupt_count
    _interrupt_count = 0
    argv = sys.argv[1:] if argv is None else list(argv)
    args = parse_args(argv)

    if args.detach:
        return detach(args, argv)

    if args.inbox:
        prev = install_signal_handlers()
        try:
            return inbox_loop(args)
        finally:
            restore_signal_handlers(prev)

    detached = args.queue_dir is not None
    if args.resume:
        state = load_state(args.resume)
        queue_dir = Path(args.resume).parent
        runs = load_queue(state["queue_file"])
        completed = state.get("completed", [])
        parallel = args.parallel or state.get("parallel") or 1
        state["parallel"] = parallel
        succeeded_before = sum(1 for e in completed if e["status"] == "success")
        print(f"Resuming queue from {args.resume} "
              f"({succeeded_before}/{len(runs)} succeeded)")
    else:
        if not args.files:
            print("Error: queue/config files are required (or use --resume / --inbox)")
            sys.exit(1)
        runs = load_inputs(args.files)
        parallel = args.parallel or 1
        if detached:
            queue_dir = Path(args.queue_dir)
            queue_dir.mkdir(parents=True, exist_ok=True)
        elif args.dry_run:
            queue_dir = Path("runs") / "queue__dry-run"  # never created
        else:
            queue_dir = new_queue_dir()
        queue_file = (queue_dir / "queue.yaml" if args.dry_run
                      else write_queue_file(queue_dir, runs))
        state = fresh_state(queue_file, parallel)

    if parallel < 1:
        print(f"Error: --parallel must be >= 1 (got {parallel})")
        sys.exit(1)

    prev = install_signal_handlers()
    try:
        run_queue(runs, queue_dir, state, args, lane_logs=(parallel > 1 or detached))
    finally:
        restore_signal_handlers(prev)
    return 0


if __name__ == "__main__":
    # Not a workstation job itself: each lane is one (launch_run, megamek_gym/workstation.py).
    sys.exit(main() or 0)
