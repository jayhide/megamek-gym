"""Checkpoint loading and retention for a run's checkpoints/ directory.

Loading (`load_checkpoint`): every tool that opens a .pt file goes through
this one function, which pins ``weights_only=True``. Checkpoints are rsynced
back from a rented box (sync_runs.py), and an unrestricted ``torch.load`` is a
pickle load -- arbitrary code execution from whatever that box produced. The
trainer only stores plain Python containers/scalars and tensors (see
train_ppo.py's save_checkpoint dict), which the weights-only unpickler accepts,
so nothing needs ``add_safe_globals`` and ``weights_only=False`` is never used.

train_ppo.py writes checkpoints/step_<global_step>.pt every save_interval
updates plus checkpoints/latest.pt. A 3M-step run keeps ~25 of them (~225 MB)
and a box doing 50+ runs/day cannot ship or store that, so the trainer prunes
after every save when ``MEGAMEK_KEEP_CHECKPOINTS`` is set (0 / unset = keep
everything, the workstation default; compose.yaml sets it for the box).

Rule (`prune_checkpoints`): latest.pt and the newest step file are always
kept. The others survive only if their step is a multiple of a stride
(the saves' common step unit times a power of two), the stride doubling until
at most `keep` files remain. Because multiples of 2u are multiples of u, a
file dropped by one pass is never wanted by a later one, so applying the rule
after every save converges to the newest checkpoint plus milestones spread
evenly over the whole run — between keep/2 and keep files.
"""
import math
import os
import re
from pathlib import Path

ENV_VAR = "MEGAMEK_KEEP_CHECKPOINTS"
STEP_RE = re.compile(r"^step_(\d+)\.pt$")


def load_checkpoint(path, map_location="cpu"):
    """Load a training/BC checkpoint dict with ``weights_only=True``.

    Accepts tensors and plain Python types (dict/list/tuple/str/int/float/
    bool/None) only; a checkpoint carrying arbitrary pickled objects raises
    instead of executing them. torch is imported here so callers that only
    need the retention helpers (train_queue.py) stay light.
    """
    import torch

    return torch.load(path, map_location=map_location, weights_only=True)


def keep_checkpoints(env=None):
    """Retention count from the environment: 0 = keep all (default)."""
    env = os.environ if env is None else env
    raw = env.get(ENV_VAR)
    if raw is None:
        return 0
    try:
        return max(0, int(raw))
    except ValueError:
        return 0


def step_checkpoints(ckpt_dir):
    """step_<N>.pt files in `ckpt_dir`, oldest first (by N)."""
    ckpt_dir = Path(ckpt_dir)
    if not ckpt_dir.is_dir():
        return []
    found = []
    for p in ckpt_dir.iterdir():
        m = STEP_RE.match(p.name)
        if m:
            found.append((int(m.group(1)), p))
    return [p for _, p in sorted(found)]


def prune_checkpoints(ckpt_dir, keep):
    """Delete step checkpoints so at most `keep` remain; returns deleted paths.

    `keep` <= 0 keeps everything. latest.pt is never touched.
    """
    if keep is None or keep <= 0:
        return []
    files = step_checkpoints(ckpt_dir)
    if len(files) <= keep:
        return []
    steps = [int(STEP_RE.match(p.name).group(1)) for p in files]
    newest = steps[-1]
    stride = math.gcd(*steps) or 1

    def survivors(stride):
        return {n for n in steps if n % stride == 0} | {newest}

    while len(survivors(stride)) > keep:
        stride *= 2
    kept = survivors(stride)
    deleted = []
    for n, p in zip(steps, files):
        if n not in kept:
            try:
                p.unlink()
                deleted.append(p)
            except FileNotFoundError:
                pass
    return deleted
