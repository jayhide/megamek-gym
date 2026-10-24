"""Checkpoint retention for a run's checkpoints/ directory.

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
