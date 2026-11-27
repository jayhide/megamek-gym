"""Per-process CPU resource sizing for training lanes.

The torch intra-op thread count of a trainer's main process is a property of
the machine and of how many lanes share it, not of the experiment, so it is
never a config field. Resolution order (see `torch_threads`):

1. ``MEGAMEK_TORCH_THREADS`` in the environment — set by train_queue.py per
   lane (`lane_torch_threads`) or by the operator (compose.yaml, shell).
2. GPU training: 2 (the GPU does the math; the main process only feeds it).
3. CPU training, no cap given: half the logical CPUs (solo-lane default).

The PPO update's chunk size (`update_chunk`) is the same kind of knob: how
many samples of a minibatch go through the network per forward/backward
pass. Gradients accumulate across the chunks and the optimizer steps once
per minibatch, so the result is the same gradient; only the working set
changes. On CPU a whole 1216-sample minibatch keeps ~250 MB of activations
live, which makes the update memory-bandwidth-bound and collapses when
several lanes update at once; 64-sample chunks stay in cache.
``MEGAMEK_UPDATE_CHUNK`` overrides the default (0 = whole minibatch).

Evaluation (`eval.py`) is a different shape: one env, a batch-1 forward
between sim steps. It runs on one torch thread (`eval_torch_threads`):
torch's default pool (one thread per physical core) spins between forwards
and, on a machine whose cores are all busy, every forward waits for all of
its threads to be scheduled — 0.6 ms on one thread vs 60 ms on 16 on the
loaded workstation, and eight such eval lanes put the box at load ~126 on
32 threads (docs/experiments/2026-11-26-training-efficiency.md).
``MEGAMEK_EVAL_THREADS`` overrides it.
"""
import os

ENV_VAR = "MEGAMEK_TORCH_THREADS"
GPU_THREADS = 2

EVAL_ENV_VAR = "MEGAMEK_EVAL_THREADS"
EVAL_THREADS = 1

CHUNK_ENV_VAR = "MEGAMEK_UPDATE_CHUNK"
CPU_UPDATE_CHUNK = 64


def _cpu_count(cpu_count=None):
    return cpu_count if cpu_count is not None else (os.cpu_count() or 2)


def lane_torch_threads(parallel, cpu_count=None):
    """Torch threads for each of `parallel` CPU lanes sharing one machine.

    Half the logical CPUs (the solo-lane default) divided among the lanes,
    never below 1: 16 threads / 2 lanes -> 4; 32 / 4 -> 4; 96 / 8 -> 6.
    """
    parallel = max(1, int(parallel or 1))
    return max(1, _cpu_count(cpu_count) // 2 // parallel)


def torch_threads(device_type, cpu_count=None, env=None):
    """Resolve the main process's torch intra-op thread count.

    `device_type` is "cuda" or "cpu". A positive integer in
    ``MEGAMEK_TORCH_THREADS`` wins (it applies to GPU runs too, so a shared
    box can throttle them); anything unparseable is ignored.
    """
    env = os.environ if env is None else env
    raw = env.get(ENV_VAR)
    if raw is not None:
        try:
            value = int(raw)
        except ValueError:
            value = 0
        if value > 0:
            return value
    if device_type == "cuda":
        return GPU_THREADS
    return max(1, _cpu_count(cpu_count) // 2)


def update_chunk(device_type, env=None):
    """Samples per forward/backward pass inside one PPO minibatch.

    0 means the whole minibatch in one pass. A non-negative integer in
    ``MEGAMEK_UPDATE_CHUNK`` wins; anything else (unset, empty, negative,
    unparseable) falls back to the default: 64 on CPU, 0 on GPU (the GPU
    has no cache to stay inside, and fewer, larger passes are faster there).
    """
    env = os.environ if env is None else env
    raw = env.get(CHUNK_ENV_VAR)
    if raw is not None:
        try:
            value = int(raw)
        except ValueError:
            value = -1
        if value >= 0:
            return value
    return 0 if device_type == "cuda" else CPU_UPDATE_CHUNK


def eval_torch_threads(env=None):
    """Torch intra-op threads for an evaluation process (batch-1 forwards).

    1 unless ``MEGAMEK_EVAL_THREADS`` holds a positive integer. Deliberately
    not ``MEGAMEK_TORCH_THREADS``: that is the training lanes' update budget.
    """
    env = os.environ if env is None else env
    try:
        value = int(env.get(EVAL_ENV_VAR, ""))
    except ValueError:
        value = 0
    return value if value > 0 else EVAL_THREADS
