"""Per-process CPU resource sizing for training lanes.

The torch intra-op thread count of a trainer's main process is a property of
the machine and of how many lanes share it, not of the experiment, so it is
never a config field. Resolution order (see `torch_threads`):

1. ``MEGAMEK_TORCH_THREADS`` in the environment — set by train_queue.py per
   lane (`lane_torch_threads`) or by the operator (compose.yaml, shell).
2. GPU training: 2 (the GPU does the math; the main process only feeds it).
3. CPU training, no cap given: half the logical CPUs (solo-lane default).
"""
import os

ENV_VAR = "MEGAMEK_TORCH_THREADS"
GPU_THREADS = 2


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
