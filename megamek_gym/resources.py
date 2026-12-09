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
`minibatch_layout_error` is the check of the other cut of the batch (into
minibatches), here so that train_queue.py can run it at load without
importing the trainer (and torch).

Evaluation (`eval.py`) is a different shape: one env, a batch-1 forward
between sim steps. It runs on one torch thread (`eval_torch_threads`):
torch's default pool (one thread per physical core) spins between forwards
and, on a machine whose cores are all busy, every forward waits for all of
its threads to be scheduled — 0.6 ms on one thread vs 60 ms on 16 on the
loaded workstation, and eight such eval lanes put the box at load ~126 on
32 threads (docs/experiments/2026-11-26-training-efficiency.md).
``MEGAMEK_EVAL_THREADS`` overrides it.

The cyclic garbage collector of a sim process (`tune_gc`, called by a
training env worker and by `eval.py` once their first game is over): the sim
builds ~175,000 container objects that live for the whole process (the
line-of-sight table, the boards' tables) and then allocates thousands of
short-lived tuples and dicts per step without ever making a reference cycle,
so the collector finds nothing and, at CPython's default thresholds, walks
the young objects ~6 times per step and all the old ones every ~20 steps:
14-19 % of a Locust / Jenner step's CPU, 9 % of a Trebuchet's
(docs/experiments/2026-11-29-compiled-selection-and-jumps.md). `tune_gc`
moves what exists to the permanent generation (`gc.freeze`) and raises the
young-generation threshold; it changes no result (reference counting frees
everything as before). ``MEGAMEK_GC_TUNING=0`` switches it off.
"""
import gc
import os

ENV_VAR = "MEGAMEK_TORCH_THREADS"
GPU_THREADS = 2

EVAL_ENV_VAR = "MEGAMEK_EVAL_THREADS"
EVAL_THREADS = 1

CHUNK_ENV_VAR = "MEGAMEK_UPDATE_CHUNK"
CPU_UPDATE_CHUNK = 64

GC_ENV_VAR = "MEGAMEK_GC_TUNING"
#: young-generation threshold after `tune_gc` (CPython's default: 700)
GC_GEN0_THRESHOLD = 10_000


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


def gc_tuning_enabled(env=None):
    """True unless ``MEGAMEK_GC_TUNING`` is ``0`` / ``false`` / ``off`` / ``no``."""
    env = os.environ if env is None else env
    return env.get(GC_ENV_VAR, "1").strip().lower() not in ("0", "false", "off", "no")


def tune_gc(env=None):
    """Tune the cyclic GC of a sim process whose long-lived tables are built.

    Collects once, moves every object alive now to the permanent generation
    (`gc.freeze`: the collector no longer walks them) and raises the
    young-generation threshold to `GC_GEN0_THRESHOLD` (the other two
    thresholds stay). Garbage cycles made afterwards are still collected.
    Returns True when applied, False when ``MEGAMEK_GC_TUNING`` switched it
    off (nothing is touched then).
    """
    if not gc_tuning_enabled(env):
        return False
    gc.collect()
    gc.freeze()
    _g0, g1, g2 = gc.get_threshold()
    gc.set_threshold(GC_GEN0_THRESHOLD, g1, g2)
    return True


def gc_tune_after_first_episode(env):
    """Wrap a Gymnasium *env* so that `tune_gc` runs once, when its first
    episode ends (every table the sim builds lazily exists by then). The
    wrapper changes nothing else."""
    import gymnasium as gym

    class GcTuneAfterFirstEpisode(gym.Wrapper):
        def __init__(self, env):
            super().__init__(env)
            self._gc_tuned = False

        def step(self, action):
            out = self.env.step(action)
            if not self._gc_tuned and (out[2] or out[3]):
                self._gc_tuned = True
                tune_gc()
            return out

    return GcTuneAfterFirstEpisode(env)


def minibatch_layout_error(batch_size: int, num_minibatches: int) -> str | None:
    """Why a batch of ``batch_size`` samples cannot be cut into minibatches of
    ``batch_size // num_minibatches`` (the update loop's slices), or None.

    The loop slices ``range(0, batch_size, minibatch_size)``: a batch that does
    not divide leaves a tail minibatch of ``batch_size % minibatch_size``
    samples. A minibatch of one sample (the tail, or every minibatch when
    ``batch_size // num_minibatches`` is 1) normalises its advantage by
    ``std()`` of one value (NaN), and the NaN gradient reaches every weight
    through the optimizer step (the next forward pass then fails on NaN
    logits); a minibatch size of 0 has no slices at all.
    These are refused; any other layout, a larger tail included, trains as
    before."""
    if num_minibatches < 1:
        return f"num_minibatches must be >= 1, got {num_minibatches}"
    minibatch_size = batch_size // num_minibatches
    if minibatch_size < 1:
        return (f"num_minibatches ({num_minibatches}) exceeds the batch "
                f"(num_envs x num_steps = {batch_size})")
    if minibatch_size == 1:
        return (f"minibatches of one sample (batch of {batch_size} = num_envs x num_steps, "
                f"num_minibatches {num_minibatches}): the advantage normalisation of one "
                "value (std) is NaN and would turn every weight NaN")
    if batch_size % minibatch_size == 1:
        return (f"batch of {batch_size} samples (num_envs x num_steps) in minibatches of "
                f"{minibatch_size} (batch // num_minibatches {num_minibatches}) leaves a "
                "one-sample tail minibatch, whose advantage normalisation (std of one "
                "value) is NaN and would turn every weight NaN: choose num_envs / "
                "num_steps / num_minibatches so the tail is not one sample "
                "(e.g. a batch divisible by num_minibatches)")
    return None
