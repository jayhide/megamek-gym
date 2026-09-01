"""System resource telemetry for training runs.

Samples CPU, RAM, and GPU usage for the whole training process tree —
the main process plus AsyncVectorEnv workers and any JVM children they
spawn — so resource pressure shows up in TensorBoard (``sys/``) instead
of only as an unexplained SPS drop.
"""

from __future__ import annotations

import os

import psutil

# Warn when system available RAM falls below this fraction of total.
LOW_RAM_FRACTION = 0.10
# Warn when swap usage grows by more than this since training started (MB).
SWAP_GROWTH_WARN_MB = 100.0


class SystemTelemetry:
    """Per-update sampler for process-tree and system resource usage.

    ``cpu_percent`` measures utilization since the previous call on the
    same ``psutil.Process`` object, so process handles are kept in a
    registry across samples; the constructor takes a priming sample so the
    first real sample reports meaningful CPU numbers.
    """

    def __init__(self, device=None):
        self._proc = psutil.Process()
        self._tracked: dict[int, psutil.Process] = {}
        self._device = device if getattr(device, "type", None) == "cuda" else None
        self._swap_baseline_mb = psutil.swap_memory().used / 2**20
        psutil.cpu_percent(None)  # prime the system-wide counter
        self.last_warnings: list[str] = []
        self.sample()  # prime per-process counters
        self.last_warnings = []

    def _tree(self) -> list[psutil.Process]:
        procs = [self._proc]
        try:
            procs += self._proc.children(recursive=True)
        except psutil.Error:
            pass
        return procs

    def sample(self) -> dict[str, float]:
        """Sample all metrics; also refreshes ``last_warnings``."""
        tree_cpu = 0.0
        tree_rss = 0
        tracked: dict[int, psutil.Process] = {}
        for p in self._tree():
            proc = self._tracked.get(p.pid, p)
            try:
                tree_cpu += proc.cpu_percent(None)
                tree_rss += proc.memory_info().rss
            except psutil.Error:
                continue  # process exited between listing and query
            tracked[proc.pid] = proc
        self._tracked = tracked

        vm = psutil.virtual_memory()
        swap = psutil.swap_memory()
        n_cores = os.cpu_count() or 1
        metrics = {
            # Sum across the tree: 100 = one core fully busy.
            "sys/tree_cpu_pct": tree_cpu,
            "sys/tree_cpu_cores": tree_cpu / 100.0,
            "sys/tree_rss_mb": tree_rss / 2**20,
            "sys/n_processes": float(len(tracked)),
            # System-wide, 0-100 regardless of core count.
            "sys/cpu_pct": psutil.cpu_percent(None),
            "sys/cpu_cores_total": float(n_cores),
            "sys/ram_available_mb": vm.available / 2**20,
            "sys/ram_used_pct": vm.percent,
            "sys/swap_used_mb": swap.used / 2**20,
        }
        metrics.update(self._gpu_metrics())

        self.last_warnings = self._compute_warnings(vm, metrics)
        return metrics

    def _gpu_metrics(self) -> dict[str, float]:
        if self._device is None:
            return {}
        import torch

        metrics = {}
        try:
            free, total = torch.cuda.mem_get_info(self._device)
            metrics["sys/vram_used_mb"] = (total - free) / 2**20
            metrics["sys/vram_total_mb"] = total / 2**20
            metrics["sys/vram_reserved_mb"] = torch.cuda.memory_reserved(self._device) / 2**20
        except Exception:
            return metrics
        try:
            # Needs pynvml; skip silently when unavailable.
            metrics["sys/gpu_util_pct"] = float(torch.cuda.utilization(self._device))
        except Exception:
            pass
        return metrics

    def _compute_warnings(self, vm, metrics: dict[str, float]) -> list[str]:
        warnings = []
        if vm.available < LOW_RAM_FRACTION * vm.total:
            warnings.append(
                f"System RAM low: {vm.available / 2**20:.0f} MB available "
                f"({100 - vm.percent:.0f}% of {vm.total / 2**20:.0f} MB) — "
                f"process tree using {metrics['sys/tree_rss_mb']:.0f} MB"
            )
        swap_growth = metrics["sys/swap_used_mb"] - self._swap_baseline_mb
        if swap_growth > SWAP_GROWTH_WARN_MB:
            warnings.append(
                f"Swap usage grew {swap_growth:.0f} MB since training started "
                f"({metrics['sys/swap_used_mb']:.0f} MB total) — likely thrashing; "
                f"reduce num_envs"
            )
        vram_total = metrics.get("sys/vram_total_mb")
        if vram_total and metrics.get("sys/vram_used_mb", 0.0) > 0.9 * vram_total:
            warnings.append(
                f"GPU VRAM nearly full: {metrics['sys/vram_used_mb']:.0f} / "
                f"{vram_total:.0f} MB used"
            )
        return warnings

    def log(self, writer, global_step: int) -> list[str]:
        """Sample, write all metrics to TensorBoard, return any warnings."""
        for key, value in self.sample().items():
            writer.add_scalar(key, value, global_step)
        return self.last_warnings
