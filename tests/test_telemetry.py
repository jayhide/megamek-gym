"""Unit tests for megamek_gym.telemetry (SystemTelemetry sampler)."""

import subprocess
import sys
from collections import namedtuple

import psutil
import pytest

from megamek_gym import telemetry
from megamek_gym.telemetry import SystemTelemetry


EXPECTED_KEYS = {
    "sys/tree_cpu_pct",
    "sys/tree_cpu_cores",
    "sys/tree_rss_mb",
    "sys/n_processes",
    "sys/cpu_pct",
    "sys/cpu_cores_total",
    "sys/ram_available_mb",
    "sys/ram_used_pct",
    "sys/swap_used_mb",
}


def test_sample_keys_and_ranges():
    t = SystemTelemetry(device=None)
    metrics = t.sample()
    assert EXPECTED_KEYS <= set(metrics)
    # No GPU keys without a cuda device
    assert not any(k.startswith("sys/vram") or k.startswith("sys/gpu") for k in metrics)
    assert metrics["sys/tree_rss_mb"] > 0
    assert metrics["sys/n_processes"] >= 1
    assert metrics["sys/ram_available_mb"] > 0
    assert 0 <= metrics["sys/ram_used_pct"] <= 100
    assert metrics["sys/tree_cpu_pct"] >= 0
    assert metrics["sys/tree_cpu_cores"] == pytest.approx(metrics["sys/tree_cpu_pct"] / 100.0)


def test_child_process_counted_and_death_tolerated():
    t = SystemTelemetry(device=None)
    baseline = t.sample()["sys/n_processes"]
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        assert t.sample()["sys/n_processes"] == baseline + 1
    finally:
        child.kill()
        child.wait()
    # Dead child must not break the next sample
    metrics = t.sample()
    assert metrics["sys/tree_rss_mb"] > 0


def test_low_ram_warning(monkeypatch):
    t = SystemTelemetry(device=None)
    FakeVM = namedtuple("FakeVM", ["available", "total", "percent"])
    low = FakeVM(available=1 * 2**30, total=32 * 2**30, percent=97.0)
    monkeypatch.setattr(psutil, "virtual_memory", lambda: low)
    t.sample()
    assert any("RAM low" in w for w in t.last_warnings)


def test_swap_growth_warning(monkeypatch):
    t = SystemTelemetry(device=None)
    FakeSwap = namedtuple("FakeSwap", ["used"])
    grown = FakeSwap(used=int(t._swap_baseline_mb * 2**20)
                     + int((telemetry.SWAP_GROWTH_WARN_MB + 50) * 2**20))
    monkeypatch.setattr(psutil, "swap_memory", lambda: grown)
    t.sample()
    assert any("Swap" in w for w in t.last_warnings)


def test_no_warnings_under_normal_conditions():
    t = SystemTelemetry(device=None)
    t.sample()
    # Machine running the tests should not itself be under memory pressure;
    # if this fails, the warning thresholds are misfiring on healthy load.
    assert t.last_warnings == []


def test_log_writes_scalars_and_returns_warnings():
    t = SystemTelemetry(device=None)

    class FakeWriter:
        def __init__(self):
            self.scalars = {}

        def add_scalar(self, key, value, step):
            self.scalars[key] = (value, step)

    writer = FakeWriter()
    warnings = t.log(writer, global_step=123)
    assert EXPECTED_KEYS <= set(writer.scalars)
    assert all(step == 123 for _, step in writer.scalars.values())
    assert warnings == t.last_warnings
