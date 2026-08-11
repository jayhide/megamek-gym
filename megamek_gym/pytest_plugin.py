"""pytest plugin for megamek-gym CLI options.

Registered as a pytest11 entry point so that --megamek-dir and related
options are known *before* rootdir/conftest discovery.  This prevents
pytest from treating the --megamek-dir value as a test path argument.
"""

from __future__ import annotations

import pytest


def _is_xdist_active(config):
    """Return True if pytest-xdist is distributing tests across workers.

    Works on both the controller (has numprocesses option) and worker
    nodes (have workerinput attribute).
    """
    if hasattr(config, "workerinput"):
        return True  # we're on an xdist worker
    try:
        return bool(config.getoption("numprocesses"))
    except (ValueError, AttributeError):
        return False


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "integration: smoke tests requiring a live JVM",
    )
    config.addinivalue_line(
        "markers",
        "validation: sim-vs-Java cross-validation requiring a live JVM",
    )
    config.addinivalue_line(
        "markers",
        "stochastic: non-deterministic tests with combat RNG (run with -m stochastic)",
    )
    # Disable xdist for integration/validation/stochastic — all self-parallelize
    # via ThreadPoolExecutor and must not be distributed across workers.
    try:
        markexpr = config.getoption("markexpr", default="")
    except (ValueError, AttributeError):
        markexpr = ""
    if "validation" in markexpr or "integration" in markexpr or "stochastic" in markexpr:
        config.option.numprocesses = 0


def pytest_collection_modifyitems(config, items):
    """Auto-exclude integration and validation tests unless explicitly requested.

    A bare ``pytest`` run executes only unit tests (fast, no JVM).
    Use ``-m integration`` or ``-m validation`` to include those suites.
    Integration tests run under xdist (port isolation via worker stride).
    Validation tests disable xdist (they self-parallelize internally).
    """
    try:
        markexpr = config.getoption("markexpr", default="")
    except (ValueError, AttributeError):
        markexpr = ""

    # Determine which markers to exclude (those not explicitly requested)
    exclude_markers = set()
    if "integration" not in markexpr:
        exclude_markers.add("integration")
    if "validation" not in markexpr:
        exclude_markers.add("validation")
    if "stochastic" not in markexpr:
        exclude_markers.add("stochastic")

    if not exclude_markers:
        return

    kept = []
    deselected = []
    for item in items:
        if any(item.get_closest_marker(m) for m in exclude_markers):
            deselected.append(item)
        else:
            kept.append(item)
    if deselected:
        config.hook.pytest_deselected(items=deselected)
        items[:] = kept



def pytest_addoption(parser):
    parser.addoption(
        "--megamek-dir",
        default="../megamek",
        help="Path to MegaMek checkout (for integration/validation tests)",
    )
    parser.addoption(
        "--port",
        default=9999,
        type=int,
        help="Base TCP port for Java bridge (for integration/validation tests)",
    )
    parser.addoption(
        "--max-rounds",
        default=10,
        type=int,
        help="Max game rounds for Java trace collection (validation tests)",
    )
    parser.addoption(
        "--random-actions",
        action="store_true",
        default=False,
        help="Use random actions in Java trace (better for damage/heat validation)",
    )
    parser.addoption(
        "--trace-workers",
        default=11,
        type=int,
        help="Parallel workers for trace collection (1 = sequential)",
    )
    parser.addoption(
        "--rng-seed",
        default=-1,
        type=int,
        help="Integer seed for deterministic Java RNG (-1 = stochastic, default)",
    )
