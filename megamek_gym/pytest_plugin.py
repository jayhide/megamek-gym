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


def pytest_collection_modifyitems(config, items):
    """Auto-exclude validation tests when running under xdist.

    Validation tests share a session-scoped trace fixture that already
    parallelizes internally via ThreadPoolExecutor.  Distributing them
    across xdist workers would duplicate trace collection, cause port
    conflicts, and exhaust memory.
    """
    if not _is_xdist_active(config):
        return
    # Don't override if user explicitly requested validation via -m
    try:
        markexpr = config.getoption("markexpr", default="")
    except (ValueError, AttributeError):
        markexpr = ""
    if markexpr:
        return

    skip_validation = pytest.mark.skip(reason="validation tests excluded under xdist")
    kept = []
    deselected = []
    for item in items:
        if item.get_closest_marker("validation"):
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
