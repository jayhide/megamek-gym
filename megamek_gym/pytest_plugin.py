"""pytest plugin for megamek-gym CLI options.

Registered as a pytest11 entry point so that --megamek-dir and related
options are known *before* rootdir/conftest discovery.  This prevents
pytest from treating the --megamek-dir value as a test path argument.
"""

from __future__ import annotations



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


def resolve_megamek_dir(value, checkout=None):
    """``--megamek-dir`` as ``(absolute path, base)``. A relative value (the
    default is ``../megamek``) is tried against the working directory, then
    *checkout* (default: the checkout this module is imported from; not pytest's
    rootdir, which an existing option value such as ``../megamek`` can move up a
    level), then the main checkout's root (a git worktree elsewhere shares the
    main checkout's sibling megamek repo); the first that exists wins, and
    *base* names which ("cwd", "checkout", "main checkout";
    "absolute" for an absolute value, None when none exists: the value is
    returned unchanged)."""
    import subprocess
    from pathlib import Path
    p = Path(value)
    if p.is_absolute():
        return str(p), "absolute"
    here = Path(checkout) if checkout is not None else Path(__file__).resolve().parents[1]
    bases = [("cwd", Path.cwd()), ("checkout", here)]
    try:
        common = subprocess.run(
            ["git", "-C", str(here), "rev-parse", "--path-format=absolute",
             "--git-common-dir"], capture_output=True, text=True, timeout=10).stdout.strip()
        if common:
            bases.append(("main checkout", Path(common).parent))
    except (OSError, subprocess.SubprocessError):
        pass
    for label, base in bases:
        cand = (base / p).resolve()
        if cand.is_dir():
            return str(cand), label
    return value, None


def megamek_dir_for(config):
    """The one resolution of ``--megamek-dir`` for this session (cached on
    *config*): the ``megamek_dir`` fixture and every test or fixture that needs
    the megamek tree use it."""
    cached = getattr(config, "_megamek_gym_megamek_dir", None)
    if cached is None:
        cached = resolve_megamek_dir(config.getoption("--megamek-dir"))
        config._megamek_gym_megamek_dir = cached
    return cached[0]


def pytest_report_header(config):
    """Names the megamek tree when it is not ``cwd/<--megamek-dir>`` (a worktree
    session falling back to the main checkout's megamek, for instance)."""
    try:
        megamek_dir_for(config)
    except (ValueError, AttributeError):
        return None
    path, base = config._megamek_gym_megamek_dir
    if base in ("checkout", "main checkout"):
        return (f"megamek-dir: {path} (--megamek-dir "
                f"{config.getoption('--megamek-dir')!r} resolved against the {base}, "
                "not the working directory)")
    if base is None:
        return (f"megamek-dir: {path!r} not found (tests needing the megamek tree "
                "skip or fail)")
    return None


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
    config.addinivalue_line(
        "markers",
        "exhaustive: long exhaustive equivalence enumerations, no JVM (run with -m exhaustive)",
    )
    # Disable xdist for integration/validation/stochastic — all self-parallelize
    # via ThreadPoolExecutor and must not be distributed across workers.
    try:
        markexpr = config.getoption("markexpr", default="")
    except (ValueError, AttributeError):
        markexpr = ""
    if "validation" in markexpr or "integration" in markexpr or "stochastic" in markexpr:
        # xdist >= 3 turns -n into ``dist`` / ``tx`` in its pytest_cmdline_main,
        # before this hook: numprocesses alone left the workers on, each with
        # its own --trace-workers JVM pool (8 x 6 = 48 JVMs seen 2026-12-15).
        # xdist's own pytest_configure (trylast) reads dist / tx after this.
        config.option.numprocesses = 0
        if hasattr(config.option, "dist"):
            config.option.dist = "no"
            config.option.tx = []


def pytest_collection_modifyitems(config, items):
    """Auto-exclude integration, validation, stochastic and exhaustive tests
    unless explicitly requested.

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
    if "exhaustive" not in markexpr:
        exclude_markers.add("exhaustive")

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
