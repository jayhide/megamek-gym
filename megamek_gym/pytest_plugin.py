"""pytest plugin for megamek-gym CLI options.

Registered as a pytest11 entry point so that --megamek-dir and related
options are known *before* rootdir/conftest discovery.  This prevents
pytest from treating the --megamek-dir value as a test path argument.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import pytest

from megamek_gym import workstation
# Default size of every JVM pool a test session starts (``--trace-workers``):
# the trace fixtures, the smoke tests and the per-module pools (11 until 2026-12-15).
from megamek_gym.java_process import DEFAULT_JVM_POOL

#: ``--port`` when none is given and no block can be leased (the default until 2026-12-15).
FALLBACK_PORT = 9999
JVM_MARKERS = ("validation", "integration", "stochastic")
#: Opt-in suites: a session runs their tests only when ``-m`` selects them.
#: ``jdk``: a plain ``java`` program (no MegaMek, no Gradle) as ground truth.
SUITE_MARKERS = (*JVM_MARKERS, "exhaustive", "jdk")
_MAX_IDENTS = 10


def _markexpr(config):
    try:
        return config.getoption("markexpr", default="") or ""
    except (ValueError, AttributeError):
        return ""


def selected_suites(markexpr):
    """The opt-in suites (`SUITE_MARKERS`) a session with ``-m markexpr`` runs:
    those the expression names and selects for some test carrying the marker,
    whatever other markers it names that test has. An opt-in marker it does not
    name is never run (`pytest_collection_modifyitems` drops it), so ``not
    integration`` runs none and ``not (integration or validation)`` none either.
    The one reading of the expression: the JVM-suite test (`_is_jvm_suite`:
    job kind, port lease), xdist (`pytest_configure`) and the collection
    filter all use it."""
    markexpr = (markexpr or "").strip()
    if not markexpr:
        return set()
    try:
        return _evaluate_suites(markexpr)
    except Exception:   # noqa: BLE001 -- a bad -m (pytest reports it) or a change of the private API
        words = re.findall(r"\w+", markexpr)
        return {w for i, w in enumerate(words)
                if w in SUITE_MARKERS and (i == 0 or words[i - 1] != "not")}


def _evaluate_suites(markexpr):
    """`selected_suites` through pytest's own expression parser
    (``_pytest.mark.expression``, private API: any error in it, compile or
    evaluate, falls back to the word scan in the caller)."""
    from _pytest.mark.expression import Expression
    expr = Expression.compile(markexpr)

    def matcher(true, seen):
        def match(name, /, **_kw):
            seen.add(name)
            return name in true
        return match

    # The names the expression reads, found by evaluating it (short-circuiting
    # hides a name only until an assignment reaches it).
    names, grown = [], True
    while grown and len(names) <= _MAX_IDENTS:
        grown = False
        for bits in range(1 << len(names)):
            seen = set()
            expr.evaluate(matcher({n for k, n in enumerate(names) if bits >> k & 1}, seen))
            new = sorted(seen - set(names))
            if new:
                names.extend(new)
                grown = True
                break
    names = names[:_MAX_IDENTS]
    out = set()
    for bits in range(1 << len(names)):
        true = {n for k, n in enumerate(names) if bits >> k & 1}
        suites = true & set(SUITE_MARKERS)
        if suites - out and expr.evaluate(matcher(true, set())):
            out |= suites
    return out


def _is_jvm_suite(config):
    """True when ``-m`` runs a JVM suite (`selected_suites`)."""
    return bool(selected_suites(_markexpr(config)) & set(JVM_MARKERS))


def _xdist_workers(config):
    """The number of xdist workers this session will start (0: none)."""
    n = getattr(config.option, "numprocesses", None)
    if isinstance(n, str):
        try:
            n = config.hook.pytest_xdist_auto_num_workers(config=config)
        except Exception:   # noqa: BLE001 -- sizing only
            n = (os.cpu_count() or 2) // 2
    return int(n or 0)


@pytest.hookimpl(tryfirst=True)
def pytest_cmdline_main(config):
    """Make the session a workstation job (megamek_gym/workstation.py): it
    waits for room in the machine's memory budget, then runs in its own capped
    scope. Cap by kind: the unit suite by its xdist worker count, a JVM suite a
    fixed 8 GB; ``MEGAMEK_WS_MEM`` overrides. Nothing happens inside a job, on
    an xdist worker, for --collect-only / --help, with MEGAMEK_WS=off, in CI or
    in a container; the processes the tests start are never wrapped again."""
    opt = config.option
    if hasattr(config, "workerinput") or workstation.inside_job():
        return None
    if any(getattr(opt, name, False) for name in
           ("collectonly", "help", "version", "showfixtures", "show_fixtures_per_test", "markers")):
        return None
    if not workstation.enabled():
        return None

    def release_capture():
        capman = config.pluginmanager.getplugin("capturemanager")
        if capman is not None:
            capman.stop_global_capturing()

    if _is_jvm_suite(config):
        workstation.ensure_job("jvm-suite", before_exec=release_capture)
    else:
        workstation.ensure_job("unit-suite", workers=max(1, _xdist_workers(config)),
                               before_exec=release_capture)
    # Not wrapped (an error was reported): the tests' subprocesses still must not
    # each become a job of their own.
    os.environ.setdefault(workstation.JOB_ENV, "unconfined")
    return None


def _resolve_port(config):
    """``--port`` 0 (the default) is "automatic": a JVM suite leases a free
    block of ports for the session (`workstation.lease_port_blocks`), so two
    sessions never share ports and nobody hands out ranges; anything else, and
    a session that cannot lease, uses `FALLBACK_PORT`."""
    if getattr(config.option, "port", None) not in (0, None):
        return
    base = None
    if not hasattr(config, "workerinput") and _is_jvm_suite(config):
        try:
            base = workstation.lease_port_blocks(1)
        except OSError:
            base = None
    config.option.port = base if base is not None else FALLBACK_PORT


class JvmPoolOnXdistWorker(RuntimeError):
    """A JVM pool fixture found itself on a pytest-xdist worker."""


def jvm_pool_workers(config, n_tasks=None):
    """The number of JVMs a session pool may run at once: ``--trace-workers``
    (at least 1), capped at *n_tasks*. Every JVM pool fixture sizes itself
    here, and this refuses to run on a pytest-xdist worker: each worker would
    start its own pool (8 workers x 11 JVMs = 88 JVMs, three OOM episodes,
    2026-12-14/15). ``pytest_configure`` below turns xdist off for the JVM
    suites; this is the check that a regression there fails loudly instead of
    multiplying the pool."""
    worker = (getattr(config, "workerinput", {}) or {}).get("workerid") \
        or os.environ.get("PYTEST_XDIST_WORKER")
    if worker:
        raise JvmPoolOnXdistWorker(
            f"JVM suites do not run under xdist: a JVM pool was started on xdist worker "
            f"{worker!r}, and every worker would start its own. Run the suite with -m "
            f"validation / integration / stochastic (megamek_gym/pytest_plugin.py turns "
            f"xdist off for them) or pass -n 0.")
    n = max(1, int(config.getoption("--trace-workers")))
    return min(n, n_tasks) if n_tasks else n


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
    _resolve_port(config)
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
    config.addinivalue_line(
        "markers",
        "jdk: live comparisons against a standalone java program, no MegaMek (run with -m jdk)",
    )
    # Disable xdist for integration/validation/stochastic — all self-parallelize
    # via ThreadPoolExecutor and must not be distributed across workers.
    if _is_jvm_suite(config):
        # xdist >= 3 turns -n into ``dist`` / ``tx`` in its pytest_cmdline_main,
        # before this hook: numprocesses alone left the workers on, each with
        # its own --trace-workers JVM pool (8 x 6 = 48 JVMs seen 2026-12-15).
        # xdist's own pytest_configure (trylast) reads dist / tx after this.
        config.option.numprocesses = 0
        if hasattr(config.option, "dist"):
            config.option.dist = "no"
            config.option.tx = []


def pytest_ignore_collect(collection_path):
    """Never collect from this checkout's ``runs/`` (pinned code copies with
    their own tests). ``norecursedirs`` says so too, but ``--megamek-dir
    ../megamek`` written with a space moves pytest's rootdir to the common
    parent, where pyproject.toml's settings are not read."""
    runs = Path(__file__).resolve().parents[1] / "runs"
    return True if collection_path == runs or runs in collection_path.parents else None


def pytest_collection_modifyitems(config, items):
    """Auto-exclude integration, validation, stochastic and exhaustive tests
    unless explicitly requested.

    A bare ``pytest`` run executes only unit tests (fast, no JVM).
    Use ``-m integration`` or ``-m validation`` to include those suites.
    Integration tests run under xdist (port isolation via worker stride).
    Validation tests disable xdist (they self-parallelize internally).
    """
    # Exclude the opt-in markers the expression does not select (`selected_suites`)
    exclude_markers = set(SUITE_MARKERS) - selected_suites(_markexpr(config))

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
        default=0,
        type=int,
        help="Base TCP port for the Java bridge. Default 0 = automatic: a JVM suite leases a "
             "free block of 200 ports (megamek_gym/workstation.py); 9999 where it cannot",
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
        default=DEFAULT_JVM_POOL,
        type=int,
        help=f"JVMs a session runs at once: trace collection, smoke tests and the "
             f"per-module pools (default {DEFAULT_JVM_POOL}; 1 = sequential)",
    )
    parser.addoption(
        "--rng-seed",
        default=-1,
        type=int,
        help="Integer seed for deterministic Java RNG (-1 = stochastic, default)",
    )
