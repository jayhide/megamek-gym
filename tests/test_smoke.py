"""Pytest wrappers for tools/validation/smoke_test_all.py integration tests.

The checks themselves live in the script (``smoke_test_all.TESTS``, one
implementation); each test here runs the script's function and asserts on its
``(passed, detail)`` result, with the script's detail as the failure message.

Each test launches a JVM via the Gymnasium env, so these are slow (~10-20s each).
The 11 tests run concurrently via a session-scoped fixture (ThreadPoolExecutor),
``--trace-workers`` JVMs at a time (default 4).

Deselected by default; run with:

    poetry run pytest -m integration --megamek-dir ../megamek
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed

import pytest

# Module import, not ``from ... import test_*``: the script's check functions are
# named ``test_*`` and would be collected as tests of this module.
from tools.validation import smoke_test_all as smoke

logger = logging.getLogger(__name__)


class SmokeSkipped(Exception):
    """A check that had too little data to judge (the script's ``passed is None``).

    Raised in the worker thread and turned into ``pytest.skip`` in the test
    itself: ``pytest.skip``'s exception is a ``BaseException`` the fixture's
    ``except Exception`` would not store.
    """


def _script_check(fn):
    """The script's check *fn* as a pytest task: fails with the script's detail."""
    def run(megamek_dir, port):
        passed, detail = fn(megamek_dir, port, False)
        if passed is None:
            raise SmokeSkipped(detail)
        assert passed, detail
    run.__name__ = f"_run_{fn.__name__[len('test_'):]}"
    return run


# ---------------------------------------------------------------------------
# Task registry: name -> (callable, port_offset)
# ---------------------------------------------------------------------------

SMOKE_TASKS = {
    "basic_episode":            (_script_check(smoke.test_basic_episode), 0),
    "truncation":               (_script_check(smoke.test_truncation), 1),
    "termination":              (_script_check(smoke.test_termination), 2),
    "persistent_reset":         (_script_check(smoke.test_persistent_reset), 3),
    "cross_validation":         (_script_check(smoke.test_cross_validation), 4),
    "auto_wake_pilot":          (_script_check(smoke.test_auto_wake_pilot), 5),
    "fixed_deployment":         (_script_check(smoke.test_fixed_deployment), 6),
    "board_consistency":        (_script_check(smoke.test_board_consistency), 7),
    "pilot_stats":              (_script_check(smoke.test_pilot_stats), 8),
    "feature_distributions":    (_script_check(smoke.test_feature_distributions), 9),
    "spatial_action_space":     (_script_check(smoke.test_spatial_action_space), 10),
}


# ---------------------------------------------------------------------------
# Session-scoped fixture: run all smoke tests concurrently
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def _all_smoke_results(request):
    """Run all integration smoke tests in parallel via ThreadPoolExecutor.

    Each test gets a unique port (base_port + offset).  Results are stored
    as None (pass), a ``SmokeSkipped`` (skip) or the exception that was
    raised (fail).
    """
    from megamek_gym.java_process import JavaProcess

    megamek_dir = request.getfixturevalue("megamek_dir")
    base_port = request.config.getoption("--port")

    # Pre-warm classpath to avoid concurrent Gradle invocations
    JavaProcess.warmup_classpath(megamek_dir)

    import time
    t0 = time.monotonic()

    results = {}
    from megamek_gym.pytest_plugin import jvm_pool_workers
    workers = jvm_pool_workers(request.config, len(SMOKE_TASKS))   # --trace-workers
    logger.info("Running %d smoke tests with %d parallel workers", len(SMOKE_TASKS), workers)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        future_to_name = {}
        for name, (fn, port_offset) in SMOKE_TASKS.items():
            port = base_port + port_offset
            future = pool.submit(fn, megamek_dir, port)
            future_to_name[future] = name

        for future in as_completed(future_to_name):
            name = future_to_name[future]
            try:
                future.result()
                results[name] = None  # pass
                logger.info("Smoke test %s PASSED", name)
            except Exception as e:
                results[name] = e
                logger.error("Smoke test %s FAILED: %s", name, e)

    wall = time.monotonic() - t0
    passed = sum(1 for v in results.values() if v is None)
    skipped = sum(1 for v in results.values() if isinstance(v, SmokeSkipped))
    failed = len(results) - passed - skipped
    print(f"\nSmoke tests: {passed} passed, {skipped} skipped, {failed} failed "
          f"in {wall:.1f}s\n")

    return results


def _get_smoke_result(_all_smoke_results, name):
    """Extract a smoke test result, re-raising stored exceptions."""
    result = _all_smoke_results[name]
    if isinstance(result, SmokeSkipped):
        pytest.skip(str(result))
    if result is not None:
        raise result


# ---------------------------------------------------------------------------
# Individual test classes (thin wrappers around pre-computed results)
# ---------------------------------------------------------------------------

@pytest.mark.integration
class TestBasicEpisode:
    def test_basic_episode(self, _all_smoke_results):
        _get_smoke_result(_all_smoke_results, "basic_episode")


@pytest.mark.integration
class TestTruncation:
    def test_truncation(self, _all_smoke_results):
        _get_smoke_result(_all_smoke_results, "truncation")


@pytest.mark.integration
class TestTermination:
    def test_termination(self, _all_smoke_results):
        _get_smoke_result(_all_smoke_results, "termination")


@pytest.mark.integration
class TestPersistentReset:
    def test_persistent_reset(self, _all_smoke_results):
        _get_smoke_result(_all_smoke_results, "persistent_reset")


@pytest.mark.integration
class TestCrossValidation:
    def test_cross_validation(self, _all_smoke_results):
        _get_smoke_result(_all_smoke_results, "cross_validation")


@pytest.mark.integration
class TestAutoWakePilot:
    def test_auto_wake_pilot(self, _all_smoke_results):
        _get_smoke_result(_all_smoke_results, "auto_wake_pilot")


@pytest.mark.integration
class TestFixedDeployment:
    def test_fixed_deployment(self, _all_smoke_results):
        _get_smoke_result(_all_smoke_results, "fixed_deployment")


@pytest.mark.integration
class TestBoardConsistency:
    def test_board_consistency(self, _all_smoke_results):
        _get_smoke_result(_all_smoke_results, "board_consistency")


@pytest.mark.integration
class TestPilotStats:
    def test_pilot_stats(self, _all_smoke_results):
        _get_smoke_result(_all_smoke_results, "pilot_stats")


@pytest.mark.integration
class TestSpatialActionSpace:
    def test_spatial_action_space(self, _all_smoke_results):
        _get_smoke_result(_all_smoke_results, "spatial_action_space")


@pytest.mark.integration
class TestFeatureDistributions:
    def test_feature_distributions(self, _all_smoke_results):
        _get_smoke_result(_all_smoke_results, "feature_distributions")
