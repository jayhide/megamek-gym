"""megamek_gym/pytest_plugin.py: one resolution of ``--megamek-dir`` per session
(the ``megamek_dir`` fixture, ``_all_traces`` and the tests that need the tree
all use it), and the report header naming the tree when it is not under the
working directory (a worktree session falling back to the main checkout's);
the JVM suites run without xdist, and a JVM pool refuses an xdist worker."""

from __future__ import annotations

import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

import megamek_gym.pytest_plugin as plugin
from megamek_gym.pytest_plugin import megamek_dir_for, pytest_report_header, resolve_megamek_dir

real_resolve = resolve_megamek_dir


def _config(value):
    return types.SimpleNamespace(getoption=lambda name: value)


def test_resolution_order(tmp_path, monkeypatch):
    cwd, root = tmp_path / "a" / "cwd", tmp_path / "b" / "root"
    cwd.mkdir(parents=True)
    root.mkdir(parents=True)
    monkeypatch.chdir(cwd)
    assert resolve_megamek_dir(str(tmp_path), root) == (str(tmp_path), "absolute")
    assert resolve_megamek_dir("../mm", root) == ("../mm", None)        # nowhere
    (root.parent / "mm").mkdir()
    assert resolve_megamek_dir("../mm", root) == (str(root.parent / "mm"), "checkout")
    (cwd.parent / "mm").mkdir()
    assert resolve_megamek_dir("../mm", root) == (str(cwd.parent / "mm"), "cwd")


def test_one_resolution_per_session_and_the_header(tmp_path, monkeypatch):
    cwd, root = tmp_path / "a" / "cwd", tmp_path / "b" / "root"
    cwd.mkdir(parents=True)
    (root.parent / "mm").mkdir(parents=True)
    root.mkdir()
    monkeypatch.chdir(cwd)
    monkeypatch.setattr(plugin, "resolve_megamek_dir",
                        lambda v: real_resolve(v, root))      # this checkout = root
    cfg = _config("../mm")
    assert megamek_dir_for(cfg) == str(root.parent / "mm")
    header = pytest_report_header(cfg)
    assert str(root.parent / "mm") in header and "checkout" in header
    (cwd.parent / "mm").mkdir()
    assert megamek_dir_for(cfg) == str(root.parent / "mm")    # cached for the session
    cfg2 = _config("../mm")
    assert megamek_dir_for(cfg2) == str(cwd.parent / "mm")
    assert pytest_report_header(cfg2) is None                 # the usual case: silent


def test_the_fixture_is_the_session_resolution(request, megamek_dir):
    assert megamek_dir == megamek_dir_for(request.config)


def test_the_default_checkout_is_this_package_s_tree():
    """Not pytest's rootdir: ``pytest --megamek-dir ../megamek`` makes the rootdir
    the common parent of the repo and ../megamek."""
    root = Path(plugin.__file__).resolve().parents[1]
    assert (root / "megamek_gym" / "pytest_plugin.py").is_file()


def test_jvm_suites_turn_xdist_off(tmp_path, monkeypatch):
    """``-m validation`` / ``integration`` / ``stochastic`` run in one process:
    the JVM pool is bounded by ``--trace-workers`` alone. xdist >= 3 has already
    turned ``-n`` into ``dist`` / ``tx`` when ``pytest_configure`` runs; with
    only ``numprocesses`` reset, ``-n auto`` kept 8 workers with a pool each
    (48 JVMs, 2026-12-15)."""
    monkeypatch.setenv("MEGAMEK_WS_DIR", str(tmp_path / "ws"))   # the port lease: not the machine's
    opts = types.SimpleNamespace(markexpr="validation", numprocesses=8, dist="load",
                                 tx=["popen"] * 8, port=0)
    cfg = types.SimpleNamespace(option=opts, addinivalue_line=lambda *a: None,
                                getoption=lambda name, default=None: getattr(opts, name, default))
    plugin.pytest_configure(cfg)
    assert (opts.numprocesses, opts.dist, opts.tx) == (0, "no", [])
    unit = types.SimpleNamespace(markexpr="", numprocesses=8, dist="load", tx=["popen"] * 8, port=0)
    cfg.option = unit
    cfg.getoption = lambda name, default=None: getattr(unit, name, default)
    plugin.pytest_configure(cfg)
    assert (unit.numprocesses, unit.dist) == (8, "load")


# Review finding 7: one function decides which opt-in suites a ``-m`` expression
# runs; the JVM-suite test, xdist and the collection filter all use it.
MARKEXPRS = [
    # expression, the opt-in markers it runs, a JVM suite
    ("", set(), False),
    ("validation", {"validation"}, True),
    ("not (integration or validation)", set(), False),
    ("not integration", set(), False),
    ("not validation and not integration", set(), False),
    ("validation or integration", {"validation", "integration"}, True),
    ("integration or validation", {"validation", "integration"}, True),
    ("integration and not validation", {"integration"}, True),
    ("stochastic and not slow", {"stochastic"}, True),
    ("exhaustive", {"exhaustive"}, False),
    ("not exhaustive", set(), False),
    ("validation and stochastic", {"validation", "stochastic"}, True),
]


@pytest.mark.parametrize("markexpr, runs, jvm", MARKEXPRS)
def test_one_reading_of_the_marker_expression(tmp_path, monkeypatch, markexpr, runs, jvm):
    monkeypatch.setenv("MEGAMEK_WS_DIR", str(tmp_path / "ws"))   # the port lease: not the machine's
    monkeypatch.delenv("MEGAMEK_WS", raising=False)              # leasing on, also under MEGAMEK_WS=off
    assert plugin.selected_suites(markexpr) == runs
    opts = types.SimpleNamespace(markexpr=markexpr, numprocesses=6, dist="load",
                                 tx=["popen"] * 6, port=0)
    cfg = types.SimpleNamespace(option=opts, addinivalue_line=lambda *a: None,
                                getoption=lambda name, default=None: getattr(opts, name, default))
    assert plugin._is_jvm_suite(cfg) is jvm
    plugin.pytest_configure(cfg)
    assert (opts.numprocesses == 0) is jvm                       # xdist off for JVM suites only
    assert (opts.port != plugin.FALLBACK_PORT) is jvm             # a leased block for JVM suites only

    class Item:
        def __init__(self, marker):
            self.marker = marker

        def get_closest_marker(self, name):
            return name if name == self.marker else None
    items = [Item(m) for m in (None, *plugin.SUITE_MARKERS)]
    deselected = []
    cfg.hook = types.SimpleNamespace(pytest_deselected=lambda items: deselected.extend(items))
    plugin.pytest_collection_modifyitems(cfg, items)
    assert {i.marker for i in items} == {None, *runs}            # the plugin keeps exactly these


def _pool_config(trace_workers=4, workerid=None):
    cfg = types.SimpleNamespace(getoption=lambda name: trace_workers)
    if workerid is not None:
        cfg.workerinput = {"workerid": workerid}
    return cfg


def test_jvm_pool_size(monkeypatch):
    """Every JVM pool fixture sizes itself from ``--trace-workers`` (default
    ``DEFAULT_JVM_POOL`` = 4), capped at its number of tasks."""
    monkeypatch.delenv("PYTEST_XDIST_WORKER", raising=False)
    assert plugin.DEFAULT_JVM_POOL == 4
    assert plugin.jvm_pool_workers(_pool_config(4)) == 4
    assert plugin.jvm_pool_workers(_pool_config(4), 11) == 4
    assert plugin.jvm_pool_workers(_pool_config(4), 3) == 3
    assert plugin.jvm_pool_workers(_pool_config(0)) == 1         # 1 = sequential


def test_jvm_pool_refuses_an_xdist_worker(monkeypatch):
    """A JVM pool on an xdist worker fails instead of starting one pool per
    worker (8 workers x 11 JVMs = 88 JVMs, 2026-12-15): found by the worker's
    ``workerinput`` or by ``PYTEST_XDIST_WORKER``."""
    monkeypatch.delenv("PYTEST_XDIST_WORKER", raising=False)
    with pytest.raises(plugin.JvmPoolOnXdistWorker, match="do not run under xdist"):
        plugin.jvm_pool_workers(_pool_config(workerid="gw3"))
    monkeypatch.setenv("PYTEST_XDIST_WORKER", "gw1")
    with pytest.raises(plugin.JvmPoolOnXdistWorker, match="gw1"):
        plugin.jvm_pool_workers(_pool_config())


_XDIST_PROBE = '''
import os
import pytest
from megamek_gym.pytest_plugin import JvmPoolOnXdistWorker, jvm_pool_workers


@pytest.mark.validation
def test_jvm_suite(request):
    assert "PYTEST_XDIST_WORKER" not in os.environ
    assert not hasattr(request.config, "workerinput")
    assert jvm_pool_workers(request.config) == 4


def test_unit(request):
    assert os.environ.get("PYTEST_XDIST_WORKER", "").startswith("gw")
    with pytest.raises(JvmPoolOnXdistWorker):
        jvm_pool_workers(request.config)
'''


@pytest.mark.parametrize("markexpr,test", [("validation", "test_jvm_suite"),
                                           ("integration or validation", "test_jvm_suite"),
                                           ("", "test_unit")])
def test_a_real_n2_session(tmp_path, markexpr, test):
    """A real ``pytest -n 2`` session: with a JVM-suite marker the test runs in
    the controller process (no worker exists), and a pool on a worker (the
    unit run, the control) raises."""
    pytest.importorskip("xdist")
    (tmp_path / "test_probe.py").write_text(_XDIST_PROBE)
    env = dict(os.environ)
    env.pop("PYTEST_XDIST_WORKER", None)
    env.pop("PYTEST_ADDOPTS", None)
    root = str(Path(plugin.__file__).resolve().parents[1])
    env["PYTHONPATH"] = os.pathsep.join(p for p in (root, env.get("PYTHONPATH")) if p)
    env["MEGAMEK_WS_DIR"] = str(tmp_path / "ws")       # its port lease: not in the machine's registry
    env["MEGAMEK_WS_MIN_AVAIL"] = "0"                    # admission ignores the machine's free memory
    env.pop("MEGAMEK_WS", None)                          # leasing on, also under MEGAMEK_WS=off (T-293)
    # Already "inside a job", as under a job-system session: the probe session never
    # wraps itself in a systemd scope, also when this session did not (MEGAMEK_WS=off, CI).
    env.setdefault("MEGAMEK_WS_JOB", "unconfined")
    res = subprocess.run(
        [sys.executable, "-m", "pytest", "-n", "2", *(["-m", markexpr] if markexpr else []),
         "-p", "no:cacheprovider",
         "-rA", "-o", "addopts=", "test_probe.py"],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120)
    out = res.stdout + res.stderr
    assert res.returncode == 0, out
    assert f"PASSED test_probe.py::{test}" in out, out
    assert "1 passed" in out, out
    assert ("created: 2/2 workers" in out) == (test == "test_unit"), out
    leased = list((tmp_path / "ws" / "ports").glob("block-*"))
    assert len(leased) == (1 if test == "test_jvm_suite" else 0), leased


def test_selected_suites_falls_back_to_the_word_scan_on_any_error(monkeypatch):
    """Review 2, finding 6: ``_pytest.mark.expression`` is private API, so an
    error while evaluating the expression (not only compiling it) falls back
    to reading the words."""
    from _pytest.mark import expression

    def boom(self, matcher):
        raise TypeError("changed API")
    monkeypatch.setattr(expression.Expression, "evaluate", boom)
    assert plugin.selected_suites("integration or validation") == {"integration", "validation"}
    assert plugin.selected_suites("not integration") == set()


def test_the_suites_conftest_releases_test_module_caches(monkeypatch):
    """T-592: a worker leaving a test module clears the ``lru_cache`` functions
    of the test modules (stored decision sets) and keeps the next module's;
    caches defined elsewhere (the package's, a tool's) are not touched."""
    import functools
    from tests import conftest

    def module(name, path):
        mod = types.ModuleType(name)
        mod.__file__ = str(path)

        @functools.lru_cache(maxsize=None)
        def load(x):
            return [x] * 1000
        load.__module__ = name
        mod.load = load
        load(1)
        monkeypatch.setitem(sys.modules, name, mod)
        return mod

    tests_dir = Path(conftest.__file__).resolve().parent
    gone = module("test_fake_gone", tests_dir / "test_fake_gone.py")
    kept = module("test_fake_next", tests_dir / "test_fake_next.py")
    other = module("fake_tool", tests_dir.parent / "tools" / "fake_tool.py")
    assert conftest._release_test_caches(keep=kept) >= 1
    assert gone.load.cache_info().currsize == 0
    assert kept.load.cache_info().currsize == 1 and other.load.cache_info().currsize == 1


def test_runs_is_never_collected():
    """Whatever the rootdir (``--megamek-dir ../megamek`` moves it above the
    checkout, so ``norecursedirs`` is not read): nothing under this checkout's
    ``runs/`` (pinned code copies with their own tests), everything else as
    pytest decides."""
    root = Path(plugin.__file__).resolve().parents[1]
    ignore = plugin.pytest_ignore_collect
    assert ignore(root / "runs") is True
    assert ignore(root / "runs" / "x" / "code-1" / "tests" / "test_ammo.py") is True
    for p in (root, root / "tests", root / "tests" / "test_ammo.py", root.parent / "runs"):
        assert ignore(p) is None
