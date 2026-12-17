"""Validator audit plugin (T-933, docs/experiments/2026-12-17-validator-audit.md): per-test line hit counts of the test code,
and a persistent cache of the conftest's collected Java traces.

    PYTHONPATH=tools/validation/validator_audit pytest -p count_plugin ...

VAUDIT_OUT=<dir>         write <dir>/counts-<worker>.json at session end
VAUDIT_TRACE_CACHE=<dir> conftest _build_trace_tasks callables load <dir>/<name>.pkl
                         when present, else run and store it there
VAUDIT_TRACE_FILES=re    regex of absolute file paths to count (default: the
                         worktree's tests/ directory)
"""
from __future__ import annotations

import json
import os
import pickle
import re
import sys
import threading
from collections import Counter, defaultdict

_OUT = os.environ.get("VAUDIT_OUT")
_CACHE = os.environ.get("VAUDIT_TRACE_CACHE")
_current = ["<session>"]
_counts: dict = defaultdict(Counter)
_code_ok: dict = {}
_pat = None


def _local(frame, event, arg):
    if event == "line":
        _counts[_current[0]][(frame.f_code.co_filename, frame.f_lineno)] += 1
    return _local


def _global(frame, event, arg):
    code = frame.f_code
    ok = _code_ok.get(code)
    if ok is None:
        ok = _code_ok[code] = bool(_pat.search(code.co_filename))
    if ok:
        _counts[_current[0]][(code.co_filename, frame.f_lineno)] += 1
        return _local
    return None


def pytest_configure(config):
    global _pat
    if _OUT:
        root = str(config.rootpath)
        default = re.escape(os.path.join(root, "tests")) + r"/(?!conftest\.py)"
        _pat = re.compile(os.environ.get("VAUDIT_TRACE_FILES", default))
        sys.settrace(_global)
        threading.settrace(_global)


def _wrap_tasks(mod):
    orig = mod._build_trace_tasks

    def wrapped(*a, **kw):
        tasks = orig(*a, **kw)
        out = {}
        for name, fn in tasks.items():
            def run(name=name, fn=fn):
                path = os.path.join(_CACHE, f"{name}.pkl")
                if os.path.exists(path):
                    with open(path, "rb") as f:
                        return pickle.load(f)
                val = fn()
                try:
                    tmp = path + f".tmp{os.getpid()}"
                    with open(tmp, "wb") as f:
                        pickle.dump(val, f, protocol=pickle.HIGHEST_PROTOCOL)
                    os.replace(tmp, path)
                except Exception as e:  # noqa: BLE001
                    print(f"vaudit: {name} not cached: {e}", file=sys.stderr)
                return val
            out[name] = run
        return out

    mod._build_trace_tasks = wrapped


def pytest_sessionstart(session):
    if _CACHE:
        os.makedirs(_CACHE, exist_ok=True)
        for m in list(sys.modules.values()):
            if getattr(m, "__file__", "") and m.__file__.endswith("tests/conftest.py") \
                    and hasattr(m, "_build_trace_tasks"):
                _wrap_tasks(m)


def pytest_runtest_protocol(item, nextitem):
    _current[0] = item.nodeid


def pytest_runtest_logreport(report):
    if _OUT and report.when == "call":
        _counts["__outcome__"][(report.nodeid, report.outcome)] += 1


def pytest_sessionfinish(session, exitstatus):
    if not _OUT:
        return
    sys.settrace(None)
    threading.settrace(None)
    os.makedirs(_OUT, exist_ok=True)
    worker = os.environ.get("PYTEST_XDIST_WORKER", "main")
    data = {t: [[f, ln, n] for (f, ln), n in c.items()] for t, c in _counts.items()}
    with open(os.path.join(_OUT, f"counts-{worker}-{os.getpid()}.json"), "w") as f:
        json.dump(data, f)
