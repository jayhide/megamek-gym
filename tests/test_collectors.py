"""Java trace collectors fail loudly (no JVM needed).

A lost JVM (crash, kill, port taken by another session) used to end a trace
early without an error, so a validation test failed later on a count — or
passed on a short trace. The collectors now raise ``JavaCollectionError``
naming the port and the JVM log; the trace fixtures' ports stay inside one
session's ``PORT_SPAN``.
"""
from __future__ import annotations

import functools
import inspect
import re
import socket

import pytest

from tests import conftest
from tests.sim_validation import collector as col
from tests.sim_validation import dual_collector as dual


def _fixture_ports(base: int) -> dict[str, int]:
    tasks = conftest._build_trace_tasks("../megamek", base, 10, False, -1)
    out = {}
    for name, task in tasks.items():
        task = getattr(task, "collect_seeded", task)    # a coverage-floored fixture's game
        if isinstance(task, functools.partial):
            port = task.keywords.get("port")
            if port is None:
                port = next(a for a in task.args if isinstance(a, int) and a >= base)
        else:
            src = inspect.getsource(task)
            m = re.search(r"base_port(?:\s*\+\s*(\d+))?", src)
            assert m, name
            port = base + int(m.group(1) or 0)
        out[name] = port
    return out


def test_trace_ports_unique_and_within_span():
    base = 40000
    ports = _fixture_ports(base)
    assert len(ports) > 80
    dup = {p for p in ports.values() if list(ports.values()).count(p) > 1}
    assert not dup, sorted((n, p) for n, p in ports.items() if p in dup)
    assert all(base <= p < base + conftest.PORT_SPAN for p in ports.values()), max(ports.values())


def test_collection_error_names_port_and_log(tmp_path):
    (tmp_path / "rl_java_34567.log").write_text("line 1\nException in thread main\n")
    err = col.collection_error(tmp_path, 34567, "socket closed", 3)
    msg = str(err)
    assert isinstance(err, col.JavaCollectionError)
    assert "port 34567" in msg and "after 3 recorded steps" in msg
    assert str(tmp_path / "rl_java_34567.log") in msg and "Exception in thread main" in msg
    assert "(log not found)" in str(col.collection_error(tmp_path, 34568, "x"))


def test_dual_collector_refuses_a_taken_port(tmp_path):
    with socket.socket() as s:
        s.bind(("localhost", 0))
        s.listen()
        port = s.getsockname()[1]
        with pytest.raises(col.JavaCollectionError, match=f"port {port}.*already in use"):
            dual.collect_dual_game_trace(megamek_dir=str(tmp_path), port=port)


class _CrashingEnv:
    """MegaMekEnv stand-in: two observations, then the JVM is lost
    (``_handle_crash``: terminal step, empty observation, ``java_crash``)."""

    def __init__(self):
        self.unwrapped = self
        self._rl_owner_id = 0
        self._last_raw_obs = {"legal_moves": [{}], "units": [{"owner": 0, "id": 0}]}
        self.n = 0
        self.closed = False

    def reset(self):
        return None, {}

    def step(self, action):
        self.n += 1
        if self.n == 1:
            return None, 0.0, False, False, {"java_crash": 0}
        self._last_raw_obs = {"phase": "CRASH", "units": [], "legal_moves": [],
                              "terminated": True}
        return None, 0.0, True, False, {"java_crash": 1}

    def close(self):
        self.closed = True


def test_single_bot_collector_raises_on_java_crash(monkeypatch, tmp_path):
    env = _CrashingEnv()
    monkeypatch.setattr(col.gymnasium, "make", lambda *a, **k: env)
    with pytest.raises(col.JavaCollectionError, match=r"port 34999.*java_crash.*after 2 recorded"):
        col.collect_game_trace(megamek_dir=str(tmp_path), port=34999)
    assert env.closed


def test_single_bot_collector_reset_failure_is_a_collection_error(monkeypatch, tmp_path):
    env = _CrashingEnv()

    def boom():
        raise RuntimeError("Port 34998 is already in use")
    env.reset = boom
    monkeypatch.setattr(col.gymnasium, "make", lambda *a, **k: env)
    with pytest.raises(col.JavaCollectionError, match="port 34998: reset failed"):
        col.collect_game_trace(megamek_dir=str(tmp_path), port=34998)


def test_single_bot_collector_refuses_a_taken_port(tmp_path):
    with socket.socket() as s:
        s.bind(("localhost", 0))
        s.listen()
        port = s.getsockname()[1]
        with pytest.raises(col.JavaCollectionError, match=f"port {port}.*already in use"):
            col.collect_game_trace(megamek_dir=str(tmp_path), port=port)


def test_single_bot_collector_partial_json_is_a_collection_error(monkeypatch, tmp_path):
    """A JVM killed mid-write leaves a partial JSON line: a collection error."""
    import json
    env = _CrashingEnv()

    def partial(action):
        raise json.JSONDecodeError("Unterminated string", '{"type": "observ', 16)
    env.step = partial
    monkeypatch.setattr(col.gymnasium, "make", lambda *a, **k: env)
    with pytest.raises(col.JavaCollectionError, match=r"port 34997: step failed.*after 1 recorded"):
        col.collect_game_trace(megamek_dir=str(tmp_path), port=34997)
    assert env.closed
