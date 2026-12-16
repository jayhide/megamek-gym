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


def _fake_env(monkeypatch, env):
    """The collector plays *env* instead of a JVM. Its port check is skipped:
    no JVM binds the test's port, and the fixed ports these tests name lie in
    the ephemeral range, where a socket of another process on the machine
    could hold one and fail the test (once in a full suite under load,
    2026-12-16); `test_single_bot_collector_refuses_a_taken_port` covers it."""
    monkeypatch.setattr(col.gymnasium, "make", lambda *a, **k: env)
    monkeypatch.setattr(col, "check_port_free", lambda *a, **k: None)


def test_single_bot_collector_raises_on_java_crash(monkeypatch, tmp_path):
    env = _CrashingEnv()
    _fake_env(monkeypatch, env)
    with pytest.raises(col.JavaCollectionError, match=r"port 34999.*java_crash.*after 2 recorded"):
        col.collect_game_trace(megamek_dir=str(tmp_path), port=34999)
    assert env.closed


def test_single_bot_collector_reset_failure_is_a_collection_error(monkeypatch, tmp_path):
    env = _CrashingEnv()

    def boom():
        raise RuntimeError("Port 34998 is already in use")
    env.reset = boom
    _fake_env(monkeypatch, env)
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
    _fake_env(monkeypatch, env)
    with pytest.raises(col.JavaCollectionError, match=r"port 34997: step failed.*after 1 recorded"):
        col.collect_game_trace(megamek_dir=str(tmp_path), port=34997)
    assert env.closed


_CRASH = {"type": "observation", "phase": "CRASH", "round": 0, "active_entity_id": -1,
          "board": {}, "units": [], "legal_moves": [], "reward": 0.0,
          "terminated": True, "truncated": False, "game_outcome": "DRAW"}


def test_crash_observation_check():
    col.raise_if_crash({"phase": "MOVEMENT"})
    with pytest.raises(col.CrashObservation, match="CRASH observation"):
        col.raise_if_crash(dict(_CRASH))
    assert issubclass(col.CrashObservation, ConnectionError)


def test_single_bot_collector_raises_on_the_bridges_crash_observation(monkeypatch, tmp_path):
    """RLGameRunner's CRASH observation (a game that failed on the Java side, e.g.
    its server could not bind a port) is terminal, not a java_crash of the env:
    the collector used to return it as a one-step trace."""
    env = _CrashingEnv()

    def step(action):
        env._last_raw_obs = dict(_CRASH)
        return None, 0.0, True, False, {"java_crash": 0}
    env.step = step
    _fake_env(monkeypatch, env)
    (tmp_path / "rl_java_34996.log").write_text("java.net.BindException: Address already in use\n")
    with pytest.raises(col.JavaCollectionError,
                       match=r"(?s)port 34996: the bridge sent a CRASH.*after 1 recorded.*BindException"):
        col.collect_game_trace(megamek_dir=str(tmp_path), port=34996)
    assert env.closed


def test_single_bot_collector_raises_on_a_crash_observation_at_reset(monkeypatch, tmp_path):
    env = _CrashingEnv()
    env._last_raw_obs = dict(_CRASH)
    _fake_env(monkeypatch, env)
    with pytest.raises(col.JavaCollectionError, match="port 34995: the bridge sent a CRASH"):
        col.collect_game_trace(megamek_dir=str(tmp_path), port=34995)


class _FakeBridgeJava:
    """JavaProcess stand-in: start() serves *lines* on the bridge port."""

    def __init__(self, lines, **kwargs):
        self.port = kwargs["port"]
        self.lines = lines

    def start(self):
        import json
        import threading
        srv = socket.socket()
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("localhost", self.port))
        srv.listen()

        def serve():
            conn, _ = srv.accept()
            with conn:
                for line in self.lines:
                    conn.sendall((json.dumps(line) + "\n").encode())
                try:
                    conn.recv(1 << 16)
                except OSError:
                    pass
            srv.close()
        threading.Thread(target=serve, daemon=True).start()

    def __getattr__(self, name):
        return lambda *a, **k: None


def _free_port():
    with socket.socket() as s:
        s.bind(("localhost", 0))
        return s.getsockname()[1]


@pytest.mark.parametrize("collect", ["dual", "probes"])
def test_socket_collectors_raise_on_the_bridges_crash_observation(monkeypatch, tmp_path, collect):
    port = _free_port()
    monkeypatch.setattr(dual, "JavaProcess",
                        lambda **kw: _FakeBridgeJava([dict(_CRASH)], **kw))
    with pytest.raises(col.JavaCollectionError, match=f"port {port}.*the bridge sent a CRASH"):
        if collect == "dual":
            dual.collect_dual_game_trace(megamek_dir=str(tmp_path), port=port)
        else:
            dual.collect_position_probes(megamek_dir=str(tmp_path), port=port,
                                         positions=[{"x": 3, "y": 3, "facing": 0}])


def test_coverage_loop_does_not_take_a_crash_for_a_shortfall():
    from types import SimpleNamespace
    from tests.sim_validation import coverage
    calls = []

    def collect_seeded(seed):
        calls.append(seed)
        return SimpleNamespace(steps=[SimpleNamespace(raw_obs=dict(_CRASH))])
    with pytest.raises(col.JavaCollectionError, match="seed 3: the trace holds the bridge's CRASH"):
        coverage.collect_until_covered("x", collect_seeded, range(3, 9), requirement=lambda t: ["more"])
    assert calls == [3]


def test_collected_traces_are_spilled_to_disk(tmp_path):
    """T-129: a collected trace is pickled to the session's spill directory and
    loaded by ``_get_trace`` on each use (the per-trace fixtures are
    module-scoped, so a trace is in memory only while a module uses it); a value
    that does not pickle stays in memory, an exception is re-raised."""
    trace = col.GameTrace(steps=[col.StepTrace(0, {"moves": [{"x": 1}]}, 3)], rl_owner_id=2)
    spilled = conftest._spill(tmp_path, "t", trace)
    assert isinstance(spilled, conftest._SpilledTrace) and spilled.path.is_file()
    store = {"t": spilled, "lam": conftest._spill(tmp_path, "lam", lambda: 1),
             "err": RuntimeError("no JVM")}
    a, b = conftest._get_trace(store, "t"), conftest._get_trace(store, "t")
    assert a == trace and a is not b
    assert callable(conftest._get_trace(store, "lam"))
    assert not (tmp_path / "lam.pkl").exists()
    with pytest.raises(RuntimeError, match="no JVM"):
        conftest._get_trace(store, "err")


def test_trace_fixtures_are_module_scoped():
    """Every per-trace fixture (one that reads ``_all_traces``) is module-scoped,
    so the loaded trace is freed after its module (T-129)."""
    src = inspect.getsource(conftest)
    readers = re.findall(r'@pytest\.fixture\(scope="(\w+)"\)\ndef (\w+)\(_all_traces\)', src)
    assert len(readers) > 50
    assert {scope for scope, _ in readers} == {"module"}, readers
