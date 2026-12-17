"""Workstation job coordination (``megamek_gym/workstation.py``, ``ws.py``,
``tools/hooks/deny_unscoped_kill.py``): JVM slots, port blocks, admission,
job scopes, the entry points' self-wrapping and the kill-deny hook.

No JVM. Every test works on a private registry directory
(``MEGAMEK_WS_DIR``) and, where it starts real systemd scopes, a private slice
(``MEGAMEK_WS_SLICE``): the machine's own jobs are never touched. The scope
tests skip where ``systemd-run --user --scope`` is unavailable (CI, containers).
"""
from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from megamek_gym import workstation as ws

ROOT = Path(__file__).resolve().parents[1]
GB = ws.GB


REAL_LISTENING_PORTS = ws.listening_ports


@pytest.fixture
def reg(tmp_path, monkeypatch):
    """A private registry; the process is 'outside any job'."""
    monkeypatch.setattr(ws, "listening_ports", set)  # a private registry: the machine's real sessions do not count
    d = tmp_path / "ws"
    # Every knob of the session's environment is cleared, not a list of them:
    # a suite started with e.g. MEGAMEK_WS_ADMIT_WAIT=1800 (a long admission
    # wait on a loaded machine) changed the lanes' --wait the tests assert.
    for k in [k for k in os.environ if k.startswith(ws.OFF_ENV)]:
        monkeypatch.delenv(k)
    monkeypatch.setenv(ws.DIR_ENV, str(d))
    monkeypatch.setenv(ws.SLICE_ENV, f"megamekwstest{os.getpid()}.slice")
    # Admission never waits on the machine's own free memory in a test (other
    # agents' suites may hold it): only the tests of that rule set a floor.
    monkeypatch.setenv("MEGAMEK_WS_MIN_AVAIL", "0")
    yield d
    if (d / "jobs").exists() and ws.scope_available():     # the test's own, empty slice
        subprocess.run(["systemctl", "--user", "stop", os.environ[ws.SLICE_ENV]],
                       capture_output=True, timeout=30, check=False)


def _sleeper(seconds=60, pass_fds=()):
    return subprocess.Popen([sys.executable, "-c", f"import time; time.sleep({seconds})"],
                            pass_fds=pass_fds)


def _reap(*procs):
    for p in procs:
        if p.poll() is None:
            p.kill()
        p.wait()


def _wait_for(cond, timeout=10.0):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if cond():
            return True
        time.sleep(0.05)
    return False


# --------------------------------------------------------------------------- basics

def test_parse_and_format_size():
    assert ws.parse_size("8G") == 8 * GB
    assert ws.parse_size("512M") == 512 * 1024 ** 2
    assert ws.parse_size("1.5g") == int(1.5 * GB)
    assert ws.parse_size(str(3 * GB)) == 3 * GB
    assert ws.parse_size("2GiB") == 2 * GB
    with pytest.raises(ValueError):
        ws.parse_size("lots")
    assert ws.fmt_size(9 * GB) == "9.0G"


def test_enabled_off_in_ci_and_by_switch():
    assert ws.enabled({}) == (not os.path.exists("/.dockerenv"))
    assert not ws.enabled({"MEGAMEK_WS": "off"})
    assert not ws.enabled({"MEGAMEK_WS": "0"})
    assert not ws.enabled({"CI": "true"})
    assert not ws.enabled({"GITHUB_ACTIONS": "true"})
    assert ws.enabled({"CI": "true", ws.DIR_ENV: "/x"})          # a test's private registry
    assert not ws.enabled({"MEGAMEK_WS": "off", ws.DIR_ENV: "/x"})


def test_budget_is_ram_minus_reserve_unless_given(monkeypatch):
    monkeypatch.setattr(ws, "meminfo", lambda: {"MemTotal": 28 * GB})
    assert ws.budget_bytes({}) == 22 * GB
    assert ws.budget_bytes({ws.BUDGET_ENV: "10"}) == 10 * GB
    assert ws.budget_bytes({ws.BUDGET_ENV: "many"}) == 22 * GB
    monkeypatch.setattr(ws, "meminfo", lambda: {"MemTotal": 4 * GB})
    assert ws.budget_bytes({}) == 2 * GB


def test_kind_caps_and_worker_sniffing():
    assert ws.kind_cap("unit-suite", 6) == int(0.6 * GB) + 6 * int(1.4 * GB)     # the default -n 6: 9 GB
    assert 8.9 * GB < ws.kind_cap("unit-suite", 6) < 9.1 * GB
    assert ws.kind_cap("unit-suite", 1) == 2 * GB
    assert ws.kind_cap("jvm-suite") == 8 * GB
    assert ws.kind_cap("eval") == 2 * GB
    assert ws.kind_cap("train", 2) == 16 * GB
    assert ws.kind_cap("tool", 4) == 1 * GB + 4 * int(0.7 * GB)
    assert ws.kind_cap("tool", 4, base_gb=2, per_worker_gb=0.5) == 4 * GB
    assert ws.kind_cap("unknown") == 4 * GB
    assert ws.workers_from_argv(["x.py", "--workers", "6"]) == 6
    assert ws.workers_from_argv(["x.py", "--lanes=3", "--sim-workers", "14"]) == 14
    assert ws.workers_from_argv(["x.py", "--workers", "auto"], default=2) == 2
    assert ws.workers_from_argv(["x.py"], default=4) == 4


def test_scope_argv_caps_memory_swap_and_slice(reg):
    argv = ws.scope_argv("megamek-a-job-1.scope", 3 * GB, ["echo", "hi"])
    assert argv[:4] == ["systemd-run", "--user", "--scope", "--quiet"]
    assert f"MemoryMax={3 * GB}" in argv and "MemorySwapMax=0" in argv
    assert argv[argv.index("--slice") + 1] == os.environ[ws.SLICE_ENV]
    assert argv[argv.index("--unit") + 1] == "megamek-a-job-1.scope"
    assert argv[-2:] == ["echo", "hi"] and "memory.oom.group" in argv[argv.index("-c") + 1]


# --------------------------------------------------------------------------- JVM slots

def test_jvm_slots_are_counted_and_time_out(reg, monkeypatch):
    monkeypatch.setenv(ws.SLOTS_ENV, "2")
    said = []
    a = ws.acquire_jvm_slot(port=1, log=said.append)
    b = ws.acquire_jvm_slot(port=2, log=said.append)
    assert a is not None and b is not None and not said
    assert len(ws.jvm_slot_holders()) == 2
    assert {h["port"] for _, h in ws.jvm_slot_holders()} == {1, 2}
    t0 = time.monotonic()
    assert ws.acquire_jvm_slot(port=3, timeout=0.4, poll=0.05, log=said.append) is None
    assert time.monotonic() - t0 >= 0.4
    assert any("all 2 JVM slots are taken" in s for s in said)
    assert any("WITHOUT a slot" in s for s in said)
    os.close(a)
    c = ws.acquire_jvm_slot(port=3, timeout=0.4, poll=0.05, log=said.append)
    assert c is not None
    os.close(b)
    os.close(c)
    assert ws.jvm_slot_holders() == []


def test_jvm_slot_lives_and_dies_with_the_process_that_inherited_it(reg, monkeypatch):
    """The launcher passes the slot to the JVM and closes its copy: the slot
    stays taken while that process lives and is free the moment it is killed
    (no stale lease after SIGKILL)."""
    monkeypatch.setenv(ws.SLOTS_ENV, "1")
    fd = ws.acquire_jvm_slot(port=7)
    child = _sleeper(pass_fds=(fd,))
    os.close(fd)
    try:
        assert ws.acquire_jvm_slot(port=8, timeout=0.3, poll=0.05, log=lambda s: None) is None
        child.send_signal(signal.SIGKILL)
        child.wait()
        again = ws.acquire_jvm_slot(port=8, timeout=5, poll=0.05, log=lambda s: None)
        assert again is not None
        os.close(again)
    finally:
        _reap(child)


def test_a_waiting_jvm_gets_the_slot_when_it_frees(reg, monkeypatch):
    monkeypatch.setenv(ws.SLOTS_ENV, "1")
    fd = ws.acquire_jvm_slot(port=7)
    holder = _sleeper(1.0, pass_fds=(fd,))
    os.close(fd)
    said = []
    try:
        t0 = time.monotonic()
        got = ws.acquire_jvm_slot(port=8, timeout=20, poll=0.05, log=said.append)
        assert got is not None and 0.5 < time.monotonic() - t0 < 10
        assert any("waits" in s for s in said) and any("JVM slot free after" in s for s in said)
        os.close(got)
    finally:
        _reap(holder)


def test_slots_and_ports_are_noops_when_off(reg, monkeypatch):
    monkeypatch.setenv(ws.OFF_ENV, "off")
    assert ws.acquire_jvm_slot(port=1) is None
    assert ws.lock_port(1) is None
    assert ws.lease_port_blocks(1) is None
    assert not (reg / "jvm").exists() or not list((reg / "jvm").iterdir())


# --------------------------------------------------------------------------- ports

def test_port_blocks_do_not_overlap(reg):
    a = ws.lease_port_blocks(1)
    b = ws.lease_port_blocks(2)
    c = ws.lease_port_blocks(1)
    assert None not in (a, b, c)
    spans = [(a, 1), (b, 2), (c, 1)]
    taken = [p for base, n in spans for p in range(base, base + n * ws.PORT_BLOCK)]
    assert len(taken) == len(set(taken))
    for base, _ in spans:
        assert ws.PORT_LO <= base < ws.PORT_HI and (base - ws.PORT_LO) % ws.PORT_BLOCK == 0
    blocks, _ = ws.port_leases()
    assert sorted(b for b, _ in blocks) == sorted(
        base + i * ws.PORT_BLOCK for base, n in spans for i in range(n))


def test_port_blocks_run_out_gracefully(reg):
    lo = ws.PORT_LO
    assert ws.lease_port_blocks(1, lo=lo, hi=lo + 200) == lo
    assert ws.lease_port_blocks(1, lo=lo, hi=lo + 200) is None


def test_a_block_another_program_listens_in_is_passed_over(reg, monkeypatch):
    """2026-12-17: a service of the workstation listens on 127.0.0.1:20241; it
    holds none of our locks, so the block 20200 was leased and the validation
    suite's JVM at +41 could not bind."""
    import socket
    monkeypatch.setattr(ws, "listening_ports", REAL_LISTENING_PORTS)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        lo = port // ws.PORT_BLOCK * ws.PORT_BLOCK
        assert port not in ws.listening_ports()       # bound, not listening
        s.listen()
        assert port in ws.listening_ports()
        assert ws.lease_port_blocks(1, lo=lo, hi=lo + ws.PORT_BLOCK) is None
        monkeypatch.setattr(ws, "listening_ports", lambda: {port})   # this one listener only
        assert ws.lease_port_blocks(1, lo=lo, hi=lo + 2 * ws.PORT_BLOCK) == lo + ws.PORT_BLOCK
        assert ws.lease_port_blocks(2, lo=lo, hi=lo + 2 * ws.PORT_BLOCK) is None


def test_a_block_with_a_leftover_jvm_is_not_handed_out_again(reg):
    """Incident 4: a run is killed, one of its JVMs survives and still listens.
    The session's own lock is gone, but the port lock the JVM inherited keeps
    the block busy; the rerun gets another block. Once the leftover dies the
    block is free again."""
    lo = ws.PORT_LO
    session = subprocess.Popen(
        [sys.executable, "-c", (
            "import os, sys, subprocess, time\n"
            f"sys.path.insert(0, {str(ROOT)!r})\n"
            "from megamek_gym import workstation as ws\n"
            f"base = ws.lease_port_blocks(1, lo={lo}, hi={lo + 200})\n"
            "fd = ws.lock_port(base + 3)\n"
            "jvm = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'], pass_fds=(fd,))\n"
            "os.close(fd)\n"
            "print(base, jvm.pid, flush=True)\n"
            "time.sleep(60)\n")],
        stdout=subprocess.PIPE, text=True)
    leftover = None
    try:
        base, leftover = (int(x) for x in session.stdout.readline().split())
        assert base == lo
        assert ws.lease_port_blocks(1, lo=lo, hi=lo + 200) is None        # the session holds it
        session.kill()
        session.wait()
        assert os.path.exists(f"/proc/{leftover}")                         # the "JVM" outlived its run
        assert ws.lease_port_blocks(1, lo=lo, hi=lo + 200) is None        # still busy: the port is held
        assert ws.lease_port_blocks(1, lo=lo, hi=lo + 400) == lo + 200    # the rerun gets the next block
        _, ports = ws.port_leases()
        assert [p for p, _ in ports] == [lo + 3]
        os.kill(leftover, signal.SIGKILL)
        assert _wait_for(lambda: not os.path.exists(f"/proc/{leftover}")
                         or open(f"/proc/{leftover}/stat").read().split(")")[1].split()[0] == "Z")
        leftover = None
        assert _wait_for(lambda: ws.lease_port_blocks(1, lo=lo, hi=lo + 200) == lo)
    finally:
        _reap(session)
        if leftover:
            try:
                os.kill(leftover, signal.SIGKILL)
            except OSError:
                pass


def test_lock_port_warns_and_yields_when_held(reg, capsys):
    a = ws.lock_port(31999)
    assert a is not None
    assert ws.lock_port(31999, wait=0.2) is None
    assert "port 31999 is still locked" in capsys.readouterr().err
    os.close(a)
    b = ws.lock_port(31999, wait=0.2)
    assert b is not None
    os.close(b)


# --------------------------------------------------------------------------- admission

def _register(reg, unit, cap, pid):
    job = {"unit": unit, "cap": cap, "pid": pid, "start": ws._proc_start(pid),
           "label": "other", "kind": "job", "t": time.time()}
    (reg / "jobs").mkdir(parents=True, exist_ok=True)
    (reg / "jobs" / f"{unit}.json").write_text(json.dumps(job))


def test_admit_at_once_when_it_fits(reg, monkeypatch):
    monkeypatch.setenv(ws.BUDGET_ENV, "10")
    said = []
    unit, cap = ws.admit(4 * GB, label="t-1", kind="eval", cmd=["x"], log=said.append)
    assert cap == 4 * GB and unit.startswith("megamek-t1-eval-") and unit.endswith(".scope")
    assert not said
    jobs = ws.live_jobs()
    assert [j["unit"] for j in jobs] == [unit] and jobs[0]["cap"] == 4 * GB
    assert not list((reg / "queue").iterdir())


def test_admit_waits_for_the_budget_and_goes_when_a_job_ends(reg, monkeypatch):
    """Two jobs whose caps exceed the budget: the second queues, says why, and
    starts when the first is gone, however it ended (here: SIGKILL)."""
    monkeypatch.setenv(ws.BUDGET_ENV, "10")
    ws.state_dir()
    first = _sleeper()
    said = []
    try:
        _register(reg, "megamek-other-job-1.scope", 7 * GB, first.pid)
        monkeypatch.setattr(ws, "REPORT_EVERY", 0.2)
        import threading
        threading.Timer(1.0, first.kill).start()
        t0 = time.monotonic()
        unit, cap = ws.admit(6 * GB, label="mine", cmd=["x"], poll=0.05, log=said.append)
        waited = time.monotonic() - t0
        first.wait()
        assert 0.9 < waited < 10
        assert any("waiting to start a 6.0G" in s and "in use 7.0G" in s and "other/job 7.0G" in s
                   for s in said)
        assert any("admitted after" in s for s in said)
        assert [j["unit"] for j in ws.live_jobs()] == [unit]      # the dead job's entry was removed
    finally:
        _reap(first)


def _ticket(reg, proc, cap, label, age=0.0, wait=None):
    """A waiting request of *proc* (another process), *age* seconds old, with
    its own admission bound *wait* (None: a ticket that does not record one)."""
    t = {"pid": proc.pid, "start": ws._proc_start(proc.pid), "cap": cap,
         "label": label, "kind": "job", "t": time.time() - age}
    if wait is not None:
        t["wait"] = wait
    (reg / "queue" / f"{time.time_ns() - int(age * 1e9):020d}-{proc.pid}").write_text(json.dumps(t))


def test_a_small_request_is_not_starved_behind_a_head_that_does_not_fit(reg, monkeypatch):
    """Review finding 1(e): an older request that cannot start now (9 GB with
    8 of 10 in use) does not hold up a younger one that fits (1 GB)."""
    monkeypatch.setenv(ws.BUDGET_ENV, "10")
    ws.state_dir()
    running, older = _sleeper(), _sleeper()
    try:
        _register(reg, "megamek-other-job-1.scope", 8 * GB, running.pid)
        _ticket(reg, older, 9 * GB, "big")
        import threading
        done = []
        th = threading.Thread(target=lambda: done.append(
            ws.admit(1 * GB, label="small", cmd=["x"], poll=0.05, log=lambda s: None)), daemon=True)
        th.start()
        th.join(5)
        assert done and done[0][1] == 1 * GB
    finally:
        _reap(running, older)


def test_a_head_that_has_waited_long_reserves_the_room(reg, monkeypatch):
    """Review finding 1(e), the other side: once the older request has waited
    `RESERVE_AFTER`, nothing younger starts before it (jobs that end free room
    for it instead of being refilled), until it starts or gives up."""
    monkeypatch.setenv(ws.BUDGET_ENV, "10")
    ws.state_dir()
    running, older = _sleeper(), _sleeper()
    said = []
    try:
        _register(reg, "megamek-other-job-1.scope", 8 * GB, running.pid)
        _ticket(reg, older, 9 * GB, "big", age=ws.RESERVE_AFTER + 1)
        import threading
        done = []
        th = threading.Thread(target=lambda: done.append(
            ws.admit(1 * GB, label="small", cmd=["x"], poll=0.05, log=said.append)), daemon=True)
        th.start()
        time.sleep(0.6)
        assert not done
        assert any("reserved for big" in s for s in said), said
        older.kill()
        older.wait()                          # the waiting process is gone: its ticket is void
        th.join(timeout=10)
        assert done and done[0][1] == 1 * GB
    finally:
        _reap(running, older)


def test_a_waiting_lane_never_reserves_the_room(reg, monkeypatch):
    """Review 2, finding 1: a waiter with the lanes' long bound
    (`LANE_ADMIT_WAIT`) never reserves: a younger job that fits starts at
    once, however long the lane has waited (it used to hold the room for up to
    4 h, so every pytest session behind a third training lane gave up)."""
    monkeypatch.setenv(ws.BUDGET_ENV, "10")
    ws.state_dir()
    running, lane = _sleeper(), _sleeper()
    try:
        _register(reg, "megamek-other-train-1.scope", 8 * GB, running.pid)
        _ticket(reg, lane, 8 * GB, "lane", age=ws.RESERVE_AFTER + 20, wait=ws.LANE_ADMIT_WAIT)
        t0 = time.monotonic()
        unit, cap = ws.admit(1 * GB, label="unit-suite", kind="unit-suite", cmd=["x"], poll=0.05,
                             log=lambda s: None, wait=3)
        assert cap == 1 * GB and time.monotonic() - t0 < 2
    finally:
        _reap(running, lane)


def test_only_a_short_waiter_reserves_and_not_beyond_its_bound(reg, monkeypatch):
    """Review 2, finding 1, the other side: a waiter with the interactive bound
    (`ADMIT_WAIT`) still reserves the room against younger requests once it
    has waited `RESERVE_AFTER`; a reservation lapses when its holder has
    waited longer than the interactive bound, so none outlives it."""
    monkeypatch.setenv(ws.BUDGET_ENV, "10")
    ws.state_dir()
    running, short = _sleeper(), _sleeper()
    said = []
    try:
        _register(reg, "megamek-other-job-1.scope", 8 * GB, running.pid)
        _ticket(reg, short, 9 * GB, "short", age=ws.RESERVE_AFTER + 1, wait=ws.ADMIT_WAIT)
        with pytest.raises(ws.AdmissionTimeout):
            ws.admit(1 * GB, label="young", cmd=["x"], poll=0.05, log=said.append, wait=0.5)
        assert any("reserved for short" in s for s in said), said
        for f in (reg / "queue").iterdir():
            f.unlink()
        _ticket(reg, short, 9 * GB, "stale", age=ws.ADMIT_WAIT + 1, wait=ws.ADMIT_WAIT)
        unit, cap = ws.admit(1 * GB, label="young", cmd=["x"], poll=0.05, log=lambda s: None, wait=3)
        assert cap == 1 * GB
    finally:
        _reap(running, short)


def test_an_older_request_that_fits_goes_first(reg, monkeypatch):
    monkeypatch.setenv(ws.BUDGET_ENV, "10")
    ws.state_dir()
    older = _sleeper()
    said = []
    try:
        _ticket(reg, older, 9 * GB, "first")
        import threading
        done = []
        th = threading.Thread(target=lambda: done.append(
            ws.admit(2 * GB, label="second", cmd=["x"], poll=0.05, log=said.append)), daemon=True)
        th.start()
        time.sleep(0.5)
        assert not done and any("first goes first" in s for s in said), said
        older.kill()
        older.wait()
        th.join(timeout=10)
        assert done
    finally:
        _reap(older)


def test_admission_gives_up_after_its_bound_and_names_the_holders(reg, monkeypatch):
    """Review finding 1(d): a waiting request says who holds the budget at
    once and every `REPORT_EVERY`, and gives up after its bound."""
    monkeypatch.setenv(ws.BUDGET_ENV, "10")
    monkeypatch.setattr(ws, "REPORT_EVERY", 0.2)
    ws.state_dir()
    running = _sleeper()
    said = []
    try:
        _register(reg, "megamek-other-job-1.scope", 8 * GB, running.pid)
        t0 = time.monotonic()
        with pytest.raises(ws.AdmissionTimeout) as exc:
            ws.admit(5 * GB, label="late", cmd=["x"], poll=0.05, log=said.append, wait=0.8)
        assert 0.8 <= time.monotonic() - t0 < 5
        assert len([s for s in said if "waiting to start" in s]) >= 3
        assert all("other/job 8.0G" in s for s in said if "waiting to start" in s)
        assert "other/job 8.0G" in str(exc.value) and "MEGAMEK_WS_ADMIT_WAIT" in str(exc.value)
        assert not list((reg / "queue").iterdir())          # its ticket is gone
    finally:
        _reap(running)


def test_ws_run_exits_75_when_admission_times_out(reg):
    """The same through `ws.py run --wait`: a clear message and exit 75
    (EX_TEMPFAIL), never a silent hang."""
    hold = _sleeper()
    try:
        _register(reg, "megamek-other-job-1.scope", 8 * GB, hold.pid)
        p = _ws(reg, "run", "--mem", "5G", "--wait", "1", "--", "echo", "ran",
                env={ws.BUDGET_ENV: "10"})
        out, err = p.communicate(timeout=30)
        assert p.returncode == 75 and "ran" not in out
        assert "gave up" in err and "other/job 8.0G" in err
    finally:
        _reap(hold)


def test_admit_clamps_a_request_above_the_whole_budget(reg, monkeypatch):
    monkeypatch.setenv(ws.BUDGET_ENV, "10")
    said = []
    _, cap = ws.admit(64 * GB, cmd=["x"], log=said.append)
    assert cap == 10 * GB and any("clamped" in s for s in said)


def test_admit_waits_for_available_memory_but_not_forever(reg, monkeypatch):
    monkeypatch.setenv(ws.BUDGET_ENV, "10")
    monkeypatch.setenv("MEGAMEK_WS_MIN_AVAIL", "3G")
    monkeypatch.setattr(ws, "meminfo", lambda: {"MemAvailable": 1 * GB, "MemTotal": 28 * GB})
    said = []
    t0 = time.monotonic()
    ws.admit(1 * GB, cmd=["x"], poll=0.05, log=said.append, memavail_wait=0.5)
    assert time.monotonic() - t0 >= 0.5
    assert any("low MemAvailable" in s for s in said) and any("starting anyway" in s for s in said)


def test_admission_does_not_depend_on_the_machines_free_memory(reg, monkeypatch):
    """Review finding 4: with the floor overridden (the `reg` fixture sets it to
    0) a test is admitted at once however little the machine has free."""
    import threading
    monkeypatch.setenv(ws.BUDGET_ENV, "10")
    monkeypatch.setattr(ws, "meminfo", lambda: {"MemAvailable": GB // 2, "MemTotal": 28 * GB})
    done = []
    th = threading.Thread(target=lambda: done.append(ws.admit(1 * GB, cmd=["x"], poll=0.05,
                                                              log=lambda s: None)), daemon=True)
    th.start()
    th.join(5)
    assert done and done[0][1] == 1 * GB


# --------------------------------------------------------------------------- ensure_job

def test_ensure_job_is_a_noop_inside_a_job_off_and_for_help(reg, monkeypatch):
    called = []
    monkeypatch.setattr(os, "execv", lambda *a: called.append(a))
    monkeypatch.setattr(sys, "orig_argv", [sys.executable, "eval.py", "--checkpoint", "c.pt"])
    monkeypatch.setenv(ws.JOB_ENV, "megamek-x.scope")
    ws.ensure_job("eval")
    monkeypatch.delenv(ws.JOB_ENV)
    monkeypatch.setenv(ws.OFF_ENV, "off")
    ws.ensure_job("eval")
    monkeypatch.delenv(ws.OFF_ENV)
    monkeypatch.setattr(sys, "orig_argv", [sys.executable, "eval.py", "--help"])
    ws.ensure_job("eval")
    assert not called


@pytest.mark.parametrize("argv", [["train_queue.py", "q.yaml", "--dry-run"],
                                  ["tools/x.py", "report", "--dir", "d"],
                                  ["tools/x.py", "status"], ["eval.py", "--version"]])
def test_ensure_job_leaves_commands_that_do_no_heavy_work_alone(reg, monkeypatch, argv):
    """Review finding 1(a): a dry run, a report / status / list / show
    subcommand and --version are not jobs (nothing to admit, nothing to wait for)."""
    called = []
    monkeypatch.setattr(os, "execv", lambda *a: called.append(a))
    monkeypatch.setattr(sys, "orig_argv", [sys.executable, *argv])
    monkeypatch.setattr(sys, "argv", list(argv))
    ws.ensure_job("tool")
    assert not called


def test_ensure_job_reexecutes_the_original_command_under_run(reg, monkeypatch):
    called = []
    monkeypatch.setattr(os, "execv", lambda exe, argv: called.append((exe, argv)))
    orig = [sys.executable, "tools/x.py", "--workers", "6"]
    monkeypatch.setattr(sys, "orig_argv", orig)
    monkeypatch.setattr(sys, "argv", orig[1:])
    ws.ensure_job("tool", default_workers=2)
    exe, argv = called.pop()
    assert exe == sys.executable
    assert argv[:4] == [sys.executable, "-I", str(ROOT / "ws.py"), "run"]
    assert argv[argv.index("--mem") + 1] == str(1 * GB + 6 * int(0.7 * GB))
    assert argv[argv.index("--kind") + 1] == "tool"
    assert argv[argv.index("--") + 1:] == orig
    monkeypatch.setenv(ws.MEM_ENV, "12G")
    ws.ensure_job("tool", default_workers=2)
    _, argv = called.pop()
    assert argv[argv.index("--mem") + 1] == str(12 * GB)


def test_eval_cap_follows_the_backend(reg, monkeypatch, tmp_path):
    """Review finding 9: a Java-backend eval runs a JVM next to the policy, so
    its cap is larger than a sim eval's 2 GB; the backend is read from
    --config, else from the checkpoint's run directory (config.yaml)."""
    (tmp_path / "java.yaml").write_text("rl_unit: Locust LCT-1V\nbackend: java\n")
    (tmp_path / "sim.yaml").write_text("backend: sim\n")
    run = tmp_path / "runs" / "r1"
    (run / "checkpoints").mkdir(parents=True)
    (run / "config.yaml").write_text("backend: 'java'\n")
    assert ws.eval_cap(["--checkpoint", "x.pt", "--config", str(tmp_path / "java.yaml")]) == ws.EVAL_JAVA_MEM
    assert ws.eval_cap([f"--config={tmp_path / 'sim.yaml'}"]) == ws.KIND_MEM["eval"] == 2 * GB
    assert ws.eval_cap(["--checkpoint", str(run / "checkpoints" / "latest.pt")]) == ws.EVAL_JAVA_MEM
    assert ws.eval_cap(["--checkpoint", "nowhere/latest.pt"]) == 2 * GB          # the default backend: sim
    assert ws.eval_cap([]) == 2 * GB
    assert ws.EVAL_JAVA_MEM >= 4 * GB
    text = (ROOT / "eval.py").read_text().partition('if __name__ == "__main__":')[2]
    assert 'workstation.ensure_job("eval", cap=workstation.eval_cap)' in text
    called = []
    monkeypatch.setattr(os, "execv", lambda exe, argv: called.append(argv))
    orig = [sys.executable, "eval.py", "--config", str(tmp_path / "java.yaml")]
    monkeypatch.setattr(sys, "orig_argv", orig)
    monkeypatch.setattr(sys, "argv", orig[1:])
    ws.ensure_job("eval", cap=ws.eval_cap)
    assert called[0][called[0].index("--mem") + 1] == str(ws.EVAL_JAVA_MEM)


def test_ensure_job_sizes_the_cap_inside_its_guard(reg, monkeypatch, capsys):
    """Review 2, finding 6: eval.py passes `eval_cap` itself, so an error in
    sizing (an unreadable config) is caught like any other and the run goes on
    unconfined."""
    text = (ROOT / "eval.py").read_text().partition('if __name__ == "__main__":')[2]
    assert 'workstation.ensure_job("eval", cap=workstation.eval_cap)' in text
    called = []
    monkeypatch.setattr(os, "execv", lambda exe, argv: called.append(argv))
    monkeypatch.setattr(sys, "orig_argv", [sys.executable, "eval.py", "--config", "c.yaml"])
    monkeypatch.setattr(sys, "argv", ["eval.py", "--config", "c.yaml"])

    def bad(args):
        raise UnicodeDecodeError("utf-8", b"\xff", 0, 1, "binary config")
    ws.ensure_job("eval", cap=bad)
    assert not called and "running unconfined" in capsys.readouterr().err
    ws.ensure_job("eval", cap=lambda args: 3 * GB if args == ["--config", "c.yaml"] else 0)
    assert called[0][called[0].index("--mem") + 1] == str(3 * GB)


def test_a_bad_admit_wait_falls_back_with_a_warning(capsys):
    assert ws.admit_wait({ws.ADMIT_WAIT_ENV: "soon"}) == ws.ADMIT_WAIT
    assert "MEGAMEK_WS_ADMIT_WAIT" in capsys.readouterr().err
    assert ws.admit_wait({ws.ADMIT_WAIT_ENV: "soon"}, default=ws.LANE_ADMIT_WAIT) == ws.LANE_ADMIT_WAIT
    assert ws.admit_wait({ws.ADMIT_WAIT_ENV: "30"}) == 30.0
    assert ws.admit_wait({}) == ws.ADMIT_WAIT


def test_ensure_job_never_raises(reg, monkeypatch, capsys):
    def boom(*a):
        raise OSError("no exec today")
    monkeypatch.setattr(os, "execv", boom)
    monkeypatch.setattr(sys, "orig_argv", [sys.executable, "eval.py"])
    ws.ensure_job("eval")                      # returns: the run goes on unconfined
    assert "running unconfined" in capsys.readouterr().err


WRAPPED = ["eval.py", "search_oracle.py", "tools/validation/outcome_parity.py",
           "tools/validation/game_hash.py", "tools/validation/java_corpus.py",
           "tools/validation/path_legality.py", "tools/analysis/knockdown_value.py",
           "tools/analysis/engage_value.py", "tools/analysis/disengage_value.py",
           "tools/analysis/pocket_opening.py", "tools/analysis/princess_reply_probe.py",
           "tools/analysis/privileged_critic_probe.py", "tools/analysis/enemy_head_ceiling.py",
           "tools/analysis/princess_start_hexes.py", "tools/analysis/physical_split.py"]


@pytest.mark.parametrize("rel", WRAPPED)
def test_heavy_entry_points_wrap_themselves_in_their_main_block_only(rel):
    """`ensure_job` is the first statement of the ``__main__`` block: importing
    the script (tests do) never re-executes the importing process."""
    text = (ROOT / rel).read_text()
    head, _, main_block = text.partition('if __name__ == "__main__":\n')
    assert "ensure_job" not in head
    lines = [ln.strip() for ln in main_block.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    assert lines[0] == "from megamek_gym import workstation"
    assert lines[1].startswith("workstation.ensure_job(")


# --------------------------------------------------------------------------- train_queue: one job per lane

def _queue_module():
    import importlib
    sys.path.insert(0, str(ROOT))
    return importlib.import_module("train_queue")


def test_train_queue_runner_is_not_a_job_its_lanes_are(reg, monkeypatch, tmp_path):
    """Review findings 1(b, c) and 2: the runner / inbox daemon is not a job
    (it holds no memory while idle and --detach returns at once); each
    training lane is its own job of one lane's cap, whatever --parallel or a
    --resume's stored lane count, so one lane's overrun kills that lane only.
    eval / oracle lanes size themselves (eval.py, search_oracle.py) and get
    the lanes' long admission bound."""
    tq = _queue_module()
    text = (ROOT / "train_queue.py").read_text()
    assert "ensure_job" not in text.partition('if __name__ == "__main__":')[2]
    seen = []

    class FakePopen:
        def __init__(self, cmd, env=None, **kw):
            seen.append((cmd, env))
            self.pid = 0
    monkeypatch.setattr(tq.subprocess, "Popen", FakePopen)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "c.yaml").write_text("{}\n")
    for parallel_lane in range(3):
        tq.launch_run({"name": f"r{parallel_lane}", "config": "c.yaml"}, parallel_lane, 3, tmp_path, False)
    tq.launch_run({"name": "e", "config": "c.yaml", "kind": "eval", "checkpoint": "x.pt"}, 3, 4,
                  tmp_path, False)
    for cmd, env in seen[:3]:
        assert cmd[:4] == [sys.executable, "-I", str(ROOT / "ws.py"), "run"]
        assert cmd[cmd.index("--mem") + 1] == str(8 * GB) and cmd[cmd.index("--kind") + 1] == "train"
        assert float(cmd[cmd.index("--wait") + 1]) == ws.LANE_ADMIT_WAIT
        assert cmd[cmd.index("--") + 1:][1:3] == ["train_ppo.py", "--config"]
    eval_cmd, eval_env = seen[3]
    assert eval_cmd[1] == "eval.py" and "ws.py" not in " ".join(eval_cmd)
    assert float(eval_env[ws.ADMIT_WAIT_ENV]) == ws.LANE_ADMIT_WAIT
    # Review 2, finding 6: MEGAMEK_WS_MEM in the queue's environment sizes its
    # training lanes, never an eval / oracle lane (those size themselves); a
    # non-numeric MEGAMEK_WS_ADMIT_WAIT falls back to the lanes' bound.
    seen.clear()
    monkeypatch.setenv(ws.MEM_ENV, "12G")
    monkeypatch.setenv(ws.ADMIT_WAIT_ENV, "later")
    tq.launch_run({"name": "r", "config": "c.yaml"}, 0, 2, tmp_path, False)
    tq.launch_run({"name": "o", "config": "c.yaml", "kind": "oracle", "checkpoint": "x.pt"}, 1, 2,
                  tmp_path, False)
    (cmd, env), (ocmd, oenv) = seen
    assert cmd[cmd.index("--mem") + 1] == str(12 * GB)
    assert float(cmd[cmd.index("--wait") + 1]) == ws.LANE_ADMIT_WAIT
    assert ws.MEM_ENV not in oenv and float(oenv[ws.ADMIT_WAIT_ENV]) == ws.LANE_ADMIT_WAIT
    monkeypatch.delenv(ws.MEM_ENV)
    monkeypatch.delenv(ws.ADMIT_WAIT_ENV)
    seen.clear()
    monkeypatch.setenv(ws.JOB_ENV, "megamek-outer.scope")       # inside a job: nothing is wrapped again
    tq.launch_run({"name": "r", "config": "c.yaml"}, 0, 1, tmp_path, False)
    assert seen[0][0][1] == "train_ppo.py"


def test_lanes_are_not_wrapped_in_docker_or_ci(monkeypatch, tmp_path):
    """The Docker image (the box) and CI run a lane's command byte for byte as
    before the workstation jobs: no ``ws.py run`` around it."""
    tq = _queue_module()
    cmd = [sys.executable, "train_ppo.py", "--config", "c.yaml"]
    for k in (ws.DIR_ENV, ws.JOB_ENV, ws.OFF_ENV, "CI", "GITHUB_ACTIONS"):
        monkeypatch.delenv(k, raising=False)
    assert ws.lane_argv(cmd, env={"CI": "true"}) == cmd
    assert ws.lane_argv(cmd, env={"GITHUB_ACTIONS": "true", ws.MEM_ENV: "12G"}) == cmd
    real_exists = os.path.exists
    monkeypatch.setattr(ws.os.path, "exists", lambda p: p == "/.dockerenv" or real_exists(p))
    assert ws.lane_argv(cmd, env={}) == cmd
    seen = []

    class FakePopen:
        def __init__(self, argv, env=None, **kw):
            seen.append(argv)
            self.pid = 0
    monkeypatch.setattr(tq.subprocess, "Popen", FakePopen)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "c.yaml").write_text("{}\n")
    tq.launch_run({"name": "r", "config": "c.yaml"}, 0, 1, tmp_path, False)
    assert seen == [tq.build_cmd({"name": "r", "config": "c.yaml"})]


def test_a_wrapped_lane_counts_as_its_trainer_running(monkeypatch, tmp_path):
    """A restarted runner must not relaunch a lane whose trainer still runs: the
    lane's recorded pid is now the job's supervisor, the trainer its child."""
    tq = _queue_module()
    sup = subprocess.Popen([sys.executable, "-c",
                            "import subprocess, sys, time\n"
                            "c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])\n"
                            "print(c.pid, flush=True)\n"
                            "c.wait()"], stdout=subprocess.PIPE, text=True)
    try:
        trainer = int(sup.stdout.readline())
        monkeypatch.setattr(tq, "find_run_dir_by_record", lambda q, i: tmp_path)
        monkeypatch.setattr(tq.run_records, "load_record", lambda d: {"status": "running", "pid": trainer})
        assert tq._trainer_running({"pid": sup.pid, "index": 0}, tmp_path)       # the supervisor
        assert tq._trainer_running({"pid": trainer, "index": 0}, tmp_path)       # the trainer itself
        other = _sleeper()
        try:
            assert not tq._trainer_running({"pid": other.pid, "index": 0}, tmp_path)
        finally:
            _reap(other)
    finally:
        _reap(sup)
        try:
            os.kill(trainer, signal.SIGKILL)
        except (OSError, UnboundLocalError):
            pass


def test_a_lane_waiting_for_admission_is_not_relaunched_on_resume(reg, monkeypatch, tmp_path):
    """Review 2, finding 4: a restarted runner (``--resume``) must not launch a
    second trainer for a lane whose supervisor still waits for admission (no
    run.json yet): a live lane supervisor, identified by pid and start time,
    counts as alive; a recorded start time that does not match does not."""
    tq = _queue_module()
    monkeypatch.chdir(tmp_path)                           # runs/ of this test only
    monkeypatch.setenv(ws.BUDGET_ENV, "1")
    ws.state_dir()
    hold = _sleeper()
    lane = None
    try:
        _register(reg, "megamek-other-job-1.scope", 1 * GB, hold.pid)
        env = {k: v for k, v in os.environ.items() if k not in (ws.JOB_ENV, ws.MEM_ENV, ws.LABEL_ENV)}
        argv = ws.lane_argv(["sleep", "30"], "train", label="lane0", cap=100 * 1024 ** 2, env=env)
        assert "ws.py" in argv[2]
        lane = subprocess.Popen(argv, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL, start_new_session=True)
        assert _wait_for(lambda: len(ws.status()["waiting"]) == 1, 20)
        entry = tq.lane_state_entry({"index": 0, "run": {"name": "r0", "config": "c.yaml"},
                                     "proc": lane, "start_time": time.time(), "log_path": None})
        queue_dir = tmp_path / "queue"
        queue_dir.mkdir()
        state = {"lanes": [entry], "completed": []}
        assert list(tq.adopt_dead_lanes(state, queue_dir)) == [0]
        assert state["completed"] == []
        assert entry["pid"] == lane.pid and entry["pid_start"] == ws._proc_start(lane.pid)
        stale = dict(entry, pid_start=entry["pid_start"] - 1)          # a recycled pid
        assert not tq._trainer_running(stale, queue_dir)
    finally:
        if lane is not None:
            _reap(lane)
        _reap(hold)


def test_force_killing_a_lane_kills_its_job(reg, tmp_path):
    """train_queue's third Ctrl-C SIGKILLs a lane's group: a supervisor cannot
    forward that, so `kill_job_of` kills the job's own group (and scope)."""
    p = _ws(reg, "run", "--mem", "100M", "--", "sh", "-c", "echo up; exec sleep 30",
            env=_stub_systemd(tmp_path, True), start_new_session=True)
    try:
        assert p.stdout.readline().strip() == "up"
        job = ws._children(p.pid)
        assert len(job) == 1 and os.getpgid(job[0]) == os.getpgid(p.pid)    # no terminal: one group
        ws.kill_job_of(p.pid)
        assert p.wait(timeout=10) == 137          # the supervisor saw its job SIGKILLed
        assert _wait_for(lambda: ws._proc_start(job[0]) is None)
    finally:
        _reap(p)


def test_a_detached_inbox_daemon_returns_at_once_and_holds_nothing(reg, tmp_path):
    """Review finding 1(b, c), end to end: with the budget full, --detach
    returns in seconds (it used to wait for admission of K lanes' caps, and
    then held them for the daemon's life, idle or not)."""
    hold = _sleeper()
    daemon_pid = None
    try:
        _register(reg, "megamek-other-job-1.scope", 9 * GB, hold.pid)
        env = {k: v for k, v in os.environ.items() if k not in (ws.JOB_ENV, ws.MEM_ENV)}
        env.update({ws.BUDGET_ENV: "10", "PYTHONPATH": str(ROOT)})
        t0 = time.monotonic()
        r = subprocess.run([sys.executable, str(ROOT / "train_queue.py"), "--inbox", str(tmp_path / "inbox"),
                            "--parallel", "3", "--detach"], cwd=tmp_path, env=env,
                           capture_output=True, text=True, timeout=60)
        assert r.returncode == 0, r.stdout + r.stderr
        assert time.monotonic() - t0 < 20
        daemon_pid = int(r.stdout.split("pid ")[1].split()[0])
        assert ws._proc_start(daemon_pid) is not None                 # the idle daemon runs ...
        assert [j["unit"] for j in ws.live_jobs()] == ["megamek-other-job-1.scope"]   # ... as no job
    finally:
        if daemon_pid:
            os.kill(daemon_pid, signal.SIGINT)                        # drain: an idle daemon exits
            assert _wait_for(lambda: ws._proc_start(daemon_pid) is None, 30)
        _reap(hold)


# --------------------------------------------------------------------------- real scopes

def _ws(reg, *args, env=None, **kw):
    e = {k: v for k, v in os.environ.items() if k not in (ws.JOB_ENV, ws.MEM_ENV, ws.LABEL_ENV)}
    e.update(env or {})
    return subprocess.Popen([sys.executable, str(ROOT / "ws.py"), *args], env=e,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, **kw)


needs_scopes = pytest.mark.skipif(
    not ws.scope_available(), reason="systemd-run --user --scope is not available here")

HOG = "b = [bytearray(10 * 1024 * 1024) for _ in range(40)]; print('survived')"


@needs_scopes
def test_job_runs_capped_in_its_scope_and_reports_its_status(reg):
    p = _ws(reg, "run", "--mem", "300M", "--label", "t9", "--kind", "probe", "--", "sh", "-c",
            'd=/sys/fs/cgroup$(cut -d: -f3- /proc/self/cgroup); echo "$MEGAMEK_WS_JOB"; '
            'cat /proc/self/cgroup "$d/memory.max" "$d/memory.swap.max" "$d/memory.oom.group" '
            '"$(dirname "$d")/memory.max" "$(dirname "$d")/memory.swap.max"; exit 7')
    out, err = p.communicate(timeout=60)
    assert p.returncode == 7, err
    unit, cgroup, mem_max, swap_max, group, slice_max, slice_swap = out.split()
    assert unit.startswith("megamek-t9-probe-") and cgroup.endswith(f"/{os.environ[ws.SLICE_ENV]}/{unit}")
    assert (int(mem_max), swap_max, group) == (300 * 1024 ** 2, "0", "1")
    # The slice: the whole budget (RAM - 6 GB, 22 GB on the 28 GB workstation), no swap.
    assert abs(int(slice_max) - ws.budget_bytes({})) < 4096 and slice_swap == "0"
    assert ws.live_jobs() == []                 # gone with its scope


@needs_scopes
def test_over_cap_job_is_killed_alone_and_says_why(reg):
    """A job that outgrows its cap is killed, whole, by its own cap; a job next
    to it in the same slice is not touched; the wrapper names the cap."""
    bystander = _ws(reg, "run", "--mem", "100M", "--label", "bystander", "--", "sleep", "30")
    try:
        assert _wait_for(lambda: len(ws.live_jobs()) == 1 and ws.status()["jobs"][0]["procs"] >= 1, 30)
        hog = _ws(reg, "run", "--mem", "150M", "--label", "hog", "--", sys.executable, "-c", HOG)
        out, err = hog.communicate(timeout=60)
        assert hog.returncode == 137 and "survived" not in out
        assert "KILLED for memory" in err and "cap 0.1G" in err and "Only this job" in err
        assert bystander.poll() is None
        st = ws.status()
        assert [j["label"] for j in st["jobs"]] == ["bystander"]
        assert st["jobs"][0]["cap"] == 100 * 1024 ** 2 and st["jobs"][0]["procs"] >= 1
        text = ws.format_status(st)
        assert "bystander" in text and "sleep 30" in text
        assert ws.stop("hog") == []                         # nothing of that label is left
        assert len(ws.stop("bystander")) == 1               # stops that job and only it
        assert bystander.wait(timeout=30) != 0
    finally:
        _reap(bystander)


@needs_scopes
def test_second_job_queues_until_the_first_ends(reg):
    """Caps of 0.6 G + 0.6 G against a 1 G budget: the second waits, then runs."""
    env = {ws.BUDGET_ENV: "1"}
    first = _ws(reg, "run", "--mem", "600M", "--label", "a", "--", "sleep", "4", env=env)
    try:
        assert _wait_for(lambda: len(ws.live_jobs()) == 1, 30)
        t0 = time.monotonic()
        second = _ws(reg, "run", "--mem", "600M", "--label", "b", "--", "echo", "ran", env=env)
        assert _wait_for(lambda: len(ws.status()["waiting"]) == 1, 10)
        assert "WAITING  b/job 0.6G" in ws.format_status(ws.status())
        out, err = second.communicate(timeout=60)
        assert second.returncode == 0 and out.strip() == "ran"
        assert time.monotonic() - t0 > 1.0
        assert "waiting to start a 0.6G job" in err and "a/job 0.6G" in err and "admitted after" in err
        assert first.wait(timeout=30) == 0
    finally:
        _reap(first)


# A job's child that cleans its environment (as tests do for their eval.py /
# train_ppo.py subprocesses: every MEGAMEK_* variable but the private registry's
# removed) and then asks for a job of its own: `ws.py run`, `ensure_job` (eval.py)
# and `lane_argv` (train_queue.py).
_NESTED = """
import os, subprocess, sys
from megamek_gym import workstation as ws
keep = (ws.DIR_ENV, ws.SLICE_ENV, ws.BUDGET_ENV, ws.ADMIT_WAIT_ENV, ws.MIN_AVAIL_ENV)
env = {k: v for k, v in os.environ.items() if not k.startswith("MEGAMEK_") or k in keep}
os.environ.clear()
os.environ.update(env)
print("inside", ws.inside_job(), flush=True)
print("lane", ws.lane_argv(["echo", "x"]) == ["echo", "x"], flush=True)
r = subprocess.run([sys.executable, sys.argv[1], "run", "--mem", "600M", "--", "echo", "nested ran"],
                   env=env, capture_output=True, text=True, timeout=60)
print(r.stdout.strip(), "rc", r.returncode, flush=True)
sys.stderr.write(r.stderr)
"""


@needs_scopes
def test_a_jobs_child_with_a_clean_environment_does_not_queue_behind_its_parent(reg):
    """A process in a job's scope is inside that job, whatever its
    environment: a nested request (``ws.py run``, `ensure_job`, `lane_argv`)
    runs its command at once instead of waiting for admission behind its own
    parent. The budget (1 G) holds the parent (0.6 G) and not a second 0.6 G,
    so a nested job would wait and give up with exit 75 after 5 s (the
    ``eval.py`` of tests/test_pathfind_ext.py did, behind the unit suite, until
    its timeout)."""
    env = {ws.BUDGET_ENV: "1", ws.ADMIT_WAIT_ENV: "5", "PYTHONPATH": str(ROOT)}
    p = _ws(reg, "run", "--mem", "600M", "--label", "parent", "--", sys.executable, "-c", _NESTED,
            str(ROOT / "ws.py"), env=env)
    out, err = p.communicate(timeout=120)
    assert p.returncode == 0, err
    assert out.split("\n")[:3] == ["inside True", "lane True", "nested ran rc 0"], out + err
    assert "waiting to start" not in err and "gave up" not in err
    assert not ws.inside_job()                    # this test process: outside the private slice
    assert ws.live_jobs() == []


def test_inside_job_reads_the_environment_and_the_scope(reg, monkeypatch, tmp_path):
    """`inside_job`: ``MEGAMEK_WS_JOB`` set, or the process's cgroup in a job of
    this registry's slice (another slice's scope is not this registry's job)."""
    assert not ws.inside_job()
    monkeypatch.setenv(ws.JOB_ENV, "megamek-x.scope")
    assert ws.inside_job()
    monkeypatch.delenv(ws.JOB_ENV)
    slice_ = os.environ[ws.SLICE_ENV]
    real_open = open
    for path, inside in [(f"0::/user.slice/user-1000.slice/user@1000.service/{slice_}/megamek-a-b-1.scope",
                          True),
                         ("0::/user.slice/user-1000.slice/user@1000.service/megamek.slice/megamek-a-b-1.scope",
                          False),
                         ("0::/user.slice/user-1000.slice/session-3.scope", False)]:
        fake = tmp_path / "cgroup"
        fake.write_text(path + "\n")
        monkeypatch.setattr("builtins.open",
                            lambda p, *a, _f=fake, **k: real_open(_f if p == "/proc/self/cgroup" else p, *a, **k))
        assert ws.inside_job() is inside, path
        assert (ws.lane_argv(["echo"]) == ["echo"]) is inside
        monkeypatch.setattr("builtins.open", real_open)


def test_run_without_scopes_runs_unconfined_with_a_warning(reg, tmp_path):
    """Where systemd user scopes are unavailable the command still runs."""
    empty = tmp_path / "bin"
    empty.mkdir()
    for tool in ("sh", "echo"):
        os.symlink(f"/bin/{tool}", empty / tool)
    p = _ws(reg, "run", "--mem", "1G", "--", "sh", "-c", 'echo "$MEGAMEK_WS_JOB"',
            env={"PATH": str(empty)})
    out, err = p.communicate(timeout=60)
    assert p.returncode == 0 and out.strip() == "unconfined"
    assert "WITHOUT a memory cap" in err


def _stub_systemd(tmp_path, scope_works):
    """A ``systemd-run`` whose probe (``... true``) succeeds; a real scope
    either fails as systemd does when it refuses one, or starts the command
    the way the shim would (marks it started, runs it). A ``systemctl`` that
    does nothing. Nothing touches the machine's systemd."""
    bindir = tmp_path / ("stub-ok" if scope_works else "stub-fail")
    bindir.mkdir()
    run = ('#!/bin/sh\n'
           'for a; do last=$a; done\n'
           '[ "$last" = true ] && exit 0\n')
    if scope_works:
        run += ('while [ "$1" != "--" ]; do shift; done; shift 6\n'      # -- /bin/sh -c SHIM sh UNIT
                ': > "$MEGAMEK_WS_STARTED"\nexec "$@"\n')
    else:
        run += 'echo "Failed to start transient scope unit: Access denied" >&2\nexit 1\n'
    (bindir / "systemd-run").write_text(run)
    (bindir / "systemctl").write_text("#!/bin/sh\nexit 0\n")
    for f in ("systemd-run", "systemctl"):
        (bindir / f).chmod(0o755)
    return {"PATH": f"{bindir}{os.pathsep}{os.environ['PATH']}"}


@pytest.mark.parametrize("scope_works", [False, True])
def test_a_failing_systemd_run_falls_back_to_running_unconfined(reg, tmp_path, scope_works):
    """Review finding 3: when systemd refuses the scope the job still runs, once,
    unconfined with a loud warning and still counted against the budget; when
    the scope worked and the command itself fails, its status is passed
    through and the command is not run again."""
    count = tmp_path / "count"
    p = _ws(reg, "run", "--mem", "100M", "--label", "fb", "--", "sh", "-c",
            f'echo x >> {count}; ls "$MEGAMEK_WS_DIR/jobs"; echo "job=$MEGAMEK_WS_JOB"; exit 3',
            env=_stub_systemd(tmp_path, scope_works))
    out, err = p.communicate(timeout=60)
    assert p.returncode == 3, err
    assert count.read_text() == "x\n"                                   # ran exactly once
    unit = out.split("job=")[1].strip()
    assert unit.startswith("megamek-fb-job-") and f"{unit}.json" in out   # registered while it ran
    assert ("WITHOUT a memory cap" in err) is (not scope_works), err
    if not scope_works:
        assert "Failed to start transient scope unit" in err
    assert ws.live_jobs() == []


_COUNT_SIGINT = """
import signal, sys, time
n = []
signal.signal(signal.SIGINT, lambda s, f: n.append(s))
print("ready", flush=True)
t = time.monotonic()
while time.monotonic() - t < 4 and not (n and time.monotonic() - t > 1.5):
    time.sleep(0.05)
time.sleep(0.5)
print("got", len(n), flush=True)
"""


def _read_until(fd, token, timeout=30.0):
    import select
    buf = b""
    t0 = time.monotonic()
    while token.encode() not in buf and time.monotonic() - t0 < timeout:
        r, _, _ = select.select([fd], [], [], 0.2)
        if r:
            chunk = os.read(fd, 4096)
            if not chunk:
                break
            buf += chunk
    return buf.decode(errors="replace")


@pytest.mark.parametrize("route", ["terminal", "process group", "supervisor pid", "queue lane"])
@pytest.mark.parametrize("scope", ["stub", "systemd"])
def test_an_interrupt_reaches_the_job_once(reg, tmp_path, route, scope):
    """Review finding 5: Ctrl-C at a terminal (the tty signals its foreground
    group) and a SIGINT to the supervisor alone (what train_queue sends a
    wrapped lane, `_signal_lane`) each reach the command exactly once. A
    SIGINT to the group of a supervisor without a terminal, which the job
    shares (review 2, finding 3), reaches it directly and forwarded: once or
    twice (two may coalesce)."""
    if scope == "systemd" and not ws.scope_available():
        pytest.skip("systemd-run --user --scope is not available here")
    env = {k: v for k, v in os.environ.items() if k not in (ws.JOB_ENV, ws.MEM_ENV, ws.LABEL_ENV)}
    if scope == "stub":
        env.update(_stub_systemd(tmp_path, True))
    argv = [sys.executable, str(ROOT / "ws.py"), "run", "--mem", "100M", "--label", "sig", "--",
            sys.executable, "-c", _COUNT_SIGINT]
    if route == "terminal":
        # pty.spawn: the supervisor runs on a terminal of its own, as from a shell
        argv = [sys.executable, "-c", "import pty, sys; pty.spawn(sys.argv[1:])", *argv]
    p = subprocess.Popen(argv, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, start_new_session=True)
    try:
        out = _read_until(p.stdout.fileno(), "ready")
        assert "ready" in out, out
        time.sleep(0.3)
        if route == "terminal":
            p.stdin.write(b"\x03")
            p.stdin.flush()
        elif route == "process group":
            os.killpg(p.pid, signal.SIGINT)
        elif route == "queue lane":
            _queue_module()._signal_lane({"proc": p}, signal.SIGINT)
        else:
            os.kill(p.pid, signal.SIGINT)
        out += _read_until(p.stdout.fileno(), "got")
        assert ("got 1" in out or (route == "process group" and "got 2" in out)), out
        p.stdin.close()
        assert p.wait(timeout=30) == 0, out
    finally:
        _reap(p)


def _descendants(pid):
    out, todo = [], [pid]
    while todo:
        kids = ws._children(todo.pop())
        out += kids
        todo += kids
    return out


@pytest.mark.parametrize("scope", ["stub", "systemd"])
def test_killing_the_supervisors_group_leaves_no_job_behind(reg, tmp_path, scope):
    """Review 2, finding 3: SIGKILL to the process group of a supervisor with
    no terminal (what a harness's tool timeout sends) kills the whole job: the
    job shares the supervisor's group there, so no process of it is left in
    the scope and its record leaves the accounting (with a group of its own the
    job's grandchildren survived and kept the scope and its cap charged)."""
    if scope == "systemd" and not ws.scope_available():
        pytest.skip("systemd-run --user --scope is not available here")
    env = _stub_systemd(tmp_path, True) if scope == "stub" else None
    p = _ws(reg, "run", "--mem", "100M", "--label", "grp", "--", "sh", "-c", "sleep 30; true",
            env=env, stdin=subprocess.DEVNULL, start_new_session=True)
    job = []
    try:
        assert _wait_for(lambda: any(ws._comm(d) == "sleep" for d in _descendants(p.pid)), 30)
        job = _descendants(p.pid)
        assert len(ws.live_jobs()) == 1
        os.killpg(p.pid, signal.SIGKILL)
        p.wait(timeout=10)
        assert _wait_for(lambda: all(ws._proc_start(d) is None for d in job), 5), \
            [(d, ws._comm(d)) for d in job if ws._proc_start(d) is not None]
        assert _wait_for(lambda: ws.live_jobs() == [], 5)
    finally:
        for d in job:
            if ws._proc_start(d) is not None:
                os.kill(d, signal.SIGKILL)
        _reap(p)


_SUPERVISE = """
import os, sys
sys.path.insert(0, sys.argv[1])
from megamek_gym import workstation as ws
rc = ws._supervise([sys.executable, "-c", "import time; time.sleep(2); raise SystemExit(5)"], dict(os.environ))
print("returned", rc[0], flush=True)
"""


def test_a_supervisor_without_a_terminal_survives_a_stopped_job():
    """Review 2, finding 2: ``kill -STOP`` then ``kill -CONT`` on the job of a
    supervisor that has no terminal (a detached lane, a harness shell): the
    supervisor stops itself only at a terminal it is the foreground of, so here
    it keeps waiting and returns the job's status (it used to stay stopped)."""
    p = subprocess.Popen([sys.executable, "-c", _SUPERVISE, str(ROOT)], stdin=subprocess.DEVNULL,
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                         start_new_session=True)
    try:
        assert _wait_for(lambda: ws._children(p.pid), 10)
        job = ws._children(p.pid)[0]
        time.sleep(0.3)
        os.kill(job, signal.SIGSTOP)
        time.sleep(0.5)
        os.kill(job, signal.SIGCONT)
        out, err = p.communicate(timeout=20)
        assert p.returncode == 0 and "returned 5" in out, (out, err)
    finally:
        if p.poll() is None:
            os.killpg(p.pid, signal.SIGCONT)
            os.killpg(p.pid, signal.SIGKILL)
        p.wait()


def test_run_with_the_system_off_just_runs_the_command(reg):
    p = _ws(reg, "run", "--mem", "1G", "--", "sh", "-c", 'echo "[$MEGAMEK_WS_JOB]"',
            env={ws.OFF_ENV: "off"})
    out, err = p.communicate(timeout=60)
    assert (p.returncode, out.strip(), err) == (0, "[]", "")


def test_status_and_stop_commands(reg):
    p = _ws(reg, "status")
    out, _ = p.communicate(timeout=60)
    assert p.returncode == 0 and "budget" in out and "JVM slots 0/12" in out
    p = _ws(reg, "status", "--json")
    out, _ = p.communicate(timeout=60)
    assert json.loads(out)["jobs"] == []
    p = _ws(reg, "stop", "nobody")
    out, _ = p.communicate(timeout=60)
    assert p.returncode == 1 and "no live job" in out


# --------------------------------------------------------------------------- pytest plugin

class _Opt:
    def __init__(self, **kw):
        self.__dict__.update(kw)


class _Config:
    def __init__(self, markexpr="", port=0, worker=False, n=None):
        self.option = _Opt(port=port, numprocesses=n)
        self._markexpr = markexpr
        if worker:
            self.workerinput = {"workerid": "gw0"}

    def getoption(self, name, default=None):
        return {"markexpr": self._markexpr}.get(name, default)


def test_pytest_port_is_leased_for_jvm_suites_only(reg):
    from megamek_gym import pytest_plugin as plugin
    cfg = _Config(markexpr="validation")
    plugin._resolve_port(cfg)
    assert ws.PORT_LO <= cfg.option.port < ws.PORT_HI
    other = _Config(markexpr="integration")
    plugin._resolve_port(other)
    assert other.option.port not in (cfg.option.port, plugin.FALLBACK_PORT)
    unit = _Config()
    plugin._resolve_port(unit)
    assert unit.option.port == plugin.FALLBACK_PORT == 9999          # no JVMs: as before
    given = _Config(markexpr="validation", port=38000)
    plugin._resolve_port(given)
    assert given.option.port == 38000                                 # an explicit --port is kept
    worker = _Config(markexpr="validation", worker=True)
    plugin._resolve_port(worker)
    assert worker.option.port == 9999


def test_pytest_port_falls_back_when_off(reg, monkeypatch):
    from megamek_gym import pytest_plugin as plugin
    monkeypatch.setenv(ws.OFF_ENV, "off")
    cfg = _Config(markexpr="validation")
    plugin._resolve_port(cfg)
    assert cfg.option.port == 9999


def test_unit_suite_default_is_six_workers():
    text = (ROOT / "pyproject.toml").read_text()
    assert 'addopts = "-n 6"' in text


# --------------------------------------------------------------------------- the kill-deny hook

def _hook():
    import importlib.util
    spec = importlib.util.spec_from_file_location("deny_unscoped_kill",
                                                  ROOT / "tools/hooks/deny_unscoped_kill.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


PK, KA, PG = "pkill -f", "killall", "pgrep -f | kill"

HOOK_CASES = [
    # the original table
    ('pkill -KILL -f "java -Drl"', PK),
    ("pkill -f foo", PK),
    ("timeout 5 pkill -9f x", PK),
    ("cd x && sudo pkill --full y", PK),
    ("a=1 pkill -f z", PK),
    ("echo x\npkill -f y", PK),
    ("(pkill -f q)", PK),
    ('bash -c "pkill -f inner"', PK),
    ("sleep 1; killall java", KA),
    ("echo hi | xargs killall", KA),
    ("/usr/bin/killall -9 java", KA),
    ("pkill -f java", PK),
    ("killall java", KA),
    ("pkill java", None),
    ("kill 1234", None),
    ("pkill -P 1234", None),
    ("pkill -TERM -P 12", None),
    ("kill 123 456", None),
    ("kill -9 $(cat pidfile)", None),
    ('git commit -m "no pkill -f here"', None),
    ('grep "killall" notes.txt', None),
    ("poetry run python ws.py stop t235", None),
    ('echo "unterminated', None),
    # the review's hook_cases.py (finding 6)
    ('git commit -m "replace killall with ws stop"', None),
    ("grep -n killall docs/*.md", None),
    ("grep -rn 'pkill -f' .", None),
    ("echo pkill -f java", None),
    ("pkill  -f java", PK),
    ("pkill -9f java", PK),
    ("pkill -KILL -f 'java -Drl'", PK),
    ("/usr/bin/pkill -f java", PK),
    ("sudo pkill -f java", PK),
    ("sudo -u root pkill -f java", PK),
    ("timeout 5 pkill -f java", PK),
    ("xargs pkill -f", PK),
    ("pgrep -f java | xargs kill", PG),
    ("pgrep -f java | xargs kill -9", PG),
    ("kill $(pgrep -f java)", PG),
    ("kill -9 $(pgrep java)", None),            # by exact name, as `pkill java`
    ("bash -c 'pkill -f java'", PK),
    ("bash -lc 'pkill -f java'", PK),
    ('sh -c "killall java"', KA),
    ("ssh box 'pkill -f java'", None),          # another machine
    ("pkill --signal KILL --full java", PK),
    ("pkill -e -f java", PK),
    ("pkill --full=x java", PK),
    ("pkill -u jhyde java", None),
    ("pkill java", None),
    ("pkill -n -f java", PK),
    ("pkill -s 0 -f x", PK),
    ("pkill -signal=9 x", None),
    ("for p in 1; do pkill -f java; done", PK),
    ("$(pkill -f java)", PK),
    ("echo `pkill -f java`", PK),
    ("env -i pkill -f java", PK),
    ("nice -n 5 pkill -f java", PK),
    ("watch pkill -f java", PK),
    # known limit: a kill inside another interpreter's string (docs/training.md "Workstation jobs")
    ("python -c 'import os; os.system(\"pkill -f java\")'", None),
    ("killall5 -9", KA),
    ("pkill -F pidfile", None),
    ("cat <<EOF\npkill -f java\nEOF", None),
    ("git commit -m 'msg\n\npkill -f was bad'", None),
    ("pkill -f", PK),
    # the review's hook_cases2.py
    ("pkill -f java  # don't hit others", PK),
    ("pkill -f java\necho it's done", PK),
    ("git commit -F - <<'EOF'\nWorkstation hook\n\nkillall and pkill -f are denied\nEOF", None),
    ("cat > notes.md <<'EOF'\npkill -f java was the incident\nEOF", None),
    # around those
    ("bash <<'EOF'\npkill -f java\nEOF", PK),                # a heredoc a shell runs
    ("cat <<EOF\n$(pkill -f java)\nEOF", PK),               # expanded in an unquoted heredoc
    ("cat <<'EOF'\n$(pkill -f java)\nEOF", None),           # not expanded: quoted delimiter
    ("cat <<-EOF\n\tkillall x\n\tEOF\necho done", None),
    ("cat <<EOF\ntext\nEOF\npkill -f java", PK),            # after the heredoc ends
    ("echo hi # pkill -f java", None),                       # a comment
    ("echo a#b; pkill -f x", PK),
    ("watch -n 5 'pkill -f java'", PK),
    ("if true; then killall x; fi", KA),
    ("{ pkill -f x; }", PK),
    ('echo "$(pkill -f java)"', PK),
    ("sudo -u root -g wheel killall java", KA),
    ("xargs -I{} pkill -f {}", PK),
    ("pgrep -f java", None),                                  # listing is fine
    ("pgrep -f java | head", None),
    ("kill $(cat pid) && pgrep -f java", None),
    ("echo 'it'\\''s fine'; kill 12", None),
    ("echo \"it's pkill -f\"", None),
    ("echo 'unterminated; pkill -f x", PK),                  # cannot parse: the conservative scan
]


@pytest.mark.parametrize("command, expected", HOOK_CASES)
def test_hook_recognises_pattern_kills(command, expected):
    assert _hook().violation(command) == expected


def test_hook_blocks_with_exit_2_and_names_the_replacement():
    script = str(ROOT / "tools/hooks/deny_unscoped_kill.py")

    def run(payload):
        return subprocess.run([sys.executable, script], input=payload, capture_output=True, text=True)
    r = run(json.dumps({"tool_name": "Bash", "tool_input": {"command": "pkill -f java"}}))
    assert r.returncode == 2 and "ws.py stop" in r.stderr and "pkill -f" in r.stderr
    assert run(json.dumps({"tool_name": "Bash", "tool_input": {"command": "ls"}})).returncode == 0
    assert run(json.dumps({"tool_name": "Write", "tool_input": {"command": "killall x"}})).returncode == 0
    assert run("not json").returncode == 0
    assert run(json.dumps({"tool_name": "Bash"})).returncode == 0


def test_hook_fails_open_on_an_internal_error(monkeypatch, capsys):
    """Review 2, finding 6: a bug in the hook must not block every Bash call:
    any exception in it allows the call (exit 0) with a note on stderr, never
    exit 1 or 2; unknown arguments do not make argparse exit 2 either."""
    hook = _hook()

    def boom(*a, **k):
        raise IndexError("hook bug")
    monkeypatch.setattr(hook, "violation", boom)
    monkeypatch.setattr(sys, "stdin", __import__("io").StringIO(
        json.dumps({"tool_name": "Bash", "tool_input": {"command": "ls"}})))
    assert hook.main([]) == 0
    assert "hook bug" in capsys.readouterr().err
    script = str(ROOT / "tools/hooks/deny_unscoped_kill.py")
    r = subprocess.run([sys.executable, script, "--unknown"], capture_output=True, text=True,
                       input=json.dumps({"tool_name": "Bash", "tool_input": {"command": "ls"}}))
    assert r.returncode == 0, r.stderr


@pytest.mark.parametrize("command", ["$(" * 25000 + ")" * 25000, "$(" * 25000, "(" * 50000,
                                     "echo " + "$(" * 3000 + "ls" + ")" * 3000,
                                     '"$(echo "$(echo "$(' * 3000, "a" * 200000],
                         ids=["nested", "unclosed", "parens", "deep-closed", "dq-subs", "long-word"])
def test_hook_stays_fast_on_adversarial_input(command):
    """Review 2, finding 6: nested ``$(`` and very long lines are capped
    (depth, size): beyond the cap the conservative word scan decides, so
    the hook answers in well under 100 ms."""
    hook = _hook()
    t0 = time.perf_counter()
    assert hook.violation(command) is None
    assert time.perf_counter() - t0 < 0.1


def test_hook_still_blocks_beyond_its_caps():
    hook = _hook()
    assert hook.violation("echo " + "$(" * 40 + "pkill -f x" + ")" * 40) == PK
    assert hook.violation("x" * 300000 + "; killall java") == KA
    assert hook.violation("echo " + "$(" * 40 + "ls" + ")" * 40) is None


# --------------------------------------------------------------------------- added: mechanisms end to end

_ADMIT_CHILD = """
import json, sys, time
sys.path.insert(0, %r)
from megamek_gym import workstation as ws
unit, cap = ws.admit(int(sys.argv[1]), label=sys.argv[2], cmd=["x"], poll=0.02, log=lambda s: None)
print(json.dumps({"start": time.time()}), flush=True)
time.sleep(float(sys.argv[3]))
print(json.dumps({"end": time.time()}), flush=True)
""" % str(ROOT)


def test_concurrent_admission_never_exceeds_the_budget(reg, monkeypatch):
    """Six real processes ask at the same moment for 1 GB each against a 3 GB
    budget (admission under the registry's flock): at most three jobs run at
    any time, three do run together, and every one is admitted in the end."""
    ws.state_dir()
    env = {k: v for k, v in os.environ.items() if k != ws.JOB_ENV}
    env[ws.BUDGET_ENV] = "3"
    procs = [subprocess.Popen([sys.executable, "-c", _ADMIT_CHILD, str(GB), f"c{i}", "0.6"],
                              env=env, stdout=subprocess.PIPE, text=True) for i in range(6)]
    try:
        spans = []
        for p in procs:
            out, _ = p.communicate(timeout=60)
            assert p.returncode == 0
            a, b = (json.loads(line) for line in out.splitlines())
            spans.append((a["start"], b["end"]))
    finally:
        _reap(*procs)
    peak = max(sum(1 for s, e in spans if s <= t < e) for t, _ in spans)
    assert peak == 3, spans
    assert ws.live_jobs() == [] and not list((reg / "queue").iterdir())


def _fake_java(tmp_path):
    """An executable called ``java`` (comm "java") that only sleeps."""
    bindir = tmp_path / "fakebin"
    bindir.mkdir(exist_ok=True)
    java = bindir / "java"
    if not java.exists():
        os.symlink(shutil.which("sleep"), java)
    return java


def test_java_process_start_takes_a_jvm_slot_and_its_port_lock(reg, tmp_path, monkeypatch):
    """Every JVM passes through `JavaProcess.start()`: with one slot, the
    second JVM waits until the first is stopped; the slot and the port lock
    belong to the JVM (inherited), so they free when it goes."""
    from megamek_gym.java_process import JavaProcess
    import threading
    script = tmp_path / "fakebin2"
    script.mkdir()
    (script / "java").write_text("#!/bin/sh\nexec sleep 30\n")      # takes the JVM's arguments
    (script / "java").chmod(0o755)
    monkeypatch.setenv("PATH", f"{script}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv(ws.SLOTS_ENV, "1")
    monkeypatch.setattr(JavaProcess, "_cached_classpath", "unused.jar")
    (tmp_path / "mm" / "megamek").mkdir(parents=True)

    def jp(port):
        return JavaProcess(str(tmp_path / "mm"), "A", "B", "board", port, 1)
    a, b = jp(31101), jp(31102)
    done = threading.Event()
    try:
        a.start()
        assert [h["port"] for _, h in ws.jvm_slot_holders()] == [31101]
        assert [p for p, _ in ws.port_leases()[1]] == [31101]
        # The starting thread outlives the check: the JVM's PDEATHSIG is tied to it.
        started, done = threading.Event(), threading.Event()
        th = threading.Thread(target=lambda: (b.start(), started.set(), done.wait(30)))
        th.start()
        time.sleep(0.8)
        assert b._process is None and not started.is_set()     # waits for the slot
        a.stop()
        assert started.wait(20)
        assert b.is_alive()
        assert [h["port"] for _, h in ws.jvm_slot_holders()] == [31102]
        assert [p for p, _ in ws.port_leases()[1]] == [31102]
        b.stop()
        assert ws.jvm_slot_holders() == [] and ws.port_leases()[1] == []
    finally:
        done.set()
        for j in (a, b):
            if j._process is not None and j._process.poll() is None:
                j._process.kill()
                j._process.wait()


def test_path_legality_runs_each_jvm_in_a_slot(reg, tmp_path, monkeypatch):
    """Review finding 8: the one direct ``java`` launch outside JavaProcess
    (tools/validation/path_legality.py ``run``) takes a JVM slot per JVM."""
    import importlib.util
    import types
    spec = importlib.util.spec_from_file_location("path_legality_t",
                                                  ROOT / "tools/validation/path_legality.py")
    pl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pl)
    monkeypatch.setattr(pl, "classpath", lambda d: "unused.jar")
    bindir = tmp_path / "bin"
    bindir.mkdir()
    # java -Xmx2g -cp CP CLASS IN OUT: writes its open descriptors' targets to OUT
    (bindir / "java").write_text('#!/bin/sh\nfor f in /proc/$$/fd/*; do readlink "$f"; done > "$6"\n')
    (bindir / "java").chmod(0o755)
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv(ws.SLOTS_ENV, "1")
    (tmp_path / "mm" / "megamek").mkdir(parents=True)
    work = tmp_path / "work"
    work.mkdir()
    for c in range(2):
        (work / f"in_{c}.jsonl").write_text("")
    pl.run(types.SimpleNamespace(megamek_dir=str(tmp_path / "mm"), dir=str(work), jobs=2))
    for c in range(2):
        fds = (work / f"out_{c}.jsonl").read_text()
        assert str(reg / "jvm" / "slot-00") in fds, fds
    assert ws.jvm_slot_holders() == []


def test_status_names_the_jvms_without_a_slot(reg, tmp_path, monkeypatch, capsys):
    """Review finding 8: a JVM started without a slot (the 15-minute fallback,
    or a launch that bypasses the slots) is listed by `ws.py status`; the
    fallback itself says so loudly."""
    java = _fake_java(tmp_path)
    fd = ws.acquire_jvm_slot(port=5)
    slotted = subprocess.Popen([str(java), "30"], pass_fds=(fd,))
    os.close(fd)
    loose = subprocess.Popen([str(java), "30"])
    try:
        st = ws.status()
        pids = [pid for pid, *_ in st["jvms_without_slot"]]
        assert loose.pid in pids and slotted.pid not in pids
        assert "JVMs WITHOUT a slot: 1" in ws.format_status(dict(st, jvms_without_slot=[
            j for j in st["jvms_without_slot"] if j[0] == loose.pid]))
        monkeypatch.setenv(ws.SLOTS_ENV, "1")
        said = []
        assert ws.acquire_jvm_slot(port=6, timeout=0.2, poll=0.05, log=said.append) is None
        assert any("WARNING" in s and "WITHOUT a slot" in s and "ws.py status" in s for s in said)
    finally:
        _reap(slotted, loose)


@needs_scopes
def test_status_counts_the_jvms_of_a_job_and_the_ones_outside(reg, tmp_path):
    java = _fake_java(tmp_path)
    job = _ws(reg, "run", "--mem", "200M", "--label", "jv", "--", str(java), "30")
    loose = subprocess.Popen([str(java), "30"])
    try:
        assert _wait_for(lambda: [j["jvms"] for j in ws.status()["jobs"]] == [1], 30)
        st = ws.status()
        assert loose.pid in [pid for pid, *_ in st["outside"]]
        assert job.pid not in [pid for pid, *_ in st["outside"]]
        text = ws.format_status(st)
        assert "jv " in text and f"pid {loose.pid} java" in text and "OUTSIDE any job" in text
        assert ws.stop("jv") and job.wait(timeout=30) != 0
    finally:
        _reap(job, loose)


_PROBE = """
import os, pytest

def _report(request):
    d = "/sys/fs/cgroup" + open("/proc/self/cgroup").read().split(":", 2)[2].strip()
    cap = open(d + "/memory.max").read().strip() if os.path.exists(d + "/memory.max") else "-"
    print("PROBE", os.environ.get("MEGAMEK_WS_JOB", ""), request.config.getoption("--port"), cap)

@pytest.mark.integration
def test_jvm(request):
    _report(request)

def test_unit(request):
    _report(request)
"""


@needs_scopes
@pytest.mark.parametrize("markexpr, kind, cap, leased", [
    (None, "unitsuite", 2 * GB, False),
    ("integration", "jvmsuite", 8 * GB, True),
    ("not integration", "unitsuite", 2 * GB, False),
])
def test_a_pytest_session_makes_itself_a_job(reg, tmp_path, markexpr, kind, cap, leased):
    """A real pytest session started outside any job re-executes itself in a
    capped scope of its kind; a JVM suite leases a port block (held for the
    session, free after it), anything else keeps 9999."""
    (tmp_path / "test_probe.py").write_text(_PROBE)
    env = {k: v for k, v in os.environ.items()
           if k not in (ws.JOB_ENV, ws.MEM_ENV, "PYTEST_ADDOPTS", "PYTEST_XDIST_WORKER")}
    env["PYTHONPATH"] = str(ROOT)
    res = subprocess.run([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-o", "addopts=",
                          "-s", "-q", *(["-m", markexpr] if markexpr else []), "test_probe.py"],
                         cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120)
    out = res.stdout + res.stderr
    assert res.returncode == 0, out
    probes = [line.split()[1:] for line in out.splitlines() if line.startswith("PROBE")]
    assert probes, out
    for unit, port, mem_max in probes:
        assert unit.startswith("megamek-") and f"-{kind}-" in unit, out
        assert abs(int(mem_max) - cap) < 4096
        if leased:
            assert ws.PORT_LO <= int(port) < ws.PORT_HI
        else:
            assert int(port) == 9999
    assert ws.live_jobs() == [] and ws.port_leases() == ([], [])


def test_jvm_suite_detection_reads_the_marker_expression():
    from megamek_gym import pytest_plugin as plugin
    for expr, jvm in [("validation", True), ("integration or validation", True),
                      ("stochastic and not slow", True), ("integration and not validation", True),
                      ("not integration", False), ("not validation and not integration", False),
                      ("", False), ("exhaustive", False)]:
        assert plugin._is_jvm_suite(_Config(markexpr=expr)) is jvm, expr
