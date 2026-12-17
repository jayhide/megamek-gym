"""Workstation job coordination: memory-capped jobs, JVM slots, port blocks.

Several agents share one workstation. Each heavy job (a test suite, a training
queue, an eval, a rollout tool) runs in its own systemd user scope with a hard
memory cap, no swap and whole-group kill, inside one slice; a job is admitted
only while the caps of the live jobs plus its own fit the budget, and waits
otherwise. systemd is the registry: a job is live while its cgroup exists, so
nothing goes stale after a crash. JVMs take one of a fixed number of
machine-wide ``flock`` slots and a per-port lock, both held through an
inherited descriptor for the JVM's life; test sessions lease a block of ports
the same way. Design and measurements: ``docs/workstation-resource-plan.md``.

Standard library only; ``ws.py`` (the command line, and the supervisor
`ensure_job` re-executes through) loads it by path, so the supervisor of a job
never imports torch or the package. Everything here is a no-op with ``MEGAMEK_WS=off``, in CI and in a
container; where systemd user scopes are unavailable a job runs unconfined
after a bounded wait for free memory, with a warning.

Environment:

- ``MEGAMEK_WS=off``: no job scopes, no JVM slots, no port locks.
- ``MEGAMEK_WS_LABEL``: who the job belongs to (a task id), for `status` / `stop`.
- ``MEGAMEK_WS_MEM``: memory cap of the next self-wrapping job (``12G``).
- ``MEGAMEK_WS_BUDGET_GB``: sum of the caps allowed at once (default: RAM - 6 GB).
- ``MEGAMEK_WS_JVM_SLOTS``: JVMs at once on the machine (default 12).
- ``MEGAMEK_WS_JVM_WAIT``: seconds a JVM waits for a slot before it starts
  without one, with a warning (default 900).
- ``MEGAMEK_WS_ADMIT_WAIT``: seconds a job waits for admission before it
  gives up with exit 75 and a message (default 600; ``ws.py run --wait``).
- ``MEGAMEK_WS_MIN_AVAIL``: MemAvailable below which a job is not started
  (default ``3G``; the tests set ``0`` so that they never depend on what the
  machine has free).
- ``MEGAMEK_WS_DIR`` / ``MEGAMEK_WS_SLICE``: the lock / registry directory and the
  slice of a private instance (tests; never the machine's own).
- ``MEGAMEK_WS_JOB``: set inside a job (the scope's unit name); `ensure_job`
  does nothing there, so nested processes are not wrapped twice. A process in a
  job's scope counts as inside also without it (`inside_job`: a child started
  with a cleaned environment).
"""
from __future__ import annotations

import fcntl
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time

OFF_ENV = "MEGAMEK_WS"
LABEL_ENV = "MEGAMEK_WS_LABEL"
MEM_ENV = "MEGAMEK_WS_MEM"
BUDGET_ENV = "MEGAMEK_WS_BUDGET_GB"
SLOTS_ENV = "MEGAMEK_WS_JVM_SLOTS"
JVM_WAIT_ENV = "MEGAMEK_WS_JVM_WAIT"
DIR_ENV = "MEGAMEK_WS_DIR"
JOB_ENV = "MEGAMEK_WS_JOB"
SLICE_ENV = "MEGAMEK_WS_SLICE"
MIN_AVAIL_ENV = "MEGAMEK_WS_MIN_AVAIL"
ADMIT_WAIT_ENV = "MEGAMEK_WS_ADMIT_WAIT"

GB = 1024 ** 3
SLICE = "megamek.slice"


def slice_name(env=None):
    env = os.environ if env is None else env
    return env.get(SLICE_ENV) or SLICE

#: RAM left to everything that is not a job (Claude Code sessions, timers, other services).
RESERVE_BYTES = 6 * GB
#: A job is not started while less than this is available, whatever the caps say
#: (memory used outside the system); bounded by `MEMAVAIL_WAIT`.
MEMAVAIL_FLOOR = 3 * GB
MEMAVAIL_WAIT = 600.0
JVM_SLOTS = 12
JVM_WAIT = 900.0
#: Automatic port blocks: below Linux's ephemeral range (32768+), above the hand-given 9999.
PORT_LO, PORT_HI, PORT_BLOCK = 20000, 32600, 200
POLL = 2.0
#: How long a job waits for admission before it gives up (exit `EX_TEMPFAIL`).
ADMIT_WAIT = 600.0
#: An older request that has waited this long reserves the room: nothing younger starts before it.
#: Only a request whose own wait bound is at most `ADMIT_WAIT` (an interactive
#: one) reserves, and only until it has waited `ADMIT_WAIT`: a lane's long wait
#: (`LANE_ADMIT_WAIT`) never holds the room (`_blocker`).
RESERVE_AFTER = 180.0
#: The admission bound of a training queue's lanes: a detached queue has nobody
#: waiting at a terminal, so its lanes wait long; one that gives up fails its
#: run (exit 75), which `train_queue.py --resume` retries.
LANE_ADMIT_WAIT = 4 * 3600.0
EX_TEMPFAIL = 75


def memavail_floor(env=None):
    """`MEMAVAIL_FLOOR`, or ``MEGAMEK_WS_MIN_AVAIL`` when set (a size; ``0`` turns the check off)."""
    env = os.environ if env is None else env
    if env.get(MIN_AVAIL_ENV):
        try:
            return parse_size(env[MIN_AVAIL_ENV])
        except ValueError:
            _warn(f"{MIN_AVAIL_ENV}={env[MIN_AVAIL_ENV]!r} is not a size; using the default")
    return MEMAVAIL_FLOOR
REPORT_EVERY = 30.0

#: Default caps by kind of job (docs/workstation-resource-plan.md "Measurements").
KIND_MEM = {
    "jvm-suite": 8 * GB,     # pytest -m integration / validation / stochastic: session + its JVM pool
    "train": 8 * GB,         # per lane (train_queue.py multiplies by --parallel)
    "eval": 2 * GB,
    "tool": 2 * GB,          # 1 GB + 0.7 GB per worker when the worker count is known
    "job": 4 * GB,           # `ws.py run` without --mem
}
#: A Java-backend eval: the policy process (2 GB, as a sim eval) plus its JVM
#: (-Xmx512m heap, about 1 GB resident with metaspace and threads) and headroom.
EVAL_JAVA_MEM = 4 * GB
UNIT_BASE, UNIT_PER_WORKER = int(0.6 * GB), int(1.4 * GB)
TOOL_BASE, TOOL_PER_WORKER = 1 * GB, int(0.7 * GB)


def _warn(msg):
    print(f"[ws] {msg}", file=sys.stderr, flush=True)


# --------------------------------------------------------------------------- basics

def enabled(env=None):
    """False with ``MEGAMEK_WS=off``, in CI and in a container."""
    env = os.environ if env is None else env
    if env.get(OFF_ENV, "").lower() in ("off", "0", "false", "no"):
        return False
    if env.get(DIR_ENV):
        return True          # a test's private registry
    if env.get("CI") or env.get("GITHUB_ACTIONS"):
        return False
    return not os.path.exists("/.dockerenv")


def state_dir(env=None):
    env = os.environ if env is None else env
    d = env.get(DIR_ENV)
    if not d:
        run = env.get("XDG_RUNTIME_DIR")
        d = os.path.join(run, "megamek-ws") if run and os.path.isdir(run) \
            else f"/tmp/megamek-ws-{os.getuid()}"
    for sub in ("jvm", "ports", "jobs", "queue"):
        os.makedirs(os.path.join(d, sub), mode=0o700, exist_ok=True)
    return d


def parse_size(text):
    """``8G`` / ``512M`` / ``1.5g`` / a plain byte count -> bytes."""
    m = re.fullmatch(r"\s*([0-9]*\.?[0-9]+)\s*([kKmMgGtT]?)[iI]?[bB]?\s*", str(text))
    if not m:
        raise ValueError(f"not a size: {text!r}")
    mult = {"": 1, "k": 1024, "m": 1024 ** 2, "g": GB, "t": 1024 ** 4}[m.group(2).lower()]
    return int(float(m.group(1)) * mult)


def fmt_size(n):
    return f"{n / GB:.1f}G"


def meminfo():
    out = {}
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                k, _, v = line.partition(":")
                out[k] = int(v.split()[0]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return out


def budget_bytes(env=None):
    env = os.environ if env is None else env
    if env.get(BUDGET_ENV):
        try:
            return int(float(env[BUDGET_ENV]) * GB)
        except ValueError:
            _warn(f"{BUDGET_ENV}={env[BUDGET_ENV]!r} is not a number; using the default")
    total = meminfo().get("MemTotal", 16 * GB)
    return max(2 * GB, total - RESERVE_BYTES)


def _proc_start(pid):
    """A live process's start time (clock ticks since boot): with the pid, an
    identity. None for a process that is gone or a zombie."""
    try:
        with open(f"/proc/{pid}/stat") as f:
            fields = f.read().rsplit(")", 1)[1].split()
        return None if fields[0] == "Z" else int(fields[19])    # a zombie is not alive
    except (OSError, ValueError, IndexError):
        return None


def _try_lock(path):
    """An exclusive ``flock`` on *path* without waiting: the open descriptor, or None."""
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        os.close(fd)
        return None
    return fd


def _note(fd, **info):
    """Write who holds a lock into its file (for `status`)."""
    try:
        os.ftruncate(fd, 0)
        os.pwrite(fd, json.dumps(info).encode(), 0)
    except OSError:
        pass


def _read_note(path):
    try:
        with open(path) as f:
            return json.loads(f.read() or "{}")
    except (OSError, ValueError):
        return {}


def _holder():
    return {"pid": os.getpid(), "job": os.environ.get(JOB_ENV, ""),
            "label": os.environ.get(LABEL_ENV, "")}


def in_job_scope(env=None):
    """True when this process runs in a job scope of this registry's slice:
    its cgroup path names the slice (a job's processes and everything they
    start stay there, whatever environment they were given)."""
    try:
        with open("/proc/self/cgroup") as f:
            text = f.read()
    except OSError:
        return False
    return f"/{slice_name(env)}/" in text


def inside_job(env=None):
    """True inside a job: ``MEGAMEK_WS_JOB`` set, or the process in a job's
    scope (`in_job_scope`). A process inside a job never opens a job of its
    own: it is already counted and capped, and a nested request would wait for
    admission behind its own parent (a test's ``eval.py`` subprocess, started
    with the ``MEGAMEK_*`` variables stripped, waited behind the suite)."""
    env = os.environ if env is None else env
    return bool(env.get(JOB_ENV)) or in_job_scope(env)


# --------------------------------------------------------------------------- JVM slots

def jvm_slots(env=None):
    env = os.environ if env is None else env
    try:
        return max(1, int(env.get(SLOTS_ENV, JVM_SLOTS)))
    except ValueError:
        return JVM_SLOTS


def jvm_slot_holders():
    """[(slot, note)] of the slots held now."""
    d = os.path.join(state_dir(), "jvm")
    out = []
    for name in sorted(os.listdir(d)):
        path = os.path.join(d, name)
        fd = _try_lock(path)
        if fd is None:
            out.append((name, _read_note(path)))
        else:
            os.close(fd)
    return out


def acquire_jvm_slot(port=None, timeout=None, poll=0.5, log=_warn):
    """One of the machine's JVM slots as an open, locked descriptor (pass it to
    the JVM with ``pass_fds`` and close your copy: the kernel frees the slot when
    the last holder exits, however it died). Waits while all slots are taken,
    saying who holds them; after *timeout* seconds returns None (the caller
    starts the JVM anyway: a deadlock between two multi-JVM jobs must not hang
    them forever). None at once when the system is off."""
    if not enabled():
        return None
    if timeout is None:
        try:
            timeout = float(os.environ.get(JVM_WAIT_ENV, JVM_WAIT))
        except ValueError:
            timeout = JVM_WAIT
    d = os.path.join(state_dir(), "jvm")
    n = jvm_slots()
    t0 = time.monotonic()
    said = None
    while True:
        for i in range(n):
            fd = _try_lock(os.path.join(d, f"slot-{i:02d}"))
            if fd is not None:
                _note(fd, port=port, t=time.time(), **_holder())
                if said is not None:
                    log(f"JVM slot free after {time.monotonic() - t0:.0f}s (port {port})")
                return fd
        waited = time.monotonic() - t0
        if waited >= timeout:
            who = sorted({(h.get("label") or h.get("job") or f"pid {h.get('pid')}")
                          for _, h in jvm_slot_holders()})
            log("WARNING " + "=" * 64)
            log(f"WARNING: no JVM slot after {waited:.0f}s ({n} slots, held by "
                f"{', '.join(who) or '?'}; {JVM_WAIT_ENV}): starting the JVM on port {port} "
                f"WITHOUT a slot, beyond the machine's JVM limit. `ws.py status` lists such JVMs.")
            log("WARNING " + "=" * 64)
            return None
        if said is None or waited - said >= REPORT_EVERY:
            said = waited
            who = sorted({(h.get("label") or h.get("job") or f"pid {h.get('pid')}")
                          for _, h in jvm_slot_holders()})
            log(f"all {n} JVM slots are taken (by {', '.join(who) or '?'}); the JVM for port "
                f"{port} waits ({waited:.0f}s)")
        time.sleep(poll)


# --------------------------------------------------------------------------- ports

def _port_path(port):
    return os.path.join(state_dir(), "ports", f"port-{port}")


def _block_path(base):
    return os.path.join(state_dir(), "ports", f"block-{base}")


def lock_port(port, wait=2.0):
    """The lock of one TCP port as an open descriptor for the JVM to inherit, or
    None when the system is off or a live process still holds the port's lock
    (the caller starts anyway and the bind decides, as before)."""
    if not enabled():
        return None
    t0 = time.monotonic()
    while True:
        fd = _try_lock(_port_path(port))
        if fd is not None:
            _note(fd, port=port, t=time.time(), **_holder())
            return fd
        if time.monotonic() - t0 >= wait:
            h = _read_note(_port_path(port))
            _warn(f"port {port} is still locked by a live process (pid {h.get('pid')}, "
                  f"job {h.get('job') or '-'}): a leftover JVM? Starting anyway")
            return None
        time.sleep(0.1)


def _block_free(base, span, port_files):
    for p in port_files:
        if base <= p < base + span:
            fd = _try_lock(_port_path(p))
            if fd is None:
                return False
            os.close(fd)
    return True


def listening_ports():
    """TCP ports any process of the machine listens on (/proc/net/tcp*, state 0A)."""
    ports = set()
    for path in ("/proc/net/tcp", "/proc/net/tcp6"):
        try:
            with open(path) as f:
                rows = f.read().splitlines()[1:]
        except OSError:
            continue
        for row in rows:
            cols = row.split()
            if len(cols) > 3 and cols[3] == "0A":
                ports.add(int(cols[1].rsplit(":", 1)[1], 16))
    return ports


_LEASED = []   # descriptors of the blocks this process leased: open for its life


def lease_port_blocks(n=1, lo=PORT_LO, hi=PORT_HI, block=PORT_BLOCK):
    """The base port of *n* free contiguous blocks of *block* ports, locked for
    the life of this process, or None (system off, or nothing free). A block is
    free when nobody holds its lock and no port inside it is locked by a live
    JVM: a run killed with its JVMs left behind keeps its block busy, so the
    rerun gets another one instead of a bind error. A block with a port some
    program outside this system listens on (a local service) is passed over."""
    if not enabled():
        return None
    n = max(1, n)
    pdir = os.path.join(state_dir(), "ports")
    port_files = []
    for name in os.listdir(pdir):
        if name.startswith("port-") and name[5:].isdigit():
            port_files.append(int(name[5:]))
    foreign = {p // block for p in listening_ports()}
    bases = [b for b in range(lo, hi - block * n + 1, block)
             if not any(p // block in foreign for p in range(b, b + block * n, block))]
    # start at a pid-dependent block so that concurrent sessions rarely contend
    start = os.getpid() % len(bases) if bases else 0
    for base in bases[start:] + bases[:start]:
        fds = []
        for i in range(n):
            b = base + i * block
            fd = _try_lock(_block_path(b))
            if fd is None or not _block_free(b, block, port_files):
                if fd is not None:
                    os.close(fd)
                for f in fds:
                    os.close(f)
                fds = None
                break
            _note(fd, base=b, t=time.time(), **_holder())
            fds.append(fd)
        if fds:
            _LEASED.extend(fds)
            return base
    return None


def port_leases():
    """[(base, note)] of the blocks leased now and [(port, note)] of the ports locked now."""
    pdir = os.path.join(state_dir(), "ports")
    blocks, ports = [], []
    for name in sorted(os.listdir(pdir)):
        kind, _, num = name.partition("-")
        if not num.isdigit():
            continue
        path = os.path.join(pdir, name)
        fd = _try_lock(path)
        if fd is not None:
            os.close(fd)
            continue
        (blocks if kind == "block" else ports).append((int(num), _read_note(path)))
    return blocks, ports


# --------------------------------------------------------------------------- job registry

def _user_cgroup_root():
    uid = os.getuid()
    return f"/sys/fs/cgroup/user.slice/user-{uid}.slice/user@{uid}.service"


def job_cgroup(unit):
    return os.path.join(_user_cgroup_root(), slice_name(), unit)


def _cg_int(cg, name, default=0):
    try:
        with open(os.path.join(cg, name)) as f:
            v = f.read().strip()
        return default if v == "max" else int(v)
    except (OSError, ValueError):
        return default


def _cg_pids(cg):
    try:
        with open(os.path.join(cg, "cgroup.procs")) as f:
            return [int(x) for x in f.read().split()]
    except (OSError, ValueError):
        return []


def _cg_oom_kills(cg):
    try:
        with open(os.path.join(cg, "memory.events")) as f:
            for line in f:
                if line.startswith("oom_kill "):
                    return int(line.split()[1])
    except (OSError, ValueError, IndexError):
        pass
    return 0


def _kernel_oom(unit, since):
    """True when the kernel log since *since* (epoch seconds) names an OOM kill
    in the unit's cgroup: for a job that died before its counters were read."""
    try:
        r = subprocess.run(["journalctl", "-k", "--no-pager", "-o", "cat",
                            "--since", f"@{int(since) - 1}"],
                           capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return False
    return any("oom_memcg=" in line and unit in line for line in r.stdout.splitlines())


def _job_live(job):
    if _cg_pids(job_cgroup(job["unit"])):
        return True      # processes in its scope (they may outlive the supervisor: --detach)
    pid = job.get("pid")
    return bool(pid) and _proc_start(pid) == job.get("start")


def live_jobs(clean=True):
    """The registered jobs that are still alive (processes in their scope, or
    a supervisor that is still running), oldest first. Dead entries are removed."""
    jdir = os.path.join(state_dir(), "jobs")
    out = []
    for name in os.listdir(jdir):
        path = os.path.join(jdir, name)
        job = _read_note(path)
        if not job.get("unit"):
            continue
        if _job_live(job):
            out.append(job)
        elif clean:
            try:
                os.unlink(path)
            except OSError:
                pass
    return sorted(out, key=lambda j: j.get("t", 0))


def _live_tickets():
    qdir = os.path.join(state_dir(), "queue")
    out = []
    for name in sorted(os.listdir(qdir)):
        path = os.path.join(qdir, name)
        t = _read_note(path)
        if t.get("pid") and _proc_start(t["pid"]) == t.get("start"):
            out.append((name, t))
        else:
            try:
                os.unlink(path)
            except OSError:
                pass
    return out


def _unit_name(label, kind):
    safe = re.sub(r"[^a-zA-Z0-9]+", "", label or "") or "nolabel"
    return f"megamek-{safe[:24]}-{re.sub(r'[^a-z0-9]+', '', kind)}-{os.getpid()}.scope"


class AdmissionTimeout(RuntimeError):
    """A job was not admitted within its wait bound; the message says who holds the budget."""


def admit_wait(env=None, default=ADMIT_WAIT):
    """``MEGAMEK_WS_ADMIT_WAIT`` in seconds, *default* when unset or not a number (with a warning)."""
    env = os.environ if env is None else env
    if not env.get(ADMIT_WAIT_ENV):
        return default
    try:
        return float(env[ADMIT_WAIT_ENV])
    except ValueError:
        _warn(f"{ADMIT_WAIT_ENV}={env[ADMIT_WAIT_ENV]!r} is not a number of seconds; "
              f"using {default:.0f}")
        return default


def _holders(jobs):
    return ", ".join(f"{j.get('label') or 'nolabel'}/{j.get('kind')} {fmt_size(j.get('cap', 0))}"
                     for j in jobs) or "nothing"


def _blocker(cap, mine, tickets, used, budget, now):
    """Why the request *mine* (a ticket name) with *cap* may not start now, or None.

    The rule: a request starts when its cap fits beside the live jobs' caps,
    unless an older waiting request also fits now (it goes first, at its next
    poll) or an older one with the interactive bound (its own wait at most
    `ADMIT_WAIT`) has waited `RESERVE_AFTER` (it holds the room: until it
    starts or gives up, nothing younger does, so the jobs that end make room
    for it instead of being refilled). A request with a longer bound (a
    training lane, `LANE_ADMIT_WAIT`) never reserves: it takes room when room
    is free; and a reservation lapses once its holder has waited `ADMIT_WAIT`,
    so none outlives the interactive bound. A young head that cannot start (a
    large request, a clamped one that needs an empty machine) holds nothing up."""
    if used + cap > budget:
        return f"budget {fmt_size(budget)}, in use {fmt_size(used)}"
    for name, t in tickets:
        if name >= mine:
            break
        who = t.get("label") or f"pid {t.get('pid')}"
        ocap = min(t.get("cap", 0), budget)
        if used + ocap <= budget:
            return f"the older request {who} goes first"
        age = now - t.get("t", now)
        if t.get("wait", ADMIT_WAIT) <= ADMIT_WAIT and RESERVE_AFTER <= age <= ADMIT_WAIT:
            return (f"the room is reserved for {who} ({fmt_size(ocap)}, waiting "
                    f"{age:.0f}s)")
    return None


def admit(cap, label="", kind="job", cmd=(), poll=POLL, log=_warn, memavail_wait=MEMAVAIL_WAIT,
          wait=None):
    """Wait until the request may start (`_blocker`: it fits the budget beside
    the live jobs, nothing older goes first or holds a reservation, and
    MemAvailable is above the floor), then register the job and return
    ``(unit, cap)``. Says at once and every `REPORT_EVERY` seconds why it
    waits and who holds the budget; after *wait* seconds (default
    `admit_wait`) raises `AdmissionTimeout`. A *cap* above the whole budget is
    clamped to it (with a warning): such a job starts on an empty machine."""
    wait = admit_wait() if wait is None else wait
    budget = budget_bytes()
    if cap > budget:
        log(f"requested cap {fmt_size(cap)} exceeds the budget {fmt_size(budget)}; clamped "
            f"(it starts only on an empty machine)")
        cap = budget
    d = state_dir()
    me = {"pid": os.getpid(), "start": _proc_start(os.getpid()), "cap": cap,
          "label": label, "kind": kind, "t": time.time(), "wait": wait}
    mine = f"{time.time_ns():020d}-{os.getpid()}"
    ticket = os.path.join(d, "queue", mine)
    with open(ticket, "w") as f:
        json.dump(me, f)
    unit = _unit_name(label, kind)
    t0 = time.monotonic()
    said = None
    try:
        while True:
            lock = os.open(os.path.join(d, "admit.lock"), os.O_RDWR | os.O_CREAT, 0o600)
            try:
                fcntl.flock(lock, fcntl.LOCK_EX)
                jobs = live_jobs()
                tickets = _live_tickets()
                used = sum(j.get("cap", 0) for j in jobs)
                waited = time.monotonic() - t0
                why = _blocker(cap, mine, tickets, used, budget, time.time())
                floor = memavail_floor()
                avail = meminfo().get("MemAvailable", floor) if floor else floor
                if why is None and avail < floor and waited < memavail_wait:
                    why = f"low MemAvailable {fmt_size(avail)}"
                if why is None:
                    if avail < floor:
                        log(f"only {fmt_size(avail)} available after {waited:.0f}s; starting anyway")
                    job = dict(me, unit=unit, cwd=os.getcwd(),
                               cmd=" ".join([os.path.basename(cmd[0]), *cmd[1:]] if cmd else [])[:300])
                    with open(os.path.join(d, "jobs", unit + ".json"), "w") as f:
                        json.dump(job, f)
                    if said is not None:
                        log(f"admitted after {waited:.0f}s")
                    return unit, cap
            finally:
                os.close(lock)
            state = (f"{why}; held by: {_holders(jobs)}; waiting: "
                     f"{', '.join(t.get('label') or 'pid ' + str(t.get('pid')) for _, t in tickets)}")
            if waited >= wait:
                raise AdmissionTimeout(
                    f"gave up after {waited:.0f}s waiting to start a {fmt_size(cap)} {kind} job: {state}. "
                    f"Nothing ran. Retry later, see `ws.py status`, or wait longer with "
                    f"{ADMIT_WAIT_ENV}=<seconds> / `ws.py run --wait`.")
            if said is None or waited - said >= REPORT_EVERY:
                said = waited
                log(f"waiting to start a {fmt_size(cap)} {kind} job: {state}; waited {waited:.0f}s "
                    f"of at most {wait:.0f}s (`ws.py status` shows the jobs)")
            time.sleep(poll)
    finally:
        try:
            os.unlink(ticket)
        except OSError:
            pass


# --------------------------------------------------------------------------- running a job

_SCOPE_OK = None


def scope_available():
    """True when ``systemd-run --user --scope`` works here (probed once)."""
    global _SCOPE_OK
    if _SCOPE_OK is None:
        _SCOPE_OK = False
        if shutil.which("systemd-run") and shutil.which("systemctl"):
            try:
                r = subprocess.run(["systemd-run", "--user", "--scope", "--quiet", "true"],
                                   capture_output=True, timeout=20)
                _SCOPE_OK = r.returncode == 0
            except (OSError, subprocess.SubprocessError):
                pass
    return _SCOPE_OK


def _pdeathsig():
    try:
        import ctypes
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGTERM)
    except Exception:   # noqa: BLE001 -- best effort, in the child before exec
        pass


def _foreground_tty():
    """The terminal descriptor when this process runs in its terminal's
    foreground (a job started from a shell), else None."""
    for f in (sys.stdin, sys.stdout, sys.stderr):
        try:
            fd = f.fileno()
            if os.isatty(fd) and os.tcgetpgrp(fd) == os.getpgrp():
                return fd
        except (OSError, ValueError, AttributeError):
            continue
    return None


def _give_tty(fd, pgid):
    """Make *pgid* the terminal's foreground group (as a shell does: SIGTTOU ignored meanwhile)."""
    old = signal.signal(signal.SIGTTOU, signal.SIG_IGN)
    try:
        os.tcsetpgrp(fd, pgid)
    except OSError:
        pass
    finally:
        signal.signal(signal.SIGTTOU, old)


def _job_child_setup(tty):
    """In the job's process before exec. At a terminal (the supervisor in its
    foreground, *tty*): a process group of its own, made the terminal's
    foreground, so the terminal's signals (Ctrl-C, Ctrl-Z) reach the command
    once and anything sent to the supervisor is forwarded. Without a terminal
    the job stays in the supervisor's group, so a SIGKILL of that group (a
    harness's tool timeout) kills the whole job and its scope empties; a
    signal to the supervisor's pid alone is forwarded once to the command."""
    def setup():
        if tty is not None:
            os.setpgid(0, 0)
            _give_tty(tty, os.getpgrp())
        _pdeathsig()
    return setup


# In the scope, before the command: whole-group kill on an overrun (only in the
# job's own scope, never a cgroup this shell happens to be in), then the mark
# that tells the supervisor the scope started (`STARTED_ENV`).
_SHIM = ('d=/sys/fs/cgroup$(cut -d: -f3- /proc/self/cgroup); u=$1; shift; '
         'case "$d" in */"$u") echo 1 > "$d/memory.oom.group" 2>/dev/null;; esac; '
         '[ -n "$MEGAMEK_WS_STARTED" ] && : > "$MEGAMEK_WS_STARTED"; unset MEGAMEK_WS_STARTED; '
         'exec "$@"')
STARTED_ENV = "MEGAMEK_WS_STARTED"


def scope_argv(unit, cap, cmd):
    return ["systemd-run", "--user", "--scope", "--quiet", "--collect", "--unit", unit,
            "--description", f"megamek workstation job: {' '.join(cmd)[:120]}",
            "--slice", slice_name(), "-p", f"MemoryMax={cap}", "-p", "MemorySwapMax=0", "--",
            "/bin/sh", "-c", _SHIM, "sh", unit, *cmd]


def _degraded_wait(cap, log=_warn):
    """No scopes here: wait (bounded) until the cap's worth of memory is available."""
    need = min(cap, budget_bytes()) // 2 + memavail_floor()
    t0 = time.monotonic()
    said = False
    while meminfo().get("MemAvailable", need) < need and time.monotonic() - t0 < MEMAVAIL_WAIT:
        if not said:
            said = True
            log(f"waiting for {fmt_size(need)} of available memory (up to {MEMAVAIL_WAIT:.0f}s)")
        time.sleep(POLL)


def _supervise(argv, env, cg=None, signals=(signal.SIGTERM, signal.SIGINT, signal.SIGHUP)):
    """Run *argv* and wait for it (in a process group of its own at a
    terminal, `_job_child_setup`); ``(status, peak, oom kills)``, the last two
    read from the job's cgroup *cg*. Signals to the supervisor are forwarded
    to the job once (its group at a terminal, the command otherwise); at a terminal the
    job is the foreground (`_job_child_setup`), and a job stopped there
    (Ctrl-Z) stops the supervisor too, so the shell's job control works.
    Without a terminal a stopped job does not stop the supervisor."""
    tty = _foreground_tty()
    child = subprocess.Popen(argv, env=env, preexec_fn=_job_child_setup(tty))
    if tty is not None:
        _give_tty(tty, child.pid)

    def forward(signum, _frame):
        try:
            if tty is not None:
                os.killpg(child.pid, signum)       # the job's own group
            else:
                os.kill(child.pid, signum)         # it shares ours: the command alone
        except OSError:
            pass
    old = {s: signal.signal(s, forward) for s in signals}
    peak = kills = 0
    try:
        while True:
            try:
                pid, status = os.waitpid(child.pid, os.WNOHANG | os.WUNTRACED)
            except ChildProcessError:
                pid, status = child.pid, 0
            if pid and os.WIFSTOPPED(status):
                # Only at a terminal whose foreground we are (Ctrl-Z): stop with
                # the job so the shell's `fg` continues both. Without one nobody
                # would continue us (a `kill -STOP` / `-CONT` of the job): keep
                # waiting, the job's own SIGCONT resumes it.
                if tty is not None:
                    _give_tty(tty, os.getpgrp())
                    os.kill(os.getpid(), signal.SIGSTOP)        # `fg` continues us here
                    _give_tty(tty, child.pid)
                    try:
                        os.killpg(child.pid, signal.SIGCONT)
                    except OSError:
                        pass
                continue
            if cg:
                peak = max(peak, _cg_int(cg, "memory.peak"))
                kills = max(kills, _cg_oom_kills(cg))
            if pid:
                child.returncode = os.waitstatus_to_exitcode(status)
                return child.returncode, peak, kills
            time.sleep(0.2)
    finally:
        if tty is not None:
            _give_tty(tty, os.getpgrp())
        for s, h in old.items():
            signal.signal(s, h)


def run_job(cmd, cap=None, label=None, kind="job", wait=None):
    """Run *cmd* as a job and return its exit status. With the system off the
    command simply replaces this process. Not admitted within *wait* seconds
    (`admit_wait`): nothing runs, a message says why, status `EX_TEMPFAIL`."""
    cmd = list(cmd)
    env = dict(os.environ)
    if not enabled() or inside_job(env):
        os.execvpe(cmd[0], cmd, env)
    label = label if label is not None else env.get(LABEL_ENV, "")
    cap = cap or KIND_MEM.get(kind, KIND_MEM["job"])
    if not scope_available():
        _warn("systemd user scopes are not available here: this job runs WITHOUT a memory cap")
        _degraded_wait(cap)
        env[JOB_ENV] = "unconfined"
        os.execvpe(cmd[0], cmd, env)
    try:
        unit, cap = admit(cap, label=label, kind=kind, cmd=cmd, wait=wait)
    except AdmissionTimeout as exc:
        _warn(str(exc))
        return EX_TEMPFAIL
    env[JOB_ENV] = unit
    if label:
        env[LABEL_ENV] = label
    jobs = os.path.join(state_dir(), "jobs")
    started = os.path.join(jobs, unit + ".started")
    env[STARTED_ENV] = started
    # The slice's own cap is the backstop behind admission. Never below the
    # machine default: a lowered MEGAMEK_WS_BUDGET_GB in one shell must not
    # shrink the slice under the jobs already running in it.
    slice_cap = max(budget_bytes(), budget_bytes(env={}))
    subprocess.run(["systemctl", "--user", "set-property", "--runtime", slice_name(),
                    f"MemoryMax={slice_cap}", "MemorySwapMax=0"],
                   capture_output=True, timeout=20, check=False)
    t_start = time.time()
    cg = job_cgroup(unit)
    try:
        rc, peak, kills = _supervise(scope_argv(unit, cap, cmd), env, cg=cg)
        scoped = os.path.exists(started)
        if not scoped and rc > 0:
            # systemd refused the scope (the shim never ran, so neither did the
            # command; a signal instead means the job was stopped): run it anyway, without a cap but still counted, since
            # this job's record stays while this supervisor lives.
            _warn("=" * 72)
            _warn(f"systemd-run could not start the scope {unit} (exit {rc}; its message is "
                  f"above): this job runs WITHOUT a memory cap, still counted as "
                  f"{fmt_size(cap)} in the budget")
            _warn("=" * 72)
            env.pop(STARTED_ENV, None)
            rc, peak, kills = _supervise(cmd, env)
    finally:
        try:
            os.unlink(started)
        except OSError:
            pass
    if scoped and not kills and rc in (-9, 137):
        kills = _kernel_oom(unit, t_start)
    if kills:
        _warn(f"job {unit} was KILLED for memory: cap {fmt_size(cap)}, peak "
              f"{fmt_size(peak) if peak else 'not read'}. "
              f"Only this job was killed. Rerun with fewer workers, or a larger cap "
              f"({MEM_ENV}={fmt_size(cap * 3 // 2)} or `ws.py run --mem`).")
    if not _cg_pids(cg):
        try:
            os.unlink(os.path.join(jobs, unit + ".json"))
        except OSError:
            pass
    return 128 - rc if rc < 0 else rc


def workers_from_argv(argv, default=1, flags=("--workers", "--jobs", "--lanes", "--sim-workers",
                                              "--parallel")):
    """The largest worker count named on a command line (``--workers 6`` or
    ``--workers=6``), *default* when none is."""
    best = None
    for i, a in enumerate(argv):
        for f in flags:
            val = None
            if a == f and i + 1 < len(argv):
                val = argv[i + 1]
            elif a.startswith(f + "="):
                val = a.split("=", 1)[1]
            if val is not None and val.isdigit():
                best = max(best or 0, int(val))
    return best if best is not None else default


def kind_cap(kind, workers=None, base_gb=None, per_worker_gb=None):
    """The default cap of a job kind (bytes). *base_gb* / *per_worker_gb*: a
    tool's own sizing (its fixed part and what each of its workers costs)."""
    if base_gb is not None or per_worker_gb is not None:
        return int(((base_gb or 0) + (per_worker_gb or 0) * max(1, workers or 1)) * GB)
    if kind == "unit-suite":
        return max(2 * GB, UNIT_BASE + UNIT_PER_WORKER * max(1, workers or 1))
    if kind == "tool" and workers:
        return TOOL_BASE + TOOL_PER_WORKER * workers
    if kind == "train":
        return KIND_MEM["train"] * max(1, workers or 1)
    return KIND_MEM.get(kind, KIND_MEM["job"])


#: Flags and subcommands of commands that do no heavy work: never a job.
LIGHT_FLAGS = ("-h", "--help", "--version", "--dry-run")
LIGHT_SUBCOMMANDS = ("report", "status", "list", "show")


def light_command(args, subcommand=True):
    """True for a command line (without the program) that does no heavy work:
    help, a version, a dry run, or a report / status / list / show subcommand."""
    if any(a in LIGHT_FLAGS for a in args):
        return True
    return subcommand and bool(args) and args[0] in LIGHT_SUBCOMMANDS


def _argv_value(args, flag):
    for i, a in enumerate(args):
        if a == flag and i + 1 < len(args):
            return args[i + 1]
        if a.startswith(flag + "="):
            return a.split("=", 1)[1]
    return None


def _yaml_backend(path):
    try:
        with open(path) as f:
            for line in f:
                m = re.match(r"""backend:\s*['"]?(\w+)""", line)
                if m:
                    return m.group(1)
    except OSError:
        pass
    return None


def eval_cap(args):
    """The cap of an ``eval.py`` command line (*args* without the program): a
    Java-backend eval (`EVAL_JAVA_MEM`) runs a JVM beside the policy, a sim one
    does not (``KIND_MEM["eval"]``). The backend is the one eval.py will use:
    ``--config``'s, else the checkpoint's run directory's ``config.yaml``,
    else the default (sim). Read with a regex, so the check imports nothing."""
    backend = None
    config = _argv_value(args, "--config")
    if config:
        backend = _yaml_backend(config)
    else:
        ckpt = _argv_value(args, "--checkpoint")
        if ckpt:
            backend = _yaml_backend(os.path.join(os.path.dirname(os.path.dirname(ckpt)), "config.yaml"))
    return EVAL_JAVA_MEM if backend == "java" else KIND_MEM["eval"]


def ws_script():
    """``ws.py`` of the checkout this module belongs to: the command line of this
    module, and the supervisor `ensure_job` re-executes through."""
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "ws.py")
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    return path


def ensure_job(kind, workers=None, default_workers=None, before_exec=None,
               base_gb=None, per_worker_gb=None, cap=None):
    """Make this process a job if it is not inside one: re-execute the original
    command line under `run_job` (through this file, so the supervisor imports
    nothing heavy). Returns when there is nothing to do (inside a job, system
    off, CI, container) and on any error: a failure here never stops the run.

    *workers*: the job's worker count when the caller knows it; otherwise, with
    *default_workers*, it is read from the command line (`workers_from_argv`).
    *cap*: the caller's own sizing in bytes, or a function of the command
    line's arguments that returns it (`eval_cap`: called here, inside the
    guard). ``MEGAMEK_WS_MEM`` overrides the cap."""
    try:
        if not enabled() or inside_job():
            return
        argv = list(getattr(sys, "orig_argv", None) or [sys.executable, *sys.argv])
        if light_command(sys.argv[1:]) or light_command(argv[1:], subcommand=False):
            return
        if workers is None and default_workers is not None:
            workers = workers_from_argv(argv, default_workers)
        if os.environ.get(MEM_ENV):
            cap = parse_size(os.environ[MEM_ENV])
        elif callable(cap):
            cap = cap(sys.argv[1:])
        elif cap is None:
            cap = kind_cap(kind, workers, base_gb, per_worker_gb)
        me = ws_script()
        new = [sys.executable, "-I", me, "run", "--mem", str(cap), "--kind", kind, "--", *argv]
        if before_exec is not None:
            before_exec()
        sys.stdout.flush()
        sys.stderr.flush()
        os.execv(sys.executable, new)
    except Exception as exc:   # noqa: BLE001 -- never the reason a run fails
        _warn(f"could not start as a workstation job ({exc!r}); running unconfined")


def lane_argv(cmd, kind="train", label="", cap=None, wait=LANE_ADMIT_WAIT, env=None):
    """*cmd* (one lane of a training queue) as its own job: ``ws.py run`` with
    one lane's cap (``MEGAMEK_WS_MEM`` overrides) and the lanes' admission
    bound. Unchanged where the system is off or inside a job (the queue
    itself runs in one: its lanes are already counted)."""
    env = os.environ if env is None else env
    if not enabled(env) or inside_job(env):
        return list(cmd)
    if cap is None:
        cap = parse_size(env[MEM_ENV]) if env.get(MEM_ENV) else kind_cap(kind)
    return [sys.executable, "-I", ws_script(), "run", "--mem", str(cap), "--kind", kind,
            *(["--label", label] if label else []), "--wait", str(wait), "--", *cmd]


def supervisor_of(pid, start=None):
    """True when *pid* is a live `run_job` supervisor of this registry: one
    waiting for admission (a ticket) or running its job (a job record), the
    pid's start time matching the record's (and *start*, when given)."""
    if not pid or not enabled():
        return False
    st = _proc_start(pid)
    if st is None or (start is not None and st != start):
        return False
    return (any(t.get("pid") == pid and t.get("start") == st for _, t in _live_tickets())
            or any(j.get("pid") == pid and j.get("start") == st for j in live_jobs(clean=False)))


def _children(pid):
    try:
        with open(f"/proc/{pid}/task/{pid}/children") as f:
            return [int(x) for x in f.read().split()]
    except (OSError, ValueError):
        return []


def kill_job_of(supervisor_pid):
    """SIGKILL the job a `run_job` supervisor (a PID the caller started) runs:
    its command (its process group when it has one of its own, at a terminal)
    and, when it has one, its scope. SIGKILL to the supervisor alone cannot be
    forwarded and would leave the job to its PDEATHSIG (a SIGTERM)."""
    for child in _children(supervisor_pid):
        try:
            if os.getpgid(child) == child:
                os.killpg(child, signal.SIGKILL)
            else:
                os.kill(child, signal.SIGKILL)
        except OSError:
            pass
    for j in live_jobs(clean=False):
        if j.get("pid") == supervisor_pid:
            subprocess.run(["systemctl", "--user", "kill", "--signal=KILL", j["unit"]],
                           capture_output=True, timeout=30, check=False)


# --------------------------------------------------------------------------- status / stop

def _comm(pid):
    try:
        with open(f"/proc/{pid}/comm") as f:
            return f.read().strip()
    except OSError:
        return ""


def _rss(pid):
    try:
        with open(f"/proc/{pid}/statm") as f:
            return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError, IndexError):
        return 0


def _in_job(pid):
    try:
        with open(f"/proc/{pid}/cgroup") as f:
            return f"/{slice_name()}/" in f.read()
    except OSError:
        return True   # gone


def outside_jobs(min_python=GB):
    """Heavy processes of this user that run outside every job: each JVM, and
    each Python process above *min_python* resident. [(pid, comm, rss, cmdline)]."""
    out = []
    uid = os.getuid()
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        pid = int(name)
        try:
            if os.stat(f"/proc/{pid}").st_uid != uid:
                continue
        except OSError:
            continue
        comm = _comm(pid)
        if comm != "java" and not comm.startswith("python"):
            continue
        rss = _rss(pid)
        if (comm == "java" or rss >= min_python) and not _in_job(pid):
            try:
                with open(f"/proc/{pid}/cmdline", "rb") as f:
                    cmd = f.read().replace(b"\0", b" ").decode(errors="replace")
            except OSError:
                cmd = ""
            out.append((pid, comm, rss, cmd[:100]))
    return out


def _holds_slot(pid, slot_prefix):
    try:
        fds = os.listdir(f"/proc/{pid}/fd")
    except OSError:
        return True          # gone, or not ours to read: not reported
    for fd in fds:
        try:
            if os.readlink(f"/proc/{pid}/fd/{fd}").startswith(slot_prefix):
                return True
        except OSError:
            continue
    return False


def jvms_without_slot():
    """This user's JVMs that hold no JVM slot (the waiting fallback, or a
    launch that bypasses `acquire_jvm_slot`): [(pid, rss, cmdline)]."""
    prefix = os.path.join(state_dir(), "jvm", "slot-")
    uid = os.getuid()
    out = []
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        pid = int(name)
        try:
            if os.stat(f"/proc/{pid}").st_uid != uid or _comm(pid) != "java":
                continue
        except OSError:
            continue
        if not _holds_slot(pid, prefix):
            try:
                with open(f"/proc/{pid}/cmdline", "rb") as f:
                    cmd = f.read().replace(b"\0", b" ").decode(errors="replace")
            except OSError:
                cmd = ""
            out.append((pid, _rss(pid), cmd[:100]))
    return out


def status():
    """Everything `ws.py status` prints, as a dict."""
    jobs = []
    for j in live_jobs():
        cg = job_cgroup(j["unit"])
        pids = _cg_pids(cg)
        jobs.append({
            "unit": j["unit"], "label": j.get("label", ""), "kind": j.get("kind", ""),
            "age_s": int(time.time() - j.get("t", time.time())), "cap": j.get("cap", 0),
            "mem": _cg_int(cg, "memory.current"), "peak": _cg_int(cg, "memory.peak"),
            "procs": len(pids), "jvms": sum(1 for p in pids if _comm(p) == "java"),
            "cmd": j.get("cmd", ""), "started": os.path.isdir(cg)})
    blocks, ports = port_leases()
    for job in jobs:
        job["ports"] = sorted(b for b, n in blocks if n.get("job") == job["unit"])
    mi = meminfo()
    try:
        load = os.getloadavg()[0]
    except OSError:
        load = 0.0
    return {
        "enabled": enabled(), "scopes": scope_available() if enabled() else False,
        "budget": budget_bytes(), "caps": sum(j["cap"] for j in jobs),
        "used": sum(j["mem"] for j in jobs), "jobs": jobs,
        "waiting": [t for _, t in _live_tickets()],
        "jvm_slots": jvm_slots(), "jvm_held": [n for _, n in jvm_slot_holders()],
        "jvms_without_slot": jvms_without_slot(),
        "port_blocks": [(b, n) for b, n in blocks], "ports_locked": [p for p, _ in ports],
        "mem_available": mi.get("MemAvailable", 0), "mem_total": mi.get("MemTotal", 0),
        "swap_used": mi.get("SwapTotal", 0) - mi.get("SwapFree", 0), "load": load,
        "outside": outside_jobs(),
    }


def format_status(st):
    lines = []
    if not st["enabled"]:
        lines.append("workstation jobs are OFF here (MEGAMEK_WS=off, CI or a container)")
    elif not st["scopes"]:
        lines.append("systemd user scopes are NOT available: jobs run without memory caps")
    lines.append(f"budget {fmt_size(st['budget'])}: caps {fmt_size(st['caps'])} in "
                 f"{len(st['jobs'])} job(s), using {fmt_size(st['used'])}; "
                 f"MemAvailable {fmt_size(st['mem_available'])} of {fmt_size(st['mem_total'])}, "
                 f"swap used {fmt_size(st['swap_used'])}, load {st['load']:.1f}")
    if st["jobs"]:
        lines.append(f"{'LABEL':<14}{'KIND':<11}{'AGE':>7}{'MEM':>7}{'PEAK':>7}{'CAP':>7}"
                     f"{'PROCS':>6}{'JVMS':>5}  PORTS  COMMAND")
    for j in st["jobs"]:
        age = f"{j['age_s'] // 60}m{j['age_s'] % 60:02d}"
        ports = ",".join(str(p) for p in j["ports"]) or "-"
        state = "" if j["started"] else " (starting)"
        lines.append(f"{(j['label'] or 'nolabel')[:13]:<14}{j['kind'][:10]:<11}{age:>7}"
                     f"{fmt_size(j['mem']):>7}{fmt_size(j['peak']):>7}{fmt_size(j['cap']):>7}"
                     f"{j['procs']:>6}{j['jvms']:>5}  {ports}  {j['cmd'][:70]}{state}")
        lines.append(f"{'':<14}unit {j['unit']}")
    for t in st["waiting"]:
        lines.append(f"WAITING  {(t.get('label') or 'nolabel')}/{t.get('kind')} "
                     f"{fmt_size(t.get('cap', 0))} for {int(time.time() - t.get('t', time.time()))}s "
                     f"(pid {t.get('pid')})")
    held = st["jvm_held"]
    who = {}
    for h in held:
        k = h.get("label") or h.get("job") or f"pid {h.get('pid')}"
        who[k] = who.get(k, 0) + 1
    lines.append(f"JVM slots {len(held)}/{st['jvm_slots']}"
                 + (": " + ", ".join(f"{k} x{v}" for k, v in sorted(who.items())) if who else ""))
    if st.get("jvms_without_slot"):
        lines.append(f"JVMs WITHOUT a slot: {len(st['jvms_without_slot'])} (beyond the machine's "
                     f"JVM limit: a JVM that waited {JVM_WAIT_ENV}, or a launch that bypasses the slots)")
        for pid, rss, cmd in st["jvms_without_slot"]:
            lines.append(f"  pid {pid} {fmt_size(rss)}  {cmd}")
    if st["port_blocks"]:
        lines.append("port blocks: " + ", ".join(
            f"{b}-{b + PORT_BLOCK - 1} ({n.get('label') or n.get('job') or 'pid ' + str(n.get('pid'))})"
            for b, n in st["port_blocks"]))
    if st["ports_locked"]:
        lines.append(f"ports locked by live JVMs: {len(st['ports_locked'])} "
                     f"({', '.join(str(p) for p in st['ports_locked'][:12])}"
                     f"{' ...' if len(st['ports_locked']) > 12 else ''})")
    if st["outside"]:
        lines.append("OUTSIDE any job (not capped, not counted):")
        for pid, comm, rss, cmd in st["outside"]:
            lines.append(f"  pid {pid} {comm} {fmt_size(rss)}  {cmd}")
    return "\n".join(lines)


def stop(target, kill=False):
    """Stop the jobs whose label or unit name is *target*; returns their units."""
    if not target:
        return []
    units = [j["unit"] for j in live_jobs(clean=False)
             if target in (j.get("label"), j["unit"], j["unit"].removesuffix(".scope"))]
    for u in units:
        if kill:
            subprocess.run(["systemctl", "--user", "kill", "--signal=KILL", u],
                           capture_output=True, timeout=30, check=False)
        else:
            subprocess.run(["systemctl", "--user", "stop", u],
                           capture_output=True, timeout=120, check=False)
    return units
