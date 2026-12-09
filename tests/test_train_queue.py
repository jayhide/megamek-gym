"""Unit tests for train_queue.py (sequential and parallel-lane queue runner).

Real training is replaced by a stub subprocess: `build_cmd` is monkeypatched
to run stub.py, which records its start time to a marker file, sleeps, and
exits with a configured code. No torch, no JVM.
"""

import sys
import time
from pathlib import Path

import pytest
import yaml

import train_queue

REAL_BUILD_CMD = train_queue.build_cmd  # before any fixture swaps it for the stub

from megamek_gym import resources

STUB = """\
import sys, time, yaml
from pathlib import Path

cfg = yaml.safe_load(open(sys.argv[1]))
Path("markers").mkdir(exist_ok=True)
(Path("markers") / cfg["marker"]).write_text(repr(time.monotonic()))
(Path("markers") / (cfg["marker"] + ".argv")).write_text(repr(sys.argv[2:]))
print(f"stub {cfg['marker']} running", flush=True)
for line in cfg.get("print_lines", []):
    print(line, flush=True)
time.sleep(cfg.get("sleep", 0))
sys.exit(cfg.get("exit_code", 0))
"""

ENTRY_KEYS = {"index", "name", "config", "status", "exit_code",
              "duration_seconds", "run_dir", "stats"}


@pytest.fixture
def queue_env(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(train_queue, "POLL_SECONDS", 0.05)
    monkeypatch.setattr(train_queue, "LAUNCH_STAGGER_SECONDS", 0.0)
    stub = tmp_path / "stub.py"
    stub.write_text(STUB)
    (tmp_path / "configs").mkdir()
    monkeypatch.setattr(
        train_queue, "build_cmd",
        lambda run, resume_from=None: (
            [sys.executable, str(stub), run["config"]]
            + (["--resume", str(resume_from)] if resume_from else [])))
    return tmp_path


def make_run(tmp_path, name, sleep=0.05, exit_code=0, print_lines=None):
    path = tmp_path / "configs" / f"{name}.yaml"
    path.write_text(yaml.safe_dump(
        {"marker": name, "sleep": sleep, "exit_code": exit_code,
         "print_lines": print_lines or []}))
    return {"name": name, "config": f"configs/{name}.yaml"}


def make_queue_yaml(tmp_path, runs, filename="sweep.yaml"):
    path = tmp_path / filename
    path.write_text(yaml.safe_dump({"runs": runs}))
    return str(path)


def read_state(tmp_path):
    states = list((tmp_path / "runs").glob("queue__*/queue_state.yaml"))
    assert len(states) == 1
    return yaml.safe_load(states[0].read_text()), states[0]


def marker_time(tmp_path, name):
    return float((tmp_path / "markers" / name).read_text())


def make_entry(index, name, status="success", run_dir=None):
    return {"index": index, "name": name, "config": f"configs/{name}.yaml",
            "status": status, "exit_code": 0 if status == "success" else 1,
            "duration_seconds": 1.0, "run_dir": run_dir, "stats": None}


def stub_argv(tmp_path, name):
    import ast
    return ast.literal_eval((tmp_path / "markers" / f"{name}.argv").read_text())


def make_checkpoint_dir(tmp_path, run_dir):
    ckpt_dir = tmp_path / run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True)
    (ckpt_dir / "latest.pt").write_bytes(b"fake")
    return f"{run_dir}/checkpoints/latest.pt"


def test_parallel_out_of_order_completion(queue_env):
    tmp = queue_env
    runs = [make_run(tmp, "slow", sleep=0.6),
            make_run(tmp, "fast1", sleep=0.05),
            make_run(tmp, "fast2", sleep=0.05)]
    train_queue.main([make_queue_yaml(tmp, runs), "--parallel", "2"])

    state, _ = read_state(tmp)
    assert state["parallel"] == 2
    completed = state["completed"]
    assert {e["index"] for e in completed} == {0, 1, 2}
    # The slow run launched first but finished last -> completion order != index order
    assert completed[-1]["index"] == 0
    for e in completed:
        assert ENTRY_KEYS <= set(e)
        assert e["status"] == "success"
        assert "log_file" in e  # K>1 records per-lane logs


def test_index_set_resume_with_gap(queue_env):
    tmp = queue_env
    runs = [make_run(tmp, "a"), make_run(tmp, "b"), make_run(tmp, "c")]
    queue_yaml = make_queue_yaml(tmp, runs)
    queue_dir = tmp / "runs" / "queue__prefab"
    queue_dir.mkdir(parents=True)
    state_path = queue_dir / "queue_state.yaml"
    state_path.write_text(yaml.safe_dump({
        "queue_file": queue_yaml,
        "started_at": "2026-08-31T00:00:00",
        "completed": [make_entry(0, "a"), make_entry(2, "c")],
    }))

    train_queue.main(["--resume", str(state_path)])

    # Only the gap run executed
    assert (tmp / "markers" / "b").exists()
    assert not (tmp / "markers" / "a").exists()
    assert not (tmp / "markers" / "c").exists()
    final = yaml.safe_load(state_path.read_text())
    assert {e["index"] for e in final["completed"]} == {0, 1, 2}


def test_resume_retries_failed_runs(queue_env):
    tmp = queue_env
    runs = [make_run(tmp, "ok"), make_run(tmp, "aborted"), make_run(tmp, "crashed")]
    queue_yaml = make_queue_yaml(tmp, runs)
    ckpt = make_checkpoint_dir(tmp, "runs/aborted_run")
    queue_dir = tmp / "runs" / "queue__prefab"
    queue_dir.mkdir(parents=True)
    state_path = queue_dir / "queue_state.yaml"
    state_path.write_text(yaml.safe_dump({
        "queue_file": queue_yaml,
        "started_at": "2026-09-01T00:00:00",
        "completed": [
            make_entry(0, "ok"),
            make_entry(1, "aborted", status="failed", run_dir="runs/aborted_run"),
            make_entry(2, "crashed", status="failed"),  # no run_dir/checkpoint
        ],
    }))

    train_queue.main(["--resume", str(state_path)])

    # Successful run untouched; both failed runs relaunched
    assert not (tmp / "markers" / "ok").exists()
    # Failed run with a checkpoint resumes from it...
    assert stub_argv(tmp, "aborted") == ["--resume", ckpt]
    # ...failed run without one restarts from scratch
    assert stub_argv(tmp, "crashed") == []

    # Retried outcomes replace the old failed entries (no duplicate indices)
    final = yaml.safe_load(state_path.read_text())["completed"]
    assert sorted(e["index"] for e in final) == [0, 1, 2]
    by_index = {e["index"]: e for e in final}
    assert all(e["status"] == "success" for e in final)
    assert by_index[1]["resumed_from"] == ckpt
    assert "resumed_from" not in by_index[2]


def test_dry_run_marks_resume_and_retry(queue_env, capsys):
    tmp = queue_env
    runs = [make_run(tmp, "r0"), make_run(tmp, "r1"), make_run(tmp, "r2")]
    queue_yaml = make_queue_yaml(tmp, runs)
    ckpt = make_checkpoint_dir(tmp, "runs/r1_run")
    queue_dir = tmp / "runs" / "queue__prefab"
    queue_dir.mkdir(parents=True)
    state_path = queue_dir / "queue_state.yaml"
    state_path.write_text(yaml.safe_dump({
        "queue_file": queue_yaml, "started_at": "x",
        "completed": [
            make_entry(0, "r0"),
            make_entry(1, "r1", status="failed", run_dir="runs/r1_run"),
            make_entry(2, "r2", status="failed"),
        ],
    }))

    train_queue.main(["--resume", str(state_path), "--dry-run"])
    out = capsys.readouterr().out
    assert "r0 (DONE)" in out
    assert "r1 (RESUME)" in out
    assert f"--resume {ckpt}" in out
    assert "r2 (RETRY)" in out
    assert not (tmp / "markers").exists()


def test_failure_does_not_block_others(queue_env, capsys):
    tmp = queue_env
    runs = [make_run(tmp, "bad", sleep=0.05, exit_code=1),
            make_run(tmp, "good1"), make_run(tmp, "good2")]
    train_queue.main([make_queue_yaml(tmp, runs), "--parallel", "2"])

    for name in ("bad", "good1", "good2"):
        assert (tmp / "markers" / name).exists()
    state, _ = read_state(tmp)
    by_index = {e["index"]: e for e in state["completed"]}
    assert by_index[0]["status"] == "failed"
    assert by_index[0]["exit_code"] == 1
    assert by_index[1]["status"] == "success"
    assert "2/3 succeeded, 1 failed" in capsys.readouterr().out


def test_launch_stagger(queue_env, monkeypatch):
    tmp = queue_env
    monkeypatch.setattr(train_queue, "LAUNCH_STAGGER_SECONDS", 0.3)
    runs = [make_run(tmp, "s1", sleep=0.05), make_run(tmp, "s2", sleep=0.05)]
    train_queue.main([make_queue_yaml(tmp, runs), "--parallel", "2"])

    delta = marker_time(tmp, "s2") - marker_time(tmp, "s1")
    assert delta >= 0.25  # 0.3s stagger minus interpreter-startup jitter


def _java_config(tmp_path, name, rl_port, num_envs=8):
    path = tmp_path / "configs" / f"{name}.yaml"
    path.write_text(yaml.safe_dump(
        {"backend": "java", "rl_port": rl_port, "num_envs": num_envs}))
    return {"name": name, "config": f"configs/{name}.yaml"}


def test_port_overlap_validation(queue_env):
    tmp = queue_env
    overlapping = make_queue_yaml(
        tmp, [_java_config(tmp, "j1", 9999), _java_config(tmp, "j2", 10003)],
        filename="overlap.yaml")
    with pytest.raises(SystemExit):
        train_queue.main([overlapping, "--parallel", "2", "--dry-run"])

    # Disjoint java ranges pass
    disjoint = make_queue_yaml(
        tmp, [_java_config(tmp, "j3", 9999), _java_config(tmp, "j4", 10099)],
        filename="disjoint.yaml")
    train_queue.main([disjoint, "--parallel", "2", "--dry-run"])

    # K=1 skips the check entirely
    train_queue.main([overlapping, "--dry-run"])

    # Sim configs (no backend key -> sim default) never conflict
    sim = make_queue_yaml(tmp, [make_run(tmp, "sa"), make_run(tmp, "sb")],
                          filename="sim.yaml")
    train_queue.main([sim, "--parallel", "2", "--dry-run"])


def test_logs_written_at_parallel_only(queue_env):
    tmp = queue_env
    runs = [make_run(tmp, "la"), make_run(tmp, "lb")]
    train_queue.main([make_queue_yaml(tmp, runs), "--parallel", "2"])
    state, state_path = read_state(tmp)
    logs_dir = state_path.parent / "logs"
    assert (logs_dir / "00_la.log").read_text().startswith("stub la running")
    assert (logs_dir / "01_lb.log").exists()
    for e in state["completed"]:
        assert e["log_file"].endswith(f"{e['index']:02d}_{e['name']}.log")


def test_no_logs_at_k1(queue_env):
    tmp = queue_env
    train_queue.main([make_queue_yaml(tmp, [make_run(tmp, "solo")])])
    state, state_path = read_state(tmp)
    assert not (state_path.parent / "logs").exists()
    assert "log_file" not in state["completed"][0]


def test_resume_reuses_stored_parallel(queue_env):
    tmp = queue_env
    runs = [make_run(tmp, "p1", sleep=0.5), make_run(tmp, "p2", sleep=0.5)]
    queue_yaml = make_queue_yaml(tmp, runs)
    queue_dir = tmp / "runs" / "queue__prefab"
    queue_dir.mkdir(parents=True)
    state_path = queue_dir / "queue_state.yaml"
    prefab = {"queue_file": queue_yaml, "started_at": "2026-08-31T00:00:00",
              "parallel": 2, "completed": []}
    state_path.write_text(yaml.safe_dump(prefab))

    train_queue.main(["--resume", str(state_path)])
    # Stored K=2 honored: second run started while first still sleeping
    assert marker_time(tmp, "p2") - marker_time(tmp, "p1") < 0.4

    # Explicit --parallel 1 overrides the stored value
    (tmp / "markers" / "p1").unlink()
    (tmp / "markers" / "p2").unlink()
    state_path.write_text(yaml.safe_dump(prefab))
    train_queue.main(["--resume", str(state_path), "--parallel", "1"])
    assert marker_time(tmp, "p2") - marker_time(tmp, "p1") >= 0.4
    assert yaml.safe_load(state_path.read_text())["parallel"] == 1


def test_dry_run_uses_index_set(queue_env, capsys):
    tmp = queue_env
    runs = [make_run(tmp, "d0"), make_run(tmp, "d1"), make_run(tmp, "d2")]
    queue_yaml = make_queue_yaml(tmp, runs)
    queue_dir = tmp / "runs" / "queue__prefab"
    queue_dir.mkdir(parents=True)
    state_path = queue_dir / "queue_state.yaml"
    state_path.write_text(yaml.safe_dump({
        "queue_file": queue_yaml, "started_at": "x",
        "completed": [make_entry(0, "d0"), make_entry(2, "d2")],
    }))

    train_queue.main(["--resume", str(state_path), "--dry-run"])
    out = capsys.readouterr().out
    assert "d0 (DONE)" in out
    assert "d1 (PENDING)" in out
    assert "d2 (DONE)" in out
    assert not (tmp / "markers").exists()


def _lane_for(log_path):
    return {"log_path": log_path, "log_offset": 0, "last_update_line": None}


def test_poll_lane_progress_incremental_and_sticky(tmp_path):
    log = tmp_path / "lane.log"
    lane = _lane_for(log)

    log.write_text(
        "  episode done: return=1.0\n"
        "[update 1/8 | 12.5% | ETA 00:01:10] SPS=100 | pg=0.1 vf=1.0\n"
        "  rollout 2: ste")  # trailing partial line
    train_queue.poll_lane_progress(lane)
    assert lane["last_update_line"].startswith("[update 1/8")
    assert train_queue._trim_update_line(lane["last_update_line"]) == \
        "[update 1/8 | 12.5% | ETA 00:01:10] SPS=100"

    # A rollout's worth of noise (far more than any fixed tail window)
    # arrives with no new update line: the last one must stick.
    with open(log, "a") as f:
        f.write("p 0/32\n")
        for i in range(3000):
            f.write(f"  episode done: return={i}.0, len=9, rounds=9, outcome=LOSS\n")
    train_queue.poll_lane_progress(lane)
    assert lane["last_update_line"].startswith("[update 1/8")

    with open(log, "a") as f:
        f.write("[update 2/8 | 25.0% | ETA 00:00:55] SPS=200 | pg=-0.5\n")
    train_queue.poll_lane_progress(lane)
    assert lane["last_update_line"].startswith("[update 2/8")

    # Missing file: no crash, state unchanged
    ghost = _lane_for(tmp_path / "missing.log")
    train_queue.poll_lane_progress(ghost)
    assert ghost["last_update_line"] is None


def test_status_lines_during_parallel_run(queue_env, capsys):
    tmp = queue_env
    update = "[update 3/8 | 37.5% | ETA 00:01:00] SPS=500 | pg=-0.01 vf=1.5 ent=4.0"
    runs = [make_run(tmp, "st1", sleep=0.7, print_lines=[update]),
            make_run(tmp, "st2", sleep=0.7, print_lines=[update])]
    train_queue.main([make_queue_yaml(tmp, runs), "--parallel", "2",
                      "--status-interval", "0.2"])
    out = capsys.readouterr().out
    assert "--- status" in out
    # Trimmed progress line, prefixed with lane number and name
    assert "[1] st1: [update 3/8 | 37.5% | ETA 00:01:00] SPS=500" in out
    assert "pg=-0.01" not in out  # detail tail trimmed from status lines
    assert "tail -f" in out  # follow-live hint printed at launch


def test_no_status_lines_when_disabled(queue_env, capsys):
    tmp = queue_env
    update = "[update 1/2 | 50.0% | ETA 00:00:05] SPS=400 | pg=0.0"
    runs = [make_run(tmp, "q1", sleep=0.4, print_lines=[update]),
            make_run(tmp, "q2", sleep=0.4, print_lines=[update])]
    train_queue.main([make_queue_yaml(tmp, runs), "--parallel", "2",
                      "--status-interval", "0"])
    assert "--- status" not in capsys.readouterr().out


def test_save_state_atomic_and_build_cmd(tmp_path):
    path = tmp_path / "queue_state.yaml"
    train_queue.save_state(path, {"completed": [], "parallel": 3})
    assert yaml.safe_load(path.read_text()) == {"completed": [], "parallel": 3}
    assert not path.with_name(path.name + ".tmp").exists()
    # The real (unpatched) command line
    assert train_queue.build_cmd({"config": "configs/x.yaml"}) == [
        sys.executable, "train_ppo.py", "--config", "configs/x.yaml"]
    assert train_queue.build_cmd({"config": "configs/x.yaml"},
                                 "runs/x/checkpoints/latest.pt") == [
        sys.executable, "train_ppo.py", "--config", "configs/x.yaml",
        "--resume", "runs/x/checkpoints/latest.pt"]


# ---------------------------------------------------------------------------
# Config inputs, state bookkeeping, --detach, --queue-dir, --inbox
# ---------------------------------------------------------------------------

def test_config_files_as_inputs_and_mixed(queue_env):
    tmp = queue_env
    a = make_run(tmp, "cfg_a")
    b = make_run(tmp, "cfg_b")
    sweep = make_queue_yaml(tmp, [make_run(tmp, "from_queue")])
    # a plain config (no `runs:` key) is a one-run queue entry named after its stem
    train_queue.main([a["config"], sweep, b["config"]])

    state, state_path = read_state(tmp)
    assert [e["name"] for e in sorted(state["completed"], key=lambda e: e["index"])] \
        == ["cfg_a", "from_queue", "cfg_b"]
    # the resolved list is materialised next to the state and is what --resume reads
    generated = yaml.safe_load((state_path.parent / "queue.yaml").read_text())["runs"]
    assert [r["config"] for r in generated] == [a["config"], "configs/from_queue.yaml", b["config"]]
    assert state["queue_file"] == f"runs/{state_path.parent.name}/queue.yaml"


def test_state_records_pid_and_finishes(queue_env):
    import os
    import socket
    tmp = queue_env
    train_queue.main([make_queue_yaml(tmp, [make_run(tmp, "one")])])
    state, _ = read_state(tmp)
    assert state["pid"] == os.getpid()
    assert state["hostname"] == socket.gethostname()
    assert state["status"] == "finished"
    assert state["ended_at"]
    assert state["lanes"] == []


def test_lanes_tracked_while_running(queue_env, monkeypatch):
    """The in-flight lane list (name, pid, log) is in queue_state.yaml while a
    run executes — this is what `experiments.py status` shows for a queue."""
    tmp = queue_env
    seen = {}
    real_launch = train_queue.launch_run

    def spy_launch(*a, **kw):
        lane = real_launch(*a, **kw)
        seen["pid"] = lane["proc"].pid
        return lane

    monkeypatch.setattr(train_queue, "launch_run", spy_launch)
    real_poll = train_queue.poll_lane_progress

    def snapshot_state(lane):
        states = list((tmp / "runs").glob("queue__*/queue_state.yaml"))
        if states and "lanes" not in seen:
            lanes = yaml.safe_load(states[0].read_text()).get("lanes")
            if lanes:
                seen["lanes"] = lanes
        return real_poll(lane)

    monkeypatch.setattr(train_queue, "poll_lane_progress", snapshot_state)
    train_queue.main([make_queue_yaml(tmp, [make_run(tmp, "tracked", sleep=0.4)]),
                      "--parallel", "2", "--status-interval", "0.05"])
    assert seen["lanes"][0]["name"] == "tracked"
    assert seen["lanes"][0]["pid"] == seen["pid"]
    assert seen["lanes"][0]["log_file"].endswith("00_tracked.log")


def test_lane_env_carries_log_path(queue_env):
    """Lanes with a log file get MEGAMEK_QUEUE_LOG so run.json can record it."""
    tmp = queue_env
    stub = tmp / "stub.py"
    stub.write_text(STUB.replace(
        'print(f"stub {cfg[\'marker\']} running", flush=True)',
        'import os; print("LOG=" + os.environ.get("MEGAMEK_QUEUE_LOG", ""), flush=True)'))
    train_queue.main([make_queue_yaml(tmp, [make_run(tmp, "envlog")]), "--parallel", "2"])
    _, state_path = read_state(tmp)
    log = state_path.parent / "logs" / "00_envlog.log"
    assert log.read_text().startswith(f"LOG=runs/{state_path.parent.name}/logs/00_envlog.log")


def test_lane_env_carries_torch_thread_cap(queue_env, monkeypatch):
    """Each lane gets MEGAMEK_TORCH_THREADS derived from --parallel, so K
    lanes on one machine do not each take half the cores."""
    tmp = queue_env
    monkeypatch.delenv(resources.ENV_VAR, raising=False)
    stub = tmp / "stub.py"
    stub.write_text(STUB.replace(
        'print(f"stub {cfg[\'marker\']} running", flush=True)',
        'import os; print("THREADS=" + os.environ.get("MEGAMEK_TORCH_THREADS", ""), flush=True)'))
    train_queue.main([make_queue_yaml(tmp, [make_run(tmp, "threads")]), "--parallel", "2"])
    _, state_path = read_state(tmp)
    log = state_path.parent / "logs" / "00_threads.log"
    expected = resources.lane_torch_threads(2)
    assert log.read_text().startswith(f"THREADS={expected}")


def test_lane_env_overrides_respect_preset_cap(monkeypatch):
    """An operator-set MEGAMEK_TORCH_THREADS (compose.yaml, shell) is left alone."""
    monkeypatch.delenv(resources.ENV_VAR, raising=False)
    derived = train_queue.lane_env_overrides(4, environ={})
    assert derived == {resources.ENV_VAR: str(resources.lane_torch_threads(4))}
    assert train_queue.lane_env_overrides(4, environ={resources.ENV_VAR: "3"}) == {}


class _FakeProc:
    def __init__(self, cmd, **kw):
        self.cmd, self.kw, self.pid = cmd, kw, 4242

    def poll(self):
        return None


def test_detach_spawns_child_with_queue_dir(queue_env, monkeypatch, capsys):
    tmp = queue_env
    monkeypatch.setattr(train_queue, "DETACH_CONFIRM_SECONDS", 0.0)
    spawned = {}

    def fake_popen(cmd, **kw):
        spawned["proc"] = _FakeProc(cmd, **kw)
        return spawned["proc"]

    monkeypatch.setattr(train_queue.subprocess, "Popen", fake_popen)
    cfg = make_run(tmp, "bg")
    assert train_queue.main([cfg["config"], "--parallel", "2", "--detach"]) == 0

    cmd = spawned["proc"].cmd
    queue_dirs = list((tmp / "runs").glob("queue__*"))
    assert len(queue_dirs) == 1
    qd = queue_dirs[0]
    # child: same script, resolved queue.yaml instead of the raw inputs, --queue-dir, no --detach
    assert cmd[0] == sys.executable and cmd[1].endswith("train_queue.py")
    rel = f"runs/{qd.name}"
    assert f"{rel}/queue.yaml" in cmd and "--queue-dir" in cmd and rel in cmd
    assert "--detach" not in cmd and cfg["config"] not in cmd
    assert "--parallel" in cmd and "2" in cmd
    assert spawned["proc"].kw["start_new_session"] is True
    assert (qd / "queue.log").exists()
    out = capsys.readouterr().out
    assert "pid 4242" in out and f"stop runs/{qd.name}" in out and "experiments.py status" in out


def test_detach_reports_immediate_child_exit(queue_env, monkeypatch, capsys):
    tmp = queue_env
    monkeypatch.setattr(train_queue, "DETACH_CONFIRM_SECONDS", 0.2)

    class Dead(_FakeProc):
        returncode = 1

        def poll(self):
            return 1

    monkeypatch.setattr(train_queue.subprocess, "Popen", lambda cmd, **kw: Dead(cmd, **kw))
    cfg = make_run(tmp, "dead")
    assert train_queue.main([cfg["config"], "--detach"]) == 1
    assert "exited immediately" in capsys.readouterr().out


def test_queue_dir_arg_reuses_dir_and_writes_lane_logs(queue_env):
    tmp = queue_env
    qd = tmp / "runs" / "queue__announced"
    qd.mkdir(parents=True)
    train_queue.main([make_queue_yaml(tmp, [make_run(tmp, "solo")]), "--queue-dir", str(qd)])
    state = yaml.safe_load((qd / "queue_state.yaml").read_text())
    assert state["status"] == "finished"
    # detached K=1 still gets per-lane logs (stdout is a file anyway)
    assert (qd / "logs" / "00_solo.log").read_text().startswith("stub solo running")
    assert state["completed"][0]["log_file"].endswith("00_solo.log")


def test_inbox_once_processes_in_filename_order(queue_env):
    import os
    tmp = queue_env
    inbox = tmp / "inbox"
    inbox.mkdir()
    second = make_run(tmp, "second")
    first = make_run(tmp, "first")
    # dropped out of order; filename prefix decides
    (inbox / "20-later.yaml").write_text((tmp / second["config"]).read_text())
    (inbox / "10-sooner.yaml").write_text(yaml.safe_dump({"runs": [first]}))
    (inbox / "daemon.yaml").write_text("pid: 1\n")           # never a job
    (inbox / ".editor-tmp.yaml").write_text("runs: []\n")    # never a job

    assert train_queue.main(["--inbox", str(inbox), "--inbox-once"]) == 0

    assert marker_time(tmp, "first") < marker_time(tmp, "second")
    done = sorted(p.name for p in (inbox / "done").iterdir())
    assert len(done) == 2
    assert done[0].endswith("_10-sooner.yaml") and done[1].endswith("_20-later.yaml")
    assert not (inbox / "20-later.yaml").exists() and not (inbox / "10-sooner.yaml").exists()
    assert (inbox / ".editor-tmp.yaml").exists()
    daemon = yaml.safe_load((inbox / "daemon.yaml").read_text())
    assert daemon["status"] == "finished"
    assert daemon["pid"] == os.getpid()
    assert [(p["file"], p["status"]) for p in daemon["processed"]] \
        == [("10-sooner.yaml", "success"), ("20-later.yaml", "success")]
    # each job ran as its own queue with the source file kept alongside
    queue_dirs = sorted((tmp / "runs").glob("queue__*"))
    assert len(queue_dirs) == 2
    assert all((qd / "inbox_source.yaml").exists() for qd in queue_dirs)
    assert yaml.safe_load((queue_dirs[0] / "queue_state.yaml").read_text())["inbox_file"] \
        == "10-sooner.yaml"


def test_inbox_failed_and_rejected_files(queue_env):
    tmp = queue_env
    inbox = tmp / "inbox"
    inbox.mkdir()
    bad = make_run(tmp, "bad", exit_code=1)
    (inbox / "10-bad.yaml").write_text(yaml.safe_dump({"runs": [bad]}))
    (inbox / "20-broken.yaml").write_text(yaml.safe_dump({"runs": [{"config": "configs/nope.yaml"}]}))

    train_queue.main(["--inbox", str(inbox), "--inbox-once"])

    failed = {p.name.split("_", 1)[-1] if not p.name.startswith("queue__") else p.name
              for p in (inbox / "failed").iterdir()}
    assert len(failed) == 2
    names = sorted(p.name for p in (inbox / "failed").iterdir())
    bad = [n for n in names if n.endswith("_10-bad.yaml")]
    broken = [n for n in names if n.endswith("_20-broken.yaml")]
    # a failed queue keeps its queue dir name; a rejected (unparseable) file never got one
    assert len(bad) == 1 and bad[0].startswith("queue__")
    assert len(broken) == 1 and not broken[0].startswith("queue__")
    daemon = yaml.safe_load((inbox / "daemon.yaml").read_text())
    assert [p["status"] for p in daemon["processed"]] == ["failed", "rejected"]
    assert not list((inbox / "done").iterdir())


def test_inbox_rejects_files_and_resume(queue_env):
    with pytest.raises(SystemExit):
        train_queue.main(["--inbox", "x", "sweep.yaml"])
    with pytest.raises(SystemExit):
        train_queue.main(["--inbox-once"])


# ---------------------------------------------------------------------------
# Inbox: resuming files stranded in active/ after a daemon death
# ---------------------------------------------------------------------------

def _dead_pid():
    """A pid that belonged to a process which has already exited."""
    import subprocess
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    return proc.pid


def _write_run_record(tmp_path, run_dir, queue_dir, index, status="running", created_at=None,
                      pid=None):
    """Minimal runs/<run>/run.json claiming a queue slot (what train_ppo.py
    writes from MEGAMEK_QUEUE_DIR/INDEX), so find_run_dir_by_record finds it."""
    import json
    (tmp_path / run_dir).mkdir(parents=True, exist_ok=True)
    rec = {"status": status, "queue": {"queue_dir": str(queue_dir), "index": index}}
    if created_at:
        rec["created_at"] = created_at
    if pid is not None:
        rec["pid"] = pid
    (tmp_path / run_dir / "run.json").write_text(json.dumps(rec))


def test_retried_entry_resolves_to_its_newest_run_dir(tmp_path, monkeypatch):
    """A training entry killed before its first checkpoint is retried from
    scratch into a new run dir while the dead attempt keeps a record claiming
    the same queue slot: the lookup must return the retry (newest created_at),
    and a dependent eval must take the retry's checkpoint, not "parent
    failed" / "latest.pt not found" in the dead dir (2026-11-12 reboot)."""
    monkeypatch.chdir(tmp_path)
    qdir = Path("runs") / "queue__20261112_051640"
    (tmp_path / qdir).mkdir(parents=True)
    _write_run_record(tmp_path, "runs/a__1__20261112_051652", qdir, 4,
                      status="running", created_at="2026-11-12T05:16:52")
    _write_run_record(tmp_path, "runs/a__1__20261112_052219", qdir, 4,
                      status="completed", created_at="2026-11-12T05:22:19")
    assert train_queue.find_run_dir_by_record(qdir, 4) == "runs/a__1__20261112_052219"
    # order of discovery must not matter: the older dir sorts after the newer one by name
    _write_run_record(tmp_path, "runs/a__1__20261112_990000", qdir, 4,
                      status="running", created_at="2026-11-12T05:16:00")
    assert train_queue.find_run_dir_by_record(qdir, 4) == "runs/a__1__20261112_052219"
    _ckpt(tmp_path, "a__1__20261112_052219")
    runs = [{"name": "tr", "kind": "train", "config": "c.yaml"},
            {"name": "ev", "kind": "eval", "after": "tr", "checkpoint": None, "config": None}]
    results = [{"index": 0, "status": "failed", "run_dir": "runs/a__1__20261112_051652"},
               {"index": 0, "status": "success", "run_dir": "runs/a__1__20261112_052219"}]
    assert train_queue.dependency_status(runs[1], runs, results, [], []) == (
        "ready", "runs/a__1__20261112_052219/checkpoints/latest.pt")


def strand_inbox_job(tmp, inbox, runs, *, lanes, completed, filename="10-job.yaml",
                     queue_name="queue__20261107_000000", pid=None, status="running"):
    """Lay out what a daemon killed mid-queue leaves behind: the job file in
    active/, its runs/queue__*/ dir with queue.yaml, inbox_source.yaml and a
    queue_state.yaml still marked running."""
    inbox.mkdir(parents=True, exist_ok=True)
    (inbox / "active").mkdir(exist_ok=True)
    job = yaml.safe_dump({"runs": runs})
    (inbox / "active" / filename).write_text(job)
    queue_dir = Path("runs") / queue_name
    (tmp / queue_dir).mkdir(parents=True)
    (tmp / queue_dir / "queue.yaml").write_text(job)
    (tmp / queue_dir / "inbox_source.yaml").write_text(job)
    state = {
        "queue_file": str(queue_dir / "queue.yaml"),
        "started_at": "2026-11-07T00:00:00",
        "parallel": 1,
        "status": status,
        "hostname": __import__("socket").gethostname(),
        "lanes": lanes,
        "completed": completed,
        "inbox_file": filename,
    }
    if pid is not None:
        state["pid"] = pid
    (tmp / queue_dir / "queue_state.yaml").write_text(yaml.safe_dump(state))
    return queue_dir


def test_inbox_resumes_stranded_active_file(queue_env):
    tmp = queue_env
    inbox = tmp / "inbox"
    finished = make_run(tmp, "finished")
    inflight = make_run(tmp, "inflight")
    pending = make_run(tmp, "pending")
    queue_dir = strand_inbox_job(
        tmp, inbox, [finished, inflight, pending],
        completed=[make_entry(0, "finished")],
        # the lane that was running when the runner died: no completed entry,
        # dead pid, but a run dir with a checkpoint
        lanes=[{"index": 1, "name": "inflight", "config": inflight["config"],
                "pid": _dead_pid(), "started_at": "2026-11-07T00:01:00",
                "log_file": "runs/queue__20261107_000000/logs/01_inflight.log"}],
        pid=_dead_pid())
    _write_run_record(tmp, "runs/inflight__1__20261107_000100", queue_dir, 1)
    ckpt = make_checkpoint_dir(tmp, "runs/inflight__1__20261107_000100")

    assert train_queue.main(["--inbox", str(inbox), "--inbox-once"]) == 0

    # finished run untouched; in-flight run resumed from its checkpoint;
    # never-started run launched from scratch
    assert not (tmp / "markers" / "finished").exists()
    assert stub_argv(tmp, "inflight") == ["--resume", ckpt]
    assert stub_argv(tmp, "pending") == []

    # the queue continued in its own dir (no new queue__ created) and finished
    assert [d.name for d in (tmp / "runs").glob("queue__*")] == [queue_dir.name]
    state = yaml.safe_load((tmp / queue_dir / "queue_state.yaml").read_text())
    assert state["status"] == "finished" and state["lanes"] == []
    by_index = {e["index"]: e for e in state["completed"]}
    assert sorted(by_index) == [0, 1, 2]
    assert all(e["status"] == "success" for e in by_index.values())
    assert by_index[1]["resumed_from"] == ckpt
    assert "resumed_from" not in by_index[2]

    # the job file moved from active/ to done/, named after its queue dir
    assert not list((inbox / "active").iterdir())
    assert [p.name for p in (inbox / "done").iterdir()] == [f"{queue_dir.name}_10-job.yaml"]
    daemon = yaml.safe_load((inbox / "daemon.yaml").read_text())
    assert daemon["processed"] == [{
        "file": "10-job.yaml", "queue_dir": str(queue_dir), "status": "success",
        "moved_to": str(inbox / "done" / f"{queue_dir.name}_10-job.yaml"), "resumed": True}]


def test_inbox_resumes_active_before_new_files(queue_env):
    tmp = queue_env
    inbox = tmp / "inbox"
    old = make_run(tmp, "old")
    new = make_run(tmp, "new")
    strand_inbox_job(tmp, inbox, [old], completed=[], lanes=[], filename="90-old.yaml")
    (inbox / "05-new.yaml").write_text(yaml.safe_dump({"runs": [new]}))

    assert train_queue.main(["--inbox", str(inbox), "--inbox-once"]) == 0

    # the stranded (older) work runs first despite the new file sorting earlier
    assert marker_time(tmp, "old") < marker_time(tmp, "new")
    done = sorted(p.name for p in (inbox / "done").iterdir())
    assert len(done) == 2 and any(n.endswith("_90-old.yaml") for n in done) \
        and any(n.endswith("_05-new.yaml") for n in done)


def test_inbox_active_file_without_queue_dir_goes_to_failed(queue_env):
    tmp = queue_env
    inbox = tmp / "inbox"
    (inbox / "active").mkdir(parents=True)
    lost = make_run(tmp, "lost")
    (inbox / "active" / "10-lost.yaml").write_text(yaml.safe_dump({"runs": [lost]}))
    # a finished queue for a *different* inbox file must not be mistaken for it
    other_qd = tmp / "runs" / "queue__20261106_000000"
    other_qd.mkdir(parents=True)
    (other_qd / "queue_state.yaml").write_text(yaml.safe_dump(
        {"queue_file": "x", "status": "finished", "inbox_file": "20-other.yaml"}))

    assert train_queue.main(["--inbox", str(inbox), "--inbox-once"]) == 0

    assert not (tmp / "markers" / "lost").exists()
    assert not list((inbox / "active").iterdir())
    assert not list((inbox / "done").iterdir())
    failed = [p.name for p in (inbox / "failed").iterdir()]
    assert len(failed) == 1 and failed[0].endswith("_10-lost.yaml") \
        and not failed[0].startswith("queue__")
    daemon = yaml.safe_load((inbox / "daemon.yaml").read_text())
    assert [(p["file"], p["status"]) for p in daemon["processed"]] == [("10-lost.yaml", "orphaned")]
    assert "queue_state.yaml" in daemon["processed"][0]["reason"]


def test_inbox_leaves_active_file_of_live_runner_alone(queue_env):
    import subprocess
    tmp = queue_env
    inbox = tmp / "inbox"
    busy = make_run(tmp, "busy")
    new = make_run(tmp, "new")
    live = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        strand_inbox_job(tmp, inbox, [busy], completed=[], lanes=[], pid=live.pid)
        (inbox / "20-new.yaml").write_text(yaml.safe_dump({"runs": [new]}))

        assert train_queue.main(["--inbox", str(inbox), "--inbox-once"]) == 0

        # another runner owns that queue: not relaunched, file stays in active/,
        # and the daemon still gets on with new work
        assert not (tmp / "markers" / "busy").exists()
        assert [p.name for p in (inbox / "active").iterdir()] == ["10-job.yaml"]
        assert (tmp / "markers" / "new").exists()
        assert len(list((inbox / "done").iterdir())) == 1
    finally:
        live.kill()
        live.wait()


def test_find_inbox_queue_dir_prefers_unfinished_then_newest(queue_env):
    tmp = queue_env
    runs_root = tmp / "runs"
    for name, status, inbox_file in [
        ("queue__20261101_000000", "finished", "a.yaml"),
        ("queue__20261102_000000", "running", "a.yaml"),
        ("queue__20261103_000000", "finished", "a.yaml"),
        ("queue__20261104_000000", "running", "b.yaml"),
    ]:
        (runs_root / name).mkdir(parents=True)
        (runs_root / name / "queue_state.yaml").write_text(yaml.safe_dump(
            {"queue_file": "x", "status": status, "inbox_file": inbox_file}))

    qd, state = train_queue.find_inbox_queue_dir("a.yaml")
    assert qd.name == "queue__20261102_000000" and state["status"] == "running"
    assert "queue_dir" not in state
    # all finished -> the newest (the daemon died between finishing and filing it)
    (runs_root / "queue__20261102_000000" / "queue_state.yaml").write_text(yaml.safe_dump(
        {"queue_file": "x", "status": "finished", "inbox_file": "a.yaml"}))
    assert train_queue.find_inbox_queue_dir("a.yaml")[0].name == "queue__20261103_000000"
    assert train_queue.find_inbox_queue_dir("zzz.yaml") == (None, None)


def test_resume_adopts_in_flight_lane_from_dead_runner(queue_env):
    """--resume on a queue whose runner was killed: the lane that was running
    (no completed entry yet) is retried from its checkpoint, not from scratch."""
    tmp = queue_env
    runs = [make_run(tmp, "ok"), make_run(tmp, "inflight")]
    queue_yaml = make_queue_yaml(tmp, runs)
    queue_dir = tmp / "runs" / "queue__prefab"
    queue_dir.mkdir(parents=True)
    _write_run_record(tmp, "runs/inflight__1__20261107_000100", Path("runs/queue__prefab"), 1)
    ckpt = make_checkpoint_dir(tmp, "runs/inflight__1__20261107_000100")
    state_path = queue_dir / "queue_state.yaml"
    state_path.write_text(yaml.safe_dump({
        "queue_file": queue_yaml,
        "started_at": "2026-11-07T00:00:00",
        "status": "running",
        "completed": [make_entry(0, "ok")],
        "lanes": [{"index": 1, "name": "inflight", "config": runs[1]["config"],
                   "pid": _dead_pid(), "started_at": "2026-11-07T00:01:00"}],
    }))

    train_queue.main(["--resume", str(state_path)])

    assert not (tmp / "markers" / "ok").exists()
    assert stub_argv(tmp, "inflight") == ["--resume", ckpt]
    final = yaml.safe_load(state_path.read_text())
    by_index = {e["index"]: e for e in final["completed"]}
    assert by_index[1]["status"] == "success" and by_index[1]["resumed_from"] == ckpt
    assert final["lanes"] == []


def test_adopt_dead_lanes_skips_live_training_process(queue_env):
    import subprocess
    tmp = queue_env
    live = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        _write_run_record(tmp, "runs/a__1__x", Path("runs/queue__x"), 0, pid=live.pid)
        state = {"completed": [], "hostname": __import__("socket").gethostname(),
                 "lanes": [{"index": 0, "name": "a", "config": "configs/a.yaml",
                            "pid": live.pid, "started_at": "2026-11-07T00:00:00"},
                           {"index": 1, "name": "b", "config": "configs/b.yaml",
                            "pid": _dead_pid(), "started_at": "2026-11-07T00:00:00"}]}
        still_alive = train_queue.adopt_dead_lanes(state, Path("runs/queue__x"))
        assert set(still_alive) == {0}
        assert [e["index"] for e in state["completed"]] == [1]
        entry = state["completed"][0]
        assert entry["status"] == "failed" and entry["run_dir"] is None
        assert entry["interrupted"]
        assert state["lanes"] == []
    finally:
        live.kill()
        live.wait()


# ---------------------------------------------------------------------------
# eval / oracle job kinds
# ---------------------------------------------------------------------------

def _ckpt(tmp_path, run="exp__1__20261101_120000"):
    ckpt = tmp_path / "runs" / run / "checkpoints" / "latest.pt"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    ckpt.write_bytes(b"pt")
    return f"runs/{run}/checkpoints/latest.pt"


class TestJobKinds:
    def test_eval_command_has_defaults_and_args(self, queue_env, monkeypatch):
        monkeypatch.undo()  # real build_cmd
        monkeypatch.chdir(queue_env)
        ckpt = _ckpt(queue_env)
        runs = train_queue._normalize_runs(
            [{"kind": "eval", "checkpoint": ckpt, "args": {"seed": 7, "label": "box"}}], "q.yaml")
        run = runs[0]
        assert run["name"] == "eval-exp__1__20261101_120000"
        cmd = train_queue.build_cmd(run)
        assert cmd[:4] == [sys.executable, "eval.py", "--checkpoint", ckpt]
        assert "--num-episodes" in cmd and cmd[cmd.index("--num-episodes") + 1] == "1000"
        assert "--deterministic" in cmd
        assert cmd[cmd.index("--seed") + 1] == "7" and cmd[cmd.index("--label") + 1] == "box"

    def test_eval_args_override_defaults_and_false_drops_flag(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        ckpt = _ckpt(tmp_path)
        run = train_queue._normalize_runs(
            [{"kind": "eval", "checkpoint": ckpt,
              "args": {"num_episodes": 200, "deterministic": False}}], "q")[0]
        cmd = train_queue.build_cmd(run)
        assert cmd[cmd.index("--num-episodes") + 1] == "200"
        assert "--deterministic" not in cmd

    def test_oracle_command_passes_config_and_extra_args(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        ckpt = _ckpt(tmp_path)
        (tmp_path / "c.yaml").write_text("exp_name: x")
        run = train_queue._normalize_runs(
            [{"kind": "oracle", "checkpoint": ckpt, "config": "c.yaml",
              "args": {"workers": 8, "num_games": 20}, "extra_args": ["--no-rescore"]}], "q")[0]
        cmd = train_queue.build_cmd(run)
        assert cmd[:6] == [sys.executable, "search_oracle.py", "--checkpoint", ckpt, "--config", "c.yaml"]
        assert cmd[cmd.index("--workers") + 1] == "8" and cmd[-1] == "--no-rescore"
        assert "--num-episodes" not in cmd  # eval defaults only apply to eval

    def test_args_to_flags(self):
        assert train_queue.args_to_flags(
            {"num_episodes": 5, "deterministic": True, "skip": False, "none": None, "k": [1, 2]}
        ) == ["--num-episodes", "5", "--deterministic", "--k", "1", "2"]

    @pytest.mark.parametrize("entry,msg", [
        ({"kind": "eval"}, "missing 'checkpoint'"),
        ({"kind": "eval", "checkpoint": "runs/nope/checkpoints/latest.pt"}, "checkpoint not found"),
        ({"kind": "bogus", "config": "c.yaml"}, "unknown kind"),
        ({"kind": "train"}, "missing 'config'"),
    ])
    def test_rejects_bad_entries(self, tmp_path, monkeypatch, capsys, entry, msg):
        monkeypatch.chdir(tmp_path)
        with pytest.raises(SystemExit):
            train_queue._normalize_runs([entry], "q.yaml")
        assert msg in capsys.readouterr().out

    def test_queue_file_roundtrips_job_fields(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        ckpt = _ckpt(tmp_path)
        (tmp_path / "configs").mkdir()
        (tmp_path / "configs" / "a.yaml").write_text("exp_name: a")
        runs = train_queue._normalize_runs(
            [{"config": "configs/a.yaml"},
             {"kind": "eval", "checkpoint": ckpt, "args": {"seed": 1}}], "q")
        qdir = tmp_path / "queue"; qdir.mkdir()
        path = train_queue.write_queue_file(qdir, runs)
        reloaded = train_queue.load_queue(str(path))
        assert reloaded[0] == {"name": "a", "config": "configs/a.yaml", "kind": "train"}
        assert reloaded[1]["kind"] == "eval" and reloaded[1]["checkpoint"] == ckpt
        assert reloaded[1]["args"] == {"seed": 1} and reloaded[1]["config"] is None

    def test_eval_job_runs_through_the_queue(self, queue_env, monkeypatch):
        """An eval entry runs its command, is attributed to the checkpoint's
        run dir, carries kind/checkpoint in the state, and never 'resumes'."""
        tmp = queue_env
        ckpt = _ckpt(tmp)
        stub = tmp / "stub.py"
        monkeypatch.setattr(
            train_queue, "build_cmd",
            lambda run, resume_from=None: [sys.executable, str(stub), run["config"] or "configs/ev.yaml"])
        make_run(tmp, "ev")
        make_run(tmp, "tr")
        qfile = tmp / "q.yaml"
        qfile.write_text(yaml.safe_dump({"runs": [
            {"name": "tr", "config": "configs/tr.yaml"},
            {"name": "ev", "kind": "eval", "checkpoint": ckpt, "args": {"seed": 3}}]}))
        assert train_queue.main([str(qfile)]) == 0
        state, state_path = read_state(tmp)
        ev = next(e for e in state["completed"] if e["name"] == "ev")
        assert ev["status"] == "success" and ev["kind"] == "eval" and ev["checkpoint"] == ckpt
        assert ev["run_dir"] == "runs/exp__1__20261101_120000" and ev["stats"] is None
        assert ev["config"] is None
        tr = next(e for e in state["completed"] if e["name"] == "tr")
        assert "kind" not in tr
        assert train_queue.resume_checkpoint(ev) is None
        saved = yaml.safe_load((state_path.parent / "queue.yaml").read_text())["runs"]
        assert saved[1]["kind"] == "eval" and saved[1]["args"] == {"seed": 3}



# ---------------------------------------------------------------------------
# dependent entries: `evals:` on a training entry, `after:` on eval/oracle
# ---------------------------------------------------------------------------

def _dep_build_cmd(stub):
    """build_cmd stand-in that runs the stub and records the resolved checkpoint
    in the stub's argv marker (so a test can see what a dependent launched with)."""
    return lambda run, resume_from=None: (
        [sys.executable, str(stub), run["config"] or "configs/ev.yaml",
         "--checkpoint", str(run.get("checkpoint"))])


class TestDependentEntries:
    def test_evals_expand_after_parent_and_roundtrip(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        (tmp_path / "configs").mkdir()
        for n in ("a", "b", "x"):
            (tmp_path / "configs" / f"{n}.yaml").write_text(f"exp_name: {n}")
        runs = train_queue._normalize_runs(
            [{"config": "configs/a.yaml", "evals": {"seeds": [1, 2], "label": "final"}},
             {"config": "configs/b.yaml"},
             {"kind": "oracle", "after": "b", "args": {"workers": 4}},
             {"config": "configs/x.yaml", "evals": [{"seed": 5}, {"num_episodes": 10}]}], "q")
        assert [r["name"] for r in runs] == ["a", "eval-a-s1", "eval-a-s2", "b", "oracle-b",
                                             "x", "eval-x-s5", "eval-x-2"]
        assert runs[1] == {"name": "eval-a-s1", "kind": "eval", "after": "a", "checkpoint": None,
                           "config": None, "args": {"seed": 1, "label": "final"}}
        assert "evals" not in runs[0]
        cmd = train_queue.build_cmd(runs[1])
        assert cmd[cmd.index("--checkpoint") + 1] == "<a>/checkpoints/latest.pt"
        assert cmd[cmd.index("--seed") + 1] == "1" and "--deterministic" in cmd
        assert train_queue.run_target(runs[4]) == "after b"
        qdir = tmp_path / "queue"; qdir.mkdir()
        reloaded = train_queue.load_queue(str(train_queue.write_queue_file(qdir, runs)))
        assert [r["name"] for r in reloaded] == [r["name"] for r in runs]
        assert reloaded[1]["after"] == "a" and reloaded[1]["checkpoint"] is None
        assert reloaded[4]["kind"] == "oracle" and reloaded[4]["after"] == "b"

    @pytest.mark.parametrize("entries,msg", [
        ([{"kind": "eval", "after": "nope"}], "must name exactly one training entry"),
        ([{"config": "configs/a.yaml"},
          {"kind": "eval", "after": "a", "checkpoint": "CKPT"}], "both 'checkpoint' and 'after'"),
        ([{"config": "configs/a.yaml", "after": "a"}], "takes 'after' and 'checkpoint_field' together"),
        ([{"kind": "eval", "checkpoint": "CKPT", "evals": {"seeds": [1]}}],
         "'evals' belongs on a training entry"),
        ([{"config": "configs/a.yaml", "evals": "s1"}], "'evals' must be a mapping"),
        ([{"config": "configs/a.yaml", "evals": {"seeds": []}}], "'evals.seeds' must be a non-empty"),
        ([{"name": "a", "config": "configs/a.yaml"}, {"name": "a", "config": "configs/a.yaml"},
          {"kind": "eval", "after": "a"}], "(found 2)"),
    ])
    def test_rejects_bad_dependencies(self, tmp_path, monkeypatch, capsys, entries, msg):
        monkeypatch.chdir(tmp_path)
        (tmp_path / "configs").mkdir()
        (tmp_path / "configs" / "a.yaml").write_text("exp_name: a")
        ckpt = _ckpt(tmp_path)
        for e in entries:
            if e.get("checkpoint") == "CKPT":
                e["checkpoint"] = ckpt
        with pytest.raises(SystemExit):
            train_queue._normalize_runs(entries, "q.yaml")
        assert msg in capsys.readouterr().out

    def test_dependent_launches_when_parent_succeeds_before_later_entries(self, queue_env, monkeypatch):
        """[tr + evals, tr2] at one lane: tr, then its eval (resolved to tr's
        latest.pt), then tr2 -- the eval takes precedence over later training."""
        tmp = queue_env
        monkeypatch.setattr(train_queue, "build_cmd", _dep_build_cmd(tmp / "stub.py"))
        make_run(tmp, "tr"); make_run(tmp, "tr2"); make_run(tmp, "ev")
        queue_dir = Path("runs/queue__dep")
        _write_run_record(tmp, "runs/tr__1__20261108_000000", queue_dir, 0)
        _ckpt(tmp, "tr__1__20261108_000000")
        qfile = make_queue_yaml(tmp, [
            {"name": "tr", "config": "configs/tr.yaml", "evals": {"seeds": [1], "label": "final"}},
            {"name": "tr2", "config": "configs/tr2.yaml"}])
        assert train_queue.main([str(qfile), "--queue-dir", str(queue_dir)]) == 0
        assert marker_time(tmp, "tr") < marker_time(tmp, "ev") < marker_time(tmp, "tr2")
        argv = eval((tmp / "markers" / "ev.argv").read_text())
        assert argv[argv.index("--checkpoint") + 1] == "runs/tr__1__20261108_000000/checkpoints/latest.pt"
        state = yaml.safe_load((tmp / queue_dir / "queue_state.yaml").read_text())
        ev = next(e for e in state["completed"] if e["name"] == "eval-tr-s1")
        assert ev["status"] == "success" and ev["kind"] == "eval"
        assert ev["checkpoint"] == "runs/tr__1__20261108_000000/checkpoints/latest.pt"
        assert ev["run_dir"] == "runs/tr__1__20261108_000000"
        saved = yaml.safe_load((tmp / queue_dir / "queue.yaml").read_text())["runs"]
        assert saved[1]["after"] == "tr" and "checkpoint" not in saved[1]

    def test_dependents_fail_when_parent_fails_or_has_no_run_dir(self, queue_env, monkeypatch, capsys):
        tmp = queue_env
        monkeypatch.setattr(train_queue, "build_cmd", _dep_build_cmd(tmp / "stub.py"))
        make_run(tmp, "bad", exit_code=1); make_run(tmp, "norec"); make_run(tmp, "ev")
        qfile = make_queue_yaml(tmp, [
            {"name": "bad", "config": "configs/bad.yaml", "evals": {"seeds": [1, 2]}},
            {"name": "norec", "config": "configs/norec.yaml"},   # succeeds, but no run.json
            {"kind": "eval", "after": "norec", "args": {"seed": 1}}])
        assert train_queue.main([str(qfile), "--parallel", "2"]) == 0
        assert not (tmp / "markers" / "ev").exists()
        state, _ = read_state(tmp)
        by_name = {e["name"]: e for e in state["completed"]}
        assert len(by_name) == 5
        for n in ("eval-bad-s1", "eval-bad-s2"):
            assert by_name[n]["status"] == "failed" and by_name[n]["skipped"] == "parent bad failed"
            assert by_name[n]["kind"] == "eval" and by_name[n]["checkpoint"] is None
        assert by_name["eval-norec-s1"]["skipped"] == "run dir of parent norec unknown"
        out = capsys.readouterr().out
        assert "eval-bad-s1: skipped -- parent bad failed" in out
        assert "1/5 succeeded, 4 failed" in out
        # a resume retries the parent and, with it, the dependents
        state_path = next(tmp.glob("runs/queue__*/queue_state.yaml"))
        train_queue.main(["--resume", str(state_path), "--dry-run"])
        assert capsys.readouterr().out.count("(RETRY)") == 4

    def test_dry_run_creates_no_queue_dir(self, tmp_path, monkeypatch, capsys):
        monkeypatch.chdir(tmp_path)
        (tmp_path / "configs").mkdir()
        (tmp_path / "configs" / "tr.yaml").write_text("exp_name: tr")
        qfile = tmp_path / "q.yaml"
        qfile.write_text(yaml.safe_dump({"runs": [
            {"config": "configs/tr.yaml", "evals": {"seeds": [1]}}]}))
        assert train_queue.main([str(qfile), "--dry-run"]) == 0
        out = capsys.readouterr().out
        assert "[2/2] eval-tr-s1 (PENDING)" in out and "<tr>/checkpoints/latest.pt" in out
        assert not list(tmp_path.glob("runs/queue__*"))


class TestDependencyHardening:
    @pytest.mark.parametrize("entries,msg", [
        ([{"name": "../x", "config": "configs/a.yaml"}], "must not contain path separators"),
        ([{"name": "sub/x", "config": "configs/a.yaml"}], "must not contain path separators"),
        ([{"kind": "eval", "checkpoint": "CKPT", "args": {"checkpoint": "other.pt"}}],
         "set ['checkpoint'] as entry fields, not under 'args'"),
        ([{"config": "configs/a.yaml"},
          {"kind": "eval", "after": "a", "args": {"config": "x.yaml", "seed": 1}}],
         "set ['config'] as entry fields"),
    ])
    def test_rejects_path_like_names_and_arg_overrides(self, tmp_path, monkeypatch, capsys, entries, msg):
        monkeypatch.chdir(tmp_path)
        (tmp_path / "configs").mkdir()
        (tmp_path / "configs" / "a.yaml").write_text("exp_name: a")
        ckpt = _ckpt(tmp_path)
        for e in entries:
            if e.get("checkpoint") == "CKPT":
                e["checkpoint"] = ckpt
        with pytest.raises(SystemExit):
            train_queue._normalize_runs(entries, "q.yaml")
        assert msg in capsys.readouterr().out

    def test_run_dirs_outside_runs_are_refused(self, tmp_path, monkeypatch):
        """A run_dir read back from a queue_state.yaml (possibly synced from
        another machine) only yields a checkpoint if it lives under runs/."""
        monkeypatch.chdir(tmp_path)
        outside = tmp_path / "elsewhere" / "checkpoints"
        outside.mkdir(parents=True)
        (outside / "latest.pt").write_bytes(b"pt")
        _ckpt(tmp_path, "ok__1__x")
        assert train_queue.within_runs("runs/ok__1__x") is True
        assert train_queue.within_runs("runs/../elsewhere") is False
        assert train_queue.within_runs(str(tmp_path / "elsewhere")) is False
        runs = [{"name": "tr", "kind": "train", "config": "c.yaml"},
                {"name": "ev", "kind": "eval", "after": "tr", "checkpoint": None, "config": None}]
        results = [{"index": 0, "status": "success", "run_dir": str(tmp_path / "elsewhere")}]
        verdict, reason = train_queue.dependency_status(runs[1], runs, results, [], [])
        assert verdict == "fail" and reason.startswith("run dir of parent tr is outside runs/")
        results = [{"index": 0, "status": "success", "run_dir": "runs/ok__1__x"}]
        assert train_queue.dependency_status(runs[1], runs, results, [], []) == (
            "ready", "runs/ok__1__x/checkpoints/latest.pt")
        assert train_queue.resume_checkpoint(
            {"kind": "train", "run_dir": str(tmp_path / "elsewhere")}) is None
        assert train_queue.resume_checkpoint(
            {"kind": "train", "run_dir": "runs/ok__1__x"}) == "runs/ok__1__x/checkpoints/latest.pt"


# ---------------------------------------------------------------------------
# chained training entries: `after` + `checkpoint_field` on a training entry
# ---------------------------------------------------------------------------

CHAIN_STUB = """\
import json, os, sys, time, yaml
from pathlib import Path

# argv is the real build_cmd's after the script: train_ppo.py --config X
# [--resume C], or eval.py --checkpoint C ... (no --config: the ev marker).
args = sys.argv[1:]
cfg = yaml.safe_load(open(args[args.index("--config") + 1] if "--config" in args
                          else "configs/ev.yaml"))
Path("markers").mkdir(exist_ok=True)
(Path("markers") / cfg["marker"]).write_text(repr(time.monotonic()))
(Path("markers") / (cfg["marker"] + ".argv")).write_text(repr(sys.argv[1:]))
(Path("markers") / (cfg["marker"] + ".env")).write_text(json.dumps(
    {k: v for k, v in os.environ.items() if k.startswith("MEGAMEK_QUEUE_")}))
time.sleep(cfg.get("sleep", 0))
sys.exit(cfg.get("exit_code", 0))
"""


def _chain_build_cmd(stub):
    """The real build_cmd with only the script (train_ppo.py / eval.py)
    swapped for the stub, so the chain branch of build_cmd is what runs."""
    def build(run, resume_from=None):
        cmd = REAL_BUILD_CMD(run, resume_from)
        assert cmd[1] in ("train_ppo.py", *train_queue.JOB_SCRIPTS.values())
        return [cmd[0], str(stub), *cmd[2:]]
    return build


@pytest.fixture
def chain_queue(queue_env, monkeypatch):
    tmp = queue_env
    (tmp / "chain_stub.py").write_text(CHAIN_STUB)
    monkeypatch.setattr(train_queue, "build_cmd", _chain_build_cmd(tmp / "chain_stub.py"))
    return tmp


def _pred_entry(name="pred", after="aux", **extra):
    return {"name": name, "config": f"configs/{name}.yaml", "after": after,
            "checkpoint_field": "predicted_reply_channels", **extra}


def _sha(path):
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class TestChainedTraining:
    def test_normalize_accepts_and_roundtrips(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        (tmp_path / "configs").mkdir()
        for n in ("aux", "pred"):
            (tmp_path / "configs" / f"{n}.yaml").write_text(f"exp_name: {n}")
        runs = train_queue._normalize_runs(
            [{"name": "aux", "config": "configs/aux.yaml"},
             _pred_entry(evals={"seeds": [1]})], "q")
        assert [r["name"] for r in runs] == ["aux", "pred", "eval-pred-s1"]
        assert runs[1]["kind"] == "train" and runs[1]["after"] == "aux"
        assert runs[1]["checkpoint_field"] == "predicted_reply_channels"
        assert runs[2]["after"] == "pred"
        qdir = tmp_path / "queue"; qdir.mkdir()
        reloaded = train_queue.load_queue(str(train_queue.write_queue_file(qdir, runs)))
        assert reloaded[1]["after"] == "aux"
        assert reloaded[1]["checkpoint_field"] == "predicted_reply_channels"
        assert "checkpoint" not in reloaded[1] and "chain" not in reloaded[1]

    @pytest.mark.parametrize("entries,msg", [
        ([{"name": "aux", "config": "configs/aux.yaml"},
          {"name": "pred", "config": "configs/pred.yaml", "checkpoint_field": "seed"}],
         "takes 'after' and 'checkpoint_field' together"),
        ([{"name": "aux", "config": "configs/aux.yaml"},
          _pred_entry(checkpoint_field="no_such_field")], "is not a MegaMekConfig field"),
        ([{"name": "aux", "config": "configs/aux.yaml"},
          {"kind": "eval", "after": "aux", "checkpoint_field": "seed"}],
         "'checkpoint_field' is for training entries"),
        ([_pred_entry("aux", after="pred"), _pred_entry("pred", after="aux")], "form a cycle"),
        ([_pred_entry("pred", after="pred")], "form a cycle"),
        ([_pred_entry("pred", after="nope")], "must name exactly one training entry"),
    ])
    def test_rejects_bad_chains(self, tmp_path, monkeypatch, capsys, entries, msg):
        monkeypatch.chdir(tmp_path)
        (tmp_path / "configs").mkdir()
        for n in ("aux", "pred"):
            (tmp_path / "configs" / f"{n}.yaml").write_text(f"exp_name: {n}")
        with pytest.raises(SystemExit):
            train_queue._normalize_runs(entries, "q.yaml")
        assert msg in capsys.readouterr().out

    def test_blocked_until_parent_succeeds(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        _ckpt(tmp_path, "aux__1__x")
        runs = [{"name": "aux", "kind": "train", "config": "c.yaml"},
                {"name": "pred", "kind": "train", "config": "p.yaml", "after": "aux",
                 "checkpoint_field": "predicted_reply_channels"}]
        assert train_queue.dependency_status(runs[1], runs, [], [], [0, 1]) == ("wait", None)
        assert train_queue.dependency_status(
            runs[1], runs, [], [{"index": 0}], [1]) == ("wait", None)
        failed = [{"index": 0, "status": "failed", "run_dir": "runs/aux__1__x"}]
        assert train_queue.dependency_status(runs[1], runs, failed, [], [1]) == (
            "fail", "parent aux failed")
        ok = [{"index": 0, "status": "success", "run_dir": "runs/aux__1__x"}]
        assert train_queue.dependency_status(runs[1], runs, ok, [], [1]) == (
            "ready", "runs/aux__1__x/checkpoints/latest.pt")

    def test_chain_runs_with_config_copy_and_provenance(self, chain_queue):
        """[aux (slow), pred after aux + eval, free] at two lanes: free starts
        while pred waits; pred starts after aux, trains from a copy of its
        config with the field set to aux's latest.pt; the provenance lands in
        queue_state.yaml and the child's MEGAMEK_QUEUE_* environment."""
        tmp = chain_queue
        make_run(tmp, "aux", sleep=0.5); make_run(tmp, "free"); make_run(tmp, "ev")
        (tmp / "configs" / "pred.yaml").write_text(yaml.safe_dump(
            {"marker": "pred", "exp_name": "pred", "seed": 7,
             "predicted_reply_channels": "placeholder.pt"}, sort_keys=False))
        queue_dir = Path("runs/queue__chain")
        _write_run_record(tmp, "runs/aux__1__20261130_000000", queue_dir, 0)
        aux_ckpt = _ckpt(tmp, "aux__1__20261130_000000")
        (tmp / aux_ckpt).write_bytes(b"predictor weights")
        _write_run_record(tmp, "runs/pred__7__20261130_000100", queue_dir, 1)
        _ckpt(tmp, "pred__7__20261130_000100")
        qfile = make_queue_yaml(tmp, [
            {"name": "aux", "config": "configs/aux.yaml"},
            _pred_entry(evals={"seeds": [1]}),
            {"name": "free", "config": "configs/free.yaml"}])
        assert train_queue.main([qfile, "--parallel", "2", "--queue-dir", str(queue_dir)]) == 0
        aux_sha = _sha(tmp / aux_ckpt)
        (tmp / aux_ckpt).write_bytes(b"parent resumed later")  # latest.pt is mutable

        assert marker_time(tmp, "free") < marker_time(tmp, "pred")
        assert marker_time(tmp, "aux") < marker_time(tmp, "pred") < marker_time(tmp, "ev")
        copy = tmp / queue_dir / "configs" / "01_pred.yaml"
        ckpt_copy = str(queue_dir / "checkpoints" / "01_aux.pt")
        # the real build_cmd's chain branch: --config <the launch copy>
        assert stub_argv(tmp, "pred") == ["--config", str(queue_dir / "configs" / "01_pred.yaml")]
        assert (tmp / ckpt_copy).read_bytes() == b"predictor weights"
        assert not list((tmp / queue_dir / "checkpoints").glob(".*tmp"))
        text = copy.read_text()
        assert text.startswith("# Written by train_queue.py at launch: configs/pred.yaml")
        assert aux_sha in text and aux_ckpt in text
        cfg = yaml.safe_load(text)
        assert cfg == {"marker": "pred", "exp_name": "pred", "seed": 7,
                       "predicted_reply_channels": ckpt_copy,
                       "predicted_reply_channels_sha256": aux_sha}
        # the source config is untouched
        assert yaml.safe_load((tmp / "configs" / "pred.yaml").read_text())[
            "predicted_reply_channels"] == "placeholder.pt"

        state = yaml.safe_load((tmp / queue_dir / "queue_state.yaml").read_text())
        by_name = {e["name"]: e for e in state["completed"]}
        pred = by_name["pred"]
        assert pred["status"] == "success" and "kind" not in pred
        assert pred["config"] == "configs/pred.yaml"
        assert {k: pred[k] for k in train_queue.CHAIN_KEYS} == {
            "after": "aux", "checkpoint_field": "predicted_reply_channels",
            "launch_config": str(queue_dir / "configs" / "01_pred.yaml"),
            "parent_run_dir": "runs/aux__1__20261130_000000",
            "parent_checkpoint": ckpt_copy,
            "parent_checkpoint_source": aux_ckpt,
            "parent_checkpoint_sha256": aux_sha}
        assert pred["run_dir"] == "runs/pred__7__20261130_000100"
        # the pred run's eval takes the pred run's checkpoint
        assert by_name["eval-pred-s1"]["checkpoint"] == "runs/pred__7__20261130_000100/checkpoints/latest.pt"
        # plain entries keep their old state shape
        assert not set(train_queue.CHAIN_KEYS) & set(by_name["aux"])
        env = __import__("json").loads((tmp / "markers" / "pred.env").read_text())
        assert env["MEGAMEK_QUEUE_AFTER"] == "aux"
        assert env["MEGAMEK_QUEUE_PARENT_SHA256"] == aux_sha
        assert env["MEGAMEK_QUEUE_PARENT_CHECKPOINT"] == ckpt_copy
        assert env["MEGAMEK_QUEUE_PARENT_CHECKPOINT_SOURCE"] == aux_ckpt
        assert env["MEGAMEK_QUEUE_PARENT_RUN"] == "runs/aux__1__20261130_000000"
        free_env = __import__("json").loads((tmp / "markers" / "free.env").read_text())
        assert not set(train_queue.CHAIN_ENV_VARS) & set(free_env)

    def test_queue_info_carries_the_chain(self, monkeypatch):
        from megamek_gym import run_records
        for k in train_queue.CHAIN_ENV_VARS:
            monkeypatch.delenv(k, raising=False)
        monkeypatch.setenv("MEGAMEK_QUEUE_DIR", "runs/queue__x")
        assert "after" not in run_records.queue_info_from_env()
        chain = {"after": "aux", "checkpoint_field": "predicted_reply_channels",
                 "launch_config": "runs/queue__x/configs/01_pred.yaml",
                 "parent_run_dir": "runs/aux__1__x",
                 "parent_checkpoint": "runs/queue__x/checkpoints/01_aux.pt",
                 "parent_checkpoint_source": "runs/aux__1__x/checkpoints/latest.pt",
                 "parent_checkpoint_sha256": "ab" * 32}
        for k, v in train_queue.chain_env(chain).items():
            monkeypatch.setenv(k, v)
        after = run_records.queue_info_from_env()["after"]
        assert after == {"name": "aux", **{k: v for k, v in chain.items() if k != "after"}}

    def test_parent_failure_skips_the_chain(self, chain_queue, capsys):
        tmp = chain_queue
        make_run(tmp, "aux", exit_code=1); make_run(tmp, "pred"); make_run(tmp, "ev")
        qfile = make_queue_yaml(tmp, [
            {"name": "aux", "config": "configs/aux.yaml"},
            _pred_entry(evals={"seeds": [1]})])
        assert train_queue.main([qfile]) == 0
        assert not (tmp / "markers" / "pred").exists()
        state, state_path = read_state(tmp)
        by_name = {e["name"]: e for e in state["completed"]}
        assert by_name["pred"]["status"] == "failed"
        assert by_name["pred"]["skipped"] == "parent aux failed"
        assert by_name["pred"]["after"] == "aux"
        assert by_name["pred"]["checkpoint_field"] == "predicted_reply_channels"
        assert "parent_checkpoint" not in by_name["pred"]
        assert by_name["eval-pred-s1"]["skipped"] == "parent pred failed"
        out = capsys.readouterr().out
        assert "pred: skipped -- parent aux failed" in out
        assert not list(tmp.glob("runs/queue__*/configs"))
        assert not list(tmp.glob("runs/queue__*/checkpoints"))
        train_queue.main(["--resume", str(state_path), "--dry-run"])
        assert capsys.readouterr().out.count("(RETRY)") == 3

    def test_resume_relaunches_dead_child_from_its_checkpoint(self, chain_queue):
        """The runner died with the chained child in flight (daemon restart):
        the parent stays done, the child resumes from its own latest.pt with a
        new config copy (`_a2`, the first attempt's left as it was) that reuses
        the first attempt's checkpoint copy -- not the parent's latest.pt,
        which has changed since. Records stay repo-relative although --resume
        names the state file absolutely."""
        tmp = chain_queue
        runs = [make_run(tmp, "aux"), _pred_entry()]
        make_run(tmp, "pred")
        queue_yaml = make_queue_yaml(tmp, runs)
        queue_dir = Path("runs/queue__prefab")
        (tmp / queue_dir / "configs").mkdir(parents=True)
        aux_ckpt = _ckpt(tmp, "aux__1__20261130_000000")
        first_copy = queue_dir / "checkpoints" / "01_aux.pt"
        (tmp / first_copy).parent.mkdir()
        (tmp / first_copy).write_bytes(b"predictor at the first launch")
        (tmp / aux_ckpt).write_bytes(b"parent latest.pt, changed since")
        first_config = queue_dir / "configs" / "01_pred.yaml"
        (tmp / first_config).write_text("# first attempt\n")
        _write_run_record(tmp, "runs/pred__1__20261130_000100", queue_dir, 1)
        pred_ckpt = make_checkpoint_dir(tmp, "runs/pred__1__20261130_000100")
        state_path = tmp / queue_dir / "queue_state.yaml"
        first_sha = _sha(tmp / first_copy)
        state_path.write_text(yaml.safe_dump({
            "queue_file": queue_yaml, "started_at": "2026-11-30T00:00:00", "status": "running",
            "completed": [make_entry(0, "aux", run_dir="runs/aux__1__20261130_000000")],
            "lanes": [{"index": 1, "name": "pred", "config": "configs/pred.yaml",
                       "pid": _dead_pid(), "started_at": "2026-11-30T00:01:00",
                       "after": "aux", "checkpoint_field": "predicted_reply_channels",
                       "launch_config": str(first_config),
                       "parent_run_dir": "runs/aux__1__20261130_000000",
                       "parent_checkpoint": str(first_copy),
                       "parent_checkpoint_source": aux_ckpt,
                       "parent_checkpoint_sha256": first_sha}]}))

        train_queue.main(["--resume", str(state_path)])

        assert not (tmp / "markers" / "aux").exists()
        second_config = str(queue_dir / "configs" / "01_pred_a2.yaml")
        assert stub_argv(tmp, "pred") == ["--config", second_config, "--resume", pred_ckpt]
        assert (tmp / first_config).read_text() == "# first attempt\n"
        cfg = yaml.safe_load((tmp / second_config).read_text())
        assert cfg["predicted_reply_channels"] == str(first_copy)
        assert cfg["predicted_reply_channels_sha256"] == first_sha
        assert sorted(p.name for p in (tmp / queue_dir / "checkpoints").iterdir()) == ["01_aux.pt"]
        final = yaml.safe_load(state_path.read_text())
        pred = next(e for e in final["completed"] if e["index"] == 1)
        assert pred["status"] == "success" and pred["resumed_from"] == pred_ckpt
        assert pred["launch_config"] == second_config
        assert pred["parent_checkpoint"] == str(first_copy)
        assert pred["parent_checkpoint_source"] == aux_ckpt
        assert pred["parent_checkpoint_sha256"] == first_sha

    def test_retry_with_a_damaged_copy_copies_again_under_a_new_name(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        (tmp_path / "configs").mkdir()
        (tmp_path / "configs" / "pred.yaml").write_text("exp_name: pred\n")
        aux_ckpt = _ckpt(tmp_path, "aux__1__x")
        qdir = Path("runs/queue__r")
        run = {"name": "pred", "config": "configs/pred.yaml", "after": "aux",
               "checkpoint_field": "predicted_reply_channels"}
        first = train_queue.prepare_chained_config(run, 1, qdir, aux_ckpt)
        assert first["parent_checkpoint"] == "runs/queue__r/checkpoints/01_aux.pt"
        assert first["launch_config"] == "runs/queue__r/configs/01_pred.yaml"
        Path(first["parent_checkpoint"]).write_bytes(b"truncated")
        second = train_queue.prepare_chained_config(run, 1, qdir, aux_ckpt, prior=first)
        assert second["parent_checkpoint"] == "runs/queue__r/checkpoints/01_aux_a2.pt"
        assert second["launch_config"] == "runs/queue__r/configs/01_pred_a2.yaml"
        assert second["parent_checkpoint_sha256"] == _sha(aux_ckpt)
        assert Path(first["launch_config"]).exists()
        # a prior that points at a live latest.pt (not a queue-dir copy) is not reused
        third = train_queue.prepare_chained_config(
            run, 1, qdir, aux_ckpt, prior={**second, "parent_checkpoint": aux_ckpt})
        assert third["parent_checkpoint"] == "runs/queue__r/checkpoints/01_aux_a3.pt"

    def test_build_cmd_trains_from_the_launch_config(self):
        run = {"name": "pred", "kind": "train", "config": "configs/pred.yaml", "after": "aux",
               "checkpoint_field": "predicted_reply_channels",
               "chain": {"launch_config": "runs/queue__x/configs/01_pred.yaml"}}
        assert REAL_BUILD_CMD(run)[1:] == [
            "train_ppo.py", "--config", "runs/queue__x/configs/01_pred.yaml"]
        assert REAL_BUILD_CMD(run, "runs/pred__1__x/checkpoints/latest.pt")[1:] == [
            "train_ppo.py", "--config", "runs/queue__x/configs/01_pred.yaml",
            "--resume", "runs/pred__1__x/checkpoints/latest.pt"]
        plain = {k: v for k, v in run.items() if k != "chain"}
        assert REAL_BUILD_CMD(plain)[1:] == ["train_ppo.py", "--config", "configs/pred.yaml"]

    def test_adopt_dead_lanes_keeps_the_chain(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        chain = {"after": "aux", "checkpoint_field": "predicted_reply_channels",
                 "launch_config": "runs/queue__x/configs/01_pred.yaml",
                 "parent_run_dir": "runs/aux__1__x",
                 "parent_checkpoint": "runs/queue__x/checkpoints/01_aux.pt",
                 "parent_checkpoint_source": "runs/aux__1__x/checkpoints/latest.pt",
                 "parent_checkpoint_sha256": "ab" * 32}
        assert set(chain) == set(train_queue.CHAIN_KEYS)
        state = {"completed": [], "lanes": [{"index": 1, "name": "pred",
                                             "config": "configs/pred.yaml", "pid": _dead_pid(),
                                             "started_at": "2026-11-30T00:01:00", **chain}]}
        assert train_queue.adopt_dead_lanes(state, Path("runs/queue__x")) == {}
        entry = state["completed"][0]
        assert {k: entry[k] for k in train_queue.CHAIN_KEYS} == chain
        assert "kind" not in entry and entry["status"] == "failed"

    def test_children_wait_for_a_parent_that_outlived_the_runner(self, chain_queue):
        """The runner died while the parent's trainer was still running: on
        --resume the parent is not relaunched, and its chained child and eval
        dependent wait for it (they used to be skipped at once as 'not run by
        this queue'), then launch on its checkpoint once its run.json says
        completed."""
        import json
        import subprocess
        import threading
        tmp = chain_queue
        runs = [make_run(tmp, "aux"), _pred_entry(),
                {"kind": "eval", "name": "eval-aux", "after": "aux"}]
        make_run(tmp, "pred"); make_run(tmp, "ev")
        queue_yaml = make_queue_yaml(tmp, runs)
        queue_dir = Path("runs/queue__prefab")
        (tmp / queue_dir).mkdir(parents=True)
        aux_dir = "runs/aux__1__20261130_000000"
        aux_ckpt = _ckpt(tmp, "aux__1__20261130_000000")
        done_record = json.dumps({"status": "completed",
                                  "queue": {"queue_dir": str(queue_dir), "index": 0}})
        # the parent's trainer: finishes ~1 s into the resumed queue
        parent = subprocess.Popen([sys.executable, "-c",
                                   "import sys, time; time.sleep(1.0); "
                                   "open(sys.argv[1], 'w').write(sys.argv[2])",
                                   str(tmp / aux_dir / "run.json"), done_record])
        _write_run_record(tmp, aux_dir, queue_dir, 0, status="running", pid=parent.pid)
        reaper = threading.Thread(target=parent.wait)  # no zombie: pid really gone
        reaper.start()
        state_path = tmp / queue_dir / "queue_state.yaml"
        state_path.write_text(yaml.safe_dump({
            "queue_file": queue_yaml, "started_at": "2026-11-30T00:00:00", "status": "running",
            "hostname": __import__("socket").gethostname(), "completed": [],
            "lanes": [{"index": 0, "name": "aux", "config": "configs/aux.yaml",
                       "pid": parent.pid, "started_at": "2026-11-30T00:00:00"}]}))
        try:
            train_queue.main(["--resume", str(state_path), "--parallel", "2"])
        finally:
            reaper.join(timeout=10)
        assert not (tmp / "markers" / "aux").exists()  # never relaunched
        assert (tmp / "markers" / "pred").exists() and (tmp / "markers" / "ev").exists()
        final = yaml.safe_load(state_path.read_text())
        by_name = {e["name"]: e for e in final["completed"]}
        assert by_name["aux"]["status"] == "success" and by_name["aux"]["outlived_runner"]
        assert by_name["aux"]["run_dir"] == aux_dir
        assert by_name["pred"]["status"] == "success"
        assert by_name["pred"]["parent_checkpoint_source"] == aux_ckpt
        assert by_name["eval-aux"]["status"] == "success"
        assert by_name["eval-aux"]["checkpoint"] == aux_ckpt
        assert final["lanes"] == []

    @pytest.mark.parametrize("final_status", ["failed", "crashed", "aborted"])
    def test_outlived_parent_whose_run_json_is_not_completed_is_not_success(
            self, chain_queue, final_status):
        """The parent's trainer outlived the dead runner and then wrote a
        terminal status other than ``completed``: its entry is failed (not
        counted as success), it is not relaunched in that pass, and its
        chained child and eval dependent are skipped."""
        import json
        import subprocess
        import threading
        tmp = chain_queue
        runs = [make_run(tmp, "aux"), _pred_entry(),
                {"kind": "eval", "name": "eval-aux", "after": "aux"}]
        make_run(tmp, "pred"); make_run(tmp, "ev")
        queue_yaml = make_queue_yaml(tmp, runs)
        queue_dir = Path("runs/queue__prefab")
        (tmp / queue_dir).mkdir(parents=True)
        aux_dir = "runs/aux__1__20261130_000000"
        _ckpt(tmp, "aux__1__20261130_000000")
        final = json.dumps({"status": final_status,
                            "queue": {"queue_dir": str(queue_dir), "index": 0}})
        # stays alive after writing the terminal status: the watch ends on the
        # record, not on the pid
        parent = subprocess.Popen([sys.executable, "-c",
                                   "import sys, time; time.sleep(1.0); "
                                   "open(sys.argv[1], 'w').write(sys.argv[2]); time.sleep(30)",
                                   str(tmp / aux_dir / "run.json"), final])
        _write_run_record(tmp, aux_dir, queue_dir, 0, status="running", pid=parent.pid)
        state_path = tmp / queue_dir / "queue_state.yaml"
        state_path.write_text(yaml.safe_dump({
            "queue_file": queue_yaml, "started_at": "2026-11-30T00:00:00", "status": "running",
            "hostname": __import__("socket").gethostname(), "completed": [],
            "lanes": [{"index": 0, "name": "aux", "config": "configs/aux.yaml",
                       "pid": parent.pid, "started_at": "2026-11-30T00:00:00"}]}))
        t0 = time.monotonic()
        try:
            train_queue.main(["--resume", str(state_path), "--parallel", "2"])
            waited = time.monotonic() - t0
        finally:
            parent.kill()
            parent.wait()
        assert waited < 20       # the terminal record ended the watch, not the pid's exit
        assert not (tmp / "markers" / "aux").exists()
        assert not (tmp / "markers" / "pred").exists() and not (tmp / "markers" / "ev").exists()
        by_name = {e["name"]: e for e in yaml.safe_load(state_path.read_text())["completed"]}
        assert by_name["aux"]["status"] == "failed" and by_name["aux"]["outlived_runner"]
        assert by_name["pred"]["status"] == "failed" and by_name["eval-aux"]["status"] == "failed"

    def test_live_pid_that_is_not_the_lanes_trainer_is_adopted(self, tmp_path, monkeypatch):
        """A live pid whose run.json does not say ``running`` with that pid (a
        recycled pid, a trainer that already wrote its final status) or a
        zombie is not watched: the lane is adopted as failed and retried."""
        import subprocess
        monkeypatch.chdir(tmp_path)
        queue_dir = Path("runs/queue__x")
        live = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
        zombie = subprocess.Popen([sys.executable, "-c", "pass"])
        try:
            import time
            deadline = time.monotonic() + 10
            while not train_queue._pid_is_zombie(zombie.pid) and time.monotonic() < deadline:
                time.sleep(0.02)
            assert train_queue._pid_is_zombie(zombie.pid)
            assert not train_queue._pid_is_zombie(live.pid)
            host = __import__("socket").gethostname()
            lanes = [{"index": i, "name": n, "config": f"configs/{n}.yaml", "pid": pid,
                      "started_at": "2026-11-30T00:00:00"}
                     for i, (n, pid) in enumerate([("other_pid", live.pid),
                                                   ("finished", live.pid),
                                                   ("no_record", live.pid),
                                                   ("zombie", zombie.pid),
                                                   ("mine", live.pid)])]
            _write_run_record(tmp_path, "runs/a__1__x", queue_dir, 0, pid=live.pid + 1)
            _write_run_record(tmp_path, "runs/b__1__x", queue_dir, 1, status="completed",
                              pid=live.pid)
            _write_run_record(tmp_path, "runs/d__1__x", queue_dir, 3, pid=zombie.pid)
            _write_run_record(tmp_path, "runs/e__1__x", queue_dir, 4, pid=live.pid)
            state = {"completed": [], "hostname": host, "lanes": lanes}
            still_alive = train_queue.adopt_dead_lanes(state, queue_dir)
            assert set(still_alive) == {4}
            assert sorted(e["index"] for e in state["completed"]) == [0, 1, 2, 3]
            assert all(e["status"] == "failed" for e in state["completed"])
        finally:
            live.kill()
            live.wait()
            zombie.wait()

    def test_parent_that_outlived_the_runner_and_crashed_skips_children(self):
        runs = [{"name": "aux", "kind": "train", "config": "c.yaml"},
                _pred_entry() | {"kind": "train"}]
        assert train_queue.dependency_status(runs[1], runs, [], [], [1], alive={0: {}}) == (
            "wait", None)
        crashed = [{"index": 0, "status": "failed", "run_dir": "runs/aux__1__x"}]
        assert train_queue.dependency_status(runs[1], runs, crashed, [], [1], alive={}) == (
            "fail", "parent aux failed")

    def test_resume_launches_child_whose_parent_finished_earlier(self, chain_queue):
        tmp = chain_queue
        runs = [make_run(tmp, "aux"), _pred_entry()]
        make_run(tmp, "pred")
        queue_yaml = make_queue_yaml(tmp, runs)
        queue_dir = tmp / "runs" / "queue__prefab"
        queue_dir.mkdir(parents=True)
        aux_ckpt = _ckpt(tmp, "aux__1__20261130_000000")
        state_path = queue_dir / "queue_state.yaml"
        state_path.write_text(yaml.safe_dump({
            "queue_file": queue_yaml, "started_at": "2026-11-30T00:00:00", "status": "running",
            "completed": [make_entry(0, "aux", run_dir="runs/aux__1__20261130_000000")],
            "lanes": []}))
        train_queue.main(["--resume", str(state_path)])
        assert not (tmp / "markers" / "aux").exists()
        argv = stub_argv(tmp, "pred")
        # --resume names the state file absolutely; the record is still repo-relative
        assert argv == ["--config", "runs/queue__prefab/configs/01_pred.yaml"]
        cfg = yaml.safe_load((tmp / argv[1]).read_text())
        assert cfg["predicted_reply_channels"] == "runs/queue__prefab/checkpoints/01_aux.pt"
        assert cfg["predicted_reply_channels_sha256"] == _sha(tmp / aux_ckpt)
        pred = next(e for e in yaml.safe_load(state_path.read_text())["completed"]
                    if e["index"] == 1)
        assert pred["launch_config"] == "runs/queue__prefab/configs/01_pred.yaml"
        assert pred["parent_checkpoint"] == "runs/queue__prefab/checkpoints/01_aux.pt"

    def test_dry_run_shows_the_chain(self, tmp_path, monkeypatch, capsys):
        monkeypatch.chdir(tmp_path)
        (tmp_path / "configs").mkdir()
        for n in ("aux", "pred"):
            (tmp_path / "configs" / f"{n}.yaml").write_text(f"exp_name: {n}")
        qfile = tmp_path / "q.yaml"
        qfile.write_text(yaml.safe_dump({"runs": [
            {"name": "aux", "config": "configs/aux.yaml"}, _pred_entry(evals={"seeds": [1]})]}))
        assert train_queue.main([str(qfile), "--dry-run"]) == 0
        out = capsys.readouterr().out
        assert "[2/3] pred (PENDING)" in out
        assert ("after aux: trains from a copy of configs/pred.yaml with "
                "predicted_reply_channels: a copy of <aux>/checkpoints/latest.pt") in out
        assert "[3/3] eval-pred-s1 (PENDING)" in out and "<pred>/checkpoints/latest.pt" in out
        assert not list(tmp_path.glob("runs/queue__*"))


# ---------------------------------------------------------------------------
# Minibatch layout refused at load (train_ppo.minibatch_layout_error)
# ---------------------------------------------------------------------------

class TestLayoutAtLoad:
    @staticmethod
    def _cfg(tmp_path, name, **fields):
        path = tmp_path / f"{name}.yaml"
        path.write_text(yaml.safe_dump({"backend": "sim", **fields}))
        return str(path)

    @staticmethod
    def _queue(tmp_path, runs):
        path = tmp_path / "q.yaml"
        path.write_text(yaml.safe_dump({"runs": runs}))
        return str(path)

    def test_config_layout_error_is_the_trainers(self, tmp_path):
        import train_ppo
        cases = [({}, (8 * 256, 4)),  # MegaMekConfig defaults
                 ({"num_envs": 3, "num_steps": 3, "num_minibatches": 4}, (9, 4)),  # tail of 1
                 ({"num_envs": 1, "num_steps": 4, "num_minibatches": 4}, (4, 4)),  # size 1
                 ({"num_envs": 2, "num_steps": 8, "num_minibatches": 4}, (16, 4)),
                 ({"num_minibatches": 0}, (8 * 256, 0))]
        for i, (fields, (batch, mb)) in enumerate(cases):
            got = train_queue.config_layout_error(self._cfg(tmp_path, f"c{i}", **fields))
            assert got == train_ppo.minibatch_layout_error(batch, mb), fields
        assert train_ppo.minibatch_layout_error is resources.minibatch_layout_error

    def test_bad_layout_refused_at_load(self, tmp_path, capsys):
        good = self._cfg(tmp_path, "good", num_envs=2, num_steps=8, num_minibatches=4)
        bad = self._cfg(tmp_path, "bad", num_envs=3, num_steps=3, num_minibatches=4)
        # Control: the good config loads
        assert [r["name"] for r in train_queue.load_queue(
            self._queue(tmp_path, [{"config": good}]))] == ["good"]
        with pytest.raises(SystemExit):
            train_queue.load_queue(self._queue(tmp_path, [{"config": good}, {"config": bad}]))
        out = capsys.readouterr().out
        assert "bad.yaml" in out and "one-sample tail minibatch" in out

    def test_chained_entry_base_config_checked(self, tmp_path, capsys):
        parent = self._cfg(tmp_path, "parent", num_envs=2, num_steps=8, num_minibatches=4)
        child_ok = self._cfg(tmp_path, "child_ok", num_envs=2, num_steps=8, num_minibatches=4)
        child_bad = self._cfg(tmp_path, "child_bad", num_envs=1, num_steps=4, num_minibatches=4)
        chain = {"after": "parent", "checkpoint_field": "predicted_reply_channels"}
        runs = train_queue.load_queue(self._queue(
            tmp_path, [{"config": parent}, {"config": child_ok, **chain}]))
        assert [r["name"] for r in runs] == ["parent", "child_ok"]
        with pytest.raises(SystemExit):
            train_queue.load_queue(self._queue(
                tmp_path, [{"config": parent}, {"config": child_bad, **chain}]))
        assert "minibatches of one sample" in capsys.readouterr().out

    def test_eval_entries_not_checked(self, tmp_path):
        """Eval / oracle entries do not train: their config's layout is not read."""
        ckpt = tmp_path / "ckpt.pt"
        ckpt.write_bytes(b"")
        bad = self._cfg(tmp_path, "bad", num_envs=3, num_steps=3, num_minibatches=4)
        runs = train_queue.load_queue(self._queue(
            tmp_path, [{"kind": "eval", "checkpoint": str(ckpt), "config": bad}]))
        assert runs[0]["kind"] == "eval"
