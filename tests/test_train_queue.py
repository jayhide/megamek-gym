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

