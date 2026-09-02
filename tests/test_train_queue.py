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
        "poetry", "run", "python", "train_ppo.py", "--config", "configs/x.yaml"]
    assert train_queue.build_cmd({"config": "configs/x.yaml"},
                                 "runs/x/checkpoints/latest.pt") == [
        "poetry", "run", "python", "train_ppo.py", "--config", "configs/x.yaml",
        "--resume", "runs/x/checkpoints/latest.pt"]
