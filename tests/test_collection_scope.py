"""pytest stays out of runs/, and git ignores a worktree's `runs` symlink.

A worktree with a `runs` symlink to the main checkout's runs/, or loose `test_*.py` copies under
`runs/worktree_salvage/`, used to give a collection error. The repo's own pytest settings
(pyproject.toml) are copied into a scratch tree with a broken test file under `runs/` and run in a
subprocess, both with no arguments and with `.` as the argument.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent


def _scratch_tree(tmp_path: Path, runs_as_symlink: bool) -> Path:
    root = tmp_path / "tree"
    (root / "tests").mkdir(parents=True)
    shutil.copy(REPO / "pyproject.toml", root / "pyproject.toml")
    (root / "tests" / "test_ok.py").write_text("def test_ok():\n    assert True\n")
    broken = "def test_broken(:\n"  # a syntax error: collecting it is an error
    if runs_as_symlink:
        target = tmp_path / "main_runs"
        (target / "worktree_salvage").mkdir(parents=True)
        (target / "worktree_salvage" / "test_copy.py").write_text(broken)
        (root / "runs").symlink_to(target, target_is_directory=True)
    else:
        (root / "runs" / "worktree_salvage").mkdir(parents=True)
        (root / "runs" / "worktree_salvage" / "test_copy.py").write_text(broken)
    return root


def _collect(root: Path, *args: str) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env.pop("PYTEST_XDIST_WORKER", None)
    return subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:xdist",
         "-p", "no:cacheprovider", "-o", "addopts=", *args],
        cwd=root, env=env, capture_output=True, text=True, timeout=120,
    )


@pytest.mark.parametrize("runs_as_symlink", [False, True], ids=["dir", "symlink"])
@pytest.mark.parametrize("args", [(), (".",)], ids=["no-args", "dot"])
def test_runs_not_collected(tmp_path, runs_as_symlink, args):
    root = _scratch_tree(tmp_path, runs_as_symlink)
    res = _collect(root, *args)
    out = res.stdout + res.stderr
    assert res.returncode == 0, out
    assert "test_ok.py::test_ok" in out
    assert "test_copy" not in out


def test_control_without_settings_collects_runs(tmp_path):
    """Control: without the repo's settings the broken file is collected (an error)."""
    root = _scratch_tree(tmp_path, runs_as_symlink=True)
    (root / "pyproject.toml").write_text("[tool.pytest.ini_options]\n")
    res = _collect(root, ".")
    assert res.returncode != 0
    assert "test_copy.py" in res.stdout + res.stderr


@pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")
@pytest.mark.parametrize("runs_as_symlink", [False, True], ids=["dir", "symlink"])
def test_gitignore_covers_runs(tmp_path, runs_as_symlink):
    root = _scratch_tree(tmp_path, runs_as_symlink)
    shutil.copy(REPO / ".gitignore", root / ".gitignore")
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    res = subprocess.run(["git", "check-ignore", "-q", "runs"], cwd=root)
    assert res.returncode == 0
    status = subprocess.run(["git", "status", "--porcelain", "--untracked-files=all"],
                            cwd=root, capture_output=True, text=True, check=True).stdout
    assert "runs" not in status
