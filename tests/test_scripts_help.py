"""Every argparse script of the repo (root ``*.py`` and ``tools/**/*.py``)
imports and answers ``--help``.

A script that fails at import cannot be run by anyone: ``diagnose_features.py``
asserted 127 feature names against the 187-wide observation from 2026-04-01
until its removal on 2026-12-06, unnoticed.  Scripts without argparse read
their arguments as paths (``--help`` would be a file name) and are listed.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.repo_files import repo_py_files

ROOT = Path(__file__).resolve().parents[1]

#: Scripts that take positional paths without argparse: not run with --help.
NO_ARGPARSE = {
    "tools/analysis/leg_loss_followup.py",   # record paths
    "tools/validation/water_los_states.py",  # output path, then record paths
}


#: Python files there that are modules, not scripts.
MODULES = {
    "tools/validation/parity_gate.py",       # run as ``outcome_parity.py gate``
}


def _scripts(root: Path = ROOT) -> list[str]:
    """Root ``*.py`` and ``tools/**/*.py`` among git's tracked files: a scratch
    script in the repo root or a worktree under ``.claude/worktrees/`` is not run."""
    rels = [p.relative_to(root) for p in repo_py_files(root)]
    return [r.as_posix() for r in rels
            if (len(r.parts) == 1 or r.parts[0] == "tools") and r.as_posix() not in MODULES]


def test_scripts_are_tracked_files_only(tmp_path):
    """A scratch script in the root and a worktree under ``.claude/worktrees/``
    are not run with ``--help``; without git, the worktree is still skipped."""
    from tests.repo_files import planted_tree
    assert _scripts(planted_tree(tmp_path / "git")) == ["eval.py", "tools/analysis/probe.py"]
    assert _scripts(planted_tree(tmp_path / "plain", git=False)) == [
        "eval.py", "stray.py", "tools/analysis/probe.py"]


def test_modules_list_is_current():
    for m in MODULES:
        assert "__main__" not in (ROOT / m).read_text(), m


SCRIPTS = _scripts()


def test_no_argparse_list_is_current():
    without = {s for s in SCRIPTS if "argparse" not in (ROOT / s).read_text()}
    assert without == NO_ARGPARSE


@pytest.mark.parametrize("script", [s for s in SCRIPTS if s not in NO_ARGPARSE])
def test_script_answers_help(script, tmp_path):
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    proc = subprocess.run([sys.executable, str(ROOT / script), "--help"], cwd=tmp_path, env=env,
                          capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert "usage:" in proc.stdout
    assert list(tmp_path.iterdir()) == []   # --help writes nothing
