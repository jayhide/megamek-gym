"""Every argparse script of the repo (root ``*.py`` and ``tools/**/*.py``)
imports and answers ``--help``.

A script that fails at import cannot be run by anyone: ``diagnose_features.py``
asserted 127 feature names against the 187-wide observation from 2026-04-01
until its removal on 2026-12-06, unnoticed.  Scripts without argparse read
their arguments as paths (``--help`` would be a file name) and are listed.

Every ``tools/`` script that imports repository code puts its own repo root
first on ``sys.path`` before that import, so run from a worktree it does not
import the main checkout's code through the shared virtualenv's editable install.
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
    "tools/validation/validator_audit/count_plugin.py",  # pytest plugin (``-p``)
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


#: Top-level names that resolve to this repository's code.
REPO_PACKAGES = {"megamek_gym", "tests", "tools"} | {p.stem for p in ROOT.glob("*.py")}


def _first_repo_import(tree) -> int | None:
    """Line of the first import of this repository's code anywhere in the file
    (also inside functions), or None."""
    import ast
    lines = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names = [node.module]
        else:
            continue
        if any(n.split(".")[0] in REPO_PACKAGES for n in names):
            lines.append(node.lineno)
    return min(lines) if lines else None


def _root_insert_line(tree) -> int | None:
    """Line of the first ``sys.path.insert(0, ...)`` / ``sys.path[:0] = ...``
    (also under an ``if`` or inside a function), or None."""
    import ast
    lines = [node.lineno for node in ast.walk(tree)
             if isinstance(node, (ast.Expr, ast.Assign))
             and ast.unparse(node).startswith(("sys.path.insert(0,", "sys.path[:0] ="))]
    return min(lines) if lines else None


def missing_root_insert(scripts: list[str], root: Path = ROOT) -> list[str]:
    """``tools/`` scripts that import this repository's code without first
    putting their repository root at the front of ``sys.path``. Run from a
    worktree, such a script imports the MAIN checkout's ``megamek_gym`` (the
    shared virtualenv's editable install points there). Root scripts need no
    insert: their own directory is ``sys.path[0]``."""
    import ast
    bad = []
    for s in scripts:
        if not s.startswith("tools/"):
            continue
        tree = ast.parse((root / s).read_text())
        first = _first_repo_import(tree)
        if first is None:
            continue
        ins = _root_insert_line(tree)
        if ins is None or ins > first:
            bad.append(s)
    return bad


def test_tools_scripts_insert_repo_root():
    """Every ``tools/`` script that imports repository code inserts the repo
    root first (``ROOT = Path(__file__).resolve().parents[N]`` +
    ``sys.path.insert(0, str(ROOT))``), so it runs the tree it lives in."""
    assert missing_root_insert(SCRIPTS) == []


def test_missing_root_insert_detects(tmp_path):
    (tmp_path / "tools").mkdir()
    (tmp_path / "tools" / "a.py").write_text("import sys\nfrom megamek_gym import x\n")
    (tmp_path / "tools" / "b.py").write_text(
        "import sys\nsys.path.insert(0, 'r')\ndef f():\n    import megamek_gym\n")
    (tmp_path / "tools" / "c.py").write_text("import json\n")
    (tmp_path / "tools" / "d.py").write_text(
        "import megamek_gym\nimport sys\nsys.path.insert(0, 'r')\n")
    (tmp_path / "tools" / "e.py").write_text("import sys\nsys.path.append('r')\nimport tools.x\n")
    (tmp_path / "tools" / "f.py").write_text(
        "import sys\nif 'r' not in sys.path:\n    sys.path.insert(0, 'r')\nimport tests.x\n")
    got = missing_root_insert([f"tools/{n}.py" for n in "abcdef"], tmp_path)
    assert got == ["tools/a.py", "tools/d.py", "tools/e.py"]
