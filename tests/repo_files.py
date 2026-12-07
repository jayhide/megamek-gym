"""The repo's own files, for tests that scan the tree (doc consistency, scripts
answering ``--help``).

Read from git's index (``git ls-files``), so an untracked scratch script in the
repo root or a worktree under ``.claude/worktrees/`` (an older commit, with files
since removed) is not scanned.  Outside a git checkout (an exported tree) the
walk falls back to the files on disk, leaving out hidden directories, build /
run output and nested checkouts (a directory with its own ``.git``).
"""

from __future__ import annotations

import subprocess
from pathlib import Path

#: Directory names the fallback walk never enters.
_SKIP_DIRS = {"build", "dist", "runs", "__pycache__", "node_modules"}


def _git_files(root: Path) -> list[Path] | None:
    """Tracked files of *root* when *root* is the top of a git checkout, else None."""
    try:
        top = subprocess.run(["git", "-C", str(root), "rev-parse", "--show-toplevel"],
                             capture_output=True, text=True, timeout=30)
        if top.returncode != 0 or Path(top.stdout.strip()).resolve() != root.resolve():
            return None
        out = subprocess.run(["git", "-C", str(root), "ls-files", "-z", "--cached"],
                             capture_output=True, timeout=30, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    paths = (root / p for p in out.decode().split("\0") if p)
    return [p for p in paths if p.is_file()]   # deleted, not yet committed: gone


def _walk(root: Path, here: Path):
    for p in sorted(here.iterdir()):
        if p.is_dir():
            if p.name.startswith(".") or p.name in _SKIP_DIRS or (p / ".git").exists():
                continue
            yield from _walk(root, p)
        elif p.is_file():
            yield p


def repo_files(root: Path) -> list[Path]:
    """Every file of the repo at *root* (tracked files in a git checkout), sorted."""
    files = _git_files(root)
    if files is None:
        files = list(_walk(root, root))
    return sorted(files)


def repo_py_files(root: Path) -> list[Path]:
    return [p for p in repo_files(root) if p.suffix == ".py"]


def planted_tree(root: Path, git: bool = True) -> Path:
    """A miniature repo at *root* for the scan tests: tracked ``eval.py`` and
    ``tools/analysis/probe.py``; untracked ``stray.py`` (a scratch script in the
    root) and ``.claude/worktrees/x/`` (a worktree of an older commit, with the
    removed ``train_bc.py`` and its own ``tools/``).  *git* False: no git at all."""
    files = {
        "eval.py": "import argparse\n",
        "tools/analysis/probe.py": "import argparse\n",
    }
    strays = {
        "stray.py": "raise SystemExit('a scratch script')\n",
        ".claude/worktrees/x/train_bc.py": "import argparse\n",
        ".claude/worktrees/x/tools/old_tool.py": "import argparse\n",
        ".claude/worktrees/x/.git": "gitdir: /elsewhere\n",
    }
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)
    if git:
        subprocess.run(["git", "init", "-q", str(root)], check=True)
        subprocess.run(["git", "-C", str(root), "add", *files], check=True)
    for rel, text in strays.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)
    return root
