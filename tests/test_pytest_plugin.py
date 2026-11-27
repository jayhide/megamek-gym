"""megamek_gym/pytest_plugin.py: one resolution of ``--megamek-dir`` per session
(the ``megamek_dir`` fixture, ``_all_traces`` and the tests that need the tree
all use it), and the report header naming the tree when it is not under the
working directory (a worktree session falling back to the main checkout's)."""

from __future__ import annotations

import types
from pathlib import Path

import megamek_gym.pytest_plugin as plugin
from megamek_gym.pytest_plugin import megamek_dir_for, pytest_report_header, resolve_megamek_dir

real_resolve = resolve_megamek_dir


def _config(value):
    return types.SimpleNamespace(getoption=lambda name: value)


def test_resolution_order(tmp_path, monkeypatch):
    cwd, root = tmp_path / "a" / "cwd", tmp_path / "b" / "root"
    cwd.mkdir(parents=True)
    root.mkdir(parents=True)
    monkeypatch.chdir(cwd)
    assert resolve_megamek_dir(str(tmp_path), root) == (str(tmp_path), "absolute")
    assert resolve_megamek_dir("../mm", root) == ("../mm", None)        # nowhere
    (root.parent / "mm").mkdir()
    assert resolve_megamek_dir("../mm", root) == (str(root.parent / "mm"), "checkout")
    (cwd.parent / "mm").mkdir()
    assert resolve_megamek_dir("../mm", root) == (str(cwd.parent / "mm"), "cwd")


def test_one_resolution_per_session_and_the_header(tmp_path, monkeypatch):
    cwd, root = tmp_path / "a" / "cwd", tmp_path / "b" / "root"
    cwd.mkdir(parents=True)
    (root.parent / "mm").mkdir(parents=True)
    root.mkdir()
    monkeypatch.chdir(cwd)
    monkeypatch.setattr(plugin, "resolve_megamek_dir",
                        lambda v: real_resolve(v, root))      # this checkout = root
    cfg = _config("../mm")
    assert megamek_dir_for(cfg) == str(root.parent / "mm")
    header = pytest_report_header(cfg)
    assert str(root.parent / "mm") in header and "checkout" in header
    (cwd.parent / "mm").mkdir()
    assert megamek_dir_for(cfg) == str(root.parent / "mm")    # cached for the session
    cfg2 = _config("../mm")
    assert megamek_dir_for(cfg2) == str(cwd.parent / "mm")
    assert pytest_report_header(cfg2) is None                 # the usual case: silent


def test_the_fixture_is_the_session_resolution(request, megamek_dir):
    assert megamek_dir == megamek_dir_for(request.config)


def test_the_default_checkout_is_this_package_s_tree():
    """Not pytest's rootdir: ``pytest --megamek-dir ../megamek`` makes the rootdir
    the common parent of the repo and ../megamek."""
    root = Path(plugin.__file__).resolve().parents[1]
    assert (root / "megamek_gym" / "pytest_plugin.py").is_file()
