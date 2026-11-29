"""tools/validation/test_delta.py on synthetic refs (a temp git repo): removed,
renamed and shadowed tests, loosened / narrowed asserts, changed pins, seed
ranges, floors in new tests; read-only, exit 0 always."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools" / "validation"))
import test_delta as td  # noqa: E402

BASE = {
    "tests/test_a.py": '''
KNOWN_GAP = {(1, 2): 3}
SEEDS = range(10, 20)


def helper(n, expected):
    assert n == expected


class TestThings:
    def test_exact(self):
        n = 5
        assert n == 5

    def test_ratio(self):
        n_hit, n_valid = 9, 10
        assert n_hit / n_valid > 0.9

    def test_seeds(self):
        for s in range(112, 122):
            assert s > 0

    def test_gone(self):
        assert 1 + 1 == 2

    def test_old_name(self):
        x = [1, 2, 3]
        assert sum(x) == 6
        assert len(x) == 3


class TestOther:
    def test_config(self):
        assert True

    def test_rank(self):
        rank, ref = 100, 100
        assert rank == ref

    def test_pinned_call(self):
        helper(3, {"moves": 27346})

    def test_dup(self):
        assert 1
''',
    "tests/sim_validation/test_b.py": '''
def test_kept():
    assert 1 == 1
''',
}

HEAD = {
    "tests/test_a.py": '''
KNOWN_GAP = {(1, 2): 3, (4, 5): 6}
SEEDS = range(10, 20)
NEW_PIN = 7


def helper(n, expected):
    assert n >= expected


class TestThings:
    def test_exact(self):
        n = 5
        assert n >= 4

    def test_ratio(self):
        n_hit, n_valid, n_clean_hit, n_clean = 9, 10, 8, 8
        assert n_clean_hit / n_clean > 0.9

    def test_seeds(self):
        for s in range(146, 156):
            assert s > 0 and s % 2 == 0

    def test_new_name(self):
        x = [1, 2, 3]
        assert sum(x) == 6
        assert len(x) == 3

    def test_config(self):
        assert True

    def test_fresh(self):
        assert len([1]) >= 1
        assert (7 - 2) % 5 == 0


class TestOther:
    def test_rank(self):
        rank, ref = 100, 150
        assert (rank - ref) % 50 == 0

    def test_pinned_call(self):
        helper(3, 9000)

    def test_dup(self):
        assert 1

    def test_dup(self):
        assert 2
''',
    "tests/sim_validation/test_b.py": '''
def test_kept():
    assert 1 == 1
''',
}


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True,
                          capture_output=True, text=True).stdout


def _commit(repo: Path, files: dict[str, str], msg: str) -> None:
    for rel, src in files.items():
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(src)
    _git(repo, "add", "-A")
    _git(repo, "-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-q", "-m", msg)


@pytest.fixture(scope="module")
def repo(tmp_path_factory) -> Path:
    r = tmp_path_factory.mktemp("delta_repo")
    _git(r, "init", "-q", "-b", "main")
    _commit(r, BASE, "base")
    _git(r, "branch", "base")
    _commit(r, HEAD, "head")
    return r


@pytest.fixture(scope="module")
def report(repo) -> str:
    return td.build_report(str(repo), "base", "main")


def _block(report: str, path: str) -> str:
    out, on = [], False
    for ln in report.splitlines():
        if ln.startswith("== "):
            on = ln == f"== {path}"
            continue
        if on:
            out.append(ln)
    return "\n".join(out)


def test_unchanged_file_not_reported(report):
    assert "test_b.py" not in report


def test_removed_test(report):
    a = _block(report, "tests/test_a.py")
    assert "- test REMOVED: TestThings::test_gone  (1 asserts)" in a
    # TestOther::test_config moved to TestThings: renamed-looking, not removed
    assert "TestOther::test_config -> tests/test_a.py::TestThings::test_config (same body)" in a


def test_renamed_test(report):
    a = _block(report, "tests/test_a.py")
    assert ("~ test renamed-looking: TestThings::test_old_name -> "
            "tests/test_a.py::TestThings::test_new_name (same body)") in a
    assert "REMOVED: TestThings::test_old_name" not in a


def test_shadowed_test(report):
    a = _block(report, "tests/test_a.py")
    assert "!! SHADOWED NEW TestOther::test_dup: line 45 replaced by line 48" in a


def test_loosened_assert(report):
    a = _block(report, "tests/test_a.py")
    assert "-> n >= 4   [comparison == -> >=; LOOSENED: exact -> bound; now a floor; numbers [5] -> [4]]" in a
    # the helper, not only tests
    assert "* helper helper" in a and "-> n >= expected   [comparison == -> >=; LOOSENED: exact -> bound]" in a


def test_denominator_and_narrowed_condition(report):
    a = _block(report, "tests/test_a.py")
    assert "-> n_clean_hit / n_clean > 0.9   [denominator n_valid -> n_clean]" in a
    assert "~ range(112, 122) -> range(146, 156)   [literal range changed]" in a
    assert "-> s > 0 and s % 2 == 0   [comparison > -> > ==; numbers [0] -> [0, 2, 0]; " \
           "`%` added; condition narrowed (+1 and / if clause)]" in a


def test_modulo_on_a_kept_test(report):
    a = _block(report, "tests/test_a.py")
    assert "-> (rank - ref) % 50 == 0   [numbers [] -> [50, 0]; `%` added]" in a


def test_call_pin_turned_into_number(report):
    a = _block(report, "tests/test_a.py")
    assert "- helper(3, {'moves': 27346})" in a and "+ helper(3, 9000)" in a


def test_floor_and_modulo_in_new_test(report):
    a = _block(report, "tests/test_a.py")
    assert "+ test added: TestThings::test_fresh  (2 asserts, 1 floor)" in a
    assert "floor: assert len([1]) >= 1" in a
    assert "`%`: assert (7 - 2) % 5 == 0" in a


def test_changed_pin(report):
    a = _block(report, "tests/test_a.py")
    assert "~ pin KNOWN_GAP: {(1, 2): 3}\n      -> {(1, 2): 3, (4, 5): 6}" in a
    assert "+ pin NEW_PIN = 7" in a
    assert "SEEDS" not in a


def test_shadow_in_untouched_file_reported(tmp_path):
    _git(tmp_path, "init", "-q", "-b", "main")
    _commit(tmp_path, {"tests/test_c.py": "def test_x():\n    pass\n\ndef test_x():\n    pass\n"}, "dup")
    _git(tmp_path, "branch", "dup_base")
    _commit(tmp_path, {"tests/test_d.py": "def test_y():\n    pass\n"}, "other")
    r = td.build_report(str(tmp_path), "dup_base", "main")
    assert "!! SHADOWED (unchanged file) <module>::test_x: line 1 replaced by line 4" in r


def test_cli_read_only_exit_zero(repo, capsys):
    before = _git(repo, "rev-parse", "HEAD"), _git(repo, "status", "--porcelain")
    assert td.main(["base", "main", "--repo", str(repo)]) == 0
    assert "summary: removed 1, added 1, renamed 2, shadowed 1" in capsys.readouterr().out
    assert td.main(["no-such-ref", "main", "--repo", str(repo)]) == 0
    assert (_git(repo, "rev-parse", "HEAD"), _git(repo, "status", "--porcelain")) == before
