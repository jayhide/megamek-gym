"""Suite integrity: no test or test class is defined twice in one scope.

A second ``def test_x`` (or ``class TestX``) in the same module or class body
replaces the first in the namespace, so pytest never collects the first: one
test fewer, nothing red. That is how ``4b836e3`` (branch ``skid-rule``) lost a
test: deleting the ``class TestCorrectProb:`` header made its ``test_config``
a method of ``TestOracleHex``, shadowing ``TestOracleHex.test_config``
(validation-gap audit, finding S3 / plan item 1a,
``docs/experiments/2026-11-28-validation-gap-audit.md``).

The scan is an AST pass over every ``tests/**/*.py`` (``tests/sim_validation/``
included), shared with ``tools/validation/test_delta.py``. No JVM, ~1 s.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools" / "validation"))
from test_delta import duplicate_defs_in_source  # noqa: E402

TEST_FILES = sorted(p for p in (ROOT / "tests").rglob("*.py") if "__pycache__" not in p.parts)


def test_scan_covers_the_suite():
    rel = {p.relative_to(ROOT).as_posix() for p in TEST_FILES}
    assert "tests/test_suite_integrity.py" in rel
    assert any(r.startswith("tests/sim_validation/") for r in rel)


def test_no_test_defined_twice_in_one_scope():
    found = []
    for path in TEST_FILES:
        for scope, name, first, second in duplicate_defs_in_source(path.read_text(), str(path)):
            found.append(f"{path.relative_to(ROOT)}: {scope}::{name} defined at line {first} "
                         f"and again at line {second} (the first is never collected)")
    assert not found, "\n".join(found)


# --- the scan itself -------------------------------------------------------

# The shape of 4b836e3: a class header deleted, so the next class's methods
# fall into the previous class and one same-named test shadows another.
DELETED_HEADER = '''
class TestOracleHex:
    def test_config(self):
        assert True

    def test_block(self):
        assert True

    def test_config(self):          # was TestCorrectProb.test_config
        assert True

    def test_endpoints_and_dose(self):
        assert True
'''


def test_scan_catches_a_deleted_class_header():
    assert duplicate_defs_in_source(DELETED_HEADER) == [("TestOracleHex", "test_config", 3, 9)]
    # with the header restored there is nothing to report
    fixed = DELETED_HEADER.replace("    def test_config(self):          # was",
                                   "class TestCorrectProb:\n    def test_config(self):  # was")
    assert duplicate_defs_in_source(fixed) == []


def test_scan_scopes():
    src = '''
def test_a():
    pass

def test_a():
    pass

class TestX:
    pass

class TestX:
    class TestInner:
        def test_b(self):
            pass
        def test_b(self):
            pass

class TestY:
    def test_a(self):          # another scope: fine
        pass

def helper():
    pass

def helper():                  # not a test: not collected either way
    pass

def test_c():
    def test_c():              # nested in a function: not collected, not a scope
        pass
'''
    assert duplicate_defs_in_source(src) == [
        ("<module>", "test_a", 2, 5),
        ("TestX::TestInner", "test_b", 13, 15),
        ("<module>", "TestX", 8, 11),
    ]


def _git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True)


def test_scan_catches_the_real_4b836e3():
    if _git("cat-file", "-e", "4b836e3^{commit}").returncode != 0:
        pytest.skip("commit 4b836e3 not in this repository")
    src = _git("show", "4b836e3:tests/test_pred_reply.py").stdout
    assert duplicate_defs_in_source(src) == [("TestOracleHex", "test_config", 576, 639)]
    parent = _git("show", "4b836e3^:tests/test_pred_reply.py").stdout
    assert duplicate_defs_in_source(parent) == []
