"""C line / branch coverage of the compiled pathfinder (megamek_gym/sim/_pathfind.c)
under its equivalence tests.

    poetry run python tools/validation/pathfind_coverage.py --megamek-dir ../megamek
    poetry run python tools/validation/pathfind_coverage.py --megamek-dir ../megamek \\
        --exhaustive -n 4                    # + tests/test_pathfind_exhaustive.py (~3 min)

Builds the module with ``--coverage -O0`` into a scratch directory (never in
place: ``--out DIR``, default a new temporary directory, kept), runs the tests
on that build (``MEGAMEK_TEST_PATHFIND_DIR``), then ``gcov -b -c`` and prints, per
function, lines executed and branch outcomes taken, and every line with a
branch outcome never taken, with its source. Which of those are reachable is
for the reader: argument checks, declines, allocation / CPython API failures
and the ``assert`` inside CPython's ``PyTuple_GET_ITEM`` / ``PyList_GET_SIZE``
macros show up as untaken outcomes (docs/experiments/2026-11-26-fast-pathfinding.md,
"Exhaustive equivalence", classifies them for ``enumerate_jump_moves`` /
``build_moves``).

Needs gcc and gcov. Exit status 1 when the build or the tests fail.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "megamek_gym" / "sim" / "_pathfind.c"
DEFAULT_TESTS = ["tests/test_pathfind_moves.py", "tests/test_pathfind_ext.py"]
DEFAULT_FUNCTIONS = ["enumerate_jump_moves", "build_moves", "scan_results", "place_results",
                     "item_long", "emit_move", "get2_val"]


def parse_gcov(text: str) -> dict:
    """{function: {"lines": [run, total], "branches": [taken, total],
    "untaken": [(line, [branch ids], source)], "unrun": [(line, source)]}}
    from a ``gcov -b -c`` file."""
    out: dict = {}
    cur = None
    line_no = None
    src: dict[int, str] = {}
    for ln in text.splitlines():
        m = re.match(r"function (\S+) called", ln)
        if m:
            cur = out.setdefault(m.group(1), {"lines": [0, 0], "branches": [0, 0],
                                              "untaken": [], "unrun": []})
            continue
        b = re.match(r"branch\s+(\d+)\s+(?:taken (\d+)|never executed)", ln)
        if b:
            if cur is not None:
                cur["branches"][1] += 1
                if b.group(2) and int(b.group(2)) > 0:
                    cur["branches"][0] += 1
                else:
                    if not cur["untaken"] or cur["untaken"][-1][0] != line_no:
                        cur["untaken"].append((line_no, [], src.get(line_no, "")))
                    cur["untaken"][-1][1].append(int(b.group(1)))
            continue
        m = re.match(r"\s*([^:]+):\s*(\d+):(.*)", ln)
        if not m or ln.startswith(("call", "function")):
            continue
        count, line_no, text_ = m.group(1).strip(), int(m.group(2)), m.group(3)
        src[line_no] = text_.strip()
        if cur is not None and count != "-":
            cur["lines"][1] += 1
            if not count.startswith(("#####", "=====")):
                cur["lines"][0] += 1
            else:
                cur["unrun"].append((line_no, text_.strip()))
        if text_.startswith("}"):         # a function's closing brace (column 0)
            cur = None
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--megamek-dir", default=str(ROOT.parent / "megamek"))
    p.add_argument("--out", default=None, help="build / gcov directory (default: a new temp dir)")
    p.add_argument("-n", "--jobs", default="4", help="pytest -n")
    p.add_argument("--exhaustive", action="store_true",
                   help="also run tests/test_pathfind_exhaustive.py (-m exhaustive)")
    p.add_argument("--tests", nargs="*", default=None,
                   help=f"test files (default: {' '.join(DEFAULT_TESTS)})")
    p.add_argument("--functions", nargs="*", default=DEFAULT_FUNCTIONS)
    a = p.parse_args(argv)
    for tool in ("gcc", "gcov"):
        if not shutil.which(tool):
            print(f"pathfind_coverage: {tool} not found", file=sys.stderr)
            return 1
    out = Path(a.out or tempfile.mkdtemp(prefix="pathfind-coverage-")).resolve()
    lib, obj, rep = out / "lib", out / "obj", out / "gcov"
    for d in (lib, obj, rep):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
    env = dict(os.environ, CFLAGS=(os.environ.get("CFLAGS", "") + " --coverage").strip(),
               LDFLAGS=(os.environ.get("LDFLAGS", "") + " --coverage").strip())
    built = subprocess.run(
        [sys.executable, "-c",
         "import sys; sys.path.insert(0, sys.argv[1]); import build_pathfind as b; "
         "b.build(sys.argv[2], build_temp=sys.argv[3], quiet=True, optimize='-O0')",
         str(ROOT / "tools"), str(lib), str(obj)], env=env)
    if built.returncode != 0:
        return 1
    tests = a.tests if a.tests is not None else list(DEFAULT_TESTS)
    marker = []
    if a.exhaustive:
        tests.append("tests/test_pathfind_exhaustive.py")
        marker = ["-m", "exhaustive or not exhaustive"]
    run_env = dict(os.environ, MEGAMEK_TEST_PATHFIND_DIR=str(lib))
    run_env["PYTHONPATH"] = os.pathsep.join(
        [str(ROOT)] + [x for x in os.environ.get("PYTHONPATH", "").split(os.pathsep) if x])
    res = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                          "-n", a.jobs, *marker, "--megamek-dir", a.megamek_dir, *tests],
                         cwd=ROOT, env=run_env)
    shutil.copy2(SOURCE, rep / SOURCE.name)
    subprocess.run(["gcov", "-b", "-c", "-o", str(obj), SOURCE.name], cwd=rep,
                   stdout=subprocess.DEVNULL, check=True)
    funcs = parse_gcov((rep / f"{SOURCE.name}.gcov").read_text())
    print(f"\ncoverage of {SOURCE.relative_to(ROOT)} ({out}), tests: {' '.join(tests)}")
    for name in a.functions:
        f = funcs.get(name)
        if f is None:
            print(f"  {name}: not found")
            continue
        (lr, lt), (bt, bn) = f["lines"], f["branches"]
        print(f"  {name}: lines {lr}/{lt} ({100 * lr / max(lt, 1):.1f}%), "
              f"branch outcomes taken {bt}/{bn} ({100 * bt / max(bn, 1):.1f}%)")
        for line_no, text in f["unrun"]:
            print(f"      {line_no:5d} never run: {text}")
        for line_no, ids, text in f["untaken"]:
            print(f"      {line_no:5d} not taken {ids}: {text}")
    return 0 if res.returncode == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
