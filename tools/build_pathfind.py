"""Build the optional compiled pathfinder (megamek_gym/sim/_pathfind.c).

    python tools/build_pathfind.py                  # in place: _megamek_pathfind*.so at the repo root
    python tools/build_pathfind.py --build-lib DIR  # into DIR (e.g. site-packages in an image)

Needs setuptools and a C compiler with the Python headers. The module records
the SHA-256 of the source it was built from; ``movement`` uses it only when that
matches the _pathfind.c next to it, and runs the Python body of
``_facing_bfs_deque`` otherwise (or with MEGAMEK_PURE_PYTHON_PATHFIND=1). Both
give the same games (tests/test_pathfind_ext.py, tools/validation/game_hash.py).
"""

import hashlib
import os
import sys
from pathlib import Path

from setuptools import Extension, setup

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "megamek_gym" / "sim" / "_pathfind.c"

if __name__ == "__main__":
    digest = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    args = sys.argv[1:] or ["--inplace"]
    os.chdir(ROOT)
    setup(
        name="megamek_pathfind",
        ext_modules=[Extension("_megamek_pathfind", [str(SOURCE.relative_to(ROOT))],
                               define_macros=[("PATHFIND_SOURCE_HASH", f'"{digest}"')],
                               extra_compile_args=["-O2"])],
        script_args=["build_ext", "--build-temp", str(ROOT / "build" / "pathfind"), *args],
        script_name="build_pathfind.py",
    )
