"""Build the optional compiled pathfinder (megamek_gym/sim/_pathfind.c).

    python tools/build_pathfind.py                  # in place: _megamek_pathfind*.so at the repo root
    python tools/build_pathfind.py --build-lib DIR  # into DIR (on sys.path / PYTHONPATH)

Needs setuptools and a C compiler with the Python headers (``CC`` / ``CFLAGS`` /
``LDFLAGS`` are honoured, e.g. for a sanitizer build). The module records the
fingerprint of the sources it was built from (``_pathfind.c``, ``movement.py``,
``board.py``: ``megamek_gym/sim/pathfind_source.py``) and the tree it was built
in; ``movement`` uses it only when the fingerprint matches the files beside it,
and runs the Python body of ``_facing_bfs_deque`` otherwise (with a warning) or
with MEGAMEK_PURE_PYTHON_PATHFIND=1. Both give the same games
(tests/test_pathfind_ext.py, tools/validation/game_hash.py).

Intermediate objects go to a temporary directory with ``--build-lib`` (to
``build/pathfind`` for the in-place build, unless ``--build-temp`` is given).
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SIM = ROOT / "megamek_gym" / "sim"


def fingerprint(sim_dir: Path = SIM) -> str:
    """The fingerprint of the sources in *sim_dir* (pathfind_source.py loaded
    by path: no package import, and the tree built is the tree hashed)."""
    spec = importlib.util.spec_from_file_location("_pathfind_source_build",
                                                  Path(sim_dir) / "pathfind_source.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.source_fingerprint(sim_dir)


def build(build_lib: str | Path | None = None, *, build_temp: str | Path | None = None,
          source: str | Path | None = None, source_hash: str | None = None,
          quiet: bool = False) -> None:
    """Compile *source* (default: this tree's _pathfind.c) into *build_lib*
    (None: in place at the repo root). *source_hash* overrides the compiled-in
    fingerprint (tests building a perturbed copy)."""
    from setuptools import Extension, setup
    src = Path(source).resolve() if source is not None else SIM / "_pathfind.c"
    digest = source_hash if source_hash is not None else fingerprint()
    macros = [("PATHFIND_SOURCE_HASH", f'"{digest}"'),
              ("PATHFIND_BUILD_ROOT", '"' + str(ROOT).replace("\\", "\\\\")
               .replace('"', '\\"') + '"')]
    tmp = None
    if build_temp is None:
        if build_lib is None:
            build_temp = ROOT / "build" / "pathfind"
        else:
            tmp = tempfile.TemporaryDirectory(prefix="pathfind-build-")
            build_temp = tmp.name
    if build_lib is None:
        out_args = ["--inplace"]
    else:
        out_args = ["--build-lib", str(Path(build_lib).resolve())]
    cwd = os.getcwd()
    # setuptools wants a relative source path under the working directory
    os.chdir(src.parent)
    try:
        setup(
            name="megamek_pathfind",
            ext_modules=[Extension("_megamek_pathfind", [src.name], define_macros=macros,
                                   extra_compile_args=["-O2"])],
            script_args=(["-q"] if quiet else []) + ["build_ext", "--build-temp",
                                                     str(build_temp), *out_args],
            script_name="build_pathfind.py",
        )
    finally:
        os.chdir(cwd)
        if tmp is not None:
            tmp.cleanup()
    if build_lib is None:
        # --inplace writes beside the source: move it to the repo root
        for f in src.parent.glob("_megamek_pathfind*.so"):
            f.replace(ROOT / f.name)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--build-lib", default=None)
    p.add_argument("--build-temp", default=None)
    a = p.parse_args()
    build(a.build_lib, build_temp=a.build_temp)
    sys.exit(0)
