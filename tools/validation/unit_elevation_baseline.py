"""Unit.elevation vs Java's elevation by state class, on the Java state corpus.

    python tools/validation/unit_elevation_baseline.py \
        --games runs/java_corpus/4df46c5cb8/games [--sets ac10,topup,skid,probe,inside] [--write]

Prints, per source (units of the observations / entities of the firing
reports) and state class, how many states there are and in how many the sim
unit reconstructed from the Java state has Java's elevation, and the
differences by (Java elevation, sim elevation). ``--write`` stores the distinct
states with their counts as ``tests/data/java_elevation_states.json.gz`` (the
fixture of ``tests/test_unit_elevation.py::TestJavaBaseline``).
Classes and method: ``tests/sim_validation/elevation_states.py``.
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from tests.sim_validation import corpus as C                    # noqa: E402
from tests.sim_validation import elevation_states as E          # noqa: E402


def _one(path_str: str):
    game = C.read_game(Path(path_str))
    return game["meta"], E.game_rows(game, check_rebuild=True)


def print_table(res: dict) -> None:
    for source in E.SOURCES:
        print(f"== {source}")
        print(f"  {'class':14s} {'states':>8s} {'equal':>8s}  share")
        for cls in E.CLASSES:
            n, eq = res["table"][source][cls]
            share = f"{100.0 * eq / n:5.1f} %" if n else "    -"
            print(f"  {cls:14s} {n:8d} {eq:8d}  {share}")
    print("== differences (source, class, Java elevation, sim elevation): states")
    for k, v in sorted(res["diff"].items(), key=lambda kv: (kv[0][0], kv[0][1], -kv[1])):
        print(f"  {v:7d}  {k}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--games", required=True)
    ap.add_argument("--sets", default="")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    from concurrent.futures import ProcessPoolExecutor
    root = Path(args.games)
    files = sorted(str(p) for p in root.rglob("*.json.gz"))
    if args.sets:
        files = [f for f in files if Path(f).parent.name in args.sets.split(",")]
    rows: Counter = Counter()
    megamek, sets = set(), Counter()
    with ProcessPoolExecutor(args.jobs) as ex:
        for meta, r in ex.map(_one, files, chunksize=4):
            megamek.add(meta.get("megamek"))
            sets[meta["set"]] += 1
            for (source, x, y, e, inb, col), n in r.items():
                rows[(meta["board"], source, x, y, e, inb, col)] += n
    flat = [[b, s, x, y, e, inb, int(col), n] for (b, s, x, y, e, inb, col), n in sorted(
        rows.items(), key=lambda kv: tuple(str(v) for v in kv[0]))]
    print(f"{len(files)} games ({dict(sets)}), megamek {sorted(megamek)}, "
          f"{sum(r[-1] for r in flat)} states, {len(flat)} distinct")
    print_table(E.table(flat))
    if args.write:
        with gzip.GzipFile(E.FIXTURE, "wb", mtime=0) as f:
            f.write(json.dumps({"megamek": sorted(megamek), "sets": dict(sets), "games": len(files),
                                "rows": flat}, separators=(",", ":")).encode())
        print(f"-> {E.FIXTURE} ({E.FIXTURE.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
