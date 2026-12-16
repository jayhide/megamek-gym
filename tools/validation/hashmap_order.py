"""The sim's ``java.util.HashMap`` iteration mirror against the real thing.

Princess's jump candidates (and the RL unit's Java-ordered lists) come out of a
``HashMap<CoordsWithFacing, MovePath>.values()``; the sim mirrors that order in
``movement._java_node_order`` (Python) and ``_pathfind.c`` (compiled), tree bins
included (TODO T-388). The ground truth is ``java.util.HashMap`` itself:
``HashMapOrder.java`` (this directory, JDK 21's single-file launcher, no
MegaMek) puts the keys and prints ``values()``.

Subcommands:

- ``capture --out FILE [--jobs N] [--long]``: plays the ``game_hash`` games
  (``check`` on the stored reference; its verdict is ignored) with
  ``_java_node_order`` wrapped, and writes the insertion-ordered key sets of
  every call whose map treeifies a bin, one JSON list per line (the wrapper
  makes the pathfinders run their Python bodies: slower, the same games).
- ``record --real FILE... --out FIXTURE``: the real sets (deduplicated) plus the
  synthetic ones (``synthetic_cases``: 9..40 keys forced into one bin at
  capacities 64..2048, resizes after treeification, splits that untreeify),
  answered by Java, stored as ``tests/data/hashmap_order_cases.json.gz``.
- ``check [--fixture FIXTURE | --live]``: the mirror (Python and, when built,
  compiled) against the stored answers, or against Java run now.

    python tools/validation/hashmap_order.py capture --out /tmp/real.jsonl --jobs 8
    python tools/validation/hashmap_order.py record --real /tmp/real.jsonl \\
        --out tests/data/hashmap_order_cases.json.gz
    python tools/validation/hashmap_order.py check --live
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import random
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

JAVA_SRC = Path(__file__).resolve().parent / "HashMapOrder.java"
FIXTURE = ROOT / "tests" / "data" / "hashmap_order_cases.json.gz"


def java_available() -> bool:
    return shutil.which("java") is not None


def java_orders(cases: list[list]) -> list[tuple[list[int], bool]]:
    """Each case (keys ``(x, y, facing)`` in put order) answered by a real
    ``java.util.HashMap``: (insertion indices in ``values()`` order, whether two
    distinct keys share a hash code, i.e. an identity tie-break may decide)."""
    text = "".join(" ".join(f"{x},{y},{f}" for x, y, f in keys) + "\n" for keys in cases)
    out = subprocess.run(["java", "-Xmx256m", str(JAVA_SRC)], input=text, text=True,
                         capture_output=True, check=True).stdout.splitlines()
    if len(out) != len(cases):
        raise RuntimeError(f"HashMapOrder.java answered {len(out)} of {len(cases)} cases")
    res = []
    for line in out:
        tie = line.startswith("TIE")
        toks = line.split()[1 if tie else 0:]
        res.append(([int(t) for t in toks], tie))
    return res


def _spread(k) -> int:
    from megamek_gym.sim.movement import _java_hash_coords_facing
    h = _java_hash_coords_facing(*k) & 0xFFFFFFFF
    return h ^ (h >> 16)


def synthetic_cases(seed: int = 388) -> list[list]:
    """Key sets that force one bin past 8 keys in a table of 64..2048:
    (x, y, facing) with x < 512, y < 31, so no two keys share a hash code.
    Families: the bin's keys interleaved with filler at a final capacity
    (9..40 keys in the bin); the bin filled first and the table then resized
    one to four times (a tree ``split``: halves of 7+ stay trees, of 6 or less
    untreeify; one side empty keeps the tree whole); two and three treeified
    bins; a bin that reaches 9 at a capacity under 64 (early resize) and
    later treeifies at 64."""
    rng = random.Random(seed)
    grid = [(x, y, f) for x in range(512) for y in range(31) for f in range(6)]

    def bins(cap):
        out: dict = {}
        for k in grid:
            out.setdefault(_spread(k) & (cap - 1), []).append(k)
        return out

    by_cap = {c: bins(c) for c in (64, 128, 256, 512, 1024, 2048)}
    cases = []

    def fill_keys(cap, exclude, n):
        pool = [k for k in grid if (_spread(k) & (cap - 1)) not in exclude]
        return rng.sample(pool, n)

    # (1) one bin of 9..40 keys at a final capacity, interleaved with filler
    for cap in (64, 128, 256, 512, 1024, 2048):
        b = by_cap[cap]
        for n_bin in (9, 10, 12, 16, 20, 25, 33, 40):
            big = [i for i, ks in b.items() if len(ks) >= n_bin]
            for _ in range(3):
                bi = rng.choice(big)
                same = rng.sample(b[bi], n_bin)
                lo = cap * 3 // 8 + 1 - n_bin
                hi = cap * 3 // 4 - n_bin
                n_fill = rng.randint(max(lo, 0), max(hi, 0)) if hi > 0 else 0
                fill = fill_keys(cap, {bi}, n_fill)
                keys = fill + same
                rng.shuffle(keys)
                if rng.random() < 0.5:        # the bin's keys late: treeify at cap
                    keys = fill + same
                cases.append(keys)
    # (2) the bin filled at 64, then resized 1..4 times (tree split / untreeify)
    b64 = by_cap[64]
    for n_bin in (9, 11, 13, 14, 16, 20, 26, 40):
        for n_resize in (1, 2, 3, 4):
            for _ in range(3):
                bi = rng.choice([i for i, ks in b64.items() if len(ks) >= 40])
                same = rng.sample(b64[bi], n_bin)
                fill0 = fill_keys(64, {bi}, rng.randint(25, 47 - n_bin) if n_bin < 22
                                  else 0)
                cap = 64 << n_resize
                n_more = rng.randint(cap * 3 // 8 + 1, cap * 3 // 4) - len(fill0) - n_bin
                used = set(fill0) | set(same)
                more = rng.sample([k for k in grid if k not in used], max(n_more, 0))
                keys = fill0 + same + more
                if rng.random() < 0.5:         # some of the bin's keys after a resize
                    late = rng.sample(same, n_bin // 3)
                    keys = [k for k in keys if k not in set(late)]
                    pos = rng.randint(len(keys) // 2, len(keys))
                    keys = keys[:pos] + late + keys[pos:]
                cases.append(keys)
    # (3) several treeified bins in one map
    for cap in (64, 128, 256, 512):
        b = by_cap[cap]
        big = [i for i, ks in b.items() if len(ks) >= 20]
        for nb in (2, 3):
            for _ in range(4):
                chosen = rng.sample(big, nb)
                same = [k for bi in chosen for k in rng.sample(b[bi], rng.randint(9, 20))]
                n_fill = max(cap * 3 // 8 + 1 - len(same), rng.randint(0, cap // 4))
                n_fill = min(n_fill, cap * 3 // 4 - len(same))
                keys = fill_keys(cap, set(chosen), max(n_fill, 0)) + same
                rng.shuffle(keys)
                cases.append(keys)
    # (4) a bin reaching 9 below 64 (early resize), then 9+ at 64
    for _ in range(12):
        bi = rng.choice([i for i, ks in b64.items() if len(ks) >= 30])
        same = rng.sample(b64[bi], rng.randint(12, 30))
        keys = same[:9] + fill_keys(64, {bi}, rng.randint(0, 20)) + same[9:]
        cases.append(keys)
    # (5) random board-like samples, every size (mostly no treeify: controls)
    board = [(x, y, f) for x in range(32) for y in range(17) for f in range(6)]
    for n in (9, 50, 300, 1000, 1632, len(board)):
        for _ in range(2):
            cases.append(rng.sample(board, n))
    return cases


def load_fixture(path=FIXTURE) -> list[dict]:
    with gzip.open(path, "rt") as fh:
        return json.load(fh)["cases"]


def _treeifies(keys) -> bool:
    from megamek_gym.sim.movement import _java_hashmap_capacity
    return _java_hashmap_capacity([_spread(k) for k in keys]) is None


def capture(out: str, jobs: int, long: bool) -> int:
    from megamek_gym.sim import movement as mv
    from megamek_gym.sim import princess_paths as pp
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import game_hash
    tmp = Path(out + ".parts")
    tmp.mkdir(exist_ok=True)
    orig = mv._java_node_order

    def wrapped(nodes):
        keys = list(nodes)
        if _treeifies(keys):
            with open(tmp / f"{os.getpid()}.jsonl", "a") as fh:
                fh.write(json.dumps(keys) + "\n")
        return orig(nodes)

    mv._java_node_order = wrapped
    pp._java_node_order = wrapped
    ref = "tests/data/game_hashes_long.json" if long else "tests/data/game_hashes.json"
    game_hash.main(["check", str(ROOT / ref), "--jobs", str(jobs)])
    n = 0
    with open(out, "w") as fo:
        for part in sorted(tmp.iterdir()):
            for line in part.read_text().splitlines():
                fo.write(line + "\n")
                n += 1
            part.unlink()
    tmp.rmdir()
    print(f"{n} treeified node sets -> {out}")
    return 0


def record(real: list[str], out: str) -> int:
    seen, real_cases = set(), []
    for path in real:
        for line in Path(path).read_text().splitlines():
            keys = [tuple(k) for k in json.loads(line)]
            t = tuple(keys)
            if t not in seen:
                seen.add(t)
                real_cases.append(keys)
    synth = synthetic_cases()
    cases = [("real", k) for k in real_cases] + [("synthetic", k) for k in synth]
    answers = java_orders([k for _, k in cases])
    rows = []
    for (kind, keys), (order, tie) in zip(cases, answers):
        if tie:
            raise RuntimeError("a case with equal hash codes: not reproducible")
        rows.append({"kind": kind, "treeifies": _treeifies(keys),
                     "keys": [list(k) for k in keys], "java": order})
    ver = subprocess.run(["java", "-version"], capture_output=True, text=True).stderr
    with gzip.open(out, "wt") as fh:
        json.dump({"java": ver.splitlines()[0] if ver else "?", "cases": rows}, fh,
                  separators=(",", ":"))
    n_tree = sum(r["treeifies"] for r in rows)
    print(f"{len(real_cases)} real + {len(synth)} synthetic cases ({n_tree} treeify) -> {out}")
    return 0


def mirror_orders(keys: list) -> dict:
    """The mirror's answer, as insertion indices: ``{"python": [...],
    "compiled": [...] or None}`` (compiled when the extension is built)."""
    from megamek_gym.sim import movement as mv
    index = {k: i for i, k in enumerate(keys)}
    got = {"python": [index[k] for k in mv._java_node_order(dict.fromkeys(keys))]}
    fn = getattr(mv._pathfind, "java_node_order", None)
    got["compiled"] = list(fn(keys)) if fn is not None else None
    return got


def check(rows: list[dict]) -> int:
    bad = {"python": 0, "compiled": 0}
    n_tree = 0
    for r in rows:
        keys = [tuple(k) for k in r["keys"]]
        n_tree += r["treeifies"]
        got = mirror_orders(keys)
        for form, order in got.items():
            if order is not None and order != r["java"]:
                bad[form] += 1
    print(f"{len(rows)} cases ({n_tree} treeify): python {bad['python']} differ, "
          f"compiled {bad['compiled']} differ")
    return 1 if any(bad.values()) else 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("capture")
    c.add_argument("--out", required=True)
    c.add_argument("--jobs", type=int, default=4)
    c.add_argument("--long", action="store_true")
    r = sub.add_parser("record")
    r.add_argument("--real", nargs="*", default=[])
    r.add_argument("--out", default=str(FIXTURE))
    k = sub.add_parser("check")
    k.add_argument("--fixture", default=str(FIXTURE))
    k.add_argument("--live", action="store_true",
                   help="ask Java now (the fixture's keys plus the synthetic sets)")
    a = p.parse_args(argv)
    if a.cmd == "capture":
        return capture(a.out, a.jobs, a.long)
    if a.cmd == "record":
        return record(a.real, a.out)
    rows = load_fixture(a.fixture)
    if a.live:
        answers = java_orders([[tuple(k) for k in r["keys"]] for r in rows])
        for r, (order, _tie) in zip(rows, answers):
            r["java"] = order
    return check(rows)


if __name__ == "__main__":
    sys.exit(main())
