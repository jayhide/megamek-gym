"""Java's RL legal-move lists of the JVM position probes, stored for a check
without a JVM (T-252): ``tests/test_position_probes.py``.

The probes are the validation fixtures ``downtown_*_probes`` / ``bf2_*_probes``
(``tests/conftest.py`` ``_build_trace_tasks``, ``collect_position_probes``): a
pristine unit placed on every hex of the board (on a building's roof there),
one facing, and Java's legal-move list from that start. A validation session
pickles each collected fixture to its spill directory under ``--basetemp``
(``tests/conftest.py`` ``_spill``); ``build`` reads those pickles:

    poetry run python tools/validation/position_probe_states.py build \\
        DIR/downtown_trebuchet_probes.pkl ... --megamek 6463b6e96d --collected 2026-12-17 --write

Stored per collection: the units of the first probe (both sides), and per probe
the unit fields that differ from them (the probed unit's hex, elevation, ...)
and Java's moves as distinct variants ``[x, y, facing, mp_used, hexes_moved,
jump, success probability]``. Java lists some variants twice (the stay-in-place
move as both a walk and a run, the same variant by two paths): a variant is
stored once per distinct probability. A probe whose unit has already moved or
whose observation has no list is left out, as ``validate_legal_moves`` skips it.
"""

from __future__ import annotations

import argparse
import gzip
import json
import pickle
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

FIXTURE = REPO / "tests" / "data" / "position_probe_states.json.gz"


def variant(m: dict) -> tuple:
    """(x, y, facing, mp_used, hexes_moved, jump) of a legal move, Java's or the sim's."""
    return (m["dest_x"], m["dest_y"], m["facing"], m["mp_used"], m["hexes_moved"],
            bool(m.get("jumping") or m.get("is_jump")))


def variants(moves: list[dict]) -> set[tuple]:
    """The distinct (variant..., success probability) rows of a list."""
    return {variant(m) + (m.get("success_probability", 1.0),) for m in moves}


def _collection(probes) -> dict:
    owner = probes.rl_owner_id
    kept = [p for p in probes.probes
            if not (p.raw_obs.get("terminated") or p.raw_obs.get("truncated"))
            and p.raw_obs.get("legal_moves")
            and next(u for u in p.raw_obs["units"] if u["owner"] == owner
                     and u.get("crit_state") is not None).get("mp_used", 0) == 0]
    base = kept[0].raw_obs["units"]
    rows = []
    for p in kept:
        units = p.raw_obs["units"]
        assert len(units) == len(base)
        diff = {}
        for i, (u, b) in enumerate(zip(units, base)):
            assert u.keys() == b.keys(), (p.x, p.y)
            d = {k: v for k, v in u.items() if v != b[k]}
            if d:
                diff[str(i)] = d
        rows.append({"probe": [p.x, p.y, p.facing], "units": diff,
                     "moves": sorted(list(v) for v in variants(p.raw_obs["legal_moves"]))})
    opp = probes.config.opponent_unit
    opp = opp if isinstance(opp, str) else opp[0]
    assert len(base) == 2, "1v1 probes only"
    return {"board": probes.config.board, "unit": probes.config.rl_unit,
            "opponent": opp, "rl_owner": owner,
            "units": base, "probes": rows}


def build(paths: list[str], megamek: str, collected: str) -> dict:
    out = {"megamek": megamek, "collected": collected, "collections": {}}
    for path in paths:
        with open(path, "rb") as f:
            probes = pickle.load(f)
        name = Path(path).stem.removesuffix("_probes")
        out["collections"][name] = _collection(probes)
        print(f"{name}: {len(out['collections'][name]['probes'])} probes, "
              f"{sum(len(r['moves']) for r in out['collections'][name]['probes'])} variants")
    return out


def load(path: Path = FIXTURE) -> dict:
    with gzip.open(path, "rt") as f:
        return json.load(f)


def observation(coll: dict, row: dict) -> dict:
    """The probe's ``units`` as Java sent them (the stored base plus the probe's
    own fields)."""
    units = []
    for i, b in enumerate(coll["units"]):
        u = dict(b)
        u.update(row["units"].get(str(i), {}))
        units.append(u)
    return {"units": units}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="write the fixture from collected probe pickles")
    b.add_argument("pickles", nargs="+")
    b.add_argument("--megamek", required=True, help="megamek commit the probes were collected on")
    b.add_argument("--collected", required=True, help="date of the collection (YYYY-MM-DD)")
    b.add_argument("--write", action="store_true", help=f"write {FIXTURE.relative_to(REPO)}")
    a = ap.parse_args()
    data = build(a.pickles, a.megamek, a.collected)
    blob = json.dumps(data, separators=(",", ":"), sort_keys=True).encode()
    packed = gzip.compress(blob, compresslevel=9, mtime=0)
    print(f"{len(blob)} bytes, {len(packed)} gzipped")
    if a.write:
        FIXTURE.write_bytes(packed)
        print(f"wrote {FIXTURE}")


if __name__ == "__main__":
    main()
