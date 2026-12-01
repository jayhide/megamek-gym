"""Java collection for weapon fire and Princess's attacks with a unit inside a
building (buildings step B4): ``tests/data/building_fire_states.json.gz``, the
fixture of ``tests/test_buildings_fire.py``.

    building_fire_states.py collect --megamek-dir D --port 52000 --out DIR
    building_fire_states.py build   --src DIR [--write]

``collect`` plays every duel of ``tests/sim_validation/building_fire.py``
(``BUILDING_FIRE_FIXTURES``: dual-bot hold duels, both units firing through
Princess's fire control, one or both seated inside a building on the server's
copy) and every real-Princess game of ``BUILDING_ATTACK_CASES`` (the RL unit
holding inside a building, Princess beside it; the bridge's ``rl.debug.melee``
dump on) and pickles them into DIR. ``build`` slims them into the fixture.
Megamek: any build with the ``rl-building-fields`` hooks (``4df46c5cb8``,
main since then), no change of its own; JVM ports from ``--port`` in steps of
20.
"""
from __future__ import annotations

import argparse
import gzip
import json
import pickle
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from tests.sim_validation import building_fire as BF  # noqa: E402

FIXTURE = REPO / "tests" / "data" / "building_fire_states.json.gz"


def cmd_collect(args) -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [("fire", n) for n in BF.BUILDING_FIRE_FIXTURES] + [
        ("attack", n) for n in BF.BUILDING_ATTACK_CASES]

    def run(k_job):
        k, (kind, name) = k_job
        port = args.port + 20 * k
        if kind == "fire":
            data = {"trace": BF.collect_building_fire_trace(args.megamek_dir, port, name)}
        else:
            trace, recs = BF.collect_building_attack(args.megamek_dir, port, name)
            data = {"trace": trace, "melee": recs}
        pickle.dump(data, open(out / f"{kind}_{name}.pkl", "wb"))
        return kind, name, len(data["trace"].steps)

    with ThreadPoolExecutor(args.lanes) as ex:
        for r in ex.map(run, enumerate(jobs)):
            print(*r, flush=True)
    return 0


def _slim_melee(r: dict) -> dict:
    out = dict(r)
    for side in ("from", "to"):
        d = dict(r[side])
        u = {k: v for k, v in d["unit"].items()
             if k not in ("legal_moves", "pre_filter_legal_moves", "crit_slots")}
        cs = u.get("crit_state")
        if cs:
            u["crit_state"] = {k: v for k, v in cs.items() if k != "crit_slots"}
        d["unit"] = u
        out[side] = d
    return out


def build(src: Path, megamek_dir: str | None = None) -> dict:
    fire, attack = {}, {}
    for name in BF.BUILDING_FIRE_FIXTURES:
        p = src / f"fire_{name}.pkl"
        if p.exists():
            fire[name] = BF.slim_trace(pickle.load(open(p, "rb"))["trace"])
    for name in BF.BUILDING_ATTACK_CASES:
        p = src / f"attack_{name}.pkl"
        if p.exists():
            d = pickle.load(open(p, "rb"))
            attack[name] = {"trace": BF.slim_trace(d["trace"]),
                            "melee": [_slim_melee(r) for r in d["melee"]]}
    meta = {"source": "tools/validation/building_fire_states.py"}
    if megamek_dir:
        meta["megamek"] = subprocess.run(["git", "-C", megamek_dir, "rev-parse", "--short=10", "HEAD"],
                                         capture_output=True, text=True).stdout.strip()
    return {"meta": meta, "fire": fire, "attack": attack}


def load_fixture(path: Path = FIXTURE) -> dict:
    return json.loads(gzip.decompress(path.read_bytes()))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("collect")
    p.add_argument("--megamek-dir", required=True)
    p.add_argument("--port", type=int, default=52000)
    p.add_argument("--lanes", type=int, default=6)
    p.add_argument("--out", required=True)
    p = sub.add_parser("build")
    p.add_argument("--src", required=True)
    p.add_argument("--megamek-dir")
    p.add_argument("--write", action="store_true")
    args = ap.parse_args(argv)
    if args.cmd == "collect":
        return cmd_collect(args)
    data = build(Path(args.src), args.megamek_dir)
    print(len(data["fire"]), "duels,", len(data["attack"]), "Princess games")
    if args.write:
        FIXTURE.write_bytes(gzip.compress(json.dumps(data, separators=(",", ":")).encode(), mtime=0))
        print("->", FIXTURE, FIXTURE.stat().st_size, "bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
