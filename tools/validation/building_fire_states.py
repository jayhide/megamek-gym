"""Java collection for weapon fire and Princess's attacks with a unit inside a
building (buildings step B4): ``tests/data/building_fire_states.json.gz``, the
fixture of ``tests/test_buildings_fire.py``.

    building_fire_states.py collect      --megamek-dir D --out DIR [--port P]
    building_fire_states.py build        --src DIR [--megamek-dir D] [--write]
    building_fire_states.py collect-same --megamek-dir D --out DIR [--port P]
    building_fire_states.py build-same   --src DIR [--megamek-dir D] [--write]

``collect`` plays every duel of ``tests/sim_validation/building_fire.py``
(``BUILDING_FIRE_FIXTURES`` at its seed and the further seeds of
``BUILDING_FIRE_SEEDS``, stored as ``name/seed``: dual-bot hold duels, both units firing through
Princess's fire control, one or both seated inside a building on the server's
copy) and every real-Princess game of ``BUILDING_ATTACK_CASES`` (the RL unit
holding inside a building, Princess beside it; the bridge's ``rl.debug.melee``
dump on) and pickles them into DIR. ``build`` slims them into the fixture.
Megamek: any build with the ``rl-building-fields`` hooks (``4df46c5cb8``,
main since then), no change of its own; JVM ports from ``--port`` in steps of
20 (default: blocks leased from the workstation's registry, else 52000).

``collect-same`` / ``build-same``: the real-Princess games of
``SAME_BUILDING_ATTACK_CASES`` (Princess inside the same building as the RL
unit: same level, both in basements, a level apart; weaponless) with the
``rl.debug.melee`` dump, one game per listed seed ->
``tests/data/building_same_attack_states.json.gz``, the fixture of
``tests/test_buildings_same.py``, with the hold duels of
``SAME_BUILDING_FIRE_FIXTURES`` (two units a floor apart inside one building).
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

from megamek_gym.java_process import DEFAULT_JVM_POOL  # noqa: E402
from tests.sim_validation import building_fire as BF  # noqa: E402

FIXTURE = REPO / "tests" / "data" / "building_fire_states.json.gz"
SAME_FIXTURE = REPO / "tests" / "data" / "building_same_attack_states.json.gz"


def _first_port(args, jobs: int) -> int:
    """``--port``, or the base of enough port blocks leased for *jobs* JVMs
    20 ports apart (the workstation's registry; 52000 where it is off)."""
    if args.port is not None:
        return args.port
    from megamek_gym import workstation
    blocks = -(-20 * jobs // workstation.PORT_BLOCK)
    return workstation.lease_port_blocks(blocks) or 52000


def _pkl(kind: str, key: str) -> str:
    """The raw file of a duel (``name`` or ``name/seed``) or a Princess game."""
    return f"{kind}_{key.replace('/', '_s')}.pkl"


def cmd_collect(args) -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    # a stored file is kept (the duels replay from their dice seed; her games
    # are not reproducible)
    jobs = [("fire", key, name, seed) for key, name, seed in BF.duel_keys()] + [
        ("attack", n, n, None) for n in BF.BUILDING_ATTACK_CASES]
    jobs = [j for j in jobs if not (out / _pkl(j[0], j[1])).exists()]
    args.port = _first_port(args, len(jobs))

    def run(k_job):
        k, (kind, key, name, seed) = k_job
        port = args.port + 20 * k
        if kind == "fire":
            data = {"trace": BF.collect_building_fire_trace(args.megamek_dir, port, name, seed)}
        else:
            trace, recs = BF.collect_building_attack(args.megamek_dir, port, name)
            data = {"trace": trace, "melee": recs}
        pickle.dump(data, open(out / _pkl(kind, key), "wb"))
        return kind, key, len(data["trace"].steps)

    with ThreadPoolExecutor(args.lanes) as ex:
        for r in ex.map(run, enumerate(jobs)):
            print(*r, flush=True)
    return 0


def cmd_collect_same(args) -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(n, seed) for n, case in BF.SAME_BUILDING_ATTACK_CASES.items() for seed in case[-1]]
    jobs += [(n, None) for n in BF.SAME_BUILDING_FIRE_FIXTURES]
    args.port = _first_port(args, len(jobs))

    def run(k_job):
        k, (name, seed) = k_job
        port = args.port + 20 * k
        if seed is None:
            trace = BF.collect_building_fire_trace(args.megamek_dir, port, name)
            pickle.dump({"trace": trace}, open(out / f"fire_{name}.pkl", "wb"))
            return name, len(trace.steps)
        trace, recs = BF.collect_same_building_attack(args.megamek_dir, port, name, seed)
        pickle.dump({"trace": trace, "melee": recs}, open(out / f"same_{name}_{seed}.pkl", "wb"))
        return name, seed, len(trace.steps), len(recs)

    with ThreadPoolExecutor(args.lanes) as ex:
        for r in ex.map(run, enumerate(jobs)):
            print(*r, flush=True)
    return 0


def build_same(src: Path, megamek_dir: str | None = None) -> dict:
    games = {}
    for name, case in BF.SAME_BUILDING_ATTACK_CASES.items():
        for seed in case[-1]:
            p = src / f"same_{name}_{seed}.pkl"
            if p.exists():
                d = pickle.load(open(p, "rb"))
                games[f"{name}/{seed}"] = {"trace": BF.slim_trace(d["trace"]),
                                           "melee": [_slim_melee(r) for r in d["melee"]]}
    fire = {}
    for name in BF.SAME_BUILDING_FIRE_FIXTURES:
        p = src / f"fire_{name}.pkl"
        if p.exists():
            fire[name] = BF.slim_trace(pickle.load(open(p, "rb"))["trace"])
    meta = {"source": "tools/validation/building_fire_states.py build-same"}
    if megamek_dir:
        meta["megamek"] = subprocess.run(["git", "-C", megamek_dir, "rev-parse", "--short=10", "HEAD"],
                                         capture_output=True, text=True).stdout.strip()
    return {"meta": meta, "games": games, "fire": fire}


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
    for key, _name, _seed in BF.duel_keys():
        p = src / _pkl("fire", key)
        if p.exists():
            fire[key] = BF.slim_trace(pickle.load(open(p, "rb"))["trace"])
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
    p.add_argument("--port", type=int, default=None)
    p.add_argument("--lanes", type=int, default=DEFAULT_JVM_POOL, help="JVMs at once")
    p.add_argument("--out", required=True)
    p = sub.add_parser("build")
    p.add_argument("--src", required=True)
    p.add_argument("--megamek-dir")
    p.add_argument("--write", action="store_true")
    p = sub.add_parser("collect-same")
    p.add_argument("--megamek-dir", required=True)
    p.add_argument("--port", type=int, default=None)
    p.add_argument("--lanes", type=int, default=4)
    p.add_argument("--out", required=True)
    p = sub.add_parser("build-same")
    p.add_argument("--src", required=True)
    p.add_argument("--megamek-dir")
    p.add_argument("--write", action="store_true")
    args = ap.parse_args(argv)
    if args.cmd == "collect":
        return cmd_collect(args)
    if args.cmd == "collect-same":
        return cmd_collect_same(args)
    if args.cmd == "build-same":
        data = build_same(Path(args.src), args.megamek_dir)
        print(len(data["games"]), "games,", sum(len(g["melee"]) for g in data["games"].values()),
              "dump records")
        if args.write:
            SAME_FIXTURE.write_bytes(gzip.compress(json.dumps(data, separators=(",", ":")).encode(),
                                                   mtime=0))
            print("->", SAME_FIXTURE, SAME_FIXTURE.stat().st_size, "bytes")
        return 0
    data = build(Path(args.src), args.megamek_dir)
    print(len(data["fire"]), "duels,", len(data["attack"]), "Princess games")
    if args.write:
        FIXTURE.write_bytes(gzip.compress(json.dumps(data, separators=(",", ":")).encode(), mtime=0))
        print("->", FIXTURE, FIXTURE.stat().st_size, "bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
