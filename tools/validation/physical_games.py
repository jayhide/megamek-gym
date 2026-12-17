"""Stored real-Princess games of the physical fixtures, replayed without a JVM.

    physical_games.py collect --set treb|stream --megamek-dir D --out DIR [--games N] [--lanes 4] [--port P]
    physical_games.py build   --set treb|stream --src DIR [--megamek-dir D] [--write]

Each game is one ``tests/sim_validation/physical_exchange.collect_physical_trace``
(Princess's weapons destroyed, she kicks and punches a thin-armored RL unit;
``rngSeed`` set, megamek's ``SeededRandom``), kept in DIR as its full raw
observations (``<tag>.json.gz``) and stored with ``physical_exchange.game_record``:

* ``treb``: ``--games`` games of ``physical_trebuchet_jenner``, seeds 101, 102,
  ... (tag ``g<k>_s<seed>``; Princess's games are not reproducible from a
  seed, the seed only fixes the dice stream) ->
  ``tests/data/physical_trebuchet_jenner_games.json.gz``, the fixture of
  ``tests/test_physical_replay_games.py``;
* ``stream``: ``STREAM_GAMES`` (single left / right punches, kicks; tag
  ``<fixture>_<seed>``) -> ``tests/data/physical_stream_games.json.gz``, the
  fixture of ``tests/test_physical_stream.py``.

``--port``: the first JVM port, 10 apart per game (default: blocks leased from
the workstation's registry, else 52000).
"""
from __future__ import annotations

import argparse
import gzip
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tests.sim_validation import physical_exchange as PE  # noqa: E402

WOODLAND = "Map Set 6/16x17 Woodland"
TREB = "physical_trebuchet_jenner"
FIXTURES = {"treb": REPO / "tests" / "data" / "physical_trebuchet_jenner_games.json.gz",
            "stream": REPO / "tests" / "data" / "physical_stream_games.json.gz"}
#: (fixture, seeds) of the stream set
STREAM_GAMES = (("physical_punch_left", (1, 2, 3, 4)), ("physical_punch_right", (1, 2)),
                ("physical_preta_hunchback", (1, 2)))
TREB_SEED0 = 101


def jobs(which: str, games: int) -> list[tuple[str, str, int]]:
    """(tag, fixture, seed) of the set's games."""
    if which == "stream":
        return [(f"{name}_{s}", name, s) for name, seeds in STREAM_GAMES for s in seeds]
    return [(f"g{k:02d}_s{TREB_SEED0 + k}", TREB, TREB_SEED0 + k) for k in range(games)]


def cmd_collect(args) -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    todo = [j for j in jobs(args.set, args.games) if not (out / f"{j[0]}.json.gz").exists()]
    port = args.port
    if port is None:
        from megamek_gym import workstation
        port = workstation.lease_port_blocks(-(-10 * len(todo) // workstation.PORT_BLOCK)) or 52000

    def run(k_job):
        k, (tag, name, seed) = k_job
        try:
            trace = PE.collect_physical_trace(args.megamek_dir, port + 10 * k, name, seed)
        except Exception as e:  # noqa: BLE001 -- one lost game does not stop the others
            return f"{tag}: FAILED {type(e).__name__}: {e}".splitlines()[0]
        raw = {"tag": tag, "fixture": name, "seed": seed,
               "obs": [s.raw_obs for s in trace.steps]}
        (out / f"{tag}.json.gz").write_bytes(gzip.compress(json.dumps(raw).encode(), mtime=0))
        return f"{tag}: {len(trace.steps)} observations"

    with ThreadPoolExecutor(args.lanes) as ex:
        for line in ex.map(run, enumerate(todo)):
            print(line, flush=True)
    return 0


def build(which: str, src: Path, megamek_dir: str | None, games: int | None = None) -> dict:
    out = {}
    for tag, _name, _seed in jobs(which, games or 10 ** 6):
        p = src / f"{tag}.json.gz"
        if not p.exists():
            if which == "stream":
                raise FileNotFoundError(p)
            continue
        raw = json.loads(gzip.decompress(p.read_bytes()))
        out[tag] = {"seed": raw["seed"],
                    "obs": [{k: o[k] for k in PE.RECORD_FIELDS if k in o} for o in raw["obs"]]}
    head = None
    if megamek_dir:
        head = subprocess.run(["git", "-C", megamek_dir, "rev-parse", "--short=10", "HEAD"],
                              capture_output=True, text=True).stdout.strip()
    if which == "stream":
        return {"megamek": head, "board": WOODLAND, "games": out}
    return {"fixture": TREB, "board": WOODLAND, "megamek_commit": head, "games": out}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("collect")
    p.add_argument("--set", choices=sorted(FIXTURES), required=True)
    p.add_argument("--megamek-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--games", type=int, default=61, help="treb: games to play")
    p.add_argument("--lanes", type=int, default=4)
    p.add_argument("--port", type=int, default=None)
    p = sub.add_parser("build")
    p.add_argument("--set", choices=sorted(FIXTURES), required=True)
    p.add_argument("--src", required=True)
    p.add_argument("--megamek-dir")
    p.add_argument("--games", type=int, default=None, help="treb: the first N games only")
    p.add_argument("--write", action="store_true")
    args = ap.parse_args(argv)
    if args.cmd == "collect":
        return cmd_collect(args)
    data = build(args.set, Path(args.src), args.megamek_dir, args.games)
    print(len(data["games"]), "games")
    if args.write:
        path = FIXTURES[args.set]
        with gzip.open(path, "wt", compresslevel=9) as f:
            json.dump(data, f, separators=(",", ":"))
        print("->", path, path.stat().st_size, "bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
