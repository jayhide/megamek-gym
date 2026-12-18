"""Seeded Java duels of two prone meks firing both arms (T-934), stored for the
dice-stream test of ``tests/test_prone_arm_fire.py``.

    prone_arm_games.py collect --megamek-dir D --out DIR [--port P]
    prone_arm_games.py build   --src DIR [--megamek-dir D] [--write]

Each game: a dual-bot hold duel (``dual_collector.collect_dual_game_trace``,
both units through Princess's fire control, ``rngSeed`` set: megamek's
``SeededRandom``), both units put prone on the server and kept down, two hexes
apart on open ground, firing every round. The Trebuchet's plan declares its
arms interleaved (LA ML, RA ML, RA ML, LA SRM 6), the Jenner's left arm then
its right: per phase 5 of 10 declared attacks are impossible at resolution, and
Java's to-hit rolls of the possible ones sit where the stream puts them only if
every declared attack drew its 2d6. Kept in DIR as full raw observations
(``<tag>.json.gz``), stored with the fields the test reads ->
``tests/data/prone_arm_games.json.gz``.

``--port``: the JVM port (default: a block leased from the workstation's
registry, else 52400). One JVM at a time.
"""
from __future__ import annotations

import argparse
import gzip
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

FIXTURE = REPO / "tests" / "data" / "prone_arm_games.json.gz"
BOARD = "Grasslands BattleMats/32x17 Grasslands C BattleMat"
#: tag -> (rl unit, rl hex, rl facing, opp unit, opp hex, opp facing, rounds, seed)
GAMES = {
    f"treb_jenner_s{s}": ("Trebuchet TBT-5S", (15, 7), 3, "Jenner JR7-D", (15, 9), 0, 10, s)
    for s in (1, 2, 3)
}
#: the observation fields the test reads
FIELDS = ("round", "phase", "active_entity_id", "rl_moves_first", "terminated", "truncated",
          "units", "roll_log", "firing_report", "opponent_firing_report", "final_units")


def collect(megamek_dir: str, port: int, tag: str):
    from tests.sim_validation.dual_collector import collect_dual_game_trace, make_hold_action
    rl, rh, rf, opp, oh, of, rounds, seed = GAMES[tag]
    init = {"entities": [
        {"owner": 0, "x": rh[0], "y": rh[1], "facing": rf, "elevation": 0,
         "place_on_server": True, "prone": True},
        {"owner": 1, "x": oh[0], "y": oh[1], "facing": of, "elevation": 0,
         "place_on_server": True, "prone": True}]}
    return collect_dual_game_trace(
        megamek_dir=megamek_dir, port=port, max_rounds=rounds, rl_unit=rl, opponent_unit=opp,
        board=BOARD, rl_fixed_coords=rh, opponent_fixed_coords=oh, firing_strategy="princess",
        action_fn=make_hold_action(stay_prone=(0, 1)), rng_seed=seed, initial_state=init)


def cmd_collect(args) -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    port = args.port
    if port is None:
        from megamek_gym import workstation
        port = workstation.lease_port_blocks(1) or 52400
    for tag in GAMES:
        path = out / f"{tag}.json.gz"
        if path.exists():
            continue
        try:
            trace = collect(args.megamek_dir, port, tag)
        except Exception as e:  # noqa: BLE001 -- one lost game does not stop the others
            print(f"{tag}: FAILED {type(e).__name__}: {e}".splitlines()[0], flush=True)
            continue
        raw = {"tag": tag, "seed": GAMES[tag][-1], "obs": [s.raw_obs for s in trace.steps]}
        path.write_bytes(gzip.compress(json.dumps(raw).encode(), mtime=0))
        print(f"{tag}: {len(trace.steps)} observations", flush=True)
    return 0


def build(src: Path, megamek_dir: str | None) -> dict:
    games = {}
    for tag in GAMES:
        p = src / f"{tag}.json.gz"
        if not p.exists():
            continue
        raw = json.loads(gzip.decompress(p.read_bytes()))
        games[tag] = {"seed": raw["seed"],
                      "obs": [{k: o[k] for k in FIELDS if k in o} for o in raw["obs"]]}
    head = None
    if megamek_dir:
        head = subprocess.run(["git", "-C", megamek_dir, "rev-parse", "--short=10", "HEAD"],
                              capture_output=True, text=True).stdout.strip()
    return {"megamek": head, "board": BOARD, "games": games}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("collect")
    p.add_argument("--megamek-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--port", type=int, default=None)
    p = sub.add_parser("build")
    p.add_argument("--src", required=True)
    p.add_argument("--megamek-dir")
    p.add_argument("--write", action="store_true")
    args = ap.parse_args(argv)
    if args.cmd == "collect":
        return cmd_collect(args)
    data = build(Path(args.src), args.megamek_dir)
    print(len(data["games"]), "games")
    if args.write:
        with gzip.open(FIXTURE, "wt", compresslevel=9) as f:
            json.dump(data, f, separators=(",", ":"))
        print("->", FIXTURE, FIXTURE.stat().st_size, "bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
