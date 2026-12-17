"""Java's missile attacks of every rack size the sim's units carry, stored for the cluster-table test.

    cluster_states.py --megamek-dir D [--games 3] [--port P] [--write]

A few short real-Princess games (``tests/sim_validation/collector.collect_game_trace``,
``firing_strategy="princess"``, ``rngSeed`` 1, 2, ...): per rack in ``PAIRS`` the
unit that carries it on both sides of a Woodland duel three hexes apart, the RL unit
standing still (Java fires for it too). Every observation's ``roll_log.weapon_attacks`` with a cluster-hit
count is kept with the units (id, chassis, model) it names ->
``tests/data/cluster_states.json.gz``, read by ``tests/test_cluster_table_java.py``
(a floor of one record per rack). Without ``--write`` it prints the counts only.

``--port``: the first JVM port, 10 apart per game (default: a block leased from the
workstation's registry, else 52000).
"""
from __future__ import annotations

import argparse
import gzip
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

OUT = REPO / "tests" / "data" / "cluster_states.json.gz"
WOODLAND = "Map Set 6/16x17 Woodland"
#: rack label -> the unit that carries it (both sides of its games). SRM 6 (the
#: Trebuchet) has records in the building and sprint sets; SRM 4 had none left.
PAIRS = {"SRM 4": "Jenner JR7-D"}


def collect(megamek_dir: str, unit: str, seed: int, port: int) -> list[dict]:
    """One game's records: per observation with a cluster attack, the attacks and units."""
    from tests.sim_validation.collector import collect_game_trace
    trace = collect_game_trace(
        megamek_dir=megamek_dir, port=port, max_rounds=6, rl_unit=unit, opponent_unit=unit,
        board=WOODLAND, rl_fixed_coords=(8, 8), opponent_fixed_coords=(8, 11),
        firing_strategy="princess", rng_seed=seed)
    out, seen = [], {}
    for s in trace.steps:
        # every unit seen so far (a game-over observation lists none, or not
        # the destroyed target)
        seen.update({u["id"]: {k: u[k] for k in ("id", "chassis", "model")}
                     for u in s.raw_obs.get("units", []) if "chassis" in u})
        atts = [a for a in (s.raw_obs.get("roll_log") or {}).get("weapon_attacks", [])
                if a.get("cluster_hits", -1) != -1]
        if atts:
            out.append({"units": list(seen.values()), "weapon_attacks": atts})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--megamek-dir", required=True)
    ap.add_argument("--games", type=int, default=3, help="games per rack")
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args(argv)
    port = args.port
    if port is None:
        from megamek_gym import workstation
        port = workstation.lease_port_blocks(1) or 52000
    games, n = {}, Counter()
    k = 0
    for rack, unit in PAIRS.items():
        for seed in range(1, args.games + 1):
            recs = collect(args.megamek_dir, unit, seed, port + 10 * k)
            k += 1
            games[f"{rack}:{seed}"] = recs
            n.update(a["weapon_name"] for r in recs for a in r["weapon_attacks"])
            print(f"{rack} seed {seed}: {sum(len(r['weapon_attacks']) for r in recs)} attacks",
                  flush=True)
    print(dict(n))
    if args.write:
        head = subprocess.run(["git", "-C", args.megamek_dir, "rev-parse", "--short=10", "HEAD"],
                              capture_output=True, text=True).stdout.strip()
        with gzip.open(OUT, "wt", compresslevel=9) as f:
            json.dump({"megamek_commit": head, "board": WOODLAND, "games": games}, f,
                      separators=(",", ":"))
        print("->", OUT, OUT.stat().st_size, "bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
