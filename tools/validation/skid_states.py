"""Java moves that run and turn on pavement, with Java's dice, for the skid rule.

Plays dual-bot Java games (both units scripted, no weapon fire) on the boards
with paved roads, choosing moves that carry a piloting roll (Java's own
``success_probability`` < 1) most of the time, and keeps every move in which
Java rolled "running & turning on pavement" (``Entity.checkSkid``): the unit
before the move, Java's path (``path_steps``), the roll log of the move
(piloting rolls with the fall facing, hit-location rolls, pilot rolls) and the
unit after it. ``tests/test_skid.py`` replays each move through the sim's move
execution on those dice and compares the result.

    poetry run python tools/validation/skid_states.py collect --out DIR --megamek-dir ../megamek --port 14400
    poetry run python tools/validation/skid_states.py build DIR --write   # tests/data/skid_states.json.gz

``collect`` records the megamek commit (each game's ``megamek``, the
directory's ``MEGAMEK`` file) and ``build`` writes it to the fixture's
``megamek`` field (``--megamek`` for a collection older than the field).

The cells and seeds of the stored fixture are ``CELLS``. A game is not
reproducible beyond its dice seed only in what the scripted policy picks from
Java's legal-move order, which is deterministic here (no Princess).
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import pickle
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

FIXTURE = REPO / "tests" / "data" / "skid_states.json.gz"
BOARDS = {"dt": "Map Set 6/16x17 City (Downtown)", "bf2": "Map Set 6/16x17 BattleForce 2"}
UNITS = {"locust": "Locust LCT-1V", "jenner": "Jenner JR7-D", "treb": "Trebuchet TBT-5S",
         "preta": "Preta C-PRT-O Invictus", "hbk": "Hunchback HBK-4G", "urbie": "UrbanMech UM-R60"}
STARTS = {"dt": ((8, 1), (8, 16)), "bf2": ((5, 5), (8, 6))}
#: (board, unit, first seed, end seed) of the stored fixture
CELLS = (("dt", "locust", 0, 6), ("dt", "treb", 0, 6), ("dt", "jenner", 0, 4),
         ("dt", "preta", 0, 4), ("bf2", "locust", 0, 4), ("bf2", "jenner", 0, 4),
         ("dt", "hbk", 0, 3), ("dt", "urbie", 0, 2), ("bf2", "treb", 0, 3))
MAX_ROUNDS = 12
RISKY_SHARE = 0.8
HEX_STEPS = ("FORWARDS", "BACKWARDS")
SKID_TRIGGER = "running & turning on pavement"
#: the file a collection directory names its megamek commit in
MEGAMEK_FILE = "MEGAMEK"


def megamek_head(megamek_dir: str) -> str:
    """The megamek checkout's commit (10 hex digits): the fixture's provenance."""
    import subprocess
    return subprocess.run(["git", "-C", str(megamek_dir), "rev-parse", "--short=10", "HEAD"],
                          capture_output=True, text=True, check=True).stdout.strip()


def write_megamek(out: str, megamek_dir: str) -> str:
    """Record the collection's megamek commit in *out* (``MEGAMEK_FILE``); a
    directory already collected on another commit is refused."""
    head = megamek_head(megamek_dir)
    f = Path(out) / MEGAMEK_FILE
    if f.exists() and f.read_text().strip() != head:
        raise SystemExit(f"{out} was collected on megamek {f.read_text().strip()}, not {head}")
    f.write_text(head + "\n")
    return head


def megamek_of(src: str, games: list[dict], override: str | None) -> str:
    """The megamek commit of a collection: each game's ``megamek``, else the
    directory's ``MEGAMEK_FILE``, else *override* (``build --megamek``, for a
    collection older than the field); every source must agree."""
    seen = {g["megamek"] for g in games if g.get("megamek")}
    f = Path(src) / MEGAMEK_FILE
    if f.exists():
        seen.add(f.read_text().strip())
    if override:
        seen.add(override)
    if len(seen) != 1:
        raise SystemExit(f"{src}: the megamek commit is {'ambiguous: ' + str(sorted(seen)) if seen else 'unknown: pass --megamek'}")
    return seen.pop()


def make_action(seed: int):
    """Scripted policy of both units: with probability 0.8 a legal ground move
    whose Java success probability is below 1 (if there is one), else any
    legal move, uniformly; one ``random.Random(seed)`` per game."""
    rng = random.Random(seed)

    def action(obs, owner, legal):
        if not legal:
            return 0
        risky = [i for i, m in enumerate(legal)
                 if m.get("success_probability", 1.0) < 1.0 and not m.get("jumping")]
        if risky and rng.random() < RISKY_SHARE:
            return rng.choice(risky)
        return rng.randrange(len(legal))
    return action


def _play(job):
    from tests.sim_validation.dual_collector import collect_dual_game_trace
    board, unit, seed, port, out, megamek_dir = job
    trace = collect_dual_game_trace(
        megamek_dir=megamek_dir, port=port, max_rounds=MAX_ROUNDS, rl_unit=UNITS[unit],
        opponent_unit=UNITS[unit], board=BOARDS[board], rl_fixed_coords=STARTS[board][0],
        opponent_fixed_coords=STARTS[board][1], firing_strategy="none", rng_seed=seed,
        action_fn=make_action(seed))
    rec = {"board": BOARDS[board], "unit": UNITS[unit], "seed": seed, "starts": STARTS[board],
           "megamek": megamek_head(megamek_dir), "steps": [(s.raw_obs, s.action_taken) for s in trace.steps]}
    with open(Path(out) / f"{board}_{unit}_{seed}.pkl", "wb") as f:
        pickle.dump(rec, f)
    return f"{board} {unit} seed {seed}: {len(trace.steps)} observations"


def collect(out: str, megamek_dir: str, port: int, workers: int) -> None:
    os.makedirs(out, exist_ok=True)
    write_megamek(out, megamek_dir)
    jobs = []
    for board, unit, s0, s1 in CELLS:
        for seed in range(s0, s1):
            jobs.append((board, unit, seed, port, out, megamek_dir))
            port += 3
    with ThreadPoolExecutor(workers) as ex:
        for line in ex.map(_play, jobs):
            print(line, flush=True)


def _mine(log: dict, key: str, entity_id: int) -> list[dict]:
    return [e for e in log.get(key, []) if e.get("entity_id") == entity_id]


def records_of(game: dict) -> list[dict]:
    """The moves of one stored game in which Java rolled a skid check."""
    out = []
    steps = game["steps"]
    name = f"{game['board'].split()[-1].strip('()')}:{game['unit'].split()[0]}:{game['seed']}"
    for i, (obs, action) in enumerate(steps[:-1]):
        nxt = steps[i + 1][0]
        log = nxt.get("roll_log") or {}
        eid = obs.get("active_entity_id")
        psrs = _mine(log, "psrs", eid)
        if not any(p["trigger"] == SKID_TRIGGER for p in psrs):
            continue
        move = obs["legal_moves"][action]
        hexes = [s for s in move["path_steps"] if s["step_type"] in HEX_STEPS]
        out.append({
            "id": f"{name}:{i}", "board": game["board"], "unit": game["unit"],
            "round": obs["round"],
            "before": next(u for u in obs["units"] if u["id"] == eid),
            "other": next((u for u in obs["units"] if u["id"] != eid), None),
            "move": {k: move[k] for k in ("dest_x", "dest_y", "facing", "mp_used",
                                          "hexes_moved", "success_probability")}
            | {"path": [[s["x"], s["y"]] for s in hexes],
               "backward_mask": sum(1 << k for k, s in enumerate(hexes)
                                    if s["step_type"] == "BACKWARDS")},
            "psrs": psrs,
            "hit_locations": _mine(log, "hit_locations", eid),
            "crew_rolls": _mine(log, "crew_rolls", eid),
            "crew_damage": _mine(log, "crew_damage", eid),
            "crits": len(_mine(log, "crits", eid)),
            # a skid into the other unit (its avoid roll / the charge:
            # tests/test_skid_unit.py replays those)
            "skid_unit": sum(a.get("attacker_id") == eid for a in log.get("physical_attacks", [])),
            "after": next((u for u in nxt["units"] if u["id"] == eid), None),
            "same_round": nxt.get("round") == obs["round"],
            "terminated": bool(nxt.get("terminated")),
            "truncated": bool(nxt.get("truncated")),
        })
    return out


def build(src: str, write: bool, megamek: str | None = None) -> list[dict]:
    records = []
    games = []
    for path in sorted(Path(src).glob("*.pkl")):
        with open(path, "rb") as f:
            games.append(pickle.load(f))
        records += records_of(games[-1])
    head = megamek_of(src, games, megamek)
    failed = sum(any(not p["passed"] for p in r["psrs"] if p["trigger"] == SKID_TRIGGER)
                 for r in records)
    print(f"{len(records)} moves with a skid check, {failed} with a failed one")
    if write:
        with gzip.open(FIXTURE, "wt", compresslevel=9) as f:
            json.dump({"cells": [list(c) for c in CELLS], "max_rounds": MAX_ROUNDS,
                       "megamek": head, "records": records}, f, separators=(",", ":"),
                      sort_keys=True)
        print(f"wrote {FIXTURE} ({FIXTURE.stat().st_size} bytes)")
    return records


def load_fixture() -> list[dict]:
    with gzip.open(FIXTURE, "rt") as f:
        return json.load(f)["records"]


def fixture_megamek() -> str:
    """The megamek commit the stored fixture was collected on."""
    with gzip.open(FIXTURE, "rt") as f:
        return json.load(f)["megamek"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--out", required=True)
    c.add_argument("--megamek-dir", required=True)
    c.add_argument("--port", type=int, required=True)
    c.add_argument("--workers", type=int, default=4)
    b = sub.add_parser("build")
    b.add_argument("src")
    b.add_argument("--write", action="store_true")
    b.add_argument("--megamek", default=None,
                   help="the megamek commit, for a collection that does not record it")
    args = ap.parse_args()
    if args.cmd == "collect":
        collect(args.out, args.megamek_dir, args.port, args.workers)
    else:
        build(args.src, args.write, args.megamek)


if __name__ == "__main__":
    main()
