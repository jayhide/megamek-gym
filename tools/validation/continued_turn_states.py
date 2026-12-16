"""Java's continued movement turn after a failed get-up, with Java's dice.

Dual-bot Java games of two prone Trebuchets (no weapon fire, both scripted to
stand in place facing each other, ``make_hold_action``) whose legs and center
torso have no armor (and the right leg one point of structure): a failed
"getting up" roll's fall then goes into the structure of the location it hits,
so it rolls for critical hits there (leg actuators, hip, gyro, engine) or
destroys the right leg. Java gives the unit a further movement turn while the
MP used are below its run MP read *before* the fall's damage counts
(MovePathHandler.java:1084-1091), and applies the damage first
(``entity.applyDamage()``, :1092-1094): the continued turn's observation shows
the MP after it, its legal moves whether another GET_UP fits, and the next
attempt's target counts the slots the fall hit.

The stored seeds (``SEEDS``) were picked from seeds 1-400 on the new Java
(2026-12-16, seed-repins entry; 49, 53, 79, 110 from 1-120 before) for one such fall
each: a leg actuator (134; no seed of the 400 hits two, as 53 did), a gyro
hit (33), the right leg destroyed with 2 MP used (30), a leg actuator, the
hip and the leg destroyed in one fall (190). ``tests/test_continued_turn.py``
replays each unit's round-1 stand-up through ``Game._execute_move`` on those
dice.

    poetry run python tools/validation/continued_turn_states.py collect --out DIR --megamek-dir ../megamek --port 11999
    poetry run python tools/validation/continued_turn_states.py build DIR --write   # tests/data/continued_turn_states.json.gz

Dual-bot games are a function of the dice seed (no Princess).
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

FIXTURE = REPO / "tests" / "data" / "continued_turn_states.json.gz"
UNIT = "Trebuchet TBT-5S"
#: inject_state of both units (dual-bot: the owning client applies it)
SPEC = {"prone": True, "armor": {"RL": 0, "LL": 0, "CT": 0}, "internal": {"RL": 1}}
SEEDS = (30, 33, 134, 190)
MAX_ROUNDS = 3


def collect_one(megamek_dir: str, port: int, seed: int) -> list[dict]:
    """The raw observations of one game."""
    from tests.sim_validation.dual_collector import collect_dual_game_trace, make_hold_action
    trace = collect_dual_game_trace(
        megamek_dir=megamek_dir, port=port, max_rounds=MAX_ROUNDS, rl_unit=UNIT, opponent_unit=UNIT,
        firing_strategy="none", action_fn=make_hold_action(), rng_seed=seed,
        initial_state={"entities": [{"owner": 0, **SPEC}, {"owner": 1, **SPEC}]})
    return [st.raw_obs for st in trace.steps]


def collect(out: str, megamek_dir: str, port: int, workers: int = 4) -> None:
    from megamek_gym.java_process import JavaProcess
    Path(out).mkdir(parents=True, exist_ok=True)
    JavaProcess.warmup_classpath(megamek_dir)

    def one(i_seed):
        i, seed = i_seed
        obs = collect_one(megamek_dir, port + 20 * i, seed)
        with gzip.open(Path(out) / f"s{seed}.json.gz", "wt") as f:
            json.dump(obs, f)
        return seed, len(obs)

    with ThreadPoolExecutor(workers) as ex:
        for seed, n in ex.map(one, enumerate(SEEDS)):
            print(f"seed {seed}: {n} observations")


def slim(obs: list[dict]) -> list[dict]:
    """What the replay reads of each observation: the units (``trim_unit``),
    the roll log's records of the kinds it replays, and the in-place moves of
    the active unit (mode, facing, MP, prone)."""
    from tests.sim_validation.breach_replay import KINDS, trim_unit
    out = []
    for o in obs:
        units = [trim_unit(u) for u in o.get("units", []) if u.get("crit_state") is not None]
        me = next((u for u in units if u["id"] == o.get("active_entity_id")), None)
        moves = []
        if me is not None:
            moves = [{k: m.get(k) for k in ("dest_x", "dest_y", "facing", "mp_used", "prone")}
                     for m in o.get("legal_moves", [])
                     if (m.get("dest_x"), m.get("dest_y")) == (me["x"], me["y"])]
        log = o.get("roll_log") or {}
        out.append({"round": o.get("round"), "active": o.get("active_entity_id"),
                    "n_moves": len(o.get("legal_moves", [])), "moves_here": moves, "units": units,
                    "roll_log": {k: log.get(k) or [] for k in KINDS}})
    return out


def build(src: str, write: bool) -> None:
    games = {}
    for seed in SEEDS:
        with gzip.open(Path(src) / f"s{seed}.json.gz", "rt") as f:
            games[str(seed)] = slim(json.load(f))
    fx = {"meta": {"unit": UNIT, "board": "Map Set 6/16x17 Woodland", "spec": SPEC,
                   "max_rounds": MAX_ROUNDS, "seeds": list(SEEDS)},
          "games": games}
    data = json.dumps(fx, sort_keys=True, separators=(",", ":"))
    print(f"{len(games)} games, {len(data)} bytes of JSON")
    if write:
        with gzip.open(FIXTURE, "wt") as f:
            f.write(data)
        print(f"wrote {FIXTURE}")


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
    args = ap.parse_args()
    if args.cmd == "collect":
        collect(args.out, args.megamek_dir, args.port, args.workers)
    else:
        build(args.src, args.write)


if __name__ == "__main__":
    main()
