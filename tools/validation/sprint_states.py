"""Java games with TacOps sprinting on, with Java's dice, for the sim's sprint rules.

Plays dual-bot Java games (both units scripted, Princess's fire control for
both, the ``tacops_sprint`` game option on: megamek branch ``rl-sprint``, the
RL list's sprint tier and the ``movement_type`` / ``moved`` observation
fields) and keeps what a sprint does:

* ``moves``: every sprint a unit made (its legal move's ``movement_type`` is
  ``MOVE_SPRINT``): the unit before the move, the other unit, Java's path
  (``path_steps``), the roll log of the move (piloting rolls with their target
  numbers and modifiers, fall facings, hit-location rolls, pilot rolls) and
  the unit after it (the next observation's, or as the round's firing phase
  began when the next observation is a new round's). ``tests/test_sprint_java.py``
  replays each through the sim's move execution on those dice.
* ``rounds``: every round in which a unit sprinted that a later observation
  reports on: Java's heat-phase breakdown (``rl.debug.heat``: movement type,
  heat buildup, weapons fired), every weapon and physical attack of the round,
  and the firing report (both units as the firing phase began, ``moved``
  included, with every weapon's to-hit number or why it cannot fire).

    poetry run python tools/validation/sprint_states.py collect --out DIR --megamek-dir MM --port 22400
    poetry run python tools/validation/sprint_states.py build DIR --write   # tests/data/sprint_states.json.gz

``MM`` must be a megamek tree with the ``rl-sprint`` branch (the bridge sends
no sprint otherwise). The cells and seeds of the stored fixture are ``CELLS``.
Dual-bot games are reproducible from their dice seed (no Princess movement).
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

FIXTURE = REPO / "tests" / "data" / "sprint_states.json.gz"
BOARDS = {"dt": "Map Set 6/16x17 City (Downtown)", "bf2": "Map Set 6/16x17 BattleForce 2",
          "wl": "Map Set 6/16x17 Woodland"}
UNITS = {"locust": "Locust LCT-1V", "jenner": "Jenner JR7-D", "treb": "Trebuchet TBT-5S",
         "preta": "Preta C-PRT-O Invictus", "hbk": "Hunchback HBK-4G", "urbie": "UrbanMech UM-R60"}
STARTS = {"dt": ((13, 1), (1, 15)), "bf2": ((5, 5), (8, 8)), "wl": ((7, 5), (8, 10))}
#: (board, unit, first seed, end seed) of the stored fixture
CELLS = (("dt", "treb", 0, 4), ("dt", "locust", 0, 4), ("dt", "hbk", 0, 3),
         ("bf2", "locust", 0, 4), ("bf2", "treb", 0, 4), ("bf2", "jenner", 0, 3),
         ("wl", "preta", 0, 3), ("wl", "hbk", 0, 3), ("wl", "urbie", 0, 3))
MAX_ROUNDS = 12
SPRINT_SHARE = 0.6
RISKY_SHARE = 0.5
NEAR = 6
HEX_STEPS = ("FORWARDS", "BACKWARDS")


def make_action(seed: int):
    """Scripted policy of both units, one ``random.Random(seed)`` per game:
    with probability 0.6 a sprint (one ending within 6 hexes of the enemy if
    there is one; among those, with probability 0.5 one whose Java success
    probability is below 1), else any legal move, uniformly."""
    rng = random.Random(seed)

    def action(obs, owner, legal):
        if not legal:
            return 0
        sprints = [i for i, m in enumerate(legal) if m.get("movement_type") == "MOVE_SPRINT"]
        if sprints and rng.random() < SPRINT_SHARE:
            near = [i for i in sprints if 0 <= legal[i].get("java_dist_to_enemy", -1) <= NEAR]
            pool = near or sprints
            risky = [i for i in pool if legal[i].get("success_probability", 1.0) < 1.0]
            if risky and rng.random() < RISKY_SHARE:
                return rng.choice(risky)
            return rng.choice(pool)
        return rng.randrange(len(legal))
    return action


def _play(job):
    from tests.sim_validation.dual_collector import collect_dual_game_trace
    board, unit, seed, port, out, megamek_dir = job
    os.environ["MEGAMEK_RL_DEBUG"] = "heat"
    trace = collect_dual_game_trace(
        megamek_dir=megamek_dir, port=port, max_rounds=MAX_ROUNDS, rl_unit=UNITS[unit],
        opponent_unit=UNITS[unit], board=BOARDS[board], rl_fixed_coords=STARTS[board][0],
        opponent_fixed_coords=STARTS[board][1], firing_strategy="princess", rng_seed=seed,
        action_fn=make_action(seed), tacops_sprint=True)
    rec = {"board": BOARDS[board], "unit": UNITS[unit], "seed": seed, "starts": STARTS[board],
           "steps": [(s.raw_obs, s.action_taken) for s in trace.steps]}
    with open(Path(out) / f"{board}_{unit}_{seed}.pkl", "wb") as f:
        pickle.dump(rec, f)
    return f"{board} {unit} seed {seed}: {len(trace.steps)} observations"


def collect(out: str, megamek_dir: str, port: int, workers: int) -> None:
    os.makedirs(out, exist_ok=True)
    jobs = []
    for board, unit, s0, s1 in CELLS:
        for seed in range(s0, s1):
            jobs.append((board, unit, seed, port, out, megamek_dir))
            port += 3
    def play(job):
        try:
            return _play(job)
        except Exception as e:      # one lost game does not stop the others
            return f"{job[0]} {job[1]} seed {job[2]}: FAILED {type(e).__name__}: {e}"
    with ThreadPoolExecutor(workers) as ex:
        for line in ex.map(play, jobs):
            print(line.splitlines()[0], flush=True)


def _mine(log: dict, key: str, entity_id: int) -> list[dict]:
    return [e for e in log.get(key, []) if e.get("entity_id") == entity_id]


def _unit(obs: dict, eid: int) -> dict | None:
    return next((u for u in obs.get("units", []) if u["id"] == eid), None)


def _game_name(game: dict) -> str:
    return f"{game['board'].split()[-1].strip('()')}:{game['unit'].split()[0]}:{game['seed']}"


def move_records(game: dict) -> list[dict]:
    """Every sprint of one stored game, with the roll log of its move.

    The roll log a movement observation carries is everything since the
    previous observation. The next observation after a unit's move is the
    other unit's movement turn of the same round (its log: this move's rolls
    only) or, when this unit moved second, the next round's first (its log:
    this move, the firing / physical / end phases). The rolls of the move are
    those up to the first weapon attack, physical attack or heat check of the
    log (``seq`` order); a record whose log mixes phases keeps only them."""
    out = []
    steps = game["steps"]
    name = _game_name(game)
    for i, (obs, action) in enumerate(steps[:-1]):
        if action < 0:
            continue
        move = obs["legal_moves"][action]
        if move.get("movement_type") != "MOVE_SPRINT":
            continue
        nxt = steps[i + 1][0]
        log = nxt.get("roll_log") or {}
        eid = obs.get("active_entity_id")
        cut = min([e["seq"] for k in ("weapon_attacks", "physical_attacks", "heat_checks")
                   for e in log.get(k, [])] or [10 ** 9])
        hexes = [s for s in move["path_steps"] if s["step_type"] in HEX_STEPS]
        quiet = nxt.get("round") == obs["round"] or (
            not nxt.get("terminated") and not nxt.get("truncated")
            and not log.get("weapon_attacks") and not log.get("physical_attacks")
            and not log.get("heat_checks"))
        out.append({
            "id": f"{name}:{i}", "board": game["board"], "unit": game["unit"],
            "round": obs["round"],
            "before": _unit(obs, eid),
            "other": next((u for u in obs["units"] if u["id"] != eid), None),
            "move": {k: move[k] for k in ("dest_x", "dest_y", "facing", "mp_used",
                                          "hexes_moved", "success_probability",
                                          "movement_type")}
            | {"path": [[s["x"], s["y"]] for s in hexes],
               "steps": [s["step_type"] for s in move["path_steps"]],
               "backward_mask": sum(1 << k for k, s in enumerate(hexes)
                                    if s["step_type"] == "BACKWARDS")},
            "psrs": [p for p in _mine(log, "psrs", eid) if p["seq"] < cut],
            "hit_locations": [h for h in _mine(log, "hit_locations", eid) if h["seq"] < cut],
            "crew_rolls": [c for c in _mine(log, "crew_rolls", eid) if c["seq"] < cut],
            "crew_damage": [c for c in _mine(log, "crew_damage", eid) if c["seq"] < cut],
            "crits": len([c for c in _mine(log, "crits", eid) if c["seq"] < cut]),
            # the unit after the move: the next observation's when nothing but
            # the move lies between ("move"), or nothing but the move and a
            # round's end without an attack ("round": no unit could fire)
            "after": _unit(nxt, eid) if quiet else None,
            "after_kind": ("move" if nxt.get("round") == obs["round"] else "round")
            if quiet else None,
            # else the unit as the round's firing phase began (the firing report
            # of the next observation: hex, facing, prone, MP, hexes; no armor)
            "after_fire": _fire_state(nxt, eid, obs["round"]),
            # Java's heat phase of the round for the unit (rl.debug.heat)
            "heat": _heat_entry(steps[i + 1:], eid, obs["round"]),
            "terminated": bool(nxt.get("terminated")),
            # Java's further movement turn after a fall (MovePathHandler: the unit
            # moves again in the same round): the move that follows is another
            # decision, the sim's one decision per round makes none
            "further_turn": nxt.get("round") == obs["round"]
            and nxt.get("active_entity_id") == eid,
        })
    return out


def _heat_entry(later: list, eid: int, rnd: int) -> dict | None:
    """The unit's heat-phase record of round *rnd*: in the roll log of the
    first later observation of another round (or the terminal one)."""
    for obs, _a in later:
        if obs.get("round") != rnd or obs.get("terminated") or obs.get("truncated"):
            log = obs.get("roll_log") or {}
            return next((h for h in log.get("heat_breakdown", [])
                         if h["entity_id"] == eid), None)
    return None


def _fire_state(obs: dict, eid: int, rnd: int) -> dict | None:
    fr = obs.get("firing_report") or {}
    if fr.get("round") != rnd:
        return None
    ents = [fr.get("rl_entity"), fr.get("opp_entity")] + list(fr.get("opp_entities") or [])
    return next((e for e in ents if e and e.get("entity_id") == eid), None)


def round_records(game: dict) -> list[dict]:
    """Every round in which a unit sprinted, read off the first observation of
    the next round (the terminal one left out: it carries no unit): its roll
    log holds the round's firing, physical and heat phases, its firing report
    both units as the firing phase began with each weapon's to-hit number
    (the report is built before any weapon fires), its units the state the
    firing validator reconstructs the units from."""
    out = []
    name = _game_name(game)
    sprinted: dict[int, set] = {}
    for obs, action in game["steps"]:
        if action >= 0 and obs["legal_moves"][action].get("movement_type") == "MOVE_SPRINT":
            sprinted.setdefault(obs["round"], set()).add(obs["active_entity_id"])
    seen = set()
    for obs, _a in game["steps"]:
        fr = obs.get("firing_report") or {}
        frnd = fr.get("round")
        if (frnd not in sprinted or frnd in seen or not obs.get("units")
                or obs.get("terminated") or obs.get("truncated")):
            continue
        seen.add(frnd)
        log = obs.get("roll_log") or {}
        out.append({
            "id": f"{name}:r{frnd}", "board": game["board"], "unit": game["unit"],
            "round": frnd, "sprinted": sorted(sprinted[frnd]),
            "weapon_attacks": log.get("weapon_attacks", []),
            "physical_attacks": log.get("physical_attacks", []),
            "heat_breakdown": log.get("heat_breakdown", []),
            "fire_obs": {"round": obs["round"], "units": obs["units"], "firing_report": fr},
        })
    return out


def build(src: str, write: bool) -> dict:
    moves, rounds = [], []
    for path in sorted(Path(src).glob("*.pkl")):
        with open(path, "rb") as f:
            game = pickle.load(f)
        moves += move_records(game)
        rounds += round_records(game)
    rolled = sum(bool(r["psrs"]) for r in moves)
    print(f"{len(moves)} sprints ({rolled} with a piloting roll), "
          f"{len(rounds)} rounds with a sprint")
    data = {"cells": [list(c) for c in CELLS], "max_rounds": MAX_ROUNDS,
            "moves": moves, "rounds": rounds}
    if write:
        with gzip.open(FIXTURE, "wt", compresslevel=9) as f:
            json.dump(data, f, separators=(",", ":"), sort_keys=True)
        print(f"wrote {FIXTURE} ({FIXTURE.stat().st_size} bytes)")
    return data


def load_fixture() -> dict:
    with gzip.open(FIXTURE, "rt") as f:
        return json.load(f)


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
