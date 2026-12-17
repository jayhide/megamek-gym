"""Java games with TacOps sprinting on, with Java's dice, for the sim's sprint rules.

Plays dual-bot Java games (both units scripted, Princess's fire control for
both, the ``tacops_sprint`` game option on: megamek branch ``rl-sprint``, the
RL list's sprint tier and the ``movement_type`` / ``moved`` observation
fields) and keeps what a sprint does:

* ``moves``: every sprint a unit made (its legal move's ``movement_type`` is
  ``MOVE_SPRINT``): the unit before the move, the other unit, Java's path
  (``path_steps``), the roll log of the move (piloting rolls with their target
  numbers and modifiers, fall facings, hit-location rolls, critical rolls with
  the slots they destroyed, pilot rolls) and
  the unit after it (the next observation's, or as the round's firing phase
  began when the next observation is a new round's). ``tests/test_sprint_java.py``
  replays each through the sim's move execution on those dice.
* ``rounds``: every round in which a unit sprinted that a later observation
  reports on: Java's heat-phase breakdown (``rl.debug.heat``: movement type,
  heat buildup, weapons fired), every weapon and physical attack of the round,
  and the firing report (both units as the firing phase began, ``moved``
  included, with every weapon's to-hit number or why it cannot fire).

* ``melee``: single-bot games against the real Princess (``MELEE_CELLS``),
  her weapons all destroyed so kicks and punches are her only attacks, the RL
  unit scripted to end its move next to her, by a sprint or by a walk / run
  (``melee_action``), never firing: every observation (legal moves left out)
  for ``tests/sim_validation/physical_exchange.validate_physical_trace`` --
  her kicks and punches at a unit that sprinted that round, the -1 "target
  sprinted" (PhysicalAttackAction.java:253 -> Compute.getTargetMovementModifier)
  in Java's to-hit number -- and her per-path physical terms (the bridge's
  ``rl.debug.physk`` dump, ``princess_physical_states.parse_log``): her
  guess of a sprinted enemy's kick. Her own sprint paths (her guess of the
  enemy's kick at them, ``TH_TAR_SPRINT``, FireControl.java:384-387) are not
  among them: Java's Princess sprints only in her long-range list's
  decorations (PathDecorator.java:132), never next to the enemy in these games.

    poetry run python tools/validation/sprint_states.py collect --out DIR --megamek-dir MM [--port P]
    poetry run python tools/validation/sprint_states.py collect-melee --out DIR/melee --megamek-dir MM [--port P]
    poetry run python tools/validation/sprint_states.py build DIR --melee DIR/melee --write   # tests/data/sprint_states.json.gz

``MM`` must be a megamek tree with the ``rl-sprint`` branch (the bridge sends
no sprint otherwise; megamek main since 2026-12-07). ``--port``: the first JVM
port, 3 apart per game (default: a block leased from the workstation's
registry, else 52000). The cells and seeds of the stored fixture are ``CELLS``.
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


def _first_port(port: int | None) -> int:
    if port is not None:
        return port
    from megamek_gym import workstation
    return workstation.lease_port_blocks() or 52000


def collect(out: str, megamek_dir: str, port: int | None, workers: int) -> None:
    os.makedirs(out, exist_ok=True)
    port = _first_port(port)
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


#: (RL unit, Princess's unit, first seed, end seed) of the melee games, on Woodland
MELEE_CELLS = (("hbk", "locust", 0, 10), ("treb", "jenner", 0, 10), ("hbk", "hbk", 0, 8),
               ("jenner", "jenner", 0, 8))
MELEE_BOARD = "wl"
MELEE_STARTS = ((7, 5), (8, 9))
MELEE_ROUNDS = 12
MELEE_SPRINT_SHARE = 0.6


def melee_action(seed: int):
    """Scripted RL policy of the melee games, one ``random.Random(seed)`` per
    game: a sprint with probability 0.6, else a walk / run (never a jump);
    among those, one ending next to Princess's unit if there is one, else one
    ending nearest to it."""
    rng = random.Random(seed)

    def action(obs, legal):
        if not legal:
            return 0
        sprint = rng.random() < MELEE_SPRINT_SHARE
        kind = [i for i, m in enumerate(legal)
                if (m.get("movement_type") == "MOVE_SPRINT") == sprint
                and m.get("movement_type") != "MOVE_JUMP"
                and m.get("java_dist_to_enemy", -1) >= 1]
        if not kind:
            return rng.randrange(len(legal))
        near = min(legal[i]["java_dist_to_enemy"] for i in kind)
        return rng.choice([i for i in kind if legal[i]["java_dist_to_enemy"] == near])
    return action


def _slim_obs(obs: dict, action: int) -> dict:
    """*obs* without its legal moves; *action*: the move the RL unit made from
    it (``chosen_move``, its path steps left out)."""
    out = {k: v for k, v in obs.items() if k not in ("legal_moves", "pre_filter_legal_moves")}
    moves = obs.get("legal_moves") or []
    if 0 <= action < len(moves):
        out["chosen_move"] = {k: v for k, v in moves[action].items() if k != "path_steps"}
    return out


def _play_melee(job):
    from tests.sim_validation.collector import collect_game_trace
    from megamek_gym.sim.unit import UNIT_TEMPLATES
    sys.path.insert(0, str(REPO / "tools" / "validation"))
    import princess_physical_states as pps
    unit, opp, seed, port, out, megamek_dir = job
    starts, board = MELEE_STARTS, BOARDS[MELEE_BOARD]
    names = [n for n in os.environ.get("MEGAMEK_RL_DEBUG", "").split(",") if n]
    os.environ["MEGAMEK_RL_DEBUG"] = ",".join(sorted(set(names) | {"heat", "physk"}))
    tmpl = UNIT_TEMPLATES[UNITS[opp]]
    ents = [{"owner": 1, "weapons_destroyed": list(range(len(tmpl.weapons) + tmpl.has_ams))}]
    trace = collect_game_trace(
        megamek_dir=megamek_dir, port=port, max_rounds=MELEE_ROUNDS, rl_unit=UNITS[unit],
        opponent_unit=UNITS[opp], board=board,
        rl_fixed_coords=starts[0], opponent_fixed_coords=starts[1],
        firing_strategy="none", rng_seed=seed, initial_state={"entities": ents},
        action_fn=melee_action(seed), tacops_sprint=True)
    log = Path(megamek_dir) / f"rl_java_{port}.log"
    # a step's action_taken is the move made from the observation before it
    steps = trace.steps
    acts = [st.action_taken for st in steps[1:]] + [-1]
    rec = {"board": board, "unit": UNITS[unit], "opponent": UNITS[opp],
           "seed": seed, "starts": starts, "rl_owner": trace.rl_owner_id,
           "steps": [[_slim_obs(st.raw_obs, a), a] for st, a in zip(steps, acts)],
           "phys": pps.parse_log(log) if log.exists() else None}
    with open(Path(out) / f"melee_{unit}_{opp}_{seed}.pkl", "wb") as f:
        pickle.dump(rec, f)
    sprints = sum(1 for o, _a in rec["steps"]
                  if (o.get("chosen_move") or {}).get("movement_type") == "MOVE_SPRINT")
    pas = sum(len((o.get("roll_log") or {}).get("physical_attacks", [])) for o, _a in rec["steps"])
    return (f"melee {unit} / {opp} seed {seed}: {len(trace.steps)} observations, {sprints} sprints, "
            f"{pas} physical attacks, {len(rec['phys'] or [])} Princess decisions")


def collect_melee(out: str, megamek_dir: str, port: int | None, workers: int) -> None:
    os.makedirs(out, exist_ok=True)
    port = _first_port(port)
    jobs = []
    for unit, opp, s0, s1 in MELEE_CELLS:
        for seed in range(s0, s1):
            if not (Path(out) / f"melee_{unit}_{opp}_{seed}.pkl").exists():
                # a stored game is kept: her games are not reproducible
                jobs.append((unit, opp, seed, port, out, megamek_dir))
            port += 3

    def play(job):
        try:
            return _play_melee(job)
        except Exception as e:      # one lost game does not stop the others
            return f"melee {job[0]} / {job[1]} seed {job[2]}: FAILED {type(e).__name__}: {e}"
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
            # the building events of the move (a skid into a building: its
            # charge, the basement roll of the hex; megamek rl-building-fields)
            "building_events": [e for e in log.get("building_events", []) if e["seq"] < cut],
            # the critical rolls of the move (a fall's): Java's roll and the
            # slots it destroyed (the slot dice are not logged)
            "crits": [{k: c[k] for k in ("seq", "location", "roll", "num_crits",
                                         "crits_applied")}
                      for c in _mine(log, "crits", eid) if c["seq"] < cut],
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


_MELEE_OBS_KEYS = ("round", "rl_moves_first", "active_entity_id", "units", "chosen_move",
                   "terminated", "truncated")
_MELEE_LOG_KEYS = ("physical_attacks", "psrs", "initiative")


def melee_record(game: dict) -> dict:
    """One melee game as stored: every observation with the fields the tests
    read (the units, the RL unit's move, the physical attacks and piloting
    rolls of the roll log) and Princess's decisions with an enemy that had
    moved (``rl.debug.physk``: her state and her per-path physical terms)."""
    steps = []
    for obs, _a in game["steps"]:
        o = {k: obs[k] for k in _MELEE_OBS_KEYS if k in obs}
        log = obs.get("roll_log") or {}
        o["roll_log"] = {k: log[k] for k in _MELEE_LOG_KEYS if k in log}
        steps.append(o)
    return {"board": game["board"], "unit": game["unit"], "opponent": game["opponent"],
            "seed": game["seed"], "rl_owner": game["rl_owner"], "steps": steps,
            "princess": [{"state": d["state"], "paths": d["paths"]}
                         for d in game["phys"] or [] if d["state"]["moved"]]}


def build(src: str, write: bool, melee: str | None = None) -> dict:
    moves, rounds = [], []
    for path in sorted(Path(src).glob("*.pkl")):
        with open(path, "rb") as f:
            game = pickle.load(f)
        moves += move_records(game)
        rounds += round_records(game)
    rolled = sum(bool(r["psrs"]) for r in moves)
    print(f"{len(moves)} sprints ({rolled} with a piloting roll), "
          f"{len(rounds)} rounds with a sprint")
    games = []
    for path in sorted(Path(melee).glob("melee_*.pkl")) if melee else []:
        with open(path, "rb") as f:
            games.append(melee_record(pickle.load(f)))
    if melee:
        print(f"{len(games)} melee games")
    data = {"cells": [list(c) for c in CELLS], "max_rounds": MAX_ROUNDS,
            "moves": moves, "rounds": rounds,
            "melee_cells": [list(c) for c in MELEE_CELLS], "melee": games}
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
    c.add_argument("--port", type=int, default=None)
    c.add_argument("--workers", type=int, default=4)
    m = sub.add_parser("collect-melee")
    m.add_argument("--out", required=True)
    m.add_argument("--megamek-dir", required=True)
    m.add_argument("--port", type=int, default=None)
    m.add_argument("--workers", type=int, default=3)
    b = sub.add_parser("build")
    b.add_argument("src")
    b.add_argument("--write", action="store_true")
    b.add_argument("--melee", default=None, help="the melee games' directory")
    args = ap.parse_args()
    if args.cmd == "collect":
        collect(args.out, args.megamek_dir, args.port, args.workers)
    elif args.cmd == "collect-melee":
        collect_melee(args.out, args.megamek_dir, args.port, args.workers)
    else:
        build(args.src, args.write, args.melee)


if __name__ == "__main__":
    main()
