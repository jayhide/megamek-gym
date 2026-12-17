"""Java skids into a unit (accidental charge), with Java's dice.

Plays dual-bot Java games (both units scripted, no weapon fire) on the paved
boards with a policy that looks for skids into the other unit: of the legal
ground moves that carry a skid check (``movement.skid_checks`` on Java's own
path), it prefers the one most likely to fail a check whose skid line (the
facing before the turn, ``round(hexes before / 2)`` hexes from the hex left)
crosses the other unit's hex. It keeps every move in which Java's
``processSkid`` met a unit in the way (TWGameManager.java:4459-4654): the
units before the move, Java's path, the roll log of the move and both units
after it. ``tests/test_skid_unit.py`` replays each move through the sim's move
execution on those dice and compares the result.

The roll log of the skid's avoid roll and its charge to-hit roll is not on
megamek main: it needs megamek branch ``rl-skid-charge-log`` (``skid_avoid`` /
``skid_charge`` records in ``physical_attacks``, logging only).

    python tools/validation/skid_unit_states.py collect --out DIR --megamek-dir <megamek rl-skid-charge-log> --port 26000
    python tools/validation/skid_unit_states.py build DIR --megamek-dir <megamek> --write   # tests/data/skid_unit_states.json.gz

The cells and seeds of the stored fixture are ``CELLS``. ``collect`` records
the megamek commit and ``build`` writes it to the fixture's ``megamek`` field
(``--megamek`` for a collection older than the field), as ``skid_states``.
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

FIXTURE = REPO / "tests" / "data" / "skid_unit_states.json.gz"
BOARDS = {"dt": "Map Set 6/16x17 City (Downtown)", "bf2": "Map Set 6/16x17 BattleForce 2"}
UNITS = {"locust": "Locust LCT-1V", "jenner": "Jenner JR7-D", "treb": "Trebuchet TBT-5S",
         "hbk": "Hunchback HBK-4G", "preta": "Preta C-PRT-O Invictus"}
#: start pairs per board: on Downtown the east-edge street (x = 15) and the
#: street at x = 8; on BattleForce 2 around the road
STARTS = {"dt": (((15, 15), (15, 10)), ((8, 15), (8, 10)), ((15, 2), (15, 7))),
          "bf2": (((5, 5), (8, 6)), ((4, 12), (7, 9)), ((1, 6), (4, 5)))}
#: (board, unit A, unit B, first seed, end seed) of the stored fixture
CELLS = (("dt", "locust", "locust", 0, 80), ("dt", "treb", "locust", 0, 40),
         ("dt", "locust", "hbk", 0, 40), ("dt", "jenner", "preta", 0, 30),
         ("bf2", "locust", "locust", 0, 60), ("bf2", "treb", "jenner", 0, 30))
MAX_ROUNDS = 12
HEX_STEPS = ("FORWARDS", "BACKWARDS")
SKID_TRIGGER = "running & turning on pavement"
from tests.sim_validation.reconstruct import SKID_KINDS  # noqa: E402
from tools.validation.skid_states import megamek_head, megamek_of, write_megamek  # noqa: E402


def _odds(tn: int) -> float:
    """P(2d6 >= tn)."""
    return sum(1 for a in range(1, 7) for b in range(1, 7) if a + b >= tn) / 36.0


def _path(move: dict) -> tuple[list[tuple[int, int]], int]:
    hexes = [s for s in move.get("path_steps", []) if s["step_type"] in HEX_STEPS]
    return ([(s["x"], s["y"]) for s in hexes],
            sum(1 << k for k, s in enumerate(hexes) if s["step_type"] == "BACKWARDS"))


def skid_into_score(board, me: dict, other_xy: tuple[int, int], move: dict,
                    base: int) -> float:
    """P(the move skids along a line that crosses *other_xy*): over its skid
    checks in order, P(the checks before pass) x P(this one fails) for each
    check whose skid line (terrain costs ignored) crosses the hex."""
    from megamek_gym.sim.movement import skid_checks
    path, bmask = _path(move)
    if not path:
        return 0.0
    checks = skid_checks(board, me["x"], me["y"], me["facing"], tuple(path), bmask)
    score, reach = 0.0, 1.0
    for k, mod, prev_facing, before, _facing in checks:
        p_fail = 1.0 - _odds(base + mod)
        x, y = (me["x"], me["y"]) if k == 0 else path[k - 1]
        direction = (prev_facing + 3) % 6 if bmask >> k & 1 else prev_facing
        for _ in range((before + 1) // 2):
            x, y = board.neighbor_table[x][y][direction]
            if x < 0:
                break
            if (x, y) == tuple(other_xy):
                score += reach * p_fail
                break
        reach *= 1.0 - p_fail
    return score


def staging_hexes(board, other_xy: tuple[int, int]) -> dict[tuple[int, int], int]:
    """(hex, facing) -> 1 for the hexes 3-7 hexes from *other_xy* along a
    straight hex line, faced toward it: a run from there along the line and
    a turn short of the unit is a move whose skid would cross its hex."""
    out = {}
    for d in range(6):
        x, y = other_xy
        for dist in range(1, 8):
            x, y = board.neighbor_table[x][y][d]
            if x < 0:
                break
            if dist >= 3:
                out[(x, y, (d + 3) % 6)] = 1
    return out


def make_action(seed: int, board_name: str, megamek_dir: str):
    """Both units: w.p. 0.85 the move with the best ``skid_into_score`` when
    one scores; else a prone unit gets up (any move that spends MP) w.p. 0.9;
    else w.p. 0.4 stand still, else a ground move ending on a staging hex
    (``staging_hexes``) when there is one, else one that ends closest to the
    other unit. One ``random.Random(seed)`` per game."""
    from megamek_gym.sim.board import Board
    board = Board.from_file(Path(megamek_dir) / "megamek" / "data" / "boards"
                            / f"{board_name}.board")
    rng = random.Random(seed)

    def action(obs, owner, legal):
        if not legal:
            return 0
        eid = obs.get("active_entity_id")
        me = next(u for u in obs["units"] if u["id"] == eid)
        other = next((u for u in obs["units"] if u["id"] != eid), None)
        ground = [i for i, m in enumerate(legal) if not m.get("jumping")]
        if other is None or not ground:
            return rng.randrange(len(legal))
        oxy = (other["x"], other["y"])
        if me.get("prone"):
            up = [i for i in ground if legal[i].get("mp_used", 0) > 0]
            if up and rng.random() < 0.9:
                return rng.choice(up)
            return rng.randrange(len(legal))
        base = me.get("piloting", 5)
        scored = [(skid_into_score(board, me, oxy, legal[i], base), i)
                  for i in ground if legal[i].get("success_probability", 1.0) < 1.0]
        scored = [t for t in scored if t[0] > 0]
        if scored and rng.random() < 0.85:
            return max(scored)[1]
        if rng.random() < 0.4:
            still = [i for i in ground if legal[i].get("mp_used", 0) == 0]
            if still:
                return still[0]
        stage = staging_hexes(board, oxy)
        staged = [i for i in ground
                  if (legal[i]["dest_x"], legal[i]["dest_y"], legal[i]["facing"]) in stage]
        if staged:
            return rng.choice(staged)
        dist = {i: board.hex_distance(legal[i]["dest_x"], legal[i]["dest_y"], *oxy)
                for i in ground if (legal[i]["dest_x"], legal[i]["dest_y"]) != oxy}
        if not dist:
            return rng.randrange(len(legal))
        best = min(dist.values())
        return rng.choice([i for i, d in dist.items() if d == best])
    return action


def _play(job):
    from tests.sim_validation.dual_collector import collect_dual_game_trace
    from tests.sim_validation.collector import JavaCollectionError
    board, ua, ub, seed, port, out, megamek_dir = job
    path = Path(out) / f"{board}_{ua}_{ub}_{seed}.pkl"
    if path.exists():
        return f"{board} {ua} {ub} seed {seed}: stored"
    starts = STARTS[board][seed % len(STARTS[board])]
    try:
        trace = collect_dual_game_trace(
            megamek_dir=megamek_dir, port=port, max_rounds=MAX_ROUNDS, rl_unit=UNITS[ua],
            opponent_unit=UNITS[ub], board=BOARDS[board], rl_fixed_coords=starts[0],
            opponent_fixed_coords=starts[1], firing_strategy="none", rng_seed=seed,
            action_fn=make_action(seed, BOARDS[board], megamek_dir))
    except JavaCollectionError as e:
        # Java can fail inside processSkid (a target the charge pushed off
        # the board that has not moved: resolvePilotingRolls on a unit with
        # no hex, a NullPointerException; the game stalls): kept as a record
        # of the failure, no game
        with open(Path(out) / f"{board}_{ua}_{ub}_{seed}.error.txt", "w") as f:
            f.write(str(e))
        return f"{board} {ua} {ub} seed {seed}: JAVA ERROR {str(e).splitlines()[0][:120]}"
    rec = {"board": BOARDS[board], "units": [UNITS[ua], UNITS[ub]], "seed": seed,
           "starts": starts, "megamek": megamek_head(megamek_dir), "steps": [(s.raw_obs, s.action_taken) for s in trace.steps]}
    with open(path, "wb") as f:
        pickle.dump(rec, f)
    n = sum(1 for o, _ in rec["steps"] for p in (o.get("roll_log") or {}).get("physical_attacks", [])
            if p.get("attack_type") in SKID_KINDS)
    return f"{board} {ua} {ub} seed {seed}: {len(trace.steps)} observations, {n} skid-unit records"


def collect(out: str, megamek_dir: str, port: int, workers: int) -> None:
    os.makedirs(out, exist_ok=True)
    write_megamek(out, megamek_dir)
    jobs = []
    for board, ua, ub, s0, s1 in CELLS:
        for seed in range(s0, s1):
            # three ports a game, cycling inside one leased block of 200
            jobs.append((board, ua, ub, seed, port + 3 * (len(jobs) % 60), out, megamek_dir))
    with ThreadPoolExecutor(workers) as ex:
        for line in ex.map(_play, jobs):
            print(line, flush=True)


def records_of(game: dict, board=None) -> list[dict]:
    """The moves of one stored game in which Java's skid met a unit in the
    way (a ``skid_avoid`` or ``skid_charge`` record in the roll log after it).
    With *board* (the game's board file) each record also carries Java's
    building state before and after the move (``building_states
    .building_diff``; buildings step B2)."""
    from tools.validation.building_states import building_diff
    out = []
    steps = game["steps"]
    name = (f"{next(k for k, v in BOARDS.items() if v == game['board'])}:"
            f"{'-'.join(u.split()[0] for u in game['units'])}:{game['seed']}")
    for i, (obs, action) in enumerate(steps[:-1]):
        nxt = steps[i + 1][0]
        log = nxt.get("roll_log") or {}
        eid = obs.get("active_entity_id")
        skid_unit = [p for p in log.get("physical_attacks", [])
                     if p.get("attack_type") in SKID_KINDS and p["attacker_id"] == eid]
        if not skid_unit:
            continue
        move = obs["legal_moves"][action]
        hexes = [s for s in move["path_steps"] if s["step_type"] in HEX_STEPS]
        other = next((u for u in obs["units"] if u["id"] != eid), None)
        # the other unit is done when it had a movement turn earlier this round
        earlier = [j for j, (o, _) in enumerate(steps[:i])
                   if other is not None and o.get("round") == obs["round"]
                   and o.get("active_entity_id") == other["id"]]
        done = bool(earlier)
        other_type = "none"
        if earlier:
            j = earlier[-1]
            o, a = steps[j]
            m = o["legal_moves"][a] if a >= 0 and o.get("legal_moves") else {}
            log_j = steps[j + 1][0].get("roll_log") or {}
            failed = [p for p in log_j.get("psrs", [])
                      if p["entity_id"] == other["id"] and not p["passed"]]
            if any(p["trigger"] == SKID_TRIGGER for p in failed):
                other_type = "skid"
            elif m.get("jumping"):
                other_type = "jump"
            elif failed:
                other_type = "walk"         # the sim's type after a fall in a move
            elif m.get("mp_used", 0) == 0:
                other_type = "none"
            elif m["mp_used"] <= other["mp_walk"]:
                other_type = "walk"
            else:
                other_type = "run"
        out.append({
            "id": f"{name}:{i}", "board": game["board"],
            "round": obs["round"],
            "before": next(u for u in obs["units"] if u["id"] == eid),
            "other": other, "other_done": done, "other_movement_type": other_type,
            "move": {k: move[k] for k in ("dest_x", "dest_y", "facing", "mp_used",
                                          "hexes_moved", "success_probability")}
            | {"path": [[s["x"], s["y"]] for s in hexes],
               "backward_mask": sum(1 << k for k, s in enumerate(hexes)
                                    if s["step_type"] == "BACKWARDS")},
            "roll_log": {k: log.get(k, []) for k in (
                "psrs", "hit_locations", "crew_rolls", "crew_damage", "crits",
                "physical_attacks", "breaches", "building_events")},
            # a terminal observation carries the units in ``final_units``
            # (with Java's removal condition)
            "after": {u["id"]: u for u in (nxt.get("units") or nxt.get("final_units") or [])},
            "next_active": nxt.get("active_entity_id"),
            "same_round": nxt.get("round") == obs["round"],
            "terminated": bool(nxt.get("terminated")),
            "truncated": bool(nxt.get("truncated")),
        })
        if board is not None:
            out[-1]["state"] = building_diff(obs, board)
            out[-1]["state_after"] = building_diff(nxt, board)
    return out


def build(src: str, write: bool, megamek_dir: str | None = None,
          megamek: str | None = None) -> list[dict]:
    from megamek_gym.sim.board import Board
    boards = {}
    records = []
    heads = []
    for path in sorted(Path(src).glob("*.pkl")):
        with open(path, "rb") as f:
            game = pickle.load(f)
        heads.append({"megamek": game.get("megamek")})
        board = None
        if megamek_dir:
            name = game["board"]
            if name not in boards:
                boards[name] = Board.from_file(Path(megamek_dir) / "megamek" / "data" / "boards"
                                               / f"{name}.board")
            board = boards[name]
        records += records_of(game, board)
    head = megamek_of(src, heads, megamek)
    kinds = {}
    for r in records:
        for p in r["roll_log"]["physical_attacks"]:
            if p.get("attack_type") in SKID_KINDS:
                key = (p["attack_type"], p["hit"])
                kinds[key] = kinds.get(key, 0) + 1
    print(f"{len(records)} moves with a skid into a unit; records {sorted(kinds.items())}")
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
    b.add_argument("--megamek-dir", default=None,
                   help="board files: the records then carry Java's building state")
    b.add_argument("--megamek", default=None,
                   help="the megamek commit, for a collection that does not record it")
    args = ap.parse_args()
    if args.cmd == "collect":
        collect(args.out, args.megamek_dir, args.port, args.workers)
    else:
        build(args.src, args.write, args.megamek_dir, args.megamek)


if __name__ == "__main__":
    main()
