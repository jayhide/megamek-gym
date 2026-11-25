"""Which start hexes does the sim's Princess never come to the fight from?

Measurement behind ``megamek_gym/sim/passive_opponent_starts.json`` (the opponent
start hexes ``MegaMekSimEnv`` cuts out of its deployment zones by default;
``MegaMekConfig.exclude_passive_opponent_starts``).

For a board and a unit (mirror match), every hex of the four deployment strips
(north / south rows of ``deploy_axis: ns``, west / east columns of ``ew``, after
the connectivity filter) is tried as Princess's start.  Against each she plays K
games in which the other unit *stands still* on one of K hexes spread evenly over
the opposite strip; nobody is controlled by a policy.  A game is "no contact" when
the two units never have line of sight to each other at a firing phase in
``--max-rounds`` rounds.  A start hex is **passive** when at least ``--share`` of
its K games are no-contact (default one half).

Princess's movement is deterministic and nothing is rolled before contact, so a
no-contact game does not depend on the seed: the K stationary hexes are the
sample, not K dice streams.

    poetry run python tools/analysis/princess_start_hexes.py measure --out runs/princess_starts
    poetry run python tools/analysis/princess_start_hexes.py build runs/princess_starts
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

BOARDS = [
    "Map Set 6/16x17 Woodland",
    "Map Set 3/16x17 Desert Mountain 2",
    "Map Set 6/16x17 BattleForce 2",
    "Map Set 6/16x17 City (Downtown)",
    "Grasslands BattleMats/32x17 Grasslands C BattleMat",
]


def load_board(board_name: str, megamek_dir: str = "../megamek"):
    from megamek_gym.config import MegaMekConfig
    from megamek_gym.sim.env import MegaMekSimEnv
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cfg = MegaMekConfig(board=board_name, megamek_dir=megamek_dir)
    return MegaMekSimEnv._load_board(cfg), cfg.resolved_board_width, cfg.resolved_board_height


def zone_pairs(board, width: int, height: int, unit: str) -> list[tuple[str, list, list]]:
    """(label, opponent strip, opposite strip) for the four strips of the board."""
    from megamek_gym.sim.deploy import base_zones
    from megamek_gym.sim.movement import connected_deploy_hexes
    from megamek_gym.sim.unit import UNIT_TEMPLATES
    out = []
    for axis, names in (("ns", ("north", "south")), ("ew", ("west", "east"))):
        a, b = base_zones(board, width, height, axis)
        a, b = connected_deploy_hexes([UNIT_TEMPLATES[unit]], board, a, b)
        out.append((names[0], a, b))
        out.append((names[1], b, a))
    return out


def spread(zone: list, k: int) -> list:
    """K hexes spread evenly over *zone* (by position along the strip)."""
    if len(zone) <= k:
        return list(zone)
    return [zone[round(i * (len(zone) - 1) / (k - 1))] for i in range(k)]


def play(board, unit: str, opp_start, rl_start, max_rounds: int, seed: int) -> dict:
    """One game: Princess from *opp_start* against a unit standing still on *rl_start*."""
    from megamek_gym.sim.game import Game
    game = Game(rl_unit_name=unit, opponent_unit_names=unit, rl_start=tuple(rl_start),
                opp_starts=tuple(opp_start), max_rounds=max_rounds,
                rng=random.Random(seed), board=board)
    obs = game.reset(seed=seed)
    los = game.los_table
    first_los = None
    opp_hexes = []
    while not (game.terminated or game.truncated):
        rl = game.rl_unit
        moves = obs["legal_moves"]
        stay = [i for i, m in enumerate(moves)
                if (m["dest_x"], m["dest_y"], m["facing"]) == (rl.x, rl.y, rl.facing)
                and m.get("mp_used", 0) == 0]
        n_before = len(game.round_log)
        obs = game.step(stay[0] if stay else 0)
        for e in game.round_log[n_before:]:
            snap = (e.get("phase_snapshots") or {}).get("post_movement")
            if not snap or len(snap) < 2:
                continue
            a, b = snap[0], snap[1]
            opp_hexes.append((b["x"], b["y"]))
            if first_los is None and los.has_los(a["x"], a["y"], b["x"], b["y"]):
                first_los = e["round"]
    opp = game.opp_units[0]
    static_from = len(opp_hexes)
    while static_from > 0 and opp_hexes[static_from - 1] == opp_hexes[-1]:
        static_from -= 1
    return {"rl_start": list(rl_start), "first_los": first_los, "rounds": game.round,
            "outcome": game.game_outcome, "opp_end": [opp.x, opp.y],
            "opp_static_from_round": static_from + 1 if opp_hexes else None,
            "opp_hexes_visited": len(set(opp_hexes))}


def measure_cell(args) -> dict:
    board_name, unit, k, max_rounds, megamek_dir = args
    t0 = time.time()
    board, w, h = load_board(board_name, megamek_dir)
    hexes: dict[str, dict] = {}
    for label, zone, other in zone_pairs(board, w, h, unit):
        targets = spread(other, k)
        for hx in zone:
            key = f"{hx[0]},{hx[1]}"
            games = [play(board, unit, hx, t, max_rounds, seed=1000 + i)
                     for i, t in enumerate(targets) if tuple(t) != tuple(hx)]
            rec = hexes.setdefault(key, {"hex": list(hx), "strips": [], "games": []})
            rec["strips"].append(label)
            rec["games"].extend(games)
    return {"board": board_name, "unit": unit, "k": k, "max_rounds": max_rounds,
            "seconds": round(time.time() - t0, 1), "hexes": hexes}


def cmd_measure(args) -> int:
    from megamek_gym.sim.unit import SUPPORTED_UNITS
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    units = [u for u in SUPPORTED_UNITS
             if not args.units or any(u.lower().startswith(p.lower()) for p in args.units)]
    boards = [b for b in BOARDS
              if not args.boards or any(p.lower() in b.lower() for p in args.boards)]
    cells = [(b, u, args.k, args.max_rounds, args.megamek_dir) for b in boards for u in units]
    todo = [c for c in cells if args.force or not _cell_path(out, c[0], c[1]).exists()]
    print(f"{len(todo)} cells to measure ({len(cells) - len(todo)} on disk)", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for rec in pool.map(measure_cell, todo):
            _cell_path(out, rec["board"], rec["unit"]).write_text(json.dumps(rec))
            n_games = sum(len(h["games"]) for h in rec["hexes"].values())
            print(f"  {rec['board']} / {rec['unit']}: {len(rec['hexes'])} hexes, "
                  f"{n_games} games, {rec['seconds']} s", flush=True)
    return 0


def _cell_path(out: Path, board: str, unit: str) -> Path:
    slug = (board.rsplit("/", 1)[-1] + "__" + unit).replace(" ", "_").replace("(", "").replace(")", "")
    return out / f"{slug}.json"


def no_contact_share(rec: dict) -> float:
    games = rec["games"]
    return sum(g["first_los"] is None for g in games) / max(len(games), 1)


def summarize(out: Path, share: float) -> dict:
    """{board: {unit: {"passive": [...], "hexes": n, "histogram": {...}}}} from the cell files."""
    table: dict = {}
    for path in sorted(out.glob("*.json")):
        cell = json.loads(path.read_text())
        if "hexes" not in cell:
            continue
        shares = {k: no_contact_share(v) for k, v in cell["hexes"].items()}
        passive = sorted(tuple(cell["hexes"][k]["hex"]) for k, s in shares.items() if s >= share)
        hist: dict[str, int] = {}
        for s in shares.values():
            lab = "0" if s == 0 else "1" if s == 1 else "<half" if s < 0.5 else ">=half"
            hist[lab] = hist.get(lab, 0) + 1
        first = [g["first_los"] for v in cell["hexes"].values() for g in v["games"]
                 if g["first_los"] is not None]
        table.setdefault(cell["board"], {})[cell["unit"]] = {
            "passive": [list(h) for h in passive], "hexes": len(shares), "histogram": hist,
            "contact_round_median": sorted(first)[len(first) // 2] if first else None,
            "contact_round_max": max(first) if first else None,
            "k": cell["k"], "max_rounds": cell["max_rounds"],
        }
    return table


def cmd_build(args) -> int:
    table = summarize(Path(args.out), args.share)
    for board, units in table.items():
        print(board)
        for unit, s in units.items():
            print(f"  {unit:26s} hexes {s['hexes']:3d}  no-contact share {s['histogram']}  "
                  f"contact round median {s['contact_round_median']} max {s['contact_round_max']}  "
                  f"passive: {[tuple(h) for h in s['passive']]}")
    if args.write:
        from megamek_gym.sim.deploy import PASSIVE_STARTS_FILE
        data = {
            "criterion": (
                f"Princess (sim) plays the unit from the hex against a copy standing still on each of "
                f"K hexes spread over the opposite deployment strip; passive = no line of sight between "
                f"the units at any firing phase in at least {args.share:g} of those games"),
            "tool": "tools/analysis/princess_start_hexes.py",
            "sim_commit": args.commit,
            "k": sorted({s["k"] for u in table.values() for s in u.values()}),
            "max_rounds": sorted({s["max_rounds"] for u in table.values() for s in u.values()}),
            "boards": {b: {u: s["passive"] for u, s in units.items()} for b, units in table.items()},
        }
        PASSIVE_STARTS_FILE.write_text(json.dumps(data, indent=1) + "\n")
        print(f"wrote {PASSIVE_STARTS_FILE}")
    if args.json:
        Path(args.json).write_text(json.dumps(table, indent=1))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("measure")
    m.add_argument("--out", required=True)
    m.add_argument("--units", nargs="*", help="unit name prefixes (default: every sim unit)")
    m.add_argument("--boards", nargs="*", help="board name substrings (default: the five survey boards)")
    m.add_argument("-k", type=int, default=6, help="stationary hexes per start hex")
    m.add_argument("--max-rounds", type=int, default=40)
    m.add_argument("--workers", type=int, default=max(1, min(6, (os.cpu_count() or 2) - 2)))
    m.add_argument("--megamek-dir", default="../megamek")
    m.add_argument("--force", action="store_true")
    m.set_defaults(fn=cmd_measure)
    b = sub.add_parser("build")
    b.add_argument("out")
    b.add_argument("--share", type=float, default=0.5)
    b.add_argument("--write", action="store_true", help="write megamek_gym/sim/passive_opponent_starts.json")
    b.add_argument("--commit", default="", help="sim commit the measurement ran on (recorded in the file)")
    b.add_argument("--json")
    b.set_defaults(fn=cmd_build)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
