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
``--max-rounds`` rounds.  A corner hex belongs to two strips (north and west, ...)
and is measured, stored and judged once per strip: against the opposite strip of
each, which is what the env draws it against.

Nothing is rolled before contact. From 2026-11-25 to the T-335 port
(2026-12-16) Princess's choice among equally ranked moves was a seeded draw
(the retired ``princess.tie_break_key``, keyed by the game's seed); it is now the
first of her list (Java's ``RankedPath`` creation order), so a no-contact game
no longer depends on its seed and ``--reps`` above 1 repeats the same games.
Under the draw a no-contact game depended on its seed (``1000 + i`` for the i-th
stationary hex), so the sample is the K stationary hexes with one tie stream each;
``--reps R`` plays each of them R times (seeds ``1000 + i + 10000 r``, r = 0 .. R-1;
r = 0 is the single-rep sample): R tie streams per stationary hex.  A later run
with ``--rep0 R`` measures streams R .. into a separate directory, and ``merge``
adds them to the base cells: only when both were measured on the same clean sim
commit (each cell records ``sim_commit``, git HEAD with a ``+dirty`` suffix when
``megamek_gym/`` has uncommitted changes; cells written before the field existed
are unknown) and on the same strips and hexes.  ``build`` refuses a cell that does
not start at stream 0 (an unmerged extension).

**Default exclusion** (``build``; per board, opponent unit and strip).  A start
hex is cut out of the opponent's zone for that strip only when all three hold:

1. its no-contact share is at least ``--threshold`` (0.5, the entry's original threshold);
2. the strip separates sharply: the lowest share among the hexes passing (1)
   exceeds the highest share of every other hex of the strip by at least
   ``--margin`` (0.3) -- otherwise nothing on the strip is cut;
3. at least half of its no-contact games end with Princess in a parking hex
   where Java's Princess was seen to park in the same situation
   (``JAVA_PARKING``; only City (Downtown) has one: the (9,12) / (10,12) /
   (10,13) cul-de-sac, docs/experiments/2026-11-25-passive-opponent-starts.md).

**Java-confirmed parking starts** (``JAVA_PARKING_STARTS``; user decision
2026-12-06).  A start hex listed there -- per board, opponent unit and strip,
with the hex(es) Java's Princess was seen to park on from it -- is cut on that
strip without rule (2) when the measurement still shows it: its no-contact share
is at least ``--threshold`` and at least half of its no-contact games end on one
of *its* listed parking hexes (counted into the hex's third ``measured`` number
together with the board's ``JAVA_PARKING``).  Only City (Downtown) UrbanMech,
south strip, (0,16) -> (1,15): Java's Princess, RL unit standing on (8,0), stayed
on (1,15) 38 of 40 rounds in 2 / 2 games
(docs/experiments/2026-12-04-desert-princess-parking.md, Q4); the margin rule
alone does not cut it (its strip has no 0.3 gap).

Every measured share stays in the data file (``measured``), cut or not.

    poetry run python tools/analysis/princess_start_hexes.py measure --out runs/princess_starts -k 100
    poetry run python tools/analysis/princess_start_hexes.py build runs/princess_starts --write --commit <sha>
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

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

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


def measure_hex(board, unit: str, hx, other: list, k: int, max_rounds: int,
                reps: int = 1, rep0: int = 0) -> list[dict]:
    """Princess from *hx* against a unit standing still on each of K hexes of
    *other*, *reps* times each (one tie stream per repetition, r = rep0 ..)."""
    return [play(board, unit, hx, t, max_rounds, seed=1000 + i + 10000 * r)
            for r in range(rep0, rep0 + reps)
            for i, t in enumerate(spread(other, k)) if tuple(t) != tuple(hx)]


def sim_commit(repo: Path = REPO) -> str | None:
    """git HEAD of this repo, ``+dirty`` when ``megamek_gym/`` (the sim) has
    uncommitted changes; None when git cannot tell."""
    import subprocess
    try:
        head = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
                              capture_output=True, text=True, timeout=10, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(repo), "status", "--porcelain", "--", "megamek_gym"],
                               capture_output=True, text=True, timeout=10, check=True).stdout.strip()
    except Exception:
        return None
    return head + ("+dirty" if dirty else "") if head else None


def known_commit(cell: dict) -> str | None:
    """The cell's sim commit when it identifies the code (clean); else None."""
    c = cell.get("sim_commit")
    return c if c and not c.endswith("+dirty") else None


def measure_cell(args) -> dict:
    board_name, unit, k, max_rounds, megamek_dir, reps, rep0 = args[:7]
    commit = args[7] if len(args) > 7 else sim_commit()
    t0 = time.time()
    board, w, h = load_board(board_name, megamek_dir)
    strips: dict[str, dict] = {}
    for label, zone, other in zone_pairs(board, w, h, unit):
        strips[label] = {f"{hx[0]},{hx[1]}": {"hex": list(hx),
                                              "games": measure_hex(board, unit, hx, other, k,
                                                                   max_rounds, reps, rep0)}
                         for hx in zone}
    return {"board": board_name, "unit": unit, "k": k, "max_rounds": max_rounds, "reps": reps, "rep0": rep0,
            "sim_commit": commit, "seconds": round(time.time() - t0, 1), "strips": strips}


def cmd_measure(args) -> int:
    from megamek_gym.sim.unit import SUPPORTED_UNITS
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    units = [u for u in SUPPORTED_UNITS
             if not args.units or any(u.lower().startswith(p.lower()) for p in args.units)]
    boards = [b for b in BOARDS
              if not args.boards or any(p.lower() in b.lower() for p in args.boards)]
    commit = sim_commit()
    if commit is None or commit.endswith("+dirty"):
        print(f"warning: sim commit {commit or 'unknown'}: these cells will not merge "
              f"without --allow-unknown-commit", flush=True)
    cells = [(b, u, args.k, args.max_rounds, args.megamek_dir, args.reps, args.rep0, commit)
             for b in boards for u in units]
    todo = [c for c in cells if args.force or not _cell_path(out, c[0], c[1]).exists()]
    print(f"{len(todo)} cells to measure ({len(cells) - len(todo)} on disk)", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for rec in pool.map(measure_cell, todo):
            _cell_path(out, rec["board"], rec["unit"]).write_text(json.dumps(rec))
            n_games = sum(len(h["games"]) for st in rec["strips"].values() for h in st.values())
            n_hexes = sum(len(st) for st in rec["strips"].values())
            print(f"  {rec['board']} / {rec['unit']}: {n_hexes} strip hexes, "
                  f"{n_games} games, {rec['seconds']} s", flush=True)
    return 0


def _cell_path(out: Path, board: str, unit: str) -> Path:
    slug = (board.rsplit("/", 1)[-1] + "__" + unit).replace(" ", "_").replace("(", "").replace(")", "")
    return out / f"{slug}.json"


# Parking hexes where Java's Princess was seen to stay out of sight of a stationary
# unit for 40 rounds (megamek d395ccd52c, Hunchback from (12,16) and (10,15);
# docs/experiments/2026-11-25-passive-opponent-starts.md "Java spot check").
JAVA_PARKING: dict[str, list[tuple[int, int]]] = {
    "Map Set 6/16x17 City (Downtown)": [(9, 12), (10, 12), (10, 13)],
}
THRESHOLD = 0.5
MARGIN = 0.3

# Start hexes from which Java's Princess was seen to park out of sight, per board,
# opponent unit and strip, with the hex(es) she parked on (module docstring,
# "Java-confirmed parking starts"; user decision 2026-12-06).  Cut without the
# margin rule when the measurement confirms it (``default_exclusion``).
# Downtown UrbanMech south (0,16): megamek rl-mtc-dump 4496dba65f, RL UrbanMech
# standing on (8,0), Princess from (0,16) steps to (1,15) and stays 38 rounds in
# both games (runs/analysis/desert_parking_1204/J_dt/UrbanMech_rl8-0_opp0-16_s{1,2};
# docs/experiments/2026-12-04-desert-princess-parking.md, Q4).  Only the south
# strip: the evidence is against a unit on the north edge; the corner hex's west
# strip (against the east edge) has no Java game.
JAVA_PARKING_STARTS: dict[str, dict[str, dict[str, dict[tuple[int, int], list[tuple[int, int]]]]]] = {
    "Map Set 6/16x17 City (Downtown)": {
        "UrbanMech UM-R60": {"south": {(0, 16): [(1, 15)]}},
    },
}


def java_parking_starts(board: str, unit: str, strip: str) -> dict[str, list[tuple[int, int]]]:
    """{"x,y": parking hexes} of the Java-confirmed parking starts of one strip."""
    starts = JAVA_PARKING_STARTS.get(board, {}).get(unit, {}).get(strip, {})
    return {f"{x},{y}": list(p) for (x, y), p in starts.items()}


def hex_stats(rec: dict, parking=()) -> list[int]:
    """[no-contact games, games, no-contact games ending in a *parking* hex]."""
    games = rec["games"]
    quiet = [g for g in games if g["first_los"] is None]
    parking = {tuple(p) for p in parking}
    return [len(quiet), len(games), sum(tuple(g["opp_end"]) in parking for g in quiet)]


def share(stats: list[int]) -> float:
    return stats[0] / max(stats[1], 1)


def default_exclusion(strip_stats: dict[str, list[int]], threshold: float = THRESHOLD,
                      margin: float = MARGIN, java_starts=()) -> list[list[int]]:
    """The hexes of one strip cut out by default (module docstring, rules 1-3,
    and the Java-confirmed parking starts).

    *strip_stats* maps "x,y" to ``hex_stats`` (with the board's Java parking hexes,
    plus a listed start's own parking hexes for that start).  *java_starts*: the
    strip's Java-confirmed parking starts ("x,y" keys, ``java_parking_starts``):
    cut when share >= *threshold* and half their no-contact games end parked,
    whatever rule (2) says about the rest of the strip.
    """
    high = {k: v for k, v in strip_stats.items() if share(v) >= threshold}
    cut = {k for k in java_starts if k in high and 2 * high[k][2] >= high[k][0]}
    rest = [share(v) for k, v in strip_stats.items() if k not in high]
    if high and not (rest and min(share(v) for v in high.values()) - max(rest) < margin - 1e-9):
        cut |= {k for k, v in high.items() if 2 * v[2] >= v[0]}
    return sorted([int(c) for c in k.split(",")] for k in cut)


def summarize(out: Path, threshold: float = THRESHOLD, margin: float = MARGIN) -> dict:
    """{board: {unit: {"measured": {strip: {hex: stats}}, "excluded": {strip: [...]}, ...}}}."""
    table: dict = {}
    for path in sorted(out.glob("*.json")):
        cell = json.loads(path.read_text())
        if "strips" not in cell:
            continue
        if cell.get("rep0", 0) != 0:
            raise ValueError(f"{path.name}: rep0 = {cell['rep0']}, an extension that was never merged "
                             f"into its base cell (`merge <base> <extra>`)")
        parking = JAVA_PARKING.get(cell["board"], [])
        starts = {s: java_parking_starts(cell["board"], cell["unit"], s) for s in cell["strips"]}
        measured = {s: {k: hex_stats(v, list(parking) + starts[s].get(k, [])) for k, v in hexes.items()}
                    for s, hexes in cell["strips"].items()}
        first = [g["first_los"] for hexes in cell["strips"].values() for v in hexes.values()
                 for g in v["games"] if g["first_los"] is not None]
        table.setdefault(cell["board"], {})[cell["unit"]] = {
            "measured": measured,
            "excluded": {s: default_exclusion(m, threshold, margin, starts[s]) for s, m in measured.items()},
            "at_half": {s: sorted([int(c) for c in k.split(",")] for k, v in m.items() if share(v) >= 0.5)
                        for s, m in measured.items()},
            "contact_round_median": sorted(first)[len(first) // 2] if first else None,
            "contact_round_max": max(first) if first else None,
            "k": cell["k"], "max_rounds": cell["max_rounds"], "reps": cell.get("reps", 1),
        }
    return table


def merge_cells(base: dict, add: dict, name: str = "", allow_unknown_commit: bool = False) -> dict:
    """*base* with the games of *add* (a later ``--rep0`` run of the same cell)
    appended; raises ValueError unless the two follow on exactly."""
    if (base["board"], base["unit"], base["k"], base["max_rounds"]) != (
            add["board"], add["unit"], add["k"], add["max_rounds"]):
        raise ValueError(f"{name}: board / unit / k / max_rounds differ")
    if add.get("rep0", 0) != base.get("rep0", 0) + base.get("reps", 1):
        raise ValueError(f"{name}: extra rep0 {add.get('rep0', 0)} does not follow the base's "
                         f"streams {base.get('rep0', 0)} .. {base.get('rep0', 0) + base.get('reps', 1) - 1}")
    cb, ca = known_commit(base), known_commit(add)
    if cb and ca:
        if cb != ca:
            raise ValueError(f"{name}: measured on different sim commits ({cb} vs {ca})")
    elif not allow_unknown_commit:
        raise ValueError(f"{name}: sim commit unknown or dirty (base {base.get('sim_commit')}, "
                         f"extra {add.get('sim_commit')}); --allow-unknown-commit to merge anyway")
    if {s: set(h) for s, h in base["strips"].items()} != {s: set(h) for s, h in add["strips"].items()}:
        raise ValueError(f"{name}: strips / hexes differ between base and extra")
    merged = json.loads(json.dumps(base))
    for strip, hexes in add["strips"].items():
        for key, rec in hexes.items():
            merged["strips"][strip][key]["games"].extend(rec["games"])
    merged["reps"] = base.get("reps", 1) + add["reps"]
    merged["seconds"] = round(base["seconds"] + add["seconds"], 1)
    if not (cb and ca):     # forced: the merged cell's commit is no longer one commit
        merged["sim_commit"] = None
        merged["sim_commit_unverified"] = [base.get("sim_commit"), add.get("sim_commit")]
    return merged


def cmd_merge(args) -> int:
    """Add the games of the cells in *extra* (a later ``--rep0`` run) to the
    same cells in *out*: the tie streams must follow on (rep0 = the base's reps).
    Every cell is checked before any is written; nothing is written on a failure."""
    out, extra = Path(args.out), Path(args.extra)
    merged: dict[Path, dict] = {}
    errors = []
    for path in sorted(extra.glob("*.json")):
        base_path = out / path.name
        if not base_path.exists():
            errors.append(f"{path.name}: no base cell in {out}")
            continue
        try:
            merged[base_path] = merge_cells(json.loads(base_path.read_text()), json.loads(path.read_text()),
                                            path.name, args.allow_unknown_commit)
        except ValueError as e:
            errors.append(str(e))
    if errors:
        for e in errors:
            print(f"error: {e}", file=sys.stderr)
        print("nothing merged", file=sys.stderr)
        return 1
    tmps = {}
    try:
        for base_path, cell in merged.items():
            tmp = base_path.with_name(base_path.name + ".merge-tmp")
            tmp.write_text(json.dumps(cell))
            tmps[base_path] = tmp
    except BaseException:
        for tmp in tmps.values():
            tmp.unlink(missing_ok=True)
        raise
    for base_path, tmp in tmps.items():
        os.replace(tmp, base_path)
        print(f"  {base_path.name}: reps -> {merged[base_path]['reps']}")
    return 0


def cmd_build(args) -> int:
    try:
        table = summarize(Path(args.out), args.threshold, args.margin)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    for board, units in table.items():
        print(board)
        for unit, s in units.items():
            print(f"  {unit}  (contact round median {s['contact_round_median']} max {s['contact_round_max']})")
            for strip, m in s["measured"].items():
                top = sorted(((share(v), k) for k, v in m.items()), reverse=True)
                top = [f"{k}:{v:.2f}" for v, k in top if v > 0][:12]
                print(f"    {strip:5s} {len(m):3d} hexes  excluded {[tuple(h) for h in s['excluded'][strip]]}"
                      f"  >=half {len(s['at_half'][strip])}  top {top}")
    if args.write:
        from megamek_gym.sim.deploy import PASSIVE_STARTS_FILE
        data = {
            "criterion": (
                "Princess (sim) plays the unit from the hex against a copy standing still on each of "
                "K hexes spread over the opposite deployment strip of the hex's own strip; measured per "
                "board, unit, strip and hex as [no-contact games (no line of sight at any firing phase), "
                "games, no-contact games ending in a Java parking hex]"),
            "default_rule": (
                f"excluded = share >= {args.threshold:g}, the strip's lowest such share at least "
                f"{args.margin:g} above every other share of the strip, and at least half of the hex's "
                f"no-contact games ending in a java_parking hex of the board; and a java_parking_starts "
                f"hex (Java-confirmed parking start, user decision 2026-12-06) of its board, unit and "
                f"strip whenever its share >= {args.threshold:g} and at least half of its no-contact games "
                f"end on its listed parking hexes (counted in its measured parking number), without the "
                f"margin condition"),
            "tool": "tools/analysis/princess_start_hexes.py",
            "sim_commit": args.commit,
            "k": sorted({s["k"] for u in table.values() for s in u.values()}),
            "max_rounds": sorted({s["max_rounds"] for u in table.values() for s in u.values()}),
            "reps": {b: {u: s["reps"] for u, s in units.items()} for b, units in table.items()},
            "java_parking": {b: [list(h) for h in hs] for b, hs in JAVA_PARKING.items()},
            "java_parking_starts": {b: {u: {s: {f"{x},{y}": [list(p) for p in ps]
                                                for (x, y), ps in hx.items()}
                                            for s, hx in strips.items()}
                                        for u, strips in units.items()}
                                    for b, units in JAVA_PARKING_STARTS.items()},
            "excluded": {b: {u: s["excluded"] for u, s in units.items()} for b, units in table.items()},
            "measured": {b: {u: s["measured"] for u, s in units.items()} for b, units in table.items()},
        }
        PASSIVE_STARTS_FILE.write_text(_dump(data) + "\n")
        print(f"wrote {PASSIVE_STARTS_FILE}")
    if args.json:
        Path(args.json).write_text(json.dumps(table, indent=1))
    return 0


def _dump(data: dict) -> str:
    """JSON with one line per unit and strip (the file stays reviewable as a diff)."""
    lines = ["{"]
    head = [k for k in data if k not in ("excluded", "measured")]
    for k in head:
        lines.append(f" {json.dumps(k)}: {json.dumps(data[k])},")
    for i, sec in enumerate(("excluded", "measured")):
        lines.append(f" {json.dumps(sec)}: {{")
        boards = list(data[sec].items())
        for bi, (b, units) in enumerate(boards):
            lines.append(f"  {json.dumps(b)}: {{")
            ulist = list(units.items())
            for ui, (u, strips) in enumerate(ulist):
                lines.append(f"   {json.dumps(u)}: {{")
                slist = list(strips.items())
                for si, (st, v) in enumerate(slist):
                    lines.append(f"    {json.dumps(st)}: {json.dumps(v)}" + ("," if si < len(slist) - 1 else ""))
                lines.append("   }" + ("," if ui < len(ulist) - 1 else ""))
            lines.append("  }" + ("," if bi < len(boards) - 1 else ""))
        lines.append(" }" + ("," if i == 0 else ""))
    lines.append("}")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("measure")
    m.add_argument("--out", required=True)
    m.add_argument("--units", nargs="*", help="unit name prefixes (default: every sim unit)")
    m.add_argument("--boards", nargs="*", help="board name substrings (default: the five survey boards)")
    m.add_argument("-k", type=int, default=6, help="stationary hexes per start hex")
    m.add_argument("--max-rounds", type=int, default=40)
    m.add_argument("--reps", type=int, default=1, help="tie streams per stationary hex")
    m.add_argument("--rep0", type=int, default=0,
                   help="first tie stream (to extend a measurement; merge the cells with `merge`)")
    m.add_argument("--workers", type=int, default=max(1, min(6, (os.cpu_count() or 2) - 2)))
    m.add_argument("--megamek-dir", default="../megamek")
    m.add_argument("--force", action="store_true")
    m.set_defaults(fn=cmd_measure)
    g = sub.add_parser("merge")
    g.add_argument("out")
    g.add_argument("extra")
    g.add_argument("--allow-unknown-commit", action="store_true",
                   help="merge although a cell's sim commit is unknown (measured before the field "
                        "existed) or dirty; known commits must still agree")
    g.set_defaults(fn=cmd_merge)
    b = sub.add_parser("build")
    b.add_argument("out")
    b.add_argument("--threshold", type=float, default=THRESHOLD)
    b.add_argument("--margin", type=float, default=MARGIN)
    b.add_argument("--write", action="store_true", help="write megamek_gym/sim/passive_opponent_starts.json")
    b.add_argument("--commit", default="", help="sim commit the measurement ran on (recorded in the file)")
    b.add_argument("--json")
    b.set_defaults(fn=cmd_build)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    # A workstation job: waits for room in the memory budget, runs capped (megamek_gym/workstation.py).
    from megamek_gym import workstation
    workstation.ensure_job("tool", default_workers=6)
    raise SystemExit(main())
