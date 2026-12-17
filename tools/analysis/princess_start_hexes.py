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

Dice can be rolled before contact: on City (Downtown) and BattleForce 2 a unit
can skid or fall (and take pilot damage) out of sight, so a no-contact game there
depends on its dice stream (seed ``1000 + i + 10000 r`` for the i-th stationary
hex and stream r).  Princess's choice among equally ranked moves is no longer a
draw (T-335: the first of her list, Java's ``RankedPath`` creation order), so a
game in which nothing is rolled before contact is the same in every stream.
``--reps R`` plays R streams per stationary hex (r = 0 .. R-1); a later run with ``--rep0 R`` measures
streams R .. into a separate directory, and ``merge`` adds them to the base
cells: only when both were measured on the same clean sim commit (each cell
records ``sim_commit``, git HEAD with a ``+dirty`` suffix when ``megamek_gym/``
has uncommitted changes; cells written before the field existed are unknown)
and on the same strips and hexes.  ``build`` refuses a cell that does not start
at stream 0 (an unmerged extension).

**Java games** (``java``; only City (Downtown), ``JAVA_BOARDS``).  The sim
measurement does not decide what is cut: it selects which starts Java's
Princess is asked about (user decision 2026-12-16,
docs/experiments/2026-12-16-recollect-p6-passive-starts.md).  A Java game is
the same game on the Java backend: real Princess from the start hex, firing on,
forced withdrawal off, the RL unit standing still on a hex of the opposite
strip, 40 rounds.  It is *parked* when it runs to the round cap without contact
(no line of sight between the two units at any recorded decision, by the sim's
LOS table, and no damage to either unit).  A game counts for every strip of
its start whose opposite strip holds its stationary hex (a corner start lies on
two strips).  ``java_plan`` asks Java about (a) every (unit, strip, start) that
already has a Java game, filled to the three hexes of ``spread(opposite, 3)``
(seed 1); (b) every one whose sim no-contact share is at least one half
(``SIM_ASK``), the same three games; (c) every one whose first three games are
within one game of the threshold with fewer than ``JAVA_SETTLED`` (6) games
(``java_split``: a 1- or 2-of-3 start, a corner start at 3 of 4 or 5) three more
on the same hexes, seed 2, then 3, ... until it has 6 (seeded real-Princess
games are not reproducible from JVM to JVM, so a repeat is a new sample).  ``java`` plays the plan until it is empty (resumable: a game on disk
is not played again).

**Default exclusion** (``build``; per board, opponent unit and strip).  A start
hex is cut out of the opponent's zone for that strip when Java's Princess is
shown to park from it: at least ``JAVA_MIN_GAMES`` (3) Java games and at least
two thirds of them parked (``java_cut``).  The file keeps, next to each asked
hex, [parked games, Java games] (``java``) and the sim measurement of every
hex of every measured board (``measured``: [no-contact games, games]).

    poetry run python tools/analysis/princess_start_hexes.py measure --out runs/princess_starts -k 100
    poetry run python tools/analysis/princess_start_hexes.py java runs/princess_java --cells runs/princess_starts
    poetry run python tools/analysis/princess_start_hexes.py build runs/princess_starts --java runs/princess_java --write

``build`` refuses Java records that name no ``megamek_commit`` (the first P6
records predate the field) unless ``--java-commit`` names it.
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


def hex_stats(rec: dict) -> list[int]:
    """[no-contact games, games] of one measured hex."""
    games = rec["games"]
    return [sum(g["first_los"] is None for g in games), len(games)]


def share(stats: list[int]) -> float:
    return stats[0] / max(stats[1], 1)


# --- Java games --------------------------------------------------------------

JAVA_BOARDS = ["Map Set 6/16x17 City (Downtown)"]
JAVA_K = 3              # stationary hexes per start: spread(opposite strip, 3)
JAVA_MIN_GAMES = 3      # a start is judged on at least this many Java games
JAVA_SETTLED = 6        # a start within one game of the threshold is judged on at least this many
JAVA_MAX_ROUNDS = 40
SIM_ASK = 0.5           # sim no-contact share from which Java is asked about a start


def java_cut(parked: int, games: int) -> bool:
    """Java's Princess is shown to park from the start: at least
    ``JAVA_MIN_GAMES`` games and at least two thirds of them parked."""
    return games >= JAVA_MIN_GAMES and 3 * parked >= 2 * games


def java_split(parked: int, games: int) -> bool:
    """The start is within one game of the threshold (one of its games going
    the other way would change ``java_cut``) and has fewer than
    ``JAVA_SETTLED`` games: more are played (``java_plan`` (c)).  At three
    games, a 1- or 2-of-3 start; a corner start counts 4, 5 or 7 games on a
    strip (games against a hex on two strips count for both)."""
    if games < JAVA_MIN_GAMES or games >= JAVA_SETTLED:
        return False
    cut = java_cut(parked, games)
    return any(0 <= q <= games and java_cut(q, games) != cut for q in (parked - 1, parked + 1))


def classify_java_game(rec: dict, los) -> dict:
    """{"contact": first round with sight or damage (None: never), "parked": ran to
    the round cap without contact, "end": Princess's last hex}.  *rec*: a ``java``
    record (``track``: [round, RL [x, y, facing], Princess [x, y, facing], RL hp,
    Princess hp] per RL decision)."""
    tr = rec["track"]
    contact = None
    for r, a, b, ha, hb in tr:
        if los.has_los(a[0], a[1], b[0], b[1]) or ha < tr[0][3] or hb < tr[0][4]:
            contact = r
            break
    full = bool(tr) and tr[-1][0] >= rec.get("max_rounds", JAVA_MAX_ROUNDS) - 1
    return {"contact": contact, "parked": contact is None and full,
            "end": list(tr[-1][2][:2]) if tr else None}


def load_java_games(dirs) -> list[dict]:
    """Every ``java`` record in *dirs* (one JSON per game)."""
    out = []
    for d in dirs:
        out += [json.loads(p.read_text()) for p in sorted(Path(d).glob("*.json"))]
    return out


def java_evidence(games: list[dict], board_name: str, megamek_dir: str = "../megamek") -> dict:
    """{unit: {strip: {"x,y": [parked, games]}}} of one board: each game counted
    for every strip of its start whose opposite strip holds its stationary hex."""
    from megamek_gym.sim.los import LosTable
    board, w, h = load_board(board_name, megamek_dir)
    los = LosTable(board)
    by: dict = {}
    for g in games:
        if g["board"] == board_name:
            by.setdefault((g["unit"], tuple(g["start"])), []).append(
                (tuple(g["rl"]), classify_java_game(g, los)["parked"]))
    out: dict = {}
    for unit in sorted({u for u, _ in by}):
        for strip, zone, other in zone_pairs(board, w, h, unit):
            opp = {tuple(x) for x in other}
            for hx in zone:
                gs = [pk for rl, pk in by.get((unit, tuple(hx)), []) if rl in opp]
                if gs:
                    out.setdefault(unit, {}).setdefault(strip, {})[f"{hx[0]},{hx[1]}"] = [sum(gs), len(gs)]
    return out


def java_plan(games: list[dict], sim_table: dict, board_name: str, megamek_dir: str = "../megamek") -> list:
    """The Java games still to play on *board_name*, [unit, [sx, sy], [rx, ry], seed]
    (module docstring, "Java games": (a) fill, (b) sim share >= ``SIM_ASK``,
    (c) split).  *sim_table*: ``summarize`` of the sim cells."""
    board, w, h = load_board(board_name, megamek_dir)
    on_disk = {(g["unit"], tuple(g["start"]), tuple(g["rl"]), g["seed"]) for g in games}
    have = set(on_disk)
    ev = java_evidence(games, board_name, megamek_dir)
    sim = sim_table.get(board_name, {})
    jobs: list = []
    for unit in sorted(set(ev) | set(sim)):
        for strip, zone, other in zone_pairs(board, w, h, unit):
            hexes = [tuple(x) for x in spread(other, JAVA_K)]
            for hx in zone:
                key = f"{hx[0]},{hx[1]}"
                e = ev.get(unit, {}).get(strip, {}).get(key)
                m = sim.get(unit, {}).get("measured", {}).get(strip, {}).get(key)
                if e is None and not (m and share(m) >= SIM_ASK):
                    continue
                seeds = [1]
                if e and java_split(*e):
                    # the next seed once every game of the highest seed played so far is on disk
                    played = {sd for u, st, rl, sd in on_disk if u == unit and st == tuple(hx) and rl in hexes}
                    top = max(played, default=1)
                    full = all((unit, tuple(hx), rl, top) in on_disk for rl in hexes if rl != tuple(hx))
                    seeds = list(range(1, top + 1 + full))
                for seed in seeds:
                    for rl in hexes:
                        job = (unit, tuple(hx), rl, seed)
                        if rl != tuple(hx) and job not in have:
                            have.add(job)
                            jobs.append([unit, list(hx), list(rl), seed])
    return jobs


def _java_file(out: Path, job) -> Path:
    unit, start, rl, seed = job
    return out / f"{unit.split()[0]}_opp{start[0]}-{start[1]}_rl{rl[0]}-{rl[1]}_s{seed}.json"


def play_java(job, board_name: str, megamek_dir: str, port: int) -> dict:
    """One Java game (module docstring): Princess from the start, the RL unit
    standing still (a prone RL unit takes ``outcome_parity``'s scripted move)."""
    sys.path.insert(0, str(REPO / "tools" / "validation"))
    import outcome_parity as op
    from tests.sim_validation.collector import collect_game_trace
    unit, start, rl, seed = job
    st = op.PolicyState(seed, None, 0.0, park=tuple(rl))

    def action_fn(obs, moves):
        units, act = obs.get("units", []), obs.get("active_entity_id", -1)
        me = next((u for u in units if u["id"] == act), None)
        en = next((u for u in units if u["id"] != act), None)
        if me is None or not moves:
            return 0
        if not me.get("prone"):
            stay = [i for i, m in enumerate(moves)
                    if (m["dest_x"], m["dest_y"], m["facing"]) == (me["x"], me["y"], me.get("facing"))
                    and m.get("mp_used", 0) == 0]
            if stay:
                return stay[0]
        return op.policy_move(me, en, moves, st)

    def hp(u):
        return sum(max(0, a.get("armor", 0)) + max(0, a.get("internal", 0)) + max(0, a.get("rear_armor", 0))
                   for a in u.get("armor", []))

    t0 = time.time()
    tr = collect_game_trace(megamek_dir, port=port, max_rounds=JAVA_MAX_ROUNDS, action_fn=action_fn,
                            rl_unit=unit, opponent_unit=unit, board=board_name, rl_fixed_coords=tuple(rl),
                            opponent_fixed_coords=tuple(start), firing_strategy="princess",
                            forced_withdrawal=False, rng_seed=seed)
    track = []
    for s in tr.steps:
        o = s.raw_obs
        if not o.get("units") or o.get("round") is None:
            continue
        a = next((u for u in o["units"] if u["owner"] == tr.rl_owner_id), None)
        b = next((u for u in o["units"] if u["owner"] != tr.rl_owner_id), None)
        if a and b:
            track.append([o["round"], [a["x"], a["y"], a.get("facing")], [b["x"], b["y"], b.get("facing")],
                          hp(a), hp(b)])
    last = tr.steps[-1].raw_obs if tr.steps else {}
    return {"board": board_name, "unit": unit, "start": list(start), "rl": list(rl), "seed": seed,
            "max_rounds": JAVA_MAX_ROUNDS, "megamek_commit": _git_head(Path(megamek_dir)), "port": port,
            "secs": round(time.time() - t0, 1), "track": track,
            "outcome": last.get("game_outcome") or last.get("outcome"), "terminated": last.get("terminated")}


def _git_head(repo: Path) -> str | None:
    import subprocess
    try:
        return subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True,
                              text=True, timeout=10, check=True).stdout.strip() or None
    except Exception:
        return None


def cmd_java(args) -> int:
    """Play ``java_plan`` until it is empty: rounds of jobs over ``--workers`` JVMs,
    each on its own leased port block; a game on disk is never played again."""
    from concurrent.futures import ThreadPoolExecutor
    from megamek_gym import workstation
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    sim_table = summarize(Path(args.cells))
    base = workstation.lease_port_blocks(args.workers)
    if not base:
        print("error: no port block leased", file=sys.stderr)
        return 1
    failed: set = set()
    for board_name in JAVA_BOARDS:
        while True:
            games = load_java_games([out, *args.also])
            jobs = [j for j in java_plan(games, sim_table, board_name, args.megamek_dir)
                    if not _java_file(out, j).exists() and json.dumps(j) not in failed]
            print(f"{board_name}: {len(jobs)} Java games to play", flush=True)
            if not jobs:
                break

            def lane(i, jobs=jobs, board_name=board_name):
                for job in jobs[i::args.workers]:
                    for attempt in range(3):
                        try:
                            rec = play_java(job, board_name, args.megamek_dir,
                                            base + i * workstation.PORT_BLOCK + attempt)
                            tmp = _java_file(out, job).with_suffix(".tmp")
                            tmp.write_text(json.dumps(rec))
                            tmp.replace(_java_file(out, job))
                            print(f"  {_java_file(out, job).stem}: {len(rec['track'])} decisions, "
                                  f"{rec['secs']} s", flush=True)
                            break
                        except Exception as e:      # noqa: BLE001 -- a JVM crash: retry on the next port
                            print(f"  {job} attempt {attempt}: {type(e).__name__} {e}", flush=True)
                    else:
                        failed.add(json.dumps(job))
            with ThreadPoolExecutor(args.workers) as ex:
                list(ex.map(lane, range(args.workers)))
    if failed:
        print(f"error: {len(failed)} Java games failed three times: {sorted(failed)}", file=sys.stderr)
        return 1
    return 0


def summarize(out: Path) -> dict:
    """{board: {unit: {"measured": {strip: {hex: stats}}, "at_half": ..., ...}}} of the sim cells."""
    table: dict = {}
    for path in sorted(out.glob("*.json")):
        cell = json.loads(path.read_text())
        if "strips" not in cell:
            continue
        if cell.get("rep0", 0) != 0:
            raise ValueError(f"{path.name}: rep0 = {cell['rep0']}, an extension that was never merged "
                             f"into its base cell (`merge <base> <extra>`)")
        measured = {s: {k: hex_stats(v) for k, v in hexes.items()} for s, hexes in cell["strips"].items()}
        first = [g["first_los"] for hexes in cell["strips"].values() for v in hexes.values()
                 for g in v["games"] if g["first_los"] is not None]
        table.setdefault(cell["board"], {})[cell["unit"]] = {
            "measured": measured,
            "at_half": {s: sorted([int(c) for c in k.split(",")] for k, v in m.items() if share(v) >= 0.5)
                        for s, m in measured.items()},
            "contact_round_median": sorted(first)[len(first) // 2] if first else None,
            "contact_round_max": max(first) if first else None,
            "k": cell["k"], "max_rounds": cell["max_rounds"], "reps": cell.get("reps", 1),
            "sim_commit": cell.get("sim_commit"),
        }
    return table


def excluded_from_java(java: dict) -> dict:
    """{board: {unit: {strip: [[x, y], ...]}}}: the hexes ``java_cut`` holds for."""
    return {b: {u: {s: sorted([int(c) for c in k.split(",")] for k, v in hexes.items() if java_cut(*v))
                    for s, hexes in strips.items()}
                for u, strips in units.items()}
            for b, units in java.items()}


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
        table = summarize(Path(args.out))
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    games = load_java_games(args.java)
    unnamed = sum(not g.get("megamek_commit") for g in games)
    if unnamed and not args.java_commit:
        print(f"error: {unnamed} Java records name no megamek_commit; give it with --java-commit",
              file=sys.stderr)
        return 1
    java = {b: java_evidence(games, b, args.megamek_dir) for b in JAVA_BOARDS
            if any(g["board"] == b for g in games)}
    excluded = excluded_from_java(java)
    for board, units in table.items():
        print(board)
        for unit, s in units.items():
            print(f"  {unit}  (contact round median {s['contact_round_median']} max {s['contact_round_max']})")
            for strip, m in s["measured"].items():
                top = sorted(((share(v), k) for k, v in m.items()), reverse=True)
                top = [f"{k}:{v:.2f}" for v, k in top if v > 0][:12]
                jv = java.get(board, {}).get(unit, {}).get(strip, {})
                cut = excluded.get(board, {}).get(unit, {}).get(strip, [])
                print(f"    {strip:5s} {len(m):3d} hexes  >=half {len(s['at_half'][strip])}  top {top}")
                if jv:
                    print(f"          java {', '.join(f'{k}:{v[0]}/{v[1]}' for k, v in sorted(jv.items()))}"
                          f"  excluded {[tuple(h) for h in cut]}")
    if args.write:
        from megamek_gym.sim.deploy import PASSIVE_STARTS_FILE
        commits = sorted({g.get("megamek_commit") or args.java_commit for g in games})
        data = {
            "criterion": (
                "Java's Princess (real Princess, firing on, forced withdrawal off) plays the unit from the "
                "start hex against a copy standing still on a hex of the strip opposite the hex's own strip; "
                "a game is parked when it runs to the 40-round cap with no line of sight between the units "
                "at any decision and no damage; java holds [parked games, Java games] per board, unit, strip "
                "and hex. measured: the sim's measurement of every hex, [no-contact games (no line of sight "
                "at any firing phase), games] against K stationary hexes, which selects the starts Java is "
                "asked about (share >= 0.5)"),
            "default_rule": (
                f"excluded = a hex with at least {JAVA_MIN_GAMES} Java games, at least two thirds of them "
                f"parked (user decision 2026-12-16: every Downtown start from which Java's Princess is "
                f"shown to park)"),
            "tool": "tools/analysis/princess_start_hexes.py",
            "megamek_commit": commits,
            "k": sorted({s["k"] for u in table.values() for s in u.values()}),
            "max_rounds": sorted({s["max_rounds"] for u in table.values() for s in u.values()}),
            "reps": {b: {u: s["reps"] for u, s in units.items()} for b, units in table.items()},
            "sim_commits": {b: {u: s["sim_commit"] for u, s in units.items()} for b, units in table.items()},
            "excluded": excluded,
            "java": java,
            "measured": {b: {u: s["measured"] for u, s in units.items()} for b, units in table.items()},
        }
        PASSIVE_STARTS_FILE.write_text(_dump(data) + "\n")
        print(f"wrote {PASSIVE_STARTS_FILE}")
    if args.json:
        Path(args.json).write_text(json.dumps({"sim": table, "java": java, "excluded": excluded}, indent=1))
    return 0


def _dump(data: dict) -> str:
    """JSON with one line per unit and strip (the file stays reviewable as a diff)."""
    lines = ["{"]
    head = [k for k in data if k not in ("excluded", "java", "measured")]
    for k in head:
        lines.append(f" {json.dumps(k)}: {json.dumps(data[k])},")
    secs = [k for k in ("excluded", "java", "measured") if k in data]
    for i, sec in enumerate(secs):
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
        lines.append(" }" + ("," if i < len(secs) - 1 else ""))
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
    j = sub.add_parser("java", help="play the Java games of java_plan until it is empty (needs a JVM)")
    j.add_argument("out", help="directory of Java game records (one JSON per game; resumable)")
    j.add_argument("--cells", required=True, help="the sim cells (measure --out) that select the starts")
    j.add_argument("--also", nargs="*", default=[], help="more directories of Java records to count")
    j.add_argument("--workers", type=int, default=1, help="JVMs at once")
    j.add_argument("--megamek-dir", default="../megamek")
    j.set_defaults(fn=cmd_java)
    b = sub.add_parser("build")
    b.add_argument("out")
    b.add_argument("--java", nargs="*", default=[], help="directories of Java game records")
    b.add_argument("--megamek-dir", default="../megamek")
    b.add_argument("--java-commit", default="",
                   help="megamek commit of Java records that do not name theirs (recorded in the file); "
                        "build refuses such records without it")
    b.add_argument("--write", action="store_true", help="write megamek_gym/sim/passive_opponent_starts.json")
    b.add_argument("--json")
    b.set_defaults(fn=cmd_build)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    # A workstation job: waits for room in the memory budget, runs capped (megamek_gym/workstation.py).
    from megamek_gym import workstation
    workstation.ensure_job("tool", default_workers=6)
    raise SystemExit(main())
