"""Real-Princess move decisions with Java's hazard per ranked path.

Plays Java games against the real Princess (scripted RL policy of
``outcome_parity.py``, forced withdrawal off) on a board with water, with the
bridge's ``rl.debug.paths`` dump on, and keeps per move decision what
``princess_path_states.py`` keeps plus the dump line of megamek branch
``rl-hazard-dump`` (``Princess.rlPathsDump``)::

    [rl-paths-hazard] armor=<8 values> elev=<n> prone=<0|1> same=<0|1> <damageExpectedPath>;...

``damageExpectedPath`` is the path's own expected damage in
``BasicPathRanker.rankPath`` (BasicPathRanker.java:851-854: piloting-roll
damage + ``checkPathForHazards`` + minefields; on the sim's boards and rules
the hazard alone), one value per ranked path in ranked order; ``armor`` is
``Entity.getArmor(loc)`` per location (head, center torso, right / left
torso, right / left arm, right / left leg) of the entity object the ranked
paths hold -- the one the ranker read (``same=0``: an entity update has
replaced it in her game since the paths were found; seen in the round a
location is destroyed by ``inject_state``).

Scenarios (``--scenario NAME=BOARD:rlx,rly:oppx,oppy[:LOC+LOC]``): the board,
the two fixed start hexes and, optionally, locations of Princess's unit
destroyed before the first move (``inject_state`` ``destroy_locations``, the
only armor state the bridge can give a unit the RL client does not own).

``collect`` writes the raw decisions (every ranked path with its steps);
``build`` writes the fixture of ``tests/test_princess_hazard.py`` from
these raw files or from ``princess_range_cache.py collect``'s (the same
games with the cached ranges, compact records; one collection then serves
both fixtures): per
scenario and unit up to ``--per-cell`` decisions in which a ranked path has a
water hazard, spread over the state classes seen (bare locations, prone,
behaviour, hazard values), and up to ``--zero-per-cell`` decisions in which
she has a location without armor and no ranked path has a hazard (the term
must stay 0 there).

usage:
  python tools/validation/princess_hazard_states.py collect --megamek-dir D \\
      --scenario pond=bf2:8,10:4,13 --units "Jenner JR7-D" --games 6 \\
      --out raw.json.gz [--lanes 4 --append]
  python tools/validation/princess_hazard_states.py build raw.json.gz ... \\
      --out tests/data/princess_hazard_states.json.gz
"""
from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools" / "validation"))

import outcome_parity as op  # noqa: E402
import princess_path_states as ps  # noqa: E402

BOARDS = {"bf2": "Map Set 6/16x17 BattleForce 2", "downtown": "Map Set 6/16x17 City (Downtown)",
          "woodland": "Map Set 6/16x17 Woodland"}
HAZARD_TAG = "[rl-paths-hazard] "
# upstream's combat posture resolved for her board at the decision
# (``BasicPathRanker.rlRankTermsDump``, logged with the paths dump): ATTACK,
# DEFEND or "-" (none resolved); the replay scores her paths under it
_POSTURE = re.compile(r"\[rl-rank-posture\] round=\d+ id=\d+ posture=(\S+)")


def parse_scenario(spec: str) -> dict:
    name, rest = spec.split("=", 1)
    f = rest.split(":")
    board = BOARDS.get(f[0], f[0])
    rl = [int(v) for v in f[1].split(",")]
    opp = [int(v) for v in f[2].split(",")]
    destroy = [v for v in f[3].split("+") if v] if len(f) > 3 else []
    return {"name": name, "board": board, "rl_start": rl, "opp_start": opp, "destroy": destroy}


def parse_hazard_lines(log_path: Path) -> list[dict | None]:
    """The hazard dump per decision of ``ps.parse_log(log_path)``, in its
    order (None: the line is missing: a bridge build without it)."""
    out: list = []
    cur = None
    for line in open(log_path, errors="replace"):
        if ps._STATE.search(line):
            cur = {"in": False, "ranked": False, "hz": None, "posture": None}
            out.append(cur)
            continue
        if cur is None:
            continue
        if "[rl-paths-in] " in line:
            cur["in"] = True
        elif "[rl-paths-ranked] " in line:
            cur["ranked"] = True
        elif "[rl-rank-posture] " in line:
            m = _POSTURE.search(line)
            cur["posture"] = None if m.group(1) == "-" else m.group(1)
        else:
            i = line.find(HAZARD_TAG)
            if i >= 0:
                f = line[i + len(HAZARD_TAG):].strip().split(" ", 4)
                cur["hz"] = {"armor": [int(v) for v in f[0].split("=")[1].split(",")],
                             "elev": int(f[1].split("=")[1]),
                             "path_prone": f[2].split("=")[1] == "1",
                             "same_entity": f[3].split("=")[1] == "1",
                             "hazard": [float(v) for v in (f[4] if len(f) > 4 else "").split(";") if v]}
    for c in out:
        if c["hz"] is not None:
            c["hz"]["posture"] = c["posture"]
    return [c["hz"] for c in out if c["in"] and c["ranked"]]


def _collect(megamek_dir: str, unit: str, seed: int, port: int, scn: dict, max_rounds: int):
    from tests.sim_validation.collector import collect_game_trace
    st = op.PolicyState(seed * 2 + 1, None, op.EPSILON)
    rl_owner: dict = {}

    def action_fn(obs, moves):
        units = obs.get("units", [])
        act = obs.get("active_entity_id", -1)
        me = next((u for u in units if u["id"] == act), None)
        en = next((u for u in units if u["id"] != act), None)
        if me is None or not moves:
            return 0
        rl_owner.setdefault("owner", me["owner"])
        return op.policy_move(me, en, moves, st)

    initial = None
    if scn["destroy"]:
        # Princess is the owner that is not the RL client's (owners 0 and 1)
        initial = {"entities": [{"owner": 1, "destroy_locations": scn["destroy"]}]}
    tr = collect_game_trace(megamek_dir, port=port, max_rounds=max_rounds, action_fn=action_fn,
                            rl_unit=unit, opponent_unit=unit, board=scn["board"],
                            rl_fixed_coords=tuple(scn["rl_start"]),
                            opponent_fixed_coords=tuple(scn["opp_start"]),
                            firing_strategy="princess", forced_withdrawal=False,
                            initial_state=initial)
    if initial is not None and tr.rl_owner_id != 0:
        raise RuntimeError(f"the RL client is owner {tr.rl_owner_id}: the destroyed locations went "
                           "to the wrong unit")
    return tr


def _lane(args, scn: dict, unit: str, i: int, seeds: list[int]) -> list[dict]:
    out = []
    for s in seeds:
        for attempt in range(3):
            port = args.port + i * 10 + attempt
            try:
                tr = _collect(args.megamek_dir, unit, s, port, scn, args.max_rounds)
            except Exception as e:  # noqa: BLE001 - a JVM hiccup: retry on the next port
                print(f"{scn['name']} {unit} seed {s} port {port}: {type(e).__name__}: {e}", flush=True)
                continue
            log = Path(args.megamek_dir) / f"rl_java_{port}.log"
            decisions = ps.parse_log(log)
            hazards = parse_hazard_lines(log)
            if len(hazards) != len(decisions):
                raise RuntimeError(f"{len(decisions)} decisions, {len(hazards)} hazard records in {log}")
            # attach_states numbers a round's decisions in order (k)
            seen: dict[int, int] = {}
            by_key = {}
            for d, h in zip(decisions, hazards):
                k = seen.get(d["round"], 0)
                seen[d["round"]] = k + 1
                by_key[(d["round"], k)] = h
            rows, missed = ps.attach_states(tr, decisions)
            kept = []
            for r in rows:
                h = by_key[(r["round"], r["k"])]
                if h is None:
                    raise RuntimeError("no [rl-paths-hazard] line: megamek without the dump "
                                       "(branch rl-hazard-dump)")
                if len(h["hazard"]) != len(r["ranked"]):
                    raise RuntimeError("hazard values and ranked paths differ in number")
                r.update(seed=s, unit=unit, board=scn["board"], scenario=scn["name"],
                         armor=h["armor"], elev=h["elev"], path_prone=h["path_prone"],
                         same_entity=h["same_entity"], hazard=h["hazard"], posture=h["posture"])
                kept.append(r)
            n_hz = sum(1 for r in kept if any(r["hazard"]))
            print(f"{scn['name']} {unit} seed {s}: {len(kept)} decisions, {n_hz} with a hazard "
                  f"({missed} without an observation)", flush=True)
            out.extend(kept)
            break
    return out


def cmd_collect(args) -> int:
    ps.enable_dump()
    if args.port is None:
        from megamek_gym import workstation
        args.port = workstation.lease_port_blocks() or 58000
    scenarios = [parse_scenario(s) for s in args.scenario]
    seeds = list(range(args.seed0, args.seed0 + args.games))
    rows = []
    with ThreadPoolExecutor(args.lanes) as ex:
        for scn in scenarios:
            for u in args.units:
                parts = list(ex.map(lambda i: _lane(args, scn, u, i, seeds[i::args.lanes]),
                                    range(args.lanes)))
                rows += [r for p in parts for r in p]
    out = Path(args.out)
    old, old_scn = [], []
    if args.append and out.exists():
        raw = json.loads(gzip.decompress(out.read_bytes()))
        old, old_scn = raw["decisions"], raw["meta"]["scenarios"]
    names = {s["name"] for s in scenarios}
    meta = {"source": "tools/validation/princess_hazard_states.py",
            "scenarios": [s for s in old_scn if s["name"] not in names] + scenarios,
            "max_rounds": args.max_rounds, "megamek_git": op._git_head(Path(args.megamek_dir)),
            "path_fields": list(ps.PATH_FIELDS)}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(gzip.compress(json.dumps({"meta": meta, "decisions": old + rows},
                                             separators=(",", ":")).encode(), mtime=0))
    print(f"{len(rows)} decisions -> {out} ({len(old + rows)} total)")
    return 0


def _num(v: float):
    return int(v) if float(v).is_integer() else v


def compact_decision(r: dict) -> dict:
    """A fixture record: the units, her armor and elevation as logged, the
    herding anchor, and every ranked path as ``[packed record
    (princess_path_states.pack_path), steps, rank, expected damage, hazard]``."""
    rec = {k: r[k] for k in ("scenario", "unit", "seed", "round", "k", "board", "rl_moved",
                             "rl_immobile", "rl_was", "armor", "elev", "path_prone", "same_entity",
                             "posture")}
    for side in ("opp", "rl"):
        u = dict(r[side])
        if "crit_state" in u:
            u["crit_state"] = {k: v for k, v in u["crit_state"].items() if k != "crit_slots"}
        rec[side] = u
    rec["java"] = dict(r["java"], best=ps.pack_path(r["java"]["best"]))
    rec["anchor"] = r["hm"]["anchor"] if "hm" in r else None
    rec["n_in"] = len(r["paths_in"])
    in_list = {tuple(p) for p in r["paths_in"]}
    rec["unit_paths"] = all(tuple(p[:10]) in in_list for p in r["ranked"])
    rec["ranked"] = [[ps.pack_path(p), p[9], p[10], p[11], _num(h)]
                     for p, h in zip(r["ranked"], r["hazard"])]
    return rec


_BOARDS: dict = {}


def _board(name: str):
    if name not in _BOARDS:
        import warnings
        from megamek_gym.config import MegaMekConfig
        from megamek_gym.sim.env import MegaMekSimEnv
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _BOARDS[name] = MegaMekSimEnv._load_board(MegaMekConfig(board=name, backend="sim"))
    return _BOARDS[name]


def _steps_hexes(steps: str, x: int, y: int, facing: int, board) -> tuple[list, bool]:
    """The hexes of a path's steps walked from her state, and whether it
    jumps (the walk of ``tests/test_princess_hazard._java_steps``)."""
    hexes, jump = [], False
    for t in re.findall(r"<[^>]*>|.", steps):
        if t == "L":
            facing = (facing + 5) % 6
        elif t == "R":
            facing = (facing + 1) % 6
        elif t in "FB":
            x, y = board.neighbor_table[x][y][facing if t == "F" else (facing + 3) % 6]
            if x < 0:
                return hexes, jump
        elif t == "J":
            jump = True
        hexes.append((x, y))
    return hexes, jump


def water_hazard(r: dict) -> bool:
    """Has a ranked path of the decision a water hazard: a hazard on a path
    with no step in a building hex (the building term, ``calcBuildingHazard``,
    scores those; a jump reads its landing hex only)? Upstream's water term
    is not always a multiple of 50: a fall-contingent breach weighs its 50 by
    the water-entry fall probability (T-334)."""
    board = _board(r["board"])
    o = r["opp"]
    compact = "paths_in" not in r
    for p, h in zip(r["ranked"], r["hazard"]):
        if h <= 0:
            continue
        hexes, jump = _steps_hexes(p[1] if compact else p[9], o["x"], o["y"], o["facing"], board)
        if jump or not any(board.has_building(*xy) for xy in hexes):
            return True
    return False


def state_class(r: dict) -> tuple:
    """A decision's class for the selection: her bare locations, prone or
    not, the depth of the water she is in (her elevation below 0),
    behaviour, and the hazard values on her ranked paths."""
    return (tuple(i for i, a in enumerate(r["armor"]) if a <= 0), r["path_prone"], min(r["elev"], 0),
            r["java"]["behavior"], tuple(sorted({h for h in r["hazard"] if h >= 50})))


def cmd_build(args) -> int:
    rows, scenarios, gits = [], [], set()
    for f in args.raw:
        raw = json.loads(gzip.decompress(Path(f).read_bytes()))
        rows += raw["decisions"]
        scenarios += [s for s in raw["meta"]["scenarios"] if s not in scenarios]
        gits.add(raw["meta"]["megamek_git"])
    if args.exclude:
        rows = [r for r in rows if r["scenario"] not in args.exclude]
        scenarios = [s for s in scenarios if s["name"] not in args.exclude]
    for r in rows:
        if "hazard" not in r:
            # a compact record (``princess_range_cache.py collect``: the
            # same games with the cached ranges): the hazard per ranked path
            r["hazard"] = [p[4] for p in r["ranked"]]
    rows.sort(key=lambda r: (r["scenario"], r["unit"], r["seed"], r["round"], r["k"]))
    n = {"decisions": len(rows), "with a water hazard": 0, "with a water hazard (kept)": 0,
         "bare, no hazard (kept)": 0}
    # per scenario and unit: the decisions with a water hazard by state class,
    # taken class by class in turn up to the cap (every class before a second
    # decision of any), and a few with a bare location and no hazard
    cells: dict = {}
    zeros: dict = {}
    for r in rows:
        cell = (r["scenario"], r["unit"])
        if water_hazard(r):
            n["with a water hazard"] += 1
            cells.setdefault(cell, {}).setdefault(state_class(r), []).append(r)
        elif any(a <= 0 for a in r["armor"]) and not any(r["hazard"]):
            if len(zeros.setdefault(cell, [])) < args.zero_per_cell:
                zeros[cell].append(r)
    keep = []
    for cell, classes in cells.items():
        queues = [list(v) for _k, v in sorted(classes.items())]
        got = 0
        while got < args.per_cell and any(queues):
            for q in queues:
                if q and got < args.per_cell:
                    keep.append(q.pop(0))
                    got += 1
    n["with a water hazard (kept)"] = len(keep)
    for z in zeros.values():
        keep += z
        n["bare, no hazard (kept)"] += len(z)
    keep.sort(key=lambda r: (r["scenario"], r["unit"], r["seed"], r["round"], r["k"]))
    out = [compact_decision(r) if "paths_in" in r
           else {k: v for k, v in r.items() if k not in ("hazard", "ranges")} for r in keep]
    meta = {"source": "tools/validation/princess_hazard_states.py", "scenarios": scenarios,
            "megamek_git": sorted(gits), "collected": n, "per_cell": args.per_cell,
            "zero_per_cell": args.zero_per_cell, "move_types": list(ps.MOVE_TYPES),
            "ranked_fields": ["path (pack_path)", "steps", "rank", "expected damage", "hazard"],
            "compact_of": [Path(f).name for f in args.raw]}
    Path(args.out).write_bytes(gzip.compress(
        json.dumps({"meta": meta, "decisions": out}, separators=(",", ":")).encode(), mtime=0))
    print(f"{n} -> {len(out)} decisions in {args.out} ({Path(args.out).stat().st_size / 1e3:.0f} kB)")
    return 0


def load_fixture(path: Path) -> tuple[dict, list[dict]]:
    raw = json.loads(gzip.decompress(Path(path).read_bytes()))
    return raw["meta"], raw["decisions"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--megamek-dir", required=True)
    c.add_argument("--scenario", action="append", required=True,
                   metavar="NAME=BOARD:RLX,RLY:OPPX,OPPY[:LOC+LOC]")
    c.add_argument("--units", nargs="+", default=["Jenner JR7-D"])
    c.add_argument("--games", type=int, default=4)
    c.add_argument("--seed0", type=int, default=0)
    c.add_argument("--out", required=True)
    c.add_argument("--port", type=int, default=None,
                   help="first port (default: a block leased from the workstation's registry, else 58000)")
    c.add_argument("--lanes", type=int, default=4)
    c.add_argument("--max-rounds", type=int, default=op.DEFAULT_MAX_ROUNDS)
    c.add_argument("--append", action="store_true")
    c.set_defaults(fn=cmd_collect)
    b = sub.add_parser("build")
    b.add_argument("raw", nargs="+")
    b.add_argument("--out", required=True)
    b.add_argument("--per-cell", type=int, default=6,
                   help="decisions with a water hazard kept per scenario and unit")
    b.add_argument("--zero-per-cell", type=int, default=1)
    b.add_argument("--exclude", nargs="+", default=[], metavar="SCENARIO",
                   help="scenarios left out (e.g. a board without water of a shared collection)")
    b.set_defaults(fn=cmd_build)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
