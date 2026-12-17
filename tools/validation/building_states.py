"""Java moves into buildings and decisions of units inside, with Java's dice
(buildings step B2).

Reads the full observations of the bridge-fields collections
(``runs/java_corpus/<CORPUS>/raw/{topup,skid}``: megamek 6463b6e96d since T-208
P3, ``rl-building-fields`` 4df46c5cb8 before; building state per hex, the unit's ``elevation`` / ``in_building``,
and the roll log's ``building_events`` with ``seq``), City (Downtown) games
only, and keeps two kinds of record:

* ``skid``: every move whose skid entered a building (a ``skid_charge``
  building event of the mover in the log after the decision). The raw
  observations do not store the action: the move is the entry of Java's
  legal-move list that Java's own records identify -- the skid checks of its
  path (``movement.skid_checks``: the steps, facings and modifiers) up to the
  failed one must give Java's target numbers in Java's order, and every such
  entry must share the path up to the failed step (the rest of the path is
  never walked). Moves whose records leave several prefixes are counted, not
  kept.
* ``inside``: every decision of a unit Java has inside a building
  (``in_building``) with its legal-move list (Java's end states), the unit's
  movement-phase records in the log after it and both units after it.

Each record carries Java's building state at the decision (``bld``: the hexes
whose CF, phase CF or basement differ from the board file; ``rubble``).

    python tools/validation/building_states.py build [--write]   # tests/data/building_states.json.gz
    python tools/validation/building_states.py probes [--write]  # tests/data/building_probe_states.json.gz

``probes`` (buildings step B3) keeps the inside probes of the same collection
(``runs/java_corpus/<CORPUS>/games/inside``): Java's legal-move list of a
pristine unit placed inside every Downtown building hex (``build_probes``).
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

if TYPE_CHECKING:
    from megamek_gym.sim.board import Board

FIXTURE = REPO / "tests" / "data" / "building_states.json.gz"
CORPUS = "6463b6e96d"     # the megamek commit of the corpus (T-208 P3; 4df46c5cb8 before)


def _main_checkout() -> Path:
    """The main checkout (this repository outside a worktree), whose ``runs/``
    holds the raw corpus (as ``corpus.main_checkout``, without its imports)."""
    import subprocess
    try:
        common = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--path-format=absolute",
                                 "--git-common-dir"], capture_output=True, text=True,
                                timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        common = ""
    return Path(common).parent if common else REPO


_RUNS = _main_checkout() / "runs"
RAW = _RUNS / "java_corpus" / CORPUS / "raw"
SETS = ("skid", "topup")
DOWNTOWN = "Map Set 6/16x17 City (Downtown)"
SKID_TRIGGER = "running & turning on pavement"
HEX_STEPS = ("FORWARDS", "BACKWARDS")
LOG_KINDS = ("psrs", "hit_locations", "crew_rolls", "crew_damage", "crits", "breaches",
             "building_events", "physical_attacks", "weapon_attacks")


def _board(megamek_dir: str):
    from megamek_gym.sim.board import Board
    return Board.from_file(Path(megamek_dir) / "megamek" / "data" / "boards" / f"{DOWNTOWN}.board")


def building_diff(obs: dict, board) -> dict:
    """Java's building state where it differs from the board file:
    {"bld": [[x, y, cf, phase_cf, basement, collapsed], ...], "rubble": [[x, y], ...]};
    None for an observation without the building state (a game's terminal
    one: Downtown has buildings until the last of them collapses)."""
    if not (obs.get("board") or {}).get("buildings"):
        return None
    b = obs["board"]
    out = []
    for h in b.get("buildings") or []:
        if h.get("bridge"):
            continue
        x, y = h["x"], h["y"]
        if (h["cf"] != board._bldg_cf[x][y] or h["phase_cf"] != board._bldg_cf[x][y]
                or h["basement"] != "UNKNOWN" or h["basement_collapsed"]):
            out.append([x, y, h["cf"], h["phase_cf"], h["basement"], bool(h["basement_collapsed"])])
    rubble = [[r["x"], r["y"]] for r in b.get("rubble") or []]
    return {"bld": sorted(out), "rubble": sorted(rubble)}


def apply_state(board: Board, state: dict) -> None:
    """Java's building state (``building_states.building_diff``) on a board
    snapshot of the file's: collapsed hexes, then CF / phase CF / basement."""
    for x, y in state["rubble"]:
        if board._bldg_group[x][y] >= 0:
            board.collapse_building(x, y)
    from megamek_gym.sim.board import BASEMENT_NAMES
    for x, y, cf, phase, basement, collapsed in state["bld"]:
        board._bldg_cf[x][y] = cf
        board._bldg_phase_cf[x][y] = phase
        board._bldg_basement[x][y] = BASEMENT_NAMES.index(basement)
        board._bldg_basement_collapsed[x][y] = collapsed


def _path(move: dict) -> tuple[list, int]:
    hexes = [s for s in move.get("path_steps") or [] if s["step_type"] in HEX_STEPS]
    return ([(s["x"], s["y"]) for s in hexes],
            sum(1 << k for k, s in enumerate(hexes) if s["step_type"] == "BACKWARDS"))


_SIDES = ("front", "right", "right", "rear", "left", "left")


def identify_skid_move(board, unit: dict, legal: list[dict], psrs: list[dict], base: int,
                       charge_hex: tuple[int, int], fall_side: str | None,
                       before_java: int | None):
    """The move of *legal* that Java's own records identify, as a move record
    for ``Game._execute_move``, or (None, why). *psrs*: the unit's skid rolls
    in order, the last one failed.

    A move qualifies when it is a run (only a run rolls) and the skid checks of its path (``movement.skid_checks``)
    give Java's target numbers in Java's order, and the skid of its failed
    check is the one Java's records show: the building hex of the
    ``skid_charge`` record lies on the skid's line within its distance, the
    side of the fall's first hit location is the side of the turn from the
    step's facing to Java's ``fall_facing``, and the hexes moved before the
    step are Java's ``delta_distance`` when the unit's next observation is of
    the same round. Everything the sim's skid reads of the path is then
    (hex left, skid direction, hexes before, the step's facing, the target
    numbers): every qualifying move must agree on it (the rest of the path is
    never walked)."""
    from megamek_gym.sim.movement import skid_checks
    k = len(psrs)
    fall_facing = psrs[-1]["fall_facing"]
    keyed = {}
    for m in legal:
        # only a run rolls (MovePath.getLastStepMovementType above walk MP)
        if m.get("jumping") or m["mp_used"] <= unit["mp_walk"]:
            continue
        path, bmask = _path(m)
        if not path:
            continue
        checks = skid_checks(board, unit["x"], unit["y"], unit["facing"], tuple(path), bmask,
                             unit["prone"])
        if len(checks) < k:
            continue
        tns = [base + c[1] for c in checks[:k]]
        if tns != [p["target_number"] for p in psrs]:
            continue
        s, _mod, prev_facing, before, step_facing = checks[k - 1]
        left = (unit["x"], unit["y"]) if s == 0 else tuple(path[s - 1])
        direction = (prev_facing + 3) % 6 if bmask >> s & 1 else prev_facing
        x, y = left
        on_line = False
        for _ in range((before + 1) // 2):
            x, y = board.neighbor_table[x][y][direction]
            if x < 0:
                break
            if (x, y) == tuple(charge_hex):
                on_line = True
                break
        if not on_line:
            continue
        if fall_side is not None and _SIDES[(fall_facing - step_facing) % 6] != fall_side:
            continue
        if before_java is not None and before != before_java:
            continue
        keyed.setdefault((left, direction, before, step_facing, tuple(tns)), m)
    if not keyed:
        return None, "no legal move has Java's skid"
    if len(keyed) > 1:
        return None, "several skid lines"
    m = next(iter(keyed.values()))
    path, bmask = _path(m)
    return {"dest_x": m["dest_x"], "dest_y": m["dest_y"], "facing": m["facing"],
            "mp_used": m["mp_used"], "hexes_moved": m["hexes_moved"],
            "success_probability": m.get("success_probability", 1.0),
            "path": [list(p) for p in path], "backward_mask": bmask}, None


def _log(obs: dict) -> dict:
    log = obs.get("roll_log") or {}
    return {k: log.get(k, []) for k in LOG_KINDS}


def _other_done(steps: list[dict], i: int, other: dict | None) -> tuple[bool, str]:
    """Had the other unit moved in this round before decision *i*, and how
    (as ``skid_unit_states.records_of``)."""
    if other is None:
        return False, "none"
    obs = steps[i]
    earlier = [j for j in range(i) if steps[j].get("round") == obs["round"]
               and steps[j].get("active_entity_id") == other["id"] and steps[j].get("legal_moves")]
    if not earlier:
        return False, "none"
    nxt = steps[earlier[-1] + 1]
    me = next((u for u in nxt.get("units") or [] if u["id"] == other["id"]), None)
    failed = [p for p in (nxt.get("roll_log") or {}).get("psrs", [])
              if p["entity_id"] == other["id"] and not p["passed"]]
    if any(p["trigger"] == SKID_TRIGGER for p in failed):
        return True, "skid"
    if me is None or me.get("mp_used", 0) == 0:
        return True, "none"
    if failed:
        return True, "walk"
    return True, "walk" if me["mp_used"] <= other["mp_walk"] else "run"


def records_of(game: dict, rel: str, board, counts: Counter) -> list[dict]:
    from tests.sim_validation.reconstruct import reconstruct_unit
    from megamek_gym.sim.unit import UNIT_TEMPLATES
    names = {n.split()[0]: n for n in UNIT_TEMPLATES}
    steps = game["obs"]
    out = []
    for i in range(len(steps) - 1):
        o, nxt = steps[i], steps[i + 1]
        eid = o.get("active_entity_id")
        legal = o.get("legal_moves") or []
        if o.get("phase") != "MOVEMENT" or not legal:
            continue
        me = next((u for u in o["units"] if u["id"] == eid), None)
        if me is None:
            continue
        other = next((u for u in o["units"] if u["id"] != eid), None)
        log = _log(nxt)
        base = dict(id=f"{rel}:{i}", round=o["round"], before=me, other=other,
                    after={str(u["id"]): u for u in (nxt.get("units") or nxt.get("final_units") or [])},
                    roll_log=log, same_round=nxt.get("round") == o["round"],
                    terminated=bool(nxt.get("terminated")), truncated=bool(nxt.get("truncated")),
                    state=building_diff(o, board), state_after=building_diff(nxt, board))
        done, how = _other_done(steps, i, other)
        base.update(other_done=done, other_movement_type=how)
        charge = [e for e in log["building_events"] if e["kind"] == "skid_charge" and e["entity_id"] == eid]
        if charge:
            counts["skid: skid_charge records"] += 1
            psrs = sorted((p for p in log["psrs"] if p["entity_id"] == eid), key=lambda p: p["seq"])
            k = next((n for n, p in enumerate(psrs) if p["trigger"] == SKID_TRIGGER and not p["passed"]),
                     None)
            if k is None or any(p["trigger"] != SKID_TRIGGER for p in psrs[:k]):
                counts["skid: left out, another roll before the skid"] += 1
                continue
            unit = reconstruct_unit(me, names[me["chassis"]])
            fail_seq = psrs[k]["seq"]
            hits = sorted((h for h in log["hit_locations"] if h["entity_id"] == eid
                           and h["seq"] > fail_seq), key=lambda h: h["seq"])
            mine = base["after"].get(str(eid))
            before_java = (mine["delta_distance"] if mine is not None and base["same_round"]
                           else None)
            move, why = identify_skid_move(board, me, legal, psrs[:k + 1], unit.base_piloting_target(),
                                           (charge[0]["x"], charge[0]["y"]),
                                           hits[0]["side"] if hits else None, before_java)
            if move is None:
                counts[f"skid: left out, {why}"] += 1
                continue
            out.append(dict(base, kind="skid", move=move))
            counts["skid: kept"] += 1
            continue
        if me.get("in_building"):
            counts["inside: decisions"] += 1
            moves = sorted([m["dest_x"], m["dest_y"], m["facing"], m["mp_used"], m["hexes_moved"],
                            bool(m.get("jumping")), bool(m.get("prone"))] for m in legal)
            out.append(dict(base, kind="inside", legal=moves))
    return out


def build(write: bool, megamek_dir: str, raw: Path = RAW) -> list[dict]:
    board = _board(megamek_dir)
    counts = Counter()
    records = []
    games = 0
    for s in SETS:
        for p in sorted((raw / s).glob("*.json.gz")):
            if not (p.name.startswith("dt_") or p.name.startswith("downtown_")):
                continue
            with gzip.open(p, "rt") as f:
                game = json.load(f)
            games += 1
            records += records_of(game, f"{s}/{p.name[:-8]}", board, counts)
    print(f"{games} Downtown games, {len(records)} records: {dict(sorted(counts.items()))}")
    if write:
        with gzip.open(FIXTURE, "wt", compresslevel=9) as f:
            json.dump({"source": f"runs/java_corpus/{raw.parent.name}/raw", "sets": list(SETS), "board": DOWNTOWN,
                       "games": games, "counts": dict(sorted(counts.items())), "records": records},
                      f, separators=(",", ":"), sort_keys=True)
        print(f"wrote {FIXTURE} ({FIXTURE.stat().st_size} bytes)")
    return records


def load_fixture() -> dict:
    with gzip.open(FIXTURE, "rt") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# inside probes (buildings step B3)
# ---------------------------------------------------------------------------

PROBES = REPO / "tests" / "data" / "building_probe_states.json.gz"
PROBE_GAMES = _RUNS / "java_corpus" / CORPUS / "games" / "inside"
PROBE_UNITS = ("Jenner", "Locust", "Trebuchet", "UrbanMech")


def path_digest(variants) -> str:
    """A short digest of a move list's paths: the sorted (end hex, facing,
    jump, MP, hexes moved, path hexes, backward mask) of every ground move."""
    import hashlib
    rows = sorted(set(variants))
    return hashlib.sha1(repr(rows).encode()).hexdigest()[:16]


def build_probes(write: bool, games: Path = PROBE_GAMES) -> dict:
    """The inside probes of the bridge-fields collection (``java_corpus.py
    probe --kind inside``, megamek CORPUS: a pristine unit placed inside
    every Downtown building hex, facing 3, in five variants -- standing and
    prone on the ground floor of a hex without a basement or above a one-deep
    one, prone in a collapsed one-deep basement --, the other unit standing
    at (1, 15)) with Java's legal-move list of each: per unit, rows
    ``[x, y, facing, elevation, prone, basement, collapsed, variants, paths]``,
    *variants* the sorted (end hex, facing, jump, MP, hexes moved, success
    probability to 6 places) and *paths* the ``path_digest`` of the ground
    moves' paths."""
    sys.path[:0] = [str(REPO)]
    from tests.sim_validation import corpus as C
    out = {}
    n = 0
    for u in PROBE_UNITS:
        g = C.read_game(games / f"{u}_Downtown.json.gz")
        rows = []
        for o in g["obs"]:
            if not o.get("moves"):
                continue
            ju = C.active_unit(o)
            others = [x for x in o["units"] if x["id"] != ju["id"]]
            assert [(x["x"], x["y"], x["prone"]) for x in others] == [(1, 15, False)]
            assert all(a["armor"] == a["armor_max"] and a["internal"] == a["internal_max"]
                       for a in ju["armor"]) and ju["mp_used"] == 0
            (bx, by, _cf, _pcf, basement, collapsed), = o["bld"]["d"]
            assert (bx, by) == (ju["x"], ju["y"]) and not o["bld"]["r"]
            jm = o["moves"]
            v = sorted(set(zip(jm["x"], jm["y"], jm["f"], map(int, jm["j"]), jm["mp"], jm["hm"],
                               [round(p, 6) for p in jm["p"]])))
            paths = path_digest(
                (x, y, f, mp, hm, tuple(fl), bm) for x, y, f, j, mp, hm, fl, bm in
                zip(jm["x"], jm["y"], jm["f"], jm["j"], jm["mp"], jm["hm"], jm["path"], jm["bm"])
                if not j)
            rows.append([ju["x"], ju["y"], ju["facing"], ju["elevation"], int(ju["prone"]),
                         basement, int(collapsed), v, paths])
        out[u] = rows
        n += len(rows)
    print(f"{n} inside probes: " + ", ".join(f"{u} {len(r)}" for u, r in out.items()))
    if write:
        with gzip.open(PROBES, "wt", compresslevel=9) as f:
            json.dump({"source": f"runs/java_corpus/{games.parent.parent.name}/games/inside", "board": DOWNTOWN,
                       "enemy": [1, 15], "probes": out}, f, separators=(",", ":"))
        print(f"wrote {PROBES} ({PROBES.stat().st_size} bytes)")
    return out


def load_probes() -> dict:
    with gzip.open(PROBES, "rt") as f:
        return json.load(f)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--write", action="store_true")
    b.add_argument("--megamek-dir", default=str(REPO.parent / "megamek"))
    b.add_argument("--raw", default=str(RAW), help="the raw sets (a worktree: the main checkout's runs/)")
    pr = sub.add_parser("probes", help="tests/data/building_probe_states.json.gz (B3)")
    pr.add_argument("--write", action="store_true")
    pr.add_argument("--games", default=str(PROBE_GAMES),
                    help="the inside probe games (a worktree: the main checkout's runs/)")
    args = ap.parse_args()
    if args.cmd == "probes":
        build_probes(args.write, Path(args.games))
        return
    build(args.write, args.megamek_dir, Path(args.raw))


if __name__ == "__main__":
    main()
