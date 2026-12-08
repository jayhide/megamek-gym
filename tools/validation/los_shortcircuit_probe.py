"""How often the Java harness's LOS-table short-circuit changes what Princess does.

``BasicPathRanker.getCachedLos`` returns a blocked line wherever the harness's
``LosLookupTable`` (standing meks on hex floors) has none, without computing
``LosEffects.calculateLOS`` on the units as they stand; upstream Princess has
no table. megamek branch ``rl-los-shortcircuit-probe`` adds the off-by-default
``rl.debug.losprobe`` dump (``MEGAMEK_RL_DEBUG=losprobe``): per path-ranking
pass, the number of LOS calls, table-blocked lines and table-blocked lines the
units actually see (``diff``), a counterfactual ranking of the same paths
without the short-circuit (paths whose expected damage / rank change, the top
end states with and without), and one ``[rl-los-diff]`` line per differing
line with both units' state at the two hexes. Logging only.

``run`` plays Java games against the real Princess (scripted RL policy of
``outcome_parity.py``, forced withdrawal off) on random start pairs of the sim
env's deployment zones, one persistent JVM per start pair, and writes one JSON
line per game (the game record + the parsed probe lines). ``report`` reads the
JSONL files and prints, per board and unit, the call / decision / choice
shares and the causes of every differing line.

usage:
  python tools/validation/los_shortcircuit_probe.py run --megamek-dir D \\
      --board downtown --units all --starts 4 --games 5 --out runs/.../downtown.jsonl \\
      [--port 20000 --lanes 4 --max-rounds 40 --seed0 0]
  python tools/validation/los_shortcircuit_probe.py report runs/.../*.jsonl
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools" / "validation"))

import outcome_parity as op  # noqa: E402

BOARDS = {"downtown": "Map Set 6/16x17 City (Downtown)", "bf2": "Map Set 6/16x17 BattleForce 2",
          "woodland": "Map Set 6/16x17 Woodland"}

PROBE_RE = re.compile(
    r"\[rl-los-probe\] round=(?P<round>-?\d+) id=(?P<id>-?\d+) nValid=(?P<nvalid>\d+) calls=(?P<calls>\d+) "
    r"misses=(?P<misses>\d+) tblBlocked=(?P<tbl>\d+) diff=(?P<diff>\d+) dmg=(?P<dmg>\w+) cfDmg=(?P<cfdmg>\w+) "
    r"pathsDmg=(?P<pdmg>\d+) pathsRank=(?P<prank>\d+) maxDRank=(?P<maxd>[-\d.eE]+) pick=(?P<pick>\S+) "
    r"top=(?P<top>\S+) cfTop=(?P<cftop>\S+)")
DIFF_RE = re.compile(r"\[rl-los-diff\] round=(?P<round>-?\d+) fresh=(?P<fresh>\d) bothInBldg=(?P<bib>\d) "
                     r"a=(?P<a>\S+) t=(?P<t>\S+)")
UNIT_FIELDS = ("id", "x", "y", "at", "elev", "height", "prone", "level", "depth", "bldg", "bridge",
               "basement", "in_bldg")


def parse_unit(s: str) -> dict:
    return dict(zip(UNIT_FIELDS, (int(v) for v in s.split(","))))


def parse_lines(lines) -> tuple[list[dict], list[dict]]:
    passes, diffs = [], []
    for line in lines:
        m = PROBE_RE.search(line)
        if m:
            d = m.groupdict()
            passes.append({"round": int(d["round"]), "id": int(d["id"]), "nvalid": int(d["nvalid"]),
                           "calls": int(d["calls"]), "misses": int(d["misses"]), "tbl": int(d["tbl"]),
                           "diff": int(d["diff"]), "dmg": d["dmg"] == "true", "cfdmg": d["cfdmg"] == "true",
                           "pdmg": int(d["pdmg"]), "prank": int(d["prank"]), "maxd": float(d["maxd"]),
                           "pick": d["pick"], "top": d["top"].split("|"), "cftop": d["cftop"].split("|"),
                           "pass_index": len(passes)})
            continue
        m = DIFF_RE.search(line)
        if m:
            d = m.groupdict()
            diffs.append({"round": int(d["round"]), "fresh": int(d["fresh"]), "both_in_bldg": int(d["bib"]),
                          "a": parse_unit(d["a"]), "t": parse_unit(d["t"]), "pass_index": len(passes)})
    return passes, diffs


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------

def start_pairs(board_name: str, unit: str, n: int, seed: int) -> list[tuple[tuple, tuple]]:
    """*n* random (rl, opp) start pairs from the sim env's deployment zones
    (passive opponent starts cut), the strips swapped at random."""
    from megamek_gym.sim.deploy import deployment_zones
    from megamek_gym.sim.unit import UNIT_TEMPLATES
    board = op._sim_board(board_name)
    t = UNIT_TEMPLATES[unit]
    z = deployment_zones(board, board.width, board.height, "ns", [t], board_name, [unit], True)
    rng = random.Random(f"{board_name}|{unit}|{seed}")
    out = []
    for _ in range(n):
        side = rng.randrange(2)
        rl = rng.choice(z["rl"][side])
        opp = rng.choice(z["opp"][1 - side])
        out.append((tuple(rl), tuple(opp)))
    return out


class _LogTail:
    def __init__(self):
        self.path = None
        self.pos = 0

    def read(self, lane) -> list[str]:
        path = Path(lane.megamek_dir) / f"rl_java_{lane.port}.log"
        ident = id(lane.java)
        if self.path != (path, ident):
            self.path, self.pos = (path, ident), 0
        if not path.exists():
            return []
        with open(path, errors="replace") as f:
            f.seek(self.pos)
            data = f.read()
            self.pos = f.tell()
        return data.splitlines()


def _cell_worker(args, job: dict, port: int) -> list[dict]:
    cell = {"arm": "princess", "rl_unit": job["unit"], "opp_unit": job["unit"], "board": job["board"],
            "rl_start": list(job["rl"]), "opp_start": list(job["opp"]), "max_rounds": args.max_rounds}
    lane = op.JavaLane(cell, args.megamek_dir, port)
    tail = _LogTail()
    out = []
    try:
        for g in range(args.games):
            seed = job["seed0"] + g
            for attempt in range(3):
                try:
                    rec = lane.play(seed)
                    time.sleep(0.3)
                    lines = tail.read(lane)
                    break
                except Exception as e:  # noqa: BLE001 - a bridge failure: restart, replay the seed
                    print(f"{job['name']} seed {seed} port {port}: {type(e).__name__}: {e}", flush=True)
                    lane.close()
                    time.sleep(1 + attempt)
            else:
                out.append({"job": job, "seed": seed, "error": "3 attempts failed"})
                continue
            passes, diffs = parse_lines(lines)
            out.append({"job": job, "seed": seed, "outcome": rec.get("outcome"), "rounds": rec.get("rounds"),
                        "passes": passes, "diffs": diffs})
            n_dec = len(passes)
            print(f"{job['name']} seed {seed}: {rec.get('outcome')} r{rec.get('rounds')}, {n_dec} passes, "
                  f"{sum(p['diff'] for p in passes)} differing lines", flush=True)
    finally:
        lane.close()
    return out


def cmd_run(args) -> int:
    names = [n for n in os.environ.get("MEGAMEK_RL_DEBUG", "").split(",") if n]
    if "losprobe" not in names:
        os.environ["MEGAMEK_RL_DEBUG"] = ",".join(names + ["losprobe"])
    board = BOARDS.get(args.board, args.board)
    units = op.MIRROR_UNITS if args.units == ["all"] else [op._unit_by_prefix(u) for u in args.units]
    jobs = []
    for u in units:
        for k, (rl, opp) in enumerate(start_pairs(board, u, args.starts, args.seed0)):
            jobs.append({"name": f"{args.board}/{u.split()[0]}/{k}", "board": board, "unit": u, "rl": rl,
                         "opp": opp, "seed0": args.seed0 + 100 * k})
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    meta = {"meta": True, "megamek_git": op._git_head(Path(args.megamek_dir)),
            "gym_git": op._git_head(ROOT),
            "args": {k: v for k, v in vars(args).items() if k != "fn"}}
    with open(out, "a") as f:
        f.write(json.dumps(meta) + "\n")

    free = list(range(args.lanes))
    import threading
    lock = threading.Lock()

    def run_job(job):
        with lock:
            slot = free.pop()
        try:
            recs = _cell_worker(args, job, args.port + 10 * slot)
        finally:
            with lock:
                free.append(slot)
        with lock, open(out, "a") as f:
            for r in recs:
                f.write(json.dumps(r, separators=(",", ":")) + "\n")
        return len(recs)

    with ThreadPoolExecutor(args.lanes) as ex:
        n = sum(ex.map(run_job, jobs))
    print(f"{n} games -> {out}")
    return 0


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------

def decisions(passes: list[dict]) -> list[list[dict]]:
    """Passes grouped into move decisions: consecutive passes of one unit in
    one round (MoveToContact re-ranks in a second pass)."""
    out: list[list[dict]] = []
    for p in passes:
        if out and (out[-1][-1]["round"], out[-1][-1]["id"]) == (p["round"], p["id"]):
            out[-1].append(p)
        else:
            out.append([p])
    return out


def decision_choice(dec: list[dict]) -> str:
    """``same`` / ``changed`` / ``tie`` (top end-state sets overlap but differ)
    for her choice without the short-circuit; ``mtc`` when the first pass
    would not have switched to MoveToContact (no expected damage with the
    table, some without)."""
    first, last = dec[0], dec[-1]
    if len(dec) > 1 and not first["dmg"] and first["cfdmg"]:
        return "mtc"
    top, cf = set(last["top"]), set(last["cftop"])
    if top == cf:
        return "same"
    return "changed" if not (top & cf) else "tie"


def diff_cause(d: dict) -> str:
    """Why the table is blocked where the units see: the first that applies."""
    if d["fresh"]:
        return "stale"          # the table is blocked, the current board's would be clear (collapse)
    a, t = d["a"], d["t"]

    def raised(u):
        # above the table's standing mek on the floor: elevation > 0 on dry
        # ground, or any elevation above the floor in water (deck)
        return u["elev"] + u["depth"] > 0

    ra, rt = raised(a), raised(t)
    if d["both_in_bldg"]:
        return "both-in-building" + ("+raised" if (ra or rt) else "")
    if ra or rt:
        kind = []
        for u, r in ((a, ra), (t, rt)):
            if r:
                if u["bridge"] >= 0 and u["elev"] == u["bridge"]:
                    where = "deck"
                elif u["bldg"] >= 0 and u["elev"] == u["bldg"]:
                    where = "roof"
                elif u["at"]:
                    where = "raised-other"
                elif u["depth"] > 0:
                    # a unit's current (dry) elevation drawn at a water end hex: on the
                    # surface, above the table's mek on the floor (upstream does the same)
                    where = "carried-water"
                else:
                    # the unit's current elevation drawn at an end hex where it could
                    # not stand at that height (Princess's path entity: upstream too)
                    where = "carried"
                kind.append(where)
        return "raised:" + "+".join(sorted(set(kind)))
    return "other"


def _ci(k: int, n: int) -> str:
    if n == 0:
        return "-"
    p = k / n
    z = 1.96
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return f"{100 * p:.2f}% [{100 * max(0, c - h):.2f}, {100 * min(1, c + h):.2f}]"


def cmd_report(args) -> int:
    recs = []
    for p in args.files:
        for line in open(p):
            r = json.loads(line)
            if not r.get("meta"):
                recs.append(r)
    groups: dict = defaultdict(list)
    for r in recs:
        if "error" in r:
            continue
        b = [k for k, v in BOARDS.items() if v == r["job"]["board"]]
        groups[(b[0] if b else r["job"]["board"], r["job"]["unit"])].append(r)
    errors = sum(1 for r in recs if "error" in r)
    rows = []
    totals: dict = defaultdict(Counter)
    causes: dict = defaultdict(Counter)
    changed_causes: dict = defaultdict(Counter)
    for (board, unit), rs in sorted(groups.items()):
        c = Counter()
        for r in rs:
            c["games"] += 1
            for p in r["passes"]:
                c["calls"] += p["calls"]
                c["misses"] += p["misses"]
                c["tbl"] += p["tbl"]
                c["diff"] += p["diff"]
            by_pass = defaultdict(set)
            for d in r["diffs"]:
                by_pass[d["pass_index"] - 1].add(diff_cause(d))
            for dec in decisions(r["passes"]):
                ch0 = decision_choice(dec)
                if ch0 in ("changed", "mtc"):
                    cs = set().union(*(by_pass[p["pass_index"]] for p in dec))
                    changed_causes[board]["+".join(sorted(cs)) or "?"] += 1
                c["dec"] += 1
                c["dec_los"] += int(any(p["calls"] for p in dec))
                c["dec_diff"] += int(any(p["diff"] for p in dec))
                c["dec_dmg"] += int(any(p["pdmg"] for p in dec))
                c["dec_rank"] += int(any(p["prank"] for p in dec))
                ch = decision_choice(dec)
                c["ch_" + ch] += 1
                if any(p["diff"] for p in dec):
                    c["dch_" + ch] += 1
            for d in r["diffs"]:
                cause = diff_cause(d)
                causes[board][cause] += 1
                causes[(board, unit)][cause] += 1
        rows.append((board, unit, c))
        totals[board].update(c)
    hdr = ("board", "unit", "games", "decisions", "dec w/ LOS call", "LOS calls (distinct)",
           "table-blocked", "blocked but units see", "dec: a line differs", "dec: exp. dmg differs",
           "dec: rank differs", "choice changed", "MTC flip", "tie", "changed | a line differs")
    print(" | ".join(hdr))
    for board, unit, c in rows + [(b, "ALL", c) for b, c in sorted(totals.items())]:
        print(" | ".join(str(v) for v in (
            board, unit.split()[0], c["games"], c["dec"], c["dec_los"], c["misses"], c["tbl"],
            f"{c['diff']} ({_ci(c['diff'], c['misses'])})",
            _ci(c["dec_diff"], c["dec"]), _ci(c["dec_dmg"], c["dec"]), _ci(c["dec_rank"], c["dec"]),
            _ci(c["ch_changed"] + c["ch_mtc"], c["dec"]), c["ch_mtc"], c["ch_tie"],
            f"{c['dch_changed'] + c['dch_mtc']}/{c['dec_diff']}")))
    print(f"\n{errors} games failed")
    print("\ncauses of differing lines (per distinct LOS computation):")
    for k, cc in sorted(causes.items(), key=lambda kv: str(kv[0])):
        print(f"  {k}: {dict(cc.most_common())}")
    print("\nchanged decisions by the causes of their differing lines:")
    for k, cc in sorted(changed_causes.items()):
        print(f"  {k}: {dict(cc.most_common())}")
    if args.examples:
        shown = Counter()
        for r in recs:
            for d in r.get("diffs", []):
                cause = diff_cause(d)
                if shown[cause] < args.examples:
                    shown[cause] += 1
                    print(f"  ex {cause}: {r['job']['name']} seed {r['seed']} round {d['round']} "
                          f"a={d['a']} t={d['t']}")
    return 0


def cmd_control(args) -> int:
    """The probe on the scenarios of ``tests/test_validate_caches_los.py`` (units
    seated off the table's heights before every RL turn): Princess on a Downtown
    roof must give differing lines, a prone unit none (lying down only lowers a
    unit: the table can be clear where the units are blocked, never the reverse)."""
    names = [n for n in os.environ.get("MEGAMEK_RL_DEBUG", "").split(",") if n]
    if "losprobe" not in names:
        os.environ["MEGAMEK_RL_DEBUG"] = ",".join(names + ["losprobe"])
    from tests import test_validate_caches_los as v
    # informational (no expectation): Princess seated on BattleForce 2's one bridge
    # deck hex (2,6) (deck at the surface of depth-1 water: one level above the
    # table's mek on the floor), the RL unit at a few hexes
    bf2 = "Map Set 6/16x17 BattleForce 2"
    extra = {f"her_deck_{x}_{y}": (bf2, (x, y), (2, 7), None, {"x": 2, "y": 6})
             for x, y in ((6, 2), (10, 4), (12, 10), (3, 14))}
    scenarios = dict(v.SCENARIOS, **extra)
    v.SCENARIOS.update(extra)
    test_play = v._play

    def deck_play(sock, reader, rl_seat, her_seat):
        # the test's loop asserts a roof (elevation > 0); the deck is at elevation 0
        def send(msg):
            sock.sendall((json.dumps(msg) + "\n").encode("utf-8"))
        obs = json.loads(reader.readline())
        rl_id = obs["active_entity_id"]
        her_id = next(u["id"] for u in obs["units"] if u["id"] != rl_id)
        while True:
            send({"type": "inject_state", "entities": [dict(her_seat, id=her_id, place_on_server=True)]})
            obs = json.loads(reader.readline())
            assert not obs.get("inject_rejected"), obs.get("inject_rejected")
            send({"type": "action", "move_index": 0})
            obs = json.loads(reader.readline())
            if obs.get("terminated") or obs.get("truncated"):
                return {"round": obs.get("round")}
            if obs["round"] > v.ROUNDS:
                send({"type": "forfeit"})
                return {"round": obs["round"]}
    bad = 0
    for i, name in enumerate(scenarios):
        v._play = deck_play if name in extra else test_play
        g = v._run(Path(args.megamek_dir), args.port + 10 * i, name)
        passes, diffs = parse_lines(g["log"].splitlines())
        dec = decisions(passes)
        ch = Counter(decision_choice(d) for d in dec)
        cause = Counter(diff_cause(d) for d in diffs)
        want_diff = name == "her_roof"
        ok = g["error"] is None and bool(passes) and (
            name in extra or (sum(p["diff"] for p in passes) > 0) == want_diff)
        bad += not ok
        if args.examples:
            for d in diffs[:args.examples]:
                print(f"  ex {diff_cause(d)} round {d['round']} a={d['a']} t={d['t']}")
        print(f"{name}: {'ok' if ok else 'FAIL'} passes={len(passes)} decisions={len(dec)} "
              f"diff lines={sum(p['diff'] for p in passes)} choices={dict(ch)} causes={dict(cause)} "
              f"error={g['error']}")
    return 1 if bad else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="play Java games with the probe on")
    r.add_argument("--megamek-dir", required=True)
    r.add_argument("--board", required=True, help="downtown / bf2 / woodland or a board name")
    r.add_argument("--units", nargs="+", default=["all"])
    r.add_argument("--starts", type=int, default=4, help="start pairs per unit (one JVM each)")
    r.add_argument("--games", type=int, default=5, help="games per start pair")
    r.add_argument("--max-rounds", type=int, default=40)
    r.add_argument("--seed0", type=int, default=0)
    r.add_argument("--port", type=int, default=20000)
    r.add_argument("--lanes", type=int, default=4)
    r.add_argument("--out", required=True)
    r.set_defaults(fn=cmd_run)
    p = sub.add_parser("report", help="shares per board and unit from run files")
    p.add_argument("files", nargs="+")
    p.add_argument("--examples", type=int, default=0, help="example differing lines per cause")
    p.set_defaults(fn=cmd_report)
    c = sub.add_parser("control", help="positive / negative control on seated scenarios")
    c.add_argument("--megamek-dir", required=True)
    c.add_argument("--port", type=int, default=20100)
    c.add_argument("--examples", type=int, default=0)
    c.set_defaults(fn=cmd_control)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
