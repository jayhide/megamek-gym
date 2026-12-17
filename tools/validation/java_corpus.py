"""Java state corpus: collect, convert, compare, slice.

    java_corpus.py ingest  [--src runs/java_corpus/<hash>] [--out .../games]
    java_corpus.py collect --megamek-dir ../megamek --port 38000 --lane 0 --lanes 4
    java_corpus.py compare [--games DIR] [--jobs N] --out results.pkl
    java_corpus.py report  results.pkl
    java_corpus.py slice   results.pkl --out tests/data/java_corpus_states.json.gz
    java_corpus.py collect --cells ac10|skid|topup --boards bf2,downtown ...   (other cell sets)
    java_corpus.py probe   --megamek-dir ../megamek --port 50000 --kind allhex|inside
    java_corpus.py breach    --games DIR [--results results.pkl]    (hull-breach audit)
    java_corpus.py buildings --games DIR [--results results.pkl]    (building-state audit)

Format, state classes and comparators: ``tests/sim_validation/corpus.py``.
Experiment entry: ``docs/experiments/2026-11-29-java-state-corpus.md``.

The corpus lives under ``runs/java_corpus/<megamek hash>/games/<set>/`` (gitignored):
one gzip JSON per game.  ``collect`` plays dual-bot Java games with weapon fire
(both units fire through ``PrincessFireProxy``; forced withdrawal off) and keeps
every observation; ``ingest`` converts the record sets stored by earlier work.
"""
from __future__ import annotations

import argparse
import json
import pickle
import random
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "tools" / "validation")]

from tests.sim_validation import corpus as C  # noqa: E402

BOARDS = {
    "woodland": "Map Set 6/16x17 Woodland",
    "desert": "Map Set 3/16x17 Desert Mountain 2",
    "bf2": "Map Set 6/16x17 BattleForce 2",
    "downtown": "Map Set 6/16x17 City (Downtown)",
    "grass": "Grasslands BattleMats/32x17 Grasslands C BattleMat",
}
UNITS = {
    "treb": "Trebuchet TBT-5S", "preta": "Preta C-PRT-O Invictus", "hbk": "Hunchback HBK-4G",
    "locust": "Locust LCT-1V", "jenner": "Jenner JR7-D", "urbie": "UrbanMech UM-R60",
}
MIXED_PAIRS = [("preta", "hbk"), ("jenner", "hbk"), ("locust", "jenner"),
               ("treb", "urbie"), ("hbk", "treb"), ("urbie", "locust")]
MAX_ROUNDS = 20
RANDOM_SHARE = 0.5      # share of decisions that take a random legal move
RISKY_SHARE = 0.5       # ... of which prefer a move that rolls piloting


def megamek_head(megamek_dir: Path) -> str:
    return subprocess.run(["git", "-C", str(megamek_dir), "rev-parse", "--short=10", "HEAD"],
                          capture_output=True, text=True, check=True).stdout.strip()


def megamek_branch(megamek_dir: Path) -> str:
    return subprocess.run(["git", "-C", str(megamek_dir), "rev-parse", "--abbrev-ref", "HEAD"],
                          capture_output=True, text=True, check=True).stdout.strip()


def default_root(megamek_dir: Path) -> Path:
    return C.main_checkout(REPO) / "runs" / "java_corpus" / megamek_head(megamek_dir)


# ---------------------------------------------------------------------------
# collect
# ---------------------------------------------------------------------------

def start_hexes(board_name: str, k: int) -> tuple[list[int], list[int]]:
    """Two dry, building-free start hexes 6-10 apart, the k-th seeded draw."""
    board = C.board_for(board_name)
    rng = random.Random(f"{board_name}/{k}")
    ok = [(x, y) for x in range(board.width) for y in range(board.height)
          if C.terrain_tag(board, x, y) in ("open", "woods", "rough", "pavement")]
    while True:
        a, b = rng.choice(ok), rng.choice(ok)
        if 6 <= board.hex_distance(*a, *b) <= 10:
            return list(a), list(b)


def build_cells() -> list[dict]:
    cells = []
    for btag, board in BOARDS.items():
        for utag, unit in UNITS.items():
            for k in range(2):
                a, b = start_hexes(board, k)
                cells.append(dict(tag=f"{btag}_{utag}_{utag}_s{k}", rl_unit=unit, opp_unit=unit,
                                  board=board, rl_start=a, opp_start=b, seeds=list(range(8))))
        for i, (ua, ub) in enumerate(MIXED_PAIRS):
            a, b = start_hexes(board, 2 + i)
            cells.append(dict(tag=f"{btag}_{ua}_{ub}_s{2 + i}", rl_unit=UNITS[ua], opp_unit=UNITS[ub],
                              board=board, rl_start=a, opp_start=b, seeds=list(range(6))))
    return cells


def ac10_cells(n_seeds: int = 160) -> list[dict]:
    """The cell of the stored ``ac10`` BattleForce 2 set: UrbanMech mirror,
    outcome-parity engage script (no random-move mix), 40 rounds."""
    return [dict(tag="bf2_ac10", rl_unit=UNITS["urbie"], opp_unit=UNITS["urbie"], board=BOARDS["bf2"],
                 rl_start=[8, 1], opp_start=[8, 16], seeds=list(range(n_seeds)), max_rounds=40,
                 mixed=False)]


SKID_STARTS = {"dt": ((8, 1), (8, 16)), "bf2": ((5, 5), (8, 6))}
SKID_BOARDS = {"dt": "downtown", "bf2": "bf2"}
# (board, unit, seeds) of the stored ``skid`` set
SKID_CELLS = [("bf2", "jenner", 4), ("bf2", "locust", 4), ("bf2", "treb", 3), ("dt", "hbk", 3),
              ("dt", "jenner", 4), ("dt", "locust", 6), ("dt", "preta", 4), ("dt", "treb", 6),
              ("dt", "urbie", 2)]


def skid_jobs(boards: set[str]) -> list[tuple]:
    return [(b, u, s) for b, u, n in SKID_CELLS if SKID_BOARDS[b] in boards for s in range(n)]


def corpus_meta(megamek_dir: Path, **kw) -> dict:
    """Meta common to every game of a set collected with this tool: the
    megamek commit and branch the JVM ran, and whether its records carry the
    building / hull-breach fields."""
    return dict(megamek=megamek_head(megamek_dir), megamek_branch=megamek_branch(megamek_dir),
                forced_withdrawal=False, **kw)


def cmd_collect_skid(args) -> int:
    """The ``skid`` set's games again: dual, no weapon fire, random legal moves
    with a 0.8 preference for piloting-roll moves, seeded dice, 12 rounds."""
    from tests.sim_validation.dual_collector import collect_dual_game_trace
    megamek_dir = Path(args.megamek_dir).resolve()
    out = Path(args.out) if args.out else default_root(megamek_dir) / "games" / (args.set or "skid")
    boards = set(args.boards.split(",")) if args.boards else set(BOARDS)
    jobs = skid_jobs(boards)[args.lane::args.lanes]
    t0 = time.time()
    for b, u, seed in jobs:
        path = out / f"{b}_{u}_{seed}.json.gz"
        if path.exists():
            continue
        rng = random.Random(seed)

        def action(obs, owner, legal, rng=rng):
            if not legal:
                return 0
            risky = [i for i, m in enumerate(legal)
                     if m.get("success_probability", 1.0) < 1.0 and not m.get("jumping")]
            if risky and rng.random() < 0.8:
                return rng.choice(risky)
            return rng.randrange(len(legal))

        starts = SKID_STARTS[b]
        tr = collect_dual_game_trace(megamek_dir=str(megamek_dir), port=args.port, max_rounds=12,
                                     rl_unit=UNITS[u], opponent_unit=UNITS[u], board=BOARDS[SKID_BOARDS[b]],
                                     rl_fixed_coords=starts[0], opponent_fixed_coords=starts[1],
                                     firing_strategy="none", rng_seed=seed, action_fn=action,
                                     auto_wake_pilot=False)
        obs = [s.raw_obs for s in tr.steps]
        meta = corpus_meta(megamek_dir, set=out.name, board=BOARDS[SKID_BOARDS[b]], rl_unit=UNITS[u],
                           opp_unit=UNITS[u], rl_start=list(starts[0]), opp_start=list(starts[1]), seed=seed,
                           driver="dual, random legal moves, 0.8 preference for piloting-roll moves",
                           firing="none", max_rounds=12, rng_seed=seed,
                           auto_wake_pilot=tr.config.auto_wake_pilot,
                           fields="buildings" in (obs[0].get("board") or {}))
        C.write_game(path, meta, [C.slim_obs(o) for o in obs])
        if args.raw:
            C.write_game(Path(args.raw) / out.name / path.name, meta, obs)
        print(f"{b}_{u}_{seed}: {len(obs)} obs [{time.time() - t0:.0f}s]", flush=True)
    print(f"lane {args.lane} done in {time.time() - t0:.0f}s", flush=True)
    return 0


def cmd_collect_water(args) -> int:
    """The ``water`` set: the water / prone / bridge-deck duels of
    ``tests/sim_validation/fire_exchange.py`` ``WATER_FIXTURES`` (both hold and
    fire, Princess fire control, seeded dice 1)."""
    from tests.sim_validation.fire_exchange import WATER_FIXTURES, collect_water_trace
    megamek_dir = Path(args.megamek_dir).resolve()
    out = Path(args.out) if args.out else default_root(megamek_dir) / "games" / (args.set or "water")
    t0 = time.time()
    for name in sorted(WATER_FIXTURES)[args.lane::args.lanes]:
        path = out / f"{name}.json.gz"
        if path.exists():
            continue
        board, rl, rl_hex, opp, opp_hex, _prone, rounds = WATER_FIXTURES[name]
        tr = collect_water_trace(str(megamek_dir), args.port, name)
        obs = [s.raw_obs for s in tr.steps]
        meta = corpus_meta(megamek_dir, set=out.name, board=board, rl_unit=rl, opp_unit=opp,
                           rl_start=list(rl_hex), opp_start=list(opp_hex), seed=1,
                           driver="dual, scripted water duel (fire_exchange.WATER_FIXTURES)",
                           firing="princess", max_rounds=rounds, rng_seed=1,
                           fields="buildings" in (obs[0].get("board") or {}))
        C.write_game(path, meta, [C.slim_obs(o) for o in obs])
        if args.raw:
            C.write_game(Path(args.raw) / out.name / path.name, meta, obs)
        print(f"{name}: {len(obs)} obs [{time.time() - t0:.0f}s]", flush=True)
    return 0


def cmd_collect(args) -> int:
    if args.cells == "skid":
        return cmd_collect_skid(args)
    if args.cells == "water":
        return cmd_collect_water(args)
    import outcome_parity as op
    megamek_dir = Path(args.megamek_dir).resolve()
    head = megamek_head(megamek_dir)
    set_name = args.set or args.cells
    out = Path(args.out) if args.out else default_root(megamek_dir) / "games" / set_name
    orig_policy = op.policy_move

    def mixed_policy(me, enemy, legal_moves, st):
        idx = orig_policy(me, enemy, legal_moves, st)
        rng = getattr(st, "rng2", None)
        if rng is None:
            rng = st.rng2 = random.Random(st.rng.random())
        u, v = rng.random(), rng.random()
        if not legal_moves or u >= RANDOM_SHARE:
            return idx
        risky = [i for i, m in enumerate(legal_moves)
                 if m.get("success_probability", 1.0) < 1.0 and not m.get("jumping")]
        pool = risky if (risky and v < RISKY_SHARE) else range(len(legal_moves))
        return pool[rng.randrange(len(pool))]

    class Lane(op.JavaLane):
        obs_log: list = []
        raw_log: list = []

        def _read(self):
            o = super()._read()
            self.obs_log.append(C.slim_obs(o))
            if args.raw:
                self.raw_log.append(o)
            return o

    cells = ac10_cells(args.seeds or 160) if args.cells == "ac10" else build_cells()
    if args.boards:
        keep = tuple(BOARDS[b] for b in args.boards.split(","))
        cells = [c for c in cells if c["board"] in keep]
    if args.cells == "ac10":
        # one cell: the lanes share its seeds
        cells = [dict(cells[0], seeds=cells[0]["seeds"][args.lane::args.lanes])]
    else:
        cells = cells[args.lane::args.lanes]
    if args.limit:
        cells = cells[:args.limit]
    t0 = time.time()
    n_done = 0
    try:
        for cell in cells:
            todo = [s for s in cell["seeds"] if not (out / f"{cell['tag']}_{s}.json.gz").exists()]
            if not todo:
                continue
            mixed = cell.get("mixed", True)
            max_rounds = cell.get("max_rounds", MAX_ROUNDS)
            op.policy_move = mixed_policy if mixed else orig_policy
            lane_cell = {"arm": "dual", "rl_unit": cell["rl_unit"], "opp_unit": cell["opp_unit"],
                         "board": cell["board"], "rl_start": cell["rl_start"], "opp_start": cell["opp_start"],
                         "max_rounds": max_rounds, "epsilon": 0.2, "standoff": None,
                         "java_forced_withdrawal": False, "java_auto_wake_pilot": False}
            lane = Lane(lane_cell, str(megamek_dir), args.port)
            for s in todo:
                for attempt in range(3):
                    lane.obs_log = []
                    lane.raw_log = []
                    try:
                        rec = lane.play(s)
                        break
                    except Exception as e:      # bridge failure: restart the JVM, replay the seed
                        print(f"{cell['tag']} seed {s}: retry ({type(e).__name__}: {e})", flush=True)
                        lane.close()
                        time.sleep(2 + attempt)
                else:
                    print(f"{cell['tag']} seed {s}: FAILED", flush=True)
                    continue
                driver = "dual, outcome-parity engage script eps 0.2" + (
                    f" mixed with {RANDOM_SHARE} random legal moves ({RISKY_SHARE} of them piloting-roll moves)"
                    if mixed else "")
                meta = dict(set=set_name, megamek=head, megamek_branch=megamek_branch(megamek_dir),
                            board=cell["board"], rl_unit=cell["rl_unit"],
                            opp_unit=cell["opp_unit"], rl_start=cell["rl_start"], opp_start=cell["opp_start"],
                            seed=s, driver=driver,
                            firing="princess (PrincessFireProxy, both units)", forced_withdrawal=False,
                            auto_wake_pilot=lane_cell["java_auto_wake_pilot"], rng_seed=None,
                            max_rounds=max_rounds,
                            fields=any("bld" in o for o in lane.obs_log),
                            outcome=rec.get("outcome"), rounds=rec.get("rounds"))
                C.write_game(out / f"{cell['tag']}_{s}.json.gz", meta, lane.obs_log)
                if args.raw:
                    C.write_game(Path(args.raw) / set_name / f"{cell['tag']}_{s}.json.gz", meta, lane.raw_log)
                n_done += 1
                print(f"{cell['tag']} seed {s}: {rec.get('outcome')} r{rec.get('rounds')} "
                      f"{len(lane.obs_log)} obs  [{n_done} games, {time.time() - t0:.0f}s]", flush=True)
            lane.close()
    finally:
        op.policy_move = orig_policy   # the module's policy is the module's again
    print(f"lane {args.lane} done: {n_done} games in {time.time() - t0:.0f}s", flush=True)
    return 0


# ---------------------------------------------------------------------------
# probe (Downtown: every hex from outside, every building hex from inside)
# ---------------------------------------------------------------------------

INSIDE_VARIANTS = [
    # (name, elevation, prone, basement of the unit's hex)
    ("stand-none", 0, False, "NONE"),               # calcElevation branch C: no basement
    ("stand-base1", 0, False, "ONE_DEEP_NORMAL"),   # a basement under the unit: it stays inside
    ("prone-none", 0, True, "NONE"),
    ("prone-base1", 0, True, "ONE_DEEP_NORMAL"),
    ("basement1", -1, True, "ONE_DEEP_NORMAL"),     # in the (collapsed) basement
]


def inside_positions(board) -> list[dict]:
    """Every Downtown building hex in each inside variant.  The basement of the
    probed hex is set for the probe and taken back (UNKNOWN) by the next
    probe of another hex, so the hexes around stay unrolled, as in play."""
    hexes = [(x, y) for y in range(board.height) for x in range(board.width) if board.has_building(x, y)]
    out = []
    prev = None
    # standing variants first: a prone placement goes to the server's copy
    # and lays this client's copy down for the rest of the game
    for name, elev, prone, basement in sorted(INSIDE_VARIANTS, key=lambda v: v[2]):
        for x, y in hexes:
            blds = [{"x": x, "y": y, "basement": basement, "basement_collapsed": elev < 0}]
            if prev is not None and prev != (x, y):
                blds.append({"x": prev[0], "y": prev[1], "basement": "UNKNOWN", "basement_collapsed": False})
            pos = {"x": x, "y": y, "facing": 3, "elevation": elev, "desc": name, "buildings": blds}
            if prone:
                pos.update(prone=True, place_on_server=True)
            out.append(pos)
            prev = (x, y)
    return out


def cmd_probe(args) -> int:
    from concurrent.futures import ThreadPoolExecutor
    from tests.conftest import _all_board_positions
    # the probe fixtures' start hexes (tests/conftest.py DT_* / BF2_*)
    starts = {"downtown": ((13, 1), (1, 15)), "bf2": ((0, 0), (15, 16))}
    from tests.sim_validation.dual_collector import collect_position_probes
    megamek_dir = Path(args.megamek_dir).resolve()
    if args.kind == "inside" and args.board != "downtown":
        raise SystemExit("inside probes: Downtown only")
    bname = BOARDS[args.board]
    board = C.board_for(bname)
    north, south = starts[args.board]
    suffix = "Downtown" if args.board == "downtown" else "2"
    set_name = "probe" if args.kind == "allhex" else "inside"
    out = Path(args.out) if args.out else default_root(megamek_dir) / "games" / set_name
    positions = _all_board_positions(board) if args.kind == "allhex" else inside_positions(board)
    units = args.units.split(",")

    def run(k_u):
        k, u = k_u
        path = out / f"{UNITS[u].split()[0]}_{suffix}.json.gz"
        if path.exists():
            return f"{u}: exists"
        res = collect_position_probes(megamek_dir=str(megamek_dir), port=args.port + 10 * k, rl_unit=UNITS[u],
                                      opponent_unit=UNITS[u], board=bname, rl_fixed_coords=north,
                                      opponent_fixed_coords=south, positions=positions, rng_seed=1)
        obs = []
        for pr in res.probes:
            o = C.slim_obs(pr.raw_obs)
            o["probe"] = pr.desc
            obs.append(o)
        meta = corpus_meta(megamek_dir, set=set_name, board=bname, rl_unit=UNITS[u], opp_unit=UNITS[u],
                           driver=("position probes (unit placed on every hex)" if args.kind == "allhex" else
                                   "inside probes (unit placed inside every building hex: "
                                   + ", ".join(v[0] for v in INSIDE_VARIANTS) + ")"),
                           firing="none", fields=True, rl_start=list(north), opp_start=list(south))
        C.write_game(path, meta, obs)
        return f"{u}: {len(obs)} probes of {len(positions)}"

    with ThreadPoolExecutor(args.jobs) as ex:
        for line in ex.map(run, list(enumerate(units))):
            print(line, flush=True)
    return 0


# ---------------------------------------------------------------------------
# breach (hull-breach audit: docs/experiments/2026-11-29-bridge-fields-and-breach.md)
# ---------------------------------------------------------------------------

BREACH_CLASSES = ("weapon ruled out", "heat capacity", "crippled", "jump MP")


def _game_files(args) -> list[Path]:
    root = Path(args.games)
    files = sorted(root.rglob("*.json.gz"))
    if args.sets:
        files = [f for f in files if f.parent.name in args.sets.split(",")]
    if getattr(args, "match", ""):
        import re
        files = [f for f in files if re.search(args.match, f.name)]
    return files


def breach_audit(game: dict, bins: bool = True) -> dict:
    """The four suspected-breach difference classes of one game, each
    difference with what Java's record says (the pre-registered rule of the
    entry).  ``rows``: (class, verdict, board, water history, detail).

    verdict: ``explained`` = Java shows the breach and the difference is gone
    with Java's breach state on the unit; ``breach, not sufficient`` = Java
    shows a breach, the difference stays; ``no breach`` = Java shows none."""
    board = C.board_for(game["meta"]["board"])
    bt = game["meta"]["board"].split("/")[-1]
    wet_at = C.water_history(game, board)
    rows = []
    extra = Counter()
    n = Counter()
    for i, o in enumerate(game["obs"]):
        if o.get("terminated") or o.get("truncated") or not o.get("units"):
            continue
        res = C.compare_units(o, wet_at[i], breach_bins=bins)
        for uid, field, sim_v, java_v, _flags, wet in res["diff"]:
            cls = {"crippled": "crippled", "mp_jump": "jump MP"}.get(field)
            b = next((b for b in res.get("breach", []) if b[0] == uid and b[1] == field), None)
            if b is None:
                extra["unit diff, record without breach fields"] += 1
                continue
            _id, _f, locs, with_breach, java, _d = b
            if cls is None or (field == "crippled" and not (java_v and not sim_v)) or (
                    field == "mp_jump" and not sim_v > java_v):
                extra[f"{field}: other direction / field, unit {'with' if locs else 'without'} breach, "
                      f"{'gone' if with_breach == java else 'stays'} with the breach state"] += 1
                continue
            verdict = ("no breach" if not locs else
                       "explained" if with_breach == java else "breach, not sufficient")
            rows.append((cls, verdict, bt, ",".join(wet) or "never in water", f"{field} sim {sim_v} java {java_v} "
                         f"breached {','.join(locs)} with-breach {with_breach}"))
        for uid, field, locs, with_breach, java, differs in res.get("breach", []):
            if locs and not differs and with_breach != java:
                extra[f"{field}: equal without the breach state, differs with it"] += 1
        for u in o["units"]:
            if C.has_breach_fields(u):
                n["unit observations"] += 1
                locs = C.breached_locations(u)
                if locs:
                    n["unit observations with a breach"] += 1
                    w = tuple((wet_at[i] or {}).get(u["owner"], ()))
                    n["... unit " + (",".join(w) or "never in water")] += 1
    los = C.los_for(game["meta"]["board"])
    for i, pre, fr in C.fire_states(game):
        wet = wet_at[i].get(fr["rl_entity"]["owner"], ())
        wtxt = ",".join(wet) or "never in water"
        rec = C.fire_record(pre, fr, board, los, C.fire_standups(game, fr), wet, i)
        res = rec.get("res") or {}
        if "skip" in res or not res:
            continue
        n["fire states"] += 1
        has = "exposure" in fr["rl_entity"]
        if has and -1 in fr["rl_entity"]["exposure"]:
            n["fire states with a breach on the attacker"] += 1
        seen = Counter()
        for wname, reason, _tn in res["sim_only"]:
            if reason != "cannot fire":
                continue
            if not has:
                extra["weapon out, record without breach fields"] += 1
                continue
            # the k-th such weapon of that name
            k = seen[wname]
            seen[wname] += 1
            hits = [b for name, b, fires in res.get("breach", []) if name == wname and fires]
            breached = hits[k] if k < len(hits) else False
            rows.append(("weapon ruled out", "explained" if breached else
                         ("breach, not sufficient" if -1 in fr["rl_entity"]["exposure"] else "no breach"),
                         bt, wtxt, f"{wname}"))
        for name, b, fires in res.get("breach", []):
            if b and not fires:
                extra["weapon breached in Java, the sim does not fire it either"] += 1
        plan = rec.get("plan") or {}
        for key, sv, jv in plan.get("inputs", []) if "skip" not in plan else []:
            if key != "heat_capacity" or not sv > jv:
                continue
            if "breach" not in plan:
                extra["heat capacity, record without breach fields"] += 1
                continue
            nb, with_breach, java = plan["breach"]
            verdict = ("explained" if (nb > 0 and with_breach == java) else
                       "no breach" if nb == 0 else "breach, not sufficient")
            detail = f"sim {sv} java {jv} sinks breached {nb} with-breach {with_breach}"
            if verdict != "explained":
                # the sim side's sink count is the pre-volley observation's (before the last
                # mover's move); the observation holding the report shows the count after
                owner = fr["rl_entity"]["owner"]
                d0 = next((u["crit_state"].get("heat_sinks_destroyed") for u in pre
                           if u.get("owner") == owner and u.get("crit_state")), None)
                d1 = next((u["crit_state"].get("heat_sinks_destroyed") for u in game["obs"][i].get("units", [])
                           if u.get("owner") == owner and u.get("crit_state")), None)
                detail += f"; sinks destroyed before the volley's round-end {d0} -> in the next observation {d1}"
                if d0 is not None and d1 is not None and d1 > d0:
                    verdict += " (sinks destroyed after the pre-volley observation)"
            rows.append(("heat capacity", verdict, bt, wtxt, detail))
    events = Counter()
    for o in game["obs"]:
        for b in o.get("breaches", []):
            events[(b["kind"], b["cause"], b["location"] if b["kind"] == "breach" else
                    ("breached" if b["breached"] else "held"))] += 1
    return {"rows": rows, "extra": extra, "n": n, "events": events}


def _audit_one(arg):
    path_str, bins = arg
    game = C.read_game(Path(path_str))
    return path_str, breach_audit(game, bins)


def cmd_breach(args) -> int:
    from concurrent.futures import ProcessPoolExecutor
    files = [str(f) for f in _game_files(args)]
    rows, extra, n, events = [], Counter(), Counter(), Counter()
    games_with = 0
    with ProcessPoolExecutor(6) as ex:
        for f, a in ex.map(_audit_one, [(f, not args.no_bins) for f in files], chunksize=4):
            rows += [(Path(f).parent.name,) + r for r in a["rows"]]
            extra += a["extra"]
            n += a["n"]
            events += a["events"]
            games_with += bool(a["n"]["unit observations with a breach"])
    print(f"== {len(files)} games, {games_with} with a breach in Java's record")
    for k, v in sorted(n.items()):
        print(f"  {v:7d}  {k}")
    print("== breach records in the roll log (kind, cause, location or outcome)")
    for k, v in sorted(events.items(), key=lambda kv: -kv[1]):
        print(f"  {v:6d}  {' '.join(k)}")
    print("== the four difference classes (class: explained / breach, not sufficient / no breach)")
    table = {}
    for title, keep in (("the corpus's class: unit with a `submerged` water history", True),
                        ("side reading: the same differences on units never `submerged`", False)):
        print("  -- " + title)
        for cls in BREACH_CLASSES:
            c = Counter(r[2] for r in rows if r[1] == cls and ("submerged" in r[4]) == keep)
            tot = sum(c.values())
            share = c["explained"] / tot if tot else float("nan")
            table[(cls, keep)] = dict(c, total=tot)
            rest = ", ".join(f"{k} {v}" for k, v in sorted(c.items()) if k != "explained")
            print(f"  {cls:18s} total {tot:5d}: explained {c['explained']:5d} ({share:.1%})" + (
                f"; {rest}" if rest else ""))
    print("== by board / water history / set")
    by = Counter((r[1], r[3], r[4], r[0], r[2]) for r in rows)
    for k, v in sorted(by.items(), key=lambda kv: (kv[0][0], kv[0][1], -kv[1])):
        print(f"  {v:5d}  {k[0]:18s} {k[1][:14]:14s} {k[2]:16s} {k[3]:8s} {k[4]}")
    print("== unexplained, first 25")
    for r in [r for r in rows if r[2] != "explained"][:25]:
        print("  ", r)
    print("== other")
    for k, v in sorted(extra.items(), key=lambda kv: -kv[1]):
        print(f"  {v:6d}  {k}")
    if args.json:
        json.dump({"games": len(files), "games_with_breach": games_with, "n": dict(n),
                   "events": [[*k, v] for k, v in events.items()],
                   "classes": [[cls, "submerged" if keep else "never submerged", v]
                               for (cls, keep), v in table.items()],
                   "by": [[*k, v] for k, v in by.items()], "extra": dict(extra)},
                  open(args.json, "w"), indent=1)
    return 0


# ---------------------------------------------------------------------------
# buildings (building-state audit of a set with the building fields)
# ---------------------------------------------------------------------------

def buildings_audit(game: dict) -> dict:
    board = C.board_for(game["meta"]["board"])
    c = Counter()
    ev = Counter()
    basement = Counter()
    collapsed_seen: set = set()
    damaged_seen: set = set()
    for i, o in enumerate(game["obs"]):
        for e in o.get("bev", []):
            ev[e["kind"]] += 1
            if e["kind"] == "basement_roll":
                basement[e["detail"]] += 1
        if o.get("terminated") or o.get("truncated") or not o.get("units"):
            continue
        st = C.building_state(o, board)
        if st is None:
            c["observations without building state"] += 1
            continue
        c["observations"] += 1
        col = C.collapsed_hexes(o, board)
        collapsed_seen |= col
        damaged_seen |= {h for h, v in st.items() if h != "rubble" and board.has_building(*h)
                         and v["cf"] < board.building_cf(*h)}
        c["observations with a collapsed hex"] += bool(col)
        for u in o["units"]:
            if u.get("destroyed") or not board.in_bounds(u["x"], u["y"]):
                continue
            c["unit observations"] += 1
            h = (u["x"], u["y"])
            if not board.has_building(*h) or board.has_bridge(*h):
                continue
            c["unit observations on a building hex of the board file"] += 1
            old = C.level_tag(u, board)                 # the old corpus's reading (board file)
            new = C.level_tag(u, board, col)
            posture = "prone" if u.get("prone") else "standing"
            c[f"old {posture} {old} -> new {new}"] += 1
            if new != "on-rubble" and bool(u.get("in_building")) != (new in ("in-building", "in-basement",
                                                                             "in-building-upper")):
                c[f"in_building flag {u.get('in_building')} against tag {new}"] += 1
        au = C.active_unit(o)
        if au is not None and o.get("moves"):
            h = (au["x"], au["y"])
            if board.has_building(*h) and not board.has_bridge(*h):
                tag = C.level_tag(au, board, col)
                n_moves = len(o["moves"]["x"])
                posture = "prone" if au.get("prone") else "standing"
                c[f"decision {posture} {tag}: {'stay only' if n_moves == 1 else 'more than the stay'}"] += 1
    return {"c": c, "ev": ev, "basement": basement, "collapsed": len(collapsed_seen),
            "damaged": len(damaged_seen)}


def _bld_one(path_str: str):
    return path_str, buildings_audit(C.read_game(Path(path_str)))


def cmd_buildings(args) -> int:
    from concurrent.futures import ProcessPoolExecutor
    files = [str(f) for f in _game_files(args)]
    c, ev, basement = Counter(), Counter(), Counter()
    games = Counter()
    hexes = Counter()
    with ProcessPoolExecutor(6) as ex:
        for f, a in ex.map(_bld_one, files, chunksize=4):
            c += a["c"]
            ev += a["ev"]
            basement += a["basement"]
            games["games"] += 1
            games["games with a collapsed building hex"] += a["collapsed"] > 0
            games["games with a damaged building hex (CF below the board file's)"] += a["damaged"] > 0
            for k in ("skid_charge", "basement_collapse", "collapse", "wall", "basement_roll"):
                games[f"games with a {k} record"] += a["ev"][k] > 0
            hexes["collapsed hexes (game x hex)"] += a["collapsed"]
    for title, d in (("games", games), ("hexes", hexes), ("building events (roll log)", ev),
                     ("basement rolls by type", basement), ("observations / units / decisions", c)):
        print("== " + title)
        for k, v in sorted(d.items(), key=lambda kv: str(kv[0])):
            print(f"  {v:7d}  {k}")
    if args.json:
        json.dump({"games": dict(games), "hexes": dict(hexes), "events": dict(ev), "basement": dict(basement),
                   "counts": dict(c)}, open(args.json, "w"), indent=1)
    return 0


# ---------------------------------------------------------------------------
# ingest (stored record sets -> corpus games)
# ---------------------------------------------------------------------------

def cmd_ingest(args) -> int:
    src = Path(args.src)
    out = Path(args.out) if args.out else src / "games"
    head = src.name
    n = Counter()
    # skid/java: 36 dual games, no weapon fire, risky-move policy, unseeded dice
    for f in sorted((src / "skid" / "java").glob("*.pkl")):
        r = pickle.load(open(f, "rb"))
        meta = dict(set="skid", megamek=head, board=r["board"], rl_unit=r["unit"], opp_unit=r["unit"],
                    rl_start=list(r["starts"][0]), opp_start=list(r["starts"][1]), seed=r["seed"],
                    driver="dual, random legal moves, 0.8 preference for piloting-roll moves",
                    firing="none", forced_withdrawal=False, max_rounds=12)
        C.write_game(out / "skid" / (f.stem + ".json.gz"), meta, [C.slim_obs(o) for o, _a in r["steps"]])
        n["skid"] += 1
    # skid/probes: all-hex probes, pristine unit placed on every hex (one facing)
    for f in sorted((src / "skid" / "probes").glob("*.pkl")):
        p = pickle.load(open(f, "rb"))
        cfg = p.config
        meta = dict(set="probe", megamek=head, board=cfg.board, rl_unit=cfg.rl_unit,
                    opp_unit=cfg.opponent_unit[0], driver="position probes (unit placed on every hex)",
                    firing=cfg.firing_strategy, forced_withdrawal=bool(cfg.forced_withdrawal))
        C.write_game(out / "probe" / (f.stem + ".json.gz"), meta, [C.slim_obs(pr.raw_obs) for pr in p.probes])
        n["probe"] += 1
    # water/m2: water duels (DualGameTrace), weapon fire
    for f in sorted((src / "water" / "m2").glob("*.pkl")):
        t = pickle.load(open(f, "rb"))
        cfg = getattr(t, "config", None)
        if cfg is None:
            n["water skipped (no config)"] += 1
            continue
        meta = dict(set="water", megamek=head, board=cfg.board, rl_unit=cfg.rl_unit,
                    opp_unit=cfg.opponent_unit[0], driver="dual, scripted water duel",
                    firing=cfg.firing_strategy, forced_withdrawal=bool(cfg.forced_withdrawal))
        C.write_game(out / "water" / (f.stem + ".json.gz"), meta, [C.slim_obs(s.raw_obs) for s in t.steps])
        n["water"] += 1
    # ac10/java: UrbanMech dual games, outcome-parity script, units + firing reports only
    for f in sorted((src / "ac10" / "java").glob("*.jsonl")):
        if f.name.endswith("-phases.jsonl"):
            continue
        board = BOARDS["bf2" if f.name.startswith("bf2") else "woodland"]
        for line in open(f):
            r = json.loads(line)
            meta = dict(set="ac10", megamek=head, board=board, rl_unit=UNITS["urbie"], opp_unit=UNITS["urbie"],
                        rl_start=[8, 1], opp_start=[8, 16], seed=r["seed"],
                        driver="dual, outcome-parity engage script eps 0.2", firing="princess",
                        forced_withdrawal=False, max_rounds=40, outcome=r.get("outcome"))
            C.write_game(out / "ac10" / f"{f.stem}_{r['seed']}.json.gz", meta,
                         [C.slim_obs(o) for o in r["obs"]])
            n["ac10"] += 1
    print(dict(n))
    return 0


# ---------------------------------------------------------------------------
# compare (every comparator on every state of the corpus)
# ---------------------------------------------------------------------------

def _compare_one(path_str: str) -> tuple[str, dict, list]:
    game = C.read_game(Path(path_str))
    return path_str, game["meta"], C.compare_game(game)


def cmd_compare(args) -> int:
    from concurrent.futures import ProcessPoolExecutor
    root = Path(args.games)
    files = sorted(str(p) for p in root.rglob("*.json.gz"))
    if args.sets:
        files = [f for f in files if Path(f).parent.name in args.sets.split(",")]
    t0 = time.time()
    results = []
    with ProcessPoolExecutor(args.jobs) as ex:
        for k, (f, meta, recs) in enumerate(ex.map(_compare_one, files, chunksize=4)):
            rel = str(Path(f).relative_to(root))
            for r in recs:
                r["game"], r["set"], r["board"] = rel, meta["set"], meta["board"]
            results += recs
            if (k + 1) % 100 == 0:
                print(f"{k + 1}/{len(files)} games, {len(results)} states, {time.time() - t0:.0f}s", flush=True)
    with open(args.out, "wb") as f:
        pickle.dump(results, f)
    print(f"{len(files)} games, {len(results)} states -> {args.out} ({time.time() - t0:.0f}s)")
    return 0


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------

def _primary(tags) -> str:
    return " ".join(tags)


def summarize(results: list[dict]) -> dict:
    """Composition, comparator totals and the residual-class table."""
    comp = Counter()
    totals = defaultdict(Counter)
    cls = Counter()
    cls_states = defaultdict(set)
    cls_ex = {}
    for r in results:
        board = C.board_for(r["board"])
        kind, res = r["kind"], r.get("res") or {}
        bt = r["board"].split("/")[-1]
        if "skip" in res:
            totals[kind]["skipped: " + res["skip"]] += 1
            continue
        t = totals[kind]
        t["states"] += 1
        if kind == "move":
            comp[("move", bt, _primary(r["tags"]))] += 1
            for k in ("n_java", "n_sim", "n_shared", "n_java_xyf", "n_sim_xyf", "n_path"):
                t[k] += res[k]
            for k in ("sim_only", "java_only", "sim_only_xyf", "java_only_xyf", "prob_diff", "path_diff", "back_diff"):
                t[k] += len(res[k])
                t["states with " + k] += bool(res[k])
            t["states exact (variants)"] += not (res["sim_only"] or res["java_only"])
            t["states exact (mask)"] += not (res["sim_only_xyf"] or res["java_only_xyf"])
        elif kind == "fire":
            comp[("fire", bt, "A " + " ".join(r["tags"][:2]) + " -> T " + " ".join(r["ttags"][:2]))] += 1
            for k in ("n_weapons", "n_to_hit", "n_java_out", "n_no_los", "java_cover"):
                t[k] += res[k]
            for k in ("sim_only", "java_only", "los", "to_hit", "cover"):
                t[k] += len(res[k])
                t["states with " + k] += bool(res[k])
            p = r.get("plan") or {}
            if "skip" in p:
                totals["plan"]["skipped: " + p["skip"]] += 1
            elif p:
                totals["plan"]["states"] += 1
                totals["plan"]["plan differs"] += bool(p["plan"])
                totals["plan"]["order differs"] += bool(p["order"])
                totals["plan"]["inputs differ"] += len(p["inputs"])
        else:
            t["units"] += res["n"]
            t["diffs"] += len(res["diff"])
        for key, n in C.classes(r, board).items():
            key = (kind,) + key
            cls[key] += n
            cls_states[key].add((r["game"], r["i"]))
            cls_ex.setdefault(key, (r["game"], r["i"], r.get("unit"), " ".join(r.get("tags", ()))))
    return {"composition": comp, "totals": {k: dict(v) for k, v in totals.items()},
            "classes": {k: (n, len(cls_states[k]), cls_ex[k]) for k, n in cls.items()}}


def cmd_report(args) -> int:
    results = pickle.load(open(args.results, "rb"))
    s = summarize(results)
    print("== comparator totals")
    for kind, t in s["totals"].items():
        print(f"  {kind}: " + ", ".join(f"{k} {v}" for k, v in t.items()))
    print("== composition (states by kind / board / state class)")
    for k, n in sorted(s["composition"].items(), key=lambda kv: (kv[0][0], kv[0][1], -kv[1])):
        if n >= args.min_comp:
            print(f"  {n:6d}  {k[0]:4s} {k[1][:22]:22s} {k[2]}")
    print("== residual classes (count, states, class, example)")
    order = {"mask": 0, "mode": 1, "fireability": 2, "los": 3, "to-hit": 4, "cover": 5}
    for k, (n, ns, ex) in sorted(s["classes"].items(),
                                 key=lambda kv: (kv[0][0], order.get(kv[0][2], 9), kv[0][1], -kv[1][0])):
        print(f"  {n:7d} in {ns:5d}  {k[0]:4s} {k[1]:9s} {k[2]:10s} {k[3]}\n{'':24s}e.g. {ex}")
    print("== states by set / board / unit, and by state-class flag")
    by = defaultdict(Counter)
    for r in results:
        if "skip" in (r.get("res") or {}) or r["kind"] == "unit":
            continue
        k = r["kind"]
        by[k + " set"][r["set"]] += 1
        by[k + " board"][r["board"].split("/")[-1]] += 1
        by[k + " unit"][r.get("unit")] += 1
        for t in r["tags"]:
            by[k + " flag"][t] += 1
        if k == "fire":
            for t in r["ttags"]:
                by["fire target flag"][t] += 1
            by["fire flag"]["(Java: no line of sight)"] += r["res"]["n_no_los"] > 0
            by["fire flag"]["(divided line)"] += bool(r.get("divided"))
    for name in sorted(by):
        print(f"  {name}: " + ", ".join(f"{k} {v}" for k, v in sorted(by[name].items(), key=lambda kv: -kv[1])))
    print("== mechanisms (count, states with it, example)")
    mech = Counter()
    mech_states = defaultdict(set)
    mech_ex = {}
    for r in results:
        if "skip" in (r.get("res") or {}):
            continue
        for key, n in C.classes(r, C.board_for(r["board"])).items():
            m = C.mechanism_of(C.class_key(r["kind"], key)) or "(none)"
            mech[m] += n
            mech_states[m].add((r["kind"], r["game"], r["i"]))
            mech_ex.setdefault(m, (r["game"], r["i"], r.get("unit")))
    names = {mid: name for mid, name, _a in C.MECHANISMS}
    for m, n in sorted(mech.items(), key=lambda kv: -kv[1]):
        print(f"  {n:8d} in {len(mech_states[m]):6d}  {m:20s} {names.get(m, '')}\n{'':24s}e.g. {mech_ex[m]}")
    if args.json:
        json.dump({"totals": s["totals"],
                   "composition": [[*k, n] for k, n in s["composition"].items()],
                   "classes": [[*k, *v] for k, v in s["classes"].items()]}, open(args.json, "w"), indent=1)
    return 0


# ---------------------------------------------------------------------------
# slice (the checked-in fixture)
# ---------------------------------------------------------------------------

def cmd_slice(args) -> int:
    """Stratified sample of the corpus: per stratum (board, unit, state class)
    ``--per-stratum`` states, a state with a residual first; every residual
    class at least ``--per-class`` states; unit states with a difference up to
    ``--per-class`` per class."""
    results = pickle.load(open(args.results, "rb"))
    root = Path(args.games)
    rng = random.Random(0)
    by_stratum = defaultdict(list)
    by_class = defaultdict(list)
    for r in results:
        res = r.get("res") or {}
        if "skip" in res:
            continue
        board = C.board_for(r["board"])
        cl = C.classes(r, board)
        key = (r["kind"], r["game"], r["i"])
        if r["kind"] == "move":
            stratum = ("move", r["board"], r["unit"], r["tags"])
        elif r["kind"] == "fire":
            stratum = ("fire", r["board"], r["unit"], r["tags"][:2] + (C._state_special(r["tags"]),),
                       r["ttags"][:2] + (C._state_special(r["ttags"]),), res["n_no_los"] > 0)
        else:
            stratum = None
        if stratum is not None:
            by_stratum[stratum].append((bool(cl), key, r))
        for c in cl:
            if c[1] in ("path",):
                continue        # value classes that nearly every state has
            by_class[(r["kind"],) + c].append((key, r))
    chosen: dict[tuple, dict] = {}
    for stratum in sorted(by_stratum, key=str):
        items = sorted(by_stratum[stratum], key=lambda t: t[1])
        rng.shuffle(items)
        with_res = [t for t in items if t[0]]
        without = [t for t in items if not t[0]]
        per = args.per_stratum if stratum[0] == "move" else args.per_stratum_fire
        pick = (with_res[:max(1, per // 2)] + without)[:per] if with_res else without[:per]
        for _has, key, r in pick:
            chosen[key] = r
    for c in sorted(by_class, key=str):
        items = sorted(by_class[c], key=lambda t: t[0])
        rng.shuffle(items)
        have = sum(1 for key, _r in items if key in chosen)
        for key, r in items:
            if have >= args.per_class:
                break
            if key not in chosen:
                chosen[key] = r
                have += 1
    games: dict[str, dict] = {}
    wets: dict[str, list] = {}
    states = []
    for key in sorted(chosen):
        kind, rel, i = key
        r = chosen[key]
        if rel not in games:
            games[rel] = C.read_game(root / rel)
            wets[rel] = C.water_history(games[rel], C.board_for(games[rel]["meta"]["board"]))
        states.append(C.fixture_state(kind, rel, games[rel], i,
                                      wets[rel][i] if kind == "unit" else r.get("wet", ())))
    sets = sorted({s["g"].split("/")[0] for s in states})
    meta = {"megamek": root.parent.name, "sets": sets,
            "built_by": "tools/validation/java_corpus.py slice",
            "per_stratum": args.per_stratum, "per_stratum_fire": args.per_stratum_fire,
            "per_class": args.per_class,
            "n": dict(Counter(s["k"] for s in states)),
            "game_meta": {rel: {k: g["meta"].get(k) for k in ("set", "driver", "firing", "forced_withdrawal",
                                                              "rl_unit", "opp_unit", "seed")}
                          for rel, g in games.items()}}
    import gzip
    out = Path(args.out)
    with gzip.open(out, "wt", compresslevel=9) as f:
        json.dump({"meta": meta, "states": states}, f, separators=(",", ":"))
    print(f"{len(states)} states {meta['n']} from {len(games)} games -> {out} "
          f"({out.stat().st_size / 1e6:.2f} MB)")
    return 0


# ---------------------------------------------------------------------------
# slice-breach (tests/data/java_corpus_breach_states.json.gz)
# ---------------------------------------------------------------------------

def cmd_slice_breach(args) -> int:
    """The hull-breach slice (docs/experiments/2026-11-29-hull-breach.md):
    every fire state whose attacker Java shows with a breached location at
    the volley, and every unit state with a breached unit whose content
    (units without position) is not in the slice yet.  No sampling: the
    choice does not look at what the sim makes of a state."""
    import gzip
    import hashlib
    root = Path(args.games)
    files = sorted(p for p in root.rglob("*.json.gz")
                   if not args.sets or p.parent.name in args.sets.split(","))
    states, games, seen = [], {}, set()
    n = Counter()
    for p in files:
        rel = str(p.relative_to(root))
        game = C.read_game(p)
        board = C.board_for(game["meta"]["board"])
        wet = C.water_history(game, board)
        picked = False
        for i, pre, fr in C.fire_states(game):
            if -1 in fr["rl_entity"].get("exposure", ()):
                states.append(C.fixture_state("fire", rel, game, i,
                                              wet[i].get(fr["rl_entity"]["owner"], ())))
                n["fire"] += 1
                picked = True
        for i, o in enumerate(game["obs"]):
            if o.get("terminated") or o.get("truncated") or not o.get("units"):
                continue
            if not any(C.breached_locations(u) and not u.get("destroyed") for u in o["units"]):
                continue
            st = C.fixture_state("unit", rel, game, i, wet[i])
            sig = hashlib.sha1(json.dumps(
                [[{k: v for k, v in u.items() if k not in ("x", "y", "facing", "mp_used", "delta_distance")}
                  for u in st["units"]], st["wet"]], sort_keys=True).encode()).hexdigest()
            if sig in seen:
                n["unit states with the same content"] += 1
                continue
            seen.add(sig)
            states.append(st)
            n["unit"] += 1
            picked = True
        if picked:
            games[rel] = {k: game["meta"].get(k) for k in ("set", "driver", "firing", "forced_withdrawal",
                                                           "rl_unit", "opp_unit", "seed")}
    meta = {"megamek": root.parent.name, "sets": sorted({s["g"].split("/")[0] for s in states}),
            "built_by": "tools/validation/java_corpus.py slice-breach",
            "n": dict(Counter(s["k"] for s in states)), "game_meta": games}
    out = Path(args.out)
    with gzip.open(out, "wt", compresslevel=9) as f:
        json.dump({"meta": meta, "states": states}, f, separators=(",", ":"))
    print(f"{len(states)} states {meta['n']} from {len(games)} of {len(files)} games -> {out} "
          f"({out.stat().st_size / 1e6:.2f} MB); {dict(n)}")
    return 0


# ---------------------------------------------------------------------------
# slice-buildings (tests/data/java_corpus_building_states.json.gz)
# ---------------------------------------------------------------------------

def cmd_slice_buildings(args) -> int:
    """The building-state slice (T-016): every move state of the corpus whose
    record carries Java's building state (``bld``, megamek
    ``rl-building-fields``) and whose residual classes change when the
    comparator reads it (``corpus.board_with_buildings``) instead of the board
    file. Both comparisons are pinned (tests/test_java_corpus_buildings.py)."""
    import gzip
    root = Path(args.games)
    files = sorted(p for p in root.rglob("*.json.gz")
                   if not args.sets or p.parent.name in args.sets.split(","))
    states, games = [], {}
    n = Counter()

    def residual(o, board, plain):
        if plain:
            o = dict(o, bld=None)
        rec = C.move_record(o, board, 0)
        res = rec.get("res") or {}
        return None if "skip" in res else C.classes(rec, board)

    for p in files:
        rel = str(p.relative_to(root))
        game = C.read_game(p)
        board = C.board_for(game["meta"]["board"])
        for i, o in enumerate(game["obs"]):
            if (o.get("terminated") or o.get("truncated") or not o.get("units")
                    or not o.get("moves") or not o.get("bld")):
                continue
            n["move states with building state"] += 1
            if residual(o, board, False) == residual(o, board, True):
                continue
            states.append(C.fixture_state("move", rel, game, i))
            games[rel] = {k: game["meta"].get(k) for k in ("set", "driver", "firing", "forced_withdrawal",
                                                           "rl_unit", "opp_unit", "seed")}
    n["kept"] = len(states)
    meta = {"megamek": root.parent.name, "sets": sorted({s["g"].split("/")[0] for s in states}),
            "built_by": "tools/validation/java_corpus.py slice-buildings", "n": dict(n),
            "game_meta": games}
    out = Path(args.out)
    with gzip.open(out, "wt", compresslevel=9) as f:
        json.dump({"meta": meta, "states": states}, f, separators=(",", ":"))
    print(f"{len(states)} states from {len(games)} of {len(files)} games -> {out} "
          f"({out.stat().st_size / 1e6:.2f} MB); {dict(n)}")
    return 0


# ---------------------------------------------------------------------------
# breach-episodes (tests/data/breach_episodes.json.gz)
# ---------------------------------------------------------------------------

def cmd_breach_episodes(args) -> int:
    """Falls and water entries of the raw observations as replayable episodes
    (``tests/sim_validation/breach_replay.py``): every one the extraction
    rule takes, none chosen by what the sim makes of it."""
    import gzip
    from tests.sim_validation import breach_replay as BR
    root = Path(args.raw)
    files = sorted(p for p in root.rglob("*.json.gz")
                   if not args.sets or p.parent.name in args.sets.split(","))
    episodes, skipped, per_game = [], Counter(), {}
    for p in files:
        rel = str(p.relative_to(root))
        with gzip.open(p, "rt") as f:
            game = json.load(f)
        eps, sk = BR.extract_episodes(game, rel)
        episodes += eps
        skipped.update(sk)
        if eps:
            per_game[rel] = {k: game["meta"].get(k) for k in ("set", "driver", "firing", "forced_withdrawal",
                                                              "rl_unit", "opp_unit", "seed")}
    kinds = Counter()
    for ep in episodes:
        for k, r in ep["recs"]:
            kinds[k if k not in ("breaches", "psrs") else
                  (f"{k}:{r['kind']}:{r['cause']}" if k == "breaches" else
                   f"psrs:{'pass' if r['passed'] else 'fail'}")] += 1
    meta = {"megamek": root.parent.name, "sets": sorted({e["g"].split("/")[0] for e in episodes}),
            "built_by": "tools/validation/java_corpus.py breach-episodes",
            "episodes": len(episodes), "records": dict(sorted(kinds.items())),
            "skipped": dict(sorted(skipped.items())), "game_meta": per_game}
    out = Path(args.out)
    with gzip.open(out, "wt", compresslevel=9) as f:
        json.dump({"meta": meta, "episodes": episodes}, f, separators=(",", ":"))
    print(f"{len(episodes)} episodes from {len(per_game)} of {len(files)} games -> {out} "
          f"({out.stat().st_size / 1e6:.2f} MB)")
    print("records:", dict(sorted(kinds.items())))
    print("skipped:", dict(sorted(skipped.items(), key=lambda kv: -kv[1])))
    return 0


# ---------------------------------------------------------------------------
# pin (the per-state record of the fixture: tests/data/java_corpus_expected.json)
# ---------------------------------------------------------------------------

def _pin_one(st: dict) -> tuple[str, dict]:
    return C.state_id(st), C.summarize_state(st)


def cmd_pin(args) -> int:
    """Record what every comparator gives on every fixture state.  Run from a
    clean commit after an intended sim change; the mechanism totals in
    tests/test_java_corpus.py are edited by hand in the same commit."""
    from concurrent.futures import ProcessPoolExecutor
    fx = C.load_fixture(Path(args.fixture))
    with ProcessPoolExecutor(args.jobs) as ex:
        states = dict(ex.map(_pin_one, fx["states"], chunksize=8))
    skips = Counter(rec["skip"] for rec in states.values() if "skip" in rec)
    classes = Counter()
    for rec in states.values():
        for k, n in rec.get("residual", {}).items():
            classes[k] += n
    out = {"states": states, "skips": dict(skips), "totals": C.expected_totals(states)}
    Path(args.out).write_text(json.dumps(out, indent=0, sort_keys=True) + "\n")
    print(f"{len(states)} states -> {args.out}; totals {out['totals']}; skips {dict(skips)}")
    for k, n in sorted(classes.items()):
        print(f"  {n:6d}  {k}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("collect")
    p.add_argument("--megamek-dir", default=str(REPO.parent / "megamek"))
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--lane", type=int, default=0)
    p.add_argument("--lanes", type=int, default=1)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--out", default="")
    p.add_argument("--cells", default="topup", choices=("topup", "ac10", "skid", "water"),
                   help="topup: the 132-games-per-board mixed-policy cells; ac10: the UrbanMech "
                        "BattleForce 2 engage-script cell; skid: the stored skid set's games")
    p.add_argument("--boards", default="", help="comma-separated board tags (bf2,downtown,...)")
    p.add_argument("--set", default="", help="name of the set directory (default: the cell kind)")
    p.add_argument("--seeds", type=int, default=0, help="ac10: number of seeds (default 160)")
    p.add_argument("--raw", default="", help="also keep the full observations under this directory")
    p.set_defaults(fn=cmd_collect)
    p = sub.add_parser("probe")
    p.add_argument("--megamek-dir", default=str(REPO.parent / "megamek"))
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--kind", required=True, choices=("allhex", "inside"))
    p.add_argument("--units", default="locust,urbie")
    p.add_argument("--board", default="downtown", choices=("downtown", "bf2"),
                   help="allhex: the board (files <Unit>_Downtown / <Unit>_2)")
    p.add_argument("--out", default="")
    p.add_argument("--jobs", type=int, default=2)
    p.set_defaults(fn=cmd_probe)
    for name, fn in (("breach", cmd_breach), ("buildings", cmd_buildings)):
        p = sub.add_parser(name)
        p.add_argument("--games", required=True)
        p.add_argument("--sets", default="")
        p.add_argument("--results", default="", help="results of `compare` on the same games")
        p.add_argument("--json", default="")
        p.add_argument("--match", default="", help="regular expression on the game file name")
        p.add_argument("--no-bins", action="store_true",
                       help="breach: the emulation as pre-registered (breached ammunition bins still feed)")
        p.set_defaults(fn=fn)
    p = sub.add_parser("ingest")
    p.add_argument("--src", required=True)
    p.add_argument("--out", default="")
    p.set_defaults(fn=cmd_ingest)
    p = sub.add_parser("compare")
    p.add_argument("--games", required=True)
    p.add_argument("--sets", default="")
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_compare)
    p = sub.add_parser("report")
    p.add_argument("results")
    p.add_argument("--min-comp", type=int, default=1)
    p.add_argument("--json", default="")
    p.set_defaults(fn=cmd_report)
    p = sub.add_parser("slice")
    p.add_argument("results")
    p.add_argument("--games", required=True)
    p.add_argument("--out", default=str(C.FIXTURE))
    p.add_argument("--per-stratum", type=int, default=1)
    p.add_argument("--per-stratum-fire", type=int, default=1)
    p.add_argument("--per-class", type=int, default=2)
    p.set_defaults(fn=cmd_slice)
    p = sub.add_parser("breach-episodes")
    p.add_argument("--raw", required=True)
    p.add_argument("--sets", default="ac10,topup,skid")
    p.add_argument("--out", default=str(REPO / "tests" / "data" / "breach_episodes.json.gz"))
    p.set_defaults(fn=cmd_breach_episodes)
    p = sub.add_parser("slice-breach")
    p.add_argument("--games", required=True)
    p.add_argument("--sets", default="ac10,topup,skid")
    p.add_argument("--out", default=str(C.BREACH_FIXTURE))
    p.set_defaults(fn=cmd_slice_breach)
    p = sub.add_parser("slice-buildings")
    p.add_argument("--games", required=True)
    p.add_argument("--sets", default="topup,skid")
    p.add_argument("--out", default=str(C.BUILDING_FIXTURE))
    p.set_defaults(fn=cmd_slice_buildings)
    p = sub.add_parser("pin")
    p.add_argument("--fixture", default=str(C.FIXTURE))
    p.add_argument("--out", default=str(C.FIXTURE.with_name("java_corpus_expected.json")))
    p.add_argument("--jobs", type=int, default=6)
    p.set_defaults(fn=cmd_pin)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    # A workstation job: waits for room in the memory budget, runs capped (megamek_gym/workstation.py).
    from megamek_gym import workstation
    workstation.ensure_job("tool", default_workers=6, base_gb=2, per_worker_gb=0.6)
    sys.exit(main())
