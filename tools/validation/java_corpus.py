"""Java state corpus: collect, convert, compare, slice.

    java_corpus.py ingest  [--src runs/java_corpus/<hash>] [--out .../games]
    java_corpus.py collect --megamek-dir ../megamek --port 38000 --lane 0 --lanes 4
    java_corpus.py compare [--games DIR] [--jobs N] --out results.pkl
    java_corpus.py report  results.pkl
    java_corpus.py slice   results.pkl --out tests/data/java_corpus_states.json.gz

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


def default_root(megamek_dir: Path) -> Path:
    main = Path("/home/jhyde/projects/megamek-gym")
    base = main if main.is_dir() else REPO
    return base / "runs" / "java_corpus" / megamek_head(megamek_dir)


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


def cmd_collect(args) -> int:
    import outcome_parity as op
    megamek_dir = Path(args.megamek_dir).resolve()
    head = megamek_head(megamek_dir)
    out = Path(args.out) if args.out else default_root(megamek_dir) / "games" / "topup"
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

    op.policy_move = mixed_policy

    class Lane(op.JavaLane):
        obs_log: list = []

        def _read(self):
            o = super()._read()
            self.obs_log.append(C.slim_obs(o))
            return o

    cells = build_cells()[args.lane::args.lanes]
    if args.limit:
        cells = cells[:args.limit]
    t0 = time.time()
    n_done = 0
    for cell in cells:
        todo = [s for s in cell["seeds"] if not (out / f"{cell['tag']}_{s}.json.gz").exists()]
        if not todo:
            continue
        lane_cell = {"arm": "dual", "rl_unit": cell["rl_unit"], "opp_unit": cell["opp_unit"],
                     "board": cell["board"], "rl_start": cell["rl_start"], "opp_start": cell["opp_start"],
                     "max_rounds": MAX_ROUNDS, "epsilon": 0.2, "standoff": None,
                     "java_forced_withdrawal": False}
        lane = Lane(lane_cell, str(megamek_dir), args.port)
        for s in todo:
            for attempt in range(3):
                lane.obs_log = []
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
            meta = dict(set="topup", megamek=head, board=cell["board"], rl_unit=cell["rl_unit"],
                        opp_unit=cell["opp_unit"], rl_start=cell["rl_start"], opp_start=cell["opp_start"],
                        seed=s, driver=f"dual, outcome-parity engage script eps 0.2 mixed with "
                                       f"{RANDOM_SHARE} random legal moves ({RISKY_SHARE} of them piloting-roll moves)",
                        firing="princess (PrincessFireProxy, both units)", forced_withdrawal=False,
                        auto_wake_pilot=True, rng_seed=None, max_rounds=MAX_ROUNDS,
                        outcome=rec.get("outcome"), rounds=rec.get("rounds"))
            C.write_game(out / f"{cell['tag']}_{s}.json.gz", meta, lane.obs_log)
            n_done += 1
            print(f"{cell['tag']} seed {s}: {rec.get('outcome')} r{rec.get('rounds')} "
                  f"{len(lane.obs_log)} obs  [{n_done} games, {time.time() - t0:.0f}s]", flush=True)
        lane.close()
    print(f"lane {args.lane} done: {n_done} games in {time.time() - t0:.0f}s", flush=True)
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
    p.set_defaults(fn=cmd_collect)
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
    p = sub.add_parser("pin")
    p.add_argument("--fixture", default=str(C.FIXTURE))
    p.add_argument("--out", default=str(C.FIXTURE.with_name("java_corpus_expected.json")))
    p.add_argument("--jobs", type=int, default=6)
    p.set_defaults(fn=cmd_pin)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
