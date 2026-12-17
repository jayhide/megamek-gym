"""Java's verdict on the RL list's sim-only moves (M-superset, M-bridge-entry, M-deck).

    path_legality.py census  --games runs/java_corpus/<hash>/games ... --out census.pkl
    path_legality.py build   census.pkl ... --out DIR [--search keys.json] [--rubble found.json]
    path_legality.py run     DIR --megamek-dir <megamek checkout on branch rl-path-judge>
    path_legality.py rubble  DIR --megamek-dir ... --out found.json   (collapsed buildings, ce1c938d5f Downtown)
    path_legality.py analyze DIR ... --dump rows.pkl
    path_legality.py fixture rows.pkl --out tests/data/rl_list_legality.json.gz

For every sim-only variant of the RL legal-move list in the three mechanisms of
the Java state corpus (``tests/sim_validation/corpus.py`` ``MECHANISMS``), the
exact path the sim would execute (its hexes, backward mask and final facing,
turned into MoveSteps: the fewest turns before each hex step, the final turns
at the end, GET_UP first for a prone start) is judged by Java's own rules
engine: ``megamek.client.bot.rl.RLPathJudge`` (megamek branch
``rl-path-judge``) rebuilds the recorded state in a ``Game``, builds the
MovePath with ``MovePath.addStep`` and reports ``MovePath.isMoveLegal()``
(MovePath.java:1377) and the server's rule (the path recompiled with
``compile(game, entity, false)``, MovePathHandler.java:378; processing stops at
the first ``MOVE_ILLEGAL`` step, MovePathHandler.java:1513), with the MP, end
state, hexes moved and the bridge's success probability
(``SharedUtility.getPSRList``).

Controls, every state:
* state fidelity: the bridge's own enumerator (copied into the judge) run on the
  rebuilt state must give Java's recorded list exactly (variants, probability,
  path, backward mask), and walk / run MP must be Java's;
* Java-path control: every ground move of Java's recorded list, rebuilt into
  steps the same way, must be legal with Java's MP, hexes, end state and
  probability (the step reconstruction is Java's);
* seeded-illegal controls: a judged path with turns past run MP; a Java path
  into water within walk MP made a run there by turn pairs in the start hex; a
  step into the enemy's hex within walk MP — Java must refuse each.
For the states with an illegal sim path, ``search`` (in the judge) lists every
ground end state (hex, facing, MP, hexes) any legal step sequence reaches.

Entry: the former backlog (U5 row and the rows it names, in git history before 2026-12-14; docs/TODO.md T-109); status row in
docs/sim-status.md.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import pickle
import re
import subprocess
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO)]

from megamek_gym.java_process import DEFAULT_JVM_POOL  # noqa: E402
from megamek_gym.sim.movement import enumerate_moves  # noqa: E402
from tests.sim_validation import corpus as C  # noqa: E402

FIXTURE = REPO / "tests" / "data" / "rl_list_legality.json.gz"
CORPUS_ROOT = C.main_checkout(REPO) / "runs" / "java_corpus"


def classpath(megamek_dir: Path) -> str:
    """The runtime classpath of the megamek checkout: its own ``rl_classpath.txt``,
    or the main checkout's with the build directories replaced by this one's."""
    own = megamek_dir / "megamek" / "rl_classpath.txt"
    if own.exists():
        return own.read_text().strip()
    main = REPO.parent / "megamek"
    if not (main / "megamek" / "rl_classpath.txt").exists():
        main = C.main_checkout(REPO).parent / "megamek"
    cp = (main / "megamek" / "rl_classpath.txt").read_text().strip()
    return cp.replace(str(main / "megamek" / "build"), str(megamek_dir / "megamek" / "build"))

#CENSUS
WANT = ("M-superset", "M-bridge-entry", "M-deck")


def variant_class(res, tags, board, v, lab, path):
    """move_classes' class of one sim-only variant (same logic, per variant)."""
    special = C._state_special(tags)
    start_terrain = tags[1]
    posture = tags[0]
    so_xyf, so_end = set(res["sim_only_xyf"]), set(res["sim_only_end"])
    level = "mask" if v[:3] in so_xyf else ("mode" if v[:4] in so_end else "variant")
    cause = res.get("cause", {})
    tag = f" [{cause[('S', v)]}]" if ("S", v) in cause else ""
    if special == "on-roof" and v[3]:
        cls = "state on-roof, jump" + tag
    elif special:
        cls = f"state {special}"
    elif level == "variant":
        cls = "other (MP, hexes) at a shared end state"
    else:
        where = C._where(board, v, path)
        start = start_terrain if start_terrain not in C._DRY else "dry"
        verdict = lab.replace("variant ", "").replace("end state ", "")
        cls = f"{posture} on {start}, {C._mode(v, res['mp'])} via/to {where}; Java: {verdict}" + tag
    return level, cls


def one(path_str):
    game = C.read_game(Path(path_str))
    board = C.board_for(game["meta"]["board"])
    out = []
    mech_states = Counter()
    n_states = 0
    for i, o in C.move_states(game):
        box = {}

        def enum(me, b, en):
            box["me"], box["en"] = me, en
            box["moves"] = enumerate_moves(me, b, en)
            return box["moves"]

        res = C.compare_moves(o, board, enumerate_fn=enum)
        if "skip" in res:
            continue
        n_states += 1
        ju = C.active_unit(o)
        tags = C.unit_tags(ju, board, C.collapsed_hexes(o, board))
        # cross-check with move_classes
        ref = C.move_classes({"res": res, "tags": tags}, board)
        mine = Counter()
        by_v = {}
        for m in box["moves"]:
            by_v.setdefault(C.sim_variant(m), []).append(m)
        seen_mech = set()
        for v, lab, path in res["sim_only"]:
            level, cls = variant_class(res, tags, board, v, lab, path)
            mine[("sim-only", level, cls)] += 1
            mech = C.mechanism_of(C.class_key("move", ("sim-only", level, cls)))
            if mech in WANT:
                seen_mech.add(mech)
                out.append(dict(game=path_str, i=i, board=game["meta"]["board"], mech=mech, level=level,
                                cls=cls, v=v, lab=lab, moves=by_v[v], tags=tags))
        refs = Counter({k: n for k, n in ref.items() if k[0] == "sim-only"})
        assert refs == mine, (path_str, i, refs, mine)
        for m in seen_mech:
            mech_states[(game["meta"]["board"], m)] += 1
    return path_str, out, mech_states, n_states, game["meta"]["board"]



def census(args):
    outp, jobs = args.out, args.jobs
    files = sorted(str(p) for root in args.games for p in Path(root).rglob("*.json.gz"))
    allv, ms, ns = [], Counter(), Counter()
    with ProcessPoolExecutor(jobs) as ex:
        for f, out, mstates, n, b in ex.map(one, files, chunksize=2):
            allv += out
            ms += mstates
            ns[b] += n
    pickle.dump(allv, open(outp, "wb"))
    print("move states per board:", dict(ns))
    for k, v in sorted(ms.items()):
        print(f"{v:6d} states  {k}")
    c = Counter((r["board"].split("/")[-1], r["mech"], r["level"]) for r in allv)
    for k, v in sorted(c.items()):
        print(f"{v:6d} variants {k}")
    keys = {(r["game"], r["i"], r["mech"], r["v"][:3]) for r in allv}
    c2 = Counter((g.split("/")[-2], m) for g, i, m, _ in keys)
    print("(hex, facing) per set/mech:", dict(c2))



#DRIVER


UNIT_KEYS = ("id", "owner", "chassis", "model", "x", "y", "facing", "elevation", "prone", "heat",
             "piloting", "gunnery", "shutdown", "destroyed", "armor", "crit_state", "jj_out",
             "mp_walk", "mp_run", "mp_jump")


def turns(cur, target):
    diff = (target - cur) % 6
    if diff == 0:
        return [], []
    if diff <= 2:
        return ["TURN_RIGHT"] * diff, None
    if diff >= 4:
        return ["TURN_LEFT"] * (6 - diff), None
    return ["TURN_RIGHT"] * 3, ["TURN_LEFT"] * 3


def java_steps(board, sx, sy, sf, prone, path, bmask, final_facing, left180=False):
    """The MoveStep list of a ground path given as hexes + backward mask + final
    facing: a turn (the fewest, before each hex step) to the step's facing, the
    step, then the turns to the final facing; GET_UP first for a prone start.
    *left180*: a 180-degree turn goes left instead of right."""
    steps = ["GET_UP"] if prone else []
    nb = board.neighbor_table
    px, py, pf = sx, sy, sf
    for k, (hx, hy) in enumerate(path):
        d = next((d for d in range(6) if nb[px][py][d] == (hx, hy)), None)
        if d is None:
            raise ValueError(f"not adjacent: {(px, py)} -> {(hx, hy)}")
        bwd = bool(bmask >> k & 1)
        f = (d + 3) % 6 if bwd else d
        t, alt = turns(pf, f)
        steps += (alt if (alt and left180) else t)
        steps.append("BACKWARDS" if bwd else "FORWARDS")
        px, py, pf = hx, hy, f
    t, alt = turns(pf, final_facing)
    steps += (alt if (alt and left180) else t)
    return steps


def has180(board, sx, sy, sf, path, bmask, final_facing):
    return java_steps(board, sx, sy, sf, False, path, bmask, final_facing) != \
        java_steps(board, sx, sy, sf, False, path, bmask, final_facing, left180=True)


def step_mps(board, sx, sy, sf, path, bmask):
    """MP used after each hex step (standing start; the sim's cost table)."""
    nb, cost = board.neighbor_table, board.mp_cost_table
    px, py, pf, mp, out = sx, sy, sf, 0, []
    for k, (hx, hy) in enumerate(path):
        d = next(d for d in range(6) if nb[px][py][d] == (hx, hy))
        f = (d + 3) % 6 if bmask >> k & 1 else d
        mp += min((f - pf) % 6, (pf - f) % 6) + cost[px][py][d]
        out.append(mp)
        px, py, pf = hx, hy, f
    return out


def controls(board, o, ju, rs, sx, sy, sf, prone):
    """Seeded-illegal controls (Java must reject each): C1 a judged sim path with
    turns added past run MP; C2 a Java legal path into water within walk MP made a
    run there by turn pairs in the start hex; C3 a Java legal path's prefix plus a
    step into the enemy's hex."""
    out = []
    walk, run = ju["mp_walk"], ju["mp_run"]
    for r in rs[:3]:
        m = r["moves"][0]
        st = java_steps(board, sx, sy, sf, prone, m["path"], m.get("backward_mask", 0), m["facing"])
        extra = run - m["mp_used"] + 1
        st = st + [("TURN_RIGHT", "TURN_LEFT")[i % 2] for i in range(max(1, extra))]
        out.append({"id": "ctl|overrun|" + "/".join(map(str, r["v"])), "steps": st})
    jm = o["moves"]
    # (an enemy under a bridge deck or inside a building does not block the deck / roof:
    # Compute.isEnemyIn compares elevations, so no control there)
    enemy = [(u["x"], u["y"]) for u in o["units"] if u["id"] != ju["id"] and not u.get("destroyed")
             and u["x"] >= 0 and not board.has_bridge(u["x"], u["y"]) and not board.has_building(u["x"], u["y"])]
    n_water = n_enemy = 0
    for k in range(len(jm["x"])):
        if jm["j"][k] or str(k) in jm.get("st", {}) or prone:
            continue
        flat = jm["path"][k]
        hexes = list(zip(flat[0::2], flat[1::2]))
        if not hexes:
            continue
        bm = jm["bm"][k]
        try:
            mps = step_mps(board, sx, sy, sf, hexes, bm)
        except StopIteration:
            continue
        if n_water < 3:
            for i, h in enumerate(hexes):
                if board.water_depth(*h) > 0 and not board.has_bridge(*h) and not board.has_pavement(*h) \
                        and mps[i] <= walk and i > 0 and not (bm >> i & 1):
                    pairs = (walk - mps[i]) // 2 + 1
                    if mps[i] + 2 * pairs <= run:
                        st = ["TURN_RIGHT", "TURN_LEFT"] * pairs + java_steps(
                            board, sx, sy, sf, False, hexes[:i + 1], bm & ((1 << (i + 1)) - 1),
                            _facing_into(board, hexes, i, sx, sy, bm))
                        out.append({"id": f"ctl|water-run|{k}|{i}", "steps": st})
                        n_water += 1
                    break
        if n_enemy < 3 and enemy:
            ex, ey = enemy[0]
            for i, h in enumerate(hexes):
                nbr = board.neighbor_table[h[0]][h[1]]
                if (ex, ey) in nbr and (ex, ey) not in hexes:
                    d = nbr.index((ex, ey))
                    pre = hexes[:i + 1] + [(ex, ey)]
                    if step_mps(board, sx, sy, sf, pre, bm & ((1 << (i + 1)) - 1))[-1] > walk:
                        continue        # within walk MP: only the enemy rule can refuse it
                    st = java_steps(board, sx, sy, sf, False, pre, bm & ((1 << (i + 1)) - 1), d)
                    out.append({"id": f"ctl|enemy-hex|{k}|{i}", "steps": st})
                    n_enemy += 1
                    break
    return out


def _facing_into(board, hexes, i, sx, sy, bm):
    """The facing of hex step *i* (no final turn after it)."""
    px, py = (sx, sy) if i == 0 else hexes[i - 1]
    d = board.neighbor_table[px][py].index(hexes[i])
    return (d + 3) % 6 if bm >> i & 1 else d


def unit_spec(u):
    out = {k: u[k] for k in UNIT_KEYS if k in u}
    cs = u.get("crit_state") or {}
    out["crit_state"] = {k: cs[k] for k in ("gyro_hits", "right_leg", "left_leg") if k in cs}
    return out


def building_specs(o, board):
    st = C.building_state(o, board)
    if st is None:
        return None, []
    specs = []
    for key, d in st.items():
        if key == "rubble":
            continue
        x, y = key
        if d["collapsed"]:
            continue
        specs.append({"x": x, "y": y, "cf": d["cf"]})
    return specs, sorted(st["rubble"])


def build(args):
    recs = []
    for p in args.census:
        recs += pickle.load(open(p, "rb"))
    search_keys = set(json.load(open(args.search))) if args.search and args.search != "all" else set()
    # building hexes collapsed in a recorded game without building fields (ce1c938d5f
    # Downtown): inferred as the unique set whose collapse reproduces Java's list
    inferred = {k: v[0] for k, v in json.load(open(args.rubble)).items() if len(v) == 1} if args.rubble else {}
    by_state = defaultdict(list)
    for r in recs:
        by_state[(r["game"], r["i"])].append(r)
    games = {}
    states = []
    meta = {}
    for (gpath, i), rs in sorted(by_state.items()):
        if gpath not in games:
            games.clear()
            games[gpath] = C.read_game(Path(gpath))
        game = games[gpath]
        o = game["obs"][i]
        board = C.board_for(game["meta"]["board"])
        ju = C.active_unit(o)
        key = f"{gpath}#{i}"
        sx, sy, sf, prone = ju["x"], ju["y"], ju["facing"], bool(ju.get("prone"))
        paths = []
        # the judged sim paths (every move of every sim-only variant)
        for r in rs:
            for k, m in enumerate(r["moves"]):
                pid = f"sim|{r['mech']}|{r['level']}|{'/'.join(map(str, r['v']))}|{k}"
                st = java_steps(board, sx, sy, sf, prone, m["path"], m.get("backward_mask", 0), m["facing"])
                paths.append({"id": pid, "steps": st})
                if has180(board, sx, sy, sf, m["path"], m.get("backward_mask", 0), m["facing"]):
                    st2 = java_steps(board, sx, sy, sf, prone, m["path"], m.get("backward_mask", 0), m["facing"],
                                     left180=True)
                    paths.append({"id": pid + "|L", "steps": st2})
                meta[(key, pid)] = dict(mech=r["mech"], level=r["level"], cls=r["cls"], v=r["v"], lab=r["lab"],
                                        move={kk: vv for kk, vv in m.items()}, tags=r["tags"])
        # control: Java's own recorded list, steps rebuilt the same way from its hexes
        jm = o["moves"]
        for k in range(len(jm["x"])):
            if jm["j"][k]:
                continue
            flat = jm["path"][k]
            hexes = list(zip(flat[0::2], flat[1::2]))
            if str(k) in jm.get("st", {}):
                continue
            try:
                st = java_steps(board, sx, sy, sf, prone, hexes, jm["bm"][k], jm["f"][k])
            except ValueError:
                continue
            if prone and not hexes and jm["mp"][k] == 0:
                continue        # stay prone: the empty path
            if not prone and not hexes and jm["mp"][k] == 0:
                st = []
            paths.append({"id": f"java|{k}", "steps": st})
        paths += controls(board, o, ju, rs, sx, sy, sf, prone)
        bspecs, rubble = building_specs(o, board)
        if key in inferred:
            assert not rubble, key
            rubble = [tuple(h) for h in inferred[key]]
        states.append({"key": key, "board": game["meta"]["board"], "active": ju["id"], "round": o.get("round", 1),
                       "units": [unit_spec(u) for u in o["units"]], "buildings": bspecs or [],
                       "rubble": rubble, "paths": paths,
                       "search": args.search == "all" or key in search_keys})
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    n = args.chunks
    for c in range(n):
        with open(out / f"in_{c}.jsonl", "w") as f:
            for s in states[c::n]:
                f.write(json.dumps(s) + "\n")
    pickle.dump(meta, open(out / "meta.pkl", "wb"))
    print(f"{len(states)} states, {sum(len(s['paths']) for s in states)} paths, "
          f"{len(meta)} judged sim moves -> {out}")


def run(args):
    mm = Path(args.megamek_dir).resolve() / "megamek"
    cp = classpath(Path(args.megamek_dir).resolve())
    out = Path(args.dir).resolve()
    chunks = sorted(out.glob("in_*.jsonl"))

    def one(p):
        o = out / p.name.replace("in_", "out_")
        log = out / p.name.replace("in_", "log_").replace(".jsonl", ".txt")
        cmd = ["java", "-Xmx2g", "-cp", cp, "megamek.client.bot.rl.RLPathJudge", str(p), str(o)]
        # One of the machine's JVM slots, held by the JVM (megamek_gym/workstation.py):
        # this is the one JVM launch outside JavaProcess.start().
        from megamek_gym import workstation
        slot = workstation.acquire_jvm_slot()
        held = (slot,) if slot is not None else ()
        try:
            with open(log, "w") as lf:
                r = subprocess.run(cmd, cwd=mm, stdout=lf, stderr=subprocess.STDOUT, pass_fds=held)
        finally:
            for fd in held:
                os.close(fd)
        return p.name, r.returncode

    with ThreadPoolExecutor(args.jobs) as ex:
        for name, rc in ex.map(one, chunks):
            print(name, rc, flush=True)



#ANALYZE


def rnd(p):
    return round(p, 12)


def stored_list(jm):
    out = Counter()
    for k in range(len(jm["x"])):
        out[(jm["x"][k], jm["y"][k], jm["f"][k], jm["j"][k], jm["mp"][k], jm["hm"][k], rnd(jm["p"][k]),
             tuple(jm["path"][k]), jm["bm"][k])] += 1
    return out


def java_list(moves):
    out = Counter()
    for m in moves:
        out[(m["x"], m["y"], m["f"], m["j"], m["mp"], m["hm"], rnd(m["p"]), tuple(m["path"]), m["bm"])] += 1
    return out



def analyze(args):
    dump = args.dump
    stats = Counter()
    fidelity_bad = []
    control_bad = []
    verdict = defaultdict(Counter)            # mech -> outcome counter
    rows = []
    games = {}
    for d in args.dirs:
        d = Path(d)
        meta = pickle.load(open(d / "meta.pkl", "rb"))
        for f in sorted(d.glob("out_*.jsonl")):
            for line in open(f):
                r = json.loads(line)
                key = r["key"]
                if "error" in r:
                    stats["state error"] += 1
                    fidelity_bad.append((key, "error", r["error"]))
                    continue
                gpath, i = key.rsplit("#", 1)
                if gpath not in games:
                    games.clear()
                    games[gpath] = C.read_game(Path(gpath))
                o = games[gpath]["obs"][int(i)]
                ju = C.active_unit(o)
                stats["states"] += 1
                mp_ok = r["mp"] == [ju["mp_walk"], ju["mp_run"], ju["mp_jump"]]
                el_ok = r["elevation"] == ju.get("elevation", r["elevation"])
                sl, jl = stored_list(o["moves"]), java_list(r["moves"])
                list_ok = sl == jl
                # ground list (the judged paths are all ground moves): a state whose only
                # difference is the jump MP (submerged / breached jets the slim record does not carry)
                ground_ok = Counter({k: v for k, v in sl.items() if not k[3]}) == \
                    Counter({k: v for k, v in jl.items() if not k[3]})
                if (not list_ok or not mp_ok) and ground_ok and r["mp"][:2] == [ju["mp_walk"], ju["mp_run"]]:
                    stats["states reproduced on the ground list only (jump MP differs)"] += 1
                    mp_ok, list_ok = True, True
                fid = mp_ok and el_ok and list_ok
                stats["states fidelity ok" if fid else "states fidelity BAD"] += 1
                if not fid:
                    fidelity_bad.append((key, dict(mp=(r["mp"], [ju["mp_walk"], ju["mp_run"], ju["mp_jump"]]),
                                                   elev=(r["elevation"], ju.get("elevation")),
                                                   stored_only=sorted(sl - jl)[:5], java_only=sorted(jl - sl)[:5],
                                                   n=(sum(sl.values()), sum(jl.values())))))
                jm = o["moves"]
                for p in r["paths"]:
                    pid = p["id"]
                    if pid.startswith("java|"):
                        k = int(pid.split("|")[1])
                        want = (jm["x"][k], jm["y"][k], jm["f"][k], jm["j"][k], jm["mp"][k], jm["hm"][k],
                                rnd(jm["p"][k]), tuple(jm["path"][k]), jm["bm"][k])
                        got = (p["x"], p["y"], p["f"], p["j"], p["mp"], p["hm"], rnd(p["p"]), tuple(p["path"]),
                               p["bm"])
                        ok = p["is_move_legal"] and p["server_first_illegal"] < 0 and want == got
                        stats["java control paths"] += 1
                        stats["java control ok" if ok else "java control BAD"] += 1
                        if not ok:
                            control_bad.append((key, pid, want, got, p.get("illegal_reason"), p["steps"]))
                        continue
                    if pid.startswith("ctl|"):
                        kind = pid.split("|")[1]
                        legal_c = p["is_move_legal"] and p["server_first_illegal"] < 0
                        reason = re.sub(r" mpUsed=.*|\(Coords.*|water\(\d+,\d+\)", "", p.get("illegal_reason") or "")
                        stats[f"control {kind}: {'ACCEPTED (control failed)' if legal_c else 'rejected: ' + reason}"] += 1
                        if legal_c:
                            control_bad.append((key, pid, p["steps"]))
                        continue
                    if pid.endswith("|L"):
                        continue
                    m = meta[(key, pid)]
                    mv = m["move"]
                    legal = p["is_move_legal"] and p["server_first_illegal"] < 0
                    alt = next((q for q in r["paths"] if q["id"] == pid + "|L"), None)
                    alt_legal = alt is not None and alt["is_move_legal"] and alt["server_first_illegal"] < 0
                    same = dict(
                        end=(p["x"], p["y"], p["f"]) == (mv["dest_x"], mv["dest_y"], mv["facing"]),
                        mp=p["mp"] == mv["mp_used"], hm=p["hm"] == mv["hexes_moved"],
                        path=tuple(p["path"]) == tuple(c for h in mv["path"] for c in h)
                        and p["bm"] == mv.get("backward_mask", 0),
                        prob=legal and rnd(p["p"]) == rnd(mv["success_probability"]),
                        jump=p["j"] == 0, prone=p["pr"] == 0)
                    outcome = ("LEGAL" if legal else ("legal only turning left" if alt_legal else "ILLEGAL"))
                    verdict[m["mech"]][outcome] += 1
                    for kk, vv in same.items():
                        if not vv:
                            verdict[m["mech"]]["differs: " + kk] += 1
                    verdict[m["mech"]]["collapse filter" if p["collapse"] else "no collapse"] += 0
                    if p["collapse"]:
                        verdict[m["mech"]]["Java collapse filter would drop"] += 1
                    if legal and p["p"] < 0.3:
                        verdict[m["mech"]]["under the fall tolerance"] += 1
                    reach = r.get("reach")
                    rows.append(dict(reach_end=None if reach is None else sorted(
                                         tuple(x) for x in reach if tuple(x[:3]) == tuple(m["v"][:3])),
                                     key=key, pid=pid, mech=m["mech"], level=m["level"], cls=m["cls"], v=m["v"],
                                     lab=m["lab"], legal=legal, alt_legal=alt_legal, same=same, judge=p,
                                     move=mv, tags=m["tags"], board=games[gpath]["meta"]["board"]))
    for k, v in sorted(stats.items()):
        print(f"{v:8d}  {k}")
    for mech, c in sorted(verdict.items()):
        print(mech)
        for k, v in sorted(c.items()):
            if v:
                print(f"   {v:7d}  {k}")
    print("fidelity bad (first 10):")
    for x in fidelity_bad[:10]:
        print("  ", x)
    print("control bad (first 10):")
    for x in control_bad[:10]:
        print("  ", x)
    if dump:
        pickle.dump(dict(rows=rows, fidelity_bad=fidelity_bad, control_bad=control_bad, stats=stats), open(dump, "wb"))




# ---------------------------------------------------------------------------
# rubble: building hexes collapsed in records without building fields
# ---------------------------------------------------------------------------

def rubble(args):
    """For the states of a run whose list is not reproduced on a board with
    buildings and no building fields in the record (megamek ce1c938d5f
    Downtown): every single building hex and pair of them on the differing
    moves is collapsed in turn; a state keeps the set when exactly one
    reproduces Java's list."""
    import itertools
    d = pickle.load(open(args.rows, "rb"))
    outs = {}
    for f in Path(args.dir).glob("out_*.jsonl"):
        for line in open(f):
            r = json.loads(line)
            outs[r["key"]] = r
    lines, targets = [], []
    for key, info in d["fidelity_bad"]:
        if not isinstance(info, dict) or "Downtown" not in C.read_game(Path(key.rsplit("#", 1)[0]))["meta"]["board"]:
            continue
        g, i = key.rsplit("#", 1)
        game = C.read_game(Path(g))
        o = game["obs"][int(i)]
        if o.get("bld") is not None:
            continue
        b = C.board_for(game["meta"]["board"])
        sl, jl = stored_list(o["moves"]), java_list(outs[key]["moves"])
        cand = sorted({h for m in list(sl - jl) + list(jl - sl)
                       for h in list(zip(m[7][0::2], m[7][1::2])) + [(m[0], m[1])] if b.has_building(*h)})
        ju = C.active_unit(o)
        base = {"board": game["meta"]["board"], "active": ju["id"], "round": o.get("round", 1),
                "units": [unit_spec(u) for u in o["units"]], "buildings": [], "paths": []}
        for t in [()] + [(c,) for c in cand] + list(itertools.combinations(cand, 2)):
            lines.append(dict(base, key=f"{key}@{json.dumps(t)}", rubble=[list(h) for h in t]))
        targets.append(key)
    tmp = Path(args.out).with_suffix(".work")
    tmp.mkdir(exist_ok=True)
    (tmp / "in_0.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
    run(argparse.Namespace(dir=str(tmp), jobs=1, megamek_dir=args.megamek_dir))
    found = defaultdict(list)
    for line in open(tmp / "out_0.jsonl"):
        r = json.loads(line)
        key, t = r["key"].split("@")
        g, i = key.rsplit("#", 1)
        o = C.read_game(Path(g))["obs"][int(i)]
        if "moves" in r and stored_list(o["moves"]) == java_list(r["moves"]):
            found[key].append(json.loads(t))
    for key in targets:
        print(key.split("/")[-1], found.get(key))
    json.dump(found, open(args.out, "w"))


# ---------------------------------------------------------------------------
# fixture (tests/test_rl_list_legality.py)
# ---------------------------------------------------------------------------

def reason_class(j: dict) -> str:
    r = re.sub(r" mpUsed=.*|\(Coords.*|water\(\d+,\d+\)", "", j.get("illegal_reason") or "")
    if r == "run-prohibited()":
        return "run into water"
    if r == "isMovementPossible" and (j.get("illegal_step_diag") or {}).get("elevation_valid") is False:
        return "deck to water: elevation invalid"
    return r


def reach_class(row: dict) -> str:
    reach, mv = row["reach_end"], row["move"]
    if reach is None:
        return ""
    same = [x for x in reach if x[3] == mv["mp_used"] and x[4] == mv["hexes_moved"]]
    if not reach:
        return "no legal path to the (hex, facing)"
    if not same:
        return "legal paths at other (MP, hexes) only"
    if any(round(x[5], 9) == round(mv["success_probability"], 9) for x in same):
        return "legal path with the same (MP, hexes, probability)"
    return "legal path with the same (MP, hexes), another probability"


def fixture(args):
    d = pickle.load(open(args.rows, "rb"))
    if d["fidelity_bad"] or d["control_bad"]:
        raise SystemExit(f"{len(d['fidelity_bad'])} states not reproduced, {len(d['control_bad'])} controls "
                         "failed: no fixture")
    by_state = defaultdict(list)
    for r in d["rows"]:
        by_state[r["key"]].append(r)
    states = []
    for key, rows in sorted(by_state.items()):
        g, i = key.rsplit("#", 1)
        game = C.read_game(Path(g))
        o = game["obs"][int(i)]
        rel = str(Path(g).relative_to(CORPUS_ROOT)) if Path(g).is_relative_to(CORPUS_ROOT) else g
        judged = []
        for r in rows:
            mv, j = r["move"], r["judge"]
            judged.append({
                "m": r["mech"], "v": [mv["dest_x"], mv["dest_y"], mv["facing"], mv["mp_used"], mv["hexes_moved"]],
                "path": [c for h in mv["path"] for c in h], "bm": mv.get("backward_mask", 0),
                "legal": r["legal"], "java": [j["mp"], j["hm"], j["p"]] if r["legal"] else None,
                "reason": "" if r["legal"] else reason_class(j), "reach": "" if r["legal"] else reach_class(r)})
        states.append({"g": rel, "i": int(i), "board": game["meta"]["board"], "active": o["active_entity_id"],
                       "units": [C.fixture_unit(u) for u in o["units"]], "judged": judged})
    meta = {"megamek_judge": args.megamek_commit, "sim": args.sim_commit, "stats": dict(d["stats"])}
    with gzip.open(args.out, "wt") as f:
        json.dump({"meta": meta, "states": states}, f, separators=(",", ":"))
    print(f"{len(states)} states, {sum(len(s['judged']) for s in states)} judged moves -> {args.out}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("census")
    p.add_argument("--games", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--jobs", type=int, default=6)
    p = sub.add_parser("build")
    p.add_argument("census", nargs="+")
    p.add_argument("--out", required=True)
    p.add_argument("--chunks", type=int, default=6)
    p.add_argument("--rubble", default="")
    p.add_argument("--search", default="", help="JSON list of state keys to run the exhaustive search on, or 'all'")
    p = sub.add_parser("run")
    p.add_argument("dir")
    p.add_argument("--jobs", type=int, default=DEFAULT_JVM_POOL, help="JVMs (-Xmx2g each) at once")
    p.add_argument("--megamek-dir", required=True)
    p = sub.add_parser("rubble")
    p.add_argument("dir")
    p.add_argument("--rows", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--megamek-dir", required=True)
    p = sub.add_parser("analyze")
    p.add_argument("dirs", nargs="+")
    p.add_argument("--dump", default="")
    p = sub.add_parser("fixture")
    p.add_argument("rows")
    p.add_argument("--out", default=str(FIXTURE))
    p.add_argument("--megamek-commit", required=True)
    p.add_argument("--sim-commit", required=True)
    a = ap.parse_args(argv)
    {"census": census, "build": build, "run": run, "rubble": rubble, "analyze": analyze,
     "fixture": fixture}[a.cmd](a)
    return 0


if __name__ == "__main__":
    # A workstation job: waits for room in the memory budget, runs capped (megamek_gym/workstation.py).
    from megamek_gym import workstation
    workstation.ensure_job("tool", default_workers=4, base_gb=1, per_worker_gb=2.2)
    sys.exit(main())
