"""Real-Princess move decisions with her path score broken down by term, from Java games.

Plays Java games (scripted RL policy of ``outcome_parity.py`` against the real
Princess, forced withdrawal off) as ``princess_path_states.py`` does, with the
bridge's ``rl.debug.paths`` dump on, on megamek branch ``rl-rank-term-dump``,
whose ``Princess.rlPathsDump`` adds two lines per move decision
(``BasicPathRanker.rlRankTermsDump``)::

    [rl-rank-posture] round=R id=I posture=P last=R:P hist=R:D;... own=X,Y;... enemies=X,Y;... centroid=X,Y
    [rl-rank-terms] round=R id=I fields=F1,F2,... rank,v1,v2,...;rank,v1,v2,...;...

``[rl-rank-posture]``: the combat posture resolved for her board this round
(``PostureResolver``, upstream ``360a8086a2``), the resolver's last answer and
its closing-window history (mean enemy distance from her force's centroid by
round), the own / enemy positions it reads and their centroid.
``[rl-rank-terms]``: per ranked path, in the ranked set's order, the rank and
the fields named by ``fields=`` (``BasicPathRanker.RL_TERM_FIELDS``: the terms
of ``rankPath``'s utility and the inputs of the closing incentive, the
unmoved-enemy discounts, the hold credit, the hex labels; ``-`` where the path
has no such value). In the dump Java re-sums the utility from the terms and
checks the enemy estimate's split and the closing incentive's inputs bit for
bit (an ``AssertionError`` in the log otherwise; ``collect`` refuses such a
log).

``collect`` writes raw decisions (``princess_path_states.attach_states`` rows
plus ``terms`` and ``posture``); ``build`` writes a fixture of
``tests/test_princess_rank_terms.py``: per decision the units, Java's ranked
set (packed path records, ``princess_path_states.pack_path``, with rank), the
terms as columns, the posture record, the unmoved enemy's potential end
positions (``rl.debug.physk``'s ``[rl-phys-enemyends]``), the herding anchor
Java logged and her logged armor (``princess_path_states.compact``'s fields).

usage:
  python tools/validation/princess_rank_terms.py collect --megamek-dir=D \\
      --board "Map Set 6/16x17 Woodland" --units "Jenner JR7-D" ... --games 8 \\
      --out raw.json.gz [--port 56100 --lanes 4 --keep-logs DIR --tacops-sprint]
  python tools/validation/princess_rank_terms.py build raw.json.gz ... \\
      --out tests/data/princess_rank_terms_open.json.gz
"""
from __future__ import annotations

import argparse
import gzip
import json
import re
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools" / "validation"))

import outcome_parity as op  # noqa: E402
import princess_path_states as ps  # noqa: E402

_TERMS = re.compile(r"\[rl-rank-terms\] round=(\d+) id=(\d+) fields=(\S+) ?(.*)$")
_POSTURE = re.compile(r"\[rl-rank-posture\] round=(\d+) id=(\d+) posture=(\S+) last=(\S+) hist=(\S*) "
                      r"own=(\S*) enemies=(\S*) centroid=(\S+)")


def _pairs(s: str) -> list[list[int]]:
    return [[int(v) for v in c.split(",")] for c in s.split(";") if c]


def parse_terms_log(log_path: Path) -> list[dict]:
    """The ``[rl-rank-posture]`` / ``[rl-rank-terms]`` records of a Java log,
    one per move decision, in order. Raises on a dump assertion."""
    out: list[dict] = []
    posture = ends = None
    for line in open(log_path, errors="replace"):
        if "AssertionError" in line and "[rl-rank-terms]" in line:
            raise AssertionError(f"{log_path}: {line.strip()}")
        i = line.find("[rl-phys-enemyends] ")
        if i >= 0:
            # rl.debug.physk, logged before the decision's paths dump: the
            # unmoved enemy's potential end positions (x, y, facing)
            rest = line[i + 20:].strip()
            ends = None if rest == "null" else _pairs(rest)
            continue
        m = _POSTURE.search(line)
        if m:
            g = m.groups()
            hist = {}
            for kv in filter(None, g[4].split(";")):
                r, d = kv.split(":")
                hist[int(r)] = float(d)
            posture = {"round": int(g[0]), "id": int(g[1]), "posture": None if g[2] == "-" else g[2],
                       "last": g[3], "hist": sorted(hist.items()), "own": _pairs(g[5]),
                       "enemies": _pairs(g[6]),
                       "centroid": None if g[7] == "-" else [int(v) for v in g[7].split(",")]}
            continue
        m = _TERMS.search(line)
        if m:
            rnd, uid = int(m.group(1)), int(m.group(2))
            fields = m.group(3).split(",")
            rows = []
            for rec in filter(None, m.group(4).strip().split(";")):
                v = rec.split(",")
                assert len(v) == len(fields) + 1, (log_path, len(v), len(fields))
                rows.append([float(v[0])] + [None if x == "-" else float(x) for x in v[1:]])
            assert posture is not None and (posture["round"], posture["id"]) == (rnd, uid), log_path
            out.append({"round": rnd, "id": uid, "fields": fields, "rows": rows, "posture": posture,
                        "enemy_ends": ends})
            posture = ends = None
    return out


def _with_terms(decisions: list[dict], terms: list[dict], log: Path) -> dict:
    """``(round, k) -> terms record`` for the decisions of a log (``k``: the
    decision's number within its round, as ``attach_states`` counts it)."""
    if len(decisions) != len(terms):
        raise AssertionError(f"{log}: {len(decisions)} decisions, {len(terms)} term records")
    out, seen = {}, {}
    for d, t in zip(decisions, terms):
        if (d["round"], d["id"]) != (t["round"], t["id"]) or len(d["ranked"]) != len(t["rows"]):
            raise AssertionError(f"{log}: decision {d['round']}/{d['id']} does not match its terms")
        if any(p[10] != row[0] for p, row in zip(d["ranked"], t["rows"])):
            raise AssertionError(f"{log}: round {d['round']}: ranks differ from [rl-paths-ranked]")
        k = seen.get(d["round"], 0)
        seen[d["round"]] = k + 1
        out[(d["round"], k)] = t
    return out


def _building_states(trace) -> dict[int, dict]:
    """Per round, the building hexes whose current CF differs from the
    game's first observation (``[x, y, cf]``) and the rubble hexes
    (``[x, y]``), from the RL client's first observation of the round (the
    one ``attach_states`` joins); empty on a board without buildings."""
    first, out = None, {}
    for s in trace.steps:
        o = s.raw_obs
        b = o.get("board") or {}
        if not b.get("buildings") and not b.get("rubble") and first is None:
            continue
        cf = {(h["x"], h["y"]): h["cf"] for h in b.get("buildings") or []}
        if first is None:
            first = cf
        if o.get("units") and o.get("round") is not None and not o.get("terminated") \
                and o["round"] not in out:
            out[o["round"]] = {"cf": sorted([x, y, v] for (x, y), v in cf.items() if first.get((x, y)) != v),
                               "rubble": sorted([h["x"], h["y"]] for h in b.get("rubble") or [])}
    return out


def _lane(args, unit: str, i: int, seeds: list[int]) -> list[dict]:
    out = []
    for s in seeds:
        for attempt in range(3):
            port = args.port + i * 10 + attempt
            try:
                tr = ps._collect(args.megamek_dir, unit, s, port, args.board, args.rl_start,
                                 args.opp_start, args.max_rounds, tacops_sprint=args.tacops_sprint,
                                 policy=args.policy)
            except Exception as e:  # noqa: BLE001 - a JVM hiccup: retry on the next port
                print(f"{unit} seed {s} port {port}: {type(e).__name__}: {e}", flush=True)
                continue
            log = Path(args.megamek_dir) / f"rl_java_{port}.log"
            decisions = ps.parse_log(log)
            by_key = _with_terms(decisions, parse_terms_log(log), log)
            rows, missed = ps.attach_states(tr, decisions)
            bstate = _building_states(tr)
            for r in rows:
                if bstate:
                    r["bstate"] = bstate.get(r["round"])
                t = by_key[(r["round"], r["k"])]
                r.update(seed=s, unit=unit, board=args.board, fields=t["fields"],
                         terms=[row[1:] for row in t["rows"]], posture=t["posture"],
                         enemy_ends=t["enemy_ends"])
                if args.tacops_sprint:
                    r["sprint"] = True
            if args.keep_logs:
                d = Path(args.keep_logs)
                d.mkdir(parents=True, exist_ok=True)
                tag = re.sub(r"[^A-Za-z0-9]+", "_", f"{args.board.split('/')[-1]}_{unit}_{s}")
                shutil.copy(log, d / f"{tag}.log")
            print(f"{unit} seed {s}: {len(rows)} decisions ({missed} without an observation)", flush=True)
            out.extend(rows)
            break
    return out


def collect(args) -> int:
    ps.enable_dump()
    if args.port is None:
        from megamek_gym import workstation
        args.port = workstation.lease_port_blocks() or 56100
    seeds = list(range(args.seed0, args.seed0 + args.games))
    rows = []
    with ThreadPoolExecutor(args.lanes) as ex:
        for u in args.units:
            parts = list(ex.map(lambda i: _lane(args, u, i, seeds[i::args.lanes]), range(args.lanes)))
            rows += [r for p in parts for r in p]
    rows.sort(key=lambda r: (r["unit"], r["seed"], r["round"], r["k"]))
    meta = {"source": "tools/validation/princess_rank_terms.py", "board": args.board,
            "rl_start": list(args.rl_start), "opp_start": list(args.opp_start),
            "max_rounds": args.max_rounds, "tacops_sprint": args.tacops_sprint,
            "policy": args.policy or op.ENGAGE,
            "megamek_git": op._git_head(Path(args.megamek_dir)), "units": args.units,
            "games": args.games, "seed0": args.seed0}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(gzip.compress(json.dumps({"meta": meta, "decisions": rows},
                                             separators=(",", ":")).encode(), mtime=0))
    print(f"{len(rows)} decisions -> {out}")
    return 0


# paths kept per decision (``pick``): Java's first TOP, every path that stands
# still (the hold credit's), up to SPREAD more evenly through the ranked
# order, and up to CLASS each of the paths with a physical term (own or the
# enemy's) and of the sprint paths
TOP, SPREAD, CLASS = 20, 30, 10


def _even(idx: list[int], n: int) -> list[int]:
    if len(idx) <= n:
        return idx
    return [idx[(j * len(idx)) // n] for j in range(n)]


def pick(ranked: list, fields: list[str], terms: list[list], hazard: bool = False) -> list[int]:
    """Indices (Java's ranked order) of the paths a fixture keeps of a
    decision's ranked set (``TOP``, ``SPREAD``, ``CLASS``; *hazard*: also up
    to ``CLASS`` paths with a hazard, ``damageExpectedPath`` > 0)."""
    n = len(ranked)
    col = {f: i for i, f in enumerate(fields)}
    keep = set(range(min(TOP, n)))
    keep |= {i for i, p in enumerate(ranked) if p[4] == 0}
    keep |= set(_even(list(range(n)), SPREAD))
    phys = [i for i, t in enumerate(terms)
            if (t[col["myAttackPhysical"]] or 0) > 0 or (t[col["rlEnemyPhys"]] or 0) > 0]
    keep |= set(_even(phys, CLASS))
    keep |= set(_even([i for i, t in enumerate(terms) if t[col["isSprinting"]]], CLASS))
    if hazard:
        keep |= set(_even([i for i, t in enumerate(terms) if (t[col["damageExpectedPath"]] or 0) > 0], CLASS))
    return sorted(keep)


def build(args) -> int:
    """The fixture: ``princess_path_states.compact`` records (without the
    path list and the heat map, but for the logged anchor, her logged armor
    and the heat map's move / BV records ``test_princess_herding._skip``
    reads) plus ``n_ranked`` (size of Java's ranked set), ``ranked`` (the kept
    paths, ``pick``: index in Java's ranked order, packed record, rank) and
    ``terms`` (field -> one value per kept path)."""
    rows, metas = [], []
    for f in args.raw:
        raw = json.loads(gzip.decompress(Path(f).read_bytes()))
        metas.append(raw["meta"])
        start = raw["meta"].get("rl_start")
        if start and tuple(start) != tuple(op.DEFAULT_RL_START):
            # a second start pair on the same board: its decisions' cell
            for r in raw["decisions"]:
                r["cell"] = "start {},{}".format(*start)
        rows += raw["decisions"]
    fields = rows[0]["fields"] if rows else []
    recs = ps.compact(rows, args.megamek_dir, None, slim=True, heatmap=False)
    hm_keep = ("hm", "hm_move", "hm_moved", "hm_age", "hm_aged") if args.heatmap else ()
    for rec, r in zip(recs, rows):
        assert (rec["seed"], rec["round"], rec["k"], rec.get("cell")) == (r["seed"], r["round"], r["k"], r.get("cell"))
        assert r["fields"] == fields
        del rec["top"]
        rec["hm_move"] = r.get("hm_move")
        rec["hm_bv"] = r.get("hm_bv")
        for k in hm_keep:
            if r.get(k) is not None:
                rec[k] = r[k]
        if r.get("bstate") is not None:
            rec["bstate"] = r["bstate"]
        if args.all_ranked:
            # Java's whole ranked set as packed records (a multiset: sorted,
            # delta-coded), for the ranked-set comparison
            rec["ranked_all"] = ps._delta(sorted(ps.pack_path(p) for p in r["ranked"]))
        keep = pick(r["ranked"], fields, r["terms"], hazard=args.hazard)
        rec["n_ranked"] = len(r["ranked"])
        # [index in Java's ranked order, packed record, rank] of the kept paths
        rec["ranked"] = [[i, ps.pack_path(r["ranked"][i]), r["ranked"][i][10]] for i in keep]
        rec["terms"] = {f: [r["terms"][i][j] for i in keep] for j, f in enumerate(fields)}
        rec["posture"] = {k: v for k, v in r["posture"].items() if k not in ("round", "id")}
        # the unmoved enemy's potential end positions as Java's enumerator
        # held them (x | y << 5 | facing << 10, sorted, delta-coded)
        rec["enemy_ends"] = None if r.get("enemy_ends") is None else ps._delta(
            sorted({x | y << 5 | f << 10 for x, y, f in r["enemy_ends"]}))
    recs.sort(key=lambda r: (r["board"], r.get("cell", ""), r["unit"], r["seed"], r["round"], r["k"]))
    meta = {"source": "tools/validation/princess_rank_terms.py build", "fields": fields,
            "kept": {"top": TOP, "spread": SPREAD, "physical": CLASS, "sprint": CLASS, "stand_still": "all",
                     **({"hazard": CLASS} if args.hazard else {})},
            "all_ranked": args.all_ranked, "heatmap": args.heatmap,
            "move_types": list(ps.MOVE_TYPES), "collections": metas,
            "compact_of": [Path(f).name for f in args.raw]}
    if args.megamek_git:
        meta["megamek_git"] = args.megamek_git
    Path(args.out).write_bytes(gzip.compress(
        json.dumps({"meta": meta, "decisions": recs}, separators=(",", ":")).encode(), mtime=0))
    print(f"{len(recs)} decisions -> {args.out} ({Path(args.out).stat().st_size / 1e3:.0f} kB)")
    return 0


def load_fixture(path: Path) -> tuple[dict, list[dict]]:
    """``(meta, decisions)``; ``enemy_ends`` decoded to a set of (x, y, facing)."""
    data = json.loads(gzip.decompress(Path(path).read_bytes()))
    for d in data["decisions"]:
        if d.get("enemy_ends") is not None:
            d["enemy_ends"] = {(v & 31, v >> 5 & 31, v >> 10) for v in ps._undelta(d["enemy_ends"])}
        if d.get("ranked_all") is not None:
            d["ranked_all"] = ps._undelta(d["ranked_all"])
    return data["meta"], data["decisions"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect", help="play Java games and store the decisions with their terms")
    c.add_argument("--megamek-dir", required=True)
    c.add_argument("--board", default=op.DEFAULT_BOARD)
    c.add_argument("--units", nargs="+", default=["Jenner JR7-D"])
    c.add_argument("--games", type=int, default=8)
    c.add_argument("--seed0", type=int, default=0)
    c.add_argument("--out", required=True)
    c.add_argument("--port", type=int, default=None,
                   help="first port (default: a block leased from the workstation's registry, else 56100)")
    c.add_argument("--lanes", type=int, default=4)
    c.add_argument("--rl-start", type=int, nargs=2, default=list(op.DEFAULT_RL_START), metavar=("X", "Y"))
    c.add_argument("--opp-start", type=int, nargs=2, default=list(op.DEFAULT_OPP_START), metavar=("X", "Y"))
    c.add_argument("--max-rounds", type=int, default=op.DEFAULT_MAX_ROUNDS)
    c.add_argument("--tacops-sprint", action="store_true", help="the TacOps sprinting option on")
    c.add_argument("--policy", default=None, help="the RL side's scripted policy: engage (default) or park:X,Y")
    c.add_argument("--keep-logs", default=None, metavar="DIR", help="keep each game's Java log in DIR")
    b = sub.add_parser("build", help="write the fixture from collected files (no games)")
    b.add_argument("raw", nargs="+")
    b.add_argument("--out", required=True)
    b.add_argument("--megamek-dir", default=None)
    b.add_argument("--hazard", action="store_true",
                   help="also keep up to 10 paths with a hazard (damageExpectedPath > 0) per decision")
    b.add_argument("--all-ranked", action="store_true",
                   help="also store Java's whole ranked set as packed records (ranked_all)")
    b.add_argument("--heatmap", action="store_true",
                   help="also keep the logged friendly heat map (hm: activity, ratings, anchor) and its updates")
    b.add_argument("--megamek-git", default=None,
                   help="the megamek commit that holds the dump (when committed after the collection)")
    args = ap.parse_args(argv)
    return collect(args) if args.cmd == "collect" else build(args)


if __name__ == "__main__":
    raise SystemExit(main())
