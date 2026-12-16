"""Princess's cached maximum weapon ranges against the live ones, and what they do to her ranks (T-013).

Java's Princess reads each unit's maximum weapon range through
``Princess.getMaxWeaponRange`` (Princess.java:444-447), a value cached per
entity id in ``FireControlState.weaponRanges`` and cleared only in
``initFiring`` (Princess.java:2848, at the start of each firing phase).
``Entity.getMaxWeaponRange`` counts only ``isReady()`` weapons (not
``usedThisRound``, Mounted.java:594-602) and gives a ``BipedMek`` no floor of
1, so a value cached after a unit fired can be shorter than the live one (0
after it fired everything) and is then read by the path ranking of her next
move: ``calculateDamagePotential`` (the enemy's fire, BasicPathRanker.java:383-387),
``calculateMyDamagePotential`` (her own, :460) and ``validatePaths`` (her own).
The sim reads the live range (``princess._sum_weapon_damage``,
``princess_paths.max_weapon_range``).

``collect`` plays Java games against the real Princess (the scenarios and
scripted RL policy of ``princess_hazard_states.py``, forced withdrawal off)
with ``MEGAMEK_RL_DEBUG=paths,physk``: per move decision the
``[rl-phys-state]`` line logs ``mrange`` / ``erange`` (the cached values,
after her ranking) next to ``mrange0`` / ``erange0`` (``getMaxWeaponRange``
uncached), and the ``[rl-paths-*]`` lines her ranked paths. Rows are the
hazard fixture's records (``princess_hazard_states.compact_decision``) plus
``ranges``.

``compare`` runs the sim's decision on each stored state
(``tests/test_princess_hazard._sim_decision``) and compares Java's rank per
end state, as is and with the cached ranges imposed on the sim's
moved-enemy estimates (the "cache" variant: the enemy's fire 0 beyond
``erange``, hers 0 beyond ``mrange``), for every decision and separately
for those with a cached value that is not the live one.

usage:
  python tools/validation/princess_range_cache.py collect --megamek-dir D \\
      --scenario bridge=bf2:6,6:2,7 --units "Trebuchet TBT-5S" --games 10 \\
      --out raw.json.gz [--lanes 4]
  python tools/validation/princess_range_cache.py compare raw.json.gz ... [--flagged] [--as-collected]
  python tools/validation/princess_range_cache.py build raw.json.gz ... \\
      --out tests/data/princess_readiness_states.json.gz
  python tools/validation/princess_range_cache.py explain tests/data/princess_readiness_states.json.gz \\
      [--ident bridge,UrbanMech,6,6,0]

Since T-206 the RL unit of each row carries ``eweap`` (Java's readiness of
its weapons as she saw them, ``princess_path_states.attach_states``);
``compare`` imposes it on rows collected before (``with_readiness``), or
leaves it out with ``--as-collected``. ``build`` keeps the decisions whose
readiness differs from the observation or with a live range of 0 (the
fixture of tests/test_princess_readiness.py); ``explain`` lists the end
states off Java's rank with the sim path's success probability.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools" / "validation"))

import outcome_parity as op  # noqa: E402
import princess_hazard_states as hs  # noqa: E402
import princess_path_states as ps  # noqa: E402

_KV = re.compile(r"(\w+)=(\S+)")
RANGE_KEYS = ("mrange", "erange", "mrange0", "erange0", "round")


def parse_phys_ranges(log_path: Path) -> list[dict | None]:
    """The ``[rl-phys-state]`` ranges per decision of ``ps.parse_log``, in
    its order (``rlPhysDump`` logs just before ``rlPathsDump``; None: no line
    for the decision)."""
    out: list = []
    cur = None
    pending = None
    for line in open(log_path, errors="replace"):
        i = line.find("[rl-phys-state] ")
        if i >= 0:
            kv = dict(_KV.findall(line[i:]))
            pending = {k: int(kv[k]) for k in RANGE_KEYS}
            pending["eweap"] = kv.get("eweap")
            pending["mweap"] = kv.get("mweap")
            continue
        if ps._STATE.search(line):
            cur = {"in": False, "ranked": False, "rg": pending}
            pending = None
            out.append(cur)
            continue
        if cur is None:
            continue
        if "[rl-paths-in] " in line:
            cur["in"] = True
        elif "[rl-paths-ranked] " in line:
            cur["ranked"] = True
    return [c["rg"] for c in out if c["in"] and c["ranked"]]


def _lane(args, scn: dict, unit: str, i: int, seeds: list[int]) -> list[dict]:
    out = []
    for s in seeds:
        for attempt in range(3):
            port = args.port + i * 10 + attempt
            try:
                tr = hs._collect(args.megamek_dir, unit, s, port, scn, args.max_rounds)
            except Exception as e:  # noqa: BLE001 - a JVM hiccup: retry on the next port
                print(f"{scn['name']} {unit} seed {s} port {port}: {type(e).__name__}: {e}", flush=True)
                continue
            log = Path(args.megamek_dir) / f"rl_java_{port}.log"
            decisions = ps.parse_log(log)
            hazards = hs.parse_hazard_lines(log)
            ranges = parse_phys_ranges(log)
            if not (len(hazards) == len(ranges) == len(decisions)):
                raise RuntimeError(f"{len(decisions)} decisions, {len(hazards)} hazard, "
                                   f"{len(ranges)} range records in {log}")
            seen: dict[int, int] = {}
            by_key = {}
            for d, h, g in zip(decisions, hazards, ranges):
                k = seen.get(d["round"], 0)
                seen[d["round"]] = k + 1
                by_key[(d["round"], k)] = (h, g)
            rows, missed = ps.attach_states(tr, decisions)
            kept = []
            for r in rows:
                h, g = by_key[(r["round"], r["k"])]
                if h is None:
                    raise RuntimeError("no [rl-paths-hazard] line: megamek without the dump")
                if g is not None and g["round"] != r["round"]:
                    raise RuntimeError(f"range record of round {g['round']} on a round {r['round']} decision")
                r.update(seed=s, unit=unit, board=scn["board"], scenario=scn["name"],
                         armor=h["armor"], elev=h["elev"], path_prone=h["path_prone"],
                         same_entity=h["same_entity"], hazard=h["hazard"], posture=h["posture"])
                rec = hs.compact_decision(r)
                rec["ranges"] = g
                kept.append(rec)
            stale = sum(1 for r in kept if r["ranges"] and (r["ranges"]["erange"] != r["ranges"]["erange0"]
                                                         or r["ranges"]["mrange"] != r["ranges"]["mrange0"]))
            print(f"{scn['name']} {unit} seed {s}: {len(kept)} decisions, {stale} with a cached range "
                  f"not the live one ({missed} without an observation)", flush=True)
            out.extend(kept)
            break
    return out


def cmd_collect(args) -> int:
    names = [n for n in os.environ.get("MEGAMEK_RL_DEBUG", "").split(",") if n]
    os.environ["MEGAMEK_RL_DEBUG"] = ",".join(names + [n for n in ("paths", "physk") if n not in names])
    if args.port is None:
        from megamek_gym import workstation
        args.port = workstation.lease_port_blocks() or 33999
    scenarios = [hs.parse_scenario(s) for s in args.scenario]
    seeds = list(range(args.seed0, args.seed0 + args.games))
    rows = []
    with ThreadPoolExecutor(args.lanes) as ex:
        for scn in scenarios:
            for u in args.units:
                parts = list(ex.map(lambda i: _lane(args, scn, u, i, seeds[i::args.lanes]),
                                    range(args.lanes)))
                rows += [r for p in parts for r in p]
    meta = {"source": "tools/validation/princess_range_cache.py", "scenarios": scenarios,
            "max_rounds": args.max_rounds, "megamek_git": op._git_head(Path(args.megamek_dir))}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(gzip.compress(json.dumps({"meta": meta, "decisions": rows},
                                             separators=(",", ":")).encode(), mtime=0))
    print(f"{len(rows)} decisions -> {out}")
    return 0


def _ranks(d: dict, choice, opp, keys) -> tuple[int, int, list[float]]:
    """(end states compared, of them rank-exact, Java - sim per inexact rank)."""
    import tests.test_princess_hazard as th
    from megamek_gym.sim.princess_physical import princess_view
    sim_r: dict = {}
    for m, k in zip(choice.paths, keys):
        sim_r.setdefault(ps.sim_path_key(m, opp, princess_view(opp)), []).append(k[0])
    java_r: dict = {}
    for packed, rank, _hz, _seq, _jump, _bldg in th._java_paths(d):
        java_r.setdefault(packed, []).append(rank)
    # per end state, Java's rank values among the sim's (as sets: a list
    # holding an end state more often than the other is list composition,
    # not her score)
    n = exact = 0
    diffs = []
    for key in set(sim_r) & set(java_r):
        n += 1
        miss = set(java_r[key]) - set(sim_r[key])
        exact += not miss
        diffs += [rank - min(sim_r[key], key=lambda v: abs(v - rank)) for rank in miss]
    return n, exact, diffs


def with_readiness(d: dict) -> dict:
    """The record with the RL unit's weapon readiness as Princess saw it
    (``ranges.eweap`` as the RL unit's ``eweap``, what ``attach_states``
    stores since T-206; a collection made before it holds the logged flags
    in ``ranges`` only)."""
    g = d.get("ranges") or {}
    if "eweap" in d["rl"] or not g.get("eweap"):
        return d
    return dict(d, rl=dict(d["rl"], eweap=g["eweap"]))


def as_collected(d: dict) -> dict:
    """The record with the RL unit rebuilt from its observation alone (before
    its move: no ``eweap``), as before T-206."""
    return dict(d, rl={k: v for k, v in d["rl"].items() if k != "eweap"})


def readiness_differs(d: dict) -> bool:
    """Does Java's readiness turn out a weapon of the RL unit that its
    observation calls usable (a fall or water entry in its own move)?"""
    import tests.test_princess_longrange as tl
    from megamek_gym.reward import weapon_unusable
    d = with_readiness(d)
    if "eweap" not in d["rl"]:
        return False

    def out(rec):
        o = tl._units(rec)[1].to_obs_dict()
        return [weapon_unusable(w, o) for w in o["weapons"]], o.get("ams_ready")

    return out(as_collected(d)) != out(d)


def compare_decision(d: dict) -> dict:
    """The sim's decision on a stored state against Java's ranks, as is and
    with the logged cached ranges imposed on the moved-enemy estimates."""
    import pytest
    import tests.test_princess_hazard as th
    from megamek_gym.sim import princess
    skip, choice, opp, obs, keys_fn = th._sim_decision(d)
    if skip:
        return {"skip": skip}
    n, exact, diffs = _ranks(d, choice, opp, choice.keys)
    res = {"skip": None, "n": n, "exact": exact, "diffs": diffs}
    g = d.get("ranges")
    if g is None:
        return res
    as_moved = d["rl_moved"] or d["rl_immobile"]
    orig = princess._sum_weapon_damage

    def cached(unit_obs, dist):
        cap = g["mrange"] if unit_obs is obs else g["erange"]
        return 0.0 if dist > cap else orig(unit_obs, dist)

    if as_moved:
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(princess, "_sum_weapon_damage", cached)
            keys = keys_fn(choice.paths)
        n2, exact2, diffs2 = _ranks(d, choice, opp, keys)
    else:
        n2, exact2, diffs2 = n, exact, diffs
    res.update(n_cache=n2, exact_cache=exact2, diffs_cache=diffs2)
    return res


def cmd_compare(args) -> int:
    rows = []
    for f in args.raw:
        rows += json.loads(gzip.decompress(Path(f).read_bytes()))["decisions"]
    tally = Counter()
    listed = []
    for d in rows:
        g = d.get("ranges")
        if g is None:
            tally["no range record"] += 1
            continue
        moved = d["rl_moved"] or d["rl_immobile"]
        e_stale = g["erange"] != g["erange0"]
        m_stale = g["mrange"] != g["mrange0"]
        cls = ("enemy range stale" if e_stale else "") + (" own range stale" if m_stale else "")
        cls = cls.strip() or "cached = live"
        tally[f"decisions: {cls}"] += 1
        if e_stale and g["erange"] == 0:
            tally["decisions: enemy range cached 0"] += 1
        ready = readiness_differs(d)
        tally["decisions: Java's readiness turns out an RL weapon the observation calls usable"] += ready
        if (args.flagged and cls == "cached = live" and g["erange0"] and g["mrange0"]
                and not ready):
            continue
        if cls == "cached = live" and not (g["erange0"] and g["mrange0"]):
            cls = "cached = live, a range 0"
        if ready:
            cls += ", readiness differs"
        # the RL unit as she saw it (T-206), or rebuilt from its observation
        d = as_collected(d) if args.as_collected else with_readiness(d)
        r = compare_decision(d)
        if r["skip"]:
            tally[f"{cls}: not compared ({r['skip']})"] += 1
            continue
        tag = f"{cls}, {'moved' if moved else 'unmoved'} enemy"
        tally[f"{tag}: compared"] += 1
        tally[f"{tag}: every rank exact"] += r["exact"] == r["n"]
        tally[f"{tag}: every rank exact with the cached ranges"] += r["exact_cache"] == r["n_cache"]
        tally[f"{tag}: end states"] += r["n"]
        tally[f"{tag}: end states exact"] += r["exact"]
        tally[f"{tag}: end states exact with the cached ranges"] += r["exact_cache"]
        if not cls.startswith("cached = live") or r["exact"] != r["n"]:
            listed.append((d["scenario"], d["unit"].split()[0], d["seed"], d["round"], d["k"],
                           "moved" if moved else "unmoved", g["erange"], g["erange0"], g["mrange"],
                           g["mrange0"], f"{r['exact']}/{r['n']}", f"{r['exact_cache']}/{r['n_cache']}",
                           sorted({round(x, 3) for x in r["diffs"]})[:4]))
    for k in sorted(tally):
        print(f"{k:70s} {tally[k]}")
    print("\nscenario unit seed round k enemy erange erange0 mrange mrange0 exact exact(cache) diffs")
    for row in listed:
        print(*row)
    return 0


def selected(d: dict) -> str | None:
    """The class a collected decision is kept in the fixture for (None: not
    kept): Java's readiness of an RL weapon is not its observation's
    (``readiness``), or a live maximum weapon range is 0 (``range 0``), or a
    cached range is not the live one (``stale``)."""
    g = d.get("ranges")
    if g is None:
        return None
    if readiness_differs(d):
        return "readiness"
    if not (g["erange0"] and g["mrange0"]):
        return "range 0"
    if g["erange"] != g["erange0"] or g["mrange"] != g["mrange0"]:
        return "stale"
    return None


def cmd_build(args) -> int:
    """The fixture of tests/test_princess_readiness.py: the collected
    decisions ``selected`` keeps, the RL unit with Java's readiness
    (``with_readiness``)."""
    rows, metas = [], []
    for f in args.raw:
        raw = json.loads(gzip.decompress(Path(f).read_bytes()))
        rows += raw["decisions"]
        metas.append(raw["meta"])
    keep = []
    n = Counter()
    for d in rows:
        cls = selected(d)
        n[cls] += 1
        if cls is not None:
            keep.append(dict(with_readiness(d), cls=cls))
    keep.sort(key=lambda r: (r["scenario"], r["unit"], r["seed"], r["round"], r["k"]))
    meta = {"source": "tools/validation/princess_range_cache.py build",
            "megamek_git": sorted({m["megamek_git"] for m in metas}),
            "scenarios": metas[0]["scenarios"], "max_rounds": metas[0]["max_rounds"],
            "collected": len(rows), "compact_of": [Path(f).name for f in args.raw]}
    Path(args.out).write_bytes(gzip.compress(json.dumps({"meta": meta, "decisions": keep},
                                                        separators=(",", ":")).encode(), mtime=0))
    print(dict(n), f"-> {len(keep)} decisions, {args.out} ({Path(args.out).stat().st_size / 1e3:.0f} kB)")
    return 0


def cmd_explain(args) -> int:
    """Per decision not rank-exact (with Java's readiness): each end state
    whose Java rank is not among the sim's, with its hex, movement type,
    Java - sim and the sim path's success probability (her fall shame is
    500 x (1 - p): a difference of 42 is one roll at 0.916 counted on one side
    only)."""
    import tests.test_princess_hazard as th
    rows = []
    for f in args.raw:
        rows += json.loads(gzip.decompress(Path(f).read_bytes()))["decisions"]
    want = tuple(args.ident.split(",")) if args.ident else None
    for d in rows:
        ident = (d["scenario"], d["unit"].split()[0], d["seed"], d["round"], d["k"])
        if want and tuple(str(v) for v in ident) != want:
            continue
        d = with_readiness(d)
        skip, choice, opp, obs, _keys_fn = th._sim_decision(d)
        if skip:
            continue
        sim: dict = {}
        for m, k in zip(choice.paths, choice.keys):
            sim.setdefault(ps.sim_path_key(m, opp, obs), []).append(
                (k[0], m.get("success_probability", 1.0)))
        off = Counter()
        for packed, rank, _hz, _seq, _jump, _bldg in th._java_paths(d):
            if packed not in sim or any(r == rank for r, _p in sim[packed]):
                continue
            u = ps.unpack_path(packed)
            r, prob = min(sim[packed], key=lambda v: abs(v[0] - rank))
            off[(u["x"], u["y"], u["type"], round(rank - r, 3), round(prob, 4))] += 1
        if off:
            print(*ident, d["java"]["behavior"], f"her hex {d['opp']['x']},{d['opp']['y']}",
                  f"RL {d['rl']['x']},{d['rl']['y']}{' prone' if d['rl']['prone'] else ''}")
            for (x, y, t, diff, prob), c in sorted(off.items()):
                print(f"   ({x},{y}) {t:10s} java-sim {diff:+9.3f}  sim p {prob}  x{c}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--megamek-dir", required=True)
    c.add_argument("--scenario", action="append", required=True,
                   metavar="NAME=BOARD:RLX,RLY:OPPX,OPPY[:LOC+LOC]")
    c.add_argument("--units", nargs="+", default=["Trebuchet TBT-5S"])
    c.add_argument("--games", type=int, default=4)
    c.add_argument("--seed0", type=int, default=0)
    c.add_argument("--out", required=True)
    c.add_argument("--port", type=int, default=None,
                   help="first port (default: a block leased from the workstation's registry, else 33999)")
    c.add_argument("--lanes", type=int, default=4)
    c.add_argument("--max-rounds", type=int, default=op.DEFAULT_MAX_ROUNDS)
    c.set_defaults(fn=cmd_collect)
    m = sub.add_parser("compare")
    m.add_argument("raw", nargs="+")
    m.add_argument("--flagged", action="store_true",
                   help="only decisions with a cached range that is not the live one, a range 0, or "
                        "Java's readiness of an RL weapon not the observation's")
    m.add_argument("--as-collected", action="store_true",
                   help="rebuild the RL unit from its observation alone (before its move), as "
                        "before T-206; default: with Java's logged readiness (eweap)")
    m.set_defaults(fn=cmd_compare)
    b = sub.add_parser("build", help="write the fixture of tests/test_princess_readiness.py")
    b.add_argument("raw", nargs="+")
    b.add_argument("--out", required=True)
    b.set_defaults(fn=cmd_build)
    e = sub.add_parser("explain", help="the end states off Java's rank, per decision")
    e.add_argument("raw", nargs="+")
    e.add_argument("--ident", default=None, metavar="SCENARIO,UNIT,SEED,ROUND,K",
                   help="one decision, e.g. bridge,UrbanMech,6,6,0")
    e.set_defaults(fn=cmd_explain)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
