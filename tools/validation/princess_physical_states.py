"""Real-Princess physical-damage terms per ranked path, stored for the sim's test.

Java's Princess scores her own kick (``BasicPathRanker.calculateMyKickDamagePotential``),
the enemy's kick against her (``calculateKickDamagePotential``) and, when the
enemy has not moved, the enemy flanking and kicking her (``canFlankAndKick``)
per path. None of these is in the stock ``[rl-princess-debug]`` line except the
chosen path's own-kick value, so this tool turns on the bridge's ``rl.debug.physk``
dump (megamek ``RLDebug``, main since 2026-11-25; the tool sets
``MEGAMEK_RL_DEBUG=physk`` for its JVMs): ``BasicPathRanker.rlPhysDump``, called
by ``Princess.calculateMoveTurn`` after ranking; logging only, the ranking is
unchanged, and off by default. Per decision the hook logs

- ``[rl-phys-state]``: both units' state as Princess sees it (position, facing,
  secondary facing, elevation, prone, immobile, hip critical, weight, piloting,
  right-leg actuators, the enemy's movement type and ``delta_distance``, whether
  she evaluates the enemy as moved) and the light / heavy / ultra woods counts
  of ``LosEffects.calculateLOS`` both ways between the units' current hexes;
- ``[rl-phys-path]``: every ranked path ending within one hex of the enemy, and
  in an unmoved-enemy decision every path with a flank-kick term: end hex,
  facing, hexes moved, movement type, final prone, jump, MP, the three terms,
  both kick to-hit numbers, rank and expected damage;
- ``[rl-phys-ends]`` (unmoved-enemy decisions): every distinct end hex / facing
  of the ranked paths with its flank-kick flag;
- ``[rl-phys-enemyends]`` (unmoved-enemy decisions): the enemy's potential end
  positions ``canFlankAndKick`` looks up (``PathEnumerator.getUnitPotentialLocations``).

Games: the scripted RL policy of ``outcome_parity.py`` against the real Princess
(forced withdrawal off), Woodland mirrors. Both units' dicts of the RL unit's
observation of the round are kept (``rl``, ``opp``): the sim enumerates the
RL unit's moves for the flank term, and since upstream 9ce93f8d46 the
physical terms read both units' armor and actuators (``my`` = her best of
right kick / both punches / club, ``their`` = the enemy's priced threat; the
to-hit numbers stay the right kick's). Output: ``tests/data/princess_physical_states.json.gz``,
the fixture of ``tests/test_princess_physical.py``.

usage:
  poetry run python tools/validation/princess_physical_states.py --megamek-dir D \\
      --unit "Jenner JR7-D" --games 20 --out tests/data/princess_physical_states.json.gz \\
      [--port 28000 --lanes 4 --append --max-unmoved 40]
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools" / "validation"))

import outcome_parity as op  # noqa: E402
import princess_tie_states as pts  # noqa: E402

_STATE = re.compile(r"\[rl-phys-state\] (.*)$")
_PATH = re.compile(r"\[rl-phys-path\] (.*)$")
_ENDS = re.compile(r"\[rl-phys-ends\] (.*)$")
_ENEMY_ENDS = re.compile(r"\[rl-phys-enemyends\] (.*)$")
_END = re.compile(r"\[rl-phys-end\]")
_KV = re.compile(r"(\w+)=(\([^)]*\)|\S+)")

# compact path record: field order of the fixture's "paths" rows
PATH_FIELDS = ("x", "y", "f", "hm", "mt", "prone", "jump", "mp", "my", "my_tn", "their",
               "their_tn", "flank", "phys", "rank", "ed")


def _val(v: str):
    if v.startswith("("):
        return [int(t) for t in v[1:-1].split(",")]
    if v in ("true", "false"):
        return v == "true"
    try:
        return int(v)
    except ValueError:
        pass
    try:
        return float(v)
    except ValueError:
        return v


def _kv(s: str) -> dict:
    return {k: _val(v) for k, v in _KV.findall(s)}


def _legs(v) -> dict:
    s = str(v)
    bad = s.startswith("X")
    up, low, foot = (int(t) for t in s.lstrip("X").split(","))
    return {"bad": bad, "upper": up, "lower": low, "foot": foot}


def parse_log(log_path: Path) -> list[dict]:
    """One record per Princess decision in a hooked Java log."""
    out, cur = [], None
    for line in open(log_path, errors="replace"):
        m = _STATE.search(line)
        if m:
            st = _kv(m.group(1))
            for side in ("mrl", "erl"):
                st[side] = _legs(st[side])
            for side in ("losMe", "losThem"):
                st[side] = [int(t) for t in str(st[side]).split(",")]
            cur = {"state": st, "paths": [], "ends": None, "enemy_ends": None}
            continue
        if cur is None:
            continue
        m = _PATH.search(line)
        if m:
            p = _kv(m.group(1))
            row = [p["dest"][0], p["dest"][1], p["f"], p["hm"], p["mt"], p["prone"], p["jump"],
                   p["mp"], p["my"], p["myTn"], p["their"], p["theirTn"], p["flank"], p["phys"],
                   p["rank"], p["ed"]]
            cur["paths"].append(row)
            continue
        m = _ENEMY_ENDS.search(line)
        if m:
            if m.group(1).strip() != "null":
                cur["enemy_ends"] = sorted([int(t) for t in e.split(",")]
                                           for e in m.group(1).split(";") if e)
            continue
        m = _ENDS.search(line)
        if m:
            cur["ends"] = [[int(t) for t in e.split(",")] for e in m.group(1).split(";") if e]
            continue
        if _END.search(line):
            out.append(cur)
            cur = None
    return out


def _obs_by_round(trace) -> dict[int, tuple[dict, dict]]:
    """(the RL unit's dict, Princess's unit's dict) from the RL unit's
    movement-turn observation, per round."""
    rl_owner = trace.rl_owner_id
    out = {}
    for s in trace.steps:
        o = s.raw_obs
        if o.get("terminated") or o.get("truncated"):
            break
        units = o.get("units", [])
        rl_u = next((u for u in units if u["owner"] == rl_owner), None)
        opp_u = next((u for u in units if u["owner"] != rl_owner), None)
        if rl_u is not None and opp_u is not None and o.get("round") not in out:
            out[o["round"]] = (pts._slim(rl_u), pts._slim(opp_u))
    return out


def _lost(u: dict) -> set:
    return {a["location"] for a in u.get("armor", []) if a["internal"] == -3}


def _game_rows(trace, log: Path, unit: str, seed: int) -> list[dict]:
    decs = parse_log(log)
    obs = _obs_by_round(trace)
    per_round: dict[int, int] = {}
    for d in decs:
        per_round[d["state"]["round"]] = per_round.get(d["state"]["round"], 0) + 1
    rows = []
    for d in decs:
        r = d["state"]["round"]
        if per_round[r] != 1 or r not in obs:
            continue        # a second movement turn in the round: ambiguous order
        if not d["state"]["moved"]:
            if d["ends"] is None:
                continue
            # unmoved enemy: no physical terms of a moved enemy
            # (evaluateUnmovedEnemy), and the flank flag of every end hex /
            # facing is in "ends"
            d["paths"] = []
        row = {"unit": unit, "seed": seed, "round": r, **d}
        # both units' armor, structure and critical slots of the round (her
        # physical terms read them since upstream 9ce93f8d46: the threat's
        # crit / kill odds, the punches' arm actuators)
        row["rl"], row["opp"] = obs[r]
        # locations lost since the previous round's observation (None: no
        # observation of it): Java counts a location lost in the last damage
        # phase as not yet bad until the next ``Entity.applyDamage``
        # (Entity.java:8349-8370), which the round's dicts do not tell
        row["lost_since"] = None if r - 1 not in obs else [
            sorted(_lost(now) - _lost(before)) for now, before in zip(obs[r], obs[r - 1])]
        rows.append(row)
    return rows


def _lane(args, i: int, seeds: list[int]) -> list[dict]:
    out = []
    for s in seeds:
        for attempt in range(3):
            port = args.port + i * 10 + attempt
            try:
                tr = pts._collect(args.megamek_dir, args.unit, s, port)
            except Exception as e:  # noqa: BLE001 - a JVM hiccup: retry on the next port
                print(f"seed {s} port {port}: {type(e).__name__}: {e}", flush=True)
                continue
            log = Path(args.megamek_dir) / f"rl_java_{port}.log"
            if log.exists():
                out.extend(_game_rows(tr, log, args.unit, s))
            break
    return out


def thin(rows: list[dict], max_unmoved: int) -> list[dict]:
    """Keep every moved-enemy decision with an adjacent path and at most
    ``max_unmoved`` unmoved-enemy decisions (evenly spread), to bound the file."""
    moved = [r for r in rows if r["state"]["moved"] and r["paths"]]
    unmoved = [r for r in rows if not r["state"]["moved"]]
    if max_unmoved >= 0 and len(unmoved) > max_unmoved:
        step = len(unmoved) / max_unmoved
        unmoved = [unmoved[int(k * step)] for k in range(max_unmoved)]
    return sorted(moved + unmoved, key=lambda r: (r["unit"], r["seed"], r["round"]))


def _enable_dump() -> None:
    """Turn on the bridge's ``rl.debug.physk`` dump for the JVMs this tool starts."""
    names = [n for n in os.environ.get("MEGAMEK_RL_DEBUG", "").split(",") if n]
    if "physk" not in names:
        os.environ["MEGAMEK_RL_DEBUG"] = ",".join(names + ["physk"])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--megamek-dir", required=True)
    ap.add_argument("--unit", default="Jenner JR7-D")
    ap.add_argument("--games", type=int, default=20)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--port", type=int, default=28000)
    ap.add_argument("--lanes", type=int, default=4)
    ap.add_argument("--max-unmoved", type=int, default=40)
    ap.add_argument("--append", action="store_true")
    args = ap.parse_args(argv)
    _enable_dump()
    seeds = list(range(args.seed0, args.seed0 + args.games))
    with ThreadPoolExecutor(args.lanes) as ex:
        parts = list(ex.map(lambda i: _lane(args, i, seeds[i::args.lanes]), range(args.lanes)))
    rows = thin([r for p in parts for r in p], args.max_unmoved)
    out = Path(args.out)
    old, meta_units = [], {}
    if args.append and out.exists():
        data = json.loads(gzip.decompress(out.read_bytes()))
        old, meta_units = data["decisions"], data["meta"].get("units", {})
    meta_units[args.unit] = meta_units.get(args.unit, 0) + args.games
    meta = {"source": "tools/validation/princess_physical_states.py", "board": op.DEFAULT_BOARD,
            "rl_start": list(op.DEFAULT_RL_START), "opp_start": list(op.DEFAULT_OPP_START),
            "megamek_git": op._git_head(Path(args.megamek_dir)), "units": meta_units,
            "path_fields": list(PATH_FIELDS)}
    out.parent.mkdir(parents=True, exist_ok=True)
    data = {"meta": meta, "decisions": old + rows}
    out.write_bytes(gzip.compress(json.dumps(data, separators=(",", ":")).encode(), mtime=0))
    print(f"{len(rows)} decisions from {args.games} games -> {out} ({len(old + rows)} total)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
