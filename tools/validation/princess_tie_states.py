"""Real-Princess move decisions from Java games, stored for the tie-break test.

Plays Java games (scripted RL policy of ``outcome_parity.py`` against the real
Princess, forced withdrawal off) through ``tests/sim_validation/collector.py``
and rebuilds, per round, the state Princess decided her move from: her unit
before the move, the RL unit as she saw it, whether the RL unit had moved,
and what she did (hex, facing, movement type, MP, ``delta_distance`` = Java's
``MovePath.getHexesMoved``). Her logged ranking lines (``[rl-princess-top]``:
the first five paths of her ``TreeSet`` with rank, ``[rl-princess-debug]``:
the chosen path's rank and terms) are attached where they match by order and
destination. Both lines are stock RL-bridge logging (no ``MEGAMEK_RL_DEBUG``
dump needed); the heat-phase inputs ``roll_log.heat_breakdown`` that the heat
entry's runner read come from the ``rl.debug.heat`` dump (``MEGAMEK_RL_DEBUG=heat``).

The output is the fixture of ``tests/test_princess_tie_break.py``
(``TestJavaTieBreak``, collected on the old Java whose full ties went by
identity hash): on each stored state the sim ranks its own legal
moves, and where Java's move is among the sim's moves tied for the best rank
the sim's deterministic tie keys (hexes moved, expected damage) must not put
another tied move above it.

Rounds skipped: round 1 when the RL unit moves first is kept, round 1 when it
moves second is not (Princess's facing before the move is not observed),
rounds in which Princess starts prone or a second movement turn in the same
round.

usage:
  poetry run python tools/validation/princess_tie_states.py --megamek-dir D \\
      --unit "Jenner JR7-D" --games 40 --out tests/data/princess_tie_states.json.gz \\
      [--port 24000 --lanes 4 --append]

``--order RAW...`` (no games) builds the fixture of ``TestJavaTieOrder``
(``tests/data/princess_tie_order_states.json.gz``) from files collected with
``tools/validation/princess_path_states.py`` (raw, not ``--compact``: only
the raw files keep her list in its order): per decision the units, her list
as Java handed it to the ranker (``[rl-paths-in]``) as a digest of its packed
paths in order and of the same paths sorted (``order_record``), and Java's first full tie
(``[rl-paths-ranked]``: equal rank, hexes moved and expected damage, the
``RankedPath`` order since upstream ``RankedPath.compareTo`` breaks such a tie
on creation order, the earliest ranked path first).

  python tools/validation/princess_tie_states.py --order RAW... \\
      --out tests/data/princess_tie_order_states.json.gz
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

UNIT_FIELDS_DROP = ("legal_moves",)

_TOP = re.compile(r"\[rl-princess-top\] rank=(\S+) dest=\((-?\d+),(-?\d+)\) facing=(\d+)")
_DBG = re.compile(r"\[rl-princess-debug\].*?dest=\((-?\d+),(-?\d+)\) facing=(\d+) rank=(\S+)")


def _collect(megamek_dir: str, unit: str, seed: int, port: int):
    from tests.sim_validation.collector import collect_game_trace
    st = op.PolicyState(seed * 2 + 1, None, op.EPSILON)

    def action_fn(obs, moves):
        units = obs.get("units", [])
        act = obs.get("active_entity_id", -1)
        me = next((u for u in units if u["id"] == act), None)
        en = next((u for u in units if u["id"] != act), None)
        if me is None or not moves:
            return 0
        return op.policy_move(me, en, moves, st)

    return collect_game_trace(megamek_dir, port=port, max_rounds=op.DEFAULT_MAX_ROUNDS,
                              action_fn=action_fn, rl_unit=unit, opponent_unit=unit,
                              board=op.DEFAULT_BOARD,
                              rl_fixed_coords=tuple(op.DEFAULT_RL_START),
                              opponent_fixed_coords=tuple(op.DEFAULT_OPP_START),
                              firing_strategy="princess", forced_withdrawal=False)


def _slim(u: dict) -> dict:
    return {k: v for k, v in u.items() if k not in UNIT_FIELDS_DROP}


def extract_decisions(trace) -> list[dict]:
    """Princess's decision state per round from the RL client's observations:
    the observation of round r (the RL unit's movement turn) and the firing
    report of round r (carried by the observation of round r + 1)."""
    steps = [s.raw_obs for s in trace.steps]
    rl_owner = trace.rl_owner_id
    out = []
    prev_opp_state = None
    for o, n in zip(steps, steps[1:]):
        if o.get("terminated") or o.get("truncated"):
            break
        fr_now = o.get("firing_report") or {}
        if fr_now.get("opp_entity"):
            prev_opp_state = fr_now["opp_entity"]
        fr = n.get("firing_report") or {}
        oe, re_ = fr.get("opp_entity"), fr.get("rl_entity")
        if not oe or not re_ or n.get("round") != o.get("round", 0) + 1:
            continue
        units = o.get("units", [])
        rl_u = next((u for u in units if u["owner"] == rl_owner), None)
        opp_u = next((u for u in units if u["owner"] != rl_owner), None)
        if rl_u is None or opp_u is None:
            continue
        first = bool(o.get("rl_moves_first"))
        rnd = o.get("round", 0)
        if first:
            pre = (opp_u["x"], opp_u["y"], opp_u["facing"], bool(opp_u.get("prone")))
            seen = (re_["x"], re_["y"], re_["facing"])
        else:
            if prev_opp_state is None:
                continue        # round 1: her facing before the move is not observed
            pre = (prev_opp_state["x"], prev_opp_state["y"], prev_opp_state["facing"],
                   bool(prev_opp_state.get("prone")))
            seen = (rl_u["x"], rl_u["y"], rl_u["facing"])
        if pre[3] or opp_u.get("destroyed") or opp_u.get("shutdown"):
            continue
        opp_d = dict(_slim(opp_u), x=pre[0], y=pre[1], facing=pre[2], prone=False,
                     mp_used=0, delta_distance=0)
        rl_d = dict(_slim(rl_u), x=seen[0], y=seen[1], facing=seen[2])
        if first:
            # the RL unit moved before her: its move as the firing report has
            # it (the observation is from before the move: 0 MP, not moved)
            rl_d.update(mp_used=re_.get("mp_used", 0), delta_distance=re_.get("delta_distance", 0),
                        moved=re_.get("moved", "MOVE_NONE"), prone=bool(re_.get("prone", rl_u.get("prone"))))
        out.append({
            "round": rnd, "rl_moves_first": first, "opp": opp_d, "rl": rl_d,
            "java": {"x": oe["x"], "y": oe["y"], "facing": oe["facing"], "moved": oe.get("moved"),
                     "mp_used": oe.get("mp_used"), "delta_distance": oe.get("delta_distance"),
                     "prone": bool(oe.get("prone"))},
        })
    return out


def java_rankings(log_path: Path) -> list[dict]:
    """One record per Princess decision in the Java log: the top-5 lines and the
    chosen path's debug line."""
    decisions, top = [], []
    for line in open(log_path, errors="replace"):
        m = _TOP.search(line)
        if m:
            top.append({"rank": float(m.group(1)), "dest": [int(m.group(2)), int(m.group(3)),
                                                             int(m.group(4))]})
            continue
        m = _DBG.search(line)
        if m:
            decisions.append({"dest": [int(m.group(1)), int(m.group(2)), int(m.group(3))],
                              "rank": float(m.group(4)), "top": top})
            top = []
    return decisions


def attach(rows: list[dict], ranks: list[dict]) -> None:
    j = 0
    for r in rows:
        dest = [r["java"]["x"], r["java"]["y"], r["java"]["facing"]]
        k = j
        while k < len(ranks) and ranks[k]["dest"] != dest:
            k += 1
        if k < len(ranks):
            r["java_rank"] = ranks[k]
            j = k + 1


def _lane(args, i: int, seeds: list[int]) -> list[dict]:
    out = []
    for s in seeds:
        for attempt in range(3):
            port = args.port + i * 10 + attempt
            try:
                tr = _collect(args.megamek_dir, args.unit, s, port)
            except Exception as e:  # noqa: BLE001 - a JVM hiccup: retry on the next port
                print(f"seed {s} port {port}: {type(e).__name__}: {e}", flush=True)
                continue
            rows = extract_decisions(tr)
            log = Path(args.megamek_dir) / f"rl_java_{port}.log"
            if log.exists():
                attach(rows, java_rankings(log))
            for r in rows:
                r.update(seed=s, unit=args.unit)
            out.extend(rows)
            break
    return out


def order_digest(packed: list[int]) -> str:
    """The digest of a path list in order (``princess_path_states.pack_path``
    integers): the fixture keeps the order without the list."""
    import hashlib
    return hashlib.blake2b(json.dumps(packed).encode(), digest_size=8).hexdigest()


def order_record(r: dict, board) -> dict:
    """One raw ``princess_path_states`` decision for the tie-order fixture.

    ``list``: ``long`` when the decision built her long-range list (the
    bridge's ``[rl-mtc-list]`` lines: handed in, or switched to on
    ``MoveToContact``), else ``unit`` (her unit paths). ``tie_in_order``:
    every group of full ties of the ranked set comes in the order of the list
    handed in (None for a ranked path that is not in it): the reading that the
    winner of a tie is the earliest ranked path. ``top``: Java's first full
    tie, packed, in her order; ``top_damage``: its expected damage."""
    import princess_path_states as ps
    pin, rk = r["paths_in"], r["ranked"]
    pool: dict = {}
    for i, p in enumerate(pin):
        pool.setdefault(tuple(p), []).append(i)
    idx = []
    for p in rk:
        got = pool.get(tuple(p[:10]))
        idx.append(got.pop(0) if got else None)
    in_list = all(i is not None for i in idx)

    def key(p):
        return (p[10], p[4], p[11])
    tie_in_order = None
    if in_list:
        tie_in_order = all(idx[a] > idx[a - 1] for a in range(1, len(rk))
                           if key(rk[a]) == key(rk[a - 1]))
    top = [p for p in rk if key(p) == key(rk[0])] if rk else []
    o = r["opp"]
    rec = {k: r[k] for k in ("unit", "board", "seed", "round", "k", "rl_moved", "rl_immobile",
                             "rl_was")}
    for side in ("opp", "rl"):
        u = dict(r[side])
        if "crit_state" in u:
            u["crit_state"] = {k: v for k, v in u["crit_state"].items() if k != "crit_slots"}
        rec[side] = u
    packed = [ps.pack_path(p) for p in pin]
    rec.update(
        java={f: r["java"][f] for f in ("wmp", "rmp", "jmp", "behavior")},
        best=ps.pack_path(r["java"]["best"]),
        list="long" if (r.get("lr") or {}).get("lists") else "unit",
        stale=not all(ps.replays(p, o["x"], o["y"], o["facing"], board) for p in pin + rk),
        n_in=len(pin), in_digest=order_digest(packed), set_digest=order_digest(sorted(packed)),
        tie_in_order=tie_in_order,
        top=[ps.pack_path(p) for p in top], top_damage=top[0][11] if top else 0.0)
    return rec


def build_order_fixture(files: list[str], out: Path) -> int:
    from megamek_gym.config import MegaMekConfig
    from megamek_gym.sim.env import MegaMekSimEnv
    boards: dict = {}
    recs, metas = [], []
    for f in files:
        raw = json.loads(gzip.decompress(Path(f).read_bytes()))
        metas.append(raw["meta"])
        for r in raw["decisions"]:
            if r["board"] not in boards:
                boards[r["board"]] = MegaMekSimEnv._load_board(
                    MegaMekConfig(board=r["board"], backend="sim"))
            recs.append(order_record(r, boards[r["board"]]))
    recs.sort(key=lambda r: (r["board"], r["unit"], r["seed"], r["round"], r["k"]))
    meta = {"source": "tools/validation/princess_tie_states.py --order",
            "collected_with": "tools/validation/princess_path_states.py",
            "megamek_git": sorted({m.get("megamek_git") for m in metas if m.get("megamek_git")}),
            "order_of": [Path(f).name for f in files]}
    out.write_bytes(gzip.compress(json.dumps({"meta": meta, "decisions": recs},
                                             separators=(",", ":")).encode(), mtime=0))
    print(f"{len(recs)} decisions -> {out} ({out.stat().st_size / 1e3:.0f} kB)")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--megamek-dir")
    ap.add_argument("--order", metavar="RAW", nargs="+",
                    help="build the tie-order fixture --out from princess_path_states.py "
                         "collections (no games)")
    ap.add_argument("--unit", default="Jenner JR7-D")
    ap.add_argument("--games", type=int, default=40)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--port", type=int, default=24000)
    ap.add_argument("--lanes", type=int, default=4)
    ap.add_argument("--append", action="store_true")
    args = ap.parse_args(argv)
    if args.order:
        return build_order_fixture(args.order, Path(args.out))
    if not args.megamek_dir:
        ap.error("--megamek-dir is required to play games")
    seeds = list(range(args.seed0, args.seed0 + args.games))
    with ThreadPoolExecutor(args.lanes) as ex:
        parts = list(ex.map(lambda i: _lane(args, i, seeds[i::args.lanes]), range(args.lanes)))
    rows = sorted((r for p in parts for r in p), key=lambda r: (r["seed"], r["round"]))
    out = Path(args.out)
    old = []
    if args.append and out.exists():
        old = json.loads(gzip.decompress(out.read_bytes()))["decisions"]
    meta = {"source": "tools/validation/princess_tie_states.py", "board": op.DEFAULT_BOARD,
            "rl_start": list(op.DEFAULT_RL_START), "opp_start": list(op.DEFAULT_OPP_START),
            "megamek_git": op._git_head(Path(args.megamek_dir))}
    out.parent.mkdir(parents=True, exist_ok=True)
    data = {"meta": meta, "decisions": old + rows}
    out.write_bytes(gzip.compress(json.dumps(data, separators=(",", ":")).encode(), mtime=0))
    print(f"{len(rows)} decisions from {args.games} games -> {out} ({len(old + rows)} total)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
