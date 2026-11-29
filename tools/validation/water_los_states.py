"""Java's line of sight, intervening-terrain modifier and partial cover between
meks off the hex surface (prone, in water, on a bridge deck), from the per-weapon
``firing_report`` of recorded Java games; the fixture of tests/test_water_cover.py.

Input: game records with the observations kept (``obs``: ``units`` and
``firing_report`` per observation), e.g. the dual UrbanMech games of
docs/experiments/2026-11-28-urbanmech-ac10-fire-rate.md (outcome_parity dual
arm, megamek ce1c938d5f). Board from the file name prefix (``bf2_*``,
``woodland_*``).

Per firing report: the shooter and its target as they stood (``rl_entity`` /
``opp_entity``: hex, prone), Java's verdict from the to-hit descriptions of
the shooter's weapons: no line ("LOS blocked by ..."), else the terrain
modifier (the "+ N (... woods)" terms) and whether "target has partial cover"
is in it. Weapons Java rules out for another reason (range, arc, ammunition,
"... underwater") say nothing about the line and are skipped. Kept: pairs in
which either unit is prone, in a water hex or on a bridge hex, deduplicated
(every repeat must agree). A unit on the bridge hex is kept only when the
observation that carries the report (the next round's, before anyone moves)
puts it on the deck (elevation 0 there) -- Java
can also have a mek beneath the bridge, the sim cannot.

usage: poetry run python tools/validation/water_los_states.py OUT.json.gz IN.jsonl [IN2 ...]
"""
from __future__ import annotations

import gzip
import json
import re
import sys
from pathlib import Path

BOARDS = {"bf2": "Map Set 6/16x17 BattleForce 2", "woodland": "Map Set 6/16x17 Woodland"}
_TERM = re.compile(r"([+-]) (\d+) \(([^)]*)\)")


def verdict(desc: str) -> tuple[bool, int, bool] | None:
    """(line of sight, terrain modifier, partial cover) from a Java to-hit
    description, or None when it says nothing about the line."""
    if desc.startswith("LOS blocked"):
        return False, 0, False
    if not desc or not desc[0].isdigit():
        return None
    mod = sum(int(n) * (1 if s == "+" else -1)
              for s, n, text in _TERM.findall(desc) if "woods" in text)
    return True, mod, "target has partial cover" in desc


def _off_surface(board, x: int, y: int, prone: bool) -> bool:
    return prone or board.water_depth(x, y) > 0 or board.has_bridge(x, y)


def collect(paths: list[str]) -> list[dict]:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import outcome_parity as op
    records: dict[tuple, dict] = {}
    for path in paths:
        tag = Path(path).name.split("_")[0]
        board_name = BOARDS[tag]
        board = op._sim_board(board_name)
        for line in open(path):
            g = json.loads(line)
            for o in g["obs"]:
                fr = o.get("firing_report")
                if fr and "rl_entity" in fr and "opp_entity" in fr:
                    a, b = fr["rl_entity"], fr["opp_entity"]
                    units = {u["owner"]: u for u in o.get("units") or o.get("final_units") or []}
                    ends = []
                    for e in (a, b):
                        on_bridge = board.has_bridge(e["x"], e["y"])
                        u = units.get(e["owner"])
                        if on_bridge and not (u and (u["x"], u["y"]) == (e["x"], e["y"])
                                              and u.get("elevation") == 0):
                            ends = None
                            break
                        ends.append((e["x"], e["y"], bool(e["prone"])))
                    if ends and any(_off_surface(board, *end) for end in ends):
                        seen = None
                        for w in fr.get("rl_weapons", []):
                            if not w.get("can_fire"):
                                continue
                            v = verdict(w.get("to_hit_desc", ""))
                            if v is None:
                                continue
                            if seen is not None and v != seen:
                                raise ValueError(f"{path} seed {g['seed']} round {fr.get('round')}: "
                                                 f"weapons disagree {seen} {v}")
                            seen = v
                        if seen is not None:
                            key = (board_name, *ends[0], *ends[1])
                            rec = {"board": board_name, "attacker": list(ends[0]),
                                   "target": list(ends[1]), "los": seen[0], "mod": seen[1],
                                   "cover": seen[2]}
                            old = records.get(key)
                            if old is not None and (old["los"], old["mod"], old["cover"]) != seen:
                                raise ValueError(f"{key}: Java gives {old} and {seen}")
                            if old is None:
                                rec["n"] = 0
                                records[key] = rec
                            records[key]["n"] += 1
    return sorted(records.values(), key=lambda r: (r["board"], r["attacker"], r["target"]))


def main() -> None:
    out, paths = sys.argv[1], sys.argv[2:]
    recs = collect(paths)
    meta = {"source": [Path(p).name for p in paths], "megamek": "ce1c938d5f",
            "note": "tools/validation/water_los_states.py"}
    with gzip.open(out, "wt") as f:
        json.dump({"meta": meta, "records": recs}, f, separators=(",", ":"))
    print(f"{len(recs)} pairs ({sum(r['n'] for r in recs)} firing reports) -> {out}")


if __name__ == "__main__":
    main()
