"""Java's line of sight, intervening-terrain modifier and partial cover between
meks off the hex surface (prone, in water, on a bridge deck), from the per-weapon
``firing_report`` of recorded Java games; the fixture of tests/test_water_cover.py.

Input: game records with the observations kept (``obs``: ``units`` and
``firing_report`` per observation): the raw games of the Java state corpus
(``runs/java_corpus/<megamek>/raw/<set>/*.json.gz``, ``java_corpus.py collect
--raw``; board and megamek commit from each game's ``meta``; games on other
boards than BattleForce 2 and Woodland are skipped), or outcome_parity ``.jsonl``
records as the first fixture used (megamek ce1c938d5f, board from the file
name prefix ``bf2_*`` / ``woodland_*``).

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

usage: poetry run python tools/validation/water_los_states.py OUT.json.gz IN [IN2 ...]
   e.g. ... tests/data/water_los_states.json.gz runs/java_corpus/6463b6e96d/raw/{ac10,topup,water}/*.json.gz
"""
from __future__ import annotations

import gzip
import json
import re
import sys
from pathlib import Path

BOARDS = {"bf2": "Map Set 6/16x17 BattleForce 2", "woodland": "Map Set 6/16x17 Woodland"}
_TERM = re.compile(r"([+-]) (\d+) \(([^)]*)\)")


_WATER_COVER = "target has partial cover (water)"


def verdict(desc: str) -> tuple[bool, int, bool, bool] | None:
    """(line of sight, terrain modifier, the line's partial cover, the water's
    own +1) from a Java to-hit description, or None when it says nothing about
    the line. The water's "target has partial cover (water)" (the depth-1
    water the target stands in, when the line gives no cover:
    ComputeTerrainMods.java:256-295) is not the line's."""
    if desc.startswith("LOS blocked"):
        return False, 0, False, False
    if not desc or not desc[0].isdigit():
        return None
    mod = sum(int(n) * (1 if s == "+" else -1)
              for s, n, text in _TERM.findall(desc) if "woods" in text)
    water = _WATER_COVER in desc
    return True, mod, "target has partial cover" in desc.replace(_WATER_COVER, ""), water


def _off_surface(board, x: int, y: int, prone: bool) -> bool:
    return prone or board.water_depth(x, y) > 0 or board.has_bridge(x, y)


def _games(path: str):
    """(board name, game) of one input file: a corpus game or a ``.jsonl``."""
    if path.endswith(".json.gz"):
        with gzip.open(path, "rt") as f:
            g = json.load(f)
        yield g["meta"]["board"], {"obs": g["obs"], "seed": g["meta"].get("seed"),
                                   "megamek": g["meta"].get("megamek")}
        return
    board_name = BOARDS[Path(path).name.split("_")[0]]
    for line in open(path):
        yield board_name, json.loads(line)


def collect(paths: list[str]) -> list[dict]:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import outcome_parity as op
    records: dict[tuple, dict] = {}
    boards = {}
    collect.megamek = set()
    for path in paths:
        for board_name, g in _games(path):
            if board_name not in BOARDS.values():
                continue
            if board_name not in boards:
                boards[board_name] = op._sim_board(board_name)
            board = boards[board_name]
            collect.megamek.add(g.get("megamek") or "ce1c938d5f")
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
                                   "cover": seen[2], "water": seen[3]}
                            old = records.get(key)
                            if old is not None and (old["los"], old["mod"], old["cover"], old["water"]) != seen:
                                raise ValueError(f"{key}: Java gives {old} and {seen}")
                            if old is None:
                                rec["n"] = 0
                                records[key] = rec
                            records[key]["n"] += 1
    return sorted(records.values(), key=lambda r: (r["board"], r["attacker"], r["target"]))


def main() -> None:
    out, paths = sys.argv[1], sys.argv[2:]
    recs = collect(paths)
    def _src(p: str) -> str:
        if not p.endswith(".json.gz"):
            return Path(p).name
        parts = Path(p).resolve().parent.parts
        return "/".join(parts[parts.index("runs"):]) if "runs" in parts else str(Path(p).parent)
    sources = sorted({_src(p) for p in paths})
    meta = {"source": sources, "megamek": sorted(collect.megamek),
            "note": "tools/validation/water_los_states.py"}
    with gzip.open(out, "wt") as f:
        json.dump({"meta": meta, "records": recs}, f, separators=(",", ":"))
    print(f"{len(recs)} pairs ({sum(r['n'] for r in recs)} firing reports) -> {out}")


if __name__ == "__main__":
    main()
