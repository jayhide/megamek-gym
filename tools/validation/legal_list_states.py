"""Fixture of the RL legal-move list fixes of 2026-11-29, cut from the Java state corpus.

    legal_list_states.py build [--games runs/java_corpus/<hash>/games] [--out tests/data/legal_list_states.json.gz]

Every corpus state of the state classes the fixes are about, with the part of
Java's record their tests compare (``tests/test_legal_list_fixes.py``); the
whole lists of a stratified sample are in ``tests/data/java_corpus_states.json.gz``
(``java_corpus.py slice``).  A state left out is counted by reason in ``meta``.

Sections (one per mechanism of docs/experiments/2026-11-29-java-state-corpus.md):

* ``prone_jump`` (mechanism 2): every decision of a prone unit with jump MP —
  the units and Java's jump moves ``[x, y, facing, mp, hexes, probability]``.
* ``prone_jump_exec``: the prone decisions after which Java's record shows the
  unit jumped (MP used = hexes + the get-up step's), or failed to get up and
  got no further turn — the piloting rolls Java made and the unit afterwards.
* ``gyro_prone`` (mechanism 11): every decision of a prone unit with a
  destroyed gyro — the units, Java's whole list ``[x, y, facing, jump, mp,
  hexes, probability]`` and, where the next observation shows a get-up roll
  of the unit, that roll and the unit afterwards.
* ``prone_water`` (mechanism 6): every decision of a prone unit (outside the
  classes above and buildings / decks) with a Java ground move whose path
  enters water — the units and those moves ``[x, y, facing, mp, hexes,
  probability, backward mask, path...]``; ``prone_water_exec``: the decisions
  after which Java's record shows a water-entry roll of the unit that got up.
* ``structure`` (mechanism 3): every decision of a unit on a bridge deck or
  a roof (Java's elevation = the deck's / the roof's) — the units and Java's
  ground (hex, facing) set ``[x, y, facing]``.
* ``bridge`` (mechanism 4): every decision of a unit off the bridge whose
  Java search reached the bridge hex over water and that is light enough to
  cross it — the units, Java's ground (hex, facing) set as a bit mask
  (``mask``: bit ``(x * height + y) * 6 + facing``, hex string), its legal
  ground moves over the bridge hex ``[mp, hexes, backward mask, path...]``
  and the end states at the bridge hex it ruled out with
  ``isMovementPossible`` ``[x, y, facing, mp, hexes]``.
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO)]

from tests.sim_validation import corpus as C  # noqa: E402

OUT = REPO / "tests" / "data" / "legal_list_states.json.gz"
_AFTER = ("x", "y", "facing", "prone", "mp_used", "delta_distance", "destroyed")


def _base(rel: str, game: dict, i: int) -> dict:
    o = game["obs"][i]
    return {"g": rel, "i": i, "board": game["meta"]["board"], "active": o["active_entity_id"],
            "units": [C.fixture_unit(u) for u in o["units"]]}


def _jumps(moves: dict) -> list[list]:
    return sorted([x, y, f, mp, hm, p] for x, y, f, j, mp, hm, p in zip(
        moves["x"], moves["y"], moves["f"], moves["j"], moves["mp"], moves["hm"], moves["p"]) if j)


def prone_jump(rel: str, game: dict, board, out: dict, skipped: Counter) -> None:
    obs = game["obs"]
    for i, o in C.move_states(game):
        u = C.active_unit(o)
        if u is None or not u["prone"] or u["mp_jump"] <= 0 or u.get("mp_used", 0) > 0:
            continue
        if C.unit_name(u) not in C.UNIT_TEMPLATES:
            continue
        if u.get("crew_unconscious"):
            skipped["prone_jump: pilot unconscious (Java lists the woken client copy's moves)"] += 1
            continue
        if board._bldg_elev[u["x"]][u["y"]] > 0:
            skipped["prone_jump: on a building hex (unit elevation not in the sim)"] += 1
            continue
        if C.rebuild_unit(u).jump_mp != u["mp_jump"]:
            skipped["prone_jump: the rebuilt unit's jump MP is not Java's (unit comparator)"] += 1
            continue
        st = _base(rel, game, i)
        st["jumps"] = _jumps(o["moves"])
        out["prone_jump"].append(st)
        # what Java's record shows of the move made from this state
        if i + 1 >= len(obs) or not st["jumps"]:
            continue
        o2 = obs[i + 1]
        u2 = next((x for x in o2.get("units", []) if x["id"] == u["id"]), None)
        psrs = [p for p in (o2.get("psrs") or []) if p["entity_id"] == u["id"]]
        if u2 is None or not psrs or psrs[0]["trigger"] != "getting up":
            continue
        d = board.hex_distance(u["x"], u["y"], u2["x"], u2["y"])
        stand = 1 if u["mp_run"] == 1 else 2
        jumped = (psrs[0]["passed"] and d > 0 and u2["delta_distance"] == d
                  and u2["mp_used"] == d + stand and [u2["x"], u2["y"], u2["facing"]] in
                  [j[:3] for j in st["jumps"]] or
                  psrs[0]["passed"] and d > 0 and u2["mp_used"] == d + stand and u2["prone"]
                  and any(p["trigger"].startswith(("landing", "entering")) for p in psrs[1:]))
        same_turn = o2.get("active_entity_id") == u["id"] and o2.get("round") == o.get("round")
        failed_once = (not psrs[0]["passed"] and len(psrs) == 1 and not same_turn
                       and u2["mp_used"] == stand and u["mp_run"] >= 2 * stand
                       and not u2.get("crew_unconscious") and not u2["destroyed"])
        if jumped or failed_once:
            ex = dict(st)
            ex.pop("jumps")
            ex["kind"] = "jumped" if jumped else "failed to get up, no further turn"
            ex["psrs"] = [{k: p[k] for k in ("trigger", "target_number", "roll", "passed")} for p in psrs]
            ex["after"] = {k: u2[k] for k in _AFTER}
            out["prone_jump_exec"].append(ex)


def _all_moves(moves: dict) -> list[list]:
    return sorted({(x, y, f, j, mp, hm, p) for x, y, f, j, mp, hm, p in zip(
        moves["x"], moves["y"], moves["f"], moves["j"], moves["mp"], moves["hm"], moves["p"])})


def gyro_prone(rel: str, game: dict, board, out: dict, skipped: Counter) -> None:
    obs = game["obs"]
    for i, o in C.move_states(game):
        u = C.active_unit(o)
        if (u is None or not u["prone"] or u["crit_state"]["gyro_hits"] < 2 or u.get("mp_used", 0) > 0
                or C.unit_name(u) not in C.UNIT_TEMPLATES):
            continue
        if u.get("crew_unconscious"):
            skipped["gyro_prone: pilot unconscious"] += 1
            continue
        st = _base(rel, game, i)
        st["moves"] = [list(m) for m in _all_moves(o["moves"])]
        o2 = obs[i + 1] if i + 1 < len(obs) else {}
        psrs = [p for p in (o2.get("psrs") or []) if p["entity_id"] == u["id"]]
        u2 = next((x for x in o2.get("units", []) if x["id"] == u["id"]), None)
        if psrs and psrs[0]["trigger"] == "getting up" and u2 is not None:
            st["psrs"] = [{k: p[k] for k in ("trigger", "target_number", "roll", "passed")} for p in psrs]
            st["after"] = {k: u2[k] for k in _AFTER}
        out["gyro_prone"].append(st)


def _wet(board, x: int, y: int) -> bool:
    return board._depth[x][y] > 0 and not board.on_bridge_deck(x, y)


def prone_water(rel: str, game: dict, board, out: dict, skipped: Counter) -> None:
    obs = game["obs"]
    for i, o in C.move_states(game):
        u = C.active_unit(o)
        if (u is None or not u["prone"] or u.get("mp_used", 0) > 0 or u.get("crew_unconscious")
                or u["crit_state"]["gyro_hits"] >= 2 or C.unit_name(u) not in C.UNIT_TEMPLATES):
            continue
        if board._bldg_elev[u["x"]][u["y"]] > 0 or board.has_bridge(u["x"], u["y"]):
            continue
        m = o["moves"]
        rows = []
        for k in range(len(m["x"])):
            flat = m["path"][k]
            if m["j"][k] or not any(_wet(board, flat[n], flat[n + 1]) for n in range(0, len(flat), 2)):
                continue
            rows.append([m["x"][k], m["y"][k], m["f"][k], m["mp"][k], m["hm"][k], m["p"][k], m["bm"][k], *flat])
        if not rows:
            continue
        st = _base(rel, game, i)
        st["wet_moves"] = sorted(rows)
        out["prone_water"].append(st)
        o2 = obs[i + 1] if i + 1 < len(obs) else {}
        psrs = [p for p in (o2.get("psrs") or []) if p["entity_id"] == u["id"]]
        u2 = next((x for x in o2.get("units", []) if x["id"] == u["id"]), None)
        if (u2 is not None and psrs and psrs[0]["trigger"] == "getting up" and psrs[0]["passed"]
                and any(p["trigger"].startswith("entering Depth") for p in psrs[1:])
                and u2["mp_used"] != u2["delta_distance"] + (1 if u["mp_run"] == 1 else 2)):
            ex = _base(rel, game, i)
            ex["psrs"] = [{k: p[k] for k in ("trigger", "target_number", "roll", "passed")} for p in psrs]
            ex["after"] = {k: u2[k] for k in _AFTER}
            out["prone_water_exec"].append(ex)


def structure(rel: str, game: dict, board, out: dict, skipped: Counter) -> None:
    for i, o in C.move_states(game):
        u = C.active_unit(o)
        if u is None or u.get("mp_used", 0) > 0 or C.unit_name(u) not in C.UNIT_TEMPLATES:
            continue
        where = C.level_tag(u, board)
        if where not in ("on-deck", "on-roof"):
            continue
        if u.get("crew_unconscious"):
            skipped["structure: pilot unconscious"] += 1
            continue
        m = o["moves"]
        st = _base(rel, game, i)
        st["where"] = where
        st["ground"] = sorted({(x, y, f) for x, y, f, j in zip(m["x"], m["y"], m["f"], m["j"]) if not j})
        out["structure"].append(st)


def bridge(rel: str, game: dict, board, out: dict, skipped: Counter) -> None:
    spans = {(x, y) for x in range(board.width) for y in range(board.height)
             if board._bridge_cf[x][y] > 0 and board._depth[x][y] > 0}
    if not spans:
        return
    for i, o in C.move_states(game):
        u = C.active_unit(o)
        if (u is None or u.get("mp_used", 0) > 0 or u.get("crew_unconscious")
                or C.unit_name(u) not in C.UNIT_TEMPLATES or (u["x"], u["y"]) in spans):
            continue
        if C.level_tag(u, board) or u["crit_state"]["gyro_hits"] >= 2:
            continue
        if any(u["weight"] + 10 > board._bridge_cf[x][y] for x, y in spans):
            continue
        pre, m = o.get("pre"), o["moves"]
        if not pre or not any((x, y) in spans for x, y in zip(pre["x"], pre["y"])):
            continue
        st = _base(rel, game, i)
        bits = 0
        for x, y, f, j in zip(m["x"], m["y"], m["f"], m["j"]):
            if not j:
                bits |= 1 << ((x * board.height + y) * 6 + f)
        st["mask"] = "%x" % bits
        over = []
        for k in range(len(m["x"])):
            flat = m["path"][k]
            if not m["j"][k] and any((flat[n], flat[n + 1]) in spans for n in range(0, len(flat), 2)):
                over.append([m["mp"][k], m["hm"][k], m["bm"][k], *flat])
        st["over"] = sorted(over)
        t = pre["verdicts"]
        st["ruled_out"] = sorted([x, y, f, mp, hm] for x, y, f, j, mp, hm, v in zip(
            pre["x"], pre["y"], pre["f"], pre["j"], pre["mp"], pre["hm"], pre["s"])
            if (x, y) in spans and not j and t[v] == "illegal: isMovementPossible")
        out["bridge"].append(st)


SECTIONS = (prone_jump, gyro_prone, prone_water, structure, bridge)


def cmd_build(args) -> int:
    root = Path(args.games)
    out: dict = {"prone_jump": [], "prone_jump_exec": [], "gyro_prone": [], "prone_water": [],
                 "prone_water_exec": [], "structure": [], "bridge": []}
    skipped: Counter = Counter()
    megamek = set()
    for f in sorted(root.rglob("*.json.gz")):
        game = C.read_game(f)
        if not any(o.get("moves") for o in game["obs"]):
            continue
        megamek.add(game["meta"].get("megamek"))
        board = C.board_for(game["meta"]["board"])
        rel = str(f.relative_to(root))
        for section in SECTIONS:
            section(rel, game, board, out, skipped)
    out["meta"] = {"megamek": sorted(m for m in megamek if m), "skipped": dict(sorted(skipped.items())),
                   "n": {k: len(v) for k, v in out.items()}}
    with gzip.GzipFile(args.out, "wb", mtime=0) as gz:
        gz.write(json.dumps(out, separators=(",", ":"), sort_keys=True).encode())
    print(f"{args.out}: {out['meta']['n']} ({Path(args.out).stat().st_size} bytes)")
    for k, n in out["meta"]["skipped"].items():
        print(f"  skipped {n:5d}  {k}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("build")
    p.add_argument("--games", default=str(C.main_checkout() / "runs" / "java_corpus" / "6463b6e96d" / "games"),
                   help="the corpus games (megamek 6463b6e96d since T-208 P3; ce1c938d5f before)")
    p.add_argument("--out", default=str(OUT))
    args = ap.parse_args(argv)
    return {"build": cmd_build}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
