"""Java's moves from street and roof starts on City (Downtown), with Java's
dice (T-950 review: a standing replay of the corpus's executed moves).

Reads the same raw Downtown games as ``building_states.py``
(``runs/java_corpus/<CORPUS>/raw/{skid,topup}``, megamek 6463b6e96d; the
``ac10`` and ``water`` sets have no Downtown game) and keeps every movement
decision of a unit that is *not* inside a building (``in_building`` false: on
the street or on a roof), standing or prone, whose move did not skid into a
building (those are ``building_states``' ``skid`` records). Each record is
``building_states``' record of the decision (the unit and the other unit
before it, both after it, the movement-phase roll log after it, Java's
building state before and after) without the legal-move list; the test
(``tests/test_street_moves_java.py``) identifies the move Java made from the
end state and the skid checks (``test_buildings_inside.inside_move``) and
replays it on Java's dice.

    python tools/validation/street_move_states.py [--write]   # tests/data/street_move_states.json.gz
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tools.validation.building_states import (  # noqa: E402
    DOWNTOWN, RAW, SETS, _board, _log, _other_done, building_diff,
)

FIXTURE = REPO / "tests" / "data" / "street_move_states.json.gz"


def records_of(game: dict, rel: str, board, counts: Counter) -> list[dict]:
    steps = game["obs"]
    out = []
    for i in range(len(steps) - 1):
        o, nxt = steps[i], steps[i + 1]
        eid = o.get("active_entity_id")
        if o.get("phase") != "MOVEMENT" or not o.get("legal_moves"):
            continue
        me = next((u for u in o["units"] if u["id"] == eid), None)
        if me is None or me.get("in_building"):
            continue
        posture = "prone" if me["prone"] else "standing"
        counts[f"{posture}: decisions"] += 1
        if any(u["chassis"] == "Pilot" for u in o["units"]):
            # an ejected MekWarrior on the board (the sim's game has meks only)
            counts[f"{posture}: left out, an ejected pilot on the board"] += 1
            continue
        log = _log(nxt)
        if any(e["kind"] == "skid_charge" and e["entity_id"] == eid for e in log["building_events"]):
            counts[f"{posture}: left out, skid into a building (building_states)"] += 1
            continue
        other = next((u for u in o["units"] if u["id"] != eid), None)
        rec = dict(id=f"{rel}:{i}", round=o["round"], before=me, other=other,
                   after={str(u["id"]): u for u in (nxt.get("units") or nxt.get("final_units") or [])},
                   roll_log=log, same_round=nxt.get("round") == o["round"],
                   terminated=bool(nxt.get("terminated")), truncated=bool(nxt.get("truncated")),
                   state=building_diff(o, board), state_after=building_diff(nxt, board))
        done, how = _other_done(steps, i, other)
        rec.update(other_done=done, other_movement_type=how, kind="street")
        out.append(rec)
    return out


def build(write: bool, megamek_dir: str, raw: Path = RAW) -> list[dict]:
    board = _board(megamek_dir)
    counts = Counter()
    records = []
    games = 0
    for s in SETS:
        for p in sorted((raw / s).glob("*.json.gz")):
            if not (p.name.startswith("dt_") or p.name.startswith("downtown_")):
                continue
            with gzip.open(p, "rt") as f:
                game = json.load(f)
            games += 1
            records += records_of(game, f"{s}/{p.name[:-8]}", board, counts)
    print(f"{games} Downtown games, {len(records)} records: {dict(sorted(counts.items()))}")
    if write:
        with gzip.open(FIXTURE, "wt", compresslevel=9) as f:
            json.dump({"source": f"runs/java_corpus/{raw.parent.name}/raw", "sets": list(SETS),
                       "board": DOWNTOWN, "games": games, "counts": dict(sorted(counts.items())),
                       "records": records}, f, separators=(",", ":"), sort_keys=True)
        print(f"wrote {FIXTURE} ({FIXTURE.stat().st_size} bytes)")
    return records


def load_fixture() -> dict:
    with gzip.open(FIXTURE, "rt") as f:
        return json.load(f)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--megamek-dir", default=str(REPO.parent / "megamek"))
    ap.add_argument("--raw", default=str(RAW), help="the raw sets (a worktree: the main checkout's runs/)")
    args = ap.parse_args()
    build(args.write, args.megamek_dir, Path(args.raw))


if __name__ == "__main__":
    main()
