"""Build ``tests/data/round_end_games.json.gz``: Java's record of a round whose
first mover was destroyed in its own move (T-012, ``tests/test_round_end.py``).

Reads the stored dual-bot corpus games (``runs/java_corpus/<hash>/games``, the
slim observations, and ``.../raw`` for the terminal observation's outcome and
final units). A game qualifies when a movement-phase observation of its last
round shows only the unit asked to move: the other unit moved first that
round and was removed from the client at the end of its move (a fall, a
breach, pushed off the board; MovePathHandler.java:2095-2099). Per game: the
units asked in the round, in order, the dead unit and the survivor, the
terminal observation's round and phase, the outcome for the survivor, and per
survivor observation of the round the slim observation (units, legal-move
list) with the dead unit's record from its own decision of the round (where it
stood when it began its fatal move).

    poetry run python tools/analysis/round_end_fixture.py [--hash 6463b6e96d] [--out PATH]
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from tests.sim_validation.corpus import main_checkout  # noqa: E402

OUT = REPO / "tests" / "data" / "round_end_games.json.gz"
DROP = ("fr", "psrs", "breaches")


def _load(path: Path) -> dict:
    with gzip.open(path, "rt") as f:
        return json.load(f)


def game_record(slim: dict, raw_path: Path, name: str) -> dict | None:
    obs = slim["obs"]
    term = obs[-1]
    if not term.get("terminated"):
        return None
    rnd = term["round"]
    moves = [o for o in obs[:-1] if o["round"] == rnd and o["phase"] == "MOVEMENT"]
    alone = [o for o in moves if len(o["units"]) == 1]
    if not alone:
        return None
    survivor = alone[0]["active_entity_id"]
    asked = [o["active_entity_id"] for o in moves]
    dead_obs = [o for o in moves if o["active_entity_id"] != survivor]
    if not dead_obs:
        return None
    dead = dead_obs[0]["active_entity_id"]
    dead_before = next(u for u in dead_obs[-1]["units"] if u["id"] == dead)
    # the raw record (outcome, final units): every set that can qualify has one
    rterm = _load(raw_path)["obs"][-1]
    final = {u["id"]: u for u in rterm.get("final_units", [])}
    outcome = rterm.get("game_outcome")
    # game_outcome is the reward's sign for player 0 (RLBotClient.notifyGameOver)
    surv_owner = final[survivor]["owner"]
    if outcome == "DRAW":
        for_survivor = "DRAW"
    else:
        won0 = outcome == "WIN"
        for_survivor = "WIN" if won0 == (surv_owner == 0) else "LOSS"
    return {
        "file": name, "board": slim["meta"]["board"], "round": rnd, "asked": asked,
        "dead": dead, "survivor": survivor,
        "end": {"round": term["round"], "phase": term["phase"]},
        "outcome_for_survivor": for_survivor,
        "final": {str(k): {"removal_condition": v.get("removal_condition"),
                           "destroyed": v.get("destroyed")} for k, v in final.items()},
        # the observation without its roll log and firing report (the
        # to-hit and roll fixtures' scans read every stored firing report)
        "states": [{"obs": {k: v for k, v in o.items() if k not in DROP}, "dead_before": dead_before}
                   for o in alone],
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hash", default="6463b6e96d", help="megamek commit of the corpus")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args(argv)
    root = main_checkout() / "runs" / "java_corpus" / args.hash
    games = []
    n_games = 0
    for path in sorted((root / "games").glob("*/*.json.gz")):
        n_games += 1
        rel = path.relative_to(root / "games")
        rec = game_record(_load(path), root / "raw" / rel, str(rel))
        if rec is not None:
            games.append(rec)
    out = {"meta": {"megamek": args.hash, "built_by": "tools/analysis/round_end_fixture.py",
                    "corpus_games": n_games, "games": len(games),
                    "states": sum(len(g["states"]) for g in games)},
           "games": games}
    with gzip.open(args.out, "wt") as f:
        json.dump(out, f, separators=(",", ":"))
    print(f"{len(games)} of {n_games} games, {out['meta']['states']} survivor states -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
