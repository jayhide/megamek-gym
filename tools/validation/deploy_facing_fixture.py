"""Stored Java starts -> ``tests/data/java_deploy_facings.json`` (T-880).

Every Java game record that carries the bridge's ``deployment_state`` (both
units' hex and facing as the first movement phase opens, before anyone moved)
gives one start: board, harness mode, the two hexes and the two facings Java
deployed them with. Identical starts are merged with a count and the record
sets they come from. ``tests/test_deploy_facings.py`` checks the sim's
deployment against every row.

Record sets read (under ``--runs``):

- ``java_corpus/<sha>/raw/<set>/*.json.gz``: dual-bot games (both units are
  ``RLBotClient`` s, ``opponentType rl``): mode ``dual``;
- ``outcome_parity/checkpoint-parity-1217-treb-desert/java_games/*.json.gz``:
  single-bot games against the real Princess (the T-083 pilot): mode
  ``princess``; the RL hex is the record's ``starts[0]``.

    deploy_facing_fixture.py [--runs runs] [--out tests/data/java_deploy_facings.json]
"""
from __future__ import annotations

import argparse
import glob
import gzip
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

#: The pilot's board (its checkpoint config; the records leave the board out)
PILOT = ("outcome_parity/checkpoint-parity-1217-treb-desert", "Map Set 3/16x17 Desert Mountain 2")


def _deployment(observations) -> list[dict] | None:
    for o in observations:
        dep = o.get("deployment_state") if isinstance(o, dict) else None
        if dep:
            return dep
    return None


def _row(board: str, mode: str, rl_hex, dep: list[dict]) -> dict:
    rl = next(u for u in dep if (u["x"], u["y"]) == tuple(rl_hex))
    opps = [u for u in dep if u is not rl]
    if len(opps) != 1:
        raise ValueError(f"expected one opponent, got {len(opps)}")
    op = opps[0]
    return {"board": board, "mode": mode, "rl": [rl["x"], rl["y"]], "opp": [op["x"], op["y"]],
            "rl_facing": rl["facing"], "opp_facing": op["facing"]}


def collect(runs: Path) -> list[dict]:
    rows: list[tuple[dict, str]] = []
    for f in sorted(glob.glob(str(runs / "java_corpus" / "*" / "raw" / "*" / "*.json.gz"))):
        d = json.load(gzip.open(f))
        dep = _deployment(d["obs"])
        if dep is None:
            continue
        m = d["meta"]
        if not str(m.get("driver", "")).startswith("dual"):
            raise ValueError(f"{f}: not a dual-bot record ({m.get('driver')!r})")
        src = str(Path(f).parent.relative_to(runs))
        rows.append((_row(m["board"], "dual", m["rl_start"], dep), src))
    pilot_dir, pilot_board = PILOT
    for f in sorted(glob.glob(str(runs / pilot_dir / "java_games" / "*.json.gz"))):
        d = json.load(gzip.open(f))
        dep = _deployment([x["obs"] for x in d["decisions"]])
        if dep is None:
            continue
        rows.append((_row(pilot_board, "princess", d["record"]["starts"][0], dep), pilot_dir))
    merged: dict[str, dict] = {}
    for row, src in rows:
        key = json.dumps(row, sort_keys=True)
        m = merged.setdefault(key, {**row, "n": 0, "sources": []})
        m["n"] += 1
        if src not in m["sources"]:
            m["sources"].append(src)
    return sorted(merged.values(), key=lambda r: (r["mode"], r["board"], r["rl"], r["opp"]))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    ap.add_argument("--out", default=str(ROOT / "tests" / "data" / "java_deploy_facings.json"))
    args = ap.parse_args(argv)
    rows = collect(Path(args.runs))
    with open(args.out, "w") as fh:
        fh.write("[\n" + ",\n".join(json.dumps(r, sort_keys=True) for r in rows) + "\n]\n")
    games = Counter()
    for r in rows:
        games[r["mode"]] += r["n"]
    print(f"{len(rows)} distinct starts from {sum(games.values())} games {dict(games)} -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
