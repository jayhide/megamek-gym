"""Firing phases of the Java state corpus in which two planned weapons share a
bin holding fewer rounds than they need (T-961), stored for
``tests/test_ammo_bin_switch.py``.

    ammo_switch_states.py build [--src runs/java_corpus/<hash>] [--write]

A state is a corpus firing report (``tests/sim_validation/corpus.py``
``fire_states``) whose plan has at least two weapons linked
(``rl_entity.ammo_linked``) to one bin whose usable rounds
(``rl_entity.ammo_shots``) are fewer than those weapons, and whose unit is
still in the next round's first observation (Java's heat and bins after the
round; a game that ended in the round cannot say what fired). Stored as the
corpus fixture's ``fire`` state (``corpus.fixture_state``) plus ``after``, the
unit in that observation (``corpus.fixture_unit``). No JVM.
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

from tests.sim_validation import corpus as C  # noqa: E402

FIXTURE = REPO / "tests" / "data" / "ammo_switch_states.json.gz"
DEFAULT_SRC = REPO / "runs" / "java_corpus" / "6463b6e96d"


def short_bin(fr: dict) -> bool:
    """At least two plan weapons linked to one bin with fewer usable rounds."""
    ent = fr["rl_entity"]
    order = [w["weapon_index"] for w in fr.get("rl_weapons", [])]
    linked = ent.get("ammo_linked")
    shots = ent.get("ammo_shots")
    if not linked or shots is None:
        return False
    need = Counter(linked[order.index(w["weapon_index"])] for w in fr["fire_plan"]["weapons"]
                   if w["weapon_index"] in order)
    return any(b >= 0 and k >= 2 and shots[b] < k for b, k in need.items())


def scan(src: Path) -> tuple[list[dict], list[str]]:
    states, undecided = [], []
    for path in sorted((src / "games").glob("*/*.json.gz")):
        game = C.read_game(path)
        rel = f"{path.parent.name}/{path.name}"
        for i, _pre, fr in C.fire_states(game):
            if not (fr.get("fire_plan") or {}).get("weapons") or not short_bin(fr):
                continue
            eid = fr["rl_entity"]["entity_id"]
            after = next((u for o in game["obs"] if o.get("round", -1) > fr["round"]
                          for u in o.get("units") or [] if u["id"] == eid), None)
            where = f"{rel} round {fr['round']} entity {eid}"
            if after is None:
                undecided.append(where)
                continue
            st = C.fixture_state("fire", rel, game, i)
            st["after"] = C.fixture_unit(after)
            states.append(st)
    return states, undecided


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("build")
    p.add_argument("--src", default=str(DEFAULT_SRC))
    p.add_argument("--write", action="store_true")
    args = ap.parse_args(argv)
    src = Path(args.src)
    states, undecided = scan(src)
    for st in states:
        print(f"{st['g']} round {st['fr']['round']}")
    print(f"{len(states)} states; {len(undecided)} without a next observation:")
    for w in undecided:
        print("  ", w)
    if args.write:
        data = {"megamek": src.name, "states": states}
        with gzip.open(FIXTURE, "wt", compresslevel=9) as f:
            json.dump(data, f, separators=(",", ":"))
        print("->", FIXTURE, FIXTURE.stat().st_size, "bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
