"""Where sim games end: the phase of the ``Game._check_game_end`` call that
ended each game of the parity gate's reference cells (T-012,
docs/experiments/2026-12-17-t012-round-end.md).

Java checks victory only in the END phase (TWPhaseEndManager END). Until
T-012 the sim also ended a game in the movement phase, right after a unit was
destroyed or pushed off the board; since then every game ends at the end of
its round (or at the round limit), and a run of this tool says so (every
movement-phase site at 0). This plays every cell of
``tools/validation/parity_reference.json`` in the sim (seeds 0..sim_games-1,
the gate's scripted policies, ``outcome_parity.play_sim_game``), wraps
``Game._check_game_end`` to record the call site that first returned True,
and counts:

* by site: end of the round (after the heat phase), the RL unit's own move
  (moving first), an opponent's move (``_move_all_opponents``), the movement
  phase's end (its piloting rolls), the round limit (truncated);
* for the movement-phase endings: the outcome, and how the unit that left
  went (``outcome_parity.end_cause``: the loser's cause; ``both:a+b`` for a
  DRAW), asserted to add up to the movement-phase total;
* by cell group (arm, board): the movement-phase share.

Per game (``--json``): cell, seed, site, outcome, cause, the game's rounds,
the RL decisions (``Game.step`` calls), those taken with every enemy
destroyed, and the game's seconds. ``--compare BASE NEW`` joins two such
files (e.g. a tree before and after T-012) by cell and seed: outcome changes
by group, unit and board, extra decisions, rounds, time.

Sim only, no JVM. Sites are named from the source (the statement before each
``if self._check_game_end():`` in ``game.py``), not by line number.

    poetry run python tools/analysis/game_end_sites.py --workers 3 [--json out.json]
    poetry run python tools/analysis/game_end_sites.py --compare base.json new.json
"""

from __future__ import annotations

import argparse
import inspect
import json
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools" / "validation"))

import outcome_parity as op  # noqa: E402

REFERENCE = REPO / "tools" / "validation" / "parity_reference.json"

# the statement before a game.py check -> the site's name
_BEFORE = (("_resolve_heat(", "end of round"),
           ("_resolve_movement_end(", "movement end"),
           ("_move_all_opponents(", "opponent move"),
           ("_move_rl(", "rl move"))
MOVEMENT_SITES = ("rl move", "opponent move", "movement end")


def game_py_sites() -> dict[int, str]:
    """game.py line of every ``if self._check_game_end():`` -> its site name:
    the nearest preceding call among ``_BEFORE``."""
    from megamek_gym.sim import game
    lines = inspect.getsource(game).splitlines()
    out = {}
    for i, line in enumerate(lines):
        if re.match(r"\s*if self\._check_game_end\(\):", line):
            for j in range(i - 1, -1, -1):
                hit = next((name for pat, name in _BEFORE if pat in lines[j]), None)
                if hit:
                    out[i + 1] = hit
                    break
            else:
                raise AssertionError(f"game.py:{i + 1}: no phase call before the check")
    return out


def _worker(task):
    cid, cell, seeds = task
    from megamek_gym.sim import game as game_mod
    sites = game_py_sites()
    orig = game_mod.Game._check_game_end
    state: dict = {}

    def check(self):
        ended = orig(self)
        if ended and "site" not in state:
            f = sys._getframe(1)
            fname = Path(f.f_code.co_filename).name
            if fname == "game_movement.py" and f.f_code.co_name == "_move_all_opponents":
                state["site"] = "opponent move"
            elif fname == "game.py" and f.f_lineno in sites:
                state["site"] = sites[f.f_lineno]
            else:
                state["site"] = f"unknown {fname}:{f.f_code.co_name}:{f.f_lineno}"
        return ended

    orig_step = game_mod.Game.step

    def step(self, *a, **kw):
        if not (self.terminated or self.truncated):
            state["decisions"] = state.get("decisions", 0) + 1
            # a decision with every enemy destroyed: the RL unit asked after
            # the opponents' opening move destroyed them (T-012)
            state["extra"] = state.get("extra", 0) + all(o.destroyed for o in self.opp_units)
        return orig_step(self, *a, **kw)

    game_mod.Game._check_game_end = check
    game_mod.Game.step = step
    out = []
    try:
        for s in seeds:
            state.clear()
            t0 = time.perf_counter()
            rec = op.play_sim_game(cell, s)
            secs = time.perf_counter() - t0
            site = state.get("site") or ("truncated" if rec["truncated"] else "no end")
            outcome = rec["reported_outcome"] or rec["outcome"]
            end = rec["end"]
            cause = {"LOSS": end["rl"], "WIN": end["opp"]}.get(outcome, f"both:{end['rl']}+{end['opp']}")
            out.append((cid, s, site, outcome, cause, rec["rounds"], state.get("decisions", 0),
                        state.get("extra", 0), round(secs, 4)))
    finally:
        game_mod.Game._check_game_end = orig
        game_mod.Game.step = orig_step
    return out


def group_of(cell: dict) -> str:
    board = cell["board"].split("/")[-1].split(" ", 1)[-1]
    return f"{cell['arm']} {board}"


def compare(base_path: str, new_path: str) -> int:
    """Join two ``--json`` files by (cell, seed): what changed."""
    ref = json.loads(REFERENCE.read_text())
    base = {(r[0], r[1]): r for r in json.loads(Path(base_path).read_text())}
    new = {(r[0], r[1]): r for r in json.loads(Path(new_path).read_text())}
    assert base.keys() == new.keys(), "the two runs played different games"
    changed: Counter = Counter()
    by_group: dict = defaultdict(Counter)
    by_unit_board: dict = defaultdict(Counter)
    rounds_diff = 0
    for k in sorted(base):
        b, n = base[k], new[k]
        cell = ref["cells"][k[0]]["cell"]
        g = group_of(cell)
        ub = f"{cell['rl_unit'].split()[0]} {cell['board'].split('/')[-1].split(' ', 1)[-1]}"
        by_group[g]["games"] += 1
        by_unit_board[ub]["games"] += 1
        by_group[g]["base_movement_end"] += b[2] in MOVEMENT_SITES
        by_unit_board[ub]["base_movement_end"] += b[2] in MOVEMENT_SITES
        if b[3] != n[3]:
            t = f"{b[3]}->{n[3]}"
            changed[t] += 1
            by_group[g][t] += 1
            by_unit_board[ub][t] += 1
        rounds_diff += b[5] != n[5]
        for key, i in (("decisions", 6), ("extra", 7)):
            by_group[g][f"{key}_base"] += b[i]
            by_group[g][f"{key}_new"] += n[i]
    tb = sum(r[8] for r in base.values())
    tn = sum(r[8] for r in new.values())
    db = sum(r[6] for r in base.values())
    dn = sum(r[6] for r in new.values())
    print(f"games {len(base)}; outcome changes {sum(changed.values())}: "
          + ", ".join(f"{k} {v}" for k, v in changed.most_common()))
    print(f"games whose round count changed: {rounds_diff}")
    print(f"decisions {db} -> {dn} (+{dn - db}; with every enemy destroyed: "
          f"{sum(r[7] for r in new.values())})")
    print(f"seconds {tb:.0f} -> {tn:.0f} ({100 * (tn / tb - 1):+.1f} %); "
          f"per decision {1000 * tb / db:.2f} -> {1000 * tn / dn:.2f} ms")
    for title, table in (("group", by_group), ("unit, board", by_unit_board)):
        print(f"by {title}:")
        for g, c in sorted(table.items()):
            moves = ", ".join(f"{k} {v}" for k, v in sorted(c.items()) if "->" in k)
            extra = (f"; decisions +{c['decisions_new'] - c['decisions_base']}"
                     if "decisions_new" in c else "")
            print(f"  {g:28s} {c['games']:5d} games, {c['base_movement_end']:5d} ended in movement "
                  f"before; changed: {moves or '-'}{extra}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--chunk", type=int, default=50)
    ap.add_argument("--json", default=None, help="write the per-game rows here")
    ap.add_argument("--compare", nargs=2, metavar=("BASE", "NEW"), default=None,
                    help="join two --json files by cell and seed and report the changes")
    args = ap.parse_args(argv)
    if args.compare:
        return compare(*args.compare)

    ref = json.loads(REFERENCE.read_text())
    tasks = []
    for cid, c in sorted(ref["cells"].items()):
        seeds = list(range(c["sim_games"]))
        tasks += [(cid, c["cell"], seeds[i:i + args.chunk]) for i in range(0, len(seeds), args.chunk)]
    tasks.sort(key=lambda t: ("downtown" not in t[0], t[0]))
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for f in as_completed([pool.submit(_worker, t) for t in tasks]):
            rows += f.result()
    total = sum(c["sim_games"] for c in ref["cells"].values())
    assert len(rows) == total, (len(rows), total)

    sites = Counter(r[2] for r in rows)
    unknown = {s: n for s, n in sites.items() if s not in (*MOVEMENT_SITES, "end of round", "truncated")}
    assert not unknown, f"games ended at an unnamed site: {unknown}"
    mv = [r for r in rows if r[2] in MOVEMENT_SITES]
    outcomes = Counter(r[3] for r in mv)
    causes = Counter(r[4] for r in mv)
    assert sum(sites.values()) == total
    assert sum(outcomes.values()) == sum(causes.values()) == len(mv), "causes do not add up"

    print(f"games {total} in {len(ref['cells'])} cells")
    for s in ("end of round", "truncated", *MOVEMENT_SITES):
        print(f"  {s:15s} {sites[s]:6d}")
    print(f"movement phase {len(mv)} ({100 * len(mv) / total:.1f} %): "
          + ", ".join(f"{k} {v}" for k, v in sorted(outcomes.items())))
    print("  by how the unit left: " + ", ".join(f"{k} {v}" for k, v in causes.most_common()))
    groups: dict = defaultdict(lambda: [0, 0])
    for cid, _s, site, *_ in rows:
        g = group_of(ref["cells"][cid]["cell"])
        groups[g][0] += site in MOVEMENT_SITES
        groups[g][1] += 1
    for g, (k, n) in sorted(groups.items()):
        print(f"  {g:24s} {k:5d} / {n:5d} = {100 * k / n:.1f} %")
    if args.json:
        Path(args.json).write_text(json.dumps(rows))
    return 0


if __name__ == "__main__":
    # A workstation job: waits for room in the memory budget, runs capped (megamek_gym/workstation.py).
    from megamek_gym import workstation
    workstation.ensure_job("tool", default_workers=3, base_gb=2, per_worker_gb=0.3)
    sys.exit(main())
