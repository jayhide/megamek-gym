# Faster pathfinding under a game-log hash gate

Date: 2026-11-26 · Status: concluded (first reading)
Git: megamek-gym branch `fast-pathfinding` off master `56321d0` (sim = master's sim commit
`632bfc5`): gate `f052c90`, pure Python `0ed785e`, compiled `3606338`; no Java change.

## Question

How much faster can the sim's movement enumeration be made while every game stays bit-identical,
and by which technique (tighter Python, numba, Cython / a C extension)? BACKLOG row "Compiled /
optimised pathfinding under a game-log hash gate"; sized in
[2026-11-26-training-efficiency.md](2026-11-26-training-efficiency.md) §2 / §5.

## Hypothesis (written before optimising)

Prior from the efficiency entry (a prior, not a result): the four movement enumerations are
34–62 % of the Locust / Jenner / Preta step and `movement._facing_bfs_deque` holds ~30 % of the
Locust step in its own body; a compiled search at 5–10× would make the Locust / Jenner step
1.4–1.8× faster.

What I expect:
- **Tighter Python** (locals instead of attribute lookups, per-search precomputed per-hex entry
  tables for the board checks now made per step — bridge / building weight, the blocked hex,
  bridge deck, water PSR —, the Pareto check inlined, `heapq` without the 13-field tuples'
  comparisons where the sequence number already decides): **1.5–2.5× on the search, 1.15–1.35× on
  the Locust / Jenner step**, no new dependency. The Java-PQ port (`_java_pq_push` / `_pop`, pure
  Python sift loops) is the worst-hit part and has the most to gain from being inlined.
- **numba / Cython**: 5–10× on the search body, but the search returns Python tuples of paths and
  dicts keyed by tuples, which a compiled kernel must build back up; I expect the end-to-end gain
  over tightened Python to be smaller than the kernel's (~1.2–1.5× more on the step), at the cost
  of a dependency or a build step.

## Decision rule

- **Gate**: a variant counts only if `tools/validation/game_hash.py check
  tests/data/game_hashes.json` reports IDENTICAL on all 296 reference games (37 cells: the six
  units × five boards of the scoreboard retrain, plus east-west deploy, jump-as-action, sprint on
  two boards, 1v2, and the Princess-reply oracle on two boards) and the unit suite (and the
  validation suite, for anything it covers) passes unmodified. Reference recorded on the
  unmodified sim `632bfc5` and committed before any optimisation commit.
- **Merge as is**: a gated pure-Python variant that makes the Locust / Jenner step ≥ 1.10× faster
  (median of interleaved repeats, spread quoted).
- **Dependency decision**: a compiled variant that adds ≥ 1.15× on the step over the best
  pure-Python one; reported with its install / build / warm-up / fallback cost, not adopted here.
- **Close the row**: nothing gated reaches 1.10× on the step.

## Setup

- Gate tool: `tools/validation/game_hash.py` (`record` / `check` / `time`), test
  `tests/test_game_hash.py`, reference `tests/data/game_hashes.json`. The policy is a seeded
  random choice among the legal (hex, facing) actions; each game's digest covers every step's
  action, reward, flags, observation bytes and masks, every move list the sim's enumerations return
  as the game calls them (RL legal moves, enemy reach list, Princess's candidate and validated
  paths, the reply oracle's `RoundPaths`), and the final `round_log`. Deterministic across
  processes and `PYTHONHASHSEED`.
- Gate sensitivity (on `632bfc5`, 4 games × 4 cells): Java-PQ equal-key sift order changed → 16 / 16
  games differ; walk / run output tie to the later path → 11 / 16; Pareto deque accepting
  equal-hex candidates → 12 / 16.
- Timing: `game_hash.py time` (same seeded games, no hooks), workstation, Python 3.10.

## Results

All numbers measured on the workstation (Python 3.10, 16 threads, otherwise idle, load 3–9 from
the runs themselves) unless marked as carried over.

### 1. The gate

`tools/validation/game_hash.py`, reference `tests/data/game_hashes.json` recorded on `632bfc5` and
committed (`f052c90`) before any optimisation commit: 296 games, 3,849 env steps, 37 cells. The
digests are the same in a second process, with `PYTHONHASHSEED` 0 and 123, and with 1 or 5 worker
processes. Sensitivity on `632bfc5` (4 games × 4 cells, Locust BF2, Jenner Desert, Preta Woodland,
UrbanMech Downtown): Java PriorityQueue sifting equal keys the other way → 16 / 16 games differ;
walk / run output tie to the later path → 11 / 16; Pareto deque keeping equal-hex candidates →
12 / 16 (the UrbanMech never hits the latter two). `tests/test_game_hash.py` replays a subset and
keeps two perturbations as tests (the read-back order of Princess's paths, the output tie).

### 2. Techniques

Every variant below passed the full gate (IDENTICAL, 296 / 296). The compiled one also passed the
gate with the Python body forced (`MEGAMEK_PURE_PYTHON_PATHFIND=1`), and a differential fuzz
against `632bfc5`'s functions on random inputs (all five boards, both queues, backward passes,
prone get-up searches, blocked hexes, weight limits, several start facings: 11,000 searches and
2,750 jump enumerations — 8,000 / 2,000 against the tight Python body, 3,000 / 750 against the C
extension —, every output and `accepted_out` equal by `repr` and order).

| Variant | Commit | What | Search alone (Locust BF2, run 12) |
|---|---|---|---|
| base | `632bfc5` | — | RL search 2.8–3.1 ms, Java search 5.0–5.7 ms |
| tight Python | `0ed785e` | `_facing_bfs_deque`: only each node's deque top kept (the only entry ever read), int node keys, one packed sort key per queue entry, Java PriorityQueue sifts inlined, per-call memo of a hex step's board checks; `_enumerate_jump_moves`: the geodesic reachability search once per call instead of once per landing hex (proof of equivalence in the code comment) | 1.10–1.15× |
| Cython, pure mode | (scratch) | `tight Python`'s `movement.py` compiled unchanged by Cython 3.2 (`annotation_typing=False`) | 1.6× RL, 2.15× Java |
| C extension | `3606338` | `_pathfind.c` (580 lines, CPython API): the same search on C structs; paths as parent pointers, built as tuples only for accepted paths; Java's sift order ported, heapq replaced by any binary heap (its keys are unique, so the pop order is the same); output pass incl. Java's HashMap order in C | **11×** (RL 0.27 ms, Java 0.47 ms) |

numba was not prototyped: the search returns Python tuples of paths and dicts, which a numba
kernel cannot build, so it needs the same array rewrite as the C version plus a Python
reconstruction pass (a lower ceiling than C), and it adds numba + llvmlite (~50 MB of wheels) and
a JIT compile per process (seconds, ×38 workers per lane unless the on-disk cache is shared).

### 3. Whole env step

`game_hash.py time`: the same 30 seeded games per cell (random legal policy, the retrain
configs), warm-up game excluded, 8 cells in parallel, arms interleaved, 5 repetitions (ms per env
step: median [min–max]; speed-up: median of the per-repetition paired ratios [min–max]). "search" =
time inside `_facing_bfs_deque` + `_enumerate_jump_moves`.

| Cell | base ms | search ms | tight Python | C extension | C: search ms |
|---|---|---|---|---|---|
| Locust Grasslands | 34.7 [33.7–36.0] | 15.1 | 1.07× [1.04–1.16] | **1.67×** [1.62–1.80] | 2.1 |
| Locust BF2 | 37.2 [35.4–39.1] | 19.2 | 1.06× [1.01–1.13] | **1.90×** [1.75–1.95] | 2.5 |
| Jenner Grasslands | 32.7 [30.6–33.0] | 10.7 | 1.14× [1.02–1.18] | **1.36×** [1.25–1.49] | 4.0 |
| Jenner Desert | 27.7 [26.7–28.4] | 10.3 | 1.06× [1.02–1.11] | **1.39×** [1.29–1.42] | 3.1 |
| Preta Desert | 12.0 [11.5–12.3] | 4.0 | 1.03× [0.96–1.08] | **1.49×** [1.36–1.51] | 0.6 |
| Trebuchet Woodland | 13.6 [12.9–13.9] | 3.9 | 1.03× [0.95–1.09] | **1.39×** [1.27–1.43] | 0.6 |
| Hunchback BF2 | 5.3 [5.2–5.5] | 1.0 | 1.01× [0.93–1.04] | **1.33×** [1.27–1.40] | 0.2 |
| UrbanMech BF2 | 4.3 [4.1–4.4] | 0.8 | 1.02× [0.95–1.07] | 1.10× [1.05–1.16] | 0.4 |

An earlier 3-repetition batch (absolute times ~20 % lower, same ratios within the spread) also
timed the Cython arm: 0.97–1.19× on the step (Locust BF2 1.19×, Jenner Grasslands 0.97×), search
1.4–1.9×. The steps are faster in the C arm by more than the search time saved (Locust BF2: search
−16.7 ms, step −17.4 ms): the search's garbage (≈ 2,400 queue tuples and path tuples per call) is
gone as well.

What is left for the Jenner: `_enumerate_jump_moves` (Python, ~2–3 ms of its 3–4 ms "search"),
`princess_paths._longest_paths` and `_build_moves_deque` / `_emit_walk_run` (building one dict per
move, ~1 ms per step each on the Locust).

Carried over / estimated, not measured: the random policy's games are shorter (13 steps on
average) than a trained policy's, and the efficiency entry's per-step table was measured with
trained checkpoints (Locust BF2 35.6 ms there vs 37.2 here, same order); the box runs Python 3.12,
which speeds the remaining Python ~1.35× but not the C search, so the step gain there is a little
smaller (Locust BF2 by Amdahl: ~1.7× instead of 1.9×).

### 4. Cost of each option (for the dependency decision)

| Option | Runtime dependency | Build | Per-process warm-up | Fallback | Maintenance |
|---|---|---|---|---|---|
| tight Python (merged into the branch) | none | none | none | — | none beyond today |
| C extension | none | a C compiler + Python headers once per image / venv: `python tools/build_pathfind.py` (workstation: in place, 75 KB `.so` at the repo root; box: `--build-lib` into site-packages, since `/app` is mounted read-only — an image built from an older `_pathfind.c` than the mounted code is then detected by the hash and falls back; the slim image needs `gcc` + `libc6-dev`, e.g. in a build stage) | none (a shared library import) | automatic: no module, a module built from another `_pathfind.c` (SHA-256 compiled in, checked at import, warning) or `MEGAMEK_PURE_PYTHON_PATHFIND=1` → the Python body, same games | the search exists twice; any change to it goes into both (`tests/test_pathfind_ext.py` compares them on 400 random searches per run; the gate pins games) |
| Cython (typed) | none at runtime | Cython (dev dependency) + compiler | none | the `.py` itself | one source if kept in pure mode, but pure mode reaches only ~1.1–1.2× on the step; typed code to approach C means a second source again |
| numba | numba + llvmlite | none | JIT seconds per worker process | the Python body | array rewrite + Python reconstruction, two sources |

## Conclusion

**Dependency decision**, per the pre-registered rule: the gated pure-Python tightening gives
1.06–1.07× on the Locust step and 1.06–1.14× on the Jenner one, under the 1.10× bar for merging on
its own; the gated C extension adds far more than 1.15× over it (Locust 1.67–1.90×, Jenner
1.36–1.39×, Preta 1.49×, Trebuchet 1.39×, Hunchback 1.33×, UrbanMech 1.10× on the step; 7–8× on
the search for Locust / Preta / Trebuchet, 2.6–3.4× for the Jenner whose jump enumeration is
still Python). Every game is identical with it, without it and on `632bfc5` (gate 296 / 296), the
unit suite (1,675 at `3606338`) and the validation suite (180) pass unmodified with it built. The prior's
1.4–1.8× was right for the Locust (slightly above) and optimistic for the Jenner (its jump
enumeration was not in the estimate's search share).

At the retrain's shape (Locust / Jenner lanes 91–95 % sim, carried over), a 10 h Locust run would
take ~5.5–6 h and a Jenner run ~25 % less wall; the cost is a compiler in the image and a second
copy of the search to keep in step with the Python one.

## Next steps

- User decision: adopt the compiled pathfinder (Dockerfile build stage + `tools/build_pathfind.py
  --build-lib`), or merge only the pure-Python part (it is on the same branch and identical).
- Compiled jump enumeration and move-dict output (`_enumerate_jump_moves`, `_longest_paths`,
  `_build_moves_deque` into `_pathfind.c`): the Jenner's remaining 3–4 ms; expected Jenner step
  1.4 → ~1.6×; same gate.
- After deployment: a paired box timing (one Locust lane, compiled vs `MEGAMEK_PURE_PYTHON_PATHFIND=1`)
  to replace the 3.12 estimate above.
