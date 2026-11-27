# Faster pathfinding under a game-log hash gate

Date: 2026-11-26 · Status: concluded (first reading; review fixes in the addendum)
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
| C extension | none | a C compiler + Python headers once per image / venv: `python tools/build_pathfind.py` (workstation: in place, 75 KB `.so` at the repo root; box: see the addendum, *Adoption on the box*: `/app` is mounted read-only and a build is valid only for the exact `_pathfind.c` / `movement.py` / `board.py` it was compiled from; the slim image needs `gcc` + `libc6-dev`) | none (a shared library import) | automatic: no module, a module built from other sources (fingerprint compiled in, checked at import; *first reading: `_pathfind.c` only, widened after the review*), an input the C form does not reproduce, or `MEGAMEK_PURE_PYTHON_PATHFIND=1` → the Python body, same games; a warning once per process tree when a build was expected | the search exists twice; any change to it goes into both (`tests/test_pathfind_ext.py` compares them on random searches per run, now built by the test session; the gate pins games in both forms) |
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

- ~~User decision: adopt the compiled pathfinder, or merge only the pure-Python part.~~
  **User decision 2026-11-26: adopt the compiled pathfinder.** It merges once the review fixes
  (addendum) pass review, and deploys with the user's own Dockerfile change (snippet in the
  addendum, *Adoption on the box*) after the scoreboard retrain drains.
- Compiled jump enumeration and move-dict output (`_enumerate_jump_moves`, `_longest_paths`,
  `_build_moves_deque` into `_pathfind.c`): the Jenner's remaining 3–4 ms; expected Jenner step
  1.4 → ~1.6×; same gate.
- After deployment: a paired box timing (one Locust lane, compiled vs `MEGAMEK_PURE_PYTHON_PATHFIND=1`)
  to replace the 3.12 estimate above.

## What the branch also does (not said in the first reading)

- `enumerate_moves` skips the building-collapse filter (`_will_building_collapse` per move) on a
  board without any building (`any(map(any, board._bldg_cf))` false): every CF is 0 there, so
  the filter keeps every move; output-neutral, gate-checked.
- `_build_moves_deque` skips `_emit_walk_run` for a pass whose walk, run and sprint dicts are all
  empty (it would emit nothing).
- The compiled form holds paths of at most `MAX_PATH = 60` hexes (backward masks in 64 bits);
  a longer one (never seen in play; a 90-MP test search makes 77-hex paths) makes it decline and
  the Python body runs the whole search again.
- The compiled form reads the board tables only as exact lists / tuples of exact ints and takes
  exact-int arguments (MP, tonnage, piloting): `unit.template.tonnage + 10` is an int for every
  template. Anything else runs the Python body (addendum, fix 2) — before the review a float
  tonnage raised `TypeError` there instead.
- Fallback behaviour: no module, a stale module, an input or table it does not take, a too-long
  path, `MEGAMEK_PURE_PYTHON_PATHFIND=1` → the Python body, same games.
- `.gitignore` gains `build/` (setuptools' temp objects of the in-place build) and
  `/_megamek_pathfind*.so` (the in-place module at the repo root).

## Addendum (2026-11-26): independent review and fixes

An independent review of `43b3490` found no exactness or leak defect but six problems; each is
fixed on the branch (commits below). Numbers measured on the workstation unless marked.

1. **Silent drift (medium-high, reproduced).** `SOURCE_HASH` covered only `_pathfind.c`, but the
   C code mirrors Python (`_step_target`, the search body, `Board.on_bridge_deck` as
   `bridge_cf > 0`, `_candidate_is_worse`, `_is_better_output`, `_java_node_order` /
   `_java_hash_coords_facing`, the depth ≥ 3 cap of `water_psr_modifier`). The reviewer changed
   a rule in `_step_target` with a built module in place: gate IDENTICAL with C (the change
   silently ignored), 8 games different in pure Python; and an in-place build in the main
   checkout (on `sys.path` through the editable install) was loaded by every worktree with the
   same `_pathfind.c`. **Fix:** `megamek_gym/sim/pathfind_source.py` fingerprints the bytes of
   `_pathfind.c`, `movement.py` and `board.py` whole (a function list would itself be a second
   thing to keep in step); `tools/build_pathfind.py` compiles that fingerprint and the build
   tree's path (`BUILD_ROOT`, for messages) into the module, `movement._load_pathfind` uses it
   only on a match. The tie to a tree is by content: a build is run only beside byte-identical
   sources, i.e. the same program. At run time `_compiled_search` also defers to the Python body
   when one of the mirrored functions (or `Board.on_bridge_deck`, class or instance) has been
   replaced, so a monkeypatch is never ignored. **Pinned by**
   `test_a_rule_changed_in_the_python_mirror_is_not_ignored` (the reviewer's scenario: the
   package copied, `_step_target`'s elevation rule changed, a build of the unchanged sources on
   `PYTHONPATH`: the drifted copy runs Python, warns, and its searches differ; an unchanged copy
   runs the build) — with the old C-only fingerprint the test fails (`'compiled' == 'python'`);
   `test_the_fingerprint_covers_the_mirrored_python`, `test_replaced_mirrored_functions_run_the_python_body`.
2. **Unchecked inputs in C (medium, reproduced).** An off-board start read / wrote out of bounds
   (core dump, ASAN heap-buffer-overflow); facing −1, y = −1, float tonnage behaved differently
   from Python; `neighbor()` returned −1 without an exception. **Fix:** `_compiled_search` hands
   the module only what it reproduces (exact ints within ±2²⁰, start on the board, facings 0..5,
   a blocked hex that is None or a tuple of two ints) and runs the Python body for anything else
   (same result or same exception). The module validates its arguments itself (`ValueError`), reads
   every table entry with bounds and type checks and *declines* (returns None, no exception) on an
   entry it does not reproduce (not an exact list / tuple / int, a neighbour off the grid, a cost
   above 2²⁰) or a queue counter that would overflow its key field; then the Python body runs.
   `neighbor()` no longer has an error path without an exception. **Pinned by**
   `test_inputs_the_compiled_form_does_not_take_run_the_python_body` (18 cases incl. the
   reviewer's), `test_numpy_ints_run_the_python_body`,
   `test_board_tables_the_compiled_form_does_not_reproduce` (6 cases, incl. the reviewer's float
   depth, which now returns Python's result instead of `TypeError`),
   `test_direct_calls_with_bad_arguments_raise`. The reviewer's `leak_edge.py edge` cases now
   agree C / Python on every line; under an ASAN + UBSAN build (`CFLAGS=-fsanitize=address,undefined`,
   `MEGAMEK_TEST_PATHFIND_DIR`) `tests/test_pathfind_ext.py` + `tests/test_game_hash.py` pass
   (55) and `stress.py` (3,000 searches, C vs Python vs `632bfc5`) reports 0 differ, no sanitizer
   report.
3. **Tests that skip.** The session now builds the extension into a temp dir keyed by the
   fingerprint and the ABI (`conftest.build_pathfind_cached`, locked across xdist workers, never in
   the source tree or site-packages); the tests skip only without a C compiler or Python headers,
   with that reason. C-side sensitivity: `test_gate_notices_a_compiled_tie_break` builds two
   perturbed copies of `_pathfind.c` (Java sift order, output tie) and sees the gate game change;
   the gate replay tests run in both forms. `run.json` (`pathfind`, training) and eval records
   (`pathfind`) say which form ran and why (`run_records.pathfind_info`); a fallback warns when a
   build was expected (a `_megamek_pathfind*` file on `sys.path` that cannot be imported — another
   Python's ABI tag —, a stale build, or `MEGAMEK_EXPECT_COMPILED_PATHFIND=1` with no module),
   once per process tree: `MEGAMEK_PATHFIND_WARNED` is set in the environment after the warning,
   so forked env workers (module already loaded) and spawned ones / subprocesses (inherit the
   variable) stay quiet. Pinned by `test_a_build_for_another_python_warns_once`,
   `test_no_build_is_silent_unless_expected`, `test_pure_python_switch_and_warning_once_per_process_tree`,
   `test_run_records.py::test_pathfind_info_names_the_form`.
4. **Test portability.** `tests/test_game_hash.py` / `tests/test_pathfind_ext.py` take the
   board files from the `megamek_dir` fixture, which now resolves a relative `--megamek-dir`
   against the working directory, the checkout root and the main checkout's root (git common
   dir), so a worktree elsewhere finds `../megamek`; `megamek_boards_dir` skips the whole test with
   the path it looked in instead of dropping boards.
5. **Gate coverage.** `game_hash.LONG_CELLS`: 8 cells (Locust BF2 / Downtown, Jenner Desert and
   BF2 jump-as-action, Preta Grasslands, Trebuchet Woodland, Hunchback and UrbanMech Downtown)
   under a scripted engage-and-survive driver (`choose_engage`: a range band to the nearest
   enemy, facing it, one random action in eight): 64 games, 1,300 steps, median 18.5 steps
   (random cells: 6–22), 8 games to the 40-round limit; over 3 seeds per cell the reviewer's
   differential (`diff_games.py`, adapted) saw 76 RL decisions below template walk MP, 15 prone,
   7 with destroyed legs. Reference `tests/data/game_hashes_long.json` recorded on a clean
   `git archive 632bfc5` tree with this branch's `game_hash.py` copied in (`tests/data/game_hashes.json`
   is untouched). Fuzz pinned to the bridge (BattleForce 2 (2, 6)) and the depth-2 hex (Downtown),
   weights around the bridge CF: `test_searches_at_the_bridge_and_deep_water`. Low-priority paths:
   depth-3+ water (no board has it) by a synthetic board, a bridge over depth 4 included
   (`test_water_of_depth_three_and_more`); `MAX_PATH` by the 77-hex search; `start_facings` and
   `free_turns` (no game caller) stay and are covered by the random-search fuzz (15 % / 10 % of
   its 400 searches) — not removed, as removal changes the function's interface for no output
   gain.
6. This section and the one above.

**Acceptance (measured):** gate `check tests/data/game_hashes.json` IDENTICAL on 296 / 296 with
the compiled form and with `MEGAMEK_PURE_PYTHON_PATHFIND=1`; `game_hashes_long.json` IDENTICAL on
64 / 64 in both forms; reviewer's `stress.py` 3,000 searches 0 differ (ASAN build);
`diff_games.py` (3 seeds × 37 cells, 1,629 RL enumerations + sprint-flip + no-enemy variants,
1,659 candidate-path calls) and its long-cell variant (24 games) no difference from `632bfc5`;
`leak_edge.py leak 40000`: RSS 45.6 → 46.1 MB in the first 4,000 calls, flat after, and flat on
10,000 declined calls; unit suite 1,719 passed with the extension built (in place and by the session), 1,679 passed +
40 skipped ("no C compiler") with no compiler on `PATH` and no in-place build; validation suite
(`-m validation --port 12000`, compiled form) 180 passed. No existing test was loosened.

**Speed:** the checks cost a little. Locust BF2, `game_hash.py time --cells locust_bf2 --games 30`,
one process at a time, arms interleaved: compiled form after the fixes vs before (`43b3490`),
4 repetitions: 12.30–12.88 vs 12.09–12.65 ms per step, paired ratio 1.02× slower [1.017–1.053],
search 1.41–1.54 vs 1.35–1.45 ms; base (`632bfc5`) vs the fixed compiled form, 3 repetitions:
23.6–24.0 vs 12.4–13.3 ms per step, **1.90×** [1.78–1.94] (first reading: 1.90× [1.75–1.95];
absolute times lower than §3's because these ran one cell at a time).

### Adoption on the box (proposed; the user writes Docker changes)

The box mounts the repo read-only at `/app`, so the image's own copy of the sources is shadowed
and a module built into the image is valid only while the mounted `_pathfind.c`, `movement.py`
and `board.py` are byte-identical to the image's: every deploy touching one of them would make it
stale (the Python body runs, warning, `run.json` `pathfind.form = "python"`). Building at
container start against the mounted tree avoids that:

```dockerfile
# Dockerfile: a compiler for tools/build_pathfind.py (python:3.12-slim has the headers;
# setuptools comes from poetry.lock)
RUN apt-get update && apt-get install -y --no-install-recommends git gcc libc6-dev \
 && rm -rf /var/lib/apt/lists/*
```

```yaml
# compose.yaml, service queue
    environment:
      PYTHONPATH: /tmp/pathfind                # the module, outside the read-only /app
      MEGAMEK_EXPECT_COMPILED_PATHFIND: "1"    # warn (and record) if it is missing
    command: sh -c "python tools/build_pathfind.py --build-lib /tmp/pathfind
             && exec python train_queue.py --inbox runs/queue_inbox --parallel ${LANES:-2}"
```

The build takes a few seconds and writes only to `/tmp` (objects in a temporary directory).
A deploy that changes one of the three files while the daemon runs leaves the running build
stale for lanes started afterwards (Python body, warned once per lane, recorded) until the
container restarts — restart the service after such a deploy.
