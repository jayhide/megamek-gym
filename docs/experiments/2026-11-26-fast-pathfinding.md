# Faster pathfinding under a game-log hash gate

> **Bottom line** — *Faster pathfinding under a game-log hash gate* · kind `infra` · verdict `confirmed`
> **Q:** How much faster can movement enumeration be made with every game bit-identical, and by which technique?
> **A:** An optional C extension of the search is 11x on the search and 1.1-1.9x on the env step (Locust fastest), every gated game identical; tight pure Python only 1.06-1.14x. Adopted by user decision.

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

*Note 2026-11-27: both references were re-recorded on merged master `aca1cfc` (the Princess herding merge changes her play; compiled and pure-Python forms identical there, 296 + 64 games); the `632bfc5` references described here are in git history.*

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
  addendum, *Adoption on the box*) after the scoreboard retrain drains. A second review gave
  "merge after one small fix"; the fixes are in *Addendum 2*, and the branch is merged into master
  (not deployed: the box keeps `632bfc5` until the retrain queue drains).
- *(Done 2026-11-29 for `_enumerate_jump_moves` and `_build_moves_deque`: [2026-11-29-compiled-selection-and-jumps.md](2026-11-29-compiled-selection-and-jumps.md); `_longest_paths` is Princess's and was left.)* Compiled jump enumeration and move-dict output (`_enumerate_jump_moves`, `_longest_paths`,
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

## Addendum 2 (2026-11-27): second review and fixes

A second independent review of `d4d7f3a` (reproductions in the session's scratch
`review-fastpath-2/`) found no exactness defect (gate IDENTICAL in both forms, `stress` /
`diff_games` / ASAN clean) and gave "merge after one small fix". All findings are fixed on the
branch:

1. **Rebuild silently skipped (medium, reproduced).** `build_ext` skips when the `.so` is newer
   than `_pathfind.c`; it does not see `movement.py`, `board.py` or the `PATHFIND_SOURCE_HASH`
   macro. Rebuilding into an existing `--build-lib` directory after editing only `movement.py` /
   `board.py` did nothing, exited 0, and every run fell back to the Python body. On the box that
   is the restart case (*Adoption on the box*, step 2). **Fix** (`tools/build_pathfind.py`):
   `build_ext --force`, then the new module is loaded by path in a fresh interpreter
   (`built_source_hash`) and the build raises `BuildError` / exits 1 unless its `SOURCE_HASH` is
   the fingerprint it was built for (a sanitizer build that loads only with its runtime preloaded
   is accepted when the fingerprint is in the file). **Pinned by**
   `test_a_rebuild_after_editing_mirrored_python_takes` (tree copy: build, edit `movement.py`, then
   `board.py`, rebuild into the same directory each time → compiled; without `--force` it fails
   with the new stale-module error) and `test_a_build_that_leaves_a_stale_module_fails`
   (setuptools' step stubbed out, a module of other sources left in place: `BuildError` in
   process, exit 1 from the CLI).
2. **`MEGAMEK_EXPECT_COMPILED_PATHFIND=1` only warned.** Library import stays non-fatal;
   `movement.require_compiled_if_expected()` raises `SystemExit` (status 1) with the reason when
   the variable is set and the Python body runs. `train_ppo.py` calls it once the run record exists
   (sim backend; the record is finalised `crashed` with the message in `error`, so the box watcher
   sees a crashed run), `eval.py` before it builds the env (sim backend). `experiments.py show`
   prints `Pathfind: <form> (<reason>)`; `status` adds `(py)` after a running run's SPS when it
   runs the Python body (and a `pathfind` field in its JSON snapshot). **Pinned by**
   `test_require_compiled_if_expected`, `test_eval_fails_at_start_when_the_compiled_form_is_expected`,
   `test_train_fails_at_start_when_the_compiled_form_is_expected` (subprocesses with the
   variable and `MEGAMEK_PURE_PYTHON_PATHFIND=1`: exit 1, message, `run.json` crashed with
   `pathfind.form = "python"`).
3. **One-shot `start_facings` consumed before a decline.** `_compiled_search` read a generator
   with `list()`, declined (a float facing), and the Python body got the exhausted generator (the
   reviewer's case: C path "ok" with no facings, Python `TypeError`). `_facing_bfs_deque` now
   materialises a non-list / tuple `start_facings` once before dispatching. **Pinned by**
   `test_a_one_shot_start_facings_iterable_is_read_once` (the reviewer's `(0, 3.0)` generator:
   both forms raise as with the list; `(0, 3)`: the compiled form answers, same result).
   No game caller passes `start_facings`.
4. **`_mirrors_replaced` gaps.** `_pathfind.c` hard-codes `MAXC 3` and the step enum, and a
   `Board` subclass overriding `on_bridge_deck` was not seen (only the class `Board` and the
   instance). Now the module-level `_STEP_*` constants and `_MAX_CONSEC_TURNS` are compared with
   their values at import (`_MIRRORED_CONSTS`; a changed value in the source makes the build stale
   through the fingerprint anyway), and `type(board).on_bridge_deck` must be `Board`'s; cost: ten
   dict lookups and a tuple compare per search call. **Pinned by**
   `test_a_replaced_turn_limit_or_step_constant_runs_the_python_body` (`_MAX_CONSEC_TURNS = 1`:
   compiled form not called, result = Python body's and different from the unpatched one),
   `test_a_board_subclass_overriding_on_bridge_deck_runs_the_python_body`.
5. **Test build cache.** `conftest.build_pathfind_cached` built into a predictable shared
   `/tmp/megamek-pathfind-test-<key>`. Now: a per-user directory
   (`<tmp>/megamek-pathfind-test-<uid>`, mode 0700, owner and not-a-symlink checked, refused
   otherwise), the build goes to a temporary directory inside it and the module is renamed into
   `<key>/` (atomic: an interrupted build leaves no partial `.so`), and the key includes `CC`,
   `CFLAGS`, `LDFLAGS`, `CPPFLAGS`, `LDSHARED` and the interpreter. **Pinned by**
   `test_the_test_build_cache_is_private_and_keyed_by_compiler_flags`.
6. **`megamek_dir` consistency.** `_all_traces`, `test_val_board.py`, `test_sim_env.py` and
   `test_smoke.py` read the raw option. The resolution moved to `megamek_gym/pytest_plugin.py`
   (`megamek_dir_for(config)`: once per session, cached on the config; the fixture and those four
   use it), and `pytest_report_header` names the tree when it resolved against the checkout the
   package is imported from or the main checkout instead of the working directory (or was not
   found). The checkout is the package's tree, not pytest's rootdir: `pytest -m validation
   --megamek-dir ../megamek` makes the rootdir the common parent of the repo and `../megamek`
   (pytest counts existing option values among its path args), seen in the post-merge validation
   run; fixed on master after the merge. **Pinned by** `tests/test_pytest_plugin.py`.
7. **Python-body sensitivity of the inlined Java sift.** `test_gate_notices_a_python_sift_change`:
   a copy of the package with `movement.py`'s inlined `PriorityQueue.poll` (`xk <= c[0]` →
   `<`) or `offer` (`xk >= e[0]` → `>`) flipped replays the first `locust_bf2` reference game in
   a subprocess in the Python form: both differ from the reference; the unperturbed copy (control)
   matches it.
8. This section, *Adoption on the box* rewritten (restart now rebuilds; deployment steps incl.
   the gate in the box image; an in-place host build shadowing `/tmp/pathfind`; restart vs
   recreate; `-W error`).

**Gate reference and Python version.** Both references were recorded with Python 3.10
(workstation); the box runs 3.12, under which neither form has been checked. Deployment step 1
(*Adoption on the box*) runs `game_hash.py check` on both references in both forms once in the
box image before the first compiled run.

**Acceptance on the branch (measured, workstation, 10 jobs):** gate `check
tests/data/game_hashes.json` IDENTICAL 296 / 296 compiled (82 s) and with
`MEGAMEK_PURE_PYTHON_PATHFIND=1` (90 s); `game_hashes_long.json` IDENTICAL 64 / 64 compiled
(35 s) and Python (34 s); unit suite 1,734 passed with the extension built in place (1,719 + 15
new tests); neither reference file changed. Each new mechanism test was checked to fail with its
fix reverted (fixes 1, 3, 4).

**After the merge (master `93bc1e6`, extension built in place at the repo root with
`poetry run python tools/build_pathfind.py`; measured with another agent's ~4 threads busy, load
average 10–13, so no timings are taken from it):** unit suite 1,734 passed (`-n 10`); validation
suite (`-m validation --port 12000`, compiled form) 180 passed; gate `game_hashes.json` IDENTICAL
296 / 296 compiled and Python, `game_hashes_long.json` IDENTICAL 64 / 64 compiled and Python;
neither reference file changed.

## Exhaustive equivalence of the compiled jump loop and move dicts (2026-11-30)

Evidence for `6c2a568` (rebased to `0fde9dc`: `enumerate_jump_moves` / `build_moves`, entry
[2026-11-29-compiled-selection-and-jumps.md](2026-11-29-compiled-selection-and-jumps.md)) in place of a
line-by-line review: the C result equals the Python loop's over the whole finite input space of the
supported boards and units, plus C branch coverage and seeded-error controls. No C or Python
behaviour changed; no mismatch found.

**Input space** (`tests/test_pathfind_exhaustive.py`, marker `exhaustive`, excluded from the default
run). What the compiled jump loop reads after `_enumerate_jump_moves` has worked out the jump MP is
(board, start hex, reach = jump MP with terrain − get-up cost, get-up cost, altitude cap, tonnage +
10, enemy hex, landing-roll probabilities); `build_moves` reads the six search result dicts and the
start state. Enumerated, through the real functions (`_enumerate_jump_moves`,
`_enumerate_standing_moves` with `_build_moves_deque` checked on every call):

| Product | Axes | Calls |
|---|---|---|
| A jumps | 5 boards × every start hex (1,632) × every (jump MP, get-up cost 0 / 1 / 2) with a reach of the two jumpers (Jenner 35 t jump 1–5, UrbanMech 30 t jump 1–2: 15; jets all torso, so also depth-1 water) × enemy none or on every hex within reach + 1 | 983,784 |
| B landing rolls | same boards, starts, 15 combos × base piloting 2..15, AUTOMATIC_FAIL, IMPOSSIBLE × landing roll or not, no enemy; + BattleForce 2 with its lake at depth 3 and 4 (no supported board is deeper than 2: the C depth-3+ factor) | 1,044,480 |
| G move dicts | 5 boards × every start hex × facing × the six units at their own MP × sprint off / on, dicts of the real searches | 117,504 (BattleForce 2 alone: 9.0 M move dicts) |

The enemy test precedes the probability in both loops and touches one hex, so A and B are not
crossed. Each call compares `marshal.dumps(list, 2)` (dict order, key order, value types, float
bits; both directions at once) and distinct dict objects, and asserts the compiled form answered
(none declined). **Run time: 2 min 40 s at `-n 4`** (68 items). `MEGAMEK_EXHAUSTIVE_FULL=1` adds every
board hex as the enemy's (8.9 M jump calls) and every walk MP 1..template × sprint × (pristine, gyro
hit) plus a hip hit and a lost leg (1.37 M move-dict calls): all 68 items pass, **18 min 54 s at `-n 4`** (timed once).

What the real searches never produce (found from coverage): a run and a sprint result on one end
state of one pass (`_partition_run_sprint` splits one result), a sprint with no more hexes than the
walk, a start state off the keys' grid. Those rules are covered by a decision-table test in the
default run (`test_pathfind_moves.py::test_move_dict_decision_table_every_slot_combination`: every
combination of the six slots of one end state, 100,352 calls, 1.6 s), with tests for layers that run
out before the reach, out-of-range values where each loop first reads them, and every condition of
the argument checks.

**C branch coverage** (`tools/validation/pathfind_coverage.py --exhaustive -n 4`: `--coverage -O0`
build in a scratch dir, `test_pathfind_moves.py` + `test_pathfind_ext.py` + the exhaustive tests,
gcov): lines of the seven new functions 231 / 233; branch outcomes 338 / 416 (`get2_val` 6 / 6,
`build_moves` 70 / 80, `enumerate_jump_moves` 179 / 210, `scan_results` 44 / 52, `emit_move` 33 / 58,
`place_results` 5 / 8, `item_long` 1 / 2). Every untaken outcome and both unrun lines (837 `ok = 0`
after a failed `PyDict_Copy` / append; 850 the `done:` label entered only by error) are in one class:

- `assert` inside CPython's `PyTuple_GET_ITEM` / `PyTuple_GET_SIZE` / `PyList_GET_*` macros on
  objects already type-checked (the coverage build compiles them in; the normal build is `-DNDEBUG`
  and imports no `__assert_fail`);
- the `< 0` (CPython error) return of `as_long` on an exact int, behind every `JTRY` / `r < 0` test;
- allocation or CPython API failure (`malloc`, `PyList_New`, `PyDict_New` / `Copy` / `SetItem`,
  `PyList_Append`, `Py_BuildValue`, `PyLong_From*`) and the `goto done` after it;
- `decline` / the `build_moves` decline with an exception already set (`PyErr_Occurred` true there:
  no path declines with one pending).

None is a branch of the mirrored rules; what a reviewer still reads is the error paths' reference
counting and memory release (last checked under ASAN / UBSAN in the 2026-11-29 entry) and that the
wrapper's declines are complete (`_compiled_jump_moves`: replaced mirrors, odd board tables).

**Seeded-error controls** (perturbed copies of `_pathfind.c` built with the tree's fingerprint;
`-m exhaustive --maxfail=1`, then `test_pathfind_moves.py`):

| Perturbation | Exhaustive | Default run |
|---|---|---|
| C1 water factor on a bridge deck | fails (BattleForce 2) | fails (3 tests) |
| C2 landing altitude `>` → `>=` | fails (BattleForce 2, Desert, Downtown) | fails (3) |
| C3 stacking exception dropped | fails (Downtown) | fails (2) |
| C4 depth-3+ factor read as depth 2 | fails (BattleForce 2 deepened to 3 only) | fails (deep-water test) |
| C5 backward pass before forward | fails (Woodland …) | fails (3) |
| C6 run dedup `<=` → `<` | fails (BattleForce 2 only) | fails (2) |
| C7 sprint dedup `<=` → `<` | **passes** (unreachable from real searches, above) | fails (decision table only) |
| C8 get-up cost left out of `mp_used` | fails | fails (3) |

**Gates on the result** (`0fde9dc` + these tests, module built from it in a scratch dir):
`game_hash.py check` IDENTICAL on `game_hashes.json` (296) and `game_hashes_long.json` (64), compiled
and `MEGAMEK_PURE_PYTHON_PATHFIND=1`. Unit suite (`-n 4`): 2,095 passed, 1 failed (`test_passive_starts::TestMeasurement::test_data_file_reproduces_the_tool`, the known failure of the base).

**Review (2026-11-30, read-only, no defect found) and its fixes:** the `exhaustive` marker is
registered by `megamek_gym/pytest_plugin.py` alone (the `pyproject.toml` line dropped); both
wrappers (`_compiled_search`, `_compiled_jump_moves`) decline a board of more than 2^20 hexes
instead of letting the module raise (`test_a_board_of_more_than_2_20_hexes_declines_instead_of_raising`);
`build_moves` holds new references to the result tuples and keys it places (released on every exit
path), and computes the start node only for a start on the grid. On the rebuilt module: the exhaustive tests 68 passed
(3 min 20 s at `-n 4`), `game_hash.py check` IDENTICAL on both references in both forms, reference
counts unchanged under the review's probe, unit suite 2,096 passed with the known failure.

## Adoption on the box (proposed; the user writes Docker changes)

The box mounts the repo read-only at `/app`, so the image's own copy of the sources is shadowed
and a module built into the image is valid only while the mounted `_pathfind.c`, `movement.py`
and `board.py` are byte-identical to the image's: every deploy touching one of them would make it
stale. Building at container start against the mounted tree avoids that:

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
      MEGAMEK_EXPECT_COMPILED_PATHFIND: "1"    # train_ppo.py / eval.py exit if it is not used
    command: sh -c "python tools/build_pathfind.py --build-lib /tmp/pathfind
             && exec python train_queue.py --inbox runs/queue_inbox --parallel ${LANES:-2}"
```

The build takes about a second and writes only to `/tmp` (objects in a temporary directory). It
always compiles (`build_ext --force`) and then loads the new module in a fresh interpreter: a
module that does not carry the fingerprint of the mounted sources makes the build exit 1, the
`&&` keeps the daemon from starting, and with `restart: unless-stopped` the container shows as
restarting (`docker compose ps`, `box_status.py`'s container flag) instead of running lanes on
the Python body.

Deployment steps (second review):

1. **Once, in the new image, before the first compiled run:** run the gate in the box image on
   both references and both forms — the references were recorded with Python 3.10 on the
   workstation and the box runs 3.12 (the workstation's checks never ran under 3.12):
   `docker compose run --rm queue sh -c 'python tools/build_pathfind.py --build-lib /tmp/pathfind &&
   for f in game_hashes game_hashes_long; do for p in 0 1; do MEGAMEK_PURE_PYTHON_PATHFIND=$p
   python tools/validation/game_hash.py check tests/data/$f.json --jobs 8 --megamek-dir /megamek;
   done; done'` (single quotes: `$f` / `$p` expand in the container) — four `IDENTICAL` lines (each prints `pathfinder: compiled` / `python` in its header). Not
   IDENTICAL under 3.12 in the Python form too means the reference does not carry over to 3.12
   (record one under 3.12 from a `git archive 632bfc5` tree, as for the long reference);
   IDENTICAL in Python but not compiled is a defect of the compiled form: do not adopt.
2. **A deploy touching `_pathfind.c`, `movement.py` or `board.py`:** only while the daemon is
   idle, then `docker compose restart queue`. A restart reruns the command in the same container,
   so the build runs again (before the second review's fix 1 it did not: the container's
   `/tmp/pathfind` survives a restart, its `.so` was newer than `_pathfind.c`, setuptools skipped
   the build, and a deploy that changed only `movement.py` left every lane on the Python body).
   Between such a deploy and the restart, every lane that starts fails at start
   (`MEGAMEK_EXPECT_COMPILED_PATHFIND`: a crashed run with the reason in `run.json` `error`), and
   a restart kills running lanes — hence deploy those files only when the queue is idle.
3. **A change to `compose.yaml` (environment, command) or the image:** `docker compose up -d`
   recreates the container (`--build` after a Dockerfile change); `restart` does not pick up
   either.
4. **Never build in place on the box's checkout.** `python train_queue.py` (and every lane, run
   from `/app`) has `/app` first on `sys.path`, before `PYTHONPATH`: a
   `_megamek_pathfind*.so` at the repo root (an in-place `tools/build_pathfind.py` on the host)
   with the container's ABI tag would shadow `/tmp/pathfind`. It is gitignored, so `git push box
   master` never carries one; a host build for another Python (other ABI tag) is not imported.
   If one is there anyway and stale, lanes fail at start (point 2) rather than run slow.

The fallback warning (`RuntimeWarning` at the import of `megamek_gym.sim.movement`) becomes an
exception under `python -W error` / `-W error::RuntimeWarning` (or a pytest `filterwarnings =
error`): the first import of `movement` then fails. `MEGAMEK_PATHFIND_WARNED` is already set at
that point, so a second import in the same process succeeds silently on the Python body. No entry
point or test runs with warnings as errors today.
