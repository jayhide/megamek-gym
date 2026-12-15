# GC tuning, compiled jump enumeration and move-dict output

> **Bottom line** — *GC tuning, compiled jump enumeration and move output* · kind `infra` · verdict `confirmed`
> **Q:** Which output-identical speed-ups of the sim step can land before the open-board retrain?
> **A:** Freezing the garbage collector cuts step time 8 to 18 % on most cells; compiled jump and move output adds 7 to 8 % on two Jenner cells only. Together Jenner steps 24 to 25 % faster; every game identical.

Date: 2026-11-29 · Status: concluded (items 0 and 2; item 1 postponed by the user)
Git: megamek-gym branch `speed-c` on master `edb8196` (started on `legal-list-fixes` `a1a2e8d`, whose
`movement.py` / `_pathfind.c` / `board.py` are master's): item 0 `eaf8021`, item 2 the commit after
it; no Java change.

## Question

Training is the bottleneck (user, 2026-11-29): which output-identical speed-ups of the sim step can
land before the open-board retrain (Woodland, Desert Mountain 2, Grasslands)? Three items were
assigned: (0) the cyclic garbage collector, (1) the skid output selection of paved boards in C,
(2) compiled jump enumeration and move-dict output. Item 1 was postponed by the user the same day
(no paved board in the retrain); it stays a BACKLOG row.

## Decision rule

Every item must leave every game identical: `tools/validation/game_hash.py check` IDENTICAL on the
default (296 games, 37 cells) and long (64 games, 8 cells) references in both pathfinder forms, and
every state of the Java corpus comparison (`tools/validation/java_corpus.py compare`, 84,171 state
results) equal to the base tree's. An item under ~5 % on the cells it targets is reported as such.

## Item 0: the cyclic garbage collector

**Measured first** (`gc.callbacks`, CPU time inside collections, seeded random-policy games after a
warm-up game; workstation, Python 3.10):

| Cell | step CPU ms | GC ms / step: young | middle | full | GC share | collections / step |
|---|---|---|---|---|---|---|
| Locust Grasslands | 15.5 | 0.45 | 0.20 | 2.37 | 19 % | 6.4 / 0.58 / 0.052 |
| Jenner Desert | 13.6 | 0.25 | 0.15 | 1.97 | 17 % | 6.8 / 0.61 / 0.054 |
| Trebuchet Woodland | 9.4 | 0.12 | 0.04 | 0.70 | 9 % | 1.9 / 0.17 / 0.012 |

The collector reclaimed nothing in these games (0, 0 and 10 objects): the sim makes no reference
cycles; reference counting frees its garbage. A sim process holds ~175,000 tracked container objects
for its whole life (the line-of-sight table, the boards' tables: 173,082 frozen after one game), and
every full collection walks them all (~45 ms each). `gc.freeze()` after the first game takes the full
collections to 0.05 / 0.03 / 0.005 ms per step; what is left is the young collections, which a
higher young threshold removes.

**Implemented** (`megamek_gym/resources.py` `tune_gc`): `gc.collect()`, `gc.freeze()`, young
threshold 700 → 10,000 (the other two unchanged), once per process when its first game ends — in a
training env worker through a wrapper around the sim env (`gc_tune_after_first_episode`, applied in
`train_ppo.make_env`), in `eval.py` after episode 1. Default on, no config field;
`MEGAMEK_GC_TUNING=0` switches it off; `run.json` `resources.gc_tuning` records it. Raised
thresholds alone were not kept as the whole fix: the full collections would still walk the tables
whenever they run. `gc.disable()` was not considered: a cycle made by a library would never be freed.

**Timing** (`gcbench2`-style: one process per arm, the same 1,200+ seeded steps after a warm-up game,
arms interleaved base / tuned / base / tuned, wall = CPU within 0.1 %; load average 3–5 from other
agents' jobs on 16 threads):

| Cell | base ms / step | tuned ms / step | step time |
|---|---|---|---|
| Locust Grasslands | 13.36, 12.88 | 10.85, 10.63 | −18 % (1.22×) |
| Locust Woodland | 14.63, 14.69 | 12.03, 12.33 | −17 % (1.20×) |
| Jenner Desert | 11.75, 11.91 | 9.96, 10.31 | −14 % (1.17×) |
| Jenner Woodland | 14.63, 14.49 | 13.12, 12.74 | −11 % (1.13×) |
| Trebuchet Woodland | 6.42, 6.15 | 5.72, 5.79 | −8 % (1.09×) |
| UrbanMech Desert | 2.42, 2.42 | 2.40, 2.36 | −2 % |

(The Jenner and UrbanMech rows were timed with item 2's compiled jump loop already in the tree, in
both arms.) Collections over the 1,200 steps, Locust Grasslands: 8,434 / 766 / 69 → 914 / 82 / 8.

**Memory** (resident set over 20,000 steps, one process, sampled every 2,000 steps):

| Cell | arm | start MB | 2,000 | 6,000 | 12,000 | 20,000 |
|---|---|---|---|---|---|---|
| Locust Grasslands | base | 537.4 | 539.3 | 539.6 | 539.8 | 539.9 |
| Locust Grasslands | tuned | 537.5 | 539.6 | 540.0 | 540.2 | 540.5 |
| Jenner Desert | tuned | 517.9 | 521.9 | 522.7 | 523.1 | 523.1 |

No growth beyond the untuned process's own (+3.0 vs +2.5 MB over 20,000 steps, Locust).

**Identity:** `game_hash.py check` with `tune_gc()` applied after every game of every worker
(asserted: threshold 10,000, frozen objects > 0): IDENTICAL on the default and the long reference,
compiled and pure-Python forms (four runs). The collector changes no result here: nothing in the sim
depends on a finalizer or a weak reference.

**Tests:** `tests/test_resources.py::TestGcTuning` (default on and the switch; freeze + threshold;
switched off touches nothing; cycles made afterwards are still collected; the wrapper tunes once, at
the end of the first episode, and not when switched off; the trainer's env thunk carries the wrapper).

**Not measured:** the box (Python 3.12, 38 env workers per lane sharing memory bandwidth). The
collections' cost is memory traffic over ~175,000 objects per worker, so the share there should be
at least the workstation's; a paired lane timing after deployment would replace this estimate.

## Item 2: compiled jump enumeration and move-dict output

Two functions joined `megamek_gym/sim/_pathfind.c` (same module, same fingerprint, same rule as the
search: the Python loop stays and runs whenever the C form is absent, declines, or a mirrored helper
was replaced at run time).

### What is mirrored, exactly

**`enumerate_jump_moves`** — the landing-hex loop of `movement._enumerate_jump_moves`. Python keeps
the preamble (jump MP with terrain, the get-up cost, the altitude cap from the start hex incl. the
water bottom, the base piloting roll, whether a landing roll is needed, weight + 10) and asks
`_building_allows_stacking` for the enemy's hex itself. The C side:

- layers: layer 0 = the start hex; layer *d* (1 ≤ *d* < reach) = the on-board neighbours *n* of a
  layer *d* − 1 hex with `hex_distance(start, n) == d` and `elev + bldg_elev ≤ max_alt`. A hex is in
  at most one layer (its distance), so the Python sets become one int per hex; set iteration order
  never mattered.
- landing hexes in column order (x, then y), the Python loop's tests in its order: distance in
  1..reach; not the enemy's hex unless stacking is allowed; `bldg_cf`, then `bridge_cf` (CF > 0 and
  weight + 10 > CF: skipped); altitude; for distance > 1 a neighbour in layer distance − 1.
- success probability = landing-roll probability × water factor, **one multiplication, also when a
  factor is 1.0**, as Python's `damage_prob * water_prob` (IEEE doubles, no contraction possible on a
  single product). The landing-roll probability is `_PSR_PROBS.get(base, 0.0)` (or 1.0), the water
  factors are `_PSR_PROBS.get(base + water_psr_modifier(d), 0.0)` for depth 1, 2, 3 — all four looked
  up in Python and passed as doubles; depth ≥ 3 shares one factor (`water_psr_modifier`), and a bridge
  hex has none (`Board.on_bridge_deck` = `bridge_cf > 0`).
- `Board.hex_distance` is read from `board._dist_table` with the method's own index
  (`(sy * W + sx) * _wh + y * W + x`).
- the dicts: keys `dest_x, dest_y, facing, mp_used, hexes_moved, success_probability, path,
  is_jump` in that order, six per landing hex (facing 0..5; one is built, five are `PyDict_Copy`
  with the facing replaced: same key order), `path = ((sx, sy), (x, y))`, `mp_used = distance +
  stand_cost`. The six dicts of a hex share the float and the path tuple (Python shares the float,
  not the tuple; neither is mutable).

Not asked (Python loop runs): `terrain_psr_modifier`, `water_psr_modifier`, `Board.hex_distance` or
`on_bridge_deck` replaced (module, class, subclass, instance) or any search mirror
(`_mirrors_replaced`); a start hex off the board (Python wraps a negative index); non-exact-int
position / reach / get-up cost / altitude / weight / base roll; an enemy hex that is not a tuple of
two exact ints; a probability that is not a float. Declined by the module (returns None, no
exception): tables that are not exact lists / tuples of exact ints, a neighbour off the grid, an
elevation beyond ±2²⁰, a distance table that is not a list, is too short or gives the start hex a
distance other than 0.

**`build_moves`** — `movement._build_moves_deque` after its first dict (the stand-still move, built
in Python and passed in): the end states of the six result dicts (forward / backward × walk / run /
sprint) in sorted `(x, y, facing)` order; per end state the forward pass's moves, then the backward
pass's; a walk result with MP 0 at the unit's own hex and facing is dropped; a run result is dropped
when the walk result has at least as many hexes; a sprint result when the walk or the remaining run
result has (`_emit_walk_run`); dict keys `dest_x, dest_y, facing, mp_used, hexes_moved,
success_probability, path, backward_mask, [is_sprint,] bfs_pass`. The values are the result tuples'
own objects and the key's own ints (no conversion, so no type can change). Sorted order = index
order of a table sized to the keys. Declined: a result dict that is not an exact dict of exact
5-tuples (MP and hexes exact ints) under exact `(x, y, facing)` int keys with x, y ≥ 0, facing 0..5,
or keys spanning more than 65,536 hexes. Not asked: `_emit_walk_run` replaced; a unit position that
is not an exact int.

**Left in Python, and why:** `jump_mp_with_terrain`, `landing_roll_needed`, `base_piloting_target`
(unit state, a few µs); `_building_allows_stacking` (one call); `_build_prone_moves_deque` (prone
units are a small share of decisions); the filters after the list is built (`enumerate_moves`:
legality, stacking, collapse, fall tolerance, index — two list comprehensions and a loop, ~0.1 ms per
call; candidates for a later pass together with the skid selection); `princess_paths._longest_paths`
(Princess's module, out of scope here; it reads `accepted_out`, the same materialisation item 1 was
to remove).

### Gates (item 2; base = master `edb8196` + item 0, whose fingerprinted files are master's)

- **Game hashes** (committed references of master, re-recorded on sim `7830c0d`):
  `check tests/data/game_hashes.json` IDENTICAL 296 / 296 and `game_hashes_long.json` IDENTICAL
  64 / 64, compiled form and `MEGAMEK_PURE_PYTHON_PATHFIND=1` (four runs). Neither file changed.
- **Java corpus** (`java_corpus.py compare`, 1,030 games, 84,171 state results, incl. damaged, prone
  and in-water units): the result of every state equals the base tree's, compiled and pure Python
  (the base tree's equal the `a1a2e8d` reference recorded before any change).
- **Differential** (`tests/test_pathfind_moves.py`, 24 tests, in the unit suite with the
  session-built module): 600 random jump enumerations over the five boards (> 100,000 moves; damage,
  lost jets, get-up cost, enemy on structures), every start hex of BattleForce 2 and Downtown for
  both jumpers, synthetic water of depth 1–4 and ridges of height 3 / 6 / 9; 200 random move-dict
  builds (sprint tier in 30 %) and ~300 whole `enumerate_moves` lists (all six units, damaged, prone,
  hot, sprint) — dicts equal with key order, value types and floats bit for bit; the declined and
  not-asked inputs above each return the Python loop's result (or its exception); direct calls with
  bad arguments raise.
- **Gate sensitivity** (`tests/test_game_hash.py::test_gate_notices_a_compiled_move_list_change`):
  four perturbed copies of `_pathfind.c` (run dedup one hex stricter; the stand-still's walk result
  kept; a landing hex needing no neighbour in the layer before it; the farthest landing hexes left
  out) each change the digest of the first reference game of `locust_woodland` / `jenner_desert`;
  the real build replays it. The existing sensitivity tests pass unchanged.
- **Memory safety:** `CFLAGS=-fsanitize=address,undefined` build, `MEGAMEK_TEST_PATHFIND_DIR`:
  `tests/test_pathfind_moves.py` + `tests/test_pathfind_ext.py` 67 passed, no sanitizer report on
  the module (the two tests that start `eval.py` / `train_ppo.py` in a subprocess fail there on
  ASAN's own interceptor check while importing torch under `LD_PRELOAD`, before the module is
  loaded); `tests/test_game_hash.py` 26 passed under the same build. Leak check: 40,000 calls of
  each function, answered and declined alternately: resident set 46.1 → 46.5 MB in the first 8,000,
  flat after.

- **Exhaustive equivalence (2026-11-30):** both functions over the whole input space of the
  supported boards and units, C branch coverage, eight seeded-error controls:
  [2026-11-26-fast-pathfinding.md](2026-11-26-fast-pathfinding.md) "Exhaustive equivalence".

- **Suites:** unit suite (`-n 4`, session-built module) 2,075 passed, 1 failed
  (`test_passive_starts::TestMeasurement::test_data_file_reproduces_the_tool`, failing on the base
  too); validation suite (`-n0 -m validation --trace-workers 4`, compiled form) 204 passed.

### Timing (item 2)

Per call, one process, best of 7 sweeps over 56 start hexes, enemy parked (µs / ms):

| Board | Unit | jump loop Python → C | `enumerate_moves` before → after |
|---|---|---|---|
| Woodland | Jenner | 165 → 36 µs (4.6×) | 0.95 → 0.63 ms (1.50×) |
| Woodland | UrbanMech | 54 → 12 µs (4.5×) | 0.11 → 0.05 ms (2.1×) |
| Desert Mountain 2 | Jenner | 159 → 35 µs (4.5×) | 0.68 → 0.40 ms (1.70×) |
| Desert Mountain 2 | UrbanMech | 52 → 12 µs (4.5×) | 0.10 → 0.05 ms (2.1×) |
| Grasslands | Jenner | 205 → 38 µs (5.4×) | 0.95 → 0.55 ms (1.72×) |
| Grasslands | UrbanMech | 88 → 13 µs (6.8×) | 0.15 → 0.06 ms (2.7×) |

Whole step, base vs item 2, one process per arm, arms interleaved, two repetitions (load average
2–5 from other agents' jobs; single runs differ by ±3 % between repetitions, so differences under
~3 % are not resolved):

| Cell | GC tuned (the deployed form), ms / step: base → item 2 | change | untuned (`game_hash.py time`, 16 games): base → item 2 | jump ms / step |
|---|---|---|---|---|
| Jenner Desert | 9.50, 9.57 → 8.89, 8.88 | −7 % | 10.5, 11.0 → 10.0, 9.8 | 1.08 → 0.32 |
| Jenner Grasslands | 13.06, 12.74 → 11.91, 11.86 | −8 % | 13.6, 14.3 → 13.1, 13.1 | 1.07 → 0.75 |
| Jenner Woodland | 11.36, 11.09 → 11.00, 11.12 | −1.5 % | 13.2, 13.8 → 12.8, 12.5 | 1.03 → 0.41 |
| UrbanMech Woodland | 3.18, 3.27 → 3.02, 3.04 | −6 % | — | — |
| UrbanMech Desert | 4.60, 4.77 → 4.72, 4.71 | 0 % | 4.68, 4.62 → 4.62, 4.30 | 0.19 → 0.06 |
| Locust Woodland | 13.17, 12.86 → 13.12, 12.46 | −2 % | 16.4, 15.6 → 16.1, 16.2 | — |
| Locust Grasslands | 12.89, 12.76 → 12.77, 12.60 | −1 % | 15.3, 15.6 → 14.9, 14.8 | — |
| Trebuchet Woodland | 6.27, 6.10 → 6.11, 6.02 | −2 % | 6.17, 5.83 → 5.54, 5.66 | — |

## Conclusion

- **Item 0 (GC tuning)** is the large one: −8 to −18 % step time on every Locust / Jenner / Trebuchet
  cell measured, −2 % on the UrbanMech, no result changed, no fingerprinted file touched.
- **Item 2** removes 0.6–0.8 ms of jump enumeration per Jenner step and builds every unit's ground
  move dicts in C: **−7 to −8 % on Jenner Desert / Grasslands, about −1.5 % (unresolved) on Jenner
  Woodland, −6 % / 0 % on the UrbanMech, −1 to −2 % (unresolved) on Locust and Trebuchet cells.** It
  meets the ~5 % bar on two of three Jenner cells and on one UrbanMech cell, not elsewhere. The prior
  of the fast-pathfinding entry (Jenner step 1.4× → ~1.6×, i.e. ~12 %) was too high: Princess's
  scoring and the observation now dominate the Jenner step, not movement.
- Together on the workstation: Jenner Desert 11.8 → 8.9 ms (−25 %), Jenner Woodland 14.6 → 11.1
  (−24 %), Locust Grasslands 13.1 → 10.6–12.7 depending on the run's load (the item 0 table is the
  cleaner reading: −18 %).

## Next steps

- Skid output selection in C (item 1, postponed 2026-11-29): paved boards only (BattleForce 2,
  Downtown); `enumerate_moves` there is 3.0 ms per call for a Locust on BattleForce 2 against
  < 1 ms on open boards. Design notes are in the BACKLOG row.
- The filters after the move list is built (`enumerate_moves`: two list comprehensions and the index
  loop, ~0.1 ms per call for every unit) and `_build_prone_moves_deque` in C: ~1–2 % of a step,
  only worth doing together with the item above.
- A paired box timing (Python 3.12) of one Locust and one Jenner lane with `MEGAMEK_GC_TUNING=0`
  against the default, to replace the workstation numbers.
