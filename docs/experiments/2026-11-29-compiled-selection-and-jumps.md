# GC tuning, compiled jump enumeration and move-dict output

Date: 2026-11-29 · Status: in-progress (item 0 concluded)
Git: megamek-gym branch `speed-c` off `legal-list-fixes` `a1a2e8d`; no Java change.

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
