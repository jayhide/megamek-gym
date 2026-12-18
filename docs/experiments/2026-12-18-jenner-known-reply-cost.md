# Why known reply costs the Jenner 2.2x, and an output-identical speed-up (T-1070)

> **Bottom line** — *Jenner known-reply cost: Princess's fire-plan search, now shared* · kind `infra` · verdict `measured`
> **Q:** Where does the extra time of a Jenner env step with known reply go, and can it be cut with every observation and game byte-identical?
> **A:** Its fire-plan searches: 84 destinations per known decision (Hunchback 25), each search per twist and arm flip. Shared per call: block -42 %, Jenner known-on step 1.93x to 1.55x a reach step; output identical.

Date: 2026-12-18 · Status: concluded
Git: megamek-gym `4e0e96f5` (base) → branch `t1070-jenner-reply`, megamek unchanged

## Hypothesis

The assignment's guess (`docs/TODO.md` T-1070): jump destinations in the known-reply ghosts. Before profiling we
expected the cost to be per destination (the block computes, per destination hex, Princess's fire plan both ways)
and the Jenner to have many more destinations than the other units (run 11 + jump 5). If the per-destination work
repeats computation that does not depend on what varies, it can be shared without changing a value.

## Setup

- Configs: `configs/batch_retrain_1218/jenner_woodland_s9401.yaml` (the batch retrain's Jenner cell: reach, known
  reply `zero`, water cover, contact counter, no-contact cost) with `known_reply_channels` on / off;
  `hbk_woodland_s9401.yaml` as the non-jumping contrast.
- Driver: a random masked policy from a fixed RNG (scratch script, not committed: env `reset` / `step`, the time
  inside `pred_reply.compute_known_replies`, and a sha256 over every observation's bytes and reward). The block
  does not feed back into the game, so the on / off arms play the same games.
- Timing: workstation, sim env only (no policy, no trainer), compiled pathfinder built in each worktree. Another
  agent ran sim rollouts on 6 threads throughout: absolute numbers are noisy, read the interleaved pairs.
  Master (`4e0e96f5`) and the branch were run interleaved, 3 reps x 25 games (318 steps) each.

## Results

**Where the time goes (cProfile, Jenner Woodland, 20 games, master).** `compute_known_replies` was 11.2 of 22.6 s
(49 %). Of it, `reply.expected_damage` → `firing.best_firing_plan` 10.6 s: Princess's fire plan, per destination,
from the enemy at the RL ghost and from the RL ghost at the enemy. The jump moves themselves cost nothing extra
(the enemy's move list is not enumerated on known decisions; `enemy_moves` is empty there).

| per known decision (random policy) | Jenner Woodland | Hunchback Woodland |
|---|---|---|
| destinations (`reply_from_ghosts` calls) | 84 | 25 |
| plan searches per `best_firing_plan` (twists) | 2.8 | 2.9 |
| full strikes per facing (arm flip) | 2 | 1 |
| known-reply ms per env step (master) | 22.8–23.5 | ~5 |

So the Jenner pays ~3.4x the destinations and 2x the strikes (it can flip its arms; the Hunchback cannot): the
fire-plan search runs about 6.5x as often per decision. Jumping matters only through the destination count.

**Avoidable work.** `compute_to_hit` reads the committed torso facing and the arm flip only in its arc test; the
rest (range, line of sight, every modifier) is the same for every facing. `best_firing_plan` called it per weapon
x twist (up to 3) x flip (2): the same number up to six times, with the shot's critical / kill estimate each time.
And the heat search (`calcFiringPlansUnderHeat`) reads only the strike's shots: two twists with the same weapons
in arc run the same search.

**The change** (`megamek_gym/sim/firing.py`, no movement / board / inside edit: the pathfinder fingerprint is
unchanged, nothing to rebuild on the box):

- `compute_to_hit(..., check_arc=False)` skips the arc test; `_committed_arc_ok` is the committed-twist arc test
  it uses otherwise;
- `_make_base_shot` = `_make_shot` without the arc test; `_make_shot` = arc test + `_make_base_shot` (its callers'
  results unchanged);
- `best_firing_plan` keeps, per call, a weapon -> base shot map and a (strike weapons, flip) -> heat-search result
  map, which `_best_plan_for_facing` fills and reads.

This also speeds every other caller of `best_firing_plan` (the game's own fire phase for both sides, Princess's
reply oracle, the predicted-reply block) for every unit, by the same mechanism, with the same output.

**Identity.**
- `tests/test_fire_plan_sharing.py` (new, 11 tests, ~10 s): on random-action game states of five pairings / three
  boards (Jenner mirror Woodland, Jenner v Hunchback BF2, Hunchback mirror Woodland, Trebuchet v Jenner Desert,
  Preta v Hunchback BF2), the RL unit ghosted at every second representative destination, both directions:
  `best_firing_plan` equals the pre-change per-facing search (kept in the test as the reference) field for field;
  `compute_to_hit(check_arc=False)` is every committed facing / flip's number when in arc, None otherwise (all six
  facings, both flips); the known-reply planes of every decision equal those computed with the reference search;
  a seeded-error control (a reference that never flips the arms) differs.
- `tools/validation/game_hash.py check` on `tests/data/game_hashes.json` (320 games, 40 cells) and
  `game_hashes_long.json` (88 games, 11 cells): **IDENTICAL**.
- The scratch driver's observation + reward hash: master and branch identical on every run (Jenner, known on and
  off, seeds 101 and 301).
- Validation (JVM) `tests/test_val_water_cover.py` + `tests/test_val_fire_plan.py`: 66 passed. Its helper
  `water_cover.compare_plans` records the plan's rated to-hit numbers by wrapping the shot builder; it now wraps
  `_make_base_shot` (the plan search no longer calls `_make_shot`). The recorded set per plan weapon is the same
  (one arc-free number, which every in-arc facing got before).
- Unit tests: full suite at `-n 4` on the branch, 4,955 passed, 1 failed: the docs index check, failing only on
  this entry before the index was rebuilt (passes after `experiment_index.py build`).

**Timing (interleaved pairs, ms per env step, Jenner Woodland, 25 games x 3 reps).**

| | master known on | master off | branch known on | branch off |
|---|---|---|---|---|
| rep 1 | 52.1 | 27.7 | 37.5 | 21.7 |
| rep 2 | 47.1 | 24.8 | 40.2 | 25.7 |
| rep 3 | 47.8 | 23.7 | 37.8 | 27.1 |
| mean | 49.0 | 25.4 | 38.5 | 24.9 |
| known-reply block alone | 23.1 | — | 13.4 | — |

Known on / off: 1.93x on master (the box's 2.2x includes the trainer), 1.55x on the branch. The block alone: -42 %;
the whole known-on step: -21 %. Known off: no measurable change on this load (the game's own fire plans are a
small share of a step).

## Conclusion

The Jenner's known-reply cost is the block's per-destination Princess fire-plan search, multiplied by its large
destination set (run 11 + jump 5) and its arm flip; jump destinations cost nothing else. Sharing the facing-free
part of the search within one call is output-identical and removes about 40 % of the block. The remaining block
cost is the heat search and the to-hit work proper, once per destination per direction: no further identical
sharing across destinations exists (every destination is a different attacker or target hex).

Estimate, not measured on the box: a Jenner known-reply run at ~0.8x its current env time; with the trainer's
share unchanged roughly 4.9 → ~4.0 box h per 1M, ~40 of the batch's 224 Jenner lane-h.

## Next steps

- T-1090 (`docs/TODO.md`): the line of sight is still drawn once per weapon inside the plan search (it is weapon-free);
  passing the call's line into the arc-free to-hit is a further identical saving, at most ~13 % of the block
  (`unit_fire_los`, 0.9 of 6.8 s in the 20-game profile, an upper bound: that count includes the game's own fire).
- No values-changing option was costed: anything cheaper than one plan search per destination and direction
  changes what the planes contain (e.g. the block on a subset of destinations), out of this item's scope.
- Box: the branch edits `firing.py` only; the pathfinder fingerprint is unchanged, nothing to rebuild.
