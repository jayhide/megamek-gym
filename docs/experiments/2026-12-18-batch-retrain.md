# Batch scoreboard retrain on the upstream-MegaMek sim (D-036)

> **Bottom line** — *Batch scoreboard retrain on the upstream sim (D-036)* · kind `experiment` · verdict `in-progress`
> **Q:** What does the decided recipe score in every standing scoreboard cell on the sim and Princess of the upstream-MegaMek cut-over?
> **A:** Running.

Date: 2026-12-18 · Status: prepared, not dispatched (box file after D-035's `99zi-hiding-tiebreak.yaml`)
Git: megamek-gym branch `retrain-prep` off master `530e13d7`; megamek unchanged (no Java). Smoke on the workstation
at that head, compiled pathfinder `0d549d9e3973a716` (the box's).

## Question

Every checkpoint in [BASELINES.md](BASELINES.md) was trained before the upstream-MegaMek cut-over: a different
Princess (everything before `66c6f3b`), the upstream rules ports, Java's start facings and deployment roll (`t880`:
every seeded game changes), new Downtown opponent start lists and move list. The user decided one batch retrain
of the scoreboard with the recipe of 2026-12-16 / 2026-12-18, dispatched right after D-035
([DECISIONS](../DECISIONS.md)). This entry prepares that file and fixes, before any run, what it measures and how it
is read. It is a **re-baseline, not an A/B**: no old cell is a control (below, "Comparability"). The thorough
scoreboard review the user asked for after all retraining (decision 2026-12-01) reads this column; it is its own
entry.

## Recipe

Every config is its cell's last scoreboard config with these keys set. The keys whose default already is the value
are written anyway, so the files state the recipe and no later default change can move it:

| Key | Value | Source |
|---|---|---|
| `total_timesteps` | 3,000,000 (616 updates of 38 x 128) | the scoreboard protocol; no 6M (user 2026-12-14) |
| `ent_coef_end` | 0.005 (linear from `ent_coef` 0.05, `ent_anneal_start` 0) | decision 2026-12-16, [D-029](2026-12-16-ent-anneal-new-princess.md) |
| `known_reply_channels` / `known_reply_fill` | true / `zero` (needs `enemy_reach_channels: true`) | decision 2026-12-18 |
| `obs_divided_java` | true (Java's side of a divided line in every observation reader and the Cover gate) | T-023, decision 2026-12-16 |
| `water_cover_channel` | true (depth-1 water leg cover plane) | T-683, decision 2026-12-16 |
| `auto_wake_pilot` | false (the base configs pin it **true**: overridden) | T-361 |
| `exclude_passive_opponent_starts` | true (today's lists: Downtown 21 starts out) | decision 2026-12-16 |
| `cover_requires_los` | true | the scoreboard protocol |

Not in the recipe and left at their defaults: `obs_los_rule` (off; T-023 is the divided-line rule, not the
firing-rule LOS of the observation), `known_reply_flag`, `princess_reply_channels` / `predicted_reply_channels`,
`board_pool`, `time_cost`, `rl_physical`, `allow_sprint`. The retired keys (`use_cnn`, `max_destinations`,
`cnn_embed_dim`) are dropped from the files.

**The two open choices are one switch each** (`tools/analysis/batch_retrain_configs.py`), applied to every config:

- `--penalty none | nc | grace`: D-035's rule ([tie-break](2026-12-18-urbie-hiding-tiebreak.md)); D-030's arm keys
  (`nc` = `no_contact_cost` 0.1; `grace` = that plus `no_contact_grace` 2 and `contact_counter_channel`).
- `--planes none | us | dm | both`: D-010's rule ([unit-state block](2026-12-17-unit-state-block.md)).

The committed files are the default guess, `--penalty grace --planes none`: D-035's predictions give `grace` 65 %,
D-010's give "neither" 35 %, the largest single branch. Regenerate for any other combination:

```bash
poetry run python tools/analysis/batch_retrain_configs.py --penalty <none|nc|grace> --planes <none|us|dm|both> \
    [--split <none|board|ew|seed>]
poetry run pytest tests/test_batch_retrain_configs.py -q -n0
```

The queue header records the three choices; `--check` reads them back and fails unless the files are what they
write. The test pins the recipe keys on every config, that each config differs from its base only by the recipe,
the switches, the seed and the run name, and that each switch value writes its keys and nothing else.

## Cells and seeds

The standing scoreboard, every cell of BASELINES.md's current sections:

| Block | Cells | Seeds | Runs | Base config |
|---|---|---|---|---|
| Open boards | 6 mirrors x Woodland, Desert Mountain 2, Grasslands N/S, Grasslands E/W | 9401, 9402 | 48 | `configs/open_board_retrain_1202/` (`sb1202`) |
| BattleForce 2 | 6 mirrors | 9401, 9402 | 12 | `configs/bf2_retrain/` (`sb1130`) |
| Downtown | 6 mirrors | 9401, 9402 | 12 | `configs/scoreboard_retrain/` (`sb1125`) |
| Asymmetric (Woodland) | Preta vs Hunchback, Hunchback vs Preta | 9501–9503 | 6 | `configs/pred_reply_pr1201/reach_s*`, `configs/open_board_retrain_1202/hb_preta_reach_s*` |

78 runs, each with 2 x 1,000 greedy evals chained (eval seeds 1, 2): 234 queue commands. Run names
`cnn-mir-<unit>-<board>-br1218` (`cnn-preta-hb-br1218`, `cnn-hb-preta-br1218`), so `survey_table.py --suffix br1218`
reads the column.

- **Two seeds per cell** is the scoreboard's convention since `sb1202`: the cell value is the two-seed mean, and
  |9401 − 9402| > 10 flags a seed-sensitive cell (the Locust Desert was one in both earlier retrains). The
  asymmetric pairings keep their three seeds.
- **Downtown is in.** It has no cell on the current sim: its `sb1125` cells predate the skid, building, long-range
  pathing, step-search and start-list changes that decide a large share of its games (SUMMARY "The scoreboard"). The review
  that follows needs every board; the block costs 79 lane-h (13 h on 8 lanes alone).
- **The asymmetric pairings are in** because BASELINES.md carries them as standing rows (46 lane-h). They are the
  cheapest block to drop; dropping them is an edit to `ASYM` in the generator, not a switch.

## Box time

Estimated by `batch_retrain_configs.py --estimate`: box wall hours per 1M steps with 8 lanes busy. Measured on
the new sim with known reply where a run exists (created → ended of `run.json`):

| Cell | h / 1M | Runs |
|---|---|---|
| Jenner Woodland | 4.89 | D-010 `us1217` 1M, 8 runs 4.81–4.96 |
| Locust Woodland / Desert | 3.07 / 2.62 | D-028 `kn1216` 3M; D-030 `hs3m` 3M, 6 runs |
| Preta Woodland | 2.41 | D-028 `kn1216` 3M |
| Trebuchet Desert | 1.72 | D-030 / D-010 1M, 16 runs (3M: 1.56–2.24) |
| Hunchback Woodland / Desert | 1.35 / 1.30 | D-010 1M; D-030 3M + D-028 |
| UrbanMech Desert | 1.13 | D-030 3M, 8 runs |

Every other cell: its last scoreboard run's h / 1M times the unit's factor (measured / last scoreboard on the
measured cells): Locust 1.66, **Jenner 2.89**, Preta 1.80, Trebuchet 1.51, Hunchback 1.27, UrbanMech 1.53 (the
asymmetric pairings take the Preta's). Downtown's `sb1125` rates are first scaled by the unit's `sb1202` / `sb1125`
Woodland ratio. A 1,000-game eval is 0.055 h per (h / 1M). The water-cover plane (and grace's counter) are inside
the measured rates' noise; `--planes` adds 5–8 %.

**One file: 755 lane-h, ~96 h wall (4.0 days), ~110 h (4.6 days) if every run is 15 % slower.** That is at the
4-day line, so the generator also writes two-file splits (part a first; each line on 8 lanes):

| `--split` | Part a | Part b | What the review has after part a |
|---|---|---|---|
| `none` | 78 runs, 755 lane-h, **96 h** | — | everything at the end |
| `board` | 16x17 boards + asymmetric: 54 runs, 408 lane-h, **52 h** | Grasslands N/S + E/W: 24 runs, 348 lane-h, **46 h** | Woodland, Desert, BattleForce 2, Downtown, both seeds |
| `ew` | all but Grasslands E/W: 66 runs, 574 lane-h, **74 h** | Grasslands E/W: 12 runs, 181 lane-h, **27 h** | every board but the E/W variant |
| `seed` | first seed of every cell: 38 runs, 370 lane-h, **47 h** | the other seeds: 40 runs, 385 lane-h, **51 h** | every cell, one seed (no seed-sensitivity flag) |

`board` puts first the boards where the open questions are (Desert's stands, Downtown with no current cell) and
last the two 32x17 layouts, the slowest per run and the steadiest (every Grasslands cell held within ±2.6 between
the last two retrains). `ew` is the way to cut cost: E/W is a deployment-axis variant of Grasslands and not in the
five-board mean; part b can be skipped for 181 lane-h. `seed` gives a full but single-seed reading early.
Back to back, a split costs about one tail (~2 h) more than one file. The longest single runs are the Jenner's on
Grasslands (23–26 h): each file starts with them.

**The Jenner is 30 % of the batch** (224 lane-h): known reply costs it 2.2x a reach run on the new sim (Jenner Woodland
reach `ea1215` 2.2 h / 1M, kzero `us1217` 4.9), against 1.2–1.45x on the other units (D-028). D-010 estimated 2.66
for that cell. T-1070.

## Comparability

No old cell is paired with a new one, so the change from an old cell is context, never a "holds / moved" test:

| Old record | Comparable? | What differs besides the recipe |
|---|---|---|
| `sb1202` open boards, `sb1130` BattleForce 2 (sim `39f3d84`) | no | Princess (herding, unmoved-enemy estimate, `MoveToContact`, ...), upstream rules ports, start facings and deployment roll (every seeded game), `auto_wake_pilot` |
| `sb1125` Downtown (sim `632bfc5`) | **least** | all of the above, plus the Downtown opponent start list (21 starts out, was 12), the move-list fix and roof rules, skid and building rules |
| `pr1201` / `sb1202` asymmetric pairings | no | as the open boards |
| D-030 `hs3m` (Desert x Locust, Trebuchet, Hunchback, UrbanMech; 3M; ctl / nc / grace) | nearest, not paired | seeds 9405 / 9406; `obs_divided_java` off, no water plane, `auto_wake_pilot` on; sim `1b7f6a9` |
| D-035 `tb1218` (UrbanMech Desert, 3M) | nearest, not paired | seeds 9407–9409, no water plane, `auto_wake_pilot` on |
| D-028 `kn1216` kzero (Locust / Preta Woodland, Trebuchet / Hunchback Desert, 3M) | nearest, not paired | no entropy anneal, divided line off, no water plane, auto-wake on |

The D-010 `us1217` runs are 1M: not comparable on level.

## Reading (committed before any run)

0. **Validity.** Every run completed 616 updates on the deploy head, `dirty: false`, compiled pathfinder fingerprint
   recorded, `auto_wake_pilot` false and the chosen switches in its saved config; every eval 1,000 deterministic
   episodes with the deploy-zone hash. A failed run is rerun before the column is written.
1. **The column.** Per cell: the two-seed mean greedy win %, W − L, draw share, rounds; on Desert Mountain 2 the
   parked share of the draws (`weapon_loss.py run`, as BASELINES). Seed-sensitive cells (|9401 − 9402| > 10) show
   both seeds and no single value. New BASELINES section on top, its tables from `survey_table.py --suffix br1218`;
   every older section is marked as a record of an older sim.
2. **Guard against a broken cell.** Where a same-sim reference exists (the "nearest" rows), a cell whose two-seed
   win % is more than 8 points below the reference's mean is replayed in the viewer and its training curves read
   before it goes into BASELINES: the recipe differs from those runs by one to three keys, none expected to cost
   that much. A cell under 50 % on a board where its last cell was over 65 % is read the same way.
3. **Context.** Each cell's change from its last scoreboard cell is printed with the comparability mark above, and
   explained only where it exceeds 8 points.
4. **Afterwards** (not part of this file): the thorough scoreboard review (decision 2026-12-01) as its own entry;
   SUMMARY's scoreboard claims rewritten from the new column.

## Predictions (committed before any run)

| Quantity | Prediction | Confidence |
|---|---|---|
| all 78 runs and 156 evals complete without a rerun | yes | 80 % |
| wall time within ±15 % of the estimate (per file) | yes | 60 % |
| Desert Mountain 2 column mean above `sb1202`'s 62.3 by ≥ 4 points | yes | 70 % |
| UrbanMech Desert draw share under 15 % (was 33 %) with `grace` / `nc` | yes | 75 % |
| a seed-sensitive cell (\|9401 − 9402\| > 10) | at least one | 55 % |
| Downtown: ≥ 3 of 6 cells move > 8 points from `sb1125` | yes | 70 % |
| step 2 fires on some cell | no | 75 % |

## Dispatch (for the director)

1. When D-035 closes: `batch_retrain_configs.py --penalty <D-035's pick> --planes <D-010's pick> --split <choice>`,
   the test, commit on this branch, review, merge.
2. Deploy master to the box as D-035 was (rebuild the queue image, both game-hash references IDENTICAL, smoke) and
   record the head.
3. Copy the (first) queue file under a dotted name into the inbox and rename it to `99zj-batch-retrain.yaml`
   (split: `99zj-batch-retrain-a.yaml`, then `99zk-batch-retrain-b.yaml`; the next free prefix if taken).
4. Confirm pickup; the first `run.json`: deploy head, compiled, seed 9401, `...-br1218`.

## Records (preparation)

- `tools/analysis/batch_retrain_configs.py` (`--penalty`, `--planes`, `--split`, `--check`, `--estimate`), 78 configs
  in `configs/batch_retrain_1218/`, `configs/queue_batch_retrain_1218.yaml` (grace, no planes, one file).
- `tests/test_batch_retrain_configs.py` (19 tests).
- Workstation smoke (`train_queue.py --detach`, 2 lanes, `runs/queue__20261218_103623`): UrbanMech Downtown 9401 and
  Jenner Woodland 9402 configs with 4 envs x 4 updates, both completed 4 / 4, compiled `0d549d9e3973a716`; `eval.py`
  of 4 greedy episodes on the UrbanMech checkpoint ran.

## Next steps

- D-037: an eval-only pass of the `sb1202` / `sb1130` / `sb1125` checkpoints on the deploy head (2 x 1,000 games
  each, ~20 lane-h) would give the old recipe on the new sim per cell, so the change from an old cell splits into
  sim and recipe. Optional; the director's call.
- T-1070: the Jenner's known-reply cost.
