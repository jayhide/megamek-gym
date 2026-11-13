# Baselines: the recipe in every fair fight

The standing scoreboard: what the current training recipe achieves against Princess, unit by unit
and board by board, measured the same way every time. When the recipe changes (firing control,
starting-location variety, self-play, a new observation feature), rerun the same pairings and add
a column — the point of this page is that the numbers never get lost in a dated entry.

Measurement protocol (fixed; the numbers are only comparable if it stays fixed):

- **Mirror match** (`rl_unit == opponent_unit`), 1v1, sim backend, Princess opponent, 40-round cap,
  N/S deployment zones with `randomize_start: true`, seed 9401, 3M steps (38 envs × 128 steps × 616
  updates). Config per pairing: `configs/mirror_survey/<unit>_<board>.yaml`; queue
  `configs/queue_mirror_survey.yaml`.
- **Greedy win %** = mean of two `eval.py --deterministic --num-episodes 1000` runs (eval seeds 1
  and 2) on the run's final checkpoint; draw and loss shares over the 2,000 games. One training seed
  per pairing, so the per-cell noise is the ~2-point seed spread measured on the Woodland Trebuchet
  (81.2 ± 1.9 over three seeds) plus ~1 point of eval noise.
- Regenerate the tables from the records with `poetry run python tools/analysis/survey_table.py`
  (reads `runs/cnn-mir-<unit>-<board>-reach__9401__*/`; the checkpoints live on the box and are
  synced home by `sync_runs.py`).

## Reach-on recipe, 2026-11-13 (`docs/experiments/2026-11-12-mirror-survey.md`)

Recipe: `configs/reach_mirwood_on_s1.yaml` — CNN spatial agent, `enemy_reach_channels: true`,
`jump_mode: heuristic`, expected-damage reward, `gamma 0.9`, `vf_coef 0.25`, `ent_coef 0.05`.
Git `cc0c0bd` (megamek-gym) / `840699c` (megamek). Cells are greedy win % (draw share, mean rounds).

| Unit \ Board | Woodland | Desert Mtn 2 | BattleForce 2 | Downtown | Grasslands 32×17 | Mean |
|---|---|---|---|---|---|---|
| Locust LCT-1V | **87.3** (1 % d, 10 r) | **79.9** (0 % d, 11 r) | **78.5** (0 % d, 10 r) | **76.4** (13 % d, 14 r) | **81.5** (1 % d, 11 r) | 80.7 |
| Jenner JR7-D | **74.6** (1 % d, 10 r) | **70.1** (1 % d, 10 r) | **73.3** (1 % d, 10 r) | **75.0** (2 % d, 11 r) | **71.1** (1 % d, 10 r) | 72.8 |
| Preta C-PRT-O Invictus | **67.1** (6 % d, 22 r) | **73.1** (20 % d, 29 r) | **73.2** (2 % d, 19 r) | **9.6** (85 % d, 37 r) | **61.6** (8 % d, 24 r) | 56.9 |
| Trebuchet TBT-5S | **82.7** (0 % d, 8 r) | **77.2** (2 % d, 10 r) | **88.3** (1 % d, 9 r) | **46.3** (35 % d, 20 r) | **82.2** (0 % d, 8 r) | 75.3 |
| Hunchback HBK-4G | **75.5** (1 % d, 8 r) | **75.5** (10 % d, 14 r) | **80.6** (1 % d, 8 r) | **31.2** (48 % d, 24 r) | **73.5** (2 % d, 9 r) | 67.3 |
| UrbanMech UM-R60 | **74.5** (2 % d, 14 r) | **54.4** (37 % d, 24 r) | **77.0** (1 % d, 13 r) | **41.4** (42 % d, 26 r) | **76.2** (1 % d, 14 r) | 64.7 |
| Mean | 76.9 | 71.7 | 78.5 | 46.6 | 74.4 | 69.6 |

### Per pairing

| Pairing | Run | Train h | SPS | Train win % | Greedy per eval seed | W / L / D | Rounds |
|---|---|---|---|---|---|---|---|
| Locust / Woodland | `cnn-mir-locust-woodland-reach__9401__20261112_052210` | 15.1 | 55 | 66.1 | 87.1 / 87.5 | 1746 / 243 / 11 | 10.2 |
| Locust / Desert Mtn 2 | `cnn-mir-locust-desert-reach__9401__20261112_052212` | 13.1 | 63 | 60.0 | 79.2 / 80.6 | 1598 / 397 / 5 | 11.4 |
| Locust / BattleForce 2 | `cnn-mir-locust-bf2-reach__9401__20261112_052216` | 14.3 | 58 | 61.2 | 78.4 / 78.5 | 1569 / 423 / 8 | 10.4 |
| Locust / Downtown | `cnn-mir-locust-downtown-reach__9401__20261112_052219` | 10.3 | 80 | 59.5 | 76.5 / 76.3 | 1528 / 206 / 266 | 13.8 |
| Locust / Grasslands 32×17 | `cnn-mir-locust-grass-reach__9401__20261112_052207` | 18.8 | 44 | 59.1 | 81.0 / 82.1 | 1631 / 354 / 15 | 10.7 |
| Jenner / Woodland | `cnn-mir-jenner-woodland-reach__9401__20261112_052226` | 14.8 | 56 | 51.9 | 74.4 / 74.7 | 1491 / 484 / 25 | 10.4 |
| Jenner / Desert Mtn 2 | `cnn-mir-jenner-desert-reach__9401__20261112_052229` | 13.6 | 61 | 51.9 | 70.7 / 69.5 | 1402 / 580 / 18 | 9.7 |
| Jenner / BattleForce 2 | `cnn-mir-jenner-bf2-reach__9401__20261112_154043` | 12.2 | 68 | 55.1 | 72.3 / 74.3 | 1466 / 508 / 26 | 10.4 |
| Jenner / Downtown | `cnn-mir-jenner-downtown-reach__9401__20261112_182722` | 8.7 | 96 | 57.6 | 74.0 / 76.0 | 1500 / 459 / 41 | 11.4 |
| Jenner / Grasslands 32×17 | `cnn-mir-jenner-grass-reach__9401__20261112_052223` | 19.1 | 43 | 53.1 | 72.5 / 69.7 | 1422 / 551 / 27 | 10.4 |
| Preta / Woodland | `cnn-mir-preta-woodland-reach__9401__20261112_193934` | 8.2 | 101 | 43.2 | 67.1 / 67.1 | 1342 / 536 / 122 | 22.1 |
| Preta / Desert Mtn 2 | `cnn-mir-preta-desert-reach__9401__20261112_201306` | 6.2 | 134 | 52.6 | 73.5 / 72.7 | 1462 / 147 / 391 | 28.9 |
| Preta / BattleForce 2 | `cnn-mir-preta-bf2-reach__9401__20261112_202548` | 7.0 | 118 | 50.3 | 74.1 / 72.3 | 1464 / 487 / 49 | 19.4 |
| Preta / Downtown | `cnn-mir-preta-downtown-reach__9401__20261113_000944` | 5.7 | 145 | 5.7 | 10.6 / 8.5 | 191 / 114 / 1695 | 37.0 |
| Preta / Grasslands 32×17 | `cnn-mir-preta-grass-reach__9401__20261112_185624` | 11.6 | 71 | 41.9 | 62.0 / 61.3 | 1233 / 607 / 160 | 24.5 |
| Trebuchet / Woodland | `cnn-mir-treb-woodland-reach__9401__20261113_030247` | 6.5 | 127 | 70.6 | 83.6 / 81.7 | 1653 / 338 / 9 | 7.8 |
| Trebuchet / Desert Mtn 2 | `cnn-mir-treb-desert-reach__9401__20261113_034748` | 5.6 | 147 | 61.0 | 78.6 / 75.7 | 1543 / 423 / 34 | 10.4 |
| Trebuchet / BattleForce 2 | `cnn-mir-treb-bf2-reach__9401__20261113_041549` | 6.0 | 138 | 77.1 | 87.7 / 88.9 | 1766 / 221 / 13 | 8.8 |
| Trebuchet / Downtown | `cnn-mir-treb-downtown-reach__9401__20261113_041810` | 4.9 | 170 | 35.1 | 47.2 / 45.4 | 926 / 365 / 709 | 19.6 |
| Trebuchet / Grasslands 32×17 | `cnn-mir-treb-grass-reach__9401__20261113_002955` | 9.9 | 83 | 70.5 | 81.7 / 82.7 | 1644 / 350 / 6 | 8.1 |
| Hunchback / Woodland | `cnn-mir-hbk-woodland-reach__9401__20261113_062550` | 4.7 | 178 | 64.3 | 75.1 / 75.9 | 1510 / 471 / 19 | 8.4 |
| Hunchback / Desert Mtn 2 | `cnn-mir-hbk-desert-reach__9401__20261113_063457` | 4.4 | 190 | 61.6 | 74.9 / 76.1 | 1510 / 289 / 201 | 14.3 |
| Hunchback / BattleForce 2 | `cnn-mir-hbk-bf2-reach__9401__20261113_092458` | 4.7 | 178 | 71.9 | 81.5 / 79.7 | 1612 / 370 / 18 | 8.4 |
| Hunchback / Downtown | `cnn-mir-hbk-downtown-reach__9401__20261113_094223` | 4.1 | 201 | 19.9 | 32.1 / 30.3 | 624 / 426 / 950 | 24.3 |
| Hunchback / Grasslands 32×17 | `cnn-mir-hbk-grass-reach__9401__20261113_043135` | 8.3 | 99 | 65.6 | 74.8 / 72.3 | 1471 / 493 / 36 | 9.3 |
| UrbanMech / Woodland | `cnn-mir-urbie-woodland-reach__9401__20261113_102430` | 4.2 | 198 | 61.1 | 73.3 / 75.7 | 1490 / 476 / 34 | 14.5 |
| UrbanMech / Desert Mtn 2 | `cnn-mir-urbie-desert-reach__9401__20261113_102646` | 4.0 | 207 | 46.6 | 55.1 / 53.7 | 1088 / 176 / 736 | 24.2 |
| UrbanMech / BattleForce 2 | `cnn-mir-urbie-bf2-reach__9401__20261113_110030` | 4.0 | 207 | 65.0 | 77.7 / 76.2 | 1539 / 447 / 14 | 13.2 |
| UrbanMech / Downtown | `cnn-mir-urbie-downtown-reach__9401__20261113_110925` | 3.8 | 219 | 23.2 | 41.1 / 41.7 | 828 / 323 / 849 | 25.7 |
| UrbanMech / Grasslands 32×17 | `cnn-mir-urbie-grass-reach__9401__20261113_094346` | 6.5 | 128 | 62.8 | 77.4 / 75.1 | 1525 / 455 / 20 | 14.2 |

### How to read it

- **Open boards** (Woodland, Desert, BattleForce 2, Grasslands): 70–88 % for every unit but the
  Preta, ≤2 % draws almost everywhere. Losses are 10–25 % in nearly every cell.
- **Downtown** is the stalemate board for everything slower than a light: the draws are games in
  which the two units never find line of sight (see the diagnosis in the survey entry).
- **The Preta** is the slow-attrition unit: two PPCs on 11 heat sinks, ~4 damage per round against
  ~14 for the Trebuchet, so its games run 19–29 rounds and a share of them reach the cap.

## Adding a column

1. Train the same 30 pairings with the new recipe (copy `configs/mirror_survey/` with the changed
   fields and a new `exp_name` stem; keep seed 9401 so the comparison is paired on deployment /
   dice streams).
2. Chain the two evals in the queue file as `configs/queue_mirror_survey.yaml` does.
3. `tools/analysis/survey_table.py --prefix <new stem> --suffix <new suffix>` prints the new tables;
   paste them here under a dated heading with the git hashes, and link the experiment entry.
