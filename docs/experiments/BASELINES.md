# Baselines: the recipe in every fair fight

The standing scoreboard: what the current training recipe achieves against Princess, unit by unit
and board by board, measured the same way every time. When the recipe changes (firing control,
starting-location variety, self-play, a new observation feature), rerun the same pairings and add
a column — the point of this page is that the numbers never get lost in a dated entry.

Measurement protocol (fixed; the numbers are only comparable if it stays fixed):

- **Mirror match** (`rl_unit == opponent_unit`), 1v1, sim backend, Princess opponent, 40-round cap,
  N/S deployment zones (`deploy_axis: ns`; the E/W variant below is a separate measurement) with
  `randomize_start: true`, seed 9401, 3M steps (38 envs × 128 steps × 616
  updates). Config per pairing: `configs/mirror_survey/<unit>_<board>.yaml`; queue
  `configs/queue_mirror_survey.yaml`.
- **Greedy win %** = mean of two `eval.py --deterministic --num-episodes 1000` runs (eval seeds 1
  and 2) on the run's final checkpoint; draw and loss shares over the 2,000 games. One training seed
  per pairing, so the per-cell noise is the ~2-point seed spread measured on the Woodland Trebuchet
  (81.2 ± 1.9 over three seeds) plus ~1 point of eval noise.
- Regenerate the tables from the records with `poetry run python tools/analysis/survey_table.py`
  (reads `runs/cnn-mir-<unit>-<board>-reach__9401__*/`; the checkpoints live on the box and are
  synced home by `sync_runs.py`).

**Opponent start zones changed 2026-11-25** (`exclude_passive_opponent_starts`, default true; corrected the same day to per-strip lists): the opponent no longer deploys on the Downtown south cul-de-sac starts from which the sim's Princess never comes to the fight. Every cell on this page was trained and measured on the old zones. The start distribution changes for five Downtown cells (opponent zone 19–22 hexes → Hunchback 13, Trebuchet 14, Preta 15, Jenner 20, Locust 17); the UrbanMech Downtown cell and every other cell deploy as before, seed for seed. A checkpoint's own config (no key) evaluates with the switch off; `survey_table.py` marks cells evaluated on changed (†), mixed (‡) or the first, pooled lists (§, evals between `44d9392` and the fix) ([entry](2026-11-25-passive-opponent-starts.md), addendum).

How board-specific these numbers are: each checkpoint evaluated on the other four boards loses 22
points on average (own-board mean 69.6 vs off-board 47.3; Downtown and Desert nearly disjoint from
the flat boards) — [2026-11-14-cross-board-transfer.md](2026-11-14-cross-board-transfer.md), tables
from `tools/analysis/transfer_table.py`. A multi-board recipe gets its own column here.

## Reach-on recipe, 2026-11-13 (`docs/experiments/2026-11-12-mirror-survey.md`)

Recipe: `configs/reach_mirwood_on_s1.yaml` — CNN spatial agent, `enemy_reach_channels: true`,
`jump_mode: heuristic`, expected-damage reward, `gamma 0.9`, `vf_coef 0.25`, `ent_coef 0.05`.
Git `cc0c0bd` (megamek-gym) / `840699c` (megamek). Cells are greedy win % (draw share, mean rounds).

**UrbanMech cells are superseded (2026-11-24):** they were trained and measured while the sim never spent autocannon ammo; replayed with the 10-round AC/10 bin the same policies score 49.5 / 69.5 / 30.0 on Woodland / BattleForce 2 / Downtown (200 games each). Retrain pending ([entry](2026-11-24-urbanmech-downtown-draws.md)). The Hunchback's Downtown cell is unaffected; its other cells were not rechecked. **Second caveat (2026-11-24, [cross-validation](2026-11-24-empty-bin-crossval.md)):** every UrbanMech number here, and the finite-ammo retrain of 2026-11-25, comes from a sim that added +1 to hit an UrbanMech (not a MegaMek rule) and had no ammo conservation; Java's Princess also withdraws once her AC/10 is dry, which the sim does not model for any unit. The cells are replaced only by a retrain on the corrected sim. The finite-ammo retrain finished on the uncorrected sim (open boards 32.0 / 65.0 / 47.7 / 55.0, Desert 42.6, Downtown 30.9; [entry](2026-11-24-urbie-finite-ammo.md)) and is deliberately not entered here.

**Every cell on this page measured before `270ee95` (2026-11-24), all units:** the sim then fired shots at to-hit 13 or worse, which MegaMek's Princess fire control never takes (and which cannot hit). With that corrected the existing Trebuchet and Hunchback Woodland policies move 83.0 → 85.0 and 72.0 → 74.0 on 200 greedy games each (reviewer's measurement, 22 and 46 games changing outcome; [cross-validation entry](2026-11-24-empty-bin-crossval.md)): about +2, within noise, on the two cells measured. The cells are left as measured.

**Preta cells are superseded (2026-11-25):** they were trained and measured while the sim gave the Preta 11 heat capacity instead of 22 (double heat sinks), which made it fire one PPC per round. The same policies replayed on the corrected sim (500 games each, not retrained) score 74.6 / 68.0 / 79.0 / 17.2 / 72.2 on Woodland / Desert Mtn 2 / BattleForce 2 / Downtown / Grasslands, with draws at 2 / 21 / 1 / 76 / 2 %. Every other table on this page that has a Preta row carries the same caveat. Retrain prepared, not dispatched ([entry](2026-11-24-preta-double-heat-sinks.md)). In the same replays the Hunchback's Desert Mtn 2 cell falls about 10 points under the current ammo rules (74.7 → 64.7, 300 games); its Woodland, BattleForce 2 and Grasslands cells do not move.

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

### Grasslands E/W deployment — the horizon test (2026-11-14)

Same recipe, seed and board as the Grasslands column with `deploy_axis: ew` (zones on the board's
32-hex axis; opening distance 27–30 hexes vs 13–15 under N/S). Configs
`configs/mirror_survey_ew/<unit>_grass_ew.yaml`, queue `configs/queue_mirror_survey_grass_ew.yaml`.
Kept out of the five-board means above (one board, a deployment variant); it answers one question —
does the recipe reach contact across a 32-hex opening? — and the answer is yes for every unit.

| Unit | Grasslands N/S | Grasslands E/W | Δ |
|---|---|---|---|
| Locust LCT-1V | **81.5** (1 % d, 11 r) | **78.0** (0 % d, 12 r) | −3.5 |
| Jenner JR7-D | **71.1** (1 % d, 10 r) | **72.5** (1 % d, 11 r) | +1.4 |
| Preta C-PRT-O Invictus | **61.6** (8 % d, 24 r) | **65.3** (4 % d, 21 r) | +3.7 |
| Trebuchet TBT-5S | **82.2** (0 % d, 8 r) | **85.3** (1 % d, 9 r) | +3.1 |
| Hunchback HBK-4G | **73.5** (2 % d, 9 r) | **82.5** (1 % d, 11 r) | +9.0 |
| UrbanMech UM-R60 | **76.2** (1 % d, 14 r) | **79.5** (1 % d, 17 r) | +3.3 |
| Mean | 74.4 | 77.2 | +2.8 |

| Pairing | Run | Train h | SPS | Train win % | Greedy per eval seed | W / L / D | Rounds |
|---|---|---|---|---|---|---|---|
| Locust / Grasslands 32×17 E/W | `cnn-mir-locust-grassew-reach__9401__20261113_204208` | 10.9 | 76 | 59.2 | 78.0 / 78.1 | 1561 / 432 / 7 | 11.9 |
| Jenner / Grasslands 32×17 E/W | `cnn-mir-jenner-grassew-reach__9401__20261113_204210` | 11.1 | 74 | 53.5 | 73.9 / 71.1 | 1450 / 530 / 20 | 11.2 |
| Preta / Grasslands 32×17 E/W | `cnn-mir-preta-grassew-reach__9401__20261113_204213` | 9.0 | 92 | 44.0 | 65.6 / 65.0 | 1306 / 619 / 75 | 21.4 |
| Trebuchet / Grasslands 32×17 E/W | `cnn-mir-treb-grassew-reach__9401__20261113_204216` | 8.6 | 96 | 72.1 | 85.6 / 85.1 | 1707 / 281 / 12 | 9.0 |
| Hunchback / Grasslands 32×17 E/W | `cnn-mir-hbk-grassew-reach__9401__20261113_204220` | 7.6 | 110 | 74.8 | 82.0 / 83.1 | 1651 / 330 / 19 | 11.0 |
| UrbanMech / Grasslands 32×17 E/W | `cnn-mir-urbie-grassew-reach__9401__20261113_204222` | 7.3 | 113 | 69.7 | 79.0 / 79.9 | 1589 / 399 / 12 | 17.1 |

### How to read it

- **Open boards** (Woodland, Desert, BattleForce 2, Grasslands): 70–88 % for every unit but the
  Preta, ≤2 % draws almost everywhere. Losses are 10–25 % in nearly every cell.
- **Downtown cells predate the 2026-11-16 deployment fix**: 3 of the opponent's 22 start hexes were sealed pockets for the Hunchback, Trebuchet, Preta and Locust (13.5 % forced draws), and the draws are a reward artifact rather than a limit of the pairing ([2026-11-16-downtown-draw-cause.md](2026-11-16-downtown-draw-cause.md)). On the fixed deployment the same checkpoints score 35.5 (Hunchback, 39.6 % draws) and 52.6 (Trebuchet, 26.5 %); retrained with `cover_requires_los: true` they score 40.8 (36.3 % draws) and 74.0 (1.1 %). `cover_requires_los` is the config default from 2026-11-17, so every cell of this table was trained under the previous recipe (flag off); only the two Downtown cells above have been re-measured. Re-measure before comparing a new recipe on this column.
- **Downtown** is the stalemate board for everything slower than a light: the draws are games in
  which the two units never find line of sight (see the diagnosis in the survey entry).
- **The Preta** is the slow-attrition unit: two PPCs on 11 heat sinks, ~4 damage per round against
  ~14 for the Trebuchet, so its games run 19–29 rounds and a share of them reach the cap.
  *(2026-11-25: this was the sim, not the unit. Its 11 sinks are double; with the 22 capacity
  MegaMek gives it the same policies deal 5.7–8 damage per round on the flat boards and finish in
  14–19 rounds. See the note above the table.)*
- **Horizon is not the constraint.** With the zones on Grasslands' long axis (27–30-hex opening)
  every unit still closes and finishes, draws stay ≤1 % (Preta 4 %), and the mean rises 2.8 points.
  What stalls Downtown is line of sight, not the 40-round cap or `gamma 0.9`.

## Multi-board recipe, first measurements (2026-11-15)

Not a full column yet: `board_pool` over the four 16×17 boards (per-env assignment, Grasslands held
out), same protocol otherwise, three units — [2026-11-14-multi-board-training.md](2026-11-14-multi-board-training.md).
Each row is **one** policy evaluated on all five boards; compare with the unit's row of specialists
above.

| Unit, budget (training seed) | Woodland | Desert Mtn 2 | BattleForce 2 | Downtown | Grasslands 32×17 (held out) | Mean of 5 | Specialists' mean of 5 |
|---|---|---|---|---|---|---|---|
| Trebuchet, 3M (9401) | 78.2 | 72.8 | 82.6 | 40.5 | 69.5 | 68.7 | 75.3 |
| Trebuchet, 3M (9402) | 79.0 | 71.5 | 83.5 | 40.9 | 69.1 | 68.8 | 75.3 |
| Trebuchet, 6M (9401) | 81.0 | 74.0 | 86.0 | 42.4 | 73.4 | 71.4 | 75.3 |
| Locust, 3M (9401) | 78.4 | 76.9 | 77.7 | 49.6 | 69.6 | 70.4 | 80.7 |
| Locust, 3M (9402) | 79.0 | 77.5 | 78.2 | 52.2 | 70.0 | 71.4 | 80.7 |
| Locust, 6M (9401) | 85.2 | 86.4 | 85.6 | 62.0 | 82.8 | 80.4 | 80.7 |
| Hunchback, 3M (9401) | 71.8 | 57.0 | 76.5 | 8.4 | 63.5 | 55.4 | 67.3 |

Preta / Downtown with a second training seed (9402): 23.8 (63 % draws) against the table's 9.6
(85 %) — that cell is seed-sensitive and draw-bound; read it as 10–24.

### Pool vs budget (2026-11-20)

From [2026-11-18-pool-vs-budget.md](2026-11-18-pool-vs-budget.md). **Downtown cells in this block
are on the connected deployment** (19 opponent start hexes), unlike the rows above.

| Unit, budget (training seed), cover flag | Woodland | Desert Mtn 2 | BattleForce 2 | Downtown (draws) | Grasslands 32×17 (held out) |
|---|---|---|---|---|---|
| Trebuchet, 6M (9401), off | 81.0 | 74.0 | 86.0 | 48.9 (26.3 %) | 73.4 |
| Trebuchet, 6M (9402), off | 80.4 | 75.2 | 86.8 | 69.2 (1.3 %) | 69.8 |
| Locust, 6M (9401), off | 85.2 | 86.4 | 85.6 | 68.8 (0.8 %) | 82.8 |
| Locust, 6M (9402), off | 87.8 | 85.3 | 87.1 | 74.0 (1.1 %) | 81.8 |
| Trebuchet, 3M (9401), on | 78.2 | 71.4 | 82.7 | 45.4 (25.9 %) | 70.8 |
| Trebuchet, 3M (9402), on | 75.8 | 69.8 | 82.8 | 54.1 (17.3 %) | 72.2 |
| Hunchback, 3M (9401), on | 72.2 | 55.9 | 77.3 | 7.8 (86.0 %) | 61.5 |

6M Locust specialists (seed 9401, flag off): Desert Mtn 2 87.1 (3M: 79.9), BattleForce 2 89.2
(3M: 78.5) — the 3M Locust cells of the main table are not converged.

Downtown specialists re-measured on the connected deployment (greedy win %, draws):

| Unit | Old checkpoint (flag off) | Retrained with `cover_requires_los: true` |
|---|---|---|
| Trebuchet | 52.6 (26.5 %) | 74.0 (1.1 %) |
| Hunchback | 35.5 (39.6 %) | 40.8 (36.3 %) |
| Preta | 11.4 (81.9 %); seed 9402: 28.2 (57.6 %) | 66.2 (13.7 %) |
| UrbanMech | 41.4 (42 %; zone unchanged by the fix) | 44.0 (41.6 %) |
| Locust | 86.0 (0.7 %) | not retrained |
| Jenner | 75.0 (2 %; zone unchanged) | not retrained |

## Adding a column

1. Train the same 30 pairings with the new recipe (copy `configs/mirror_survey/` with the changed
   fields and a new `exp_name` stem; keep seed 9401 so the comparison is paired on deployment /
   dice streams).
2. Chain the two evals in the queue file as `configs/queue_mirror_survey.yaml` does.
3. `tools/analysis/survey_table.py --prefix <new stem> --suffix <new suffix>` prints the new tables;
   paste them here under a dated heading with the git hashes, and link the experiment entry. Pass
   `--boards woodland,desert,bf2,downtown,grass` so the five-board means stay comparable, and
   `--boards grassew` for the E/W block if the variant was rerun too.
