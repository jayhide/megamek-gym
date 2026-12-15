# Cross-board transfer of the mirror-survey checkpoints

> **Bottom line** — *Cross-board transfer of the survey checkpoints* · kind `diagnostic` · verdict `measured`
> **Q:** How much of each scoreboard cell is specific to the training board?
> **A:** Own-board mean 69.6 % vs 47.3 % off-board (-17 to -26 per unit); Downtown and Desert barely transfer either way. The recipe learns the board, so multi-board training was proposed.

Date: 2026-11-14 · Status: concluded (2026-11-15)
Git: megamek-gym `2f94c57` (+ this entry's configs), megamek `984a23338e`

**Note (2026-11-25) — Preta row superseded:** the sim these evals used gave the Preta half its heat capacity (one PPC per round). Its own-board cells replay 6–16 points higher on the flat boards on the corrected sim; the off-board cells were not replayed. The entry's conclusion (the recipe learns the board) does not rest on the Preta. See [the heat-capacity entry](2026-11-24-preta-double-heat-sinks.md); results below are left as measured.

## Hypothesis

The reach-on recipe trains one policy per unit × board pairing
([BASELINES.md](BASELINES.md), 30 checkpoints). The Project Goal wants a policy that plays well on
*any* board, so the question is how much of each scoreboard cell is the board it was trained on.
Expectation: transfer among the four 16×17 boards loses some points (the Woodland / BattleForce 2 /
Desert checkpoints should be close to interchangeable, Downtown is a different game), and the
Grasslands 32×17 checkpoints transfer in both directions because the conv heads are board-size
agnostic (`load_spatial_agent` builds the agent at the eval board's size; verified locally on
3-episode smokes in both directions before dispatch). A checkpoint that collapses off its own board
(e.g. a 16×17 agent that never learned to close across 32 hexes) would mean the recipe is learning
the board's geometry, not the unit's play, and that multi-board training (Future Goal 2, starting-
location variety, extended to boards) comes before firing control in the recipe sequence.

## Setup

- Checkpoints: the 30 survey runs `runs/cnn-mir-<unit>-<board>-reach__9401__*/checkpoints/latest.pt`
  (the completed one per pairing; run ids in the per-pairing table of [BASELINES.md](BASELINES.md)).
- Evals: each checkpoint on the other four boards, `eval.py --config configs/mirror_survey/<unit>_<dst>.yaml
  --deterministic --num-episodes 1000 --seed 1` — the target board's own survey config, so the unit,
  deployment zones, 40-round cap and reach channels are the survey's; only the weights come from
  another board. 120 evals, one eval seed each (the ±1-point eval noise is far below the transfer
  effects of interest; the own-board cells have two seeds in BASELINES).
- Records land in the *source* run's `evals/` with `args.config` set to the target config;
  `tools/analysis/survey_table.py` skips such records so the own-board scoreboard stays clean.
- Queue: `configs/queue_transfer_downtown60.yaml` (shared with
  [2026-11-14-downtown-horizon-60.md](2026-11-14-downtown-horizon-60.md), whose two training runs
  lead the file), dispatched as inbox file `94-transfer-downtown60.yaml`. No code change on the box.

## Runs

<!-- dated progress lines from the watcher; table at close-out -->

- 2026-11-14 19:09 UTC — dispatched as inbox file `94-transfer-downtown60.yaml`, queue
  `runs/queue__20261114_190911` (8 lanes). The six eval lanes started on the four 60-round Downtown
  evals and the Preta → Grasslands transfers; the two Downtown 60-round training runs hold the other
  two lanes for ~5 h, so the 120 transfer evals share six lanes until then (~14 min each on average
  in the survey; the Grasslands-target and light-unit evals run 30–45 min).
- 2026-11-15 05:33 UTC — inbox file moved to `done/`: all 130 entries succeeded (120 transfer
  evals, 15–61 min each; the two Downtown runs and their evals belong to the other entry). Tables
  below from `poetry run python tools/analysis/transfer_table.py`.

## Results

Cells are greedy win % (draw share, mean rounds) of the checkpoint trained on the row's board when
evaluated on the column's board, 1000 deterministic games, eval seed 1. The bold diagonal is the
own-board number from [BASELINES.md](BASELINES.md) (two eval seeds). "Transfer loss" is own-board
mean minus off-board mean; "best single source" is the one checkpoint whose mean over all five
boards is highest — the best a single survey policy does as a stand-in for the multi-board policy.

#### Summary

| Unit | Own-board mean | Off-board mean | Transfer loss | Best single source (mean over all boards) |
|---|---|---|---|---|
| Locust LCT-1V | 80.7 | 54.3 | +26.4 | Desert Mtn 2 (64.8) |
| Jenner JR7-D | 72.8 | 55.8 | +17.0 | BattleForce 2 (62.3) |
| Preta C-PRT-O Invictus | 56.9 | 33.4 | +23.5 | Woodland (54.3) |
| Trebuchet TBT-5S | 75.3 | 54.0 | +21.4 | Desert Mtn 2 (64.5) |
| Hunchback HBK-4G | 67.3 | 42.3 | +25.0 | BattleForce 2 (54.6) |
| UrbanMech UM-R60 | 64.7 | 43.9 | +20.8 | Woodland (52.0) |
| Mean | 69.6 | 47.3 | +22.4 | |

#### Locust LCT-1V

| Trained on \ Evaluated on | Woodland | Desert Mtn 2 | BattleForce 2 | Downtown | Grasslands 32×17 | Off-board mean |
|---|---|---|---|---|---|---|
| Woodland | **87.3 (1 % d, 10 r)** | 70.5 (1 % d, 11 r) | 68.6 (0 % d, 11 r) | 14.9 (16 % d, 16 r) | 67.1 (1 % d, 11 r) | 55.3 |
| Desert Mtn 2 | 78.6 (0 % d, 12 r) | **79.9 (0 % d, 11 r)** | 74.5 (0 % d, 12 r) | 20.7 (2 % d, 14 r) | 70.1 (1 % d, 12 r) | 61.0 |
| BattleForce 2 | 69.7 (1 % d, 11 r) | 74.4 (0 % d, 11 r) | **78.5 (0 % d, 10 r)** | 28.6 (16 % d, 19 r) | 69.9 (1 % d, 11 r) | 60.7 |
| Downtown | 40.2 (1 % d, 11 r) | 30.5 (1 % d, 10 r) | 40.4 (1 % d, 10 r) | **76.4 (13 % d, 14 r)** | 41.6 (1 % d, 11 r) | 38.2 |
| Grasslands 32×17 | 81.8 (1 % d, 11 r) | 73.4 (0 % d, 10 r) | 52.4 (1 % d, 11 r) | 17.8 (12 % d, 15 r) | **81.5 (1 % d, 11 r)** | 56.4 |
| Own-board (diagonal) − best transfer | +5.5 (from Grasslands 32×17) | +5.5 (from BattleForce 2) | +4.0 (from Desert Mtn 2) | +47.8 (from BattleForce 2) | +11.5 (from Desert Mtn 2) | |

#### Jenner JR7-D

| Trained on \ Evaluated on | Woodland | Desert Mtn 2 | BattleForce 2 | Downtown | Grasslands 32×17 | Off-board mean |
|---|---|---|---|---|---|---|
| Woodland | **74.6 (1 % d, 10 r)** | 64.5 (2 % d, 9 r) | 61.1 (1 % d, 10 r) | 35.8 (5 % d, 13 r) | 68.0 (1 % d, 10 r) | 57.3 |
| Desert Mtn 2 | 65.5 (1 % d, 10 r) | **70.1 (1 % d, 10 r)** | 59.5 (1 % d, 11 r) | 41.0 (4 % d, 14 r) | 61.7 (2 % d, 11 r) | 56.9 |
| BattleForce 2 | 66.8 (1 % d, 12 r) | 64.2 (1 % d, 10 r) | **73.3 (1 % d, 10 r)** | 38.0 (7 % d, 17 r) | 69.0 (1 % d, 12 r) | 59.5 |
| Downtown | 46.9 (2 % d, 14 r) | 45.3 (1 % d, 13 r) | 51.2 (2 % d, 14 r) | **75.0 (2 % d, 11 r)** | 48.1 (2 % d, 14 r) | 47.9 |
| Grasslands 32×17 | 66.2 (2 % d, 10 r) | 65.4 (1 % d, 11 r) | 62.0 (1 % d, 11 r) | 35.4 (10 % d, 17 r) | **71.1 (1 % d, 10 r)** | 57.3 |
| Own-board (diagonal) − best transfer | +7.8 (from BattleForce 2) | +4.7 (from Grasslands 32×17) | +11.3 (from Grasslands 32×17) | +34.0 (from Desert Mtn 2) | +2.1 (from BattleForce 2) | |

#### Preta C-PRT-O Invictus

| Trained on \ Evaluated on | Woodland | Desert Mtn 2 | BattleForce 2 | Downtown | Grasslands 32×17 | Off-board mean |
|---|---|---|---|---|---|---|
| Woodland | **67.1 (6 % d, 22 r)** | 59.4 (5 % d, 21 r) | 58.7 (4 % d, 20 r) | 27.8 (26 % d, 25 r) | 58.7 (6 % d, 23 r) | 51.2 |
| Desert Mtn 2 | 19.8 (37 % d, 31 r) | **73.1 (20 % d, 29 r)** | 23.8 (28 % d, 29 r) | 7.7 (65 % d, 34 r) | 20.2 (32 % d, 30 r) | 17.9 |
| BattleForce 2 | 38.9 (12 % d, 26 r) | 26.7 (4 % d, 19 r) | **73.2 (2 % d, 19 r)** | 13.3 (44 % d, 29 r) | 29.4 (6 % d, 21 r) | 27.1 |
| Downtown | 24.2 (4 % d, 20 r) | 20.2 (4 % d, 17 r) | 34.7 (4 % d, 20 r) | **9.6 (85 % d, 37 r)** | 24.7 (1 % d, 18 r) | 25.9 |
| Grasslands 32×17 | 58.3 (10 % d, 25 r) | 51.6 (5 % d, 22 r) | 47.5 (6 % d, 22 r) | 22.9 (32 % d, 26 r) | **61.6 (8 % d, 24 r)** | 45.1 |
| Own-board (diagonal) − best transfer | +8.8 (from Grasslands 32×17) | +13.7 (from Woodland) | +14.5 (from Woodland) | -18.2 (from Woodland) | +2.9 (from Woodland) | |

#### Trebuchet TBT-5S

| Trained on \ Evaluated on | Woodland | Desert Mtn 2 | BattleForce 2 | Downtown | Grasslands 32×17 | Off-board mean |
|---|---|---|---|---|---|---|
| Woodland | **82.7 (0 % d, 8 r)** | 59.6 (1 % d, 8 r) | 69.3 (1 % d, 9 r) | 29.1 (36 % d, 20 r) | 69.0 (1 % d, 9 r) | 56.8 |
| Desert Mtn 2 | 70.9 (0 % d, 8 r) | **77.2 (2 % d, 10 r)** | 61.5 (10 % d, 11 r) | 47.2 (14 % d, 14 r) | 65.6 (0 % d, 10 r) | 61.3 |
| BattleForce 2 | 55.3 (2 % d, 10 r) | 48.1 (7 % d, 12 r) | **88.3 (1 % d, 9 r)** | 25.3 (40 % d, 23 r) | 62.6 (1 % d, 10 r) | 47.8 |
| Downtown | 51.1 (1 % d, 8 r) | 42.4 (8 % d, 15 r) | 50.3 (1 % d, 9 r) | **46.3 (35 % d, 20 r)** | 49.0 (1 % d, 9 r) | 48.2 |
| Grasslands 32×17 | 69.8 (1 % d, 9 r) | 55.9 (2 % d, 9 r) | 62.6 (2 % d, 10 r) | 34.5 (28 % d, 18 r) | **82.2 (0 % d, 8 r)** | 55.7 |
| Own-board (diagonal) − best transfer | +11.8 (from Desert Mtn 2) | +17.6 (from Woodland) | +19.0 (from Woodland) | -0.9 (from Desert Mtn 2) | +13.2 (from Woodland) | |

#### Hunchback HBK-4G

| Trained on \ Evaluated on | Woodland | Desert Mtn 2 | BattleForce 2 | Downtown | Grasslands 32×17 | Off-board mean |
|---|---|---|---|---|---|---|
| Woodland | **75.5 (1 % d, 8 r)** | 21.6 (52 % d, 25 r) | 59.1 (1 % d, 7 r) | 21.9 (46 % d, 23 r) | 62.3 (2 % d, 10 r) | 41.2 |
| Desert Mtn 2 | 45.4 (2 % d, 8 r) | **75.5 (10 % d, 14 r)** | 33.1 (2 % d, 8 r) | 25.2 (39 % d, 20 r) | 41.7 (3 % d, 10 r) | 36.4 |
| BattleForce 2 | 65.7 (1 % d, 8 r) | 39.5 (19 % d, 13 r) | **80.6 (1 % d, 8 r)** | 26.7 (47 % d, 23 r) | 60.6 (2 % d, 9 r) | 48.1 |
| Downtown | 39.8 (2 % d, 8 r) | 34.7 (14 % d, 14 r) | 33.6 (2 % d, 8 r) | **31.2 (48 % d, 24 r)** | 40.1 (3 % d, 10 r) | 37.0 |
| Grasslands 32×17 | 56.4 (1 % d, 8 r) | 42.5 (6 % d, 10 r) | 67.4 (1 % d, 8 r) | 29.0 (37 % d, 19 r) | **73.5 (2 % d, 9 r)** | 48.8 |
| Own-board (diagonal) − best transfer | +9.8 (from BattleForce 2) | +33.0 (from Grasslands 32×17) | +13.2 (from Grasslands 32×17) | +2.2 (from Grasslands 32×17) | +11.2 (from Woodland) | |

#### UrbanMech UM-R60

| Trained on \ Evaluated on | Woodland | Desert Mtn 2 | BattleForce 2 | Downtown | Grasslands 32×17 | Off-board mean |
|---|---|---|---|---|---|---|
| Woodland | **74.5 (2 % d, 14 r)** | 35.1 (24 % d, 25 r) | 61.2 (6 % d, 15 r) | 23.1 (52 % d, 29 r) | 66.1 (3 % d, 18 r) | 46.4 |
| Desert Mtn 2 | 53.2 (1 % d, 17 r) | **54.4 (37 % d, 24 r)** | 52.2 (1 % d, 17 r) | 14.0 (70 % d, 32 r) | 52.5 (3 % d, 20 r) | 43.0 |
| BattleForce 2 | 56.2 (2 % d, 15 r) | 38.6 (23 % d, 20 r) | **77.0 (1 % d, 13 r)** | 19.4 (57 % d, 29 r) | 65.7 (2 % d, 16 r) | 45.0 |
| Downtown | 53.9 (2 % d, 13 r) | 22.8 (51 % d, 27 r) | 58.4 (6 % d, 13 r) | **41.4 (42 % d, 26 r)** | 60.3 (1 % d, 15 r) | 48.8 |
| Grasslands 32×17 | 56.9 (2 % d, 15 r) | 10.3 (79 % d, 35 r) | 61.7 (1 % d, 12 r) | 15.5 (61 % d, 30 r) | **76.2 (1 % d, 14 r)** | 36.1 |
| Own-board (diagonal) − best transfer | +17.6 (from Grasslands 32×17) | +15.8 (from BattleForce 2) | +15.2 (from Grasslands 32×17) | +18.3 (from Woodland) | +10.2 (from Woodland) | |

**Headlines**

- **About 22 of the scoreboard's 70 points are the board.** Own-board mean 69.6 vs off-board 47.3,
  with every unit losing 17–26 points. The best single checkpoint per unit averages 52–65 over the
  five boards, 8–17 below the specialists' mean — so even the most general policy the survey produced
  is well short of the per-board numbers.
- **Downtown is its own game, both ways.** Checkpoints trained elsewhere score 8–47 on Downtown (the
  Locust 15–29 vs 76 own); Downtown checkpoints score 20–60 on the open boards (the Locust 30–42 vs
  79–87, the Trebuchet 42–51 vs 77–88). Two exceptions carry information: the Trebuchet's Desert
  policy matches the Downtown specialist on Downtown (47.2 vs 46.3, with 14 instead of 35 % draws —
  it closes), and the Preta's Woodland policy *beats* the Preta's own Downtown checkpoint there
  (27.8 vs 9.6): the 85 %-draw Downtown Preta is a training collapse, not the board's ceiling.
- **Desert is the second odd board**, through elevation rather than buildings: policies trained on
  flat boards stall on the ridges (Hunchback Woodland → Desert 21.6 with 52 % draws, UrbanMech
  Grasslands → Desert 10.3 with 79 % draws), and the Preta's Desert checkpoint is a standoff policy
  that draws 28–65 % everywhere else (off-board mean 17.9, the worst row in the table) — its own
  73.1 with 20 % draws is a Desert-specific style.
- **Board size is not the barrier.** 32×17 ↔ 16×17 transfer costs no more than 16×17 ↔ 16×17: the
  Grasslands checkpoints score 52–82 on the 16×17 open boards and the Woodland ones 58–69 on
  Grasslands; the Locust's Grasslands policy is within 5.5 of the Woodland specialist (81.8 vs 87.3).
  The conv heads being board-size agnostic is doing what it should.
- **Among the three flat open boards (Woodland / BattleForce 2 / Grasslands) the loss is 5–20
  points**, smallest for the lights (Jenner 2–11), largest for the Trebuchet (Woodland → BF2 69.3 vs
  88.3) and UrbanMech. The lights transfer best overall (Jenner off-board mean 55.8, loss +17.0);
  the Preta worst (33.4, with two of its five checkpoints being standoff policies).

## Conclusion

The recipe learns a board, not a unit: a third of each scoreboard cell is specific to the board the
policy trained on, and the two boards with vertical structure (Downtown's buildings, Desert's
ridges) are nearly disjoint from the flat ones in both directions. The architecture is not what
limits transfer — size changes are free and the flat boards partly interchange — the training
distribution is: one board per run, so the policy never has to represent terrain it did not see.
For the Project Goal (a policy that plays any board) this is the measurement that says *multi-board
training* is a recipe change on the critical path, the same way `randomize_start` was for
deployment: sample the board per episode (or per env) from the pool and evaluate on each. The
expected cost is a few points on each board versus its specialist; the expected gain is the 22-point
off-board gap. It should be sequenced alongside, not after, firing control, since both change what
the agent must represent and the BASELINES protocol would get its first new column from either.

Two incidental results feed other rows: the Preta's Downtown cell (9.6) is a collapsed run, since a
policy trained elsewhere scores 27.8 there — rerunning that pairing with another seed would move the
scoreboard; and the Trebuchet's Desert policy already plays Downtown as well as the specialist with
far fewer draws, so the Downtown standoff is not forced by the board.

## Next steps

1. **Multi-board training** (new BACKLOG row): `board` as a per-episode (or per-env) choice from a
   list, one Trebuchet and one Locust run over the five survey boards, evaluated on each — the first
   "multi-board" column for BASELINES. Needs sim/env support for a board pool (the observation shape
   changes with the board, so envs of different sizes cannot share a batch without padding — pick
   per-env assignment, or pad to the largest board).
2. Rerun Preta / Downtown with a second training seed before treating 9.6 as the pairing's number.
3. Keep `transfer_table.py` as the measurement for any later recipe: rerun the same 120 evals on a
   multi-board checkpoint set and compare off-board means.
