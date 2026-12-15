# Pool vs budget: 6M multi-board replication, 6M specialists, and the pool under `cover_requires_los`

> **Bottom line** — *Pool vs budget* · kind `experiment` · verdict `mixed`
> **Q:** Does the 6M multi-board pool result replicate, is the Locust's 3M to 6M gain the pool or the steps, and does the pool learn Downtown with LOS-gated cover?
> **A:** Pool replicated on a second seed, but the gain is steps: 6M Locust specialists gain +7 to +11 and beat the pool by 1 to 4 points per board. LOS-gated cover does not make the 3M pool learn Downtown.

Date: 2026-11-18 · Status: concluded (2026-11-20)
Git: megamek-gym `a81b71c` (+ this entry's commit), megamek `984a23338e`

**Note (2026-11-25) — Preta rider measured on the old sim:** the Preta had half its heat capacity (one PPC per round). The Preta / Downtown 66.2 was not replayed; the old-recipe Downtown checkpoint barely moves on the corrected sim (15.6 → 17.2 %), so the rider's reading (`cover_requires_los` is what lifts the cell) is not reopened. See [the heat-capacity entry](2026-11-24-preta-double-heat-sinks.md); results below are left as measured.

Follows the BACKLOG row "6M multi-board replication + 6M specialists (pool vs budget)" from the
multi-board entry ([2026-11-14](2026-11-14-multi-board-training.md)), and Next step 3 of the
Downtown draw-cause entry ([2026-11-16](2026-11-16-downtown-draw-cause.md)). Everything here is
opponent-agnostic: board distribution, step budget and a reward term.

## Hypothesis

Three questions, each with its own rule. All numbers are greedy win %, 2 × 1000 deterministic
episodes (eval seeds 1 and 2); seeds are reported individually.

### A. Is the 6M pool result a seed? (decisive)

The 6M `board_pool` arm met the multi-board bar on one training seed per unit (9401): Trebuchet
pool mean 70.9, Locust 79.8. A second seed (9402) under the identical recipe
(`cover_requires_los: false`, set explicitly now that the default is on).

- **Compared on the three open boards** (Woodland, Desert Mtn 2, BattleForce 2), which the
  2026-11-16 deployment fix does not touch: seed 9401 is Trebuchet 81.0 / 74.0 / 86.0 (mean 80.3)
  and Locust 85.2 / 86.4 / 85.6 (mean 85.7).
- **Predicted:** replicated, within 1.5 points on the open-board mean (the 3M seeds of each unit
  agreed to 0.1 and 0.5 there).
- **Rule:** *replicated* if the seed-9402 open-board mean is within 2.0 of seed 9401's for the
  unit; *not replicated* if it is more than 4.0 away; between is reported as seed spread. The
  four-board pool mean is reported with every Downtown cell (both seeds, specialists, best single)
  re-measured under the connected deployment by the control evals below, and the half-gap bar
  B + (S − B) / 2 recomputed from those cells before the 6M runs finish.

### B. Is the Locust's +9 from 3M to 6M the pool, or just steps? (decisive)

The Locust's 6M pool policy beat its 3M specialists on their own boards (Desert 86.4 vs 79.9,
BattleForce 2 85.6 vs 78.5). Two 6M Locust *specialists* (Desert, BattleForce 2; seed 9401, the
survey configs with `total_timesteps: 6000000` and the old cover setting).

- **Predicted:** the specialists gain 5–7 too (84–87): the Locust recipe is unconverged at 3M, the
  extra steps are what helped, and the pool costs at 6M roughly what it cost at 3M.
- **Rule:** gain ≥ 5 on both boards ⇒ **budget** (the pool-vs-specialist comparison must be made
  at a matched per-board budget, and the next BASELINES column needs its budget chosen on that
  basis); gain ≤ 2 on both ⇒ **the pool itself helps** (shared experience; 6M pool is the recipe
  and specialists are not the bar); anything else is partial and reported per board. One training
  seed per board — a single-board gain inside ±2 is not read as a change.

### C. Does the pool learn Downtown under the current default? (decisive for the column's recipe)

Downtown was the cell no pool policy learned (Trebuchet 40–42 with 34 % draws, Hunchback 8.4 with
85 %). The draw-cause entry traced the specialists' standoff to sealed start hexes (fixed) and the
farmable cover reward; `cover_requires_los: true` took the Trebuchet specialist to 74.0 / 1.1 %
draws and left the Hunchback at 40.8 / 36.3 %. The 3M pool recipe rerun with the flag on:
Trebuchet seeds 9401 and 9402, Hunchback seed 9401.

- **Controls (no training):** the existing 3M pool checkpoints re-evaluated on Downtown under the
  connected deployment (in the queue). The open-board cells of the old pool policies stand as
  measured (Trebuchet open-board mean 77.9 / 78.0; Hunchback 71.8 / 57.0 / 76.5).
- **Predicted:** Trebuchet Downtown ≥ 65 with ≤ 5 % draws on both seeds, open boards unchanged
  (within 2); pool mean ≈ 75, above the old specialists' 73.6. Hunchback Downtown 30–40 with
  35–45 % draws (the specialist's level: the cul-de-sac standoff is not a cover effect), and its
  Desert draws (25 %) lower.
- **Rule (Trebuchet, both seeds):** *confirmed* if Downtown is ≥ 15 above the control with draws
  ≤ 10 % and the open-board mean is not more than 2 below the old pool's; *rejected* if Downtown
  is within 5 of the control; else partial. Hunchback: one seed, indicative, reported against the
  same thresholds.
- The Locust is not rerun here: its Downtown draws are the sealed-start floor, so a retrain is
  predicted unchanged beyond the control eval, at 10 lane-hours.

### Riders: the Downtown scoreboard column under the current default

Preta and UrbanMech Downtown specialists retrained with `cover_requires_los: true` (seed 9401), so
the BASELINES Downtown column is measured under the recipe every new run uses. Controls: the two
Preta survey checkpoints and the Locust specialist re-evaluated under the connected deployment
(the UrbanMech's and Jenner's start zones did not change). Predicted: UrbanMech from 41.4 / 42 %
draws to ≥ 55 / ≤ 15 %; Preta from 9.6–23.8 / 63–85 % draws to ≥ 35 / ≤ 30 %. These do not gate
A–C; they replace scoreboard cells.

### What each outcome changes

- A replicated + B "budget": propose the next BASELINES column as `board_pool` with the budget
  question put to the user as *per-board-matched* (the column costs steps, not a new idea).
- A replicated + B "pool helps": propose `board_pool` at 6M as the column outright.
- A not replicated: the 6M claim in SUMMARY / CLAUDE.md is withdrawn to "one seed"; a third seed
  before anything is built on it.
- C confirmed: the column includes Downtown under the default recipe; C rejected: Downtown needs
  its own fix inside the pool (per-board step share) before it belongs in a pooled column.

## Setup

- Configs: `configs/pool_budget/` — each a copy of the named source with the minimal delta:

| Config | Source | Delta |
|---|---|---|
| `locust_pool4_6m_s9402`, `treb_pool4_6m_s9402` | `configs/multiboard/<unit>_pool4_6m.yaml` | `seed: 9402`, `cover_requires_los: false` (explicit) |
| `locust_desert_6m`, `locust_bf2_6m` | `configs/mirror_survey/locust_<board>.yaml` | `total_timesteps: 6000000`, `cover_requires_los: false`, `exp_name` |
| `treb_pool4_coverlos_s9401` / `_s9402`, `hbk_pool4_coverlos_s9401` | `configs/multiboard/<unit>_pool4_s9401.yaml` | `cover_requires_los: true`, seed, `exp_name` |
| `preta_downtown_coverlos`, `urbie_downtown_coverlos` | `configs/mirror_survey/<unit>_downtown.yaml` | `cover_requires_los: true`, `exp_name` |

- Baselines by name: `cnn-mb-{treb,locust}-pool4-6m__9401__20261115_*`,
  `cnn-mb-{treb,locust,hbk}-pool4__940{1,2}__20261115_*`,
  `cnn-mir-locust-{desert,bf2}-reach__9401__20261112_0522*`, and the Downtown survey checkpoints.
- Evals: pool checkpoints on all five survey boards with the target board's survey config
  (`--config`, as in the multi-board entry); specialists the standard two. Controls: 12 existing
  checkpoints × 2 seeds on Downtown.
- Queue: `configs/queue_pool_budget.yaml` — 9 training runs (4 × 6M, 3 × 3M pool, 2 riders) and
  82 evals. Eight lanes; the ninth training run and the controls start as the 3M runs finish.
- **Cost:** the Locust is slow per step (3M specialists took 13–14 h in the survey, the 6M pool
  run 16 h), so the 6M Locust specialists set the length: ~24 h end to end, twice the usual
  experiment. The reason for accepting it: the pool-vs-budget question only exists for the Locust.
- The box needs `a81b71c` deployed (it is at `54e98cd`); every config sets `cover_requires_los`
  explicitly, so no arm depends on which default the box runs.

## Runs

<!-- dated progress lines from the watcher; table at close-out -->

- 2026-11-19 07:48 UTC — box deployed at `3f418d2`, dispatched as inbox file `97-pool-budget.yaml`,
  queue `runs/queue__20261119_074845` (8 lanes); the four 6M runs started first.
- 2026-11-19 13:18 UTC — `cnn-mb-hbk-pool4-coverlos__9401__20261119_074903` finished (5h29, 151 SPS, train win 57.5 %, rolling 66.0 %); its ten evals started.
- 2026-11-19 13:48 UTC — rider `cnn-mir-preta-downtown-coverlos__9401__20261119_074906` finished (5h59, 138 SPS, train win 33.8 %, rolling 54.0 %).
- 2026-11-19 14:45–14:47 UTC — `cnn-mb-treb-pool4-coverlos__9401__20261119_074857` (6h58, 119 SPS, train win 60.0 %, rolling 62.0 %) and `cnn-mb-treb-pool4-coverlos__9402__20261119_074858` (6h56, 119 SPS, train win 60.1 %, rolling 58.0 %) finished.
- 2026-11-19 ~21:57 UTC — `cnn-mb-treb-pool4-6m__9402__20261119_074855` finished (14h10, 117 SPS, train win 64.7 %, rolling 62.0 %) and rider `cnn-mir-urbie-downtown-coverlos__9401__20261119_163923` finished (5h17, 157 SPS, train win 29.2 %, rolling 42.0 %; it started at 16:39 once a lane was free of evals).
- 2026-11-20 02:04 UTC — `cnn-mir-locust-desert-reach-6m__9401__20261119_074846` finished (18h15, 91 SPS, train win 69.8 %, rolling 82.0 %).
- 2026-11-20 02:49 UTC — `cnn-mb-locust-pool4-6m__9402__20261119_074851` finished (19h00, 87 SPS, train win 65.8 %, rolling 84.0 %).
- 2026-11-20 03:04 UTC — `cnn-mir-locust-bf2-reach-6m__9401__20261119_074849` finished (19h15, 86 SPS, train win 72.0 %, rolling 80.0 %); last training run of the queue.
- 2026-11-20 03:25 UTC — inbox file moved to `done/`: all 91 entries succeeded (9 training runs,
  82 evals). Box idle.

| Run | Steps | Train h | SPS | Train win % | Rolling % |
|---|---|---|---|---|---|
| `cnn-mb-treb-pool4-6m__9402__20261119_074855` | 6M | 14.2 | 117 | 64.7 | 62.0 |
| `cnn-mb-locust-pool4-6m__9402__20261119_074851` | 6M | 19.0 | 87 | 65.8 | 84.0 |
| `cnn-mir-locust-desert-reach-6m__9401__20261119_074846` | 6M | 18.3 | 91 | 69.8 | 82.0 |
| `cnn-mir-locust-bf2-reach-6m__9401__20261119_074849` | 6M | 19.3 | 86 | 72.0 | 80.0 |
| `cnn-mb-treb-pool4-coverlos__9401__20261119_074857` | 3M | 7.0 | 119 | 60.0 | 62.0 |
| `cnn-mb-treb-pool4-coverlos__9402__20261119_074858` | 3M | 6.9 | 119 | 60.1 | 58.0 |
| `cnn-mb-hbk-pool4-coverlos__9401__20261119_074903` | 3M | 5.5 | 151 | 57.5 | 66.0 |
| `cnn-mir-preta-downtown-coverlos__9401__20261119_074906` (rider) | 3M | 6.0 | 138 | 33.8 | 54.0 |
| `cnn-mir-urbie-downtown-coverlos__9401__20261119_163923` (rider) | 3M | 5.3 | 157 | 29.2 | 42.0 |

The queue ran 19.6 h end to end.

## Results

Greedy win %, 2 × 1000 deterministic episodes (the two eval seeds in brackets where a cell decides
something). Every Downtown cell below is on the connected deployment (19 opponent start hexes),
including the re-evaluated old checkpoints, so Downtown numbers differ from the multi-board entry's.

### Controls: Downtown under the connected deployment (no training)

| Checkpoint | Before (22 start hexes) | Connected deployment | Draws |
|---|---|---|---|
| Trebuchet pool 3M, seeds 9401 / 9402 | 40.5 / 40.9 | 44.5 / 44.9 | 25.2 / 26.9 % |
| Trebuchet pool 6M, seed 9401 | 42.4 | 48.9 (46.9 / 50.8) | 26.3 % |
| Locust pool 3M, seeds 9401 / 9402 | 49.6 / 52.2 | 58.1 / 60.1 | 10.1 / 9.2 % |
| Locust pool 6M, seed 9401 | 62.0 | 68.8 (70.7 / 66.9) | 0.8 % |
| Hunchback pool 3M, seed 9401 | 8.4 | 8.5 | 83.4 % |
| Trebuchet Desert specialist (best single, B) | 47.2 | 50.5 | 1.4 % |
| Locust Desert specialist (best single, B) | 20.7 | 25.4 | 1.2 % |
| Locust Downtown specialist | 76.4 | **86.0** (85.9 / 86.1) | 0.7 % |
| Preta Downtown specialist, seeds 9401 / 9402 | 9.6 / 23.8 | 11.4 / 28.2 | 81.9 / 57.6 % |

With these cells the multi-board rule's quantities become: Trebuchet S = 75.2 (specialists
82.7 / 77.2 / 88.3 / 52.6), B = 65.0, half-gap bar 70.1; Locust S = 82.9 (87.3 / 79.9 / 78.5 /
86.0), B = 64.6, bar 73.8.

### A. 6M pool, second seed (recipe of 2026-11-15, `cover_requires_los: false`)

| Policy | Woodland | Desert Mtn 2 | BattleForce 2 | Open-board mean | Downtown (draws) | Pool mean | Grasslands (held out) |
|---|---|---|---|---|---|---|---|
| Trebuchet 6M, seed 9401 | 81.0 | 74.0 | 86.0 | 80.3 | 48.9 (26.3 %) | 72.5 | 73.4 |
| Trebuchet 6M, seed 9402 | 80.4 | 75.2 | 86.8 | **80.8** | **69.2** (1.3 %) | **77.9** | 69.8 |
| Locust 6M, seed 9401 | 85.2 | 86.4 | 85.6 | 85.7 | 68.8 (0.8 %) | 81.5 | 82.8 |
| Locust 6M, seed 9402 | 87.8 | 85.3 | 87.1 | **86.7** | **74.0** (1.1 %) | **83.6** | 81.8 |

- **Replicated for both units**: the seed-9402 open-board mean is +0.5 (Trebuchet) and +1.0
  (Locust) from seed 9401, inside the 2.0 band; all four 6M policies are above the recomputed
  half-gap bar (70.1 / 73.8). The prediction (within 1.5) held.
- **Held-out Grasslands** is less stable than the pool boards: Trebuchet 69.8 vs 73.4, Locust
  81.8 vs 82.8. The Locust's "above the Grasslands specialist (81.5)" holds on both seeds by
  0.3–1.3, i.e. level with it; the Trebuchet stays 9–12 below its specialist (82.2).
- **Not predicted: the Trebuchet's seed 9402 plays Downtown without a standoff** (69.2 with 1.3 %
  draws and 9.5-round games, against seed 9401's 48.9 with 26.3 % draws) — under the *old* cover
  reward. The two runs differ in seed and in the deployment they trained on: seed 9401 trained
  before `54e98cd` with the three sealed opponent start hexes in its Downtown envs, seed 9402 on
  the connected zone. This experiment cannot separate the two. The Locust moves the same way by
  less (68.8 → 74.0, both ≈ 1 % draws).

Downtown envs' sampled training curves (`boards/.../rolling_win_pct` / `rolling_draw_pct`, read
after close-out; rolling windows, noisy):

| Run | Draw % at 0.6M / 1.5M / 3M / 4.5M / 6M | Win % at the same points |
|---|---|---|
| Trebuchet 6M, seed 9401 (sealed starts in training) | 22 / 27 / 38 / 20 / 26 | 36 / 29 / 32 / 49 / 44 |
| Trebuchet 6M, seed 9402 (connected deployment) | 11 / 9 / 18 / 10 / 8 | 46 / 45 / 47 / 57 / 54 |

Seed 9402 draws about 11–13 points less from the first tenth of training on, which is the size of
the sealed-start floor (3 / 22 = 13.5 %), and never passes 18 %; seed 9401 climbs to 38–40 % around
3–3.6M. So the runs differ from the start by what the deployment fix removes, which points at the
training deployment rather than a late seed bifurcation — suggestive only (sampled play, one run
each; in greedy play on the connected deployment seed 9401 still draws 26 %).

### B. 6M Locust specialists (seed 9401, `cover_requires_los: false`)

| Board | 3M specialist | 6M specialist | Gain | 6M pool, seeds 9401 / 9402 |
|---|---|---|---|---|
| Desert Mtn 2 | 79.9 | **87.1** (87.7 / 86.5) | +7.2 | 86.4 / 85.3 |
| BattleForce 2 | 78.5 | **89.2** (89.6 / 88.8) | +10.7 | 85.6 / 87.1 |

- **Budget**, by the rule (gain ≥ 5 on both boards; predicted 5–7, observed 7–11). The Locust
  recipe is not converged at 3M, and the pool's 3M → 6M gain is mostly the steps.
- At a matched *total* budget of 6M the pool policy is 0.7–1.8 (Desert) and 2.1–3.6
  (BattleForce 2) below the specialist on the specialist's own board, while playing four boards
  with a quarter of the per-board steps. The 3M "9–10 below the specialists" gap of the
  multi-board entry is therefore mostly a 3M effect too: at 6M the cost of the pool is 1–4 points
  on these two boards.

### C. 3M pool with `cover_requires_los: true`

| Policy | Woodland | Desert Mtn 2 | BattleForce 2 | Open-board mean | Downtown (draws) | vs control | Grasslands |
|---|---|---|---|---|---|---|---|
| Trebuchet, seed 9401, flag off (control) | 78.2 | 72.8 | 82.6 | 77.9 | 44.5 (25.2 %) | | 69.5 |
| Trebuchet, seed 9401, flag on | 78.2 | 71.4 | 82.7 | 77.4 | 45.4 (25.9 %) | +0.9 — rejected | 70.8 |
| Trebuchet, seed 9402, flag off (control) | 79.0 | 71.5 | 83.5 | 78.0 | 44.9 (26.9 %) | | 69.1 |
| Trebuchet, seed 9402, flag on | 75.8 | 69.8 | 82.8 | 76.1 | 54.1 (17.3 %) | +9.2 — partial | 72.2 |
| Hunchback, seed 9401, flag off (control) | 71.8 | 57.0 (25 % d) | 76.5 | 68.4 | 8.5 (83.4 %) | | 63.5 |
| Hunchback, seed 9401, flag on | 72.2 | 55.9 (30.8 % d) | 77.3 | 68.5 | 7.8 (86.0 %) | −0.7 — rejected | 61.5 |

- **Not confirmed on any run; the prediction (Trebuchet Downtown ≥ 65 with ≤ 5 % draws) was
  wrong.** One Trebuchet seed is unchanged, the other gains 9 points with 17 % draws still, and
  neither is near the flag-on specialist's 74.0 / 1.1 %. The open boards are unchanged, as
  predicted (−0.5 and −1.9, inside the band).
- The Hunchback pool policy is unchanged everywhere, including its Desert draws (30.8 % vs 25 %),
  which were predicted to fall.
- So removing the farmable cover reward is enough for a Trebuchet that spends 3M steps on
  Downtown and not for one that spends 0.75M there — and the old-recipe 6M pool seed 9402 (1.5M
  Downtown steps, flag off, connected deployment) has no standoff at all. Across this entry and
  the draw-cause entry, what tracks the Trebuchet's Downtown standoff is the Downtown step count
  and the training deployment, not the cover flag alone.

### Riders: Downtown specialists with `cover_requires_los: true` (seed 9401)

| Unit | Control (old checkpoint, connected deployment) | Flag on | Draws | Predicted |
|---|---|---|---|---|
| Preta | 11.4 / 28.2 (seeds 9401 / 9402; 81.9 / 57.6 % draws) | **66.2** (67.9 / 64.5) | 13.7 % | ≥ 35, ≤ 30 % draws — exceeded |
| UrbanMech | 41.4 (42 % draws; start zone unchanged by the fix) | 44.0 (42.7 / 45.3) | 41.6 % | ≥ 55, ≤ 15 % draws — **wrong**, unchanged |
| Locust | — | not retrained; control 86.0 | 0.7 % | draws were the sealed-start floor — held |

- The Preta's Downtown cell goes from the scoreboard's worst (9.6) to above its own open-board
  mean (57): its standoff was the cover reward. One training seed, on a cell that was
  seed-sensitive before (11–28), but the change is +38 over the better old seed.
- The UrbanMech's standoff is not the cover reward: identical win and draw rates with the flag.
  It is the one unit that can enter Downtown's CF-40 buildings, so its draws need their own
  replay diagnosis.

## Conclusion

- **A — replicated.** The 6M `board_pool` result holds on a second seed for both units
  (open-board means within 1.0 of the first seed; every 6M policy above the half-gap bar). The
  held-out-board claim is weaker than first stated: the Locust is level with the Grasslands
  specialist, not above it, and the Trebuchet's Grasslands cell moves 3.6 points between seeds.
- **B — budget.** The Locust's 3M → 6M gain is steps, not the pool: its 6M specialists gain
  +7.2 and +10.7. The 3M specialists were an unconverged bar. Measured against 6M specialists the
  6M pool costs 1–4 points per board for one policy over four boards.
- **C — rejected at 3M.** `cover_requires_los` does not make the 3M pool learn Downtown
  (Trebuchet +0.9 / +9.2, Hunchback −0.7). It does fix the Preta's Downtown specialist (66.2,
  13.7 % draws) and does nothing for the UrbanMech's (44.0, 41.6 % draws).
- **Unplanned observation, one seed:** the old-recipe 6M Trebuchet pool policy trained on the
  connected deployment plays Downtown at 69.2 with 1.3 % draws. Whether that is the seed, the
  training deployment or the Downtown step count is not established here.
- What this rules out: "the pool needs the specialists' 3M budget per board" (it is within 1–4
  points at a quarter of it), and "the cover flag is the Downtown fix for every unit and recipe"
  (it is not for the 3M pool, the Hunchback or the UrbanMech).

By the entry's own table (A replicated + B budget): `board_pool` is proposed as the next BASELINES
column, with the budget as the user's decision. The evidence for 6M: the 6M pool policies
straddle the 3M specialists' four-board mean — one seed above and one below for each unit
(Trebuchet 72.5 / 77.9 vs 75.2; Locust 81.5 / 83.6 vs 82.9) — and the whole spread between seeds
is the Downtown cell.

## Next steps

1. **`board_pool` as the BASELINES column — deferred (user decision, 2026-11-20).** `board_pool`
   stays opt-in and no pooled column is run now. Sequencing: close the remaining win margin with
   specialist policies first, firing control included; generalizing across boards comes after
   that. The 6M result above is the starting point when the question reopens.
2. *(deferred with item 1 — a pool question)* **What decides the pool's Downtown standoff: seed, training deployment or Downtown steps?**
   Cheapest first, no training: `tools/analysis/mirror_draw_diagnosis.py` on the two 6M Trebuchet
   pool checkpoints on Downtown (where do seed 9401's draws happen — the cul-de-sac starts?), and
   the per-board training curves (`boards/<Downtown>/rolling_draw_pct`) of the 3M and 6M runs to
   see when seed 9402 stopped drawing. Only then a training arm: a 6M Trebuchet pool seed 9401
   rerun on the current code separates seed from deployment (prediction to write down first).
3. **UrbanMech Downtown draws** (41.6 % with the cover reward gone): replay diagnosis with
   `mirror_draw_diagnosis.py` — building rounds, LOS-less rounds, where both units end. No
   training until the mechanism is known.
4. **Hunchback: price the draw** (existing next step of the draw-cause entry; the pool Hunchback's
   86 % Downtown and 31 % Desert draws are the same question on two boards). Scripted go-round
   sizing first.
5. Re-measured Downtown column so far: Trebuchet 74.0, Hunchback 40.8, Preta 66.2, UrbanMech 44.0
   (flag on, retrained), Locust 86.0 (old checkpoint, connected deployment); Jenner unchanged.
