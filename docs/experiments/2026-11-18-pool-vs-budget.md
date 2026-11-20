# Pool vs budget: 6M multi-board replication, 6M specialists, and the pool under `cover_requires_los`

Date: 2026-11-18 · Status: in-progress
Git: megamek-gym `a81b71c` (+ this entry's commit), megamek `984a23338e`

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

## Results

## Conclusion

## Next steps
