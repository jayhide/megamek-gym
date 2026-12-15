# Open-board scoreboard retrain on the batch-1201 sim

> **Bottom line** — *Open-board scoreboard retrain on the batch-1201 sim* · kind `experiment` · verdict `measured`
> **Q:** What does the default recipe score on Woodland, Desert Mountain 2 and Grasslands mirrors and the reverse pairing on the current sim?
> **A:** 23 of 24 cells hold, none changed; open-board mean 73.9 (was 73.0), reverse 96.85. Locust Desert is seed-sensitive; slow units' Desert draws are Princess parked behind a ridge. New scoreboard section.

Date: 2026-12-02 · Status: **done (2026-12-04)** — 23 of 24 open-board cells hold (T = 4.0), open-board mean 73.9
(73.0 on `7830c0d`), reverse 96.85; Locust Desert seed-sensitive again (bimodal); Desert draws of the slow units =
Princess parked at (4,3) behind a ridge ("Results", "Conclusion"). Prepared as below; dispatched 2026-12-02.
Git: prepared on megamek-gym `381d7bc` (master = the box's deploy head);
**sim commit: `39f3d84`** (last commit under `megamek_gym/`; game-hash references and the parity gate's accepted
table recorded on it); **deploy head: the head of this branch once master is fast-forwarded onto it** (configs and
docs only on top of `381d7bc`). Every counted record carries `git.megamek_gym.commit` = the deploy head with `git
diff 381d7bc..<deploy head> -- megamek_gym/ train_ppo.py eval.py train_queue.py` empty, `dirty: false`, `pathfind`
compiled.

## Question

What does the current default recipe score on the open boards (Woodland, Desert Mountain 2, Grasslands N/S and
E/W) for the six mirror units and the reverse pairing Hunchback vs Preta, on the sim that is deployed now? The
[open-board retrain](2026-11-29-open-board-retrain.md) (`sb1129`) trained on sim `7830c0d`; the 2026-12-01 batch
changed games on every board, so those runs are a record of the old sim. The BattleForce 2 cells (`sb1130`,
[entry](2026-11-30-bf2-retrain.md)) and the Preta-vs-Hunchback reach arm (`pr1201`,
[entry](2026-12-01-pred-reply-arm.md)) already trained on deploy head `381d7bc`. With this file, every open-board
and BattleForce 2 cell is on one sim, ready for the scoreboard review the user asked for after all retraining
(BACKLOG row "Scoreboard review after all retraining"). This is a **re-measurement, not a hypothesis test**.

## What changed since `sb1129`

The batch merged on `batch-1201` (BACKLOG row "Next sim batch: run-damage roll + Princess LOS at current heights +
`speed-c` + physical-attack fixes"; game hash against `dba7421`: 103 / 296 + 30 / 64 games differ):

| Change | Reaches the open boards? | Game-hash games changed |
|---|---|---|
| Run-damage piloting roll (running with a damaged hip / gyro; movement type of a failed get-up) | yes, every board | 29 + 9 |
| Princess's line of sight at the units' current heights (prone, in water) | yes, every board | 13 + 4 |
| Physical-attack fixes | yes, every board | 5 + 1 |
| Skid into a unit (accidental charge) | no: a skid needs pavement, none on the open boards | 3 |
| RL legal-list legality fix | no: BattleForce 2 / Downtown only | 65 + 21 |
| Downtown zone lists (`zones-remeasure`) | no: no open-board start hex is cut, before or after (`passive_opponent_starts.json` `excluded` differs only for Downtown) | 16 + 2 |
| `speed-c` (compiled jump enumeration), unit elevation | output-identical | 0 |

Parity gate on the integrated tree: no MOVED / NEW group; Woodland's Princess mirror cells moved by up to 1.8
points for the scripted policy (predicted-reply entry). Configs: `config.py` gained only
`predicted_reply_channels_sha256` (default off), `sim/env.py` only its pass-through; nothing an open-board config
uses changed.

## Design

- **Recipe and budget = `sb1129`, unchanged.** `configs/open_board_retrain_1202/*.yaml` are
  `configs/open_board_retrain/*.yaml` with one change, `exp_name: *-sb1202` (was `*-sb1129`); checked by loading
  every pair and comparing all fields (only `exp_name` differs). CNN spatial, `enemy_reach_channels`,
  `cover_requires_los`, expected-damage reward, `gamma 0.9`, `vf_coef 0.25`, `ent_coef 0.05`, 38 envs × 128 × 616
  = 3M steps, `randomize_start`, N/S zones (E/W for `grassew`), `exclude_passive_opponent_starts` on. All 51 load
  with warnings as errors on this tree.
- **Cells.** 24 mirror cells (six units × Woodland, Desert Mountain 2, Grasslands N/S, Grasslands E/W) × seeds 9401,
  9402 = 48 runs; Hunchback vs Preta reach (reverse, Woodland) × seeds 9501–9503 = 3 runs. **51 runs.**
- **Preta vs Hunchback is not retrained here.** `cnn-preta-hb-reach-pr1201__950{1,2,3}` trained on deploy head
  `381d7bc` (sim `39f3d84`), `dirty: false`, compiled, 616 / 616 updates, evaluated 2 × 1000 deterministic games
  on eval seeds 1 and 2 with their own config. Their configs `configs/pred_reply_pr1201/reach_s{1,2,3}.yaml` are
  `configs/open_board_retrain/preta_hb_reach_s{1,2,3}.yaml` byte for byte except `exp_name` (`diff`): **the recipe
  is identical**, so they stand as that cell's retrain. Already measured: 82.65 / 80.80 / 83.00, mean **82.15**,
  against `sb1129` 82.15 / 81.65 / 83.45, mean 82.42 (Δ −0.3, holds).
- **Evals (unchanged):** 2 × `eval.py --deterministic --num-episodes 1000`, eval seeds 1 and 2, own config,
  chained (`evals: {seeds: [1, 2]}`); labels `open-board retrain 2026-12 | <unit> <board> | seed <s>` and
  `… | hb-preta reach (reverse) | seed <s>`.
- **Queue file** `configs/queue_open_board_retrain_1202.yaml`, inbox name `90-open-board-retrain-1202.yaml`:
  **51 training entries + 102 chained evals = 153 commands** (`train_queue.py … --parallel 8 --dry-run` → `153
  runs`). One file: `train_queue.py` runs it as one queue, chained evals take the next free lane.
- **Order:** longest first by the `sb1129` durations (`queue_state.yaml` `duration_seconds`, mean of the cell's two
  seeds; the reverse cell the mean of its three), both seeds of a cell adjacent: Locust Grasslands E/W and N/S, Jenner
  Grasslands E/W, Preta Grasslands E/W (first fill, 8.2–9.9 h each) … UrbanMech Woodland / Desert last (2.2–2.6 h).
- Generator: `<scratchpad>/ob1202/gen/{sched.py,genq.py}` (lane scheduler with chained evals first; not checked
  in, the file is the record).

## Time estimate

From the `sb1129` runs on the box (8 lanes busy, compiled pathfinder): training 289 lane-h + evals ~9 lane-h
(0.09 h each, mean of the 150 `sb1129` / `sb1130` / `pr1201` evals). Scheduler simulation on 8 lanes: **~39 h
wall** (lower bound 37 h; ~95 % lane use). The batch may cost per step: the `pr1201` reach runs on this sim took
4.7–4.9 h against 3.5–5.5 h (mean 4.2) for the same configs on `7830c0d`, a different lane mix; at ×1.15:
333 lane-h, **~45 h wall**. Expect **~1.6–1.9 days**.

## Reference: `sb1129` (sim `7830c0d`), greedy win %

Mean of the two eval seeds per run; tail = the run's final `rolling_win_pct`.

| Cell | 9401 | 9402 | mean | 9401 − 9402 |
|---|---|---|---|---|
| Locust Woodland | 76.0 | 77.9 | 77.0 | −1.9 |
| Locust Desert | 56.0 | **39.7** (draws 51.8 %, tail 22) | 47.9 | **+16.4** |
| Locust Grasslands N/S | 79.2 | 79.2 | 79.2 | 0.0 |
| Locust Grasslands E/W | 81.5 | 80.9 | 81.2 | +0.6 |
| Jenner Woodland | 75.4 | 73.3 | 74.4 | +2.1 |
| Jenner Desert | 61.6 | 62.3 | 62.0 | −0.7 |
| Jenner Grasslands N/S | 67.6 | 67.0 | 67.3 | +0.5 |
| Jenner Grasslands E/W | 65.0 | 64.5 | 64.8 | +0.5 |
| Preta Woodland | 82.8 | 82.5 | 82.7 | +0.3 |
| Preta Desert | 63.6 | 67.2 | 65.4 | −3.6 |
| Preta Grasslands N/S | 81.5 | 80.2 | 80.8 | +1.3 |
| Preta Grasslands E/W | 81.2 | 81.3 | 81.3 | −0.1 |
| Trebuchet Woodland | 85.0 | 88.2 | 86.6 | −3.2 |
| Trebuchet Desert | 75.8 | 73.8 | 74.8 | +1.9 |
| Trebuchet Grasslands N/S | 82.3 | 81.7 | 82.0 | +0.7 |
| Trebuchet Grasslands E/W | 84.7 | 79.5 | 82.1 | +5.2 |
| Hunchback Woodland | 77.8 | 78.5 | 78.1 | −0.7 |
| Hunchback Desert | 56.5 | 60.3 | 58.4 | −3.8 |
| Hunchback Grasslands N/S | 79.2 | 76.6 | 77.9 | +2.7 |
| Hunchback Grasslands E/W | 78.4 | 78.4 | 78.4 | 0.0 |
| UrbanMech Woodland | 74.3 | 77.0 | 75.7 | −2.7 |
| UrbanMech Desert | 48.2 | 53.2 | 50.7 | −4.9 |
| UrbanMech Grasslands N/S | 69.8 | 73.0 | 71.4 | −3.3 |
| UrbanMech Grasslands E/W | 71.4 | 73.8 | 72.6 | −2.4 |
| **24-cell mean** | | | **73.0** | |
| Hunchback vs Preta (reverse), 9501 / 9502 / 9503 | 96.8 / 97.0 / 96.9 | | **96.9** | |

Seed spread: RMS of the 24 (9401 − 9402) differences 4.1; without Locust Desert **2.4**, i.e. one run's seed SD
**s ≈ 1.7** points.

## Expectation (stated, not tested)

For a fixed scripted policy the batch moved Woodland's Princess cells by ≤ 1.8 points. Expected: most cells within
the noise band below; **≤ 3 of 24 beyond it; the 24-cell mean within ±2 of 73.0**; the reverse cell 94–98. A larger
move than that says the batch changed what the policies exploit (most likely the run-damage roll for the fast units'
running damaged, or Princess's line of sight to a prone unit) and gets replays, below.

## How it will be read (fixed now)

A record counts only if its run completed 616 / 616 updates on the deploy head (fields above). A crashed run is
resumed on the same head (the inbox does that), never replaced by a run on another commit.

1. **Per cell and per seed:** new value, `sb1129` value of the same seed, and the two-seed means. Seeds are not
   paired across sims (same seed, different sim → different trajectory), so the cell is read on its means:
   **Δ = mean(sb1202) − mean(sb1129)**.
2. **Noise band T** from the pooled pair differences of both retrains (the 24 `sb1129` pairs + the 24 new ones),
   leaving out every seed-sensitive pair (below): s = RMS(9401 − 9402) / √2, the SD of one run. A two-seed-mean
   difference between the two sims has SD s, so **T = max(4, 2.5 s)**, rounded to 0.5 (from `sb1129` alone: s =
   1.7, T = 4.5).
   - |Δ| < T → **holds**.
   - |Δ| ≥ T and the two new seeds both lie beyond both old seeds in the same direction → **changed** (beyond
     seed noise).
   - |Δ| ≥ T with the seeds overlapping → **moved** (named, not counted as changed).
   Every *changed* cell, and every cell whose mean falls below 50 % for any unit but the UrbanMech, gets
   `tools/analysis/mirror_draw_diagnosis.py` (200 greedy games, own config, clean worktree at the deploy head) of
   its lower new seed before it enters BASELINES; the entry says what the replays showed (how games end, draws as
   never met / stalled / decided).
3. **Seed-sensitive pair:** |9401 − 9402| > 10 within a retrain. Its cell is reported as both seeds and the mean,
   marked, kept out of T, and not classified on the mean alone.
   - **Locust Desert (the known outlier, `sb1129` 9402 39.7 vs 9401 56.1, training tail ~22 %, half the greedy games
     draws).** *If it repeats* (a new pair seed-sensitive again, a low seed with draws ≥ 40 %): the cell is
     **bimodal** on this recipe; BASELINES shows both seeds with the mark and no single number is used for it in
     comparisons; the low run's replays name the draw mode (standoff out of sight vs never met), and a
     `proposed` BACKLOG row asks for a third seed or a fix for the stalled mode (not queued here). *If it does not
     repeat* (new pair within 10): the cell is classified as usual against **`sb1129` 9401 alone** (Δ = new mean −
     56.0, single-seed reference, marked), and the `sb1129` 9402 run is recorded as a one-off bifurcation (1 in 48
     runs). The same treatment applies to any other cell that turns seed-sensitive.
4. **Reverse cell (three seeds):** Δ = three-seed mean − 96.9; |Δ| ≤ 3 holds. Preta vs Hunchback: `pr1201` 82.15 vs
   82.42, holds (already measured).
5. **Aggregates:** the 24-cell mean of means against 73.0; the number of *changed* cells against the expectation
   above (≤ 3); draw shares per cell against `sb1129` (a draw share up or down ≥ 5 points in a cell is named).
6. **BASELINES at close-out:** a new section above the `632bfc5` one, "Reach-on recipe + `cover_requires_los`, sim
   `39f3d84` (2026-12-xx)": the open-board cells from this entry (both seeds, mean, W / D / L), the BattleForce 2
   column from `sb1130` (same deploy head), Preta vs Hunchback from `pr1201` and Hunchback vs Preta from this file,
   Δ to `sb1129` with the holds / moved / changed mark and T. Downtown reads "held". The `sb1129` results, never
   written into BASELINES, go into the 2026-11-29 entry's Results as the old-sim record with a pointer here.

## Close-out

1. `queue_state.yaml` all `success`; 51 runs 616 / 616, 102 eval records; commits as above.
2. Tables: `tools/analysis/survey_table.py --prefix cnn-mir --suffix sb1202 --seed 9401 --boards
   woodland,desert,grass` and `--boards grassew`, the same with `--seed 9402`; the reverse cell from the eval
   JSON `summary` blocks of `cnn-hb-preta-reach-sb1202__950*`.
3. BASELINES section (above), README index row and BACKLOG rows (this one; "Scoreboard review after all
   retraining" → ready) in the same commit; SUMMARY.md if the column moved.

## Desert Mountain 2 draw replays (design, written 2026-12-04 before any replay)

BACKLOG row "Desert Mountain 2 draw rise: replays". The rise repeats on this sim (draws against the `632bfc5`
column: UrbanMech 24 → 33 %, Hunchback 20 → 28 %, Preta 18 → 21 %, Locust 7 → 36 % on seed 9401 and 6 % on 9402),
so the replays run on the **`sb1202` Desert checkpoints**, as the row says. They also serve rule 3 (Locust Desert,
the low run's draw mode).

- **Arm:** `tools/analysis/mirror_draw_diagnosis.py --rounds`, 200 greedy games (seeds 1000–1199), own config, on
  all twelve Desert checkpoints (six units × 9401 / 9402). Clean worktree at megamek-gym `f3ee3f9` (sim `39f3d84`,
  `megamek_gym/` identical to the deploy heads `f4e75bf` / `609ff52`), compiled pathfinder built for it
  (fingerprint `82d9db2d1d6c7169`, the box's), main checkout's venv interpreter.
- **Per draw game**, over its last 10 rounds (from `round_series`): `los_w` = share of rounds in which either unit
  sees the other as they stand to fire; `opp_still_w` / `rl_still_w` = share of rounds each unit ended in the hex
  it began the round in. Classes:
  - **P, Princess parked out of sight:** `los_w ≤ 0.2` and `opp_still_w ≥ 0.8`;
  - **E, out of sight, Princess moving** (the agent keeps out of a searching Princess's sight): `los_w ≤ 0.2` and
    `opp_still_w < 0.8`;
  - **S, in sight:** `los_w > 0.2` (a stall with line of sight: a disarmed or long-range standoff);
  - draws that end before round 40 (both destroyed) are counted apart.
- **Rule, per cell with draws ≥ 10 % of its 200 games:** a class with ≥ 60 % of the cell's draws names the cell's
  mode; otherwise the cell is **mixed** (shares reported). **Row verdict** = the class holding the majority of the
  draws pooled over those cells, with every cell of another mode named:
  - **P** → the Desert draws are Princess not coming out of a parked position and the agent not going to her: the
    question is then the row "Princess stalls short of line of sight" (is the parking Java's?), and the agent's
    side is a learned acceptance of a draw (0 reward) over an approach;
  - **E** → a learned evasion standoff on the agent's side;
  - **S** → not an out-of-sight stall at all (as the Preta vs Hunchback cap draws, `2026-12-03-preta-arm-loss-and-cap.md`).
- **Reported, not deciding:** share of P draws whose opponent start hex has a stationary-target no-contact share ≥ ½ in
  `megamek_gym/sim/passive_opponent_starts.json` (measured on sim `7830c0d`; start-determined parking); `rl_still_w`
  of P draws (mutual stand vs the agent circling); the tool's never-met / one-sided / stalled split.
- **Prediction:** P for the slow units (Hunchback, UrbanMech: the stationary-target measurement found Princess
  parking short of sight from most Desert starts), P or mixed for the Preta; the Locust 9401 run's draws P as well
  (a fast unit that could reach her and does not), with its 9402 run reaching her. Row verdict **P** (65 %).

## Runs

Box queue `runs/queue__20261202_180125` (inbox `90-open-board-retrain-1202.yaml`), 2026-12-02 18:01 → 2026-12-04
08:09 (box clock), **38.1 h wall**; `queue_state.yaml` 153 / 153 `success`. Training 288.4 lane-h (2.1–9.8 h a run;
the estimate was 289 lane-h at the `sb1129` speed, 333 at ×1.15: the batch cost no time per step), evals 7.7 lane-h.
Every one of the 51 runs 616 / 616 updates, `dirty: false`, compiled pathfinder (fingerprint `82d9db2d1d6c7169`).
**Two run commits, one sim:** the eight first-fill runs (Locust Grasslands N/S and E/W, Jenner and Preta Grasslands
E/W, both seeds) on `f4e75bf` (the deploy head this entry was prepared on), the other 43 and all 102 eval records on
`609ff52` (the oracle-gap probe's configs pushed to the box while this queue ran); `git diff 381d7bc..609ff52 --
megamek_gym/ train_ppo.py eval.py train_queue.py` is empty, so both count under the rule. 102 eval records, two per
run (eval seeds 1 and 2, `--deterministic`, 1000 episodes each).

## Results

Tables: `tools/analysis/survey_table.py --prefix cnn-mir --suffix sb1202 --seed 9401|9402 --boards
woodland,desert,grass` and `--boards grassew` (in BASELINES); the reverse cell from the eval `summary` blocks.

**Noise band.** 46 seed pairs (24 `sb1129` + 24 `sb1202`, without the two Locust Desert pairs, seed-sensitive in both
retrains): RMS(9401 − 9402) 2.14, **s = 1.51**, 2.5 s = 3.79 → **T = 4.0** (the floor). The `sb1129` pairs alone gave
s = 1.7; this retrain's pairs are tighter.

| Cell | 9401 | 9402 | mean | W / L / D % | `sb1129` 9401 / 9402 / mean | Δ | rule | draws % `sb1129` → now |
|---|---|---|---|---|---|---|---|---|
| Locust Woodland | 77.50 | 75.70 | 76.60 | 76.6 / 23.0 / 0.4 | 76.05 / 77.90 / 76.97 | −0.38 | holds | 1.3 → 0.4 |
| Locust Desert | **52.30** | **69.60** | 60.95 | 61.0 / 18.2 / 20.9 | 56.05 / 39.65 / 47.85 | +13.10 | **seed-sensitive** (both retrains; below) | 39.6 → 20.9 |
| Locust Grasslands N/S | 79.70 | 81.60 | 80.65 | 80.7 / 18.5 / 0.8 | 79.25 / 79.25 / 79.25 | +1.40 | holds | 2.4 → 0.8 |
| Locust Grasslands E/W | 80.10 | 78.55 | 79.33 | 79.3 / 19.9 / 0.8 | 81.50 / 80.90 / 81.20 | −1.88 | holds | 1.7 → 0.8 |
| Jenner Woodland | 77.35 | 77.30 | 77.32 | 77.3 / 20.5 / 2.1 | 75.40 / 73.35 / 74.38 | +2.95 | holds | 1.9 → 2.1 |
| Jenner Desert | 60.30 | 64.35 | 62.32 | 62.3 / 35.7 / 2.0 | 61.60 / 62.35 / 61.97 | +0.35 | holds | 1.6 → 2.0 |
| Jenner Grasslands N/S | 67.75 | 65.15 | 66.45 | 66.5 / 31.8 / 1.7 | 67.60 / 67.05 / 67.32 | −0.87 | holds | 1.7 → 1.7 |
| Jenner Grasslands E/W | 62.35 | 66.30 | 64.32 | 64.3 / 33.8 / 1.9 | 65.00 / 64.50 / 64.75 | −0.43 | holds | 2.0 → 1.9 |
| Preta Woodland | 80.65 | 81.25 | 80.95 | 81.0 / 14.6 / 4.5 | 82.85 / 82.55 / 82.70 | −1.75 | holds | 4.2 → 4.5 |
| Preta Desert | 63.95 | 64.10 | 64.02 | 64.0 / 15.2 / 20.8 | 63.65 / 67.20 / 65.42 | −1.40 | holds | 19.6 → 20.8 |
| Preta Grasslands N/S | 81.20 | 80.85 | 81.02 | 81.0 / 15.5 / 3.5 | 81.50 / 80.15 / 80.83 | +0.20 | holds | 4.2 → 3.5 |
| Preta Grasslands E/W | 80.10 | 82.20 | 81.15 | 81.2 / 15.1 / 3.8 | 81.25 / 81.30 / 81.28 | −0.13 | holds | 4.5 → 3.8 |
| Trebuchet Woodland | 87.00 | 86.40 | 86.70 | 86.7 / 11.6 / 1.7 | 84.95 / 88.15 / 86.55 | +0.15 | holds | 1.6 → 1.7 |
| Trebuchet Desert | 75.55 | 75.55 | 75.55 | 75.5 / 18.4 / 6.0 | 75.75 / 73.85 / 74.80 | +0.75 | holds | 5.9 → 6.0 |
| Trebuchet Grasslands N/S | 81.85 | 80.05 | 80.95 | 81.0 / 16.4 / 2.7 | 82.35 / 81.65 / 82.00 | −1.05 | holds | 2.5 → 2.7 |
| Trebuchet Grasslands E/W | 84.60 | 84.85 | 84.72 | 84.7 / 12.9 / 2.4 | 84.70 / 79.50 / 82.10 | +2.62 | holds | 2.6 → 2.4 |
| Hunchback Woodland | 78.35 | 78.45 | 78.40 | 78.4 / 19.2 / 2.4 | 77.75 / 78.45 / 78.10 | +0.30 | holds | 2.5 → 2.4 |
| Hunchback Desert | 58.30 | 55.00 | 56.65 | 56.6 / 15.4 / 28.0 | 56.55 / 60.35 / 58.45 | −1.80 | holds | **22.9 → 28.0** |
| Hunchback Grasslands N/S | 78.30 | 79.25 | 78.78 | 78.8 / 19.2 / 2.0 | 79.25 / 76.55 / 77.90 | +0.88 | holds | 2.0 → 2.0 |
| Hunchback Grasslands E/W | 79.85 | 80.75 | 80.30 | 80.3 / 18.2 / 1.5 | 78.40 / 78.45 / 78.42 | +1.88 | holds | 2.0 → 1.5 |
| UrbanMech Woodland | 78.05 | 76.90 | 77.47 | 77.5 / 17.3 / 5.2 | 74.35 / 77.00 / 75.67 | +1.80 | holds | 5.0 → 5.2 |
| UrbanMech Desert | 54.15 | 54.05 | 54.10 | 54.1 / 12.7 / 33.2 | 48.25 / 53.15 / 50.70 | +3.40 | holds | 35.0 → 33.2 |
| UrbanMech Grasslands N/S | 70.75 | 69.65 | 70.20 | 70.2 / 18.6 / 11.2 | 69.75 / 73.05 / 71.40 | −1.20 | holds | 10.4 → 11.2 |
| UrbanMech Grasslands E/W | 73.10 | 75.20 | 74.15 | 74.2 / 16.1 / 9.7 | 71.45 / 73.80 / 72.62 | +1.52 | holds | 10.1 → 9.7 |

- **23 of 24 cells hold** (largest |Δ| 2.95, Jenner Woodland); **no cell changed, none moved**; no cell under the 50 %
  guard (lowest: UrbanMech Desert 54.1, exempt anyway; Locust Desert's low seed 52.3).
- **Locust Desert is seed-sensitive again** (9401 52.30, 35.8 % draws, training tail 12.6; 9402 69.60, 6.0 % draws),
  now with the seeds swapped: one run of two lands low in both retrains (four runs: 56.05 / 39.65 / 52.30 / 69.60).
  Neither of rule 3's two Locust branches fits to the letter: the pair is seed-sensitive (|17.3| > 10, so not "does
  not repeat"), but the low seed's draws are 35.8 %, under the 40 % the "repeats" clause names. Applied: rule 3's
  general treatment, which is also the repeat branch's — both seeds shown, marked, out of T, **no single number for
  the cell in comparisons, not classified**. (Classified on the mean it would read +13.1 with overlapping seeds, i.e.
  *moved*; against `sb1129` 9401 alone, +4.9 with the seeds straddling it, also *moved*.) The low run's replays (next
  section) name its draw mode. Read it as **bimodal on this recipe**: 2 of 4 runs low.
- **Aggregates:** 24-cell mean **73.88** vs 73.03 (+0.85); without Locust Desert 74.44 vs 74.12 (+0.32). Board means
  Woodland 79.6, Desert 62.3, Grasslands N/S 76.3, E/W 77.3. Draw share moved ≥ 5 points in two cells: Locust Desert
  (−18.8, the seed swap) and **Hunchback Desert (+5.1, 22.9 → 28.0; win −1.8)**.
- **Reverse cell (Hunchback vs Preta, three seeds):** 97.15 / 97.25 / 96.15, mean **96.85** vs 96.87 (Δ −0.02), holds.
  Preta vs Hunchback (`pr1201`, same sim): 82.15 vs 82.42, holds (measured at preparation).

**Predictions:** "most cells in the noise band, ≤ 3 of 24 beyond it" — held (0 changed, 0 moved, one seed-sensitive);
"24-cell mean within ±2 of 73.0" — held (73.9); "reverse cell 94–98" — held (96.85). The batch did not change what
the open-board policies exploit, at this resolution. The time estimate's ×1.15 slowdown did not happen (288 lane-h).

### Desert Mountain 2 draw replays (design above; run 2026-12-04)

Worktree `f3ee3f9` (sim `39f3d84`), compiled pathfinder `82d9db2d1d6c7169`, 200 greedy games (seeds 1000–1199) per
checkpoint, all twelve Desert checkpoints (`<scratchpad>/ob1202close/desert/*.json`, not checked in; the rule's
classifier `classify.py` beside them). The replays' win rates agree with the evals (e.g. UrbanMech 9401 58 / 11 / 31
% vs eval 54 / 13 / 33).

| Checkpoint | W / L / D (200) | P parked out of sight | E out of sight, she moves | S in sight | ended early | mode | never-met draws |
|---|---|---|---|---|---|---|---|
| Locust 9401 | 99 / 26 / 75 | 10 | 43 | 22 | 0 | mixed (E 57 %) | 27 |
| Locust 9402 | 135 / 52 / 13 | 3 | 1 | 7 | 2 | (< 10 % draws) | 0 |
| UrbanMech 9401 | 116 / 22 / 62 | 51 | 2 | 5 | 4 | **P** (82 %) | 45 |
| UrbanMech 9402 | 110 / 29 / 61 | 50 | 4 | 5 | 2 | **P** (82 %) | 44 |
| Hunchback 9401 | 103 / 37 / 60 | 41 | 10 | 1 | 8 | **P** (68 %) | 29 |
| Hunchback 9402 | 109 / 30 / 61 | 41 | 11 | 1 | 8 | **P** (67 %) | 45 |
| Preta 9401 | 133 / 28 / 39 | 22 | 13 | 3 | 1 | mixed (P 56 %) | 0 |
| Preta 9402 | 124 / 37 / 39 | 16 | 16 | 6 | 1 | mixed (P 41 %, E 41 %) | 0 |
| Trebuchet 9401 / 9402 | 146 / 36 / 18, 148 / 42 / 10 | 2, 1 | 2, 1 | 0, 0 | 14, 8 | (< 10 % draws) | 1, 0 |
| Jenner 9401 / 9402 | 132 / 62 / 6, 120 / 76 / 4 | 1, 3 | 0, 0 | 2, 0 | 3, 1 | (< 10 % draws) | 0, 0 |

**Row verdict: P** — pooled over the seven checkpoints with ≥ 10 % draws, 231 of 397 draws (58 %) are Princess parked
out of sight (E 99, S 43, ended early 24). Cells of another mode: Locust 9401 and both Preta runs (mixed).

- **It is one parking hex, not a start effect.** In the UrbanMech and Hunchback P draws Princess ends at **(4,3)** in
  44 / 51, 43 / 50, 27 / 41 and 17 / 41 games (Hunchback 9402 also (4,7), 15), parked from round ~11 (UrbanMech) or
  ~26–32 (Hunchback) to the cap, mostly never met (UrbanMech 44 / 51); the RL unit sits at (4,0) / (3,0) / (2,1) on
  the north edge. (4,3) is level 1 directly south of the level-6 ridge (3,2)–(4,2); (4,0) is level 1 north of it:
  three hexes apart, no line of sight, neither crosses. **None** of the P draws started from an opponent hex with a
  stationary-target no-contact share ≥ ½ in `passive_opponent_starts.json` (0 / 231; the south strip's highest share
  is 0.34): she walks up the board from anywhere and stops behind the ridge.
- **The agent's side is learned.** The fast and mid units reach her when she parks (Preta P draws are all "stalled":
  both sides took damage first); the slow units' policies settle at the north edge behind the same ridge and take the
  draw (0 reward) rather than climb or walk round to her. A draw at the cap is 30 % of the UrbanMech's and Hunchback's
  games on both seeds.
- **Locust 9401 (the low seed):** mixed, mostly **E** (43 of 75: out of sight while Princess keeps moving; 27
  never-met) — the Locust out-running a searching Princess, not a parked one. Its 9402 run (6 % draws) does meet her.
  The Locust's bimodality is an evasion mode of the agent, not Princess parking.
- **Prediction:** P for Hunchback / UrbanMech — held (both seeds); Preta "P or mixed" — held (mixed); Locust low seed
  "P" — **wrong** (mixed, mostly E); row verdict P — held.
- Whether Java's Princess also stops at (4,3) against a unit at (4,0) is not known: the open question of the row
  "Princess stalls short of line of sight" (Java check, proposed rows below). Until then the Desert draw share of the
  slow units is the sim's Princess and a policy that accepts it.
  *(2026-12-04: answered. Java's Princess parks on the same states: 32 / 32 Java games parked, the sim picks Java's
  move on 1,246 / 1,246 Java decisions ([parking](2026-12-04-desert-princess-parking.md)).)*

No cell is *changed* and none is under the 50 % guard, so rule 2 requires no further replays (close-out step 3: none).

## Conclusion

**The batch-1201 sim (`39f3d84`) leaves the open-board scoreboard where it was:** 23 of 24 mirror cells hold within
T = 4.0, the open-board mean is 73.9 (73.0 on `7830c0d`), the reverse pairing 96.85, Preta vs Hunchback 82.15. Locust
Desert is bimodal on this recipe (two of four runs low across two retrains) and has no single value. The Desert draws
of the slow units are a mutual stand at one ridge, Princess at (4,3) and the agent at the north edge, from round ~11
to the cap; the Locust's low mode is evasion instead. BASELINES has the new section ("Reach-on recipe +
`cover_requires_los`, sim `39f3d84`"); the `7830c0d` section is superseded.

## Dispatch (for the user)

1. **Preconditions.** Box idle (`poetry run python box_status.py --brief`: no FLAGS, `active` empty, lanes idle).
2. **Deploy**: `git merge --ff-only open-board-retrain-1202` on master (configs and docs only: `git diff 381d7bc..
   -- megamek_gym/ train_ppo.py eval.py train_queue.py` is empty), then `git push box master` — the box checkout
   must have `configs/open_board_retrain_1202/`. No container restart is needed (no code change; the compiled
   pathfinder's fingerprint is unchanged); if restarted, check the build line in the daemon log tail.
3. **Dry run** (done at preparation): `train_queue.py configs/queue_open_board_retrain_1202.yaml --parallel 8
   --dry-run` → `153 runs`.
4. **Drop**: `scp configs/queue_open_board_retrain_1202.yaml box:megamek-gym/runs/queue_inbox/.90-open-board-retrain-1202.yaml`
   then `ssh box 'cd megamek-gym/runs/queue_inbox && mv .90-open-board-retrain-1202.yaml 90-open-board-retrain-1202.yaml'`.
5. **Confirm 8 lanes**: `box_watch.py --until-event` until the eight first-fill `lane: … train started` lines
   (`ob-locust-grassew`, `-9402`, `ob-locust-grass`, `-9402`, `ob-jenner-grassew`, `-9402`, `ob-preta-grassew`,
   `-9402`); spot-check one `runs/cnn-mir-locust-grassew-sb1202__9401__*/run.json` after the next sync (commit =
   deploy head, `dirty: false`, `pathfind` compiled). Fill "Runs" with the queue dir and time.
