# Open-board scoreboard retrain on the batch-1201 sim

Date: 2026-12-02 · Status: **prepared, not dispatched** (configs, one queue file and dry run ready on branch
`open-board-retrain-1202`, a fast-forward of master `381d7bc` with no code change; the user pushes and drops the
file, "Dispatch" at the end)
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

(dispatch time, queue dir, one line per finish)

## Results

## Conclusion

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
