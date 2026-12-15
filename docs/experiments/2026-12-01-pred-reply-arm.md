# Predicted-reply arm on Preta vs Hunchback, retrained on the current sim

> **Bottom line** — *Predicted-reply arm on Preta vs Hunchback, retrained* · kind `experiment` · verdict `confirmed`
> **Q:** Does predicted reply still recover most of the reach-to-oracle gap once the predictor and all three arms are retrained on one deploy?
> **A:** Yes: reach 82.2, predicted reply 88.8, oracle 91.2, so pred recovers 74 % of the gap, every pred seed above every reach seed, predictor ~0.59 accurate. Making it the default is an open user decision.

Date: 2026-12-01 · Status: **concluded 2026-12-02 — confirmed** (S = 0.74, G = 9.0, every predicted-reply seed
above every reach seed; "Results"). Dispatched on the box 2026-12-02 02:31 UTC as `80-pred-reply.yaml` (queue
`runs/queue__20261202_023133`, 28 / 28 entries `success`, finished 15:52 UTC)
Git: prepared on megamek-gym `4365e0f` (sim = last commit under `megamek_gym/`: `dba7421`), megamek
unchanged (no Java in this experiment);
**deploy head: the head of branch `batch-1201` (the commit that fills these two fields; its parent
`775aa90` is the verified tree: unit suite, validation suite on megamek `2514e5fd00`, game hash, parity gate)**, **sim commit: `39f3d84`** (last
commit under `megamek_gym/` of the deploy head; game-hash references recorded on it). **The `# >>> REACH ARM`
block stays**: the batch changes Woodland games against the open-board retrain's sim `7830c0d` (game hash:
`treb_woodland` 2 / 8 and `treb_woodland_long` 3 / 8 differ, from the run-damage roll and the physical-attack
fixes; the parity gate's Woodland Princess cells move by up to 1.8 points), so the `sb1129` reach
runs are not a same-sim reference. Every counted record carries `git.megamek_gym.commit` = the deploy
head, `dirty: false`, `pathfind` compiled.

## Question

On the current sim, does `predicted_reply_channels` (reach + the reply oracle's four planes computed at
the enemy hex a learned `EnemyHexHead` predicts) still recover most of the gap between the reach recipe
and the Princess-reply oracle? It is the opponent-agnostic version of the oracle and the default
candidate for the reach + predicted-reply recipe (CLAUDE.md, observation-space paragraph). BACKLOG row
"Preta vs Hunchback predicted-reply arm after the sim-fix retrain"; user decision 2026-12-01: next on
the box.

## What is known, and why everything is retrained

| When / sim | reach | predicted reply | oracle (reach + reply) | share recovered | source |
|---|---|---|---|---|---|
| 2026-11-11, old sim (half Preta heat) | 42.7 | 50.0 | 56.1 | 54 % | [entry](2026-11-11-predicted-reply-channels.md) |
| same policies frozen, corrected sim `c8b120e` | 75.1 | 81.5 | 85.2 | 63 % | [heat-sink entry](2026-11-24-preta-double-heat-sinks.md) |
| retrained, sim `632bfc5` | 80.1 | — (never retrained) | 90.2 | — | same entry, wave B |
| retrained reach, sim `7830c0d` (`sb1129`) | 82.4 | — | — | — | [open-board retrain](2026-11-29-open-board-retrain.md) |

The `sb1129` reach cells, from their eval records (2 × 1000 deterministic games, eval seeds 1 / 2):
9501 82.2 / 82.1, 9502 81.2 / 82.1, 9503 83.1 / 83.8 → seed means 82.15 / 81.65 / 83.45, **82.4**,
spread 1.8.

Nothing older can be reused:

- **The predictor.** The only predictor, `cnn-preta-hb-auxc05__9503__20261110_182605`, was fitted on the
  old sim's Princess. Herding (2026-11-27), the unmoved-enemy estimate and `MoveToContact` (2026-11-28/29)
  and the water hazard (2026-11-30, no effect on Woodland) all change her reply, the thing it predicts.
  The predictor-accuracy entry ([2026-11-20](2026-11-20-predictor-accuracy.md)) also showed that accuracy
  is data on the right states: a stale predictor would confound "mechanism" with "predictor drift".
  It is retrained here with the recipe that made it (reach + `aux_enemy_coef 0.5`, seed 9503, 3M steps).
- **The oracle arm** (`632bfc5`) predates herding, the unmoved estimate and `MoveToContact`, all of which
  change both Princess's play and the reply planes (`reply.predict_replies`): retrained.
- **The reach arm.** `sb1129` was trained on `7830c0d`. The file is expected to run after the next sim
  batch is deployed (user decision 2026-12-01: run-damage roll, Princess's line of sight at current
  heights, `speed-c`, physical-attack fixes), which changes open-board games. **Decision: the reach arm
  is in the file by default.** It may be dropped only if the deploy head is output-identical to
  `7830c0d` on Woodland by the game-hash gate (true for `bf2-release` / `dba7421`, whose re-recorded
  references left the open-board cells IDENTICAL; false once the batch lands); then the `sb1129` cells
  are the reference and the reach block of the queue file is deleted (marked in the file).

## Hypothesis and prediction

The reading of 2026-11-11 holds: the oracle's value on this pairing is the consequence of the reply
(distance, line of sight, expected exchange at the firing phase) per candidate hex, and a ~70 %-accurate
learned predictor turned into those planes carries about half of it. Nothing in the later sim changes is
specific to the mechanism; what changed is the level (reach 42 → 82) and the shape of the gap (on
`632bfc5` the oracle's +10.1 came half from draws and half from losses, not draws alone).

Predictions (three-seed means of the eval-seed means):

| Quantity | Prediction | Confidence |
|---|---|---|
| reach | 80–85 (≈ `sb1129` 82.4 if the batch moves Woodland by < 3) | 70 % |
| oracle, G = oracle − reach | 88–92, G 6–9 | 60 % |
| predicted reply, share S = (pred − reach) / G | **0.40–0.70, central 0.55** (pred ≈ 86–87) | 55 % |
| predictor: aux run's final `losses/aux_acc`; pred runs' final `charts/pred_reply_acc` | 0.65–0.78; within 0.05 of each other | 60 % |
| W / D / L | pred sits between reach and oracle on both draws and losses | 60 % |

Resolution: the seed spread of a seed-mean is ~0.9 points (reach `sb1129`: 1.8 range), so an arm-mean
difference has SE ≈ 0.75 and, at G ≈ 8, S has SE ≈ 0.12. S within 0.4–0.6 reads "about half".

## Decision rule

Per training seed: mean of the two eval seeds (1,000 deterministic games each, own config,
`latest.pt` at update 616). Per arm: mean of the three seeds. All arms on one deploy head.

0. **Ceiling gate.** G ≥ 5 **and** every oracle seed above every reach seed → go to 1.
   - G ≤ 3 → the opponent-information line has nothing left to recover on this pairing; S is not read;
     P = pred − reach is reported per seed. The default-candidate question moves to a cell with draws /
     losses left (the reverse pairing Hunchback vs Preta from the open-board retrain is the first
     candidate).
   - 3 < G < 5, or overlapping seeds → ceiling sized, S inconclusive; P reported with seeds.
1. **Share** (gate passed):
   - **S ≥ 0.5 and every pred seed above every reach seed → confirmed**: the generalizable source still
     recovers most of the gap; `predicted_reply_channels` stays the default candidate for the reach +
     predicted-reply recipe. Whether it becomes the checked-in default is the user's decision (a recipe
     change; the flag is a checkpoint path that must be retrained per pairing / opponent), proposed with
     this result.
   - **0.25 ≤ S < 0.5 with pred seeds above reach seeds → partial**: helps, less than half; stays opt-in.
     Next on this line: the self-consistent predictor (fine-tune on the pred policies' own states; the
     2026-11-20 data says +0.07 accuracy is available, ~1 win point per 10 accuracy points frozen)
     before any default question.
   - **S < 0.25, or pred seeds overlapping reach seeds → rejected on the current sim**: the candidate is
     withdrawn. If the predictor's accuracy is < 0.60 the reading is "predictor", not "mechanism", and
     that is stated; if ≥ 0.65 the mechanism no longer carries over.
   - **P < −2 → the block hurts training**: reported and diagnosed by replay, not read as a share.
2. **Always reported**: per-seed W / D / L of every arm; where the gain comes from (draws vs losses);
   rounds; the predictor's accuracy (aux run final `losses/aux_acc`, pred runs' `charts/pred_reply_acc`
   last 20 updates, eval `summary.pred_reply_acc`); the reach arm against `sb1129` 82.4 (a gap > 3 says
   the sim batch moved the cell, and is the BASELINES signal for the next retrain, not part of this rule);
   SPS per arm.
3. Every prediction in the table above scored confirmed / missed.

Design rule (CLAUDE.md): the oracle arm reads Princess's own reply and is a ceiling measurement only. The
predictor is supervised on what the opponent actually did and is retrained, not redesigned, for another
opponent; the pred arm is the candidate.

## Setup

- **Configs** `configs/pred_reply_pr1201/`, each the open-board retrain's
  `configs/open_board_retrain/preta_hb_reach_s{1,2,3}.yaml` (the current default recipe: CNN spatial,
  `enemy_reach_channels`, `cover_requires_los`, expected-damage reward, `gamma 0.9`, `vf_coef 0.25`,
  `ent_coef 0.05`, 38 envs × 128 × 616 = 3M steps, `randomize_start`, passive-start cut on, Woodland,
  40-round cap) with the minimal delta:
  - `auxc05.yaml`: `exp_name cnn-preta-hb-auxc05-pr1201`, `seed 9503`, `aux_enemy_coef 0.5` (the
    2026-11-10 predictor recipe on today's reach recipe). One predictor, as in 2026-11-11.
  - `reach_s{1,2,3}.yaml`: `exp_name cnn-preta-hb-reach-pr1201`, seeds 9501–9503, nothing else.
  - `reachreply_s{1,2,3}.yaml`: `+ princess_reply_channels: true`, `cnn-preta-hb-reachreply-pr1201`.
  - `pred_s{1,2,3}.yaml`: `+ predicted_reply_channels: <placeholder>`, set at launch by `train_queue.py`
    to a queue-dir copy of the aux run's `checkpoints/latest.pt` ("Queue"),
    `cnn-preta-hb-pred-pr1201`, `predicted_reply_mode` argmax (default), `aux_enemy_coef 0`.
  - All ten load with no warning (`MegaMekConfig.load`, warnings as errors).
- **Evals**: chained, 2 × `eval.py --deterministic --num-episodes 1000`, eval seeds 1 and 2, own config;
  labels `pred-reply 2026-12 | preta-hb <arm> | seed <s>`. 18 evals (none on the aux run: its policy is
  not an arm).
- **Seeds**: 9501 / 9502 / 9503 in every arm (matched), predictor 9503; every seed reported individually.

## Queue

One file, `configs/queue_pred_reply_pr1201.yaml` (inbox name `80-pred-reply.yaml`), no manual step. The
pred runs are chained training entries (`after: pr-auxc05` + `checkpoint_field: predicted_reply_channels`,
`train_queue.py`, docs/training.md "Chained training entries"): they are not ready until the aux run has
succeeded; at launch the runner copies the aux run's `checkpoints/latest.pt` to
`<queue_dir>/checkpoints/NN_pr-auxc05.pt` (one immutable copy per pred run, written atomically), writes
`<queue_dir>/configs/NN_pr-pred-sK.yaml`, the pred config with `predicted_reply_channels` set to that copy
and `predicted_reply_channels_sha256` to its hash, and trains from it. Every env (training and every
later eval of the pred checkpoint) checks the hash when it loads the predictor and refuses a mismatch.
The pred runs' `config.yaml` names the copy; the aux run dir, the copy, its source and the sha256 are in
`queue_state.yaml` and in each pred run's `run.json` (`queue.after`, `experiments.py show`): copy them
under Runs at close-out. If the aux run fails, the pred runs and their evals are skipped and retried with
it on a resume. `sync_runs.py` pulls the copies and the launch configs (`queue__*/checkpoints/*.pt`,
`queue__*/configs/*.yaml`), so a workstation eval of a pred checkpoint needs no hand copy.

| File (inbox name) | Entries | Commands | Lanes | Est. lane-h | Est. wall |
|---|---|---|---|---|---|
| `configs/queue_pred_reply_pr1201.yaml` (`80-pred-reply.yaml`) | aux predictor, oracle × 3, reach × 3 (deletable block), pred × 3 (after aux) | 10 + 18 evals = 28 | 7 at once, then the pred runs at ~6 h | **~73** | **~13 h** (aux ~6 h + pred ~6.5 h + its evals) |

Everything but the pred runs starts at once (7 of 8 lanes; 4 without the reach block); the pred runs take
the lanes the aux run and the reach runs free at ~5–6 h. Dry run: 28 commands (19 without the reach block:
`sed '/^# >>> REACH ARM/,/^# <<< REACH ARM/d'`, ~58 lane-h, wall unchanged).

## Cost basis

Box durations under full 8-lane load: reach `sb1129` 3.5–5.5 h (compiled pathfinder, 150–236 SPS);
oracle on `632bfc5` 7.9–8.0 h at 103–105 SPS against 6.3–6.5 h for its reach arm (Python pathfinder);
aux runs 2026-11-10 ~1.3 × reach (the valid-only aux path since then makes it cheaper); pred 2026-11-11
~1.35 × reach. Workstation env-step timing, random legal actions, 1,000 steps per layout, one thread
(random play exaggerates the reply blocks' share: on the box the oracle cost 1.25 × reach, here ~5 ×):

| Layout | `66b3f73` (Python) | `dba7421` Python | `dba7421` compiled |
|---|---|---|---|
| reach | 33.5 ms | 35.1 ms | 29.4 ms |
| reach + oracle reply | 161.6 ms | 163.3 ms | 161.1 ms |
| reach + predicted reply | — | 33.7 ms | 36.4 ms |

The Princess ports did not make the oracle block dearer (161.6 → 163.3 ms), and the compiled pathfinder
does not speed it up (its cost is Princess's reply search per candidate hex), so the oracle runs are
taken at ~8 h as on `632bfc5`; reach and aux from `sb1129`. The predicted-reply block costs about nothing
over reach here (within the run-to-run noise of these numbers), so pred is taken at the 2026-11-11 box
ratio, ~1.35 × reach ≈ 6.5 h, an upper estimate. Evals: reach ~0.1 h, oracle ~0.8 h (48 min each in 2026-11-11), pred ~0.4 h.

## Smoke (workstation, 2026-11-30, no JVM, 4 threads)

On a scratch copy of the configs (4 envs, 512 steps): the aux run trained and wrote a checkpoint with
the auxiliary head; copied to `runs/predictors/preta-hb-auxc05-pr1201.pt` (by hand then; the queue
chains it now), the pred config built its envs from it (`ReplyPredictor`'s layout checks passed), trained 512 steps, and a 4-episode deterministic
eval recorded `pred_reply_acc` (0.255 over 47 decisions, an untrained predictor). The two queue files of
that day dry-ran clean (10 and 18 commands). Chained form (2026-11-30, `queue-train-after`): a scratch
copy of `auxc05` / `pred_s1` (2 envs × 64 steps, 2 updates each) ran as one queue, aux → pred (after
aux, `checkpoint_field: predicted_reply_channels`) → a 2-episode eval of pred; the pred run's
`config.yaml` named the aux run's `latest.pt` and its `run.json` the matching sha256. Re-run after the
review fixes (2026-12-01, the immutable copy): see "Smoke after the review" below. The one-file queue
dry-runs to 28 commands (19 without the reach block).

**Smoke after the review (2026-12-01, same scratch configs, 4 threads, no JVM):** aux → pred → a
2-episode eval of pred, 52 s, 3/3 succeeded. The runner copied the aux run's `latest.pt` to
`runs/queue__e2e2/checkpoints/01_aux.pt` (sha256 `164c2b28cb59…`, equal to the source), the pred run's
`config.yaml` names that copy with `predicted_reply_channels_sha256` set, and its `run.json`
`queue.after` carries the copy, its source, the sha256 and the repo-relative launch config. With one
byte appended to the copy, `eval.py` on the pred checkpoint stopped at the predictor load
(`ValueError: … has sha256 1547…, but the config's predicted_reply_channels_sha256 is 164c…`) and wrote
no eval record.

## Dispatch (for the user / dispatcher)

1. After file `70-…` (BattleForce 2) and the deploy of whatever sim the box will carry (the next sim
   batch, per the user's sequencing): fill the deploy head and sim commit above; decide the reach block
   (keep unless the game-hash gate is IDENTICAL to `7830c0d` on Woodland); `git push box master` with
   this branch merged (the configs must be in the box checkout; never `scp` configs: untracked files make
   records dirty).
   The daemon must run a `train_queue.py` with chained training entries (`queue-train-after` merged):
   after the push, `ssh box 'cd megamek-gym && docker compose restart queue'` (docs/remote-compute.md
   "Deploying code"); a stale daemon rejects the file (`'after' is only for eval/oracle entries`) and
   moves it to `failed/`.
2. Drop `configs/queue_pred_reply_pr1201.yaml` as `80-pred-reply.yaml` (dotted copy, then `mv`).
3. Close-out: the aux run dir, the predictor copy (`<queue_dir>/checkpoints/NN_pr-auxc05.pt`) and its
   sha256 from a pred run's `run.json` (`queue.after`) under Runs (the workstation's `sync_runs.py`
   must carry this branch to pull the copies); three-seed tables per arm from the eval JSON `summary` blocks
   (`cnn-preta-hb-{reach,reachreply,pred}-pr1201__950*`), the predictor's accuracy from TensorBoard
   (`tb_summary.py`), the rule above.

## Runs

Box, queue `runs/queue__20261202_023133` (inbox `80-pred-reply.yaml`, the full file: the `# >>> REACH ARM`
block kept), started 2026-12-02 02:31:33 UTC, finished 15:52:25 UTC (**13.3 h wall**, estimate ~13 h); 28 / 28
entries `success`. Every run 616 / 616 updates; every run and eval record at `git.megamek_gym.commit` =
`381d7bc` (the deploy head named above, sim `39f3d84`), `dirty: false`, `pathfind` compiled.

| Arm | Run | Train h | SPS (final) |
|---|---|---|---|
| predictor (aux, seed 9503) | `cnn-preta-hb-auxc05-pr1201__9503__20261202_023134` | 5.0 | 167 |
| reach 9501 / 9502 / 9503 | `cnn-preta-hb-reach-pr1201__9501__20261202_023146`, `…__9502__20261202_023148`, `…__9503__20261202_023151` | 4.7 / 4.8 / 4.9 | 176 / 172 / 169 |
| oracle (reach + reply) 9501 / 9502 / 9503 | `cnn-preta-hb-reachreply-pr1201__9501__20261202_023136`, `…__9502__20261202_023139`, `…__9503__20261202_023143` | 12.4 / 12.5 / 12.6 | 67 / 66 / 65 |
| predicted reply 9501 / 9502 / 9503 | `cnn-preta-hb-pred-pr1201__9501__20261202_072917`, `…__9502__20261202_072920`, `…__9503__20261202_072923` | 8.2 / 8.2 / 8.2 | 101 / 100 / 101 |

**Chain provenance.** The three pred runs started 07:29 UTC, the moment the predictor run ended (07:29:14). Each
trained from its own immutable copy of the predictor run's `checkpoints/latest.pt`:
`runs/queue__20261202_023133/checkpoints/{19,22,25}_pr-auxc05.pt`, sha256 `34e717e3472a54dd…cd1c26cf7` (prefix
`34e717e3472a`), the same hash in each pred run's `run.json` (`queue.after.parent_checkpoint_sha256`) and,
re-hashed on the workstation after sync, for all three copies and the source. Launch configs
`runs/queue__20261202_023133/configs/{19,22,25}_pr-pred-s{1,2,3}.yaml`.

**Durations against the estimate.** The oracle runs took **12.4–12.6 h** against the ~8 h of the cost basis (the
`632bfc5` wave-B oracle: 7.9–8.0 h at 103–105 SPS; here 65–67 SPS under 8 busy lanes; not profiled — presumably the Princess ports
since `632bfc5`, whose reply search the block runs once per candidate hex). The pred runs took 8.2 h against ~6.5 h. Wall time held because the oracle runs ran in
parallel with the chain (predictor 5.0 h + pred 8.2 h + evals). For the next oracle-arm estimate take ~4.2 lane-h
per 1M steps on this sim (~12.5 h per 3M run), not the `632bfc5` figure.

## Results

Greedy win % per eval seed (1,000 deterministic games each, own config, `latest.pt` at update 616), the
seed mean, and W / L / D over the 2,000 games. Computed from the eval records' `summary` blocks.

| Arm | Seed | Eval 1 / 2 | Seed mean | W / L / D % | Rounds |
|---|---|---|---|---|---|
| reach | 9501 | 81.9 / 83.4 | 82.65 | 82.7 / 9.6 / 7.8 | 20.9 |
| reach | 9502 | 82.2 / 79.4 | 80.80 | 80.8 / 9.0 / 10.2 | 21.6 |
| reach | 9503 | 82.1 / 83.9 | 83.00 | 83.0 / 9.3 / 7.7 | 21.2 |
| **reach** | mean | | **82.15** | 82.2 / 9.3 / 8.6 | 21.2 |
| oracle | 9501 | 90.6 / 90.8 | 90.70 | 90.7 / 4.2 / 5.0 | 18.6 |
| oracle | 9502 | 90.6 / 90.9 | 90.75 | 90.8 / 4.3 / 5.0 | 18.7 |
| oracle | 9503 | 91.4 / 92.6 | 92.00 | 92.0 / 4.6 / 3.4 | 18.1 |
| **oracle** | mean | | **91.15** | 91.2 / 4.4 / 4.5 | 18.5 |
| predicted reply | 9501 | 88.8 / 88.7 | 88.75 | 88.8 / 5.5 / 5.7 | 19.6 |
| predicted reply | 9502 | 90.1 / 88.7 | 89.40 | 89.4 / 5.3 / 5.3 | 19.8 |
| predicted reply | 9503 | 89.3 / 87.4 | 88.35 | 88.3 / 6.5 / 5.2 | 19.3 |
| **predicted reply** | mean | | **88.83** | 88.8 / 5.8 / 5.4 | 19.6 |

**Rule.**

0. Ceiling gate: G = 91.15 − 82.15 = **9.0 ≥ 5**, and every oracle seed (90.70 / 90.75 / 92.00) is above every
   reach seed (80.80–83.00) → gate passed.
1. Share: S = (88.83 − 82.15) / 9.0 = **0.74 ≥ 0.5**, and every pred seed (88.35–89.40) is above every reach seed
   (max 83.00, a 5.35-point margin) → **confirmed**. Per matched seed (computed here, not part of the rule):
   P = pred − reach 6.10 / 8.60 / 5.35, G 8.05 / 9.95 / 9.00, S 0.76 / 0.86 / 0.59.
2. Always reported:
   - **Where the gain comes from.** pred − reach: +6.7 wins = −3.5 losses and −3.2 draws (about half each, as the
     oracle's +9.0 = −4.9 losses, −4.1 draws). Games shorten with the information: 21.2 → 19.6 → 18.5 rounds.
   - **Predictor accuracy: ~0.58–0.59.** Predictor run final `losses/aux_acc` 0.572 (mean of the last 20 updates
     0.579); pred runs' `charts/pred_reply_acc`, last 20 updates, 0.572 / 0.575 / 0.580; eval
     `summary.pred_reply_acc` 0.588 / 0.596 (9501), 0.584 / 0.584 (9502), 0.597 / 0.596 (9503) over 9,700–9,800
     valid decisions per eval. Lower than the 2026-11-11 predictor (0.70–0.74, old sim), yet the share is higher.
   - **Reach against `sb1129`** (82.4, sim `7830c0d`): 82.15, Δ −0.3 — the batch-1201 sim did not move this cell.
   - SPS: table under Runs.
3. Predictions:

| Quantity | Prediction | Measured | |
|---|---|---|---|
| reach | 80–85 | 82.15 | confirmed |
| oracle, G | 88–92, G 6–9 | 91.15, G 9.0 | confirmed (G at the band's top edge) |
| share S | 0.40–0.70, central 0.55 | 0.74 | **missed, above** |
| predictor accuracy | 0.65–0.78; aux and pred within 0.05 | 0.57–0.60; within 0.01 | **missed, below** / confirmed |
| W / D / L | pred between reach and oracle on draws and losses | draws 8.6 / 5.4 / 4.5, losses 9.3 / 5.8 / 4.4 | confirmed |

## Conclusion

**Confirmed on sim `39f3d84`:** the generalizable source recovers three quarters of the reach → oracle gap on
Preta vs Hunchback (88.8 vs 82.2 vs 91.2, every seed separated), more than the half it recovered on the old sim
(54 %, 2026-11-11) and with a less accurate predictor (0.59 against 0.70). The prediction was wrong on both counts
in the favourable direction: what the planes carry is not proportional to the predictor's top-1 accuracy (its
misses are probably near-misses — a neighbouring hex gives nearly the same range / line-of-sight / exchange
planes — not measured here). `predicted_reply_channels` stays the default candidate for the reach +
predicted-reply recipe.

**Open decision (the user's): make it the checked-in default?** Caveats for that decision:

- **Per-pairing predictor.** The flag is a checkpoint path: every unit pairing (and every new opponent) needs its
  own predictor run (~5 lane-h on the box) before the policy run, and the pred policy is tied to that file
  (hash-checked at load). A default would make every scoreboard cell a two-stage chain.
- **One pairing.** Measured on Preta vs Hunchback, Woodland only, where the oracle gap is 9 points. No mirror
  cell and no other board has been measured on this sim; on the mirror the 2026-11 oracle gap was small.
- **Opponent.** The predictor is supervised on what Princess did; it is opponent-agnostic in form (retrained,
  not redesigned, for another opponent), but its value against a non-deterministic opponent (self-play) is
  untested.
- **Cost.** The pred arm trains at ~100 SPS against ~170 for reach on the box (8.2 h vs 4.8 h here).

Recommendation (experimenter): not yet the default; first the cheapest breadth check — the same three arms on one
mirror cell with an oracle gap ≥ 5 on this sim (the oracle arm sizes the gap first), and the reverse pairing is
not a candidate (Hunchback vs Preta reach wins 96.9 % on `7830c0d`, nothing left to recover).

## Next steps

- **Breadth before default** (BACKLOG, proposed): oracle-gap probe on two or three mirror cells (oracle arm only,
  one seed, box ~12 h each on this sim) to find cells with G ≥ 5; then predictor + pred × 3 there. Answers whether
  the 0.74 share is a Preta-vs-Hunchback fact.
- The self-consistent predictor and the predictor-scaling rows stay closed: S ≥ 0.5 at 0.59 accuracy says
  accuracy is not the binding constraint on this pairing.
