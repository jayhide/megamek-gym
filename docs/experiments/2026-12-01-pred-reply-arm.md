# Predicted-reply arm on Preta vs Hunchback, retrained on the current sim

Date: 2026-12-01 · Status: **prepared, not dispatched** (configs, two queue files and dry runs ready on
branch `pred-reply-arm`; the user drops the files after the BattleForce 2 file `70-…`, "Dispatch" below)
Git: prepared on megamek-gym `4365e0f` (sim = last commit under `megamek_gym/`: `dba7421`), megamek
unchanged (no Java in this experiment);
**deploy head: `TODO (dispatcher; one head for both files)`**, **sim commit: `TODO (last commit under
megamek_gym/ of the deploy head)`**. Every counted record carries `git.megamek_gym.commit` = the deploy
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
  are the reference and the reach block of file A is deleted (marked in the file).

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
  - `pred_s{1,2,3}.yaml`: `+ predicted_reply_channels: runs/predictors/preta-hb-auxc05-pr1201.pt`,
    `cnn-preta-hb-pred-pr1201`, `predicted_reply_mode` argmax (default), `aux_enemy_coef 0`.
  - All ten load with no warning (`MegaMekConfig.load`, warnings as errors).
- **Evals**: chained, 2 × `eval.py --deterministic --num-episodes 1000`, eval seeds 1 and 2, own config;
  labels `pred-reply 2026-12 | preta-hb <arm> | seed <s>`. 18 evals (none on the aux run: its policy is
  not an arm).
- **Seeds**: 9501 / 9502 / 9503 in every arm (matched), predictor 9503; every seed reported individually.

## Queue

`train_queue.py` cannot chain a training entry on another run's checkpoint: `after:` is accepted only on
`kind: eval` / `kind: oracle` entries (`_normalize_runs`, train_queue.py:216: "'after' is only for
eval/oracle entries"), and a config can only name a fixed path, while a run dir carries a launch
timestamp. The scheduler also launches the first *ready* entry, not the first pending one, so no entry
order can hold the pred runs back until the predictor exists. Hence **two files today**:

| File (inbox name) | Entries | Commands | Lanes | Est. lane-h | Est. wall |
|---|---|---|---|---|---|
| `configs/queue_pred_reply_pr1201.yaml` (`80-pred-reply.yaml`) | aux predictor, reach × 3 (deletable block) | 4 + 6 evals = 10 | 4 | ~21 + ~0.6 | ~6 h (the aux run) |
| `configs/queue_pred_reply_pr1201_b.yaml` (`85-pred-reply-b.yaml`) | oracle × 3, pred × 3 (longest first) | 6 + 12 evals = 18 | 6 | ~44 + ~7 | ~9 h (an oracle run + its evals) |
| total | 10 runs, 18 evals | 28 | | **~73 lane-h** | **~15–16 h + the gap between the files** |

Between the files, once `finished: cnn-preta-hb-auxc05-pr1201__9503__…` arrives:

```
ssh box 'cd megamek-gym && mkdir -p runs/predictors && cp runs/cnn-preta-hb-auxc05-pr1201__9503__*/checkpoints/latest.pt runs/predictors/preta-hb-auxc05-pr1201.pt && sha256sum runs/predictors/preta-hb-auxc05-pr1201.pt'
```

then drop file B. `runs/` is git-ignored, so the copy keeps the records `dirty: false`; write the source
run dir and the sha256 under Runs (the pred runs' `config.yaml` names only the alias path). File B
dropped before the copy fails its pred runs at env construction (`FileNotFoundError` from
`ReplyPredictor`). File A's reach runs finish before the aux run, so file B never waits on reach evals.
`sync_runs.py` does not pull `runs/predictors/`; a workstation eval of a pred checkpoint needs the
predictor copied down by hand (`scp box:megamek-gym/runs/predictors/preta-hb-auxc05-pr1201.pt runs/predictors/`).

Without the reach arm (deploy head ≡ `7830c0d` on Woodland): file A is the aux run alone (~6 h, 1 lane;
`sed '/^# >>> REACH ARM/,/^# <<< REACH ARM/d'`, dry run → 1 command), total ~58 lane-h.

**Proposed plumbing (not implemented; smallest change for one file).** Let a training entry take
`after: <training entry>` plus `checkpoint_field: <config key>`. At launch (`dependency_status` already
resolves the parent's `checkpoints/latest.pt`), `launch_run` writes `<queue_dir>/configs/<name>.yaml` =
the entry's config with that key set to the resolved path and runs `train_ppo.py --config` on the copy;
the run dir's `config.yaml` then records the real predictor path (better provenance than the alias). The
YAML stays the source of truth (no CLI override); `--resume` is unaffected (the trainer resumes from the
run's saved config); the dry run prints `<parent>/checkpoints/latest.pt`; `_normalize_runs` refuses
`checkpoint_field` without `after` and vice versa on train entries. About 30–40 lines in `train_queue.py`
plus tests in `tests/test_train_queue.py` (resolution, dry run, parent failure skips the child, resume).
With it the experiment is one file:

```yaml
runs:
- {name: pr-reachreply-s1, config: configs/pred_reply_pr1201/reachreply_s1.yaml, evals: {seeds: [1, 2]}}
# ... reachreply s2, s3; reach s1-s3 (block) ...
- {name: pr-auxc05, config: configs/pred_reply_pr1201/auxc05.yaml}
- {name: pr-pred-s1, config: configs/pred_reply_pr1201/pred_s1.yaml, after: pr-auxc05,
   checkpoint_field: predicted_reply_channels, evals: {seeds: [1, 2]}}
# ... pred s2, s3 the same ...
```

7 runs start at once, the pred runs take the aux lane and the freed reach lanes at ~6 h: **~13 h wall**
instead of ~15–16 h plus a manual step. Worth ~2–3 h of wall here; its real value is that every
predictor-based recipe (and self-play's frozen-opponent snapshots) needs the same chain.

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
the auxiliary head; copied to `runs/predictors/preta-hb-auxc05-pr1201.pt`, the pred config built its
envs from it (`ReplyPredictor`'s layout checks passed), trained 512 steps, and a 4-episode deterministic
eval recorded `pred_reply_acc` (0.255 over 47 decisions, an untrained predictor). Both queue files dry-run
clean (10 and 18 commands; file A without the reach block: 1).

## Dispatch (for the user / dispatcher)

1. After file `70-…` (BattleForce 2) and the deploy of whatever sim the box will carry (the next sim
   batch, per the user's sequencing): fill the deploy head and sim commit above; decide the reach block
   (keep unless the game-hash gate is IDENTICAL to `7830c0d` on Woodland); `git push box master` with
   this branch merged (the configs must be in the box checkout; never `scp` configs: untracked files make
   records dirty).
2. Drop file A as `80-pred-reply.yaml` (dotted copy, then `mv`).
3. On the aux run's `finished:` event: the copy command above, record sha256, drop file B as
   `85-pred-reply-b.yaml`. No push between the files.
4. Close-out: three-seed tables per arm from the eval JSON `summary` blocks
   (`cnn-preta-hb-{reach,reachreply,pred}-pr1201__950*`), the predictor's accuracy from TensorBoard
   (`tb_summary.py`), the rule above.

## Runs

(not dispatched)

## Results

## Conclusion

## Next steps
