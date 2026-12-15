# Predictor-free reply block, trained: does a known-hex block reproduce the pred column's gain?

> **Bottom line** — *Predictor-free reply block, trained* · kind `experiment` · verdict `confirmed`
> **Q:** Does a reply block with no learned predictor (planes at the enemy's actual hex once known) reproduce the predicted-reply gain over reach when trained?
> **A:** Yes on Preta / Hunchback Desert: zero-fill 78.4 / 70.7 % vs reach 67.8 / 58.7 and predicted reply 76.2 / 69.3, at about half pred's cost. Recommended as the default candidate in place of pred; breadth test next.

Date: 2026-12-08 · Status: **concluded 2026-12-09 — reproduces: both predictor-free arms reproduce the like-for-like
pred gain in both cells (R(kzero) 1.26 / 1.14, R(kstayflag) 0.77 / 1.06, every arm seed above every reach seed); fills
read as equal, `zero` preferred** (box, deploy `cdd8675`, queue `runs/queue__20261209_064926`, `99-known-reply.yaml`)
Git: megamek-gym branch `known-reply` off `pred-ablate-fix` (`c7c3304`, itself off `pred-ablate`, off master `7c00121`):
the config switch `known_reply_channels` (+ `known_reply_fill`, `known_reply_flag`), its tests, the arm configs, the
queue file and this entry; the agent only sized for the block's input channels (`spatial_agent_kwargs`, as for the
existing blocks), the training inspector taught the block's channel names; no change to the trainer, the reward, the
sim or any default. megamek unchanged.

## Question

BACKLOG row "Predictor-free reply block, trained" (merges "Known-only exchange block, trained",
[pred ablate](2026-12-07-pred-ablate.md), and "Pred column trained with no predictor",
[pred share](2026-12-07-pred-share.md)). The predicted-reply column beats the reach column by **+13.13 (Preta Desert)
and +15.38 (Hunchback Desert)** greedy win points ([round two](2026-12-06-oracle-gap-round-two.md)). Frozen, those pred
policies keep 0.86 / 0.89 of the gain with a predictor that reads nothing (pred share) and lean mostly on the half
of the block where the enemy's hex is already known (pred ablate). **Does a reply block with no learned predictor —
the enemy's hex from the rules and from play, its exchange planes from the sim's fire control (see "What the planes
read" below) — reproduce the pred column's gain over reach when a policy is trained with it?**

What it changes: if it does, the reach + reply recipe candidate needs no per-pairing predictor (~6 h a cell, and the
column's open user decision is about that predictor), the block's enemy hex is opponent-agnostic by construction (design rule:
the board, the units, the rules and what actually happened — the enemy's actual hex after it moved; its two
expected-damage planes carry the fire-control caveat below, as the pred block's do), and it trains at
well under the pred column's step cost. If it does not, the frozen-policy readings measured dependence, not value, and
the predicted half (the predictor's guess) does work during training.

**Why training and not a cheaper form:** the eval-only forms are spent. A frozen policy's dependence on an input is not
the input's value (pred ablate: the same flattening costs Preta Woodland's pred policies 17.8 points where the column
gains 2.4), and the known-only form has no eval counterpart (the nearest eval arm, all-zero, zeroes both halves and is
far out of distribution: −25.0 / −46.4). The predicted result is not "no change": the pre-registered prediction of pred
ablate's next step was ≥ 0.5 of the gain at 55 %.

## The block (`known_reply_channels`, `megamek_gym/sim/pred_reply.py` `compute_known_replies`)

Same position and width as the predicted-reply block (base | reach | block; `enemy_reach_channels` required, not with
`predicted_reply_channels` / `princess_reply_channels`), so the network and its input size are exactly the pred
arm's; only the block's content differs.

- **Known decisions** — the enemy has no move left before the firing phase (the RL unit moves second; or the enemy is
  immobile / has no legal move): the four planes (distance, LOS, expected damage enemy → RL and RL → enemy at the
  firing phase, `reply.reply_from_ghosts`) at the enemy's **actual** hex — the very entries the predicted-reply block
  writes there (tests: lockstep with the pred env, bit for bit). About half of all decisions (pred ablate: 0.50–0.53
  known).
- **Pending decisions** — the enemy moves after the RL unit. `known_reply_fill`:
  - `zero` — nothing (the block is all zero): **known-only**. The class is then visible in the block itself.
  - `stay` — the planes with the enemy ghosted at its **current** hex, facing, no movement: the exchange if it does not
    move. A rules fact (where it is now), no guess about the opponent's decision. Same as `predicted_reply_ablate`'s
    `stay` block (tests: lockstep, bit for bit).
- `known_reply_flag: true` — a fifth plane, 1.0 at every destination on known decisions, 0.0 on pending ones (the
  `conf` layout's width). The destination head is a 1×1 convolution over per-hex features and never sees the base
  feature `rl_moves_first` (`agent.SpatialHierarchicalAgent`), so with `stay` the planes would otherwise be actual or
  hypothetical with only an indirect spatial cue (the reach block's min range = max range on known decisions).

Design choices (the set kept small):

| Choice | Settings built | Queued | Why |
|---|---|---|---|
| Fill on pending decisions | `zero`, `stay` | both | `zero` is the cleanest test of "the known half carries it"; `stay` is the most informative predictor-free fill (a rules fact about the current position) — if the predicted half did work in training, a rules-only stand-in for it is the next thing to try, and it costs about the same to run (measured below) |
| Class plane | `known_reply_flag` on / off | on with `stay` only | with `zero` the block is its own flag (a constant-zero plane adds nothing); with `stay` the flag is the clean form. A `stay` arm without it would differ from `stay`+flag only by how directly the destination head sees a fact the reach block already carries — predicted "no change", so not queued (the switch exists for a later arm) |
| A "null" fill (enemy at a fixed hex of its reachable set, = `predicted_reply_channels` with pred share's null predictor) | not built | — | see "Arms left out" |

**Obs-LOS rule:** `obs_los_rule` is honoured exactly as in the predicted-reply block (tests on played and constructed
states); the arms leave it off, as every compared run did.

**What the planes read (caveat, 2026-12-08 review).** Distance, line of sight and the known / pending class are
rules facts. The two expected-damage planes (base+2 enemy → RL, base+3 RL → enemy) are not rules alone:
`reply.expected_damage` sums P(hit) × damage over the weapon set that `firing.best_firing_plan` picks — the sim's port of
Princess's fire control (Java `FireControl.determineBestFiringPlan`: heat tolerance, torso twist, which weapons fire).
That port is today also what fires the RL unit's own weapons (and the opponent's, the opponent being Princess), so both
planes estimate the fire the game will actually resolve; the predicted-reply block's expected-damage planes come from
the same function and carry the same dependence. What it means for the design rule (CLAUDE.md "Project Goal"): (1) once
firing control is the agent's (Future Goals item 2), the RL → enemy plane estimates the RL unit's fire with a plan that
no longer fires it — a proxy to replace (a rules-only bound such as every weapon in arc and range, or the agent's own
plan); (2) against an opponent other than Princess (scripted bots, self-play), the enemy → RL plane assumes she picks
that opponent's weapons — opponent-specific in the design rule's sense, though narrower than the reply oracle (how she
fires, not where she moves). Neither touches this experiment, in which Princess's fire control fires both units; the
arms, predictions and decision rule below are unchanged.

## Arms

Preta Desert and Hunchback Desert (Desert Mountain 2 mirrors), seeds 9401 / 9402, the recipe's 3M steps / cap 40, every
config = the cell's `sb1202` reach config (`configs/open_board_retrain_1202/<unit>_desert[_s9402].yaml`) with
`exp_name` changed and the arm's keys added (pinned by `tests/test_known_reply.py::test_queue_configs`); evals chained,
eval seeds 1 and 2, 1,000 deterministic games each (the queue default) — as the `sb1202` and file-97 evals, so cells
compare.

| Arm | exp_name | Keys added | Role |
|---|---|---|---|
| **reach-kr** | `cnn-mir-<cell>-desert-reach-kr1208` | — | like-for-like comparator: same deploy, seeded trainer (`sb1202` predates the seeding fix) |
| **kzero** | `…-kzero-kr1208` | `known_reply_channels: true`, `known_reply_fill: zero` | known-only block |
| **kstayflag** | `…-kstayflag-kr1208` | `… fill: stay`, `known_reply_flag: true` | known block + the enemy-stays planes, class plane |
| **pred-kr** | `…-pred-kr1208` | `predicted_reply_channels: runs/queue__20261206_150842/checkpoints/{41,47}_og6-<cell>-desert-auxc05.pt` + its sha256 | like-for-like target: the pred column on this deploy and trainer, **reusing round two's predictor file** (same sha256 as the og1206 pred runs; no 6 h predictor retrain) |

16 training runs + 32 chained evals. The pred arm is not asked for by the BACKLOG row; it is in the queue because the
old pred runs, like the old reach runs, trained before the seeding fix, and the gain to reproduce should be measured
on the same trainer and deploy as the arms that try to reproduce it. Its predictor path is the synced copy of round
two's queue dir; **check on dispatch that the file exists on the box** (`ls runs/queue__20261206_150842/checkpoints/`;
the env checks the sha256 at start, so a missing or changed file fails those four runs at once, not silently).

### Arms left out

- **Null-predictor block** (`predicted_reply_channels: runs/analysis/pred_share_1207/null_predictor.pt`): left out.
  In training it is an arbitrary-hex fill (the lowest-index hex of the enemy's reachable set, ghosted facing the
  candidate) with no rule or opponent meaning — it would only say whether a meaningless nonzero fill trains differently
  from `zero`; it costs the full pred step (an encoder forward per decision for a constant answer); and its file sits
  in the workstation's `runs/analysis/` (gitignored, synced box → workstation only), so it would need a copy pushed to
  the box. The pre-registered rule of pred ablate named it because it was the variant with an eval reading; for
  training, `stay` is the predictor-free fill with a meaning.
- **`stay` without the flag**: see the design table.

## Step cost (measured) and time estimate

Workstation, 2026-12-08, `known-reply` tree, compiled pathfinder (fingerprint `f57cc0dd3a1bc2bc`,
`MEGAMEK_EXPECT_COMPILED_PATHFIND=1`), CPU, `MEGAMEK_TORCH_THREADS=2`: short real `train_ppo.py` runs of each arm's
config with 7 envs (the workstation's 8-process budget; the box runs 38), 128 steps, 10 updates, one run at a time,
two repetitions interleaved; SPS = steps / (rollout + update time) over updates 2–10. Records:
`runs/analysis/known_reply_1208/sps/` (`sps.json`, per run stdout).

| Arm | Preta Desert SPS (rep 1 / 2) | ratio to reach | box run, est. | Hunchback Desert SPS (rep 1 / 2) | ratio to reach | box run, est. |
|---|---|---|---|---|---|---|
| reach | 405.2 / 385.8 | 1 | 3.66 h (`sb1202`, measured) | 364.9 / 353.7 | 1 | 3.18 h (`sb1202`, measured) |
| kzero | 262.7 / 278.1 | 0.68 | 5.35 h | 305.5 / 312.6 | 0.86 | 3.70 h |
| kstayflag | 249.7 / 250.4 | 0.63 | 5.79 h | 298.7 / 300.9 | 0.83 | 3.81 h |
| (stay, no flag; not queued) | 254.4 / 238.6 | 0.62 | — | 294.3 / 292.2 | 0.82 | — |
| pred (round-two predictor) | 228.4 / 233.7 | 0.58 | 6.27 h | 273.4 / 281.0 | 0.77 | 4.12 h |

The known block is not free: its cost is the expected exchange per destination (the fire-plan search behind
`reply.expected_damage`, ~half the pred step's extra cost on `zero`, where only known decisions compute it; the pending
decisions of `stay` add less, many destinations having no line of sight); the predictor's forward pass and the enemy
pathfinding it needs are the rest of the pred arm's extra cost.

The workstation's pred / reach time ratio matches the box's own on Preta (1.71 here against 1.72) and overstates it
on Hunchback (1.30 against 1.15) (round two: Preta pred 6.3 h vs `sb1202` reach 3.66 h,
ratio 1.72; Hunchback 3.4–4.0 h vs 3.1–3.3 h), so box run time ≈ the `sb1202` reach run time × (reach SPS / arm
SPS).

**Estimate:** 16 runs = **72 training lane-h + ~3 eval lane-h** (32 evals; box eval times of `sb1202` ~3 min and og1206
pred ~7 min each), **~9.6 h wall on 8 lanes** (greedy longest-first schedule of the per-run estimates above; ~11 h with
a 15 % margin), well inside the 8 lanes × 14 h budget. Measured: the workstation SPS and the box `sb1202` / og1206 run
times; assumed: that the box keeps the workstation's ratios when eight lanes share it (round two's Preta ratio did).

## Hypothesis and predictions

The pred policies were trained with a block whose known half is exact and whose predicted half is right ~55–60 % of
the time; frozen, they read the known half (exchange planes). The expected-exchange planes summarise weapon ranges,
arcs, heat and to-hit at every destination — what the reach layout leaves the network to learn from play. A policy
trained with the known half only should learn most of what the pred policy learned from the block, minus whatever the
predicted half taught during training (where to stand *before* the enemy moves — the decision where the reach policy
and the pred policy can differ most).

| Quantity | Prediction | Confidence |
|---|---|---|
| P = pred-kr − reach-kr ≥ 8 in both cells (the gain exists like for like) | yes | 80 % |
| R(kzero) = (kzero − reach-kr) / P | ≥ 0.75: 35 %, 0.35–0.75: 40 %, < 0.35: 25 % (central 0.6) | — |
| R(kstayflag) ≥ R(kzero) − 0.1 in both cells | yes | 60 % |
| reach-kr within ± 4 points of `sb1202` per cell | yes | 70 % |
| pred-kr within ± 4 points of og1206 per cell | yes | 70 % |

## Decision rule

Per run: both eval seeds pooled (2,000 games), greedy win %. Per cell and arm: mean of the two training seeds.
G(arm) = arm − reach-kr; P = pred-kr − reach-kr; R(arm) = G(arm) / P.

0. **Validity.** Every run completed (616 updates, 2,996,224 steps); the game-hash gate on the deploy head IDENTICAL
   on both references. **P ≥ 8** in a cell, else that cell's R is not read: the column's gain did not hold up like for
   like on the seeded trainer (itself the finding; G is then read in absolute points, and an arm "reproduces nothing"
   there if G ≤ 3).
1. **Per cell and known arm:**
   - **reproduces** — R ≥ 0.75 **and** both arm seeds above both reach-kr seeds;
   - **partial** — 0.35 ≤ R < 0.75, or R ≥ 0.75 without that seed separation;
   - **does not** — R < 0.35.
2. **Overall.** An arm that **reproduces in both cells** answers the question yes: the pred column's gain does not need
   a predictor; the arm becomes the candidate in place of `predicted_reply_channels` (a recipe change: the user's
   decision; the breadth question — the other cells of round two — is the follow-up). **Does not in both cells** (for
   both arms): the gain needs the predicted half during training; the frozen-policy readings were dependence. Anything
   else: partial, the R values reported per cell, the breadth follow-up waits.
3. **Which fill.** kstayflag and kzero differ if |Δ| ≥ 4 points in both cells in the same direction (the difference of
   two two-seed means has an SE of ~2–3 points); else they are read as equal and `zero` is preferred (simpler; the
   measured step costs are close).
4. **Always reported:** per run W / L / D and W − L; reach-kr against `sb1202` and pred-kr against og1206 (the shift from
   the seeding fix and the deploy); per arm the measured box SPS against the estimate above; every prediction scored.

## Confounds checked before the run

- **Sim:** the game-hash gate on the `known-reply` head is IDENTICAL to both references (the switch is off in every
  reference cell; `game_hashes.json` 296 games, `game_hashes_long.json` 64), which is the sim the `sb1202` and og1206
  runs trained on (pred ablate, "Non-observation explanations").
- **Trainer:** all four arms train in one queue on one deploy with the seeded trainer; the old reach and pred runs did
  not (seeding fix `bf262c5` / `d6801aa` not an ancestor of `609ff52` / `330b77e`), which is why reach and pred are
  re-run here rather than carried over.
- **Config:** each arm is the `sb1202` config with only `exp_name` and the arm's keys changed (test-pinned). Loaded
  as `MegaMekConfig`, reach-kr equals the `sb1202` runs' saved configs and pred-kr the og1206 pred runs' saved configs
  in every field but `exp_name` (and, for seed 9402, which of round two's two identical predictor copies is named:
  same sha256).
- **Budget / image / threads:** the queue's; the same for every arm.

## Runs

- **2026-12-09 06:49 UTC — dispatched.** Box deployed to master `cdd8675` (from `3a162de`, box idle after file 98
  drained); image rebuilt; game-hash gate in the image IDENTICAL on both references in both pathfinder forms
  (compiled, fingerprint `f57cc0dd3a1bc2bc`: 296 games / 37 cells, 64 games / 8 cells; `MEGAMEK_PURE_PYTHON_PATHFIND=1`:
  the same); daemon recreated. Predictor files on the box match the configs' sha256 (`41_og6-preta-desert-auxc05.pt`
  `b40e9632…`, `47_og6-hbk-desert-auxc05.pt` `28eb5b34…`). Queue dir `runs/queue__20261209_064926`, 16 runs + 32
  chained evals. First 8 lanes (Preta pred / kstayflag / kzero, Hunchback pred, both seeds) at update 11–12 after
  ~8 min: 122–139 SPS per lane (Preta pred 122–127, kstayflag 132–133, kzero 135–136, Hunchback pred 135–139), ETAs
  5.9–6.7 h; host load 66 on 32 threads.
- **2026-12-09 15:47 UTC — drained.** 48 / 48 entries `success` (16 training runs, 32 chained evals), wall 8.97 h
  (estimate ~9.6 h), 67.7 training + 2.2 eval lane-h (estimate 72 + 3). Synced to the workstation (`sync_runs.py pull`).

## Results

Run names `cnn-mir-<cell>-desert-<arm>-kr1208__<seed>__20261209_*`. Greedy, eval seeds 1 + 2 pooled (2,000 games per
run); cell mean = mean of the two training seeds.

### Eval soundness (checked before reading)

All 32 records: `summary.episodes` = 1,000 with 1,000 entries in the episode list, `deterministic: true`, checkpoint
`checkpoints/latest.pt` at update 616 / step 2,996,224 (= each run's final update; every run `completed`, one session,
616 updates, 2,996,224 steps), deploy-zone hash `ba2eda63870c` (= the runs' own and the `sb1202` / og1206 evals'),
no `--config`, no predictor override, no ablation key, megamek-gym `cdd8675` clean, compiled pathfinder (fingerprint
`f57cc0dd3a1bc2bc`). The short eval durations in the queue log (1.0–3.2 min) are the Hunchback and reach evals that ran
as the box emptied: queue `duration_seconds` scale with the arm's step cost and game length (Hunchback reach: 14.2
steps a game; Preta pred evals 8.8–9.6 min) and every log lists 1,000 episodes; none is short or empty.

### Per run

| Cell | Arm | seed 9401 W / L / D (W − L) | seed 9402 W / L / D (W − L) | mean W / L / D | mean W − L |
|---|---|---|---|---|---|
| Preta Desert | reach-kr | 64.65 / 17.65 / 17.70 (47.00) | 70.95 / 12.95 / 16.10 (58.00) | 67.80 / 15.30 / 16.90 | 52.50 |
| Preta Desert | pred-kr | 75.05 / 14.45 / 10.50 (60.60) | 77.40 / 11.95 / 10.65 (65.45) | 76.23 / 13.20 / 10.58 | 63.03 |
| Preta Desert | **kzero** | 77.50 / 14.30 / 8.20 (63.20) | 79.35 / 12.90 / 7.75 (66.45) | **78.43** / 13.60 / 7.98 | **64.83** |
| Preta Desert | kstayflag | 75.20 / 12.05 / 12.75 (63.15) | 73.45 / 15.50 / 11.05 (57.95) | 74.33 / 13.78 / 11.90 | 60.55 |
| Hunchback Desert | reach-kr | 61.90 / 21.25 / 16.85 (40.65) | 55.50 / 14.25 / 30.25 (41.25) | 58.70 / 17.75 / 23.55 | 40.95 |
| Hunchback Desert | pred-kr | 69.50 / 21.60 / 8.90 (47.90) | 69.05 / 22.40 / 8.55 (46.65) | 69.28 / 22.00 / 8.73 | 47.28 |
| Hunchback Desert | **kzero** | 73.05 / 19.10 / 7.85 (53.95) | 68.35 / 20.15 / 11.50 (48.20) | **70.70** / 19.63 / 9.68 | **51.08** |
| Hunchback Desert | kstayflag | 70.45 / 20.90 / 8.65 (49.55) | 69.30 / 21.55 / 9.15 (47.75) | 69.88 / 21.23 / 8.90 | 48.65 |

### Decision rule

- **Step 0 (validity): met.** Every run 616 updates / 2,996,224 steps; game-hash gate IDENTICAL on both references in
  both pathfinder forms on the deploy head (dispatch line). **P = 8.43 (Preta) / 10.58 (Hunchback) ≥ 8** in both
  cells (pred seeds 75.05 / 77.40 and 69.50 / 69.05, all above both reach seeds): R is read.
- **Step 1, per cell and arm:**

  | Cell | Arm | G | R = G / P | seeds above both reach seeds | verdict |
  |---|---|---|---|---|---|
  | Preta Desert | kzero | +10.63 | **1.26** | yes (77.50 / 79.35 > 70.95) | **reproduces** |
  | Preta Desert | kstayflag | +6.53 | **0.77** | yes (75.20 / 73.45 > 70.95) | **reproduces** (by 0.02) |
  | Hunchback Desert | kzero | +12.00 | **1.13** | yes (73.05 / 68.35 > 61.90) | **reproduces** |
  | Hunchback Desert | kstayflag | +11.18 | **1.06** | yes (70.45 / 69.30 > 61.90) | **reproduces** |

- **Step 2 (overall): both arms reproduce in both cells — the question is answered yes.** The pred column's gain over
  reach on these two cells does not need a predictor; a known-reply arm becomes the candidate in place of
  `predicted_reply_channels` (a recipe change: the user's decision), and the breadth question is the follow-up.
- **Step 3 (which fill): equal, `zero` preferred.** kstayflag − kzero = −4.10 (Preta) / −0.83 (Hunchback): ≥ 4 in one
  cell only, so not a difference by the rule. (Direction: `stay` is never better; on Preta it is the one arm whose
  seeds overlap pred's.)
- **Step 4:** reach-kr − `sb1202` = +3.78 (Preta: 67.80 vs 64.03) / +2.05 (Hunchback: 58.70 vs 56.65); pred-kr −
  og1206 = −0.93 (76.23 vs 77.15) / −2.75 (69.28 vs 72.03). So the like-for-like gain P (8.4 / 10.6) is smaller than
  round two's +13.1 / +15.4: reach rose (seeded trainer, deploy; the Preta reach seeds are 6.3 apart, the larger spread
  of the file) and pred fell slightly. Box SPS against the estimate: "Cost" below.

kzero against pred directly: +2.20 (Preta) / +1.43 (Hunchback) win points, +1.80 / +3.80 W − L; on Hunchback the pred
arm's gain is draws into wins *and* losses (L 17.75 → 22.00, W − L only +6.3 over reach), kzero's converts more of the
draws into wins (L 19.63, W − L +10.1). Every known arm's draw share falls to 8–12 % from reach's 16.9 / 23.6 % — the
Desert standoff draws the pred / oracle columns converted in round two; the entry asked for no further standoff
reading.

### Predictions scored

| Quantity | Prediction (confidence) | Measured | Scored |
|---|---|---|---|
| P ≥ 8 in both cells | yes (80 %) | 8.43 / 10.58 | right (Preta by 0.4) |
| R(kzero) | central 0.6; ≥ 0.75 at 35 % | 1.26 / 1.14 | wrong central; the 35 % bucket |
| R(kstayflag) ≥ R(kzero) − 0.1 in both cells | yes (60 %) | Preta 0.77 vs 1.16 (no), Hunchback 1.06 vs 1.04 (yes) | wrong |
| reach-kr within ± 4 of `sb1202` | yes (70 %) | +3.78 / +2.05 | right (Preta near the edge) |
| pred-kr within ± 4 of og1206 | yes (70 %) | −0.93 / −2.75 | right |

The hypothesis's "minus whatever the predicted half taught during training" was wrong in sign as much as in size: the
predicted half taught nothing measurable here, and kzero sits at or above pred in both cells (not separated from pred:
two seeds each, differences 1.4–2.2).

### Cost (box, `progress.elapsed_seconds`, h per run; s1 / s2)

| Cell | reach-kr | kzero | kstayflag | pred-kr | estimate kzero / kstayflag / pred | ratio to reach (kzero / kstayflag / pred) |
|---|---|---|---|---|---|---|
| Preta Desert | 3.20 / 3.22 (SPS 259 / 258) | 5.25 / 5.18 (158 / 160) | 5.13 / 5.19 (162 / 160) | 5.48 / 5.55 (151 / 150) | 5.35 / 5.79 / 6.27 | 1.62 / 1.61 / 1.72 |
| Hunchback Desert | 3.16 / 2.93 (263 / 284) | 3.37 / 3.34 (247 / 249) | 3.56 / 3.46 (233 / 240) | 4.85 / 4.84 (171 / 171) | 3.70 / 3.81 / 4.12 | 1.10 / 1.15 / 1.59 |

Load: the Preta pred / kzero / kstayflag and Hunchback pred runs filled the first wave (8.0 / 7.9 concurrent runs on
average over their windows); the Hunchback known arms and both reach arms the second (7.3–7.7, the box emptying at the
end), so the reach and Hunchback known runs had a slightly lighter box. Against `sb1202` reach (3.25 / 3.11 h, a full
box of reach runs) the Hunchback pred ratio is still 1.5×. **Item 4 (Hunchback pred SPS):** on a full box the
Hunchback pred arm runs 4.85 h, 1.5–1.6× reach — round two's 1.2× (3.37–3.96 h) was the emptying box, as that entry
said, and the workstation's 1.30 understates the box ratio; the known arms on Hunchback cost 1.10–1.15×, as the
workstation predicted (1.16–1.20). Per cell, the two-seed column: reach 6.4 / 6.1 h; kzero 10.4 / 6.7 h; pred 11.0 /
9.7 h **plus** a predictor (5.3 / 5.9 h, round two) = 16.3 / 15.6 h. kzero costs 0.64 / 0.43 of the pred column with
its predictor, 1.6 / 1.1× reach.

## Conclusion

**A reply block without any learned predictor reproduces the predicted-reply column's gain when a policy is trained
with it.** On Preta and Hunchback Desert the known-only block (`known_reply_channels`, `known_reply_fill: zero`: the
exchange planes at the enemy's actual hex when it has already moved or cannot move, nothing otherwise) wins 78.4 /
70.7 % against reach 67.8 / 58.7 and pred 76.2 / 69.3 on the same deploy and seeded trainer: R = 1.26 / 1.14 of the
like-for-like pred gain, every seed apart from reach, and at or above the pred column in both cells. The `stay` fill
with the class plane does no better (74.3 / 69.9; equal by the rule, worse on Preta by 4.1). The frozen-policy readings
(pred share, pred ablate) pointed the right way: the pred policies' gain was in the known half, and the predicted half
did no measurable work in training.

**Beside [oracle ablate](2026-12-09-oracle-ablate.md).** Its existence bound for a predictor-free block (frozen oracle
policies fed the `kzero` / `kstayflag` inputs: 71.5 / 65.4) is beaten by 6.9 / 5.4 points: training with the block
does what feeding a frozen exact-reply policy cannot. Against the carried-over columns (older deploys `609ff52` /
`330b77e`, trainer before the seeding fix): kzero 78.4 / 70.7 vs pred 77.2 / 72.0 and oracle 80.0 / 77.3 (never re-run
on `cdd8675`). Within this file pred and kzero are the like-for-like pair; the remaining distance to the oracle column
(~1.6 Preta / ~6.6 Hunchback against a cross-deploy number) is roughly the size oracle ablate measured for the
oracle policies' pending-half dependence (4.7 / 9.3), i.e. the reply information on moves-first decisions that neither
the predictor nor the known block supplies. That gap is measured only across deploys.

**For the open default decision ("predicted reply / known reply as the default", the user's):** the per-pairing
predictor is no longer needed for the gain on these two cells; kzero matches or exceeds pred at 0.4–0.6 of its column
cost (no 5–6 h predictor, 1.1–1.6× reach per run against 1.6–1.7×), and its enemy hex is a rules fact (opponent-
agnostic by construction). Its two expected-damage planes keep the fire-control caveat above (Princess's fire-control
port; a proxy to replace once firing control is the agent's). **Recommendation:** replace `predicted_reply_channels`
by `known_reply_channels` (fill `zero`) as the candidate, and decide the default after the breadth arm (below) shows
it does not hurt on cells where pred gained little — measured here only on the two cells with the largest pred gains.
No default, recipe or BASELINES column changed.

**Measured vs carried over.** Measured here: every reach-kr / pred-kr / kzero / kstayflag number, P, R, the box
times. Carried over: `sb1202` and og1206 per-cell means (stored records re-read, same zone hash), the oracle column
(80.0 / 77.3, og1206 on `330b77e`), the oracle-ablate bound (71.5 / 65.4), the predictor training times (round two).

## Next steps (proposed, not started)

1. **Known-reply breadth** (box): kzero vs reach-kr on the other round-two / gap-probe cells (Trebuchet Desert,
   Jenner Desert, Jenner / Preta / Hunchback Woodland, UrbanMech Desert), 2 seeds, same seeded trainer — does the
   predictor-free block keep pred's "never worse than reach" and its gains where pred gained? 6 cells × {kzero,
   reach-kr} × 2 seeds = 24 runs, ~90–110 lane-h, ~12–14 h wall on 8 lanes (the old pred / reach columns read across
   deploys, as here). Decides the default question.
2. **Oracle on this deploy** (box, cheap add to 1): reachreply arms of Preta / Hunchback Desert on the seeded trainer,
   to size the kzero → oracle gap like for like (4 runs; oracle runs are 2–5× reach).
3. The BACKLOG row "Oracle policies with the learned predictor's hex" was conditional on the known arms landing below
   pred: they did not, so it is deprioritised (kept proposed).
