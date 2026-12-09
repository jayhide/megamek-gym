# Predictor-free reply block, trained: does a known-hex block reproduce the pred column's gain?

Date: 2026-12-08 · Status: **running — dispatched 2026-12-09 06:49 UTC on the box (deploy `cdd8675`), queue
`runs/queue__20261209_064926` (`99-known-reply.yaml`, from `configs/queue_known_reply_1208.yaml`)**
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
