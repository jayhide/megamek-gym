# Predictor accuracy: what it is worth and how much is available (Preta vs Hunchback, Woodland)

> **Bottom line** — *Predictor accuracy: worth and ceiling* · kind `diagnostic` · verdict `rejected`
> **Q:** What is a more accurate reply predictor worth to the predicted-reply policies, and how accurate can it be made?
> **A:** About 1.1 win points per 10 accuracy points, linear. Fine-tuning reached 0.81 accuracy, worth +0.7 against a +1.5 bar, and scored 49.4 vs 50.0 under frozen policies. Predictor line closed without training.

Date: 2026-11-20 · Status: concluded (2026-11-21)
Git: megamek-gym `86a8442` (arm a), `e5bae97` (arm c), megamek `840699c` (no Java changes)

**Note (2026-11-25) — numbers superseded, not re-measured:** the sim these runs used gave the Preta half its heat capacity (11 instead of the 22 its double heat sinks have in MegaMek, so it fired one PPC per round instead of two) and never spent the Hunchback's AC/20 ammunition. The predicted-reply policies dosed here win 82.0 % on the corrected sim (50.0 here) and sit 4.5 below the oracle policies; the accuracy dose was not repeated there. See [the heat-capacity entry](2026-11-24-preta-double-heat-sinks.md); results below are left as measured.

## Hypothesis

The predicted-reply channels sit at 50.0 ± 1.2 greedy; given Princess's true hex on every decision
the same frozen policies reach 53.0 ± 2.2 ([oracle ghost entry](2026-11-20-oracle-ghost-facing.md)).
The frozen predictor is right on ~70 % of chosen destinations. Two things are unknown and both
gate the self-consistent / joint predictor row (the only training experiment left on this line):

- **(a) Worth** — is the +3.0 linear in predictor accuracy, or concentrated (a few decisions per
  game carry it, or several corrections must coincide)?
- **(b) Availability** — can an `EnemyHexHead`-style predictor be made materially more accurate
  than 0.70 at all? Princess is deterministic, so 1.0 is attainable in principle; the question is
  what a learned model reaches from the observation.

Neither needs policy training.

**Arm (a), box, eval-only: dose-response.** The three `cnn-preta-hb-pred__950{1,2,3}` checkpoints
with `predicted_reply_correct_prob` p = 0.33 and 0.67: per decision, with probability p the block
is the oracle-hex block (Princess's hex, the same ghosted facing / movement), otherwise the
predictor's. The endpoints p = 0 (50.0) and p = 1 (53.0) are measured. The dose is per decision,
not per candidate hex: a better predictor is assumed to fix whole situations. Effective accuracy
is recorded by `eval.py` (`summary.pred_reply_acc`) rather than assumed.

**Arm (b), workstation, offline: accuracy ceiling.** States from the three pred policies' own
play (obs, chosen destination and facing, the enemy's actual firing-phase hex), split by game.
Held-out top-1 of: the frozen predictor as is; the predictor fine-tuned on these states
(supervised only); the same architecture fitted from scratch; and a head that also sees the RL
unit's chosen facing. A learning curve over data size says whether the fit is data-limited.

**Prediction.** (a) roughly linear: 51.0 at p = 0.33 and 52.0 at p = 0.67 (about 1 win point per
10 accuracy points for a frozen policy). (b) fine-tuning on the policies' own states recovers the
~0.03 lost to state drift and the facing input adds a little more: best variant 0.76 ± 0.03.
If both hold, a realistic predictor improvement (+5 to +8 accuracy points) is worth under one
win point to a frozen policy, and the predictor line ends at the predicted-reply channels as they
are.

**Decision rule.**

1. (b) is the gate. Best held-out top-1 **≤ 0.73** → the predictor line is finished at 50.0; the
   self-consistent predictor row is closed without training, next lever is the privileged critic,
   then firing control. **≥ 0.77** → go to 2. In between → inconclusive, go to 2 with the measured
   number.
2. Read the win rate at (b)'s accuracy off the (a) curve (linear interpolation between the four
   measured doses, on measured accuracy). **≥ +1.5 over 50.0** → the self-consistent predictor row
   is worth its training (it must retrain the policy; the frozen number is a lower bound).
   **< +1.5** → not queued; record the accuracy that would be needed.
3. (a) shape, for the record: linear if both interior doses are within 1.0 of the chord (about
   1.5 SE of a 6,000-game mean); otherwise report concave (most of the gain at 0.80) or convex.
   A concave curve is the one outcome of (a) that could reopen the row at a modest (b).
4. Controls: each checkpoint at eval seed 1 with no `--config` must reproduce its 2026-11-11
   record (50.5 / 51.5 / 50.3) and supplies the p = 0 accuracy under greedy play.

(a) is a confirmation of the linear reading unless it comes out concave; (b) is the decisive arm.
`predicted_reply_correct_prob` reads Princess's reply and is an eval diagnostic only; what it
sizes is the opponent-agnostic predictor.

## Setup

- Code: `predicted_reply_correct_prob` (`megamek_gym/config.py`, `megamek_gym/sim/env.py`; own RNG
  seeded at reset, the game's dice stream is not consumed), `eval.py` records
  `summary.pred_reply_acc` / `pred_reply_valid`; tests `tests/test_pred_reply.py::TestCorrectProb`
  (p = 1 equals the oracle-hex env observation for observation; p = 0.5 lands between, reproducibly).
- Configs: `configs/predictor_accuracy/pred_correct033_eval.yaml`, `pred_correct067_eval.yaml`
  (the pred config + the flag; `cover_requires_los: false`, the reward the checkpoints trained with).
- Queue: `configs/queue_predictor_accuracy.yaml` — 15 `kind: eval` entries (12 dose, 3 controls),
  1,000 deterministic episodes each, eval seeds 1 and 2. No training.
- Baselines: argmax `cnn-preta-hb-pred__950{1,2,3}` 50.0 ± 1.2 (50.5 / 48.8 · 51.5 / 50.9 ·
  50.3 / 48.3); oracle hex on the same checkpoints 53.0 ± 2.2 (53.7 / 56.6 · 51.2 / 53.6 ·
  50.4 / 52.2); ceiling 56.1 ± 1.2.
- Arm (b) tool: `tools/analysis/enemy_head_ceiling.py` (`collect` / `fit`, `--save` writes the
  fitted predictor as a checkpoint), tests `tests/test_enemy_head_ceiling.py`; data and fits under
  `runs/analysis/enemy_head_ceiling/` (not checked in; regenerate with the commands in the tool's
  docstring, seed bases 100000 / 200000 sampled, 500000 greedy).
- Local smoke: 30 episodes of p = 0.67 on the seed-9501 checkpoint ran clean (15 / 2 / 13,
  measured accuracy 0.937 over 475 moves-first decisions).

## Runs

Launched 2026-11-20 20:25 UTC on the box as inbox file `99-predictor-accuracy.yaml`
(queue `queue__20261120_202535`, 8 lanes, 15 evals; the six p = 0.33 evals and the two p = 0.67
evals of seed 9501 started at once).

- 2026-11-20 22:18–22:35 UTC: the six p = 0.33 evals and seed 9501's two p = 0.67 evals finished
  (about 2 h 07 each with 8 lanes busy).
- 2026-11-21 00:00–00:13 UTC: the remaining four p = 0.67 evals and the three controls finished
  (about 1 h 38 each). Queue done, 15 / 15 succeeded, inbox file moved to `done/`.
- 2026-11-21 00:19 UTC: code `e5bae97` pushed to the box, queue container restarted, arm (c)
  dispatched as `99b-predictor-ft.yaml` (queue `queue__20261121_001951`, 6 evals, all six lanes
  started at once).
- 2026-11-21 02:09 UTC: the six arm (c) evals finished (1 h 49 each). Queue done, 6 / 6 succeeded,
  inbox file moved to `done/`. Box idle.

## Results

### (b) Offline accuracy ceiling (workstation, 2026-11-20)

`tools/analysis/enemy_head_ceiling.py`: sampled play of the three pred checkpoints (the training
distribution), one sample per RL-moves-first decision the env could score, split 70 / 15 / 15 by
game; epoch chosen on val, reported on test and on a separate greedy-play set (900 games, 14,569
decisions). 20 epochs, Adam 1e-3 with warm-up and cosine decay. The frozen probe reproduces the
env's online diagnostic exactly (0.7025 vs 0.7027 on test, 0.7331 vs 0.7332 greedy).

First pass, 3,600 games / 60,085 decisions (42,115 train):

| Variant | Test top-1 (sampled) | Greedy set top-1 |
|---|---|---|
| frozen predictor (`auxc05__9503`) | 0.701 | 0.733 |
| fine-tuned on these states | 0.726 | 0.768 |
| fine-tuned + chosen facing | 0.724 | 0.767 |
| from scratch | 0.627 | 0.654 |
| from scratch + chosen facing | 0.631 | 0.666 |

The facing input adds nothing in either form. The learning curve was still rising (0.693 / 0.704 /
0.726 at 25 / 50 / 100 % of the training games, train accuracy 0.777), so the gate was not applied
to this pass and the collection was tripled (10,800 fresh games, 180,159 decisions, 126,027 train):

| Fine-tune, training decisions | Test top-1 (sampled) | Greedy set top-1 |
|---|---|---|
| 0 (frozen) | 0.703 | 0.733 |
| 13,718 | 0.706 | 0.735 |
| 41,384 | 0.730 | 0.764 |
| 84,176 | 0.751 | 0.791 |
| 126,027 | **0.769** | **0.807** |

About +0.02 per 42k decisions with no sign of flattening (train 0.803 at the largest size). For
scale, a 3M-step training run sees roughly ten times that many valid decisions. **Gate: 0.769 on
sampled play / 0.807 on greedy play against a 0.77 bar — met, and a lower bound on what is
available** (the prediction was 0.76 ± 0.03, facing as the contributor; the number is right and
the mechanism wrong: it is data on the policy's own states, not the facing).

### (a) Dose-response (box, 2026-11-20 / 21)

Greedy win %, 1,000 episodes per cell, eval seed 1 / seed 2; accuracy is the measured
`summary.pred_reply_acc` (about 16,300 scored decisions per eval).

| Dose p | Seed 9501 | Seed 9502 | Seed 9503 | Mean | Measured accuracy |
|---|---|---|---|---|---|
| 0 (predictor; 2026-11-11 record) | 50.5 / 48.8 | 51.5 / 50.9 | 50.3 / 48.3 | 50.0 | 0.727 (controls) |
| 0.33 | 52.0 / 51.9 | 48.5 / 51.0 | 49.4 / 51.9 | **50.8** | 0.822 |
| 0.67 | 51.0 / 52.1 | 48.8 / 56.2 | 51.0 / 54.0 | **52.2** | 0.913 |
| 1 (oracle hex; 2026-11-20 record) | 53.7 / 56.6 | 51.2 / 53.6 | 50.4 / 52.2 | 53.0 | 1.0 |

- **Controls (rule 4):** 50.5 / 51.5 / 50.3 at eval seed 1 — each checkpoint reproduces its
  2026-11-11 record exactly. Accuracy under greedy play 0.730 / 0.732 / 0.719.
- **Shape (rule 3): linear.** The chord predicts 51.0 and 52.0; measured 50.8 and 52.2, both
  within 0.2 (bar 1.0). About 1.1 win points per 10 accuracy points across the whole range; no
  sign that the gain is concentrated at either end. Single cells spread 48.5 to 56.2 at a fixed
  dose (seed 9502 at p = 0.67 is 48.8 on one eval seed and 56.2 on the other), so only the
  6,000-game means carry the shape.
- **Rule 2:** at the fine-tuned predictor's greedy accuracy (0.807) the curve reads 50.7, i.e.
  **+0.7 against a +1.5 bar** — not met. +1.5 needs accuracy of about 0.87 under greedy play.

### (c) Added arm: the fine-tuned predictor under the frozen policies (box, eval-only)

Added 2026-11-20 after (b), before any of its results: the fine-tuned predictor was saved as a
checkpoint (`runs/analysis/enemy_head_ceiling/predictor_ft/latest.pt`, 0.769 / 0.807) and is
swapped in as `predicted_reply_channels` under the three frozen pred policies — the opponent-agnostic
block with a better predictor, no oracle. `configs/queue_predictor_ft.yaml`, 6 evals. Local smoke
(60 greedy episodes each): online accuracy 0.804 (seed 9501) and 0.786 (seed 9503) against 0.733,
so the offline number holds under the policies it is fed back to.

Prediction, on the linear reading of (a): +7 accuracy points of the 27 between the predictor and
the oracle hex ≈ +0.8 win points, i.e. 50.8 — inside the noise of a 6,000-game mean (SE ≈ 0.65).
So this arm is a confirmation unless (a) is concave. Rule: **≥ 51.5 with at least two checkpoints
above their baseline** → a frozen policy already cashes a realistic predictor gain, the
self-consistent predictor row is worth its training; **< 51.5** → consistent with linear; the row
is decided by rule 2 on the (a) curve at accuracy 0.81.

Result (2026-11-21), greedy win %, eval seed 1 / seed 2, against the same checkpoint with the
original predictor:

| Checkpoint | Original predictor (acc 0.727) | Fine-tuned predictor | Online accuracy |
|---|---|---|---|
| seed 9501 | 50.5 / 48.8 | 48.6 / 50.7 | 0.804 |
| seed 9502 | 51.5 / 50.9 | 49.6 / 51.1 | 0.802 |
| seed 9503 | 50.3 / 48.3 | 46.8 / 49.5 | 0.800 |
| mean | 50.0 | **49.4** | 0.802 |

The predictor is 7.5 accuracy points better under all three policies, as measured offline, and
the win rate does not move: 49.4 against 50.0 (−0.6), no checkpoint above its baseline (0.0 /
−0.9 / −1.2). All three eval-seed-1 cells are down and all three seed-2 cells up, which is the
size of the eval-seed noise, not an effect. Rule: < 51.5, so the row is decided by rule 2. The
linear reading predicted 50.7; 49.4 is 1.3 below it, about 1.5 SE of a difference of two
6,000-game means — not distinguishable from the prediction, and not distinguishable from zero.

## Conclusion

**The predictor line ends at the predicted-reply channels as they are (50.0); the self-consistent
predictor row is closed without training.**

- **Worth (a): linear, confirmed as predicted.** 50.0 / 50.8 / 52.2 / 53.0 at measured accuracy
  0.73 / 0.82 / 0.91 / 1.0: about 1.1 win points per 10 accuracy points for a frozen policy, no
  concentration at either end. Controls reproduce their records exactly.
- **Availability (b): better than predicted in mechanism, as predicted in size.** Fine-tuning on
  the policies' own decisions reaches 0.769 held-out (0.807 under greedy play) from 0.70 / 0.73 and
  is still data-limited. The chosen facing adds nothing; from scratch is worse (0.63). The gate
  (≥ 0.77) is met.
- **Rule 2: not met.** The realistic gain, +7.5 accuracy points, reads +0.7 win points on the
  curve against a +1.5 bar. +1.5 needs about 0.87 under greedy play, a further 6 points beyond a
  fit that gained 2 points per 42k decisions at its last step.
- **Arm (c) agrees.** The better predictor actually swapped in gives 49.4, no gain on any
  checkpoint.

What this rules out: that a few badly mispredicted decisions per game carry the oracle-hex gain
(they would have made the curve concave), and that the predictor's 0.03 state drift was costing
the pred policies anything measurable. What it does not measure: a policy *retrained* on the better
predictor. The frozen numbers are lower bounds; scaling the retrained ceiling the same way
(oracle 56.1 against pred 50.0, 7.5 of 27 accuracy points) gives at most about +1.7, before the
≤ 2.1 the ghosted facing costs. That is a 3-seed, ~6 h training experiment whose predicted result
is inside the seed spread (± 1.2), so it is not queued.

`predicted_reply_correct_prob` stays an eval-only diagnostic (it reads Princess's reply).
`tools/analysis/enemy_head_ceiling.py` stays as the offline way to size or refit a predictor.

## Next steps

1. **Privileged critic** (existing backlog row; now first on the Preta line). The actor keeps the
   opponent-agnostic observation, the value head also sees `princess_reply_channels` during
   training and is discarded afterwards. Question: is part of the 50.0 → 56.1 gap a value-estimation
   problem rather than an actor-information problem? Cheapest decisive arm: 3 seeds on the pred
   recipe against 50.0 ± 1.2, bar +2.5. Needs a split observation path in `agent.py`. It is a
   training experiment with an open prediction (the BC and critic-probe entries argue against, the
   oracle's value-loss drop argues for), so it is a real experiment rather than a confirmation.
2. **Firing control** (Future Goal 4). The Preta matchup still draws ~40 % of greedy games under
   every observation tried, including the oracle; the remaining headroom is damage rate. Largest
   item, user-scoped.
3. **Predictor data scaling (offline, low priority).** Does the fine-tune reach 0.87 greedy with
   3–4× the data (≈ 500k decisions, workstation, no training of a policy)? Predicted: no, about
   0.83–0.84 on a flattening curve. Only worth running if a later result makes +1.5 on this
   matchup worth chasing; recorded so the number that would reopen the row is known.
