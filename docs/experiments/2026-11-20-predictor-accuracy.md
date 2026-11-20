# Predictor accuracy: what it is worth and how much is available (Preta vs Hunchback, Woodland)

Date: 2026-11-20 · Status: in-progress
Git: megamek-gym `86a8442`, megamek `840699c` (no Java changes)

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
- Local smoke: 30 episodes of p = 0.67 on the seed-9501 checkpoint ran clean (15 / 2 / 13,
  measured accuracy 0.937 over 475 moves-first decisions).

## Runs

Launched 2026-11-20 20:25 UTC on the box as inbox file `99-predictor-accuracy.yaml`
(queue `queue__20261120_202535`, 8 lanes, 15 evals; the six p = 0.33 evals and the two p = 0.67
evals of seed 9501 started at once).

## Results

## Conclusion

## Next steps
