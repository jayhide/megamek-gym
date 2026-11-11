# Predicted-reply channels on Preta vs Hunchback (Woodland)

Date: 2026-11-11 · Status: in-progress
Git: megamek-gym `<pending>`, megamek `840699c` (no Java changes)

## Hypothesis

The reply oracle is worth +15.8 greedy points on Preta vs Hunchback
([2026-11-09](2026-11-09-reply-woodland.md)); the rules-derived reach
channels recover 23% of it ([2026-11-10](2026-11-10-enemy-reach-channels.md));
a supervised head that learns the Hunchback's reply well (top-1 0.70–0.74 over
~27 legal hexes) recovers none of it when used only to shape the encoder
([2026-11-10](2026-11-10-aux-enemy-head.md)). The reading of that last result:
the oracle's value is the *consequence* of the reply at each candidate hex —
distance, LOS, expected exchange at the firing phase, as four input planes the
destination head reads linearly — and turning a predicted hex into that
consequence is the step the policy cannot take from the RL signal alone.

This experiment takes the step for it. **`predicted_reply_channels`**
(`megamek_gym/sim/pred_reply.py`) computes the reply block's four planes at
the enemy hex a *learned* predictor names per candidate destination:

- *Predictor.* The frozen encoder + `EnemyHexHead` of the aux run
  `cnn-preta-hb-auxc05__9503` (coef 0.5, seed 9503, the most accurate of the
  six: final `aux_acc` 0.74, loss 0.78 vs 3.3 uniform). Its input is the
  reach-on observation, which is exactly the new observation's prefix (the
  predicted-reply block is appended last), so no second observation is built.
  The predictor is a checkpoint path: against another opponent, or a
  self-play copy, one retrains it and nothing else changes — the feature is
  opponent-agnostic by construction, unlike the oracle.
- *Per observation* (moves-first rounds): one encoder pass, one batched head
  pass over every candidate destination (`predict_enemy_hex`), the
  candidate's own hex masked out (stacking), argmax over the enemy's reach
  mask. The enemy is ghosted at that hex (facing toward the candidate,
  movement state of its cheapest legal move there) and the planes are
  computed by the oracle's own `reply_from_ghosts`: distance / 20, LOS,
  expected damage enemy → RL / 20, RL → enemy / 20. Moves-second rounds (the
  enemy has moved) get the oracle's moves-second block, i.e. the known hex.
- *Diagnostic.* The env reports whether the predicted hex for the
  destination the agent then chose was the enemy's actual hex
  (`info["pred_reply_hit"]` / `pred_reply_valid`), logged as
  `charts/pred_reply_acc`: the predictor's accuracy under the *trained*
  policy's state distribution, which drifts from the aux policy's it was
  fitted on. The smoke run starts at 0.48–0.62 under a near-random policy.
- *Cost.* ~1.2 ms predictor + ~2.4 ms ghosts / expected exchange per
  moves-first observation, ~1.4× env step time (the oracle's reply block
  costs ~2–4× — the `select_move` calls it skips). The aux head's valid-only
  cost fix (`aux_valid` in `get_action_and_value`) is in the same commit but
  unused here: the policy under test trains no head of its own
  (`aux_enemy_coef: 0`).

**Ceiling arm.** The reply-on ceiling (54.8) was measured *without* the
reach channels. To judge the learned source against the oracle on the same
40-channel layout, three `reach + princess_reply_channels` runs
(`cnn-preta-hb-reachreply`) run in the same queue: identical inputs except
that the four planes come from Princess's actual reply instead of the
predictor. The difference between the two arms is then purely "oracle hex vs
predicted hex (plus the ghost's facing / movement guess)".

Expectations, judged on 2,000 seeded greedy episodes per checkpoint
(`eval.py --deterministic`, seeds 1 and 2, `latest.pt` = update 616):

1. **Pred arm vs reach-on (42.7 ± 1.2).** The question is what share of the
   oracle's gain a learned consequence feature recovers. The predictor is
   right ~70% of the time on the aux policy's states; when it is wrong the
   planes are wrong in the way the robustness probe
   ([2026-11-10](2026-11-10-reply-robustness.md)) found costly for an oracle
   reader. Pre-registered bar: **≥ half of the ceiling arm's gain over
   reach-on, every pred seed above every reach seed (min 41.4)** → the
   feature becomes the default candidate (it is generalizable) and the next
   step is training the predictor jointly / on-policy. A null (≤ 44) says a
   70%-accurate argmax is not enough and the planes must carry the
   distribution (expectation over the head's softmax, or a confidence plane).
2. **Ceiling arm vs reply-on (54.8 ± 1.2).** Expected ≈ 54.8 (reach adds
   little on top of the oracle); it fixes the denominator for (1).
3. **`charts/pred_reply_acc`** over training: if it stays far below 0.74 the
   predictor's frozen state distribution is the limiting factor and a
   joint-training arm comes next regardless of (1).
4. **W/L/D signature.** The oracle converts draws (51 → 37) and shortens
   games (34 → 32.5 rounds); the same signature in the pred arm says the
   mechanism is the same.

## Setup

- Configs: `configs/pred_preta_s{1,2,3}.yaml` (`enemy_reach_channels: true`,
  `predicted_reply_channels: runs/cnn-preta-hb-auxc05__9503__20261110_182605/checkpoints/latest.pt`,
  `aux_enemy_coef: 0`, seeds 9501–9503) and `configs/reachreply_preta_s{1,2,3}.yaml`
  (`enemy_reach_channels: true`, `princess_reply_channels: true`, same seeds):
  both are the 2026-11-10 reach-on configs plus the one flag. 616 updates
  of 38 envs × 128 steps (3M steps), `gamma 0.9`, `vf_coef 0.25`,
  `ent_coef 0.05`, expected-damage reward, 40-round cap.
- Queue: `configs/queue_pred_reply.yaml`, run on the box through the inbox
  (8 lanes: 6 training runs + 2 lanes for the chained evals; reply runs
  listed first). Each run carries two dependent evals
  (`eval.py --deterministic --num-episodes 1000`, seeds 1 and 2).
- Baselines (no new controls): reach on = `cnn-preta-hb-reach__950{1,2,3}`
  (42.7 ± 1.2, update 600); off = `cnn-preta-hb-woodland__950{1,2,3}`
  (39.0 ± 3.1) and `cnn-preta-hb-off__9501` (40.2); reply on (no reach) =
  `cnn-preta-hb-reply__950{1,2,3}` (54.8 ± 1.2, update 600); aux coef 0.1 =
  42.2 ± 0.5, coef 0.5 = 38.0 ± 0.7 (update 616).
- Tests: `tests/test_pred_reply.py` (config validation; layout; the
  predictor's checkpoint checks; the block is nonzero exactly on reachable
  hexes, its distance / LOS planes match the predicted hex, which lies in the
  reach mask and never on the candidate; a perfect predictor reproduces the
  oracle's distance / LOS planes; moves-second rounds reproduce the oracle's
  moves-second block; the observation prefix equals the reach-on
  observation of the same game; `pred_reply_hit` / `pred_reply_valid`
  semantics; `encode_game` parity; batched head = per-row head; valid-only
  aux path = full path on valid rows; trainer info helper; checkpoint load).
  Smoke: 23-update local run, `charts/pred_reply_acc` 0.48 → 0.62, SPS
  ramp normal.

## Runs

Launched 2026-11-11 03:37 UTC on the box as inbox file `70-pred-reply.yaml`
(queue `runs/queue__20261111_033711`, 8 lanes): all six training runs started
together (`cnn-preta-hb-reachreply__950{1,2,3}`, `cnn-preta-hb-pred__950{1,2,3}`),
two lanes free for the chained evals. Expected ~8–9 h for the reply arm (the
2026-11-09 reply runs took 12 h 53 at 8 lanes) and ~6 h for the pred arm
(~1.4× the reach-on env step), plus ~1 h of evals.

Progress log (box clock, UTC):

- 03:41 — all 6 lanes running (first update), no flags (RAM 22/125 GB, load 73/32).
- 04:11 — all 6 lanes at 6–8% (update 37–48/616), no flags (RAM 23/125 GB, load 46/32). SPS: pred
  115–117 (ETA ~10:15 UTC; 0.73× the reach-on runs' 159–160 at the same lane load, i.e. ~1.37× step
  cost), reach + reply 90–92 (ETA ~12:10 UTC). `charts/pred_reply_acc` 0.46–0.47 at the first
  update → 0.62–0.64 at update ~48 on all three pred seeds (the aux policy's own accuracy was 0.74):
  the frozen predictor is already right on ~⅔ of the chosen destinations and climbing as the policy
  leaves random play. Entropy 2.9–3.1, EV 0.42–0.44 — in the reach-on band at this point.
- 10:36–10:38 — `finished:` all three pred runs completed (6 h 58 – 7 h 00, SPS 118–119); the five
  chained greedy evals started at once (the sixth waits for a free lane). Final `pred_reply_acc`
  0.70–0.71 (last 20 updates; 0.47 at the start): the frozen predictor names the right enemy hex on
  ~70 % of chosen destinations at the end of training. Cumulative training win rate 31.9–32.4 %
  (reach-on runs were ~32–33 % at this point); entropy 1.87–1.96, EV 0.58–0.59. Host tick: no flags
  (RAM 10/125 GB, load 100/32 with 3 trainers + 5 evals), reply arm at 79 % (ETA ~12:25 UTC).
- 12:49 — `eval:` five of the six pred evals recorded (1,000 greedy games each, 2 h 12 per eval
  with the box fully loaded): 9501 50.5 / 48.8 %, 9502 51.5 %, 9503 48.3 / 50.3 % — every pred eval
  is above every reach-on eval (reach-on 42.7 ± 1.2, best seed ≈ 44) and above the old reply-on
  ceiling's half-gain mark (42.7 + 6.05 = 48.8). The sixth eval (9502 seed 2) started 12:49; the
  reply arm is at 95 % (ETA ~13:22 UTC), its evals ~2 h after that.
- 13:10 — `eval:` sixth pred eval recorded (9502 seed 2: 50.9 %, 20 min once the evals had the box
  to themselves). Pred arm complete: 50.0 ± 1.2 over 6 evals (range 48.3–51.5).
- 13:11 — `finished:` all three reach + reply runs completed (9 h 34 each, SPS 86; cumulative training
  win rate 37.4–38.1 % vs the pred arm's 31.9–32.4 %); all six chained evals started at once.

<!-- final table from
     poetry run python experiments.py md 'runs/cnn-preta-hb-pred*' 'runs/cnn-preta-hb-reachreply*' --eval -->

## Results

## Conclusion

## Next steps
