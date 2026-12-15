# Predicted-reply channels on Preta vs Hunchback (Woodland)

> **Bottom line** — *Predicted-reply channels (Preta vs Hunchback)* · kind `experiment` · verdict `confirmed`
> **Q:** Does the oracle's gain come from the privileged hex or from deriving the reply's consequences, computable from a learned enemy-hex predictor?
> **A:** Bar met: predicted-reply planes score 50.0 vs reach 42.7 vs oracle 56.1, recovering 54 % of the oracle's gain, every seed above reach, at 1.35x step cost. Became the default candidate.

Date: 2026-11-11 · Status: done — **bar met: 54% of the oracle's gain from a learned, opponent-agnostic source**
Git: megamek-gym `6e16073`, megamek `840699c` (no Java changes)

**Note (2026-11-25) — numbers superseded, direction stands:** the sim these runs used gave the Preta half its heat capacity (11 instead of the 22 its double heat sinks have in MegaMek, so it fired one PPC per round instead of two) and never spent the Hunchback's AC/20 ammunition. Replayed on the corrected sim without retraining: reach 73.3, predicted reply 82.0, oracle reply 86.5 % wins (draws 24 / 14 / 10 %), every predicted-reply seed above every reach seed and every oracle seed above every predicted-reply seed. The steps are +8.7 and +4.5 against +7.3 and +6.1 here (66 % of the frozen gap against 54 %). The policies have to be retrained before these are baselines. See [the heat-capacity entry](2026-11-24-preta-double-heat-sinks.md); results below are left as measured.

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
- 14:00 — `eval:` all six reach + reply evals recorded (48–49 min each); `inbox: 70-pred-reply.yaml -> done/`.
  Queue wall 10 h 23 (03:37 → 14:00 UTC). No host flags at any tick.

| Run | Seed | Updates | Games | Train win % | Wall | SPS | Final entropy | Final EV |
|---|---|---|---|---|---|---|---|---|
| cnn-preta-hb-pred__9501 | 9501 | 616 | 90,830 | 32.4 | 6 h 58 | 119 | 1.87 | 0.59 |
| cnn-preta-hb-pred__9502 | 9502 | 616 | 90,858 | 32.0 | 7 h 00 | 118 | 1.94 | 0.58 |
| cnn-preta-hb-pred__9503 | 9503 | 616 | 90,734 | 31.9 | 6 h 58 | 119 | 1.96 | 0.58 |
| cnn-preta-hb-reachreply__9501 | 9501 | 616 | 91,949 | 37.4 | 9 h 34 | 86 | 1.98 | 0.60 |
| cnn-preta-hb-reachreply__9502 | 9502 | 616 | 92,304 | 37.7 | 9 h 34 | 86 | 2.10 | 0.58 |
| cnn-preta-hb-reachreply__9503 | 9503 | 616 | 92,335 | 38.1 | 9 h 34 | 86 | 2.04 | 0.59 |

Train win % is the cumulative training win rate (stochastic policy); entropy / EV are means over
the last 20 updates. SPS at 6 training lanes of 8 on the box; the reach-on runs of 2026-11-10 ran 159–160 SPS under the same lane load, so the
predictor costs ~1.35× per step as deployed and the oracle ~1.85×.

## Results

Greedy evaluation, `latest.pt` (update 616), `eval.py --deterministic --num-episodes 1000`,
seeds 1 and 2 per run (six evals per arm):

| Arm | Channels | Win % (mean ± sd) | Per run (seed 1 / seed 2) | Draw % | Loss % | Rounds | Δ vs reach-on | Share of ceiling gain |
|---|---|---|---|---|---|---|---|---|
| off (2026-11-09/10) | 31 | 39.0 ± 3.1 / 40.2 | — | 51 | — | 34.0 | −3.7 | — |
| reach on (2026-11-10) | 36 | **42.7 ± 1.4** | 42.2 / 44.5 · 42.0 / 40.7 · 42.8 / 43.9 | 48.5 | 8.8 | 33.7 | 0 | 0 % |
| **pred** (reach + predicted reply) | 40 | **50.0 ± 1.2** | 50.5 / 48.8 · 51.5 / 50.9 · 50.3 / 48.3 | 41.5 | 8.5 | 33.1 | **+7.3** | **54 %** |
| reach + oracle reply (ceiling) | 40 | **56.1 ± 1.2** | 55.0 / 54.7 · 55.7 / 57.9 · 56.8 / 56.3 | 37.0 | 7.0 | 32.6 | +13.4 | 100 % |
| oracle reply, no reach (2026-11-09) | 35 | 53.9 ± 1.3 (12 evals; 54.8 at update 600) | — | 37.9 | 8.3 | 32.7 | +11.2 | — |

(The reach-on row is recomputed from the same six eval records as the other arms — 42.7 ± 1.4,
the entry quoted ± 1.2 with a different grouping; the per-seed range 40.7–44.5 is what the bar
compares against.)

**1. Pred arm vs reach-on — bar met.** 50.0 ± 1.2 vs 42.7 ± 1.4: +7.3 points, ~5 SE on the
difference. Every pred eval (min 48.3) is above every reach-on eval (max 44.5), and the gain is
54 % of the ceiling arm's +13.4 — above the pre-registered half mark (≥ 6.7). The training curves
separate the same way: cumulative training win rate 32.0 vs ~32–33 for reach-on is *not* different
(the stochastic policy at `ent_coef 0.05` hides it), but the greedy policy is 7 points better, the
same pattern as the oracle (training 37.7, greedy 56.1).

**2. Ceiling arm vs reply-on.** 56.1 ± 1.2 vs 53.9 ± 1.3 (the 2026-11-09 checkpoints re-counted
over all twelve of their evals; 54.8 over the two per seed at update 600). Reach adds ~1–2 points on
top of the oracle: the denominator for (1) is +13.4, not +12.1, and the 54 % share is against the
stricter figure.

**3. `charts/pred_reply_acc`** climbs 0.47 → 0.70–0.71 by the end of training on all three seeds,
against 0.74 for the aux policy whose states the predictor was fitted on. The frozen state
distribution is *not* the limiting factor (0.03 of drift); the predictor is simply right on ~70 % of
chosen destinations and the planes are wrong on the other 30 %. The remaining 46 % of the oracle's
gain is in those misses (and in the ghost's facing / movement-state guess, which the oracle gets
from Princess's actual path), not in the mechanism.

**4. W/L/D signature — same mechanism, partial.** The pred arm converts draws to wins exactly as the
oracle does and leaves losses alone: draws 48.5 → 41.5 → 37.0 (reach → pred → ceiling), losses 8.8 →
8.5 → 7.0, rounds 33.7 → 33.1 → 32.6. The pred policy sits a little over halfway between reach-on
and the oracle on every one of these, consistent with a feature that is the oracle's on ~70 % of
decisions and noise on the rest.

**Cost.** Pred lanes ran 118–119 SPS against 159–160 for reach-on under the same load (~1.35× per
step, 7 h 00 vs ~5 h 15 for 3M steps); the oracle arm ran 86 SPS (~1.85×, 9 h 34). The predictor
is cheaper than the oracle it replaces and the cost is a fixed per-observation ~3.6 ms that a
cheaper ghost / exchange path could halve.

## Conclusion

**A learned, opponent-agnostic predictor, turned into the oracle's consequence features, recovers
54 % of the reply oracle's gain on Preta vs Hunchback: 50.0 ± 1.2 greedy vs 42.7 ± 1.4 for the
rules-derived reach channels and 56.1 ± 1.2 for the oracle on the same layout.** The
pre-registered bar (≥ half the ceiling's gain, every pred seed above every reach seed) is met;
`predicted_reply_channels` is the **default candidate** for the reach + predicted-reply recipe —
whether it becomes the checked-in default is the user's call (the flag is a checkpoint path, so
"default" means "the recommended recipe", and the predictor must be retrained for each opponent
and unit pairing until it is trained jointly).

This settles the reading of the last three experiments. The reach channels (where the enemy *can*
be) were worth 23 % of the oracle; the aux head (learn where the enemy *will* be, use it to shape
the encoder) was worth nothing; the same head's prediction *converted into what it does to each
candidate hex* is worth 54 %. The value of the oracle was never the privileged information as such
— a 70 %-accurate learned stand-in captures most of it — but the derivation from a hex to
distance / LOS / expected exchange at the firing phase, which the policy cannot make from a
predicted hex on its own and which this feature makes for it. Nothing in the pipeline is specific to
Princess: the predictor is supervised on what the opponent actually did, so against a scripted bot
or a self-play copy one retrains the checkpoint and the feature is the same.

The gap to the ceiling (46 %) is attributable, from (3) and (4), to the ~30 % of decisions where the
predicted hex is wrong and the planes with it, not to the predictor's frozen state distribution
(accuracy under the trained policy is 0.70–0.71 against 0.74 at the source). That points at the
predictor's *output* rather than its training regime: carrying the distribution (expected planes
over the masked softmax, or a confidence plane next to the argmax planes) so a wrong guess is
hedged instead of asserted; and a more accurate predictor (facing and movement state included,
since the ghost's guess of both feeds the exchange planes).

## Next steps

1. **Distribution-carrying planes.** Replace the argmax hex by the expectation of the four planes
   over the head's masked softmax (top-k to bound the cost), or add a fifth plane with the
   predictor's top-1 probability so the policy can discount uncertain predictions. Same recipe,
   same ceiling arm; the question is how much of the remaining 46 % is hedging.
2. **Self-consistent predictor.** The predictor was fitted on the aux policy's states; retrain it
   on the *pred* policy's experience (one aux-coef run with the pred channels, then freeze) or
   train it jointly at a harmless coefficient with a stop-gradient into the channels. Expected to
   be worth ≤ 0.03 of accuracy from (3), so second to (1).
3. **Keep the pre-registered reading.** Default status is the user's decision, as with the reach
   channels; the entry records the recipe as the default candidate.
4. **Privileged critic**, then **firing control** (the backlog order) — both now start from the
   reach + predicted-reply recipe at 50.0.
