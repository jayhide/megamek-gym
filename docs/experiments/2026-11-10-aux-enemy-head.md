# Auxiliary enemy-position prediction head on Preta vs Hunchback (Woodland)

Date: 2026-11-10 · Status: in-progress
Git: megamek-gym `c7b36cd`, megamek `840699c` (no Java changes)

## Hypothesis

The reply channels showed the Preta needs to know *which* hex the
Hunchback will pick, not just which hexes it could pick: the reachable-set
channels recover 23% of the oracle's +15.8 greedy points
([2026-11-10](2026-11-10-enemy-reach-channels.md)), the reply oracle all of
it ([2026-11-09](2026-11-09-reply-woodland.md)). A choice is what a general
policy must learn rather than be told. This experiment keeps the
observation general (reach channels on, no reply oracle) and adds a
**supervised auxiliary head** that makes the shared encoder learn the
opponent's choice from experience.

**Design** (`megamek_gym/agent.py::EnemyHexHead`, `aux_enemy_coef` in
`MegaMekConfig`, loss in `train_ppo.py`):

- *Target.* The hex the enemy actually occupies at the firing phase of the
  step just taken (`MegaMekSimEnv` info `aux_target`), valid only on rounds
  where the RL unit moved first (`aux_valid`; when it moves second the
  enemy's hex is already in the observation). The target is whatever the
  opponent did, so the head trains unchanged against any opponent and in
  self-play — nothing about Princess is encoded.
- *Conditioning.* The reply's value is per destination ("where does she go
  if I stand *here*"), and the training data gives one (destination, reply)
  pair per step: the destination the agent chose. So the head predicts the
  enemy hex **given the chosen destination**: per-hex logits over the board
  from `[encoder features at hex j, encoder features at the chosen
  destination, base features]` through a 64-wide ReLU MLP, implemented as a
  1×1 conv on the feature map plus a broadcast linear on the context (the
  concatenation is never materialised; ~16k parameters). The softmax is
  restricted to the enemy's reachable set (the reach block's mask channel),
  so the head predicts a choice *within* the legal set.
- *Why this shapes the policy.* The destination head is a 1×1 conv over the
  per-hex features, i.e. a linear read-out of each hex's feature vector.
  Putting the reply prediction behind the chosen hex's features pushes every
  hex's vector to carry its own reply (the conv is translation-equivariant
  and the sampled policy visits many destinations), which the destination
  head can then read linearly. The head itself is unused when acting.
- *Loss.* Masked cross-entropy over valid samples (a target outside the mask
  — the enemy fell mid-path — is excluded), weighted by `aux_enemy_coef` and
  added to the PPO loss; gradients flow into the shared encoder and the
  head only (the policy and value heads do not see it). Logged as
  `losses/aux_loss`, `losses/aux_acc` (argmax hit rate), the uniform-guess
  reference `losses/aux_uniform_nll` (log of the mask size), the share of
  steps with a target `charts/aux_valid_frac` (~0.5: initiative), and
  `debug/grad_norm_aux`.
- *Weight.* The value loss sits at ~0.25 × 1.3 in the combined loss and the
  uniform aux NLL is log(~25) ≈ 3.2, so `aux_enemy_coef` 0.1 puts the aux
  term at the value term's scale (light regulariser) and 0.5 makes it the
  largest term, near where the 0.5 grad clip starts squeezing the policy
  gradient (the vf_coef lesson, [2026-09-02](2026-09-02-vf-coef.md)). Two
  arms bracket the trade-off.

Expectations, judged on 2,000 seeded greedy episodes per checkpoint
(`eval.py --deterministic`, seeds 1 and 2):

1. **Prediction learns.** `losses/aux_loss` falls well below
   `losses/aux_uniform_nll` and `losses/aux_acc` rises far above 1/mask-size
   (the smoke run already shows 3.36 → 2.98 vs 3.2–3.4 uniform within three
   updates). If it does not, the encoder cannot represent the reply from
   the current channels and nothing downstream can be expected.
2. **Preta vs Hunchback greedy win rate** above the reach-on baseline
   42.7 ± 1.2 (seeds 9501–9503, same recipe, same seeds) and toward the
   reply-on ceiling 54.8 ± 1.2. The interesting number is again the
   fraction of the oracle's remaining gap (54.8 − 42.7 = 12.1 points) a
   *learned* opponent model recovers. The W/L/D signature should be the
   oracle's (draws converted, 51 → toward 37; games shorter) if the
   mechanism is the same.
3. **Coefficient.** 0.1 vs 0.5: a null at 0.1 with a gain at 0.5 says the
   encoder needs to be pushed hard; harm at 0.5 (policy grad squeezed,
   entropy / KL off) says the term competes for the 32 hidden channels.
4. **Cost.** The head adds one 1×1 conv pass per minibatch; expect ≤ 1.05×
   the reach-on step rate (159–160 SPS at 6 lanes).

A gain ≥ half the remaining gap (≥ +6, i.e. ≥ 48.8 greedy, every aux seed
above every reach seed) makes the head a default candidate alongside the
reach channels; a null (≤ 44) says the per-hex features at a 32-channel
encoder cannot carry the reply and the next lever is the privileged critic
or a wider encoder.

## Setup

- Configs: `configs/aux_preta_c01_s{1,2,3}.yaml` (`aux_enemy_coef: 0.1`,
  seeds 9501–9503) and `configs/aux_preta_c05_s{1,2,3}.yaml` (0.5, same
  seeds): the 2026-11-10 reach-on configs (`configs/reach_preta_on_s*.yaml`)
  plus the coefficient. `enemy_reach_channels: true`, no reply channels.
- Queue: `configs/queue_aux_head.yaml`, run on the box through the inbox
  (8 lanes: 6 training runs + 2 lanes for the chained evals). Each run
  carries two dependent evals (`eval.py --deterministic --num-episodes 1000`,
  seeds 1 and 2).
- Baselines (no new controls — the recipe is unchanged since 2026-11-10):
  reach on = `cnn-preta-hb-reach__950{1,2,3}` (42.7 ± 1.2); off =
  `cnn-preta-hb-woodland__950{1,2,3}` (39.0 ± 3.1) and
  `cnn-preta-hb-off__9501` (40.2); ceiling = `cnn-preta-hb-reply__950{1,2,3}`
  (54.8 ± 1.2). Those checkpoints are update 600 of 616; the aux runs are
  evaluated at 616 (final checkpoint fix of 2026-11-09), a ~2.6%-of-training
  difference to keep in mind.
- Tests: `tests/test_aux_head.py` (config validation; env target valid iff
  the RL unit moved first and the enemy moved, equals the enemy's
  post-movement hex, inside the reach mask unless she fell; the trainer's
  SameStep `final_info` overlay; head shapes, masking, gradient reaching the
  encoder and not the policy heads; the fused head equals its
  concatenated-MLP definition; masked loss finite with out-of-mask targets;
  checkpoint round trip with and without the head).

## Runs

Launched 2026-11-10 18:26 UTC on the box as inbox file `60-aux-head.yaml`
(queue `runs/queue__20261110_182559`, 8 lanes): all six training runs started
together (`cnn-preta-hb-auxc05__950{1,2,3}`, `cnn-preta-hb-auxc01__950{1,2,3}`),
two lanes free for the chained evals. Expected ~5 h 10 per run at 6 lanes
(the reach-on runs' pace) plus ~1 h for the evals, i.e. done around 00:30 UTC.

Progress log (box clock, UTC):

- 18:28 — all 6 lanes running (first update), no flags (RAM 20/125 GB, load 68/32; ETAs not yet
  meaningful at 0.2%).
- 20:37 — all 6 lanes at ~32% (update ~199/616), no flags (RAM 20/125 GB, load 31/32). ETAs
  ~01:10 UTC for all six. **Cost is higher than expected:** 122–124 SPS vs 159–160 for the reach-on
  runs at the same 6-lane load (1.3×); the rollout phase is unchanged (14 s) and the training phase
  went 16–17 → 25–26 s per update — the per-hex head over 272 hexes × 16 minibatch passes.
  **Expectation 1 (prediction learns) holds already:** `losses/aux_loss` 2.8 → 1.15–1.23 (coef 0.1)
  / 1.09–1.16 (coef 0.5) against a uniform reference of 3.3 (log of a ~27-hex mask); argmax
  accuracy 0.21 → 0.58–0.63 (uniform would be ~0.04). Grad norms at coef 0.5: aux 0.6–0.7 alongside
  policy 1.0–1.1, total 1.2–1.3 (clip at 0.5, so every update clips — as with `vf_coef: 1.0`);
  at coef 0.1: aux 0.10, policy 0.80–0.85, total 0.84–0.87, i.e. the reach-on runs' profile
  (0.75–0.80 at this point). Entropy 2.4–2.7 and EV 0.47–0.50 match the reach-on runs.
  Step-matched training outcome at ~963k steps (update 198): cumulative sampled win 17.9–18.0%
  (coef 0.1) / 15.7–16.5% (coef 0.5) vs reach-on 17.5–18.5%, off 15.7%, reply-on 26.5–27.0% —
  so far the policy tracks the reach arm, not the oracle; game length 34–36 rounds, unchanged.
- 22:37 — all 6 lanes at ~62% (update ~380/616), no flags (RAM 20/125 GB, load 32/32), ETAs
  ~01:12 UTC, SPS steady at 122–123. Step-matched at ~1.83M steps (update 378): `aux_loss`
  1.01–1.14 (coef 0.1) / 0.91–0.95 (coef 0.5) vs uniform 3.31–3.35; `aux_acc` 0.61–0.66 / 0.68–0.70
  — still improving slowly. Cumulative sampled win 22.3–23.1% (coef 0.1) / 19.9–20.8% (coef 0.5)
  vs reach-on 22.3–22.7%, off 20.2%, reply-on 32.7–33.1%: coef 0.1 sits exactly on the reach arm,
  coef 0.5 has slipped to the reach-off level (~2 pts below reach-on on all three seeds; grad norm
  1.15–1.19, still clipping every update). EV 0.47–0.59 and entropy 2.0–2.4 within the reach band.
- 00:37 — all 6 lanes at ~91% (update ~561/616), no flags (RAM 21/125 GB, load 26/32), ETAs
  ~01:13 UTC; nothing finished yet. Step-matched at ~2.72M steps (update 559): `aux_loss`
  0.85–0.99 (coef 0.1) / 0.83–0.87 (coef 0.5) vs uniform 3.31–3.33; `aux_acc` 0.66–0.71 / 0.70–0.72.
  Cumulative sampled win 25.4–26.2% (coef 0.1) / 22.8–23.8% (coef 0.5) vs reach-on 25.6–26.1%,
  off 23.5%, reply-on 36.5–36.7% — the picture from 22:37 holds: coef 0.1 is indistinguishable
  from reach-on, coef 0.5 sits ~2.5 pts lower at the reach-off level, all three seeds each.
- 02:37 — all six training runs finished SUCCESS (no flags; RAM 2/125 GB, load 60/32 from the
  evals): coef 0.5 s1 6h46 @122 SPS W/L/D 21,620/17,807/49,645 (24.3% cum win), s2 6h48 @122
  20,956/18,724/49,703 (23.4%), s3 6h46 @123 21,956/17,912/49,246 (24.6%); coef 0.1 s1 6h48 @122
  24,126/18,305/47,663 (26.8%), s2 6h47 @122 24,477/19,035/46,967 (27.1%), s3 6h48 @122
  23,608/18,879/47,688 (26.2%). Wall 6h46–6h48 vs 5h10 for the reach-on runs (1.31×). Evals: the
  six coef-0.5 evals and coef-0.1 s1/seed 1 and s2/seed 1 finished (1h17–1h18 each); four coef-0.1
  evals still running, inbox file still active.

## Results

## Conclusion

## Next steps
