# Remove the per-step length incentive on Preta vs Hunchback

Date: 2026-10-20 · Status: in-progress (prepared, not launched)
Git: megamek-gym `5e6d2a5` (code + configs for this experiment added in the following commit), megamek `840699c` (no Java changes)

## Hypothesis

The [2026-10-07 testbed entry](2026-10-07-woodland-baseline-preta-testbed.md)
showed that on Preta C-PRT-O Invictus vs Hunchback HBK-4G (Woodland, current
defaults) all three seeds converge on a 34-round dance at 4–9 hexes that
draws ~50% (greedy 42 / 9 / 49 W/L/D, sampled 24–25% win, 54% draws).
Return decomposition: shaping 4.8 per episode (ExpectedDamage 3.37 + Cover
1.41 + LocationDestruction 0.25 − Prone 0.24) against WinLoss ≈ −0.07, so a
40-round draw returns +6 to +9 and out-earns a quick win. The draw rate is
the *shaping* optimum, not the P(win) optimum.

Four single-field arms remove the length incentive in different ways. Same
seeds as the baseline (9501–9503) for paired comparison; everything else
identical to `configs/preta_hb_woodland_s*.yaml`.

| Arm | Field | Mechanism | Expectation |
|---|---|---|---|
| `anneal` | `shaping_anneal_start: 0.5` | All non-WinLoss weights decay linearly to 0 over the last half of training (new `CompositeReward.shaping_scale`, driven by `train_ppo.py`, logged as `charts/shaping_scale`). | Late training optimises win/loss alone. The 2026-09-02 battery showed terminal-only objectives stall for draws against a *stronger* opponent; here the baseline already draws, so the risk is inverted: either draws fall as the holding payment disappears, or (gamma 0.9 discounting a 30-round-distant terminal to ~0.04) the policy sees no gradient at all and keeps dancing. The `reward/win_loss_share` curve and draw% over the second half are the diagnostic. |
| `timecost` | `time_cost: 0.2` | New `TimeCostReward`: flat −0.2 per round. Baseline shaping rate is ~0.14/round (4.79 / 34.6 rounds), so each extra round of dancing nets ≈ −0.06 instead of +0.14. A 40-round draw returns 6–9 − 8 − 0.5 ≈ −1; a 15-round win ≈ 3 − 3 + 1 = +1. | Most likely to work: it is a *local* incentive, paid every step, so it survives the gamma 0.9 horizon that makes terminal terms invisible from round 1. Mirror-image failure to watch: reckless closing (losses up, wins flat, rounds down). If 0.2 overshoots, a 0.1 follow-up level. |
| `draw1` | `draw_penalty: 1.0` | A draw is scored as a loss (−1 instead of −0.5). | Cheapest arm; expected weak. The change is terminal and only 0.5 in magnitude against +6–9 of shaping, and gamma 0.9 discounts it to nothing beyond ~10 rounds. Included to confirm that the draw term alone cannot fix this. |
| `cap25` | `max_game_rounds: 25` | Truncation (= draw, −0.5) at round 25 instead of 40. | Forces the convert-or-draw decision earlier and caps the draw's shaping income at ~3.5. Also makes the search oracle affordable here (~2× desert cost instead of ~8×). Draws may *rise* in raw count (less time to leg the Hunchback) while the policy becomes more decisive per round — read the per-round damage rate as well as the W/L/D. |

Success criterion: greedy draw share well below 49% **with** greedy win rate
at or above the baseline's 42% and losses not exploding past ~15%. An arm
that trades draws for losses one-for-one has only changed the failure mode.

## Setup

- Configs: `configs/preta_hb_{anneal,timecost,draw1,cap25}_s{1,2,3}.yaml`,
  queue `configs/queue_preta_objective.yaml` (12 runs, seed-major order so
  every arm has a seed-1 result early; `--parallel 2`).
- Baseline: `cnn-preta-hb-woodland__950{1,2,3}` (2026-10-07), greedy
  42.5 / 42.0 / 38.5 win, ~50% draws, 34-round games.
- Key deltas: one config field per arm (see table). Code added for this
  experiment: `time_cost` / `shaping_anneal_start` config fields,
  `TimeCostReward`, `CompositeReward.set_shaping_scale()`,
  `shaping_anneal_scale()` schedule + `envs.call` hook in `train_ppo.py`.
  Verified on a 4-env / 4k-step smoke run: `charts/shaping_scale` logged
  1.0 → 0.167 on the expected linear schedule and `reward/TimeCostReward`
  shrank with it.
- Budget: Preta runs took ~1:52 each on 2 lanes in the 2026-10-07 queue, so
  12 runs ≈ 11–12 h on `--parallel 2` (~8 h on 3 lanes; the `cap25` runs are
  the same step count, not faster).
- Eval: `eval.py --deterministic --num-episodes 200 --seed 1` on each final
  checkpoint, same as the baseline. For `cap25`, eval twice: with the
  checkpoint's own config (25-round cap) **and** with
  `--config configs/preta_hb_woodland_s1.yaml` (40-round cap) so W/L/D is
  comparable to the baseline. Eval returns for `anneal` are computed at
  shaping scale 1.0 (eval never anneals), so compare arms on win/draw
  rates, not return.

```bash
poetry run python train_queue.py configs/queue_preta_objective.yaml --parallel 2
# afterwards, per run:
for arm in anneal timecost draw1 cap25; do for s in 9501 9502 9503; do
  ckpt=$(ls -d runs/cnn-preta-hb-${arm}__${s}__*/checkpoints/latest.pt | tail -1)
  poetry run python eval.py --checkpoint "$ckpt" --deterministic --num-episodes 200 --seed 1
done; done
```

## Runs

<!-- paste output of: poetry run python experiments.py md 'runs/cnn-preta-hb-*' --eval -->

## Results

_pending_

## Conclusion

_pending_

## Next steps

- If `timecost` works: a 0.1 / 0.3 dose-response, and the same arm on the
  desert mirror and vs-Hunchback as a regression guard (it changes the
  default-objective candidates).
- If `cap25` makes the matchup decisive, re-run the search oracle there with
  `--max-rollout-rounds` below the cap (the testbed the oracle line wanted).
- BC phase 2 stays on desert (`2026-09-05-behavior-clone-oracle.md`).
