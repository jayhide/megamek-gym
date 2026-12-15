# Remove the per-step length incentive on Preta vs Hunchback

> **Bottom line** — *Preta vs Hunchback objective: length-incentive removal* · kind `experiment` · verdict `rejected`
> **Q:** Is the Preta's 50 %-draw dance the optimum of the reward shaping?
> **A:** No: time cost, shaping anneal, draw penalty and a 25-round cap all leave the policy at about 41 % wins and 50 % draws. Read then as a movement-only ceiling; later traced to a sim heat error.

Date: 2026-10-20 · Status: concluded
Git: megamek-gym `7367813` (code + configs), megamek `840699c` (no Java changes)

**Note (2026-11-25) — numbers superseded, conclusion in doubt:** the sim these runs used gave the Preta half its heat capacity (11 instead of the 22 its double heat sinks have in MegaMek, so it fired one PPC per round instead of two) and never spent the Hunchback's AC/20 ammunition. All four objective arms were tested on a Preta that could not finish a Hunchback inside the round cap; the same pairing's later policies draw 10–24 % once the second PPC fires. "Policy invariant to the objective" and "a conversion ceiling, so firing control" are not established on the corrected sim, and this pairing no longer motivates firing control. See [the heat-capacity entry](2026-11-24-preta-double-heat-sinks.md); results below are left as measured.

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

Queue wall time 10:59 on two lanes (`runs/queue__20261020_234423`), all 12
succeeded, ~1:50 per run. Sampled Win% / Games are cumulative over training.
`Eval Win%` is the latest eval record; for `cap25` that is the **40-round-cap**
eval (both caps were run, see below).

| Run | Seed | Steps | Games | Win% | Roll50 | Eval Win% | Eval Return | Config delta | Notes |
|---|---|---|---|---|---|---|---|---|---|
| cnn-preta-hb-anneal__9501 | 9501 | 2.9M | 90,098 | 23.1% | 24.0% | 35.5% | 5.6023 | draw_penalty=0.5; exp_name=cnn-preta-hb-anneal; max_game_rounds=40; seed=9501; shaping_anneal_start=0.5; time_cost=0.0 |  |
| cnn-preta-hb-anneal__9502 | 9502 | 2.9M | 90,012 | 23.7% | 22.0% | 42.5% | 5.6672 | draw_penalty=0.5; exp_name=cnn-preta-hb-anneal; max_game_rounds=40; seed=9502; shaping_anneal_start=0.5; time_cost=0.0 |  |
| cnn-preta-hb-anneal__9503 | 9503 | 2.9M | 90,221 | 21.9% | 22.0% | 40.0% | 5.8172 | draw_penalty=0.5; exp_name=cnn-preta-hb-anneal; max_game_rounds=40; seed=9503; shaping_anneal_start=0.5; time_cost=0.0 |  |
| cnn-preta-hb-cap25__9501 | 9501 | 2.9M | 129,346 | 7.6% | 14.0% | 42.5% | 5.9769 | draw_penalty=0.5; exp_name=cnn-preta-hb-cap25; max_game_rounds=25; seed=9501; shaping_anneal_start=1.0; time_cost=0.0 |  |
| cnn-preta-hb-cap25__9502 | 9502 | 2.9M | 128,787 | 8.1% | 8.0% | 45.5% | 6.3044 | draw_penalty=0.5; exp_name=cnn-preta-hb-cap25; max_game_rounds=25; seed=9502; shaping_anneal_start=1.0; time_cost=0.0 |  |
| cnn-preta-hb-cap25__9503 | 9503 | 2.9M | 128,598 | 7.8% | 6.0% | 39.0% | 6.3156 | draw_penalty=0.5; exp_name=cnn-preta-hb-cap25; max_game_rounds=25; seed=9503; shaping_anneal_start=1.0; time_cost=0.0 |  |
| cnn-preta-hb-draw1__9501 | 9501 | 2.9M | 89,795 | 24.0% | 38.0% | 34.5% | 5.6303 | draw_penalty=1.0; exp_name=cnn-preta-hb-draw1; max_game_rounds=40; seed=9501; shaping_anneal_start=1.0; time_cost=0.0 |  |
| cnn-preta-hb-draw1__9502 | 9502 | 2.9M | 90,034 | 24.2% | 30.0% | 31.5% | 5.3531 | draw_penalty=1.0; exp_name=cnn-preta-hb-draw1; max_game_rounds=40; seed=9502; shaping_anneal_start=1.0; time_cost=0.0 |  |
| cnn-preta-hb-draw1__9503 | 9503 | 2.9M | 89,918 | 23.9% | 38.0% | 36.5% | 5.6393 | draw_penalty=1.0; exp_name=cnn-preta-hb-draw1; max_game_rounds=40; seed=9503; shaping_anneal_start=1.0; time_cost=0.0 |  |
| cnn-preta-hb-timecost__9501 | 9501 | 2.9M | 91,045 | 25.9% | 24.0% | 44.5% | -0.6799 | draw_penalty=0.5; exp_name=cnn-preta-hb-timecost; max_game_rounds=40; seed=9501; shaping_anneal_start=1.0; time_cost=0.2 |  |
| cnn-preta-hb-timecost__9502 | 9502 | 2.9M | 92,426 | 26.3% | 32.0% | 42.0% | -1.0744 | draw_penalty=0.5; exp_name=cnn-preta-hb-timecost; max_game_rounds=40; seed=9502; shaping_anneal_start=1.0; time_cost=0.2 |  |
| cnn-preta-hb-timecost__9503 | 9503 | 2.9M | 92,014 | 25.6% | 36.0% | 43.0% | -0.9092 | draw_penalty=0.5; exp_name=cnn-preta-hb-timecost; max_game_rounds=40; seed=9503; shaping_anneal_start=1.0; time_cost=0.2 |  |

Greedy eval, 200 games, `--deterministic --seed 1` (same starts as the
2026-10-07 baseline). `cap25` was evaluated under its own 25-round cap and,
via `--config configs/preta_hb_woodland_s1.yaml`, under the baseline's 40.

| Arm | Eval cap | W / L / D % (mean of 3 seeds) | Win% per seed | Avg rounds |
|---|---|---|---|---|
| baseline (2026-10-07) | 40 | 41.0 / 8.8 / 50.2 | 42.5 / 42.0 / 38.5 | 34.5 |
| `timecost` 0.2 | 40 | 43.2 / 12.2 / 44.7 | 44.5 / 42.0 / 43.0 | 33.5 |
| `anneal` 0.5 | 40 | 39.3 / 9.0 / 51.7 | 35.5 / 42.5 / 40.0 | 34.8 |
| `draw1` | 40 | 34.2 / 7.2 / 58.7 | 34.5 / 31.5 / 36.5 | 35.1 |
| `cap25` | 40 | 42.3 / 7.8 / 49.8 | 42.5 / 45.5 / 39.0 | 34.1 |
| `cap25` | 25 | 11.0 / 5.7 / 83.3 | 9.0 / 10.0 / 14.0 | 23.8 |

Training, last fifth (sampled policy; per-episode means from the `reward/`
and `charts/` scalars, all 3 seeds pooled):

| Arm | W / L / D % | Rounds | ExpDmg | Cover | TimeCost | WinLoss | Return | `win_loss_share` |
|---|---|---|---|---|---|---|---|---|
| baseline | 32.4 / 13.5 / 54.1 | 34.8 | 3.36 | 1.41 | — | −0.08 | 4.70 | 0.11 |
| `timecost` | 34.7 / 15.0 / 50.4 | 34.2 | 3.31 | 1.42 | −6.75 | −0.05 | −2.08 | 0.06 |
| `anneal` (scale → 0) | 25.7 / 18.1 / 56.2 | 34.8 | 0.58 | 0.22 | — | −0.21 | 0.56 | 0.49 |
| `draw1` | 31.3 / 13.9 / 54.8 | 34.8 | 3.30 | 1.36 | — | −0.37 | 4.26 | 0.15 |
| `cap25` | 9.7 / 7.0 / 83.2 | 24.5 | 2.57 | 1.04 | — | −0.39 | 3.08 | 0.13 |

Eval records: `runs/cnn-preta-hb-*__95*/evals/eval_20261021_*.json`.

## Results

**All four arms rejected. The policy is invariant to the objective.** Every
arm ends in the same game as the baseline: 34–35 rounds, ~50% draws, the
same 3.3 expected-damage and 1.4 cover income per episode, the same
per-round damage rate (~1.9 expected points per round; the Hunchback has
~240 armor + structure).

- **`timecost` 0.2** is the decisive arm. It charges −6.75 per episode —
  three times the remaining shaping, pushing the training return to −2.1 —
  and the agent *pays it in full* rather than shorten the game: 34.2 rounds
  vs 34.8. Greedy draws fall 50 → 45% but the difference goes to losses
  (8.8 → 12.2%), wins +2 inside seed spread. Early training (first half)
  on seeds 9502/9503 was visibly more aggressive (losses 33%, draws 46–48%)
  and converged back to the dance: the aggressive alternative was tried
  and lost.
- **`anneal`** finished with the shaping scale at 0.003 and `win_loss_share`
  at 0.49, i.e. the last ~15% of training optimised win/loss almost alone —
  and nothing moved (greedy 39.3 / 9.0 / 51.7). Sampled wins dropped
  (32 → 26%) with entropy staying high (2.9 vs 1.5), the usual
  signal-starvation signature from the gamma sweep, not a policy change.
- **`draw1`** is the one arm with a real effect, and it is backwards:
  greedy draws *rose* 50 → 59% and wins fell 41 → 34% (seeds 31.5–36.5,
  disjoint from the baseline's 38.5–42.5). Scoring a draw as a loss made
  the agent slightly more passive, not less. Mechanism not traced.
- **`cap25`** under its own cap draws 83% and wins 11%: the Preta cannot
  convert in 25 rounds at all. Evaluated under the 40-round cap, the same
  checkpoints reproduce the baseline exactly (42.3 / 7.8 / 49.8, 34 rounds)
  — the learned policy does not depend on the horizon it was trained
  under.

The 2026-10-07 entry read the 50% draw rate as an *objective gap* (shaping
pays for a 40-round draw more than a win). This experiment refutes that:
removing, out-weighing or annealing the per-step payment leaves the policy
unchanged. The dance is not the shaping optimum; it is the best this
policy finds under any objective. The remaining explanations are a
**conversion ceiling** — ~1.9 expected damage per round cannot strip a
Hunchback in 40 rounds, wins come from leg crits, and closing to raise the
damage rate loses to the AC/20 (the `timecost` first-half excursions are
exactly that trade) — or an optimizer gap that PPO cannot cross from this
basin even with a strong gradient against lingering. Only a P(win) oracle
can split those two, and `cap25` now makes one affordable here (25-round
rollouts, ~2× desert cost).

### Oracle probe under `cap25` (2026-10-21)

Run on `cnn-preta-hb-cap25__9501` (`step_2432000.pt`, update 500; the
200-game evals above used `latest.pt`, update 600), 20 game seeds, the same
seeds in both drives. Candidates: policy top-8 + 4 random + every other
facing at the agent's hex; 32 rollouts per candidate, rollout cap 25 rounds,
best + agent rescored with fresh rollouts. ~70 s per decision on 12 workers
(~8.5 h per drive).

| Drive | W / L / D | Avg rounds | Decisions | Mean rescored regret | Regret ≥ 0.1 | Regret ≤ −0.1 | Σ regret |
|---|---|---|---|---|---|---|---|
| agent | 2 / 1 / 17 | 25.2 | 487 | −0.001 | 21 (4.3%) | 24 | −0.44 |
| oracle | 4 / 4 / 12 | 22.9 | 445 | +0.002 | 21 (4.7%) | 15 | +1.06 |

Reference: the checkpoint's own greedy eval under the 25-round cap is
18 / 12 / 170 (200 games, 9% win).

- **No headroom.** Rescored regret averages zero and is symmetric: the 4–5%
  of decisions at ≥ 0.1 are matched by as many at ≤ −0.1, which is the noise
  floor of 32 rollouts (per-candidate SE ≈ 0.07). On desert the same probe
  summed to a predicted ≥ +10 points per 100 games and oracle-drive delivered
  +20 (2026-09-03). Here Σ regret is +1 over 20 games, and oracle-drive's net
  W − L is 0 against the agent's +1.
- **Oracle-drive trades draws for both outcomes equally.** Paired by seed it
  turned 3 agent draws and 1 agent loss into wins, but 4 agent draws into
  losses and 2 agent wins into draws: +2 wins, +3 losses.
- **The two styles differ, and the learned one is the better damage rate.**
  The oracle closes to 1 hex in 11 / 20 games and ends with own HP 0.47–0.93
  (median 0.71); the agent never comes inside 4 hexes and ends at 0.78–1.00.
  Yet the agent strips the Hunchback harder: enemy end HP median 0.68
  (agent-drive) vs 0.80 (oracle-drive). Closing is a gamble on a crit, not a
  conversion.
- **Rollouts are 82–87% draws** from nearly every state (only 0.4–2% of
  decisions had *no* decisive rollout, but no candidate gets far from zero).
  Under the 25-round cap the game is a draw from almost anywhere given the
  policy's continuation, so a one-move deviation has nothing to rank. That is
  the conversion ceiling made concrete.

Caveat: a 1-ply search with the policy as its continuation cannot find a
fighting style that needs many coordinated deviations, and 20 games is
small. But it is the same instrument that found +20 on desert and
vs-Hunchback, and it finds nothing here.

## Conclusion

Rejected, all four arms. Per-step shaping is **not** what holds the Preta
in a 50%-draw dance against the Hunchback: a time cost three times the
shaping income, a shaping anneal to zero, a draw-as-loss penalty and a
25-round cap all leave greedy W/L/D and game length where the baseline put
them (the draw penalty is mildly harmful). The headroom on this matchup,
if any, is in *how* the Preta fights — damage rate and hit probability per
round — not in *when* it stops dancing. The oracle probe under `cap25`
(above) confirms that under the current policy class (movement only,
Princess fires) this is the ceiling: oracle-drive finds zero rescored regret
and converts no more draws net than the agent does. **Preta vs Hunchback is
closed as a movement-only problem.**

`time_cost` and `shaping_anneal_start` stay in the config as ablation
switches, default off. Defaults unchanged.

## Next steps

- **Oracle probe under `cap25`: done (2026-10-21), ceiling confirmed.** See
  the results subsection. No further movement-side work on this matchup.
- **Firing control** (CLAUDE.md future goal 4) is the lever this matchup
  exposes: the Preta shoots on the run (+2) at a running target in woods;
  choosing when to walk-and-fire vs run, target and torso twist are the
  decisions that change the per-round damage rate. This entry and the probe
  are the motivating case. Preta vs Hunchback under `cap25` is the natural
  first testbed: the movement-only ceiling there is now measured (9–20%
  win, 60–85% draws), so any gain is attributable to firing.
- No further objective arms on Preta. Do not re-run `draw_penalty` 1.0.
- BC phase 2 stays on desert (`2026-09-05-behavior-clone-oracle.md`); the
  Preta oracle records (`runs/cnn-preta-hb-cap25__9501__*/oracle/`) carry
  no learnable signal and should not be added to the BC data.
