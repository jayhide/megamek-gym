# gamma sweep: is the discount suppressing outcome-level signal?

> **Bottom line** — *Gamma sweep* · kind `experiment` · verdict `rejected`
> **Q:** Is gamma 0.9 hiding the outcome-level headroom the search oracle found?
> **A:** No: greedy wins flat across 0.9, 0.95 and 0.99 on both setups, with a slight downward drift; longer horizons hurt the critic and add draws. Keep 0.9; compare arms on greedy eval.

Date: 2026-09-04 · Status: concluded (2026-09-04)
Git: megamek-gym `a9a81f7` (configs/docs added on top; exact launch hash in each run's `run.json`), megamek `—` (no Java changes)

## Hypothesis

Training uses `gamma: 0.9`. Episodes are ~10–16 RL decisions long, so a
round-10 win/loss is worth 0.9^10 ≈ 0.35 at round 1 and a round-16 outcome
≈ 0.19, while per-step shaping (DamageDelta, RangeAdvantage, Cover) is paid
within a step or two of the action that earned it. The objective the policy
gradient actually sees is therefore tilted toward near-term shaping and away
from the terminal outcome — on top of shaping already being ~7/8 of return
magnitude ([2026-09-02-reward-shaping.md](2026-09-02-reward-shaping.md)).

The [search oracle](2026-09-03-search-oracle.md) found 10–20 points of headroom
on desert that is *outcome-level*: the oracle's preferred hex matches the
agent's on every axis the shaping terms encode (range band, LOS, elevation,
approach), so the difference between the hexes is only visible in P(win)
several rounds later. A heavier discount hides exactly that signal.

**Prediction if the discount matters:** end-of-training win rate improves
monotonically 0.9 → 0.95 → 0.99 on at least one setup, with the larger effect
on desert (where the headroom was measured). Health-check expectations: higher
gamma raises return variance, so explained variance may drop and the value
loss scale grows; entropy should not collapse. A win-rate drop with EV
collapse at 0.99 would indicate the critic cannot fit the longer-horizon
target at this batch size — a value-scale problem, not a discount answer.

**Prediction if it does not:** all arms tie within seed spread (~1 pt on
vs-Hunchback, up to ~5 on desert per the vf_coef sweep). The mis-ranking the
oracle found is then a variance problem the discount does not touch, and the
next lever is behavior cloning / expert iteration on the oracle.

Judged on win rate; EV is expected to move and is not evidence on its own.
The win/loss-scale sweep's stall-for-draw signature (draws% rising, rounds
lengthening vs the Hunchback) is the failure mode to watch — raising gamma
raises the effective weight of the −0.5 draw term too.

## Setup

- Arms: `gamma` ∈ {0.9 (default), 0.95, 0.99}, 3 seeds each (9201/9202/9203).
- Setups (identical to the vf_coef sweep, `vf_coef: 0.25`, `gae_lambda: 0.95`
  unchanged, `reward_mode: expected`, 3M steps, 38 envs):
  - **vs-Hunchback** — base `configs/vf_hb_025_s1.yaml` (Trebuchet vs
    Hunchback HBK-4G, Woodland).
  - **Desert mirror** — base `configs/vf_desert_025_s1.yaml` (Trebuchet
    mirror, Desert Mountain 2).
- Baseline (gamma 0.9): seeds 9201/9202 are the existing `cnn-*-vf025` runs
  from [2026-09-02-vf-coef.md](2026-09-02-vf-coef.md) — vs-Hunchback 45.4 /
  47.2 (mean 46.3), desert 63.9 / 68.8 (mean 66.3). Code since then added
  reward-component logging, `win_loss_scale`/`potential_shaping` (defaults
  off), BV tracking and the oracle — none change training behavior. Seed 9203
  runs fresh for all three arms so every arm has 3 seeds and one
  contemporaneous baseline per setup guards against drift.
- Configs: `configs/gamma_{hb,desert}_{090,095,099}_s{1,2,3}.yaml` — identical
  to their base except `gamma`, `seed`, `exp_name` (`cnn-{hb,desert}-g{090,095,099}`).
  The `090` configs exist only for seed 3.
- Queue: `configs/queue_gamma.yaml`
  (`poetry run python train_queue.py configs/queue_gamma.yaml --parallel 2`),
  14 runs interleaved by seed, ~10 h wall at 2 lanes (~1.4 h per run).
- Metrics: mean `rolling_win_pct` over final 20% of steps (sampled policy, the
  usual convention) **and** greedy eval of every final checkpoint
  (`eval.py --deterministic`, 200 games at `--seed 2`, plus 100 at `--seed 1`
  for 7 of them) — added after the first read because the arms ended at very
  different entropies (see Results). Health: entropy / approx-KL / EV /
  value-loss trajectories, draws% and `charts/game_rounds` (stall signature),
  per-component reward sums.

## Runs

Queue `runs/queue__20260904_001933`, 14/14 succeeded, 10h16m wall (2 lanes).
Baseline seeds 9201/9202 are the `cnn-*-vf025` runs from the vf_coef sweep.

| Run | Seed | Steps | Games | Win% | Roll50 | Eval Win% | Config delta |
|---|---|---|---|---|---|---|---|
| cnn-desert-g090__9203 | 9203 | 2.9M | 284,615 | 57.6% | 78.0% | 77.5% | gamma=0.9 |
| cnn-desert-g095__9201 | 9201 | 2.9M | 284,792 | 56.3% | 70.0% | 74.0% | gamma=0.95 |
| cnn-desert-g095__9202 | 9202 | 2.9M | 257,675 | 55.7% | 64.0% | 72.5% | gamma=0.95 |
| cnn-desert-g095__9203 | 9203 | 2.9M | 272,748 | 54.0% | 52.0% | 71.0% | gamma=0.95 |
| cnn-desert-g099__9201 | 9201 | 2.9M | 218,941 | 54.0% | 64.0% | 70.5% | gamma=0.99 |
| cnn-desert-g099__9202 | 9202 | 2.9M | 268,806 | 52.7% | 58.0% | 63.5% | gamma=0.99 |
| cnn-desert-g099__9203 | 9203 | 2.9M | 218,139 | 53.2% | 78.0% | 78.5% | gamma=0.99 |
| cnn-hb-g090__9203 | 9203 | 2.9M | 243,080 | 36.1% | 36.0% | 43.0% | gamma=0.9 |
| cnn-hb-g095__9201 | 9201 | 2.9M | 273,930 | 33.0% | 28.0% | 45.0% | gamma=0.95 |
| cnn-hb-g095__9202 | 9202 | 2.9M | 281,781 | 33.5% | 40.0% | 45.5% | gamma=0.95 |
| cnn-hb-g095__9203 | 9203 | 2.9M | 264,669 | 31.8% | 42.0% | 43.5% | gamma=0.95 |
| cnn-hb-g099__9201 | 9201 | 2.9M | 266,764 | 26.4% | 28.0% | 44.5% | gamma=0.99 |
| cnn-hb-g099__9202 | 9202 | 2.9M | 283,743 | 29.3% | 36.0% | 41.5% | gamma=0.99 |
| cnn-hb-g099__9203 | 9203 | 2.9M | 284,728 | 28.8% | 32.0% | 47.0% | gamma=0.99 |

(Win% is cumulative over training; Eval Win% is the 200-game greedy eval at
seed 2. The metrics below are end-of-training.)

## Results

**Sampled end win** (mean `rolling_win_pct`, final 20% of steps) vs **greedy
eval** (`--deterministic`; 300 games where a seed-1 eval also exists, else
200). Draw% and rounds are training-time, final 20%.

vs-Hunchback:

| Arm | Sampled s9201 / s9202 / s9203 | Sampled mean | Greedy s9201 / s9202 / s9203 | Greedy mean | Draw% | Rounds | Entropy | EV | Value loss |
|---|---|---|---|---|---|---|---|---|---|
| gamma 0.9 | 45.5 / 47.4 / 44.9 | **45.9** | 47.5 / 48.5 / 43.0 | **46.3** | 1.7 | 11.9 | 1.80 | 0.48 | 1.23 |
| gamma 0.95 | 40.5 / 40.5 / 39.4 | **40.2** | 45.0 / 45.5 / 43.5 | **44.7** | 0.9 | 11.1 | 2.32 | 0.42 | 2.06 |
| gamma 0.99 | 31.1 / 35.3 / 35.7 | **34.0** | 44.5 / 41.5 / 47.3 | **44.4** | 0.8 | 10.9 | 3.08 | 0.35 | 3.08 |

Desert mirror:

| Arm | Sampled s9201 / s9202 / s9203 | Sampled mean | Greedy s9201 / s9202 / s9203 | Greedy mean | Draw% | Rounds | Entropy | EV | Value loss |
|---|---|---|---|---|---|---|---|---|---|
| gamma 0.9 | 63.7 / 68.6 / 65.2 | **65.8** | 69.3 / 74.5 / 77.0 | **73.6** | 1.2 | 10.6 | 2.25 | 0.40 | 1.18 |
| gamma 0.95 | 66.3 / 64.1 / 61.6 | **64.0** | 73.7 / 72.5 / 71.0 | **72.4** | 1.5 | 11.7 | 2.44 | 0.37 | 1.63 |
| gamma 0.99 | 69.5 / 61.0 / 71.4 | **67.3** | 73.3 / 65.7 / 77.3 | **72.1** | 8.2 | 18.1 | 2.67 | 0.51 | 1.66 |

**The sampled metric and the greedy metric disagree, and the greedy one is the
honest read.** Under sampling, vs-Hunchback degrades monotonically and hard
(45.9 → 40.2 → 34.0, non-overlapping seed ranges). Under greedy play the same
checkpoints are within noise of each other (46.3 → 44.7 → 44.4; per-run SE
≈ 3 pts at 200–300 games). The gap tracks entropy: the 0.99 arms end at
entropy 3.1 vs 1.8 for the baseline, so a sampled policy throws away far more
to exploration noise. Higher gamma did not make the policy *worse* so much as
*less sharp* — the value loss grows 1.2 → 2.1 → 3.1 and EV falls 0.48 → 0.42
→ 0.35 as the critic fails to fit the longer-horizon target at this batch
size, advantages get noisier, and the policy gradient never resolves the
ranking. The rolling win curves for 0.99 are still climbing slowly at 3M
steps but from far behind; nothing suggests they would overtake.

**No outcome-level gain anywhere.** The hypothesis predicted the largest
effect on desert, where the oracle measured 10–20 points of P(win)-level
headroom. Greedy desert means are 73.6 / 72.4 / 72.1 — flat, with a
non-significant downward drift on both setups. The discount was not what was
hiding that headroom.

**Desert 0.99 bifurcates into a lingering strategy.** Two of three seeds
(9201, 9203) drift over training from 10-round games to 21-round games
(rounds by training fifth: 10 → 12 → 14 → 17 → 21) with draws rising from 1%
to 11–12%, and their ExpectedDamage shaping sum doubles (1.26 → 2.45 / 2.72)
while `win_loss_share` falls 0.24 → 0.18. This is the length incentive the
shaping battery predicted for per-step shaping: at gamma 0.9 a step's shaping
ten rounds out is worth 0.35, so prolonging a game buys little; at 0.99 it is
undiscounted, and keeping the enemy inside a good hit-probability window for
twenty rounds out-earns finishing it. Under sampling this looks like a win
(69.5 / 71.4 vs 65.8) because the cautious style converts losses into draws
(greedy L/D: 10/11 and 11/14 per 100 vs 22/2 for the seed-3 baseline), but
greedy win rate does not move (73.3 / 77.3 vs 73.6). Seed 9202 never found the
style (rounds 13, draws 5%) and is the weakest run in the sweep (65.7 greedy).
On vs-Hunchback no arm lingers — against a stronger brawler, staying in range
is net-negative shaping, so the incentive points the other way.

**Methodology lesson.** `rolling_win_pct` is measured under the sampled policy,
so any treatment that changes end-of-training entropy (this sweep; the
shaping-scale arms, where entropy rose 2.6 → 4.2 on the mirror) confounds
policy quality with exploration noise. Compare arms on greedy eval whenever
the entropy trajectories diverge; sampled win is only a fair comparison at
matched entropy.

## Conclusion

**Rejected.** Raising gamma from 0.9 to 0.95 or 0.99 does not recover any of
the oracle's headroom: greedy win rate is flat within seed noise on both setups
(vs-Hunchback 46.3 / 44.7 / 44.4, desert 73.6 / 72.4 / 72.1), with a slight
downward drift. The costs are real: a critic that cannot fit the longer
horizon (value loss ×2.5, EV −0.13 on vs-Hunchback), a policy that ends
1.3–1.5 nats less confident, and on desert a lingering attractor at 0.99 that
doubles game length and trades losses for draws without adding wins. The
apparent monotone harm under the sampled metric is mostly the entropy
difference, not a worse policy.

The oracle's diffuse hex mis-ranking survives at every discount, which
strengthens the variance reading: the policy gradient at this batch size
cannot resolve 2–5 pt P(win) differences between similar hexes regardless of
how much of the outcome signal the discount lets through. Keep `gamma: 0.9`.

## Next steps

- **Behavior clone / expert-iterate on the oracle** is now the only untested
  route to the measured headroom: it supplies the low-variance per-state
  ranking that PPO cannot estimate from single returns.
- Gamma anneal (0.9 → 0.99 late) is dropped — the fixed 0.99 endpoint shows no
  gain to anneal toward, and the desert lingering attractor is the failure
  mode an anneal would walk into.
- Report greedy eval alongside sampled end win in future sweeps (the
  `experiments.py md --eval` column already does this once `eval.py` has been
  run on the final checkpoint); treat sampled-only comparisons as suspect when
  entropy differs by more than ~0.3 nats between arms.
