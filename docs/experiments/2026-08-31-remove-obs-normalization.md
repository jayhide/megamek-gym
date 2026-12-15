# Remove NormalizeObservation wrapper (fixed scaling only)

> **Bottom line** — *Remove observation normalization* · kind `experiment` · verdict `inconclusive`
> **Q:** Does dropping running observation normalization for fixed scaling help?
> **A:** No net win-rate effect across four matched pairs (two ties, +8.6, -17.6); kept removed for train/eval consistency and stationarity. The desert outlier went to a seed replication.

Date: 2026-08-31 · Status: concluded (2026-09-01)
Git: megamek-gym `f3bd1c9` + uncommitted normalization change (final hashes in each run's `run.json`), megamek `—` (no Java changes)

## Hypothesis

`observation.py` already applies fixed constant scaling to every feature (audit:
all elements in [-1, 1] across all 5 boards, 6 units, 1v1/1v2, jump action mode).
The `NormalizeObservation` wrapper on top of that contributed only harms:

1. Per-element running whitening gives each hex of a CNN channel its own affine
   transform based on that hex's occupancy history, breaking the translation
   equivariance the conv filters rely on (worst for sparse one-hot channels like
   unit location, ~99.7% zero).
2. Running stats drift during training → nonstationary input representation.
3. Each async env kept independent stats → the same game state encoded
   differently per env.
4. `eval.py` never applied the wrapper, so evaluation ran on a different input
   distribution than training.

Expectation: removing it improves (or at worst matches) learning speed and
final win rate, with `losses/explained_variance` rising faster and eval results
now consistent with training. Baselines were chosen mid-range (45–65% win) for
maximum sensitivity — the first candidates (1v2 runs at 95%+) were dropped as
too close to ceiling. Four matched pairs (two matchups × two reward modes,
seeds pinned) means a real effect should push most or all four deltas the same
direction; a single divergent pair is likely seed noise.

Caution from selection: within each matchup the two baselines differ in
`reward_mode` (expected vs actual), not just seed — they do NOT provide a
seed-variance estimate. Each nonorm run compares only against its own baseline.

Also included in the change (small, confounded with the wrapper removal by
design — this experiment tests the package): round number normalized by
`max_game_rounds` (=40 here) instead of hard-coded /50, and heat clipped at 30
before /30.

## Setup

- Configs: `configs/nonorm_vs_hunchback_expected.yaml`,
  `configs/nonorm_vs_hunchback_actual.yaml`, `configs/nonorm_desert_expected.yaml`,
  `configs/nonorm_desert_actual.yaml`
- Queue: `configs/queue_nonorm_ab.yaml`
  (`poetry run python train_queue.py configs/queue_nonorm_ab.yaml --parallel 2`)
- Baselines (each mirrored exactly — config + seed; `exp_name` is the only delta,
  plus new-schema fields `scripted_rolls_path`/`rng_seed`/`jump_mode` at defaults):
  - `runs/cnn-vs-hunchback__669442732__20260331_124332` — 56.8%, expected reward
  - `runs/cnn-vs-hunchback__1558967398__20260331_102533` — 45.6%, actual reward
  - `runs/cnn-desert-mountain__555601805__20260331_132631` — 63.5%, expected reward
  - `runs/cnn-desert-mountain__1483962100__20260331_110842` — 59.9%, actual reward
- Key deltas vs baselines: no NormalizeObservation wrapper (train_ppo.py);
  round-number feature spans [0, 1] over 40 rounds instead of [0, 0.8];
  heat feature clipped to [0, 1].
- Rejected candidates: the two most recent runs (`cnn-1v2-firing__2024299294`
  96.6%, `cnn-1v2-locusts__1381887004` 95.3%) — near ceiling; their prepared
  configs remain (`configs/nonorm_1v2_firing.yaml`, `configs/nonorm_1v2_locusts.yaml`)
  if a 1v2 data point is wanted later. An aborted first launch of that pair
  (killed at ~3 min, healthy while running) was deleted.

## Runs

Nonorm arm (2026-08-31, queue `runs/queue__20260831_232012`), all 4/4 succeeded:

| Run | Win% | Roll50 | Duration | Baseline win% | Delta |
|---|---|---|---|---|---|
| cnn-vs-hunchback-nonorm-expected__669442732 | 37.1% | 54.0% | 1:30 | 56.8% | −19.7 |
| cnn-vs-hunchback-nonorm-actual__1558967398 | 22.3% | 26.0% | 1:25 | 45.6% | −23.3 |
| cnn-desert-nonorm-expected__555601805 | 57.0% | 70.0% | 1:20 | 63.5% | −6.5 |
| cnn-desert-nonorm-actual__1483962100 | 49.0% | 52.0% | 1:17 | 59.9% | −10.9 |

Control arm (2026-09-01, same code, `normalize_obs: true`, queue
`runs/queue__20260901_093426`), all 4/4 succeeded.

**Valid pairwise comparison** (same code/config/seed; "end" = mean
`rolling_win_pct` over the final 20% of steps — cumulative win rate averages in
early exploration and understates final skill):

| Pair | Off: end win% | On: end win% | Δ (off−on) | Off: final EV | On: final EV |
|---|---|---|---|---|---|
| vs-hunchback expected (669442732) | 45.5 | 43.9 | +1.6 | 0.47 | 0.46 |
| vs-hunchback actual (1558967398) | 29.0 | 20.4 | +8.6 | 0.33 | 0.31 |
| desert expected (555601805) | 65.2 | 82.8 | −17.6 | 0.41 | 0.60 |
| desert actual (1483962100) | 53.1 | 53.7 | −0.6 | 0.31 | 0.31 |

Draws: wrapper-on vs-hunchback-actual drew 10.7% of games vs 4.7% without.

## Results

**The baseline comparison above is INVALID — do not read the deltas as the
effect of the normalization change.** The March 31 baselines predate major
environment changes (matched config + seed, but not code):

- Apr 4 `ecaa6b7`: Princess no longer gets trapped by mountains (desert
  baselines beat a pathologically stuck opponent).
- Apr 5 `332affa`: Princess gained kick/punch physical attacks and
  heat-constrained weapon selection (vs-hunchback baselines fought a
  no-melee Hunchback).
- Apr 6–8: jump movement, +1 TMM for jumped targets, buildings/roads,
  water-run fixes, and 3 new observation channels (partial cover ×2 in the
  per-enemy groups, rubble ch29, fall risk ch30) — baselines trained on a
  smaller observation space.

All four baselines played a strictly easier game; uniformly negative deltas
were expected regardless of the normalization change. Lesson recorded: a
matched A/B must pin code, not just config + seed (the baselines' missing git
info — `GIT —` in `experiments.py list` — was the tell).

What the nonorm runs do show on their own: healthy training (win rate climbing
through the whole run, e.g. 15.5%→36% cumulative windows on
vs-hunchback-expected; stable KL ~0.002; entropy declining gradually; explained
variance improving 0.39→0.47). Removing the wrapper broke nothing.

**Amended design:** the completed nonorm runs are a valid experimental arm on
current code. The control arm reruns the same four configs/seeds on the same
code with `normalize_obs: true` (config field added for this ablation; wrapper
re-applied in train_ppo.py when set). Compare arms pairwise on final win rate,
rolling_win_pct curves, and explained variance.

## Conclusion

**Hypothesis not confirmed as stated — no consistent performance effect.**
Across four matched pairs: two near-ties (±2 pts), one clear win for removal
(+8.6 on vs-hunchback/actual), one large win for the wrapper (−17.6 on
desert/expected, where the wrapper-on run also reached a much better critic —
final EV 0.60 vs 0.41). With n=1 seed per cell, the desert-expected outlier
could be seed luck (PPO runs bifurcate; same seed does not mean same trajectory
once observations differ) or a real interaction. Post-hoc measurement of what
the wrapper actually does (verified empirically, 2026-09-01): static terrain
channels are constant per hex across episodes, so the running mean converges to
the value itself and the wrapper **erases them** (|x| ≈ 0.0005 after 400
steps), while dynamic channels survive and are amplified (values up to ±6).
Wrapper-on runs therefore trained with no static terrain encoding at all.
Candidate mechanisms for the desert win: (i) seed noise; (ii) suppressing
static channels helps (they may be redundant with the per-destination dynamic
channels and act as noise); (iii) amplification of dynamic channels
(elevation advantage, distance) helps on the one board where elevation
dominates tactics.

**Decision: keep the wrapper removed as the default.** Rationale: performance
is a wash on net, and removal wins everything else — train/eval consistency
(eval.py never normalized, so every wrapper-era eval measured a mismatched
network), stationary inputs, identical encoding across envs, simpler
checkpoints. `normalize_obs` stays available as a documented ablation switch.

Secondary lesson (recorded in Results): A/B baselines must pin code, not just
config + seed.

## Next steps

- **Desert follow-up experiment** (see
  `2026-09-01-desert-elevation-followup.md`): 3 fresh seeds × 3 arms on
  desert/expected — wrapper off (default), wrapper on, and wrapper off with
  `elevation_scale: board_max` — to separate seed noise from a real
  interaction and test the elevation-dynamic-range facet.
- Critic capacity remains the larger lever: global-average-pool bottleneck
  (unit-hex feature gather) — see 2026-08-30 review discussion.
