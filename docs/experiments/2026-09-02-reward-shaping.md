# Reward shaping battery: does dense shaping drown the win/loss objective?

> **Bottom line** — *Reward shaping battery* · kind `experiment` · verdict `rejected`
> **Q:** Does dense reward shaping drown the win/loss objective?
> **A:** No: shaping is most of the return but load-bearing; raising the win/loss scale hurts monotonically (mirror 64.9 to 49.8) and potential-based shaping collapses vs Hunchback. Defaults unchanged.

Date: 2026-09-02 · Status: concluded (2026-09-03)
Git: megamek-gym `3b0a9ae` + the (then-uncommitted) shaping implementation — `win_loss_scale`/`potential_shaping` config fields, `PotentialShapingReward` — committed together with this conclusion; megamek `—` (no Java changes)

## Hypothesis

The training return is win/loss (±1, draw −0.5) plus dense shaping whose
episode sums are several times larger (a 1k-step random-policy smoke showed
`reward/win_loss_share` ≈ 0.14). If shaping dominates, the agent is
near-optimal for the *wrong* objective — a third explanation for win-rate
plateaus besides the dice/map ceiling and the optimizer. Two mechanisms are
suspected, tested by two treatments against a shared control:

1. **Magnitude**: the terminal outcome term is simply outvoted. Raising
   `win_loss_scale` (5, 20) should improve end win rate if so; the value
   function must re-scale, and the sparser effective early signal may slow
   initial learning (judge end-of-run only).
2. **Suitability**: RangeAdvantage and Cover pay per step for *holding*
   position, so lingering at favorable range out-earns a fast kill — an
   incentive against winning. Converting them to potential-based shaping
   `γΦ(s') − Φ(s)` (Ng et al. 1999; `potential_shaping: true`) removes the
   length incentive while keeping the positional gradient, and is
   policy-invariant in theory. If lingering is the live failure mode, this arm
   should shorten winning games and lift win rate without any scale change.

**Prediction if shaping-domination is false:** all arms tie the control
(within seed spread) and `reward/win_loss_share` on the control confirms the
share is low anyway — the plateau explanation shifts back to
ceiling-vs-optimizer (the search oracle backlog row).

Also settles backlog experiment 1 for free: the wl1 control arms are a
default-composition rerun with the per-component logging (added 2026-09-02),
giving the `reward/win_loss_share` read on a plateaued baseline.

## Setup

- Arms (per matchup, 3 fresh seeds 9301/9302/9303 each):
  - **wl1** — control: `win_loss_scale: 1.0`, step shaping (current default)
  - **wl5** — `win_loss_scale: 5.0`
  - **wl20** — `win_loss_scale: 20.0`
  - **pot** — `potential_shaping: true`, `win_loss_scale: 1.0`
- Setups (both Woodland, `reward_mode: actual` — the composition the backlog
  rows target; RangeAdvantage only exists in actual mode):
  - **Trebuchet mirror** (`shape_mir_*`) — "default config" matchup
  - **vs-Hunchback** (`shape_hb_*`)
- Base: `configs/vf_hb_025_s1.yaml` conventions (3M steps, 38 envs, γ=0.9,
  vf_coef 0.25, randomize_start) with `reward_mode: actual` and the
  matchup/arm/seed deltas. `draw_penalty` scales with `win_loss_scale`
  (draw stays half a loss).
- Configs: `configs/shape_{mir,hb}_{wl1,wl5,wl20,pot}_s{1,2,3}.yaml` (24 runs)
- Queue: `configs/queue_reward_shaping.yaml`
  (`poetry run python train_queue.py configs/queue_reward_shaping.yaml --parallel 2`),
  interleaved by seed so partial results cover all arms early.
- Metrics:
  - End win rate = mean `rolling_win_pct` over final 20% of steps (primary).
  - `reward/win_loss_share` per arm — confirm the share actually moved
    (wl5/wl20) and read the control's baseline share (experiment 1).
  - `reward/shaping_total` vs game length on the pot arm — should no longer
    scale with length.
  - `charts/game_rounds` — pot arm predicted to shorten winning games.
  - Health checks: entropy, approx-KL, explained variance (wl20 stresses the
    critic's re-scaling; a collapsed EV there flags a value-scale problem,
    not an objective answer).

## Runs

Queue `runs/queue__20260902_141624`, 24/24 succeeded (~26h elapsed including an
interrupt/resume; ~8h wall in the resumed session, 2 lanes).

| Run | Seed | Steps | Games | Win% | Roll50 | Config delta |
|---|---|---|---|---|---|---|
| cnn-mir-wl1__930{1,2,3} | 9301–3 | 2.9M | 372–381k | 58.7–58.8% | 62–70% | control |
| cnn-mir-wl5__930{1,2,3} | 9301–3 | 2.9M | 370–390k | 54.4–55.7% | 54–60% | win_loss_scale=5 |
| cnn-mir-wl20__930{1,2,3} | 9301–3 | 2.9M | 368–370k | 43.1–45.3% | 44–66% | win_loss_scale=20 |
| cnn-mir-pot__930{1,2,3} | 9301–3 | 2.9M | 366–385k | 56.3–59.4% | 62–66% | potential_shaping |
| cnn-hb-wl1__930{1,2,3} | 9301–3 | 2.9M | 161–185k | 22.6–23.4% | 34–40% | control |
| cnn-hb-wl5__930{1,2,3} | 9301–3 | 2.9M | 115–118k | 10.0–11.1% | 10–14% | win_loss_scale=5 |
| cnn-hb-wl20__930{1,2,3} | 9301–3 | 2.9M | 107–110k | 5.8–6.2% | 0–4% | win_loss_scale=20 |
| cnn-hb-pot__930{1,2,3} | 9301–3 | 2.9M | 114–117k | 10.0–11.6% | 14–16% | potential_shaping |

(Win% cumulative; the metric below is end-of-training.)

## Results

End win = mean `charts/rolling_win_pct` over final 20% of steps; wl share =
mean `reward/win_loss_share` over final 20%; draws% and rounds show the
stalling mechanism.

**Trebuchet mirror:**

| Arm | s9301 | s9302 | s9303 | Mean end win | wl share | draws% | rounds | EV | entropy |
|---|---|---|---|---|---|---|---|---|---|
| wl1 (control) | 64.5 | 64.5 | 65.7 | **64.9** | 0.13 | 0.8 | 7.9 | 0.29 | 2.6 |
| wl5 | 61.0 | 63.4 | 61.3 | **61.9** | 0.43 | 0.8 | 7.7 | 0.33 | 2.9 |
| wl20 | 50.7 | 51.2 | 47.5 | **49.8** | 0.77 | 0.9 | 8.1 | 0.38 | 4.2 |
| pot | 65.3 | 62.5 | 64.8 | **64.2** | 0.15 | 0.8 | 7.9 | 0.27 | 2.7 |

**vs-Hunchback:**

| Arm | s9301 | s9302 | s9303 | Mean end win | wl share | draws% | rounds | EV | entropy |
|---|---|---|---|---|---|---|---|---|---|
| wl1 (control) | 29.2 | 29.7 | 31.2 | **30.1** | 0.12 | 5.2 | 16.0 | 0.33 | 3.2 |
| wl5 | 12.3 | 14.0 | 11.7 | **12.7** | 0.39 | 26.9 | 28.5 | 0.31 | 3.1 |
| wl20 | 4.7 | 4.7 | 5.0 | **4.8** | 0.73 | 37.6 | 32.8 | 0.34 | 3.2 |
| pot | 14.7 | 11.3 | 9.9 | **11.9** | 0.16 | 28.7 | 29.3 | 0.19 | 3.2 |

- **Experiment 1 (return composition)**: on the trained control,
  `reward/win_loss_share` ≈ **0.125** on both matchups — win/loss is ~1/8 of
  the return's magnitude, confirming shaping dominates the objective
  (prediction ≪ 0.5 was correct).
- **Dose delivered**: wl share moved 0.13 → 0.43 → 0.75 across the scale arms,
  so the sweep tested exactly the intended manipulation.
- **Both treatments hurt, monotonically in dose.** No critic pathology: EV is
  flat-to-*higher* at wl20, so the value function re-scaled fine — the losses
  are behavioral, not optimization blow-ups.

## Conclusion

**Rejected — the objective-mismatch accounting is real, but the "fix" makes
the agent worse. The dense shaping is load-bearing: it is the engagement
curriculum, not a distortion to be removed.**

Two distinct failure mechanisms, both informative:

1. **Stalling for the draw (vs-Hunchback, wl5/wl20/pot).** With draw =
   −0.5·scale and loss = −scale, fighting is objective-optimal only when
   P(win) ≳ 0.25. Against the stronger Hunchback the early policy is far below
   that, so the *rational* policy under a terminal-dominated objective is to
   flee and draw — and that is precisely what PPO learned: draws 5% → 27% →
   38%, mean rounds 16 → 29 → 33 (toward the 40-round cap), end win 30 → 13 →
   5. PPO optimized the modified objective correctly; the objective stopped
   asking for wins. Under the default objective, the damage/range shaping is
   what supplies the gradient toward contact that eventually makes winning
   learnable.
2. **Credit-assignment degradation (mirror, wl20).** No stalling (draws flat
   at 0.8%, rounds flat at 8), but end win still drops 15 points and entropy
   rises 2.6 → 4.2: a single ±20 terminal pulse across an 8-round game at
   γ=0.9 yields much noisier per-decision advantages than dense shaping, and
   the policy stays visibly less decided.
3. **Potential shaping is theory-clean but curriculum-blind.** On the mirror
   (where engaging is already favorable) it ties the control (64.2 vs 64.9 —
   the Ng-invariance behaves as advertised). Vs the Hunchback it collapses to
   the wl5 level (11.9) with the same stalling signature: `γΦ(s')−Φ(s)` pays
   nothing for *staying* engaged, and since DamageDelta is net-negative
   against a superior brawler, avoidance becomes a stable local optimum. The
   per-step "holding" payment the backlog called a bias was functioning as the
   incentive to remain in contact. Invariance guarantees concern the optimal
   policy, not the trajectory of an on-policy learner that must first find
   engagement.

Defaults unchanged: `win_loss_scale: 1.0`, `potential_shaping: false` (both
fields kept as ablation switches).

## Next steps

- **Plateau explanation shifts back to ceiling-vs-optimizer** — the
  search-oracle + per-decision-regret diagnostic (backlog) is now the priority
  probe.
- **Shaping anneal (backlog) survives, with tempered expectations**: early
  shaping is demonstrably necessary, and control's end P(win) vs the Hunchback
  (~0.30) sits barely above the ~0.25 stall threshold, so decaying shaping
  late risks re-triggering the draw attractor. If run, watch `draws%` as the
  failure signature.
- A softer variant worth considering before anneal: reduce (not zero) the
  draw penalty asymmetry or add a small per-round time cost, making stalling
  less attractive at any scale.
