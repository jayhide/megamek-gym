# Linear entropy anneal on the new Princess: does D-015's gain hold on other units?

> **Bottom line** — *Entropy anneal on the new Princess (D-029)* · kind `experiment` · verdict `confirmed`
> **Q:** Does the linear `ent_coef` anneal (0.05 → 0.005) still beat a constant-0.05 control against the post-`66c6f3b` Princess, on three cells D-015 did not use?
> **A:** Holds by the rule: pooled +2.8 win / +5.7 W − L over 4 valid pairs, carried by the Locust (+5.3; control 3.3 nats); Preta +0.3, Hunchback −0.2 (invalid: control already 0.6 nats). Adopt at the batch retrain.

Date: 2026-12-16 · Status: **concluded 2026-12-16 — holds** (box, master `ede0a2a`, `runs/queue__20261216_123718`, 12:37–20:59 UTC)
Git: megamek-gym = master at dispatch (≥ `4dbd0a1`: the port batch `66c6f3b` + the `ent_coef_end` key from `d4ba66f`),
recorded per run in `run.json`; megamek unchanged (no Java).

## Question

Direction D-029, following [D-015](2026-12-15-ent-coef-anneal.md). D-015 confirmed `lin` (`ent_coef_end: 0.005`,
linear from the first update) at pooled +3.09 win / +6.24 W − L over Jenner Desert, Jenner Woodland and Trebuchet
Desert × 2 seeds, every seed pair positive, but (a) against the Princess before the upstream port batch merged at
`66c6f3b` (defensive posture, hold credit, new long-range targets, fewer kicks and sprints), (b) on two units only, and
(c) with one seed pair (Jenner Desert 9402, +7.95) carrying much of the pool: without it +2.12. The user decides
whether `ent_coef_end` goes into the recipe at the batch retrain (STATE "Waiting on the user" 15). **Does the gain hold
against the new Princess on three other units?**

What a result changes: *holds* → the recommendation to adopt `ent_coef_end: 0.005` at the batch retrain is made
without a constant twin; *does not hold* → recommend not adopting it, `SUMMARY.md` records the anneal as not
replicated; *inconclusive* → adopt only with a constant twin on a few cells of the retrain (D-015's recommendation
stands). Opponent-agnostic: an optimizer setting (CLAUDE.md design rule).

**Why training, not a cheaper form:** the mechanism is what the policy and critic learn from lower-entropy rollouts;
D-015's frozen checkpoints played against the new Princess would measure staleness, not the anneal (`SUMMARY.md`). The
predicted result is not "no change" (below).

**Already answered?** No. No entry after D-015 trains with the key; the port batch changed every seeded game.

## Cells, arms, seeds

No Downtown (its passive-start list is stale against the new Princess, T-400), no reply block (the reply oracle is
2.5x slower right now, T-590; the recipe's reach block is kept), none of D-015's cells, one cell per unit not yet
measured, low draws (so a change reads as wins and losses, not standoff draws; the Desert cells of these units draw
19–36 % or bifurcate):

| Cell | `sb1202` greedy, two seeds (old sim `39f3d84`) | Draws | `sb1202` wall (8 lanes) |
|---|---|---|---|
| Locust LCT-1V Woodland | 77.6 / 77.4, 73.5 / 77.9 (76.6) | 0.4 % | 6.5 / 6.7 h |
| Preta C-PRT-O Invictus Woodland | 80.0 / 81.3, 81.1 / 81.4 (81.0) | 4.5 % | 3.9 / 4.1 h |
| Hunchback HBK-4G Woodland | 79.1 / 77.6, 78.2 / 78.7 (78.4) | 2.4 % | 3.2 / 3.0 h |

The `sb1202` numbers are context only (another sim and Princess); every comparison is same-file.

Arms, one config key apart (`configs/ent_anneal_1216/<cell>_<arm>_s<1|2>.yaml` = the cell's `sb1202` config,
`configs/open_board_retrain_1202/<cell>[_s9402].yaml`, with `exp_name cnn-mir-<cell>-<arm>-ea1216`):

- `const`: unchanged, `ent_coef` 0.05 throughout: the same-file control.
- `lin`: `ent_coef_end: 0.005` (D-015's confirmed arm). `late` is not repeated (rejected in D-015).

Seeds 9401 and 9402 per cell and arm (seeded trainer: each `lin` run shares its first update's rollout with the
same-seed `const`). 3M steps each (38 envs × 128 steps × 616 updates). Evals: 2 × 1000 deterministic greedy episodes
per run, eval seeds 1 and 2, the run's own config, chained in `configs/queue_ent_anneal_1216.yaml` (36 entries).

## Hypothesis and decision rule (committed before any run)

**Prediction.** It holds, smaller: pooled `lin` +2.0 win / +4 W − L, every cell positive. In D-015 the gain grew with
the control's final entropy (Jenner Desert 4.1 nats → +4.8, Jenner Woodland 2.1 → +3.3, Trebuchet Desert 1.6 → +1.2);
the Woodland cells of other units probably end near 2 nats, so about +2 each, the Locust (fast, many reachable hexes)
the largest. `lin`'s final entropy at least 1 nat below the control on every run (D-015: 1.1–2.7).

**Metric.** Per run, greedy win % = mean of the two 1000-game evals; W − L and draws the same way. Entropy = mean of the
last 20 updates (`run.json` `scalar_summary`, `losses/entropy`). Per cell, Δ = mean over the two seeds of
(`lin` − `const`, same seed).

1. **Validity, per cell.** Valid when `lin`'s final entropy is at least 0.5 nats below the same-seed `const` run's on
   both seeds. An invalid cell is reported (per seed, with its Δ) and leaves the pool.
2. **Pool**: mean Δ over the valid cells' seed pairs. Fewer than 2 valid cells: **inconclusive**.
3. **Harm check, every cell**: no cell's Δwin ≤ −2 (valid or not).

- **Holds**: pooled Δwin ≥ +1.5 **and** pooled Δ(W − L) ≥ +3 **and** at most one valid seed pair with Δwin ≤ 0
  **and** the harm check holds.
- **Does not hold**: pooled Δwin ≤ +0.5, or the harm check fails (any cell Δwin ≤ −2; pooled ≤ −2.5 recorded as
  harmful).
- **Inconclusive**: anything between.

The bar is lower than D-015's +2.5 on purpose: this is a replication of a sign and a rough size, one arm against one
control, not a second shot at a discovery. Noise: a seed-pair difference has sd ~2.7 (D-015 "Noise"), the mean of six
~1.1: +1.5 is ~1.4 standard errors, +0.5 under half. Reported per seed and per cell, never only pooled; an arm whose
draw share rises ≥ 5 points on a cell is named. Descriptive only (not part of the rule): the 12-pair pool over both
files, D-015 and this one, with the caveat that the Princess differs between them.

## Cost

`sb1202` per-run wall (8 lanes busy, sim `39f3d84`): Locust Woodland 6.6 h, Preta Woodland 4.0 h, Hunchback Woodland
3.1 h. D-015's Jenner Woodland ran 1.28x its `sb1202` time on `45d7dae`; the new Princess makes games against a random
policy ~25 % longer (STATE), so assume 1.4x: Locust ~9.2 h, Preta ~5.6 h, Hunchback ~4.3 h. 12 runs ≈ 77 training
lane-h + ~3 eval lane-h ≈ 80 lane-h; longest-first on 8 lanes: the four Locust and four Preta runs start together, the
Hunchback runs follow the Preta, ≈ **10–11 h** wall (up to ~13 h if the factor is 1.6x).

## Dispatch

Box idle on `45d7dae`, inbox empty (2026-12-16 12:33 UTC). Deploy master (`git push box master`, then
`docker compose restart queue`: no Dockerfile / lockfile change since `45d7dae`, only `pyproject.toml`'s pytest
`addopts`, so no image rebuild; the container's start command rebuilds the compiled pathfinder for the deployed
sources). Smoke: `configs/docker_smoke.yaml` through the inbox, its `run.json` must show the new commit and
`pathfind.form: compiled`. Then the queue file as `99zd-ent-anneal-np.yaml`.

## Runs

- 2026-12-16 12:35 UTC: master `ede0a2a` deployed (daemon restarted, compiled pathfinder rebuilt, fingerprint
  `7d55dd13c9a9a99e`); smoke `docker-smoke__1476440972__20261216_123537` completed on `ede0a2a`, `pathfind.form: compiled`.
- 2026-12-16 12:37 UTC: dispatched as `99zd-ent-anneal-np.yaml`, queue `runs/queue__20261216_123718`; 8 lanes (4 Locust,
  4 Preta) on `ede0a2a`, compiled. At update 11–14: Locust ~114 SPS, ETA ~7.1 h; Preta ~145 SPS, ETA ~5.6 h; the
  Hunchback runs follow the Preta: queue drain ≈ 23:00 UTC.

- 2026-12-16 20:59 UTC: queue drained, all 36 entries succeeded (12 runs completed, 616 updates each; 24 evals). Every run
  and eval on `ede0a2a` (clean), compiled pathfinder, deploy-zone hash `ba2eda63870c` in every eval. Wall 8.4 h (estimate
  10–11 h): Locust 6.6–6.8 h, Preta 5.3–5.4 h, Hunchback 2.7–2.8 h per run (estimate 9.2 / 5.6 / 4.3).

## Results

Greedy win % / L / draws / W − L = mean of the two 1000-game evals (eval seeds 1, 2); entropy = mean of the last 20
updates (`run.json` `scalar_summary`, `losses/entropy`). Δ = `lin` − `const`, same cell and seed.

| Cell | Seed | `const` W / L / D / W−L / ent | `lin` W / L / D / W−L / ent | Δwin | ΔW−L | Δent |
|---|---|---|---|---|---|---|
| Locust Woodland | 9401 | 75.60 / 23.15 / 1.25 / 52.45 / 3.29 | 79.50 / 19.40 / 1.10 / 60.10 / 0.87 | +3.90 | +7.65 | −2.43 |
| Locust Woodland | 9402 | 74.75 / 23.75 / 1.50 / 51.00 / 3.32 | 81.40 / 17.80 / 0.80 / 63.60 / 0.70 | +6.65 | +12.60 | −2.62 |
| Preta Woodland | 9401 | 84.95 / 13.40 / 1.65 / 71.55 / 1.07 | 86.35 / 11.05 / 2.60 / 75.30 / 0.26 | +1.40 | +3.75 | −0.82 |
| Preta Woodland | 9402 | 86.45 / 11.10 / 2.45 / 75.35 / 0.84 | 85.65 / 11.70 / 2.65 / 73.95 / 0.22 | −0.80 | −1.40 | −0.63 |
| Hunchback Woodland | 9401 | 80.25 / 17.40 / 2.35 / 62.85 / 0.59 | 81.05 / 16.70 / 2.25 / 64.35 / 0.15 | +0.80 | +1.50 | −0.45 |
| Hunchback Woodland | 9402 | 81.30 / 16.70 / 2.00 / 64.60 / 0.64 | 80.10 / 17.50 / 2.40 / 62.60 / 0.20 | −1.20 | −2.00 | −0.44 |

Per cell (mean of the two seed pairs, Δwin / ΔW − L): Locust +5.28 / +10.13, Preta +0.30 / +1.18, Hunchback −0.20 /
−0.25.

The rule, step by step:

1. **Validity.** Locust (Δent −2.43 / −2.62) and Preta (−0.82 / −0.63) are valid. **Hunchback is not**: its control
   ends at 0.59 / 0.64 nats and `lin` only 0.45 / 0.44 below it, under the 0.5 bar on both seeds; it is reported
   (Δwin −0.20) and leaves the pool.
2. **Pool (two valid cells, four seed pairs):** Δwin **+2.79**, ΔW − L **+5.65**; one pair at Δwin ≤ 0 (Preta 9402,
   −0.80), the most the rule allows.
3. **Harm check:** no cell at Δwin ≤ −2 (lowest Hunchback −0.20, invalid; no pair below −1.20). No draw share moves
   by 5 points (largest +0.95).

**Holds** (+2.79 ≥ +1.5, +5.65 ≥ +3, one pair ≤ 0, harm check holds). Per the committed consequence: recommend adopting
`ent_coef_end: 0.005` at the batch retrain without a constant twin.

**What the pool hides.** The Locust carries it: without it the valid pairs average +0.30, and all six pairs +1.79 /
+3.68. The gain tracks the control's final entropy, as in D-015: Locust 3.3 nats → +5.3, Preta 1.0 / 0.8 → +0.3,
Hunchback 0.6 → −0.2 (D-015: Jenner Desert 4.1 → +4.8, Jenner Woodland 2.1 → +3.3, Trebuchet Desert 1.6 → +1.2). Where
the constant-coefficient policy is already near-deterministic the anneal does nothing measurable, and nowhere does it
cost (worst pair −1.20, inside a seed-pair sd of ~2.7). Descriptive (Princesses differ between the files): all 12
pairs of D-015 + D-029 pool to +2.44 win / +4.96 W − L, 9 of 12 positive.

**Against the prediction.** Predicted pooled +2.0 / +4, every cell positive, the Locust the largest, `lin` ≥ 1 nat
below control on every run. Right on the pool's size and on the Locust; wrong on "every cell positive" (Preta +0.3,
Hunchback −0.2: ≈ 0) and on the entropy (Preta and Hunchback controls ended at 0.6–1.1 nats, far lower than the
~2 nats assumed, so the anneal had little to remove: 0.4–0.8). Cost overestimated: the new Princess did not slow these
cells by 1.4x (Locust 1.02x, Preta 1.35x, Hunchback 0.88x `sb1202`).

## Conclusion

Against the new Princess, the linear anneal (0.05 → 0.005) gains where the constant-coefficient policy ends with
entropy to spare (Locust Woodland +5.3 win / +10.1 W − L, both seeds) and is neutral where it does not (Preta,
Hunchback Woodland, about 0, no harm). The committed rule reads **holds**. With D-015 it has gained or been neutral on
six cells, harmed none, and its size follows the control's final entropy. Recommendation to the user (STATE 15):
adopt `ent_coef_end: 0.005` in the batch retrain's recipe, no constant twin needed.

## Next steps

- User decision: `ent_coef_end: 0.005` in the recipe (STATE "Waiting on the user" 15). No follow-up direction: the
  open question was the replication, and the entropy dependence is already the D-015 reading.
