# Linear entropy anneal on the new Princess: does D-015's gain hold on other units?

> **Bottom line** — *Entropy anneal on the new Princess (D-029)* · kind `experiment` · verdict `in-progress`
> **Q:** Does the linear `ent_coef` anneal (0.05 → 0.005) still beat a constant-0.05 control against the post-`66c6f3b` Princess, on three cells D-015 did not use?
> **A:** Running.

Date: 2026-12-16 · Status: in-progress (box; dispatch below)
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

## Results

## Conclusion

## Next steps
