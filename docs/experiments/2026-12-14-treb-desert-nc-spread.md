# Trebuchet Desert under the no-contact cost: how large is the tax, and why do the two readings disagree?

> **Bottom line** — *Trebuchet Desert no-contact tax: reading spread* · kind `diagnostic` · verdict `in-progress`
> **Q:** Is the Trebuchet's nc01 tax (-8.8 W-L on env seeds 1-1,000 vs -1.6 on the box evals) past the -2.5 guard, and is the spread noise?
> **A:** Running.

Date: 2026-12-14 · Status: in-progress
Git: megamek-gym measured at the deploy **`753d2ef`** (clean detached worktree, compiled pathfinder fingerprint
`f57cc0dd3a1bc2bc` = the box's), the tree that played every game of the
[no-contact cost](2026-12-09-no-contact-cost.md) entry's readings. megamek unused (no JVM).

## Question

Direction D-005 (from [B-404](BACKLOG-archive.md#b-404)). The no-contact cost entry closed on branch 3 ("same tax")
because its Trebuchet control failed the −2.5 guard: `nc01` Δ(W − L) **−8.8** against the same-file `sbrep` on the
rule's games (env seeds 1–1,000), but **−1.6** on the box eval records of the same checkpoints (eval seeds 1, 2), −4.0
pooled. The size decides whether the 0.1 guard fails at all, and with it whether `nc01` reads branch 3 or branch 1 (the
other three cells already pass at 0.1). Two questions: (1) what is the tax at 0.1 (and 0.2) on enough games to put it on
one side of −2.5; (2) is the −8.8 / −1.6 spread sampling noise, or do the two tools play different games?

## What could differ between the readings (checked before running)

- **Checkpoints**: the same `latest.pt` (update 616) in both.
- **Tree**: the rule's reading ran on a worktree at `753d2ef`, the evals on the box image at `753d2ef`. Python 3.10
  (workstation) vs 3.12 (box): checked below by reproducing one box eval record on the workstation.
- **Settings**: both use the run's own config (cap 40, deploy-zone hash `ba2eda63870c`), greedy (`eval.py
  --deterministic` / `loss_anatomy` `select_action_greedy`). The first eval episode at seed 1 is the env-seed-1 game:
  same outcome and length on all six checkpoints (one by one step vs round count).
- **Seeding**: `loss_anatomy` resets every game with its env seed (game *k* = seed *k*, paired across checkpoints);
  `eval.py` seeds the first reset only and continues the stream, so its 1,000 games are another sample of the same
  start / dice distribution. Expected: no systematic difference, only sampling noise. One 1,000-game block's W − L has a
  standard error of ~2.5 points per checkpoint, ~1.8 per two-seed arm mean, ~2.5 on an arm-vs-base Δ: −8.8 and −1.6
  are ~2 SE apart, unremarkable for the one cell picked as the outlier of the file.

## Readings

On each Trebuchet Desert checkpoint — `sbrep` (governing baseline), `nc01`, `nc02`, plus the stored `sb1202` and `tc02`
(for the comparison of step 0 / branch 2 vs 3), seeds 9401 / 9402, 10 checkpoints — `loss_anatomy.py run --arm base`
on **fresh env seeds 1,001–3,000** (two 1,000-game blocks; 20 jobs, 6 processes, one torch thread each). With the
existing env seeds 1–1,000 records and the two box eval records, every checkpoint then has **5 blocks of 1,000 games**.
Plus one platform check: `eval.py --deterministic --seed 1 --num-episodes 1000` of `nc01` 9401 on the workstation
against the box record.

Statistic: per game +1 win / −1 loss / 0 draw; W − L in points; an arm's value = mean of its two seeds' means; Δ = arm
− `sbrep`. SE from the per-game variance, arms treated as independent (conservative: the env-seed blocks are paired).

## Prediction (committed before the new games)

- `nc01` − `sbrep` on the fresh blocks (env 1,001–3,000): about −4 (between the two readings); pooled over all five
  blocks about −4.
- Spread is sampling noise (homogeneity test below passes): 80 %.
- Guard outcome on the pooled reading: firmly failed 30 %, firmly passed 10 %, straddles −2.5 60 %.
- Workstation `eval.py` reproduces the box eval record exactly: 85 %.

## Decision rule (committed before the new games)

**Spread.** Per checkpoint, a χ² homogeneity test of W / L / D over its 5 blocks (8 df); and per arm, the Δ(W − L)
of the three readings (env 1–1,000 / env 1,001–3,000 / evals) against their SEs (χ², 2 df). All p ≥ 0.01 → the spread
is **sampling noise** (the rule's −8.8 was a tail of one block). Any p < 0.01 → **systematic**: the readings play
different games; investigate (seeding, platform check) before sizing, and the size reading below is provisional.

**Size and guard** (pooled, 5,000 games per checkpoint, `nc01` − `sbrep`, 95 % CI = ±1.96 SE):

- **A. Guard failed firmly** — CI upper bound < −2.5: branch 3 of the entry stands; the tax is the pooled value.
- **B. Guard passed firmly** — CI lower bound > −2.5: the Trebuchet's guard failure was a reading tail; on the pooled
  reading `nc01` is branch 1 (both standoff cells solved, both controls pass). Reported as overturning the entry's
  verdict: the recipe question returns to the user.
- **C. Straddles** — the CI contains −2.5: the guard is noise-limited at this sample size; the point estimate is
  quoted as the tax, branch 3 is provisional, and no further game count is proposed unless the CI half-width
  could shrink below the gap (the training-seed noise, `sbrep` − `sb1202` ±2.4 on this cell in the entry, is then the
  limit, not the games).

Beside it, read the same way and reported, not decisive: `nc02` − `sbrep`; `nc01` − `tc02` against +2.5 (branch 2 vs 3
on the pooled games); every Δ also against the stored `sb1202`.
