# Trebuchet Desert under the no-contact cost: how large is the tax, and why do the two readings disagree?

> **Bottom line** — *Trebuchet Desert no-contact tax: reading spread* · kind `diagnostic` · verdict `measured`
> **Q:** Is the Trebuchet's nc01 tax (-8.8 W-L on env seeds 1-1,000 vs -1.6 on the box evals) past the -2.5 guard, and is the spread noise?
> **A:** Noise: pooled over 5,000 games per checkpoint the nc01 tax is -3.5 W-L [-5.7, -1.3] (nc02 -5.7, time_cost 0.2 -3.6); the guard straddles, branch 3 provisional, same tax as tc02 firm.

Date: 2026-12-14 · Status: concluded (rule branch C: noise-limited)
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

## Results

Run 2026-12-14 on the workstation, worktree at `753d2ef`, compiled pathfinder `f57cc0dd3a1bc2bc`, 6 processes, one
torch thread each: 20 `loss_anatomy` jobs (10 checkpoints × env seeds 1,001–2,000 and 2,001–3,000) + one `eval.py`,
all exit 0, 5.2 min wall. Records, job script and `score.py` → `score.txt` / `scores.json` in
`runs/analysis/treb_nc_spread_1214/` (gitignored). Env seeds 1–1,000 records carried [C] from
`runs/analysis/no_contact_cost_1209/rec/` (`sbrep` / `nc01` / `nc02`), `loss_anatomy_1204/rec/` (`sb1202`) and
`desert_standoff_1208/rec/` (`tc02`); eval blocks [E] are the box records (deploy-zone hash `ba2eda63870c`, greedy,
1,000 episodes each). Everything else measured here.

### W − L by reading (two-seed mean ± SE, points)

| Arm | env 1–1,000 [C] | env 1,001–3,000 | evals [E] | **pooled** (5,000 / ckpt) | per seed pooled (9401 / 9402) |
|---|---|---|---|---|---|
| `sbrep` | +59.6 ± 1.7 | +56.3 ± 1.2 | +56.7 ± 1.2 | **+57.1 ± 0.8** | +58.7 / +55.5 |
| `nc01` | +50.9 ± 1.8 | +53.7 ± 1.3 | +55.1 ± 1.3 | **+53.7 ± 0.8** | +53.8 / +53.6 |
| `nc02` | +50.2 ± 1.8 | +51.9 ± 1.3 | +51.6 ± 1.3 | **+51.4 ± 0.8** | +50.6 / +52.3 |
| `sb1202` | +58.8 ± 1.7 | +57.6 ± 1.2 | +57.1 ± 1.2 | **+57.7 ± 0.8** | +57.7 / +57.6 |
| `tc02` | +53.2 ± 1.8 | +54.3 ± 1.3 | +53.1 ± 1.3 | **+53.6 ± 0.8** | +53.0 / +54.1 |

### Δ(W − L) against `sbrep` (95 % CI)

| Δ | env 1–1,000 | env 1,001–3,000 | evals | **pooled** | homogeneity of the 3 readings |
|---|---|---|---|---|---|
| `nc01` − `sbrep` | −8.7 | −2.6 | −1.7 | **−3.5 [−5.7, −1.3]** | χ² 5.7 / 2, p 0.058 |
| `nc02` − `sbrep` | −9.4 | −4.5 | −5.2 | **−5.7 [−8.0, −3.5]** | p 0.25 |
| `tc02` − `sbrep` | −6.4 | −2.0 | −3.7 | **−3.6 [−5.8, −1.4]** | p 0.35 |
| `sb1202` − `sbrep` | −0.8 | +1.3 | +0.4 | **+0.5 [−1.6, +2.7]** | p 0.78 |
| `nc01` − `tc02` | −2.3 | −0.6 | +2.0 | **+0.1 [−2.1, +2.3]** | p 0.35 |
| `nc02` − `tc02` | −3.0 | −2.4 | −1.5 | **−2.2 [−4.4, +0.1]** | p 0.88 |

Against the stored `sb1202` instead: `nc01` −4.0 [−6.2, −1.8], `nc02` −6.2 [−8.5, −4.0] (pooled).

### The spread is sampling noise

- Per checkpoint, W / L / D over the five 1,000-game blocks: χ² 3.6–13.7 on 8 df, **p 0.089–0.89 on all 10
  checkpoints**. Per arm, the three readings' Δ: p 0.058–0.88. No p < 0.01: by the rule the readings play the same
  game distribution and differ by sampling alone.
- The −8.8 came from both sides of one block: `sbrep`'s env 1–1,000 block is its highest (+59.6 against +57.1 pooled),
  `nc01`'s its lowest (+50.9 against +53.7). The fresh blocks split the same way the two old readings did: env
  1,001–2,000 −5.5, env 2,001–3,000 +0.2.
- **Platform check: the workstation does not reproduce the box eval record exactly** (predicted 85 %: wrong).
  `eval.py --deterministic --seed 1` of `nc01` 9401 on the workstation (Python 3.10, torch 2.10.0+cu128; the policy ran on CUDA, see the correction)
  against the box image (Python 3.12, torch 2.10.0 CPU wheel), same commit and pathfinder: episodes 1–337 identical,
  episode 338 differs and every later one with it (`eval.py` continues one seeded stream, so one changed game shifts all
  that follow); W − L +53.5 against the box's +55.6, within one SE. Most likely a near-tie in the greedy argmax resolved
  differently by the two torch builds [I, not traced]. It does not bear on the spread (each tool's games come from the
  same distribution; the rule's env-seed reading was on the workstation for every arm alike), but box eval records
  are only reproducible on the box image.
  *Correction (2026-12-15, T-198):* not the platform. The workstation eval ran on CUDA (`eval.py --cuda` defaulted
  on; the job script did not pass `--cuda false`): replayed on CUDA it gives the workstation record exactly, on the CPU
  (one or eight torch threads, AVX2 kernels, another PYTHONHASHSEED) the box record exactly through episode 340. Two
  greedy near-ties flip on the GPU (episodes 296 and 337, CPU logit gaps 4e-4 and 2.3e-5); the second moves the stream.
  `eval.py` now runs on the CPU by default, records its `device`, and seeds every episode (`--seeding episode-streams`).

### Decision rule: which branch fired

- **Spread: sampling noise** (all p ≥ 0.01).
- **Size: C, straddles.** `nc01` − `sbrep` pooled **−3.5, 95 % CI [−5.7, −1.3]** contains −2.5: the point estimate
  fails the guard by 1.0, the guard is noise-limited. Branch 3 of the entry is **provisional** on the Trebuchet's guard.
- Beside it: `nc02` fails the guard firmly (−5.7 [−8.0, −3.5]). "Same tax" holds firmly where it can be tested:
  `nc01` − `tc02` +0.1 [−2.1, +2.3] excludes the +2.5 that branch 2 needs, and `tc02`'s own tax on this cell is
  −3.6 pooled (the entry's −6.4 was the same high `sbrep` block). So the 0.1 cost taxes the Trebuchet about as much
  as `time_cost` 0.2 does — about −3.5 W − L, not −8.8 — and 0.2 about −5.7.
- **No further games proposed** (the rule's C condition): the eval CI half-width is 2.2 at 5,000 games per checkpoint
  and the gap 1.0, so ~5× the games would be needed, and the training-draw spread is already larger than that:
  `sbrep`'s two seeds differ by 3.2 pooled (SE 1.1 each), so with two training seeds per arm the Δ carries a
  training-seed SE of roughly 1.5–2 that more eval games do not shrink. *Correction to the pre-registration:* it
  quoted `sbrep` − `sb1202` ±2.4 as this cell's training noise; that was the Jenner's figure, the Trebuchet's is +0.5
  pooled (+0.8 in the entry).

### Predictions scored

- `nc01` − `sbrep` fresh blocks about −4: **−2.6** (closer to the evals than predicted); pooled about −4: **−3.5**, right
  within 0.5.
- Spread is noise (80 %): right.
- Guard outcome: straddles (60 %) **fired**; firmly failed 30 %, firmly passed 10 %.
- Workstation `eval.py` reproduces the box record exactly (85 %): **wrong** (identical through episode 337).

## Conclusion

The two readings disagree by sampling noise: the rule's env seeds 1–1,000 caught `sbrep` high and `nc01` low on the
same block. On 5,000 games per checkpoint the Trebuchet's tax at 0.1 is **−3.5 W − L [−5.7, −1.3]**, at 0.2 −5.7
[−8.0, −3.5]; `time_cost` 0.2's is −3.6. The 0.1 guard fails on the point estimate by 1.0 but is noise-limited, so the
entry's branch 3 is provisional on that cell; its substance — the per-round form taxes the Trebuchet as `time_cost`
does (+0.1 between them) — is firm. For the design decision the user has open (no-contact cost as the stall price vs a
grace period, B2): the price of `nc01` on the one taxed control is about 3.5 W − L, a third of the −8.8 quoted, set
against UrbanMech / Hunchback standoffs solved and the Jenner +6.9 (2026-12-09 readings, not re-read here).

## Next steps

None proposed from this file (rule C). D-004 (scripted pace) and D-013 (grace period) already ask whether the
remaining ~3.5 can be removed.
