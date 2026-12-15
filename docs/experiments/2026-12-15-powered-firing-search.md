# Powered firing search: per-state plan choice against the best fixed rule

> **Bottom line** — *Powered firing search vs the best fixed rule* · kind `diagnostic` · verdict `in-progress`
> **Q:** With enough rollouts to resolve it, does choosing the firing plan per state by search beat the best fixed firing rule, and by how much?
> **A:** Paused at a partial reading (memory reap): Hunchback search − base −2.4 ± 0.9 (170 g, no gain resolved), Jenner −0.2 ± 1.8 (60 of 200 g, bound 3.4 just above +3). Picks' +0.12 margins re-score to ~0.

Date: 2026-12-15 · Status: paused 2026-12-15 at a partial reading (search jobs stopped by the session's low-memory reaper; not restarted without the director's word)
Git: megamek-gym sim at `0cb7b99` (clean `git worktree`, compiled pathfinder built there); tool
`tools/analysis/fire_variants.py` with the `--search-base` / `--rescore-rollouts` / `--games`
options of this entry; no Java

## Hypothesis

The [firing-headroom entry](2026-11-25-firing-headroom.md) found a fixed-rule gain on the Jenner
(`cool`: heat tolerance capacity − heat instead of Princess's capacity − heat + 5), confirmed at
+3.7 ± 1.2 pooled on the retrained movers ([heat tolerance, all units](2026-11-28-heat-tolerance-all-units.md)),
and no fixed rule better than the automatic plan on the Hunchback. Its per-decision search over
five rules (12 rollouts) read +7.0 ± 5.0 on the Jenner, −1.5 ± 4.6 on the Hunchback: it could not
say whether a per-state choice adds anything over the best fixed rule. That number decides
between a small scalar firing action (a heat-tolerance setting) and a full firing action space.

**Why the old reading could not resolve +3.** Its SE (4–5 points) is the SE of 200 live game
outcomes, not of the rollouts: once the searched plan differs from the base plan the dice streams
part and the paired games are nearly independent, so SE ≈ √(2p(1−p)/200) ≈ 4 points whatever the
rollout count. More rollouts make the search a better policy; they do not make its live reading
sharper. Resolving +3 from live outcomes alone needs ~2,000 search games.

**Instrument (the noise model).** The search is a one-step policy improvement over a base rule
π: at each RL decision it fires, for this round only, the plan whose rollouts score best, and π
afterwards. By the performance-difference lemma, E[outcome(search)] − E[outcome(π)] = E over the
search's own games of Σ_t A_π(s_t, pick_t). So each switch is **re-scored**: the pick and the
base, on fresh common rollout seeds (48 each), independent of the seeds that chose it. That
estimate never changes the pick, so it is unbiased for A_π(s, pick) and carries no winner's
curse; on decisions where the base is kept A = 0 exactly. Per game, the sum of the re-scored
advantages is an unbiased estimate of the game's search − base difference, with rollout noise in
place of game-outcome noise. Rollouts run to the game's end (the 40-round game cap binds before
the 40-round rollout cap) with the frozen mover and Princess, i.e. they are draws from the true
sim dynamics; the estimate is exact in expectation for this sim.

- **Stage 1 (the pick):** per RL decision, the plans of {princess, alpha, cool, neutral,
  hold_ammo} on this round's state (variants with the same plan share one score), 48 rollouts per
  distinct plan on common seeds, W − L; the base is kept unless another plan scores strictly
  better.
- **Stage 2 (the re-score):** for a switch, pick vs base on 48 fresh common seeds; per-decision
  advantage in win share and in W − L.
- **Base = the best fixed rule, fixed before any game:** Jenner `cool` (the measured fixed
  gain), Hunchback `princess` (no fixed rule beat it). Every rollout after its first round fires
  the base, so the search is an improvement over the best fixed rule itself, and the comparison
  is search − best fixed rule directly.
- The winner's curse shows as the gap between the stage-1 margin of a switch and its stage-2
  advantage; it is reported, not corrected (it costs the search policy quality, it does not bias
  the measurement).

**Cells.** Jenner mirror Woodland (`cnn-mir-jenner-woodland-sb1202__9401__20261203_102719`) and
Hunchback mirror Woodland (`cnn-mir-hbk-woodland-sb1202__9401__20261204_024053`), the current
scoreboard movers (sim `609ff52`, trained with the automatic plan), seed 9401 only.

**Arms per cell.** `search` (base as above, 48 + 48 rollouts) on games 1000–1199 (200 games);
fixed `princess` and `cool` on games 1000–1999 (1,000 games, the first 200 paired with search).
Workstation, 6 processes, one torch thread each.

**Expected standard errors (before any game; checked in Results).**

- Re-scored search − base (win share): per switch, var ≈ 2p(1−p)/48 ≈ 0.009 (common seeds help
  little: the dice part in the first round), SE ≈ 0.09; with ~2–4 switches per Jenner game and
  fewer on the Hunchback, per-game SD ≈ 0.15–0.2, **SE ≈ 1.0–1.5 points over 200 games** (W − L:
  about 1.5–2.5).
- Live search − base, paired on 200 games: **≈ 4 points** (as before).
- Fixed `cool` − `princess`, 1,000 paired games: **≈ 1.8–2.2 points**.

**Predictions.** Jenner: re-scored gain +0.5 to +2.5 over `cool` (a per-state choice among five
rules adds little to the best heat rule; most switches are among heat levels); Hunchback: 0 to
+1.5 over `princess`. Live readings agree with the re-scored ones within their SE. Stage-1
margins of switches at least twice their re-scored advantage (winner's curse).

**Decision rule** (per cell; Δ = re-scored search − base in win points, s its SE; "material" =
+3 points, the effect the old reading could not resolve):

- **No material gain** (argues for the small scalar action): Δ + 2s < 3 in both cells.
- **Gain** (argues for a fuller firing action, sized by Δ): Δ − 2s > 0 and Δ ≥ 3 in at least one
  cell; the report names the cell and which picks (heat-axis variants or `hold_ammo`) carry it,
  since a heat-axis gain is still within reach of a per-round heat setting.
- **Inconclusive** otherwise.
- **Validity checks**: the live search − base difference must agree with Δ within 2 × its SE, or
  the estimator is reported as broken and the rule is not applied. If the fixed arm shows the
  non-base rule better than the base by more than 2 SE (the base was not the best fixed rule on
  these movers), Δ is reduced by that fixed difference before the rule is applied.

What a result would not show: the search chooses among five scripted rules, not weapon by weapon
or twist / flip, and the rest of the game fires the base. A null bounds what a per-state choice
among *these* rules adds for *these* frozen movers; it does not bound weapon-level selection or a
firing policy co-trained with movement. A gain is a lower bound for the same reasons.

## Setup

- Sim: clean `git worktree` at master `0cb7b99`, compiled pathfinder built there
  (`tools/build_pathfind.py --build-lib`), `runs/` symlinked; the main checkout's interpreter.
- Tests: `tests/test_fire_variants.py` (search over its base alone is the base game; re-score
  only on switches, seeded, summed per game; unknown base refused).

## Runs

No training. 2026-12-15, workstation, ≤ 6 processes, clean worktree at `0cb7b99` (master has since
merged the sim-fixes-1215 / overshoot branches; these numbers are from `0cb7b99`). Fixed arms:
4 × 1,000 games, complete (04:10–04:13). Search: 10-game chunks through a ≤ 6-process dispatcher
from 04:10 PST; a pilot measured ~150 s per Jenner search game. At ~04:36 the kernel OOM-killed one
Jenner chunk (the machine's 27 GB were full with other agents' JVMs and runs), and before 05:28 the
session's low-memory reaper stopped the dispatcher and its children: the Jenner chunks of games
0–59 were lost, and the Jenner 120–199 and Hunchback 170–199 chunks never started. **Done:**
Hunchback games 1000–1169 (170 of 200), Jenner games 1060–1119 (60 of 200). Measured chunk times:
Hunchback 93–687 s per 10 games, Jenner 969–2,112 s per 10 games (the long ones under memory
pressure). Resume (completed chunks are skipped): `./dispatch.sh resume.txt` in the session
scratchpad `d009/`, ~1 h at 6 processes. Per-game records in the session scratchpad (not kept).

## Results (partial: Jenner 60 / 200, Hunchback 170 / 200 search games)

### Fixed rules, 1,000 paired games (games 1000–1999, measured)

| Cell | `princess` W / L / D | `cool` W / L / D | `cool` − `princess` Δwin | ΔW−L |
|---|---|---|---|---|
| Jenner mirror Woodland `sb1202` 9401 | 76.1 / 21.8 / 2.1 | 77.0 / 21.5 / 1.5 | +0.9 ± 1.9 | +1.2 ± 3.6 |
| Hunchback mirror Woodland `sb1202` 9401 | 78.6 / 19.4 / 2.0 | 77.4 / 20.0 / 2.6 | −1.2 ± 1.8 | −1.8 ± 3.4 |

The Jenner's `cool` gain is +0.9 ± 1.9 on the current mover (+3.6 ± 2.7 on the `sb1125` Woodland
mover, +3.7 ± 1.2 pooled over five boards there): no evidence that either rule is better on these
movers. Neither non-base rule beats its base by 2 SE, so no adjustment of Δ applies.

### Search against its base (measured)

| | Jenner (base `cool`), 60 games | Hunchback (base `princess`), 170 games |
|---|---|---|
| Search W / L / D | 76.7 / 21.7 / 1.7 | 79.4 / 20.0 / 0.6 |
| **Re-scored search − base, win** | **−0.2 ± 1.8** | **−2.4 ± 0.9** |
| Re-scored search − base, W − L | −0.5 ± 3.5 | −4.6 ± 1.7 |
| Live search − base, win (paired) | +5.0 ± 8.4 | 0.0 ± 4.2 |
| Live search − `princess` / − `cool`, win | +5.0 ± 8.0 / +5.0 ± 8.4 | 0.0 ± 4.2 / 0.0 ± 3.8 |
| Decisions with > 1 distinct plan, per game | 6.3 (2.85 plans) | 5.0 (2.29 plans) |
| Switches per game | 2.92 | 2.04 |
| Stage-1 margin of a switch (W − L) | +0.123 | +0.116 |
| Re-scored advantage of a switch (W − L) | −0.002 ± 0.014 | −0.022 ± 0.008 |
| Per-game SD of the summed advantage (win) | 0.138 | 0.117 |

Re-scored win advantage by pick (switches; total in win points per game): Jenner `princess` 92
switches +0.000 ± 0.009 (−0.0), `alpha` 44 +0.011 ± 0.016 (+0.8), `neutral` 22 −0.033 ± 0.021
(−1.2), `hold_ammo` 17 +0.006 ± 0.025 (+0.2); Hunchback `cool` 155 −0.013 ± 0.006 (−1.2), `neutral`
114 −0.008 ± 0.008 (−0.5), `hold_ammo` 74 −0.016 ± 0.009 (−0.7), `alpha` 3.

- **Expected against measured SE.** Re-scored estimate: expected 1.0–1.5 points at 200 games;
  measured per-game SD 0.138 / 0.117 gives 1.0 / 0.8 at 200 (1.8 at the Jenner's 60, 0.9 at the
  Hunchback's 170): as expected. Live paired reading: expected ≈ 4 at 200; measured 4.2 at 170
  (Hunchback), 8.4 at 60 (Jenner): as expected, and four to five times the re-scored SE. Fixed
  arms: expected 1.8–2.2; measured 1.9 / 1.8.
- **Validity check passes**: live and re-scored readings agree within 2 live SE in both cells
  (Jenner +5.0 ± 8.4 against −0.2; Hunchback 0.0 ± 4.2 against −2.4).
- **Winner's curse, measured**: every switch looked +0.12 W − L better than the base on its 48
  selection rollouts and re-scores to −0.00 (Jenner) / −0.02 (Hunchback) on 48 fresh ones. The
  selection is picking rollout noise: the plans it chooses among differ by less than the 48-rollout
  noise (per-switch SD of the re-scored win advantage 0.09 / 0.08), and on the Hunchback the noise
  picks are slightly worse than the automatic plan, so the search loses 2.4 ± 0.9 points.

### Reading against the rule (partial)

- Hunchback: Δ + 2s = −2.4 + 1.8 = −0.6 < 3: **no material gain, resolved** (the search is worse
  than the automatic plan it improves on).
- Jenner: Δ + 2s = −0.2 + 3.6 = 3.4, just above 3: **not yet resolved** at 60 games; at 200 games
  the SE would be ≈ 1.0 and a mean near 0 would resolve it.
- The rule's whole-experiment branch is therefore **inconclusive until the Jenner's remaining 140
  games**; the point estimate (−0.2) and the per-switch picture (no pick group above +0.011 ±
  0.016 per switch) point to the "no material gain" branch.

## Conclusion

Paused, not concluded. On the measured part: a per-state choice among the five scripted rules,
searched with 48 rollouts per plan, adds nothing measurable over the best fixed rule on the
Hunchback (−2.4 ± 0.9, worse) and nothing on the Jenner so far (−0.2 ± 1.8, 60 games). The
plans' true one-round differences are below what 48 rollouts can separate, so the search picks
noise; the old +7.0 ± 5.0 Jenner reading was live-outcome noise. Prediction scorecard so far:
Jenner +0.5 to +2.5 predicted, −0.2 ± 1.8 measured (not distinguishable); Hunchback 0 to +1.5
predicted, −2.4 ± 0.9 measured (wrong: the noise picks cost); the winner's-curse prediction (stage-1
margin ≥ 2× re-scored advantage) right. Also measured: the Jenner's fixed `cool` gain is +0.9 ± 1.9
on the current mover, not distinguishable from zero.

## Next steps

1. **Finish the Jenner reading** (games 1000–1059 and 1120–1199, and Hunchback 1170–1199):
   `./dispatch.sh resume.txt`, ~1 h at 6 processes on a machine with memory to spare; close out
   against the rule.
