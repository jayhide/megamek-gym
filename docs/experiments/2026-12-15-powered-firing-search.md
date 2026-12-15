# Powered firing search: per-state plan choice against the best fixed rule

> **Bottom line** — *Powered firing search vs the best fixed rule* · kind `diagnostic` · verdict `in-progress`
> **Q:** With enough rollouts to resolve it, does choosing the firing plan per state by search beat the best fixed firing rule, and by how much?
> **A:** Running.

Date: 2026-12-15 · Status: in-progress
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

## Results

## Conclusion

## Next steps
