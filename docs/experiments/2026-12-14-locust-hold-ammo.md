# Ammunition rule hold_ammo on the Locust (eval-only)

> **Bottom line** — *Ammunition rule hold_ammo on the Locust (eval-only)* · kind `diagnostic` · verdict `in-progress`
> **Q:** Does firing the Locust's machine guns only at TN <= 7 (`hold_ammo`) change its win rate against the automatic plan when played with frozen movers?
> **A:** Running.

Date: 2026-12-14 · Status: in-progress
Git: measured on a clean `git worktree` at megamek-gym `662349b` (compiled pathfinder built in the worktree), tool
`tools/analysis/fire_variants.py` unchanged since `552aaf7`; no Java. Checkpoints trained on sim `39f3d84` (see Setup).

## Hypothesis

The [heat-tolerance entry](2026-11-28-heat-tolerance-all-units.md) found that `hold_ammo` (Princess's plan, but an
ammunition weapon fires only when p(hit) > 0.5, i.e. TN <= 7) changes the Locust's firing plan in 32–75 % of its
firing phases, and never played it ([B-130](BACKLOG-archive.md#b-130), D-003). Firing control is roadmap item 2;
whether a fixed ammunition rule moves results sizes what a learned ammunition choice could add on this unit.

**Mechanism, from the loadout.** The Locust LCT-1V carries one medium laser and two machine guns (0 heat, 2 damage,
range 1 / 2 / 3) fed by one 200-round bin. Princess's ammunition threshold with a full bin is ~0.01 (she fires at
any TN). With 200 rounds and at most 40 rounds of play the bin never runs dry, MGs make no heat, and a held MG
shot buys nothing (the bin is in the centre torso either way). `hold_ammo` can therefore only remove expected
damage; any outcome change beyond that is the dice stream reshuffling.

**Prediction (before any measured game).** `hold_ammo` is flat or loses: pooled Δwin in [−5, +1], ΔW−L ≤ +1, RL
damage per round lower than under `princess`. It does not gain on any open board. (B-130 predicted ΔW−L within ± 2,
by analogy with the UrbanMech's stale-mover result; this entry's prediction is the loadout argument above.)

**Decision rule.** Per checkpoint, Δ = paired difference in win % of `hold_ammo` against `princess` on the same env
seeds, SE from the per-game paired differences, threshold T = max(3.0, 2 × SE); the same for ΔW−L. Pooled over the
ten checkpoints (5 cells × 2 seeds, 5,000 paired games): Δ_u with its SE, T_u = max(2.0, 2 × SE).

- **Gain** (a fixed ammunition rule is worth a recipe arm; a learned ammunition choice has room on the Locust):
  Δwin_u > T_u and ΔW−L_u > 0.
- **Loss** (Princess's own ammunition rule is already the better fixed rule; holding ammo is not a lever for a unit
  that cannot run dry): Δwin_u < −T_u.
- **Flat** (the plan change does not reach the outcome; ammunition is not where learned firing would gain on the
  Locust): otherwise.
- Desert Mountain 2 is seed-sensitive on the scoreboard (52.3 / 69.6): the pooled figure is also reported without
  it; a verdict that flips without Desert is reported as such, not as the verdict.
- A per-checkpoint |Δ| > T on a pooled-flat unit is reported, not counted.

What it does and does not say: the movers were trained with the automatic plan, so a variant is played by a mover
tuned to a different firer (biased against the variant); a gain is a lower bound on a co-trained ammunition rule, a
null bounds only this rule with these movers.

## Setup

- Checkpoints: the current scoreboard specialists, `latest.pt`, seeds 9401 and 9402 per cell —
  `cnn-mir-locust-{woodland,desert,grass,grassew}-sb1202__940{1,2}__*` (trained on sim `39f3d84`) and
  `cnn-mir-locust-bf2-sb1130__940{1,2}__*` (sim `39f3d84`, deploy head `381d7bc`). Downtown (no current
  specialist; skid gap) is not measured. Each checkpoint's own saved config.
- Evaluated on sim `662349b` (master today): `git diff 39f3d84..662349b -- megamek_gym/` is not empty (the
  sim-fidelity work since 2026-12-04), so the `princess` arm's win % is not the scoreboard's; the paired Δ is what is
  read, both arms on the same sim and seeds.
- Arms `princess` (baseline) and `hold_ammo`, 500 paired greedy games per checkpoint, env seeds 1000–1499 (the
  heat-tolerance entry's seeds). 10 checkpoints × 2 arms × 500 = 10,000 games.
- Worktree in the session scratchpad with `runs/` and `../megamek` symlinked, the main venv's interpreter, one torch
  thread per process, 6 processes.

## Runs

## Results

## Conclusion

## Next steps
