# Ammunition rule hold_ammo on the Locust (eval-only)

> **Bottom line** — *Ammunition rule hold_ammo on the Locust (eval-only)* · kind `diagnostic` · verdict `rejected`
> **Q:** Does firing the Locust's machine guns only at TN <= 7 (`hold_ammo`) change its win rate against the automatic plan when played with frozen movers?
> **A:** Negative on all 10 checkpoints: pooled −8.5 ± 0.9 win points (W − L −15.4), RL damage per round −6 to −25 %. Princess's fire-at-any-TN rule stays; ammunition is no firing lever for a unit that cannot run dry.

Date: 2026-12-14 · Status: **concluded 2026-12-14** — the *loss* branch: `hold_ammo` −8.5 ± 0.9 pooled (T_u 2.0), 8 of 10 checkpoints below their own threshold, none above zero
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

No training. 2026-12-14 18:29–18:43 PST, workstation, 6 processes (one torch thread each), worktree `662349b`
with `runs/` and `../megamek` symlinked, compiled pathfinder built there; each process asserted `megamek_gym` was
imported from the worktree. 10 checkpoints × 2 arms × 500 games = 10,000 games, 14 min 30 s, no failure. Per-game
records in the session scratchpad (not kept).

## Results

Paired on env seeds 1000–1499, `hold_ammo` minus `princess`, ± SE; T = max(3, 2 SE); **bold** = |Δwin| > T.
"differs" = share of the RL unit's firing phases in which the `hold_ammo` plan differs from the automatic one
(on each arm's own states, the tool's probe; the `princess` arm's value shown). All figures measured here.

| Board | Seed | princess W / L / D | hold_ammo W / L / D | Δwin ± SE (T) | ΔW−L ± SE | games changed | differs % | RL dmg / round | opp dmg / round | rounds |
|---|---|---|---|---|---|---|---|---|---|---|
| Woodland | 9401 | 73.0 / 26.2 / 0.8 | 67.0 / 32.2 / 0.8 | **−6.0 ± 2.8** (5.6) | −12.0 ± 5.5 | 198 | 54.8 | 3.33 → 2.97 | 1.47 → 1.48 | 12.6 → 13.5 |
| Woodland | 9402 | 78.0 / 21.6 / 0.4 | 71.8 / 25.8 / 2.4 | **−6.2 ± 2.6** (5.2) | −10.4 ± 5.1 | 176 | 60.4 | 3.10 → 2.72 | 1.29 → 1.35 | 13.4 → 14.2 |
| Desert Mtn 2 | 9401 | 46.6 / 14.6 / 38.8 | 42.8 / 14.4 / 42.8 | −3.8 ± 3.0 (5.9) | −3.6 ± 4.4 | 257 | 55.7 | 1.04 → 0.96 | 0.58 → 0.60 | 30.4 → 31.4 |
| Desert Mtn 2 | 9402 | 69.6 / 24.0 / 6.4 | 63.0 / 27.6 / 9.4 | **−6.6 ± 2.4** (4.9) | −10.2 ± 4.5 | 163 | 23.4 | 2.06 → 1.93 | 1.33 → 1.35 | 21.7 → 22.9 |
| BattleForce 2 | 9401 | 77.4 / 20.2 / 2.4 | 66.8 / 30.8 / 2.4 | **−10.6 ± 2.7** (5.4) | −21.2 ± 5.2 | 193 | 65.7 | 2.07 → 1.66 | 1.01 → 1.07 | 17.3 → 19.6 |
| BattleForce 2 | 9402 | 73.6 / 23.8 / 2.6 | 67.0 / 27.6 / 5.4 | **−6.6 ± 2.9** (5.7) | −10.4 ± 5.5 | 214 | 63.8 | 1.94 → 1.56 | 0.93 → 0.97 | 18.8 → 20.2 |
| Grasslands | 9401 | 80.0 / 19.0 / 1.0 | 69.6 / 28.2 / 2.2 | **−10.4 ± 2.7** (5.4) | −19.6 ± 5.3 | 194 | 70.9 | 2.19 → 1.68 | 1.05 → 1.10 | 16.0 → 18.3 |
| Grasslands | 9402 | 82.2 / 17.0 / 0.8 | 69.8 / 29.0 / 1.2 | **−12.4 ± 2.6** (5.2) | −24.4 ± 5.1 | 179 | 71.7 | 2.20 → 1.71 | 0.98 → 1.09 | 16.6 → 18.2 |
| Grasslands E/W | 9401 | 79.0 / 20.4 / 0.6 | 68.0 / 30.0 / 2.0 | **−11.0 ± 2.8** (5.5) | −20.6 ± 5.4 | 198 | 73.6 | 2.18 → 1.64 | 1.06 → 1.14 | 16.2 → 18.5 |
| Grasslands E/W | 9402 | 80.6 / 18.4 / 1.0 | 69.6 / 28.6 / 1.8 | **−11.0 ± 2.6** (5.2) | −21.2 ± 5.1 | 180 | 74.0 | 2.19 → 1.63 | 1.03 → 1.12 | 16.6 → 18.6 |

**Pooled** (5,000 paired games): Δwin **−8.46 ± 0.86** (T_u 2.0), ΔW−L −15.36 ± 1.63. Without Desert Mountain 2
(4,000): Δwin −9.28 ± 0.96, ΔW−L −17.47 ± 1.87 — same branch.

- The `princess` arm on sim `662349b` is within about one point of the scoreboard's `39f3d84` cells (e.g. Grasslands
  80.0 / 82.2 vs 79.0 / 81.3 on the scoreboard's 2,000 games); the Desert seed split (46.6 vs 69.6) reproduces.
- The loss is the removed machine-gun fire, not dice: RL damage per round drops 18–25 % on the open boards (6–12 % on
  Woodland and Desert, where the Locust fights at laser range more), games last 1–2 rounds longer, and the opponent's
  damage per round rises slightly with them. The cells where the plan differs most lose most (Grasslands, 71–74 %
  of phases, −10 to −12); Desert 9402 (23 % of phases) and the high-draw Desert 9401 the least.

## Conclusion

**Loss** branch of the rule: holding the Locust's machine guns for TN ≤ 7 costs 8.5 win points pooled, on every cell
and both seeds (8 of 10 checkpoints below their own threshold, the other two negative). The prediction had the sign
and the mechanism right and the size wrong (predicted −5 to +1): the low-probability MG shots are a fifth of the
Locust's damage. Princess's own ammunition rule (fire at any TN while the bin is full) is already the better fixed
rule for a unit whose 200-round bin cannot run dry in 40 rounds; an ammunition choice is no lever for a learned
firing action on the Locust. The 32–75 % "plan differs" share of the heat-tolerance entry measured where a rule
*acts*, not where it *gains*: a high differs share is not headroom. Firing headroom under frozen movers stays on the
Jenner's heat rule alone.

Caveat (as in the Hypothesis): the movers trained with the automatic plan; a co-trained mover would not recover
damage that the rule throws away, so the sign is not in doubt.

## Next steps

- None proposed as a direction. An ammunition rule can only gain where a bin can run dry inside the game (the
  UrbanMech's AC/10, 10 shots per ton); its `hold_ammo` reading on the stale mover traded draws for wins and losses
  ([heat tolerance](2026-11-28-heat-tolerance-all-units.md)). Worth an eval-only pair on its current specialists only
  if firing control is scoped to ammunition; otherwise it belongs to the learned firing action's own evaluation.
