# T-1000 / T-1001: the RL-path term of the sim's dual arm

> **Bottom line** — *Dual-arm RL-path term (UrbanMech Woodland, Locust BF2)* · kind `diagnostic` · verdict `in-progress`
> **Q:** In the parity harness's dual arm, which per-round quantity makes the sim's RL-path unit fare differently from the same scripted policy on the opponent path?
> **A:** Running.

Date: 2026-12-17 · Status: in-progress
Git: megamek-gym `t1000-rl-path` (from master `95d3a623`); megamek `6463b6e96d` (read-only; no JVM used)

## Why

[T-887](2026-12-17-t887-dual-topup-desert-cells.md) left two real dual-arm gaps: dual UrbanMech Woodland (LOSS +5.3,
z 3.2: the sim's RL unit takes ~5 hp more from round 15) and dual Locust BattleForce 2 (WIN +7.3, z 4.05, mostly
(0,0): the RL unit takes less from round 3). With the start hexes swapped the term follows the RL code path. Java's
dual arm is two identical RL clients, so the sim's RL path and its scripted opponent path should be symmetric too.
Already ruled out there: move list, fire plan function, T-079, initiative, a general RL-side damage excess.

## Method

`tools/validation/dual_side_probe.py` (new): plays the harness's own sim games (`outcome_parity.play_sim_game`, dual
cell, epsilon 0.2, engage, 40 rounds) with `Game._resolve_firing` wrapped, and records for each side and each firing
phase with both units: distance, line of sight (`unit_fire_los`), the fire plan (weapons, expected damage, *spotted
instead of firing*), shots declared and hit, mean to-hit number, damage dealt, the side's own move (type, hexes, TMM),
heat and prone state. A per-side difference in the sim is checked against Java's two sides in the stored dual records
(`runs/outcome_parity/javaref-6463b6e96d-nowake*/`: per-round hp, heat, position, ammo of both sides).

Code reading before the probe (`megamek_gym/sim/game_combat.py:315-333`): the sim's `_fire_plan` replaces any
non-RL unit's plan with expected damage < 1.0 by a spot action (T-340, Princess's `Princess.java:2050-2058`), keyed on
`attacker is not self.rl_unit`, not on `princess_controls_opponents`. In Java's dual arm the second unit is an
`RLBotClient` firing through `PrincessFireProxy`, which never spots (`firing.spots_instead_of_firing` docstring says
so). Candidate 1: the sim's scripted dual opponent spots (skips low-value shots, keeps its ammunition and heat) while
the RL unit and both Java clients fire them. A 40-game smoke run of the probe (seeds 100,000-100,039, UrbanMech
Woodland) was read before this rule was written: opponent spots in 12 % of firing phases, the RL in 0 %.

## Decision rule (written before the measured runs)

Arms, sim only, seeds 100,000+: per pair (UrbanMech Woodland (8,1)/(8,16) and swapped; Locust BF2 (0,0)/(7,16) and
swapped), the probe at 5,000 games as is (**base**) and with the opponent's spot replaced by its plan
(**no-opp-spot**, `--no-opp-spot`: what `princess_controls_opponents` False would do).

- **Located (candidate 1)**: in *base* the opponent spots in >= 2 % of firing phases (the RL never), and in
  *no-opp-spot* the RL-path minus opponent-path term (RL out % minus scripted out % averaged over the pair and its
  swap, as T-887 measured it) shrinks to within 2 SE of 0 on both units, and the cell's gap to Java's pooled sample
  falls below |z| 2 on the gate's quantity (UrbanMech LOSS, Locust (0,0) WIN). Java check: sides' ammo used and heat
  symmetric in Java, asymmetric the same way in *base*.
- **Partial**: the term shrinks by at least half on a unit but not to noise, or on one unit only: report the residual
  and continue down the per-round diff for the rest.
- **Not it**: the term moves less than half: the probe's other per-side rows are read for the next candidate.

Prediction: located on both. UrbanMech (AC/10 with 10 rounds): the RL wastes ammunition on long shots the opponent
spots instead of, and runs dry first: RL takes more late. Locust: the opponent's skipped medium-laser shots at long
range leave the RL with less damage early. Signs as observed.

## Results

## Conclusion

## Next steps
